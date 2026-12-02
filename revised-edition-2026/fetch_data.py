"""
Download and assemble the 2026 data vintage used by revised_analysis.py.

    python fetch_data.py download <raw_dir>          # fetch the source files (no account or API key needed)
    python fetch_data.py build <raw_dir> <out_dir>   # build the monthly data set from the raw files

Sources (all public, no registration):
  - FRED, Federal Reserve Bank of St. Louis (fred.stlouisfed.org): WTI and Brent spot prices
    (monthly and daily, from the U.S. Energy Information Administration), U.S. industrial
    production, core CPI, NBER recession indicator, index of global real economic activity
    (Kilian), CBOE VIX.
  - Economic Policy Uncertainty, Baker, Bloom and Davis (policyuncertainty.com): US monthly index.
  - Geopolitical Risk index, Caldara and Iacoviello (matteoiacoviello.com/gpr.htm).

The VIX is copyrighted by the Chicago Board Options Exchange; it is written to a separate file
(vix_monthly.csv) that is not redistributed with the repository.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

FRED = ["MCOILWTICO", "MCOILBRENTEU", "DCOILWTICO", "DCOILBRENTEU", "VIXCLS", "INDPRO", "CPILFESL",
        "IGREA", "USREC"]
OTHER = {
    "epu_US_Policy_Uncertainty_Data.xlsx": "https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx",
    "gpr_data_gpr_export.xls": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
}
UA = {"User-Agent": "Mozilla/5.0 (research data download)"}


def download(raw):
    raw.mkdir(parents=True, exist_ok=True)
    urls = {f"fred_{s}.csv": f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}" for s in FRED}
    urls.update(OTHER)
    for name, url in urls.items():
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
            (raw / name).write_bytes(r.read())
        print("downloaded", name)


def fred(raw, s):
    x = pd.read_csv(raw / f"fred_{s}.csv", na_values=["."])
    idx = pd.DatetimeIndex(pd.to_datetime(x.iloc[:, 0]))
    return pd.Series(pd.to_numeric(x.iloc[:, 1], errors="coerce").values, index=idx, name=s)


def realized_vol(daily):
    """Monthly realized volatility (annualised, %) from daily log returns.
    Returns involving a non-positive price (WTI, 20 April 2020) are dropped."""
    p = daily.dropna()
    r = np.log(p.where(p > 0)).diff().dropna()
    g = r.groupby(r.index.to_period("M"))
    rv = 100 * np.sqrt(252 * g.apply(lambda v: np.mean(v ** 2)))
    out = pd.DataFrame({"rv": rv, "ndays": g.size()})
    out.index = out.index.to_timestamp()
    return out


def build(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    x = pd.ExcelFile(raw / "epu_US_Policy_Uncertainty_Data.xlsx")
    sheets = {}
    for sh in x.sheet_names:
        e = pd.read_excel(x, sh)
        e = e[pd.to_numeric(e["Year"], errors="coerce").notna() & e["Month"].notna()].copy()
        e["date"] = pd.to_datetime(dict(year=e["Year"].astype(int), month=e["Month"].astype(int), day=1))
        sheets[sh] = e.set_index("date").sort_index()
    legacy = next(v for k, v in sheets.items() if "Three" in k)
    g = pd.read_excel(raw / "gpr_data_gpr_export.xls")
    g["month"] = pd.to_datetime(g["month"])
    g = g.set_index("month").sort_index()
    rvw, rvb = realized_vol(fred(raw, "DCOILWTICO")), realized_vol(fred(raw, "DCOILBRENTEU"))
    df = pd.DataFrame({
        "WTI": fred(raw, "MCOILWTICO"), "Brent": fred(raw, "MCOILBRENTEU"),
        "EPU": legacy["Three_Component_Index"], "EPU_news": legacy["News_Based_Policy_Uncert_Index"],
        "GPR": g["GPR"], "GPR_threats": g["GPRT"], "GPR_acts": g["GPRA"],
        "IP": fred(raw, "INDPRO"), "CORE_CPI": fred(raw, "CPILFESL"), "IGREA": fred(raw, "IGREA"),
        "USREC": fred(raw, "USREC"),
        "RV_WTI": rvw["rv"], "NDAYS_WTI": rvw["ndays"], "RV_Brent": rvb["rv"], "NDAYS_Brent": rvb["ndays"],
    })
    df = df.loc["2000-01-01":]
    source_last = {c: df[c].dropna().index.max().strftime("%Y-%m") for c in df.columns}
    last = df[["WTI", "EPU", "GPR"]].dropna().index.max()
    df = df.loc[:last]
    df.index.name = "date"
    df.index = df.index.strftime("%Y-%m")
    df.to_csv(out / "monthly_vintage_2026-12.csv", float_format="%.6f")
    vix = fred(raw, "VIXCLS").resample("MS").mean().loc["2000-01-01":last.strftime("%Y-%m-%d")]
    vix.index = vix.index.strftime("%Y-%m")
    vix.rename("VIX").to_frame().rename_axis("date").to_csv(out / "vix_monthly.csv", float_format="%.4f")
    # notes on the daily data used for realized volatility
    notes = {}
    for s in ["DCOILWTICO", "DCOILBRENTEU"]:
        p = fred(raw, s).dropna().loc["2000-01-01":]
        bad = p[p <= 0]
        notes[s] = {"first": p.index.min().strftime("%Y-%m-%d"), "last": p.index.max().strftime("%Y-%m-%d"),
                    "n_days": int(p.size), "min": float(p.min()), "min_date": p.idxmin().strftime("%Y-%m-%d"),
                    "max": float(p.max()), "max_date": p.idxmax().strftime("%Y-%m-%d"),
                    "nonpositive": {d.strftime("%Y-%m-%d"): float(v) for d, v in bad.items()}}
    notes["last_observation_at_source"] = source_last
    notes["missing_months_in_file"] = {c: df.index[df[c].isna()].tolist() for c in df.columns if df[c].isna().any()}
    (out / "build_notes.json").write_text(json.dumps(notes, indent=1))
    print("built", out / "monthly_vintage_2026-12.csv", df.shape, "last month", df.index[-1])


if __name__ == "__main__":
    if sys.argv[1] == "download":
        download(Path(sys.argv[2]))
    elif sys.argv[1] == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
