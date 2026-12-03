"""
Download and assemble the 2026 data vintage used by revised_analysis.py.

    python fetch_data.py vix <data_dir>              # download the VIX only, for the vintage in <data_dir>
    python fetch_data.py download <raw_dir>          # fetch all source files (no account or API key needed)
    python fetch_data.py build <raw_dir> <out_dir> [--overwrite]
                                                     # build a monthly data set from the raw files

The vintage used in the revised edition (data/monthly_vintage_2026-12.csv) was built on
2 December 2026 and is distributed with the repository. To reproduce the analysis, only the
VIX needs to be downloaded (`vix`). A new `download` + `build` gives the data available on
the day it is run, which differ from the 2026 vintage as soon as the sources publish new or
revised values; `build` therefore refuses to overwrite an existing vintage unless
--overwrite is given.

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
    """Monthly realized volatility (annualised, %) from log returns between consecutive
    available prices. The daily series has gaps (missing prices, holidays), so a return can
    span several business days; the sum of squared returns is therefore divided by the number
    of business days the returns span, not by the number of returns:
        RV = 100 * sqrt(252 * sum(r^2) / sum(span)).
    The two returns that involve a non-positive price (WTI, 20 April 2020) are dropped."""
    p = daily.dropna()
    r = np.log(p.where(p > 0)).diff()
    dates = p.index.values.astype("datetime64[D]")
    span = pd.Series(np.r_[0, np.busday_count(dates[:-1], dates[1:])], index=p.index)
    ok = r.notna() & (span > 0)
    r, span = r[ok], span[ok]
    per = r.index.to_period("M")
    ss = (r ** 2).groupby(per).sum()
    days = span.groupby(per).sum()
    out = pd.DataFrame({"rv": 100 * np.sqrt(252 * ss / days), "nret": r.groupby(per).size(), "ndays": days})
    out.index = out.index.to_timestamp()
    return out


VINTAGE = "monthly_vintage_2026-12.csv"


def monthly_vix(series, last):
    vix = series.resample("MS").mean().loc["2000-01-01":pd.Timestamp(last).strftime("%Y-%m-%d")]
    vix.index = vix.index.strftime("%Y-%m")
    return vix.rename("VIX").to_frame().rename_axis("date")


def vix_only(data_dir):
    """Download the VIX from FRED and write its monthly average for the months of the vintage."""
    vint = pd.read_csv(data_dir / VINTAGE)
    last = vint["date"].iloc[-1] + "-01"
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        x = pd.read_csv(r, na_values=["."])
    s = pd.Series(pd.to_numeric(x.iloc[:, 1], errors="coerce").values,
                  index=pd.DatetimeIndex(pd.to_datetime(x.iloc[:, 0])))
    monthly_vix(s, last).to_csv(data_dir / "vix_monthly.csv", float_format="%.4f")
    print("written", data_dir / "vix_monthly.csv", "up to", last[:7])


def build(raw, out, overwrite=False):
    if (out / VINTAGE).exists() and not overwrite:
        raise SystemExit(f"{out / VINTAGE} exists: it is the vintage used by the analysis. "
                         "Build into another folder, or pass --overwrite.")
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
        "RV_WTI": rvw["rv"], "NDAYS_WTI": rvw["nret"], "RV_Brent": rvb["rv"], "NDAYS_Brent": rvb["nret"],
    })
    df = df.loc["2000-01-01":]
    source_last = {c: df[c].dropna().index.max().strftime("%Y-%m") for c in df.columns}
    last = df[["WTI", "EPU", "GPR"]].dropna().index.max()
    df = df.loc[:last]
    df.index.name = "date"
    df.index = df.index.strftime("%Y-%m")
    df.to_csv(out / VINTAGE, float_format="%.6f")
    monthly_vix(fred(raw, "VIXCLS"), last).to_csv(out / "vix_monthly.csv", float_format="%.4f")
    # notes on the daily data used for realized volatility
    notes = {}
    for s in ["DCOILWTICO", "DCOILBRENTEU"]:
        p = fred(raw, s).dropna().loc["2000-01-01":]
        bad = p[p <= 0]
        notes[s] = {"first": p.index.min().strftime("%Y-%m-%d"), "last": p.index.max().strftime("%Y-%m-%d"),
                    "n_days": int(p.size), "min": float(p.min()), "min_date": p.idxmin().strftime("%Y-%m-%d"),
                    "max": float(p.max()), "max_date": p.idxmax().strftime("%Y-%m-%d"),
                    "nonpositive": {d.strftime("%Y-%m-%d"): float(v) for d, v in bad.items()}}
    for s, rvx in [("DCOILWTICO", rvw), ("DCOILBRENTEU", rvb)]:
        nd = rvx["nret"].loc["2000-01-01":last]
        notes[s]["returns_per_month"] = {"min": int(nd.min()), "min_month": nd.idxmin().strftime("%Y-%m"),
                                         "months_below_15": int((nd < 15).sum())}
    notes["last_observation_at_source"] = source_last
    notes["missing_months_in_file"] = {c: df.index[df[c].isna()].tolist() for c in df.columns if df[c].isna().any()}
    (out / "build_notes.json").write_text(json.dumps(notes, indent=1))
    print("built", out / VINTAGE, df.shape, "last month", df.index[-1])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "vix" and len(sys.argv) == 3:
        vix_only(Path(sys.argv[2]))
    elif cmd == "download" and len(sys.argv) == 3:
        download(Path(sys.argv[2]))
    elif cmd == "build" and len(sys.argv) in (4, 5):
        build(Path(sys.argv[2]), Path(sys.argv[3]), overwrite=sys.argv[4:] == ["--overwrite"])
    else:
        raise SystemExit(__doc__)
