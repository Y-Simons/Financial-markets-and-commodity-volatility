"""
Data for the extension of the revised edition (see analysis_plan_extension.md).

    python fetch_extension.py download <raw_dir>                      # fetch the source files (no account needed)
    python fetch_extension.py build <out_dir> <raw_dir> [<raw_dir> ...] [--overwrite] [--shocks-only]

To reproduce the extension with the files distributed in the repository, rebuild only the
structural shocks: `build <data_dir> <raw_dir> --shocks-only`.

`build` looks for each source file in the raw folders given, in order, and writes:
  - monthly_long.csv : WTI, EPU (three-component), GPR, January 1986 - October 2026
  - weekly.csv       : weekly WTI, daily-based EPU (news) and GPR, 2000 - last full week of October 2026
  - shocks_monthly.csv : Baumeister-Hamilton and Kaenzig structural oil shocks (not redistributed:
                         the source files carry no licence)

Sources: FRED (MCOILWTICO, DCOILWTICO); policyuncertainty.com (US_Policy_Uncertainty_Data.xlsx,
All_Daily_Policy_Data.csv); matteoiacoviello.com (data_gpr_export.xls, data_gpr_daily_recent.xls);
Baumeister's data page (BH2_supply_shocks.xlsx, BH2_demand_shocks.xlsx); github.com/dkaenzig/oilsupplynews
(oilSupplyNewsShocks_2025M12.xlsx).
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (research data download)"}
LAST_MONTH = "2026-10"
LAST_WEEK_END = "2026-10-30"
FILES = {
    "fred_MCOILWTICO.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MCOILWTICO",
    "fred_DCOILWTICO.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO",
    "epu_US_Policy_Uncertainty_Data.xlsx": "https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx",
    "gpr_data_gpr_export.xls": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
    "epu_daily_All_Daily_Policy_Data.csv": "https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv",
    "gpr_daily_data_gpr_daily_recent.xls": "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls",
    "BH2_supply_shocks.xlsx": "https://drive.google.com/uc?export=download&id=1OsA8btgm2rmDucUFngiLkwv4uywTDmya",
    "BH2_demand_shocks.xlsx": "https://drive.google.com/uc?export=download&id=1neFXLrIvGwggebQRwjmtrWK-dfQZ9NH8",
    "kaenzig_oilSupplyNewsShocks_2025M12.xlsx":
        "https://raw.githubusercontent.com/dkaenzig/oilsupplynews/master/oilSupplyNewsShocks_2025M12.xlsx",
}


def download(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
            (raw / name).write_bytes(r.read())
        print("downloaded", name)


def find(raws, name):
    for r in raws:
        if (r / name).exists():
            return r / name
    raise SystemExit(f"{name} not found in {raws}")


def fred(path):
    x = pd.read_csv(path, na_values=["."])
    return pd.Series(pd.to_numeric(x.iloc[:, 1], errors="coerce").values,
                     index=pd.DatetimeIndex(pd.to_datetime(x.iloc[:, 0])))


def build(out, raws, overwrite=False, shocks_only=False):
    targets = ["shocks_monthly.csv"] if shocks_only else ["monthly_long.csv", "weekly.csv", "shocks_monthly.csv"]
    if any((out / t).exists() for t in targets) and not overwrite:
        raise SystemExit(f"extension data already in {out}; pass --overwrite to rebuild")
    out.mkdir(parents=True, exist_ok=True)
    if shocks_only:
        build_shocks(out, raws)
        return
    # monthly long sample
    x = pd.ExcelFile(find(raws, "epu_US_Policy_Uncertainty_Data.xlsx"))
    sh = next(s for s in x.sheet_names if "Three" in s)
    e = pd.read_excel(x, sh)
    e = e[pd.to_numeric(e["Year"], errors="coerce").notna() & e["Month"].notna()].copy()
    e.index = pd.to_datetime(dict(year=e["Year"].astype(int), month=e["Month"].astype(int), day=1))
    g = pd.read_excel(find(raws, "gpr_data_gpr_export.xls"))
    g.index = pd.to_datetime(g["month"])
    m = pd.DataFrame({"WTI": fred(find(raws, "fred_MCOILWTICO.csv")),
                      "EPU": e["Three_Component_Index"].sort_index(), "GPR": g["GPR"].sort_index()})
    m = m.loc["1986-01-01":LAST_MONTH + "-01"].dropna()
    m.index = m.index.strftime("%Y-%m")
    m.rename_axis("date").to_csv(out / "monthly_long.csv", float_format="%.6f")
    # weekly sample (weeks ending on Friday)
    d = pd.read_csv(find(raws, "epu_daily_All_Daily_Policy_Data.csv"))
    epu_d = pd.Series(d["daily_policy_index"].values,
                      index=pd.to_datetime(dict(year=d["year"], month=d["month"], day=d["day"])))
    gd = pd.read_excel(find(raws, "gpr_daily_data_gpr_daily_recent.xls"))
    gpr_d = pd.Series(gd["GPRD"].values, index=pd.to_datetime(gd["DAY"].astype(int).astype(str), format="%Y%m%d"))
    wti_d = fred(find(raws, "fred_DCOILWTICO.csv")).dropna()
    wti_d = wti_d[wti_d > 0]
    w = pd.DataFrame({"WTI": wti_d.resample("W-FRI").last(), "EPU": epu_d.resample("W-FRI").mean(),
                      "GPR": gpr_d.resample("W-FRI").mean(),
                      "NDAYS_WTI": wti_d.resample("W-FRI").count()})
    w = w.loc["2000-01-07":LAST_WEEK_END]
    w.index = w.index.strftime("%Y-%m-%d")
    w.rename_axis("week_ending").to_csv(out / "weekly.csv", float_format="%.6f")
    sh_ = build_shocks(out, raws)
    print("built", out, "monthly", m.shape, m.index[0], m.index[-1], "| weekly", w.shape, w.index[0], w.index[-1],
          "| shocks", sh_.shape, sh_.dropna().index[0], sh_.dropna().index[-1])


def build_shocks(out, raws):
    """Structural shocks (not redistributed: the source files carry no licence)."""
    s1 =pd.read_excel(find(raws, "BH2_supply_shocks.xlsx"), header=None).iloc[2:, :2]
    s1.columns = ["date", "bh_supply"]
    s2 = pd.read_excel(find(raws, "BH2_demand_shocks.xlsx"), header=None).iloc[2:, :4]
    s2.columns = ["date", "bh_activity", "bh_consumption", "bh_inventory"]
    k = pd.read_excel(find(raws, "kaenzig_oilSupplyNewsShocks_2025M12.xlsx"), sheet_name="Monthly")
    k.index = pd.to_datetime(k["Date"].str.replace("M", "-") + "-01")
    sh_ = pd.concat([s1.set_index(pd.to_datetime(s1["date"]))[["bh_supply"]],
                     s2.set_index(pd.to_datetime(s2["date"]))[["bh_activity", "bh_consumption", "bh_inventory"]],
                     k[["Oil supply news shock"]].rename(columns={"Oil supply news shock": "kaenzig_news"})],
                    axis=1).astype(float)
    sh_ = sh_.loc["1986-01-01":LAST_MONTH + "-01"]
    sh_.index = sh_.index.strftime("%Y-%m")
    sh_.rename_axis("date").to_csv(out / "shocks_monthly.csv", float_format="%.6f")
    return sh_


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download" and len(sys.argv) == 3:
        download(Path(sys.argv[2]))
    elif cmd == "build" and len(sys.argv) >= 4:
        args = [a for a in sys.argv[3:] if not a.startswith("--")]
        build(Path(sys.argv[2]), [Path(a) for a in args], overwrite="--overwrite" in sys.argv,
              shocks_only="--shocks-only" in sys.argv)
    else:
        raise SystemExit(__doc__)
