"""
Revised analysis, second version (2026), for the EDHEC BBA thesis
"Financial market & oil volatility within distressed economies:
wavelet coherence evidence from the early 21st century" (Yann Simons, 2022).

Two data sets are used:
  1. the data of the 2022 thesis, January 2000 - March 2022 (../data/thesis_dataset_with_returns.csv);
  2. a 2026 vintage of the same series downloaded from the official sources, January 2000 -
     October 2026 (data/monthly_vintage_2026-12.csv, built by fetch_data.py), plus controls.
The VIX (data/vix_monthly.csv) is created by fetch_data.py and is not redistributed.

Outputs: figures (fig/), LaTeX tables (tab/), the numbers quoted in the text as LaTeX macros
(tab/numbers.tex) and all key results (results.json).

Run:  python revised_analysis.py
Environment variable N_MC sets the number of Monte Carlo draws per pass (default 1000).
"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycwt
import statsmodels.api as sm
from arch.unitroot import ADF, KPSS, PhillipsPerron
from scipy import signal, stats
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests

HERE = Path(__file__).resolve().parent
ORIG = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "data" / "thesis_dataset_with_returns.csv"
NEW = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "data" / "monthly_vintage_2026-12.csv"
VIXF = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "data" / "vix_monthly.csv"
NOTES = NEW.parent / "build_notes.json"
FIG, TAB = HERE / "fig", HERE / "tab"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 200})
SEED = 20220719
N_MC = int(os.environ.get("N_MC", 1000))
HAC = {"cov_type": "HAC", "cov_kwds": {"maxlags": 6}}
END_ORIG = "2022-03-01"
R = {"design": {"n_mc": N_MC, "seed": SEED, "hac_lags": 6, "granger_maxlag": 12, "roll_window": 36}}
MACROS = {}


# --------------------------------------------------------------------------- helpers
def M(name, value):
    """Register a number quoted in the text (LaTeX macro \\name)."""
    assert name.isalpha(), name
    MACROS[name] = value


def f(x, nd=2):
    return f"{round(x, nd) + 0.0:.{nd}f}"  # + 0.0 turns -0.0 into 0.0


def fp(p):
    """p-value for the text, with its relation sign: used as $p\\macro$."""
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def tp(p):
    """p-value for a LaTeX table cell."""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def month(ts):
    return pd.Timestamp(ts).strftime("%B %Y")


def stars(p):
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""


def coefs(m):
    return {k: [float(m.params[k]), float(m.bse[k]), float(m.pvalues[k])] for k in m.params.index}


def fit(y, X, robust=True, drop=None):
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    if drop is not None:
        df = df.loc[~df.index.isin(drop)]
    m = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y")))
    return m.fit(**HAC) if robust else m.fit()


def lagged(df, cols, k=1):
    return df[cols].shift(k).add_suffix(f"_l{k}")


# --------------------------------------------------------------------------- data
o = pd.read_csv(ORIG)
o.index = pd.to_datetime(o["date"])
o = o.drop(columns="date").asfreq("MS")
for c in ["WTI", "EPU", "GPR"]:
    o["d" + c] = np.log(o[c]).diff()

n = pd.read_csv(NEW)
n.index = pd.to_datetime(n["date"])
n = n.drop(columns="date").asfreq("MS")
HAVE_VIX = VIXF.exists()
if HAVE_VIX:
    v = pd.read_csv(VIXF)
    n["VIX"] = pd.Series(v["VIX"].values, index=pd.to_datetime(v["date"]))
for c in ["WTI", "Brent", "EPU", "EPU_news", "GPR", "GPR_threats", "GPR_acts"] + (["VIX"] if HAVE_VIX else []):
    n["d" + c] = np.log(n[c]).diff()
    n["ln" + c] = np.log(n[c])
n["dIP"] = np.log(n["IP"]).diff()
n["dCORE"] = np.log(n["CORE_CPI"]).diff()
n["dIGREA"] = n["IGREA"].diff() / 100
n["lnRV"] = np.log(n["RV_WTI"])
n["lnRVb"] = np.log(n["RV_Brent"])
n["POST"] = (n.index > END_ORIG).astype(float)
n["REC"] = n["USREC"].astype(float)
notes = json.loads(NOTES.read_text()) if NOTES.exists() else {}

S0 = o                                     # 2022 data, Jan 2000 - Mar 2022
S1 = n.loc[:END_ORIG]                      # 2026 vintage, same window
S2 = n                                     # 2026 vintage, Jan 2000 - latest
S3 = n.loc["2022-04-01":]                  # months added since the 2022 thesis
LAST = S2.index.max()
R["samples"] = {k: [s.index.min().strftime("%Y-%m"), s.index.max().strftime("%Y-%m"), int(len(s))]
                for k, s in {"S0": S0, "S1": S1, "S2": S2, "S3": S3}.items()}
R["build_notes"] = notes
R["have_vix"] = HAVE_VIX
M("lastMonth", month(LAST))
M("nLevExt", str(len(S2)))
M("nChgExt", str(int(S2["dWTI"].notna().sum())))
M("nNew", str(len(S3)))
M("nMC", f"{N_MC:,}")
if notes:
    src = notes["last_observation_at_source"]
    M("lastEPUsrc", month(src["EPU"] + "-01"))
    M("lastGPRsrc", month(src["GPR"] + "-01"))
    M("lastWTIsrc", month(src["WTI"] + "-01"))
    M("lastIGREAsrc", month(src["IGREA"] + "-01"))
    w = notes["DCOILWTICO"]
    M("wtiDailyMin", f(w["min"]))
    M("wtiDailyMinDate", pd.Timestamp(w["min_date"]).strftime("%-d %B %Y") if os.name != "nt"
      else pd.Timestamp(w["min_date"]).strftime("%#d %B %Y"))
    M("nNonPos", str(len(w["nonpositive"])))
    M("nGapMonths", str(w["returns_per_month"]["months_below_15"]))
    M("gapMinRet", str(w["returns_per_month"]["min"]))
    M("gapMinMonth", month(w["returns_per_month"]["min_month"] + "-01"))

# --------------------------------------------------------------------------- data vintages
vint = {}
idx = S0.index
for name, old, new in [("WTI", S0["WTI"], n["WTI"]), ("EPU", S0["EPU"], n["EPU"]),
                       ("EPU_news", S0["EPU"], n["EPU_news"]), ("GPR", S0["GPR"], n["GPR"])]:
    new = new.reindex(idx)
    rel = (new / old - 1).abs()
    differ = rel > 1e-6
    vint[name] = {"n": int(len(idx)), "n_identical": int((~differ).sum()), "n_differ": int(differ.sum()),
                  "first_differ": idx[differ].min().strftime("%Y-%m") if differ.any() else None,
                  "max_rel_diff": float(rel.max()), "max_rel_diff_month": rel.idxmax().strftime("%Y-%m"),
                  "corr_levels": float(old.corr(new)),
                  "corr_dlog": float(np.log(old).diff().corr(np.log(new).diff()))}
R["vintage"] = vint
with open(TAB / "tab_vintage.tex", "w") as fh:
    fh.write("\\begin{tabular}{lrrrrr}\n\\toprule\n"
             "Series in the 2026 vintage & Identical & Revised & Largest revision & Corr.\\ levels & Corr.\\ log changes \\\\\n"
             " & months & months & (\\%, month) & & \\\\\n\\midrule\n")
    lab = {"WTI": "WTI spot price (FRED)", "EPU": "EPU, three-component index",
           "EPU_news": "EPU, news-based index$^{a}$", "GPR": "GPR, recent index"}
    for k, d in vint.items():
        fh.write(f"{lab[k]} & {d['n_identical']} & {d['n_differ']} & {pct(d['max_rel_diff'])} "
                 f"({pd.Timestamp(d['max_rel_diff_month']).strftime('%b %Y')}) & {d['corr_levels']:.3f} & {d['corr_dlog']:.3f} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
M("vintWTIrev", str(vint["WTI"]["n_differ"]))
M("vintWTImax", pct(vint["WTI"]["max_rel_diff"], 2))
M("vintEPUrev", str(vint["EPU"]["n_differ"]))
M("vintEPUmax", pct(vint["EPU"]["max_rel_diff"]))
M("vintEPUmaxMonth", month(vint["EPU"]["max_rel_diff_month"] + "-01"))
M("vintGPRrev", str(vint["GPR"]["n_differ"]))
M("vintGPRfirst", month(vint["GPR"]["first_differ"] + "-01"))
M("vintGPRmax", pct(vint["GPR"]["max_rel_diff"]))
M("vintGPRmaxMonth", month(vint["GPR"]["max_rel_diff_month"] + "-01"))
M("vintNewsCorrLev", f(vint["EPU_news"]["corr_levels"], 2))
M("vintNewsCorrChg", f(vint["EPU_news"]["corr_dlog"], 2))

# --------------------------------------------------------------------------- facts from the data
fact = {}
for k, s in {"S0": S0, "S2": S2}.items():
    fact[k] = {"wti_min": float(s["WTI"].min()), "wti_min_month": s["WTI"].idxmin().strftime("%Y-%m"),
               "wti_max": float(s["WTI"].max()), "wti_max_month": s["WTI"].idxmax().strftime("%Y-%m"),
               "epu_max": float(s["EPU"].max()), "epu_max_month": s["EPU"].idxmax().strftime("%Y-%m"),
               "gpr_max": float(s["GPR"].max()), "gpr_max_month": s["GPR"].idxmax().strftime("%Y-%m")}
post = S3
fact["S3"] = {"gpr_max": float(post["GPR"].max()), "gpr_max_month": post["GPR"].idxmax().strftime("%Y-%m"),
              "gpra_max": float(post["GPR_acts"].max()), "gpra_max_month": post["GPR_acts"].idxmax().strftime("%Y-%m"),
              "epu_max": float(post["EPU"].max()), "epu_max_month": post["EPU"].idxmax().strftime("%Y-%m"),
              "wti_max": float(post["WTI"].max()), "wti_max_month": post["WTI"].idxmax().strftime("%Y-%m"),
              "wti_min": float(post["WTI"].min()), "wti_min_month": post["WTI"].idxmin().strftime("%Y-%m"),
              "spread_last": float(n["Brent"].iloc[-1] - n["WTI"].iloc[-1]),
              "spread_max": float((n["Brent"] - n["WTI"]).loc["2022-04-01":].max()),
              "spread_max_month": (n["Brent"] - n["WTI"]).loc["2022-04-01":].idxmax().strftime("%Y-%m")}
fact["gpr_mar2022_2026vintage"] = float(n.loc["2022-03-01", "GPR"])
fact["dwti_mar2026"] = float(n.loc["2026-03-01", "dWTI"])
fact["dgpr_mar2026"] = float(n.loc["2026-03-01", "dGPR"])
fact["dwti_apr2025"] = float(n.loc["2025-04-01", "dWTI"])
fact["depu_apr2025"] = float(n.loc["2025-04-01", "dEPU"])
fact["wti_feb2026"] = float(n.loc["2026-02-01", "WTI"])
fact["wti_mar2026"] = float(n.loc["2026-03-01", "WTI"])
fact["epu_apr2025"] = float(n.loc["2025-04-01", "EPU"])
fact["wti_mar2025"] = float(n.loc["2025-03-01", "WTI"])
fact["wti_apr2025"] = float(n.loc["2025-04-01", "WTI"])
fact["epu_news_apr2025"] = float(n.loc["2025-04-01", "EPU_news"])
fact["n_rec_months"] = int(S2["REC"].sum())
R["facts"] = fact
M("wtiMinS", f(fact["S2"]["wti_min"]))
M("wtiMinSMonth", month(fact["S2"]["wti_min_month"] + "-01"))
M("wtiMaxS", f(fact["S2"]["wti_max"]))
M("wtiMaxSMonth", month(fact["S2"]["wti_max_month"] + "-01"))
M("epuMaxS", f(fact["S2"]["epu_max"], 0))
M("epuMaxSMonth", month(fact["S2"]["epu_max_month"] + "-01"))
M("epuNewsAprFive", f(fact["epu_news_apr2025"], 0))
M("gprMaxS", f(fact["S2"]["gpr_max"], 0))
M("gprMaxSMonth", month(fact["S2"]["gpr_max_month"] + "-01"))
M("gprMaxNew", f(fact["S3"]["gpr_max"], 0))
M("gprMaxNewMonth", month(fact["S3"]["gpr_max_month"] + "-01"))
M("gpraMaxNew", f(fact["S3"]["gpra_max"], 0))
M("gpraMaxNewMonth", month(fact["S3"]["gpra_max_month"] + "-01"))
M("gprMarTwoTwo", f(fact["gpr_mar2022_2026vintage"], 0))
M("wtiFebSix", f(fact["wti_feb2026"]))
M("wtiMarFive", f(fact["wti_mar2025"]))
M("wtiAprFive", f(fact["wti_apr2025"]))
M("wtiMarSix", f(fact["wti_mar2026"]))
M("dwtiMarSix", pct(fact["dwti_mar2026"], 0))
M("dwtiAprFive", pct(fact["dwti_apr2025"], 0))
M("depuAprFive", pct(fact["depu_apr2025"], 0))
M("wtiMaxNew", f(fact["S3"]["wti_max"]))
M("wtiMaxNewMonth", month(fact["S3"]["wti_max_month"] + "-01"))
M("spreadLast", f(fact["S3"]["spread_last"]))
M("nRec", str(fact["n_rec_months"]))

# --------------------------------------------------------------------------- Figure 1: series
fig, ax = plt.subplots(4, 1, figsize=(6.3, 6.6), sharex=True)
rec = S2["REC"] > 0
blocks = []
start = None
for d_, r_ in rec.items():
    if r_ and start is None:
        start = d_
    if not r_ and start is not None:
        blocks.append((start, d_))
        start = None
if start is not None:
    blocks.append((start, rec.index[-1]))
ax[0].plot(S2.index, S2["WTI"], lw=0.9, color="k", label="WTI")
ax[0].plot(S2.index, S2["Brent"], lw=0.8, color="0.55", ls="--", label="Brent")
ax[0].legend(frameon=False, ncol=2, loc="upper left")
ax[0].set_ylabel("US\\$ per barrel")
ax[1].plot(S2.index, S2["EPU"], lw=0.9, color="k")
ax[1].set_ylabel("EPU index")
ax[2].plot(S2.index, S2["GPR"], lw=0.9, color="k")
ax[2].set_ylabel("GPR index")
ax[3].plot(S2.index, S2["RV_WTI"], lw=0.9, color="k")
ax[3].set_ylabel("WTI realized\nvolatility (%)")
ax[3].set_yscale("log")
for a in ax:
    for s, e in blocks:
        a.axvspan(s, e, color="0.85", lw=0)
    a.axvline(pd.Timestamp(END_ORIG), color="0.3", lw=0.7, ls=":")
fig.align_ylabels()
fig.savefig(FIG / "fig1_series.pdf")
plt.close(fig)


# --------------------------------------------------------------------------- Table 1: descriptive statistics
def describe(s):
    s = s.dropna()
    jb = stats.jarque_bera(s)
    return [s.mean(), s.median(), s.std(), s.min(), s.max(), stats.skew(s), stats.kurtosis(s, fisher=False),
            jb.statistic, jb.pvalue]


def fmt(x, nd=2):
    if abs(x) >= 1000:
        s_ = f"{x:,.0f}".replace(",", "{,}")
    elif x != 0 and abs(x) < 0.01:
        s_ = f"{x:.4f}"
    else:
        s_ = f"{x:.{nd}f}"
    return f"${s_}$"


rows = ["Mean", "Median", "Std.\\ dev.", "Min", "Max", "Skewness", "Kurtosis", "Jarque--Bera"]
R["desc"] = {}
with open(TAB / "tab1_descriptive.tex", "w") as fh:
    fh.write("\\begin{tabular}{l" + "r" * 6 + "}\n\\toprule\n & WTI & EPU & GPR & $\\Delta\\ln$WTI & "
             "$\\Delta\\ln$EPU & $\\Delta\\ln$GPR \\\\\n")
    for tag, s, title in [("S0", S0, "A. 2022 data, January 2000 -- March 2022"),
                          ("S2", S2, f"B. 2026 vintage, January 2000 -- {month(LAST)}")]:
        t = pd.DataFrame({c: describe(s[c]) for c in ["WTI", "EPU", "GPR", "dWTI", "dEPU", "dGPR"]})
        R["desc"][tag] = {c: dict(zip(["mean", "median", "sd", "min", "max", "skew", "kurt", "jb", "jb_p"],
                                      map(float, t[c]))) for c in t.columns}
        fh.write(f"\\midrule\n\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
        for i, r_ in enumerate(rows):
            vals = [fmt(t.iloc[i][c], 1 if r_ == "Jarque--Bera" else 3) for c in t.columns]
            fh.write(f"{r_} & " + " & ".join(vals) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
M("kurtWTIext", f(R["desc"]["S2"]["dWTI"]["kurt"], 1))
M("skewWTIext", f(R["desc"]["S2"]["dWTI"]["skew"], 2))
M("jbMinP", fp(max(R["desc"][k][c]["jb_p"] for k in ["S0", "S2"] for c in R["desc"][k])))

# --------------------------------------------------------------------------- Table 2: unit roots
R["unitroot"] = {}
lab = {"lnWTI": r"$\ln$ WTI", "lnEPU": r"$\ln$ EPU", "lnGPR": r"$\ln$ GPR", "dWTI": r"$\Delta\ln$ WTI",
       "dEPU": r"$\Delta\ln$ EPU", "dGPR": r"$\Delta\ln$ GPR", "lnRV": r"$\ln$ RV (WTI)"}
with open(TAB / "tab2_unitroot.tex", "w") as fh:
    fh.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{ADF} & \\multicolumn{2}{c}{Phillips--Perron}"
             " & \\multicolumn{2}{c}{KPSS} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
             "Series & stat. & $p$ & stat. & $p$ & stat. & $p$ \\\\\n")
    for tag, s, title, extra in [("S0", S0, "A. 2022 data, January 2000 -- March 2022", []),
                                 ("S2", S2, f"B. 2026 vintage, January 2000 -- {month(LAST)}", ["lnRV"])]:
        fh.write(f"\\midrule\n\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
        R["unitroot"][tag] = {}
        series = {"lnWTI": np.log(s["WTI"]), "lnEPU": np.log(s["EPU"]), "lnGPR": np.log(s["GPR"]),
                  "dWTI": s["dWTI"], "dEPU": s["dEPU"], "dGPR": s["dGPR"]}
        for e in extra:
            series[e] = s[e]
        for name, x in series.items():
            x = x.dropna()
            a, p_, k = ADF(x, trend="c", method="aic"), PhillipsPerron(x, trend="c"), KPSS(x, trend="c")
            R["unitroot"][tag][name] = {"adf": [float(a.stat), float(a.pvalue)], "pp": [float(p_.stat), float(p_.pvalue)],
                                        "kpss": [float(k.stat), float(k.pvalue)]}
            fh.write(f"{lab[name]} & ${a.stat:.2f}$ & {tp(a.pvalue)} & ${p_.stat:.2f}$ & {tp(p_.pvalue)} & "
                     f"${k.stat:.3f}$ & {tp(k.pvalue)} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
ur = R["unitroot"]
M("adfWTIo", f(ur["S0"]["lnWTI"]["adf"][1], 2))
M("ppWTIo", f(ur["S0"]["lnWTI"]["pp"][1], 2))
M("adfWTIe", f(ur["S2"]["lnWTI"]["adf"][1], 2))
M("ppWTIe", f(ur["S2"]["lnWTI"]["pp"][1], 2))
M("kpssWTIe", fp(ur["S2"]["lnWTI"]["kpss"][1]))
M("adfEPUe", fp(ur["S2"]["lnEPU"]["adf"][1]))
M("ppEPUe", fp(ur["S2"]["lnEPU"]["pp"][1]))
M("kpssEPUe", fp(ur["S2"]["lnEPU"]["kpss"][1]))
M("adfRVe", fp(ur["S2"]["lnRV"]["adf"][1]))
M("kpssRVe", fp(ur["S2"]["lnRV"]["kpss"][1]))

# --------------------------------------------------------------------------- Table 3: regressions, replication and extension
base = ["dEPU", "dGPR"]
m1 = fit(S0["rWTI"], S0[["rEPU", "rGPR"]], robust=False)
m2 = fit(S0["dWTI"], S0[base])
m3 = fit(S1["dWTI"], S1[base])
m4 = fit(S2["dWTI"], S2[base])
X5 = pd.concat([S2[base], lagged(S2, ["dWTI", "dEPU", "dGPR"])], axis=1)
m5 = fit(S2["dWTI"], X5)
m6 = fit(S3["dWTI"], S3[base])
X5o = pd.concat([S0[base], lagged(S0, ["dWTI", "dEPU", "dGPR"])], axis=1)
m5o = fit(S0["dWTI"], X5o)
models = {"m1": m1, "m2": m2, "m3": m3, "m4": m4, "m5": m5, "m6": m6, "m5o": m5o}
R["ols"] = {k: {"coef": coefs(m), "r2": float(m.rsquared), "nobs": int(m.nobs)} for k, m in models.items()}


def cell(m, k):
    if k is None or k not in m.params.index:
        return "", ""
    return f"${m.params[k]:.3f}{stars(m.pvalues[k])}$", f"$({m.bse[k]:.3f})$"


def write_table(path, cols, rowspec, header_lines, extra_rows=()):
    with open(path, "w") as fh:
        fh.write("\\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\n")
        for hl in header_lines:
            fh.write(hl + " \\\\\n")
        fh.write("\\midrule\n")
        for label, keys in rowspec:
            cells = [cell(m, k) for m, k in zip(cols, keys)]
            if all(c[0] == "" for c in cells):
                continue
            fh.write(f"{label} & " + " & ".join(c[0] for c in cells) + " \\\\\n")
            fh.write(" & " + " & ".join(c[1] for c in cells) + " \\\\\n")
        fh.write("\\midrule\n")
        for label, vals in extra_rows:
            fh.write(f"{label} & " + " & ".join(vals) + " \\\\\n")
        fh.write(f"$R^2$ & " + " & ".join(f"{m.rsquared:.3f}" for m in cols) + " \\\\\n")
        fh.write("Observations & " + " & ".join(str(int(m.nobs)) for m in cols) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")


write_table(TAB / "tab3_ols.tex", [m1, m2, m3, m4, m5, m6],
            [("Constant", ["const"] * 6),
             ("EPU change", ["rEPU", "dEPU", "dEPU", "dEPU", "dEPU", "dEPU"]),
             ("GPR change", ["rGPR", "dGPR", "dGPR", "dGPR", "dGPR", "dGPR"]),
             ("WTI change, $t-1$", [None, None, None, None, "dWTI_l1", None]),
             ("EPU change, $t-1$", [None, None, None, None, "dEPU_l1", None]),
             ("GPR change, $t-1$", [None, None, None, None, "dGPR_l1", None])],
            [" & (1) & (2) & (3) & (4) & (5) & (6)",
             "Data & 2022 & 2022 & 2026 & 2026 & 2026 & 2026",
             "Sample & 2000--22:03 & 2000--22:03 & 2000--22:03 & 2000--" + LAST.strftime("%y:%m") +
             " & 2000--" + LAST.strftime("%y:%m") + " & 22:04--" + LAST.strftime("%y:%m"),
             "Changes; s.e. & simple; OLS & log; HAC & log; HAC & log; HAC & log; HAC & log; HAC"])


def b(m, k, nd=3):
    return f(m.params[k], nd)


def pv(m, k):
    return fp(m.pvalues[k])


M("bEPUrep", b(m1, "rEPU")); M("pEPUrep", pv(m1, "rEPU"))
M("bEPUo", b(m2, "dEPU")); M("pEPUo", pv(m2, "dEPU"))
M("bGPRo", b(m2, "dGPR")); M("pGPRo", pv(m2, "dGPR"))
M("bEPUv", b(m3, "dEPU")); M("pEPUv", pv(m3, "dEPU"))
M("bGPRv", b(m3, "dGPR")); M("pGPRv", pv(m3, "dGPR"))
M("bEPUe", b(m4, "dEPU")); M("pEPUe", pv(m4, "dEPU"))
M("bGPRe", b(m4, "dGPR")); M("pGPRe", pv(m4, "dGPR"))
M("rsqe", f(m4.rsquared, 3))
M("bEPUel", b(m5, "dEPU")); M("pEPUel", pv(m5, "dEPU"))
M("bEPUlagel", b(m5, "dEPU_l1")); M("pEPUlagel", pv(m5, "dEPU_l1"))
M("bGPRlagel", b(m5, "dGPR_l1")); M("pGPRlagel", pv(m5, "dGPR_l1"))
M("bWTIlagel", b(m5, "dWTI_l1", 2)); M("pWTIlagel", pv(m5, "dWTI_l1"))
M("rsqel", f(m5.rsquared, 3))
M("bEPUlago", b(m5o, "dEPU_l1")); M("pEPUlago", pv(m5o, "dEPU_l1"))
M("bEPUn", b(m6, "dEPU")); M("pEPUn", pv(m6, "dEPU"))
M("bGPRn", b(m6, "dGPR")); M("pGPRn", pv(m6, "dGPR"))
M("nobsn", str(int(m6.nobs)))

# --------------------------------------------------------------------------- Table 5: robustness
assert HAVE_VIX, "run fetch_data.py first: data/vix_monthly.csv is needed"
macro = ["dIP", "dCORE", "dIGREA"]
covid = pd.date_range("2020-03-01", "2020-06-01", freq="MS")
r1 = fit(S2["dWTI"], S2[base + macro])
r2 = fit(S2["dWTI"], S2[base + ["dVIX"]])
r3 = fit(S2["dWTI"], S2[base + macro + ["dVIX"]])
r4 = fit(S2["dWTI"], S2[base], drop=covid)
r5 = fit(S2["dWTI"], S2[["dEPU_news", "dGPR"]].rename(columns={"dEPU_news": "dEPU"}))
r6 = fit(S2["dBrent"], S2[base])
r_lagvix = fit(S2["dWTI"], pd.concat([S2[base], lagged(S2, ["dVIX"])], axis=1))
r_vix_o = fit(S1["dWTI"], S1[base + ["dVIX"]])
r_vix_n = fit(S3["dWTI"], S3[base + ["dVIX"]])
r_br_n = fit(S3["dBrent"], S3[base])
rob = {"macro": r1, "vix": r2, "macro_vix": r3, "excl_covid": r4, "epu_news": r5, "brent": r6,
       "lagged_vix": r_lagvix, "vix_2000_2022": r_vix_o, "vix_post2022": r_vix_n, "brent_post2022": r_br_n}
R["robust"] = {k: {"coef": coefs(m), "r2": float(m.rsquared), "nobs": int(m.nobs)} for k, m in rob.items()}
R["corr_dEPU_dVIX"] = float(S2["dEPU"].corr(S2["dVIX"]))
write_table(TAB / "tab5_robust.tex", [r1, r2, r3, r4, r5, r6],
            [("EPU change", ["dEPU"] * 6),
             ("GPR change", ["dGPR"] * 6),
             ("Industrial production growth", ["dIP", None, "dIP", None, None, None]),
             ("Core inflation", ["dCORE", None, "dCORE", None, None, None]),
             ("Global real activity, change", ["dIGREA", None, "dIGREA", None, None, None]),
             ("VIX change", [None, "dVIX", "dVIX", None, None, None])],
            [" & (1) & (2) & (3) & (4) & (5) & (6)",
             " & Macro & VIX & Macro & Excl.\\ & News- & Brent",
             " & controls & & and VIX & Mar--Jun & based & ",
             " & & & & 2020 & EPU & "])
M("bEPUmac", b(r1, "dEPU")); M("pEPUmac", pv(r1, "dEPU"))
M("bGPRmac", b(r1, "dGPR")); M("pGPRmac", pv(r1, "dGPR"))
M("bEPUvix", b(r2, "dEPU")); M("pEPUvix", pv(r2, "dEPU"))
M("bVIXvix", b(r2, "dVIX")); M("pVIXvix", pv(r2, "dVIX"))
M("bEPUall", b(r3, "dEPU")); M("pEPUall", pv(r3, "dEPU"))
M("bGPRall", b(r3, "dGPR")); M("pGPRall", pv(r3, "dGPR"))
M("nobsctrl", str(int(r3.nobs)))
M("bEPUcov", b(r4, "dEPU")); M("pEPUcov", pv(r4, "dEPU"))
M("bGPRcov", b(r4, "dGPR")); M("pGPRcov", pv(r4, "dGPR"))
M("bEPUnews", b(r5, "dEPU")); M("pEPUnews", pv(r5, "dEPU"))
M("bEPUbr", b(r6, "dEPU")); M("pEPUbr", pv(r6, "dEPU"))
M("bGPRbr", b(r6, "dGPR")); M("pGPRbr", pv(r6, "dGPR"))
M("bEPUlagvix", b(r_lagvix, "dEPU")); M("pEPUlagvix", pv(r_lagvix, "dEPU"))
M("bEPUvixo", b(r_vix_o, "dEPU")); M("pEPUvixo", pv(r_vix_o, "dEPU"))
M("bEPUvixn", b(r_vix_n, "dEPU")); M("pEPUvixn", pv(r_vix_n, "dEPU"))
M("bGPRbrn", b(r_br_n, "dGPR")); M("pGPRbrn", pv(r_br_n, "dGPR"))
M("corrEPUVIX", f(R["corr_dEPU_dVIX"]))

# does the EPU coefficient given the VIX differ after March 2022? fully interacted model
Xv = S2[base + ["dVIX"]].copy()
Xv["POST"] = S2["POST"]
for c in base + ["dVIX"]:
    Xv[c + "_POST"] = S2[c] * S2["POST"]
r_vix_int = fit(S2["dWTI"], Xv)
R["robust"]["vix_post_interacted"] = {"coef": coefs(r_vix_int), "nobs": int(r_vix_int.nobs)}
M("bEPUvixInt", b(r_vix_int, "dEPU_POST")); M("pEPUvixInt", pv(r_vix_int, "dEPU_POST"))


# sensitivity of the GPR p-values to the covariance estimator (t distribution with HAC, HC3)
def gpr_p_variants(y, X):
    d_ = pd.concat([y.rename("y"), X], axis=1).dropna()
    Xc = sm.add_constant(d_.drop(columns="y"))
    return {"hac_t": float(sm.OLS(d_["y"], Xc).fit(cov_type="HAC", cov_kwds={"maxlags": 6}, use_t=True).pvalues["dGPR"]),
            "hc3": float(sm.OLS(d_["y"], Xc).fit(cov_type="HC3").pvalues["dGPR"])}


R["robust"]["gpr_p_variants"] = {"brent": gpr_p_variants(S2["dBrent"], S2[base]),
                                  "macro_vix": gpr_p_variants(S2["dWTI"], S2[base + macro + ["dVIX"]])}
M("pGPRbrT", fp(R["robust"]["gpr_p_variants"]["brent"]["hac_t"]))
M("pGPRbrHC", fp(R["robust"]["gpr_p_variants"]["brent"]["hc3"]))
M("pGPRallHC", fp(R["robust"]["gpr_p_variants"]["macro_vix"]["hc3"]))

# --------------------------------------------------------------------------- Table 6: state dependence
Xs = S2[base].copy()
Xs["REC"] = S2["REC"]
Xs["dEPU_REC"] = S2["dEPU"] * S2["REC"]
Xs["dGPR_REC"] = S2["dGPR"] * S2["REC"]
s1 = fit(S2["dWTI"], Xs)
Xp = S2[base].copy()
Xp["POST"] = S2["POST"]
Xp["dEPU_POST"] = S2["dEPU"] * S2["POST"]
Xp["dGPR_POST"] = S2["dGPR"] * S2["POST"]
s2 = fit(S2["dWTI"], Xp)
s3 = fit(S2["dWTI"], S2[["dEPU", "dGPR_acts", "dGPR_threats"]])
s3b = fit(S2["dBrent"], S2[["dEPU", "dGPR_acts", "dGPR_threats"]])


def lincomb(m, a, b_):
    t = m.t_test(f"{a} + {b_} = 0")
    return float(np.squeeze(t.effect)), float(np.squeeze(t.sd)), float(np.squeeze(t.pvalue))


st = {"rec": {"coef": coefs(s1), "epu_in_rec": lincomb(s1, "dEPU", "dEPU_REC"),
              "gpr_in_rec": lincomb(s1, "dGPR", "dGPR_REC"), "nobs": int(s1.nobs),
              "joint_p": float(s1.wald_test("dEPU_REC = 0, dGPR_REC = 0", use_f=True, scalar=True).pvalue)},
      "post": {"coef": coefs(s2), "epu_post": lincomb(s2, "dEPU", "dEPU_POST"),
               "gpr_post": lincomb(s2, "dGPR", "dGPR_POST"), "nobs": int(s2.nobs),
               "joint_p": float(s2.wald_test("dEPU_POST = 0, dGPR_POST = 0", use_f=True, scalar=True).pvalue)},
      "acts_threats": {"coef": coefs(s3), "nobs": int(s3.nobs), "r2": float(s3.rsquared)},
      "acts_threats_brent": {"coef": coefs(s3b), "nobs": int(s3b.nobs), "r2": float(s3b.rsquared)}}
R["state"] = st


def lc_cells(t):
    return f"${t[0]:.3f}{stars(t[2])}$", f"$({t[1]:.3f})$"


with open(TAB / "tab6_state.tex", "w") as fh:
    fh.write("\\begin{tabular}{lccc}\n\\toprule\n & (1) NBER & (2) After & (3) GPR acts \\\\\n"
             " & recessions & March 2022 & and threats \\\\\n\\midrule\n")
    for label, k1, k2, k3 in [("EPU change", "dEPU", "dEPU", "dEPU"), ("GPR change", "dGPR", "dGPR", None),
                              ("GPR acts, change", None, None, "dGPR_acts"),
                              ("GPR threats, change", None, None, "dGPR_threats"),
                              ("$D_t$", "REC", "POST", None), ("EPU change $\\times D_t$", "dEPU_REC", "dEPU_POST", None),
                              ("GPR change $\\times D_t$", "dGPR_REC", "dGPR_POST", None)]:
        c1, c2, c3 = cell(s1, k1), cell(s2, k2), cell(s3, k3)
        fh.write(f"{label} & {c1[0]} & {c2[0]} & {c3[0]} \\\\\n & {c1[1]} & {c2[1]} & {c3[1]} \\\\\n")
    fh.write("\\midrule\n")
    a1, a2 = lc_cells(st["rec"]["epu_in_rec"]), lc_cells(st["post"]["epu_post"])
    fh.write(f"EPU effect when $D_t=1$ & {a1[0]} & {a2[0]} & \\\\\n & {a1[1]} & {a2[1]} & \\\\\n")
    a1, a2 = lc_cells(st["rec"]["gpr_in_rec"]), lc_cells(st["post"]["gpr_post"])
    fh.write(f"GPR effect when $D_t=1$ & {a1[0]} & {a2[0]} & \\\\\n & {a1[1]} & {a2[1]} & \\\\\n")
    fh.write(f"Interactions jointly zero, $p$ & {st['rec']['joint_p']:.3f} & {st['post']['joint_p']:.3f} & \\\\\n")
    fh.write(f"$R^2$ & {s1.rsquared:.3f} & {s2.rsquared:.3f} & {s3.rsquared:.3f} \\\\\n"
             f"Observations & {int(s1.nobs)} & {int(s2.nobs)} & {int(s3.nobs)} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
M("bActs", b(s3, "dGPR_acts")); M("pActs", pv(s3, "dGPR_acts"))
M("bThreats", b(s3, "dGPR_threats")); M("pThreats", pv(s3, "dGPR_threats"))
M("bActsBr", b(s3b, "dGPR_acts")); M("pActsBr", pv(s3b, "dGPR_acts"))
M("bThreatsBr", b(s3b, "dGPR_threats")); M("pThreatsBr", pv(s3b, "dGPR_threats"))
# test that threats and acts have the same coefficient
st["acts_threats"]["p_equal"] = float(np.squeeze(s3.t_test("dGPR_threats - dGPR_acts = 0").pvalue))
st["acts_threats_brent"]["p_equal"] = float(np.squeeze(s3b.t_test("dGPR_threats - dGPR_acts = 0").pvalue))
M("pThrActs", fp(st["acts_threats"]["p_equal"]))
M("pThrActsBr", fp(st["acts_threats_brent"]["p_equal"]))
M("bEPUexp", b(s1, "dEPU")); M("pEPUexp", pv(s1, "dEPU"))
M("bEPUrec", f(st["rec"]["epu_in_rec"][0], 3)); M("pEPUrec", fp(st["rec"]["epu_in_rec"][2]))
M("pEPUrecInt", pv(s1, "dEPU_REC"))
M("bGPRrec", f(st["rec"]["gpr_in_rec"][0], 3)); M("pGPRrec", fp(st["rec"]["gpr_in_rec"][2]))
M("pRecJoint", fp(st["rec"]["joint_p"]))
M("bEPUpost", f(st["post"]["epu_post"][0], 3)); M("pEPUpost", fp(st["post"]["epu_post"][2]))
M("bGPRpost", f(st["post"]["gpr_post"][0], 3)); M("pGPRpost", fp(st["post"]["gpr_post"][2]))
M("bGPRpre", b(s2, "dGPR")); M("pGPRpre", pv(s2, "dGPR"))
M("bEPUpre", b(s2, "dEPU")); M("pEPUpre", pv(s2, "dEPU"))
M("pGPRpostInt", pv(s2, "dGPR_POST"))
M("pPostJoint", fp(st["post"]["joint_p"]))


# --------------------------------------------------------------------------- Table 4: Granger causality
def granger(y, x, lag):
    d_ = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    res = grangercausalitytests(d_[["y", "x"]], maxlag=[lag])
    F, p = res[lag][0]["ssr_ftest"][:2]
    X = pd.concat([d_["y"].shift(i).rename(f"y{i}") for i in range(1, lag + 1)] +
                  [d_["x"].shift(i).rename(f"x{i}") for i in range(1, lag + 1)], axis=1)
    m = sm.OLS(d_["y"], sm.add_constant(X), missing="drop").fit(cov_type="HC3")
    w = m.wald_test(", ".join(f"x{i} = 0" for i in range(1, lag + 1)), use_f=True, scalar=True)
    return float(F), float(p), float(w.pvalue)


pretty = {"dWTI": "WTI", "dEPU": "EPU", "dGPR": "GPR"}
R["granger"] = {}
with open(TAB / "tab4_granger.tex", "w") as fh:
    fh.write("\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{3}{c}{Lag selected by AIC}"
             " & \\multicolumn{3}{c}{Lag selected by BIC} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
             "Null hypothesis & lag & $p$ ($F$) & $p$ (HC3) & lag & $p$ ($F$) & $p$ (HC3) \\\\\n")
    for tag, s, title in [("S0", S0, "A. 2022 data, January 2000 -- March 2022"),
                          ("S2", S2, f"B. 2026 vintage, January 2000 -- {month(LAST)}")]:
        fh.write(f"\\midrule\n\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
        R["granger"][tag] = {}
        for xname, yname in [("dEPU", "dWTI"), ("dGPR", "dWTI"), ("dWTI", "dEPU"), ("dWTI", "dGPR")]:
            dd = s[[yname, xname]].dropna()
            sel = VAR(dd).select_order(maxlags=12)
            out = {}
            for crit, lag in [("aic", max(1, int(sel.aic))), ("bic", max(1, int(sel.bic)))]:
                out[crit] = [lag, *granger(s[yname], s[xname], lag)]
            R["granger"][tag][f"{xname}->{yname}"] = out
            a, c = out["aic"], out["bic"]
            fh.write(f"{pretty[xname]} $\\nrightarrow$ {pretty[yname]} & {a[0]} & {tp(a[2])} & {tp(a[3])} & "
                     f"{c[0]} & {tp(c[2])} & {tp(c[3])} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
R["granger_2022_replication"] = {
    "EPU->WTI(3)": list(granger(S0["rWTI"], S0["rEPU"], 3)),
    "GPR->WTI(3)": list(granger(S0["rWTI"], S0["rGPR"], 3)),
    "WTI->GPR(1)": list(granger(S0["rGPR"], S0["rWTI"], 1))}
G = R["granger"]
for tag, sfx in [("S0", "o"), ("S2", "e")]:
    for key, nm in [("dEPU->dWTI", "EW"), ("dGPR->dWTI", "GW"), ("dWTI->dEPU", "WE"), ("dWTI->dGPR", "WG")]:
        for crit, cn in [("aic", "A"), ("bic", "B")]:
            r_ = G[tag][key][crit]
            M(f"g{nm}{cn}{sfx}lag", str(r_[0]))
            M(f"g{nm}{cn}{sfx}", fp(r_[2]))
            M(f"g{nm}{cn}{sfx}hc", fp(r_[3]))
gr = R["granger_2022_replication"]
M("gRepEW", fp(gr["EPU->WTI(3)"][1])); M("gRepGW", fp(gr["GPR->WTI(3)"][1])); M("gRepWG", fp(gr["WTI->GPR(1)"][1]))

# --------------------------------------------------------------------------- Figure 5: rolling correlations
roll = pd.DataFrame({"EPU": S2["dWTI"].rolling(36).corr(S2["dEPU"]),
                     "GPR": S2["dWTI"].rolling(36).corr(S2["dGPR"])})
fig, ax = plt.subplots(figsize=(6.3, 2.4))
ax.plot(roll.index, roll["EPU"], lw=1, color="k", label="WTI–EPU")
ax.plot(roll.index, roll["GPR"], lw=1, color="0.55", ls="--", label="WTI–GPR")
ax.axhline(0, color="0.3", lw=0.5)
ax.axvline(pd.Timestamp(END_ORIG), color="0.3", lw=0.7, ls=":")
ax.set_ylabel("36-month correlation")
ax.legend(frameon=False, ncol=2, loc="lower left")
fig.savefig(FIG / "fig5_rolling.pdf")
plt.close(fig)
R["roll"] = {k: {"min": float(roll[k].min()), "min_date": roll[k].idxmin().strftime("%Y-%m"),
                 "max": float(roll[k].max()), "max_date": roll[k].idxmax().strftime("%Y-%m"),
                 "mean": float(roll[k].mean()), "last": float(roll[k].iloc[-1])} for k in roll}
R["corr_full"] = {tag: {"EPU": float(s["dWTI"].corr(s["dEPU"])), "GPR": float(s["dWTI"].corr(s["dGPR"]))}
                  for tag, s in {"S0": S0, "S2": S2, "S3": S3}.items()}
for k in ["EPU", "GPR"]:
    M(f"roll{k}min", f(R["roll"][k]["min"])); M(f"roll{k}minDate", month(R["roll"][k]["min_date"] + "-01"))
    M(f"roll{k}max", f(R["roll"][k]["max"])); M(f"roll{k}maxDate", month(R["roll"][k]["max_date"] + "-01"))
    M(f"roll{k}mean", f(R["roll"][k]["mean"])); M(f"roll{k}last", f(R["roll"][k]["last"]))
    M(f"corr{k}e", f(R["corr_full"]["S2"][k])); M(f"corr{k}n", f(R["corr_full"]["S3"][k]))
    M(f"corr{k}o", f(R["corr_full"]["S0"][k]))

# --------------------------------------------------------------------------- Table 7: realized volatility
v_rows = {}
for tag, s in {"S1": S1, "S2": S2}.items():
    X = pd.concat([s[["lnRV"]].shift(1).add_suffix("_l1"), s[["lnEPU", "lnGPR"]].shift(1).add_suffix("_l1")], axis=1)
    v_rows[tag] = fit(s["lnRV"], X)
if HAVE_VIX:
    X = pd.concat([S2[["lnRV", "lnEPU", "lnGPR", "lnVIX"]].shift(1).add_suffix("_l1")], axis=1)
    v_rows["S2vix"] = fit(S2["lnRV"], X)
Xb = S2[["lnRVb", "lnEPU", "lnGPR"]].shift(1).add_suffix("_l1").rename(columns={"lnRVb_l1": "lnRV_l1"})
v_rows["S2brent"] = fit(S2["lnRVb"], Xb)
Xc = S2[["dEPU", "dGPR"]].copy()
v_rows["S2chg"] = fit(S2["lnRV"].diff(), Xc)
R["vol"] = {}
for k, m in v_rows.items():
    d_ = {"coef": coefs(m), "r2": float(m.rsquared), "nobs": int(m.nobs)}
    if "lnRV_l1" in m.params.index:
        rho = m.params["lnRV_l1"]
        d_["lr_epu"] = float(m.params["lnEPU_l1"] / (1 - rho))
        d_["lr_gpr"] = float(m.params["lnGPR_l1"] / (1 - rho))
    R["vol"][k] = d_
vcols = [v_rows["S1"], v_rows["S2"]] + ([v_rows["S2vix"]] if HAVE_VIX else []) + [v_rows["S2brent"], v_rows["S2chg"]]
nv = len(vcols)
write_table(TAB / "tab7_vol.tex", vcols,
            [("$\\ln$ RV, $t-1$", ["lnRV_l1"] * (nv - 1) + [None]),
             ("$\\ln$ EPU, $t-1$", ["lnEPU_l1"] * (nv - 1) + [None]),
             ("$\\ln$ GPR, $t-1$", ["lnGPR_l1"] * (nv - 1) + [None]),
             ("$\\ln$ VIX, $t-1$", [None, None] + (["lnVIX_l1"] if HAVE_VIX else []) + [None, None]),
             ("$\\Delta\\ln$ EPU, $t$", [None] * (nv - 1) + ["dEPU"]),
             ("$\\Delta\\ln$ GPR, $t$", [None] * (nv - 1) + ["dGPR"])],
            [" & " + " & ".join(f"({i + 1})" for i in range(nv)),
             "Dependent & " + " & ".join(["$\\ln$ RV WTI", "$\\ln$ RV WTI"] + (["$\\ln$ RV WTI"] if HAVE_VIX else []) +
                                         ["$\\ln$ RV Brent", "$\\Delta\\ln$ RV WTI"]),
             "Sample & " + " & ".join(["2000--22:03"] + ["2000--" + LAST.strftime("%y:%m")] * (nv - 1))])
vo = R["vol"]
M("vEPUo", f(vo["S1"]["coef"]["lnEPU_l1"][0], 3)); M("vpEPUo", fp(vo["S1"]["coef"]["lnEPU_l1"][2]))
M("vGPRo", f(vo["S1"]["coef"]["lnGPR_l1"][0], 3)); M("vpGPRo", fp(vo["S1"]["coef"]["lnGPR_l1"][2]))
M("vEPUe", f(vo["S2"]["coef"]["lnEPU_l1"][0], 3)); M("vpEPUe", fp(vo["S2"]["coef"]["lnEPU_l1"][2]))
M("vGPRe", f(vo["S2"]["coef"]["lnGPR_l1"][0], 3)); M("vpGPRe", fp(vo["S2"]["coef"]["lnGPR_l1"][2]))
M("vRhoe", f(vo["S2"]["coef"]["lnRV_l1"][0], 2))
M("vLRepue", f(vo["S2"]["lr_epu"], 2)); M("vLRgpre", f(vo["S2"]["lr_gpr"], 2))
if HAVE_VIX:
    M("vEPUvix", f(vo["S2vix"]["coef"]["lnEPU_l1"][0], 3)); M("vpEPUvix", fp(vo["S2vix"]["coef"]["lnEPU_l1"][2]))
    M("vGPRvix", f(vo["S2vix"]["coef"]["lnGPR_l1"][0], 3)); M("vpGPRvix", fp(vo["S2vix"]["coef"]["lnGPR_l1"][2]))
    M("vVIX", f(vo["S2vix"]["coef"]["lnVIX_l1"][0], 3)); M("vpVIX", fp(vo["S2vix"]["coef"]["lnVIX_l1"][2]))
M("vEPUbr", f(vo["S2brent"]["coef"]["lnEPU_l1"][0], 3)); M("vpEPUbr", fp(vo["S2brent"]["coef"]["lnEPU_l1"][2]))
M("vGPRbr", f(vo["S2brent"]["coef"]["lnGPR_l1"][0], 3)); M("vpGPRbr", fp(vo["S2brent"]["coef"]["lnGPR_l1"][2]))
M("vcEPU", f(vo["S2chg"]["coef"]["dEPU"][0], 3)); M("vcpEPU", fp(vo["S2chg"]["coef"]["dEPU"][2]))
M("vcGPR", f(vo["S2chg"]["coef"]["dGPR"][0], 3)); M("vcpGPR", fp(vo["S2chg"]["coef"]["dGPR"][2]))

# --------------------------------------------------------------------------- wavelet coherence
MOR = pycwt.Morlet(6)
DT, DJ, S0W = 1.0, 1 / 12, 2.0
J = int(np.log2(64 / S0W) / DJ)
BANDS = {"2-8": (2, 8), "8-16": (8, 16), "16-32": (16, 32), "32-66": (32, np.inf)}
EPIS = {"2000-2004": ("2000-01", "2004-12"), "2007-2010": ("2007-01", "2010-12"),
        "2014-2017": ("2014-01", "2017-12"), "2018-2021": ("2018-01", "2021-12"),
        "2022-2023": ("2022-01", "2023-12"), "2024-2026": ("2024-01", "2026-12")}


def cwt(x):
    x = np.asarray(x, float)
    x = (x - x.mean()) / x.std()
    W, sj, freq, coi, _, _ = pycwt.cwt(x, DT, dj=DJ, s0=S0W, J=J, wavelet=MOR)
    return W, sj, freq, coi


def smooth(Z, sj):
    return MOR.smooth(Z / sj[:, None], DT, DJ, sj)


class Spec:
    """Smoothed auto- and cross-wavelet spectra of a set of series."""

    def __init__(self, data, pre=None):
        self.W = dict(pre or {})
        for k, x in data.items():
            self.W[k], self.sj, self.freq, self.coi = cwt(x)
        self.cache = {}

    def S(self, a, b_):
        key = (a, b_)
        if key not in self.cache:
            if a == b_:
                self.cache[key] = smooth(np.abs(self.W[a]) ** 2, self.sj).real
            elif (b_, a) in self.cache:
                self.cache[key] = self.cache[(b_, a)].conj()
            else:
                self.cache[key] = smooth(self.W[a] * self.W[b_].conj(), self.sj)
        return self.cache[key]

    def rho(self, a, b_):
        return self.S(a, b_) / np.sqrt(self.S(a, a) * self.S(b_, b_))

    def coherency(self, x, y, z=None):
        r = self.rho(x, y)
        if z is None:
            return r
        rxz, rzy = self.rho(x, z), self.rho(z, y)
        return (r - rxz * rzy) / np.sqrt((1 - np.abs(rxz) ** 2) * (1 - np.abs(rzy) ** 2))


def ar1_surrogate(rng, g, nobs, burn=300):
    e = rng.standard_normal(nobs + burn)
    return signal.lfilter([1.0], [1.0, -g], e)[burn:]


def standardise(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def wavelet_block(data, configs, seed):
    """Observed coherence, per-scale 95% thresholds from AR(1) surrogates (pass 1) and the null
    distribution of the significant share of the time-frequency plane (pass 2, independent draws).
    For a partial coherence x-y given z, the surrogates are conditional: z is kept as observed, and
    x and y are each rebuilt as their contemporaneous linear projection on z plus an AR(1) residual
    with the autocorrelation and variance of the observed residual. The null hypothesis is then that
    x and y are unrelated once their common dependence on z is accounted for. These conditional
    draws use their own random stream, so the bivariate results do not depend on them."""
    obs = Spec(data)
    nobs = len(next(iter(data.values())))
    period = 1 / obs.freq
    inside = period[:, None] <= obs.coi[None, :]
    g = {k: float(pycwt.ar1(standardise(x))[0]) for k, x in data.items()}
    cond = {}
    for c, (x, y, z) in configs.items():
        if z is None:
            continue
        zs = standardise(data[z])
        par = {}
        for v in (x, y):
            xv = standardise(data[v])
            beta = float(np.dot(zs, xv) / np.dot(zs, zs))
            e = xv - beta * zs
            par[v] = (beta, float(pycwt.ar1(standardise(e))[0]), float(e.std()))
        cond[c] = (zs, par)
    rng_c = np.random.default_rng(seed + 1000)

    def draw(c, sp):
        x, y, z = configs[c]
        if z is None:
            return sp
        zs, par = cond[c]
        new = {}
        for v in (x, y):
            beta, ge, se = par[v]
            u = ar1_surrogate(rng_c, ge, nobs)
            new[v] = beta * zs + se * u / u.std()
        return Spec(new, pre={z: obs.W[z]})

    nb = 2000
    hist = {c: np.zeros((len(period), nb)) for c in configs}
    rng = np.random.default_rng(seed)
    for _ in range(N_MC):
        sp = Spec({k: ar1_surrogate(rng, g[k], nobs) for k in data})
        for c, (x, y, z) in configs.items():
            r2 = np.abs(draw(c, sp).coherency(x, y, z)) ** 2
            idx_ = np.minimum((r2 * nb).astype(int), nb - 1)
            for s in range(len(period)):
                hist[c][s] += np.bincount(idx_[s, inside[s]], minlength=nb)
    thr = {}
    for c in configs:
        cum = hist[c].cumsum(axis=1)
        tot = cum[:, -1:]
        thr[c] = np.where(tot[:, 0] > 0, (np.argmax(cum >= 0.95 * tot, axis=1) + 1) / nb, np.inf)
    bmask = {bn: (period >= lo) & (period < hi) for bn, (lo, hi) in BANDS.items()}
    null = {c: {"total": np.zeros(N_MC), **{bn: np.zeros(N_MC) for bn in BANDS}} for c in configs}
    for k_ in range(N_MC):
        sp = Spec({k: ar1_surrogate(rng, g[k], nobs) for k in data})
        for c, (x, y, z) in configs.items():
            sig = (np.abs(draw(c, sp).coherency(x, y, z)) ** 2 > thr[c][:, None]) & inside
            null[c]["total"][k_] = sig.sum() / inside.sum()
            for bn, m in bmask.items():
                null[c][bn][k_] = sig[m].sum() / max(1, inside[m].sum())
    out = {}
    for c, (x, y, z) in configs.items():
        rc = obs.coherency(x, y, z)
        r2 = np.abs(rc) ** 2
        ph = np.angle(rc)
        sig = (r2 > thr[c][:, None]) & inside
        out[c] = {"R2": r2, "phase": ph, "sig": sig, "thr": thr[c], "null": null[c]}
    return obs, period, inside, out, g


def wti_leads(a):
    # phase = phase(WTI) - phase(other), calibrated below: (0, pi/2) in phase and WTI leads;
    # (-pi, -pi/2) anti-phase and WTI leads; (-pi/2, 0) in phase, other leads; (pi/2, pi) anti-phase, other leads
    return ((a > 0) & (a < np.pi / 2)) | (a < -np.pi / 2)


def lead_months(a, per):
    """Lead of oil over the other series, in months (negative: the other series leads). The phase is
    first brought back to (-pi/2, pi/2) by removing the anti-phase half cycle, then converted into
    time at the period of the cell: lead = phase / (2 pi) x period."""
    a = np.where(np.abs(a) > np.pi / 2, a - np.pi * np.sign(a), a)
    return a / (2 * np.pi) * per


def holm(ps):
    """Holm-adjusted p-values for a family of tests."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return [float(v) for v in adj]


def summarise(res, period, inside, dates):
    sig, ph, r2 = res["sig"], res["phase"], res["R2"]
    s = {"share_sig": float(sig.sum() / inside.sum()), "n_sig": int(sig.sum())}
    nl = res["null"]
    s["p_global"] = float((1 + np.sum(nl["total"] >= s["share_sig"])) / (1 + N_MC))
    s["null_median"] = float(np.median(nl["total"]))
    s["null_q95"] = float(np.quantile(nl["total"], 0.95))
    sub = ph[sig]
    s["antiphase"] = float(np.mean(np.abs(sub) > np.pi / 2)) if sub.size else None
    s["wti_leads"] = float(np.mean(wti_leads(sub))) if sub.size else None
    s["bands"] = {}
    for bn, (lo, hi) in BANDS.items():
        m = (period >= lo) & (period < hi)
        share = float(sig[m].sum() / max(1, inside[m].sum()))
        p_ = float((1 + np.sum(nl[bn] >= share)) / (1 + N_MC))
        sb = ph[m][sig[m]]
        yrs = sorted({dates[j].year for j in range(len(dates)) if sig[m, j].any()})
        s["bands"][bn] = {"share": share, "p": p_, "n": int(sb.size), "years": yrs,
                          "antiphase": float(np.mean(np.abs(sb) > np.pi / 2)) if sb.size else None,
                          "wti_leads": float(np.mean(wti_leads(sb))) if sb.size else None}
    # Holm correction across the bands of the map
    for bn, ph_ in zip(BANDS, holm([s["bands"][bn]["p"] for bn in BANDS])):
        s["bands"][bn]["p_holm"] = ph_
    s["episodes"] = {}
    for en, (a, b_) in EPIS.items():
        mt = np.asarray((dates >= a) & (dates <= b_ + "-28"))
        if not mt.any():
            continue
        cells_all = inside[:, mt].sum()
        ep = {"share": float(sig[:, mt].sum() / max(1, cells_all)), "bands": {}}
        sa = ph[:, mt][sig[:, mt]]
        if sa.size:
            ep["all"] = {"n": int(sa.size), "antiphase": float(np.mean(np.abs(sa) > np.pi / 2)),
                         "wti_leads": float(np.mean(wti_leads(sa)))}
        for bn, (lo, hi) in BANDS.items():
            m = (period >= lo) & (period < hi)
            cells = sig & m[:, None] & mt[None, :]
            sb = ph[cells]
            if sb.size >= 10:
                pc = np.broadcast_to(period[:, None], ph.shape)[cells]
                ep["bands"][bn] = {"n": int(sb.size),
                                   "mean_phase_deg": float(np.degrees(np.angle(np.mean(np.exp(1j * sb))))),
                                   "antiphase": float(np.mean(np.abs(sb) > np.pi / 2)),
                                   "wti_leads": float(np.mean(wti_leads(sb))),
                                   "mean_lead_months": float(np.mean(lead_months(sb, pc))),
                                   "max_coh": float(r2[cells].max())}
        s["episodes"][en] = ep
    return s


def plot_wtc(ax, res, period, inside, dates, title, mark=None):
    t = np.arange(len(dates))
    lp = np.log2(period)
    cf = ax.contourf(t, lp, res["R2"], np.linspace(0, 1, 11), cmap="Greys")
    ax.contour(t, lp, res["R2"] / res["thr"][:, None], [1], colors="k", linewidths=0.9)
    coi = np.array([period[inside[:, j]].max() if inside[:, j].any() else period.min() for j in range(len(t))])
    ax.fill_between(t, np.log2(coi), lp.max(), color="white", alpha=0.6, lw=0)
    for i in range(0, len(period), 6):
        for j in range(0, len(t), 6):
            if res["sig"][i, j]:
                a = res["phase"][i, j]
                ax.quiver(t[j], lp[i], np.cos(a), np.sin(a), angles="uv", scale=40, width=0.0025,
                          headwidth=4, headlength=4, color="k", pivot="middle")
    yt = [2, 4, 8, 16, 32, 64]
    ax.set_yticks(np.log2(yt))
    ax.set_yticklabels(yt)
    ax.set_ylim(lp.min(), lp.max())
    ax.invert_yaxis()
    step = 4
    xt = [i for i, dd in enumerate(dates) if dd.month == 1 and dd.year % step == 0]
    ax.set_xticks(xt)
    ax.set_xticklabels([dates[i].year for i in xt])
    if mark is not None:
        ax.axvline(int(np.argmax(dates >= pd.Timestamp(mark))), color="k", lw=0.8, ls="--")
    ax.set_ylabel("Period (months)")
    ax.set_title(title, fontsize=9, loc="left")
    return cf


# phase calibration: x leads y by 1.5 months at a 12-month period -> phase should be +45 degrees
tt = np.arange(240)
cal = Spec({"x": np.sin(2 * np.pi * (tt + 1.5) / 12) + 0.01 * np.cos(tt), "y": np.sin(2 * np.pi * tt / 12)})
pcal = 1 / cal.freq
i12 = int(np.argmin(np.abs(pcal - 12)))
phase_cal = float(np.degrees(np.angle(np.mean(np.exp(1j * np.angle(cal.rho("x", "y")[i12, 60:180]))))))
assert 35 < phase_cal < 55, phase_cal
R["checks"] = {"phase_calibration_deg": phase_cal}

# check: own coherence equals pycwt.wct on the 2022 data
WCT_ref, aWCT_ref, *_ = pycwt.wct(S0["dWTI"].dropna().values, S0["dEPU"].dropna().values, DT, dj=DJ, s0=S0W, J=J,
                                  sig=False, wavelet=MOR, normalize=True)
chk = Spec({"WTI": S0["dWTI"].dropna().values, "EPU": S0["dEPU"].dropna().values})
R["checks"]["max_abs_diff_vs_pycwt_wct"] = float(np.max(np.abs(np.abs(chk.rho("WTI", "EPU")) ** 2 - WCT_ref)))
assert R["checks"]["max_abs_diff_vs_pycwt_wct"] < 1e-8

R["wtc"] = {}
BLOCKS = {}
specs = {
    "S0": (S0, {"WTI": "dWTI", "EPU": "dEPU", "GPR": "dGPR"},
           {"WTI-EPU": ("WTI", "EPU", None), "WTI-GPR": ("WTI", "GPR", None),
            "WTI-EPU|GPR": ("WTI", "EPU", "GPR"), "WTI-GPR|EPU": ("WTI", "GPR", "EPU")}),
    "S1": (S1, {"WTI": "dWTI", "EPU": "dEPU", "GPR": "dGPR"},
           {"WTI-EPU": ("WTI", "EPU", None), "WTI-GPR": ("WTI", "GPR", None)}),
    "S2": (S2, {"WTI": "dWTI", "EPU": "dEPU", "GPR": "dGPR", "Brent": "dBrent", "EPUn": "dEPU_news",
                **({"VIX": "dVIX"} if HAVE_VIX else {})},
           {"WTI-EPU": ("WTI", "EPU", None), "WTI-GPR": ("WTI", "GPR", None),
            "WTI-EPU|GPR": ("WTI", "EPU", "GPR"), "WTI-GPR|EPU": ("WTI", "GPR", "EPU"),
            "Brent-EPU": ("Brent", "EPU", None), "Brent-GPR": ("Brent", "GPR", None),
            "WTI-EPUnews": ("WTI", "EPUn", None),
            **({"WTI-EPU|VIX": ("WTI", "EPU", "VIX"), "WTI-GPR|VIX": ("WTI", "GPR", "VIX")} if HAVE_VIX else {})}),
}
for k_, (tag, (s, cols, configs)) in enumerate(specs.items()):
    dd = s[list(cols.values())].dropna()
    data = {k: dd[c].values for k, c in cols.items()}
    obs, period, inside, out, g = wavelet_block(data, configs, SEED + k_)
    dates = dd.index
    BLOCKS[tag] = (obs, period, inside, out, dates)
    R["wtc"][tag] = {"ar1": g, "n": int(len(dd)), "period_min": float(period.min()), "period_max": float(period.max()),
                     **{c: summarise(out[c], period, inside, dates) for c in configs}}
    # phase computed as in pycwt.wct (unsmoothed cross-wavelet transform), for comparison with the first edition
    for c, (x, y, z) in configs.items():
        if z is None:
            ph_u = np.angle(obs.W[x] * obs.W[y].conj())
            ss = summarise({**out[c], "phase": ph_u}, period, inside, dates)
            R["wtc"][tag][c]["unsmoothed_phase"] = {"antiphase": ss["antiphase"], "wti_leads": ss["wti_leads"],
                                                    "episodes": ss["episodes"]}


def wtc_figure(tag, pairs, titles, fname, mark=None):
    obs, period, inside, out, dates = BLOCKS[tag]
    fig, axs = plt.subplots(len(pairs), 1, figsize=(6.3, 2.9 * len(pairs)), gridspec_kw={"hspace": 0.45})
    for ax, c, ttl in zip(np.atleast_1d(axs), pairs, titles):
        cf = plot_wtc(ax, out[c], period, inside, dates, ttl, mark)
    fig.colorbar(cf, ax=axs, pad=0.02, shrink=0.8, label="Coherence")
    fig.savefig(FIG / fname)
    plt.close(fig)


wtc_figure("S0", ["WTI-EPU", "WTI-GPR"], ["(a) WTI and EPU", "(b) WTI and GPR"], "fig2_wtc_2022data.pdf")
wtc_figure("S2", ["WTI-EPU", "WTI-GPR"], ["(a) WTI and EPU", "(b) WTI and GPR"], "fig3_wtc_extended.pdf",
           mark=END_ORIG)
wtc_figure("S2", ["WTI-EPU|GPR", "WTI-GPR|EPU"], ["(a) WTI and EPU, controlling for GPR",
                                                  "(b) WTI and GPR, controlling for EPU"], "fig4_pwtc_extended.pdf",
           mark=END_ORIG)

# wavelet summary table
lab = {"WTI-EPU": "WTI--EPU", "WTI-GPR": "WTI--GPR", "WTI-EPU|GPR": "WTI--EPU $\\mid$ GPR",
       "WTI-GPR|EPU": "WTI--GPR $\\mid$ EPU", "Brent-EPU": "Brent--EPU", "Brent-GPR": "Brent--GPR",
       "WTI-EPUnews": "WTI--EPU (news-based)", "WTI-EPU|VIX": "WTI--EPU $\\mid$ VIX", "WTI-GPR|VIX": "WTI--GPR $\\mid$ VIX"}
with open(TAB / "tab8_wavelet.tex", "w") as fh:
    fh.write("\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{Whole plane} & "
             "\\multicolumn{4}{c}{By period (months)} & & \\\\\n"
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\n"
             "Pair & \\% sig. & $p$ & 2--8 & 8--16 & 16--32 & 32--66 & \\% anti- & \\% WTI \\\\\n"
             " & & & & & & & phase & leads \\\\\n")
    for tag, title in [("S0", "A. 2022 data, January 2000 -- March 2022"),
                       ("S1", "B. 2026 vintage, January 2000 -- March 2022"),
                       ("S2", f"C. 2026 vintage, January 2000 -- {month(LAST)}")]:
        fh.write(f"\\midrule\n\\multicolumn{{9}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
        for c in specs[tag][2]:
            s = R["wtc"][tag][c]
            bb = s["bands"]

            def bcell(bn):
                v_ = pct(bb[bn]["share"], 0)
                return f"\\textbf{{{v_}}}" if bb[bn]["p_holm"] < 0.05 else v_
            ap = pct(s["antiphase"], 0) if s["antiphase"] is not None else "--"
            wl = pct(s["wti_leads"], 0) if s["wti_leads"] is not None else "--"
            fh.write(f"{lab[c]} & {pct(s['share_sig'])} & {tp(s['p_global'])} & " +
                     " & ".join(bcell(bn) for bn in BANDS) + f" & {ap} & {wl} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# multiple testing across bands
band_p = [(tag, c, bn, s_["bands"][bn]["p"], s_["bands"][bn]["p_holm"])
          for tag in R["wtc"] for c, s_ in R["wtc"][tag].items() if isinstance(s_, dict) and "bands" in s_
          for bn in BANDS]
R["wavelet_band_tests"] = {"n": len(band_p), "n_p_below_5pct": sum(p < 0.05 for *_, p, _h in band_p),
                           "n_holm_below_5pct": sum(h < 0.05 for *_, h in band_p)}
M("nBandTests", str(R["wavelet_band_tests"]["n"]))
M("nBandSig", str(R["wavelet_band_tests"]["n_p_below_5pct"]))
M("nBandSigHolm", str(R["wavelet_band_tests"]["n_holm_below_5pct"]))


def signed(x, nd=1):
    return f"${round(x, nd) + 0.0:+.{nd}f}$"


# episode table: 2022 data and 2026 vintage
with open(TAB / "tab9_episodes.tex", "w") as fh:
    fh.write("\\begin{tabular}{llrrrrrrr}\n\\toprule\n"
             " & & & Main & & \\% anti- & \\% WTI & Mean & Lead \\\\\n"
             "Pair & Episode & \\% sig. & band & Cells & phase & leads & phase ($^\\circ$) & (months) \\\\\n")
    for tag, title in [("S0", "A. 2022 data, January 2000 -- March 2022"),
                       ("S2", f"B. 2026 vintage, January 2000 -- {month(LAST)}")]:
        fh.write(f"\\midrule\n\\multicolumn{{9}}{{l}}{{\\emph{{{title}}}}} \\\\\n")
        for c in ["WTI-EPU", "WTI-GPR"]:
            first = True
            for en, ep in R["wtc"][tag][c]["episodes"].items():
                if tag == "S0" and en in ("2022-2023", "2024-2026"):
                    continue
                lead_ = lab[c] if first else ""
                if not ep["bands"]:
                    fh.write(f"{lead_} & {en.replace('-', '--')} & {pct(ep['share'], 0)} & -- & -- & -- & -- & -- & -- \\\\\n")
                else:
                    bn = max(ep["bands"], key=lambda k: ep["bands"][k]["n"])
                    e_ = ep["bands"][bn]
                    fh.write(f"{lead_} & {en.replace('-', '--')} & {pct(ep['share'], 0)} & "
                             f"{bn.replace('-', '--')} & {e_['n']} & {pct(e_['antiphase'], 0)} & "
                             f"{pct(e_['wti_leads'], 0)} & ${f(e_['mean_phase_deg'], 0)}$ & "
                             f"{signed(e_['mean_lead_months'])} \\\\\n")
                first = False
    fh.write("\\bottomrule\n\\end{tabular}\n")

W = R["wtc"]
for tag, sfx in [("S0", "o"), ("S1", "v"), ("S2", "e")]:
    for c, cn in [("WTI-EPU", "E"), ("WTI-GPR", "G"), ("WTI-EPU|GPR", "EpG"), ("WTI-GPR|EPU", "GpE"),
                  ("Brent-EPU", "BE"), ("Brent-GPR", "BG"), ("WTI-EPUnews", "En"), ("WTI-EPU|VIX", "EpV"),
                  ("WTI-GPR|VIX", "GpV")]:
        if c not in W[tag]:
            continue
        s = W[tag][c]
        M(f"w{cn}{sfx}sig", pct(s["share_sig"]))
        M(f"w{cn}{sfx}p", fp(s["p_global"]))
        M(f"w{cn}{sfx}nullmed", pct(s["null_median"]))
        M(f"w{cn}{sfx}nullq", pct(s["null_q95"]))
        if s["antiphase"] is not None:
            M(f"w{cn}{sfx}anti", pct(s["antiphase"], 0))
            M(f"w{cn}{sfx}lead", pct(s["wti_leads"], 0))
        for bn, bl in [("2-8", "a"), ("8-16", "b"), ("16-32", "c"), ("32-66", "d")]:
            M(f"w{cn}{sfx}band{bl}", pct(s["bands"][bn]["share"], 0))
            M(f"w{cn}{sfx}band{bl}p", fp(s["bands"][bn]["p"]))
            M(f"w{cn}{sfx}band{bl}h", fp(s["bands"][bn]["p_holm"]))
EPL = dict(zip(EPIS, "ABCDEF"))
for tag, sfx in [("S0", "o"), ("S2", "e")]:
    for c, cn in [("WTI-EPU", "E"), ("WTI-GPR", "G")]:
        for en, ep in W[tag][c]["episodes"].items():
            nm = f"ep{cn}{sfx}{EPL[en]}"
            M(nm + "sh", pct(ep["share"], 0))
            if "all" in ep:
                M(nm + "an", pct(ep["all"]["antiphase"], 0))
                M(nm + "ld", pct(ep["all"]["wti_leads"], 0))
            if ep["bands"]:
                bn = max(ep["bands"], key=lambda k: ep["bands"][k]["n"])
                M(nm + "bd", bn.replace("-", "--"))
                M(nm + "bdan", pct(ep["bands"][bn]["antiphase"], 0))
                M(nm + "bdld", pct(ep["bands"][bn]["wti_leads"], 0))
                M(nm + "bdph", f(ep["bands"][bn]["mean_phase_deg"], 0))
                M(nm + "bdlag", f(abs(ep["bands"][bn]["mean_lead_months"]), 1))
            u_ = W[tag][c]["unsmoothed_phase"]["episodes"].get(en, {})
            if "all" in u_:
                M(nm + "uan", pct(u_["all"]["antiphase"], 0))
                M(nm + "uld", pct(u_["all"]["wti_leads"], 0))
        M(f"w{cn}{sfx}uanti", pct(W[tag][c]["unsmoothed_phase"]["antiphase"], 0))
        M(f"w{cn}{sfx}ulead", pct(W[tag][c]["unsmoothed_phase"]["wti_leads"], 0))
M("periodMax", f(W["S2"]["period_max"], 0))
M("periodMin", f(W["S2"]["period_min"], 1))

# --------------------------------------------------------------------------- first-edition replication (pycwt routine)
np.random.seed(SEED)
v1 = {}
for other in ["dEPU", "dGPR"]:
    x, y = S0["dWTI"].dropna().values, S0[other].dropna().values
    WCT, aWCT, coi, freq, sig = pycwt.wct(x, y, DT, dj=DJ, s0=S0W, J=J, sig=True, significance_level=0.95,
                                          wavelet="morlet", normalize=True, cache=False)
    per = 1 / freq
    ins = per[:, None] <= coi[None, :]
    sg = (WCT > sig[:, None]) & ins
    v1[other] = float(sg.sum() / ins.sum())
R["v1_replication_share_sig"] = v1
M("vOneE", pct(v1["dEPU"]))
M("vOneG", pct(v1["dGPR"]))

# --------------------------------------------------------------------------- write outputs
with open(TAB / "numbers.tex", "w") as fh:
    fh.write("% numbers quoted in the text, generated by revised_analysis.py -- do not edit\n")
    for k, v_ in MACROS.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v_}}}\n")


def clean(o_):
    if isinstance(o_, dict):
        return {str(k): clean(v_) for k, v_ in o_.items()}
    if isinstance(o_, (list, tuple)):
        return [clean(v_) for v_ in o_]
    if isinstance(o_, (np.floating, np.integer)):
        return o_.item()
    return o_


R["macros"] = MACROS
json.dump(clean(R), open(HERE / "results.json", "w"), indent=1, default=str)
print("done;", len(MACROS), "macros")
