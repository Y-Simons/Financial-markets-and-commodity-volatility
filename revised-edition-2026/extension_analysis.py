"""
Extension of the revised edition: the tests fixed in analysis_plan_extension.md (committed before
any estimation). Reads data/monthly_long.csv, data/weekly.csv and data/shocks_monthly.csv (built by
fetch_extension.py) and writes results_extension.json, tab/numbers_extension.tex,
tab/tab10_extension.tex and fig/fig6_lp_weekly.pdf.

    python extension_analysis.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.api import VAR

HERE = Path(__file__).resolve().parent
DATA, TAB, FIG = HERE / "data", HERE / "tab", HERE / "fig"
SESOI = 0.10
NW_M, NW_W = 6, 7
R, MAC = {}, {}


def M(k, v):
    MAC[k] = v


def f(x, nd=3):
    return f"{round(x, nd) + 0.0:.{nd}f}"


def fp(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def tp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def holm(ps):
    ps = np.asarray(ps, float)
    adj, run = np.empty_like(ps), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return [float(v) for v in adj]


def ols(y, X, lags):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    return sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags}), d


def coef(m, d, x):
    """Coefficient, its p-value, and the standardized coefficient with its 90% CI and TOST p-value."""
    b, se, p = float(m.params[x]), float(m.bse[x]), float(m.pvalues[x])
    k = float(d[x].std() / d["y"].std())
    bs, ses = b * k, se * k
    p_tost = max(1 - stats.norm.cdf((bs + SESOI) / ses), stats.norm.cdf((bs - SESOI) / ses))
    return {"b": b, "se": se, "p": p, "b_std": bs, "se_std": ses, "ci90_std": [bs - 1.645 * ses, bs + 1.645 * ses],
            "p_tost": float(p_tost), "nobs": int(m.nobs)}


def granger(dy, dx, maxlag=12):
    d = pd.concat([dy.rename("y"), dx.rename("x")], axis=1).dropna()
    lag = max(1, int(VAR(d).select_order(maxlag).selected_orders["bic"]))
    X = pd.concat({f"{v}_l{i}": d[v].shift(i) for v in ["y", "x"] for i in range(1, lag + 1)}, axis=1)
    dd = pd.concat([d["y"], X], axis=1).dropna()
    m = sm.OLS(dd["y"], sm.add_constant(dd.drop(columns="y"))).fit(cov_type="HC3")
    w = m.wald_test(", ".join(f"x_l{i} = 0" for i in range(1, lag + 1)), use_f=True, scalar=True)
    return {"lag": lag, "p": float(w.pvalue), "nobs": int(m.nobs)}


# ------------------------------------------------------------------ data
ml = pd.read_csv(DATA / "monthly_long.csv", index_col=0)
ml.index = pd.to_datetime(ml.index + "-01")
for c in ["WTI", "EPU", "GPR"]:
    ml["d" + c] = np.log(ml[c]).diff()
wk = pd.read_csv(DATA / "weekly.csv", index_col=0)
wk.index = pd.to_datetime(wk.index)
for c in ["WTI", "EPU", "GPR"]:
    wk["d" + c] = np.log(wk[c]).diff()
sh = pd.read_csv(DATA / "shocks_monthly.csv", index_col=0)
sh.index = pd.to_datetime(sh.index + "-01")
mls = ml.join(sh, how="left")
R["samples"] = {"monthly_long": [ml.index[1].strftime("%Y-%m"), ml.index[-1].strftime("%Y-%m")],
                "weekly": [wk.index[1].strftime("%Y-%m-%d"), wk.index[-1].strftime("%Y-%m-%d")],
                "bh_last": sh["bh_supply"].dropna().index[-1].strftime("%Y-%m"),
                "kaenzig_last": sh["kaenzig_news"].dropna().index[-1].strftime("%Y-%m")}

# ------------------------------------------------------------------ family A (and references)
mA, dA = ols(ml["dWTI"], ml[["dEPU", "dGPR"]], NW_M)
ref = ml.loc["2000-01-01":]
mR, dR = ols(ref["dWTI"], ref[["dEPU", "dGPR"]], NW_M)
A1, Aref = coef(mA, dA, "dEPU"), coef(mR, dR, "dEPU")
D1, Dref = coef(mA, dA, "dGPR"), coef(mR, dR, "dGPR")

# ------------------------------------------------------------------ family B (weekly)
mB, dB = ols(wk["dWTI"], wk[["dEPU", "dGPR"]], NW_W)
B1, D2 = coef(mB, dB, "dEPU"), coef(mB, dB, "dGPR")
B2, B3 = granger(wk["dWTI"], wk["dEPU"]), granger(wk["dEPU"], wk["dWTI"])


def lp(resp, imp, H=8):
    ctrl = pd.concat({f"{c}_l{i}": wk[c].shift(i) for c in ["dWTI", "dEPU", "dGPR"] for i in (1, 2)}, axis=1)
    out = []
    lvl = np.log(wk[resp])
    for h in range(H + 1):
        y = (lvl.shift(-h) - lvl.shift(1)).rename("y")
        X = pd.concat([wk[imp].rename("imp"), ctrl], axis=1)
        m, d = ols(y, X, h + NW_W)
        out.append({"h": h, "b": float(m.params["imp"]), "se": float(m.bse["imp"])})
    return out


LP = {"wti_on_epu": lp("WTI", "dEPU"), "epu_on_wti": lp("EPU", "dWTI")}
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.4))
for ax, (k, ttl) in zip(axs, [("wti_on_epu", "(a) WTI response to a 1% EPU change"),
                              ("epu_on_wti", "(b) EPU response to a 1% WTI change")]):
    h = [r_["h"] for r_ in LP[k]]
    b = np.array([r_["b"] for r_ in LP[k]])
    se = np.array([r_["se"] for r_ in LP[k]])
    ax.fill_between(h, b - 1.96 * se, b + 1.96 * se, color="0.85", lw=0)
    ax.plot(h, b, color="k", lw=1.2, marker="o", ms=3)
    ax.axhline(0, color="0.3", lw=0.5)
    ax.set_xlabel("Weeks after the change")
    ax.set_title(ttl, fontsize=8, loc="left")
fig.tight_layout()
fig.savefig(FIG / "fig6_lp_weekly.pdf")
plt.close(fig)

# ------------------------------------------------------------------ family C (mechanism)
bh = ["bh_supply", "bh_activity", "bh_consumption", "bh_inventory"]
cs = mls.loc[:R["samples"]["bh_last"] + "-01"]
mC, dC = ols(cs["dEPU"], cs[bh], NW_M)
C1, C2 = coef(mC, dC, "bh_activity"), coef(mC, dC, "bh_supply")
C_other = {k: coef(mC, dC, k) for k in ["bh_consumption", "bh_inventory"]}
ck = mls.loc[:R["samples"]["kaenzig_last"] + "-01"]
mK, dK = ols(ck["dEPU"], ck[["kaenzig_news"]], NW_M)
C3 = coef(mK, dK, "kaenzig_news")
# descriptive: how much of the EPU coefficient do the shocks absorb?
m0, d0 = ols(cs["dWTI"], cs[["dEPU", "dGPR"]], NW_M)
m1, d1 = ols(cs["dWTI"], cs[["dEPU", "dGPR"] + bh], NW_M)
desc = {"without_shocks": coef(m0, d0, "dEPU"), "with_shocks": coef(m1, d1, "dEPU"), "r2_with": float(m1.rsquared)}

# ------------------------------------------------------------------ Holm within families and verdicts
fam = {"A": {"A1": A1["p"]},
       "B": {"B1": B1["p"], "B2": B2["p"], "B3": B3["p"]},
       "C": {"C1": C1["p"], "C2": C2["p_tost"], "C3": C3["p_tost"]},
       "D": {"D1": D1["p_tost"], "D2": D2["p_tost"]}}
H = {}
for k, d_ in fam.items():
    H.update(dict(zip(d_, holm(list(d_.values())))))
tost_tests = {"C2", "C3", "D1", "D2"}
sign_ref = {"A1": np.sign(Aref["b"]), "B1": np.sign(Aref["b"]), "C1": -1.0}
est = {"A1": A1, "B1": B1, "C1": C1}


def verdict(t):
    if t in tost_tests:
        return "conclusive null" if H[t] < 0.05 else "inconclusive"
    if H[t] < 0.05 and (t not in sign_ref or np.sign(est[t]["b"]) == sign_ref[t]):
        return "conclusive association"
    return "inconclusive"


V = {t: verdict(t) for t in H}
R.update({"sesoi_std": SESOI, "A1": A1, "A_ref_2000_2026": Aref, "B1": B1, "B2": B2, "B3": B3, "C1": C1, "C2": C2,
          "C3": C3, "C_other": C_other, "D1": D1, "D2": D2, "D_ref_2000_2026": Dref, "lp": LP,
          "descriptive_shocks": desc, "holm": H, "verdict": V})

# ------------------------------------------------------------------ table
rows = [("A1", "EPU $\\to$ WTI", "M 1986--2026", A1),
        ("B1", "EPU $\\to$ WTI", "W 2000--2026", B1),
        ("B2", "EPU G-causes WTI", "W 2000--2026", B2),
        ("B3", "WTI G-causes EPU", "W 2000--2026", B3),
        ("C1", "Activity shock $\\to$ EPU", "M 1986--2026", C1),
        ("C2", "Supply shock $\\to$ EPU", "M 1986--2026", C2),
        ("C3", "Supply news $\\to$ EPU", "M 1986--2025", C3),
        ("D1", "GPR $\\to$ WTI", "M 1986--2026", D1),
        ("D2", "GPR $\\to$ WTI", "W 2000--2026", D2)]
lab = {"conclusive association": "association", "conclusive null": "null", "inconclusive": "--"}
with open(TAB / "tab10_extension.tex", "w") as fh:
    fh.write("\\begin{tabular}{llllrrrrl}\n\\toprule\n"
             " & Test & Sample & Obs. & Coef. & Std.\\ coef.\\ [90\\% CI] & $p$ & Holm & Verdict \\\\\n\\midrule\n")
    for t, name, samp, r_ in rows:
        if "b" in r_:
            pv = r_["p_tost"] if t in tost_tests else r_["p"]
            c = f"${f(r_['b'])}$"
            s = f"${f(r_['b_std'], 2)}$ [${f(r_['ci90_std'][0], 2)}$, ${f(r_['ci90_std'][1], 2)}$]"
        else:
            pv, c, s = r_["p"], f"{r_['lag']} lag" + ("s" if r_["lag"] > 1 else ""), "--"
        fh.write(f"{t} & {name} & {samp} & {r_['nobs']} & {c} & {s} & {tp(pv)} & {tp(H[t])} & {lab[V[t]]} \\\\\n")
        if t in ("A1", "B3", "C3"):
            fh.write("\\midrule\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ macros
M("xSesoi", f(SESOI, 2))
M("xLongStart", pd.Timestamp(R["samples"]["monthly_long"][0] + "-01").strftime("%B %Y"))
M("xWeekN", str(B1["nobs"]))
M("xLongN", str(A1["nobs"]))
M("xBhLast", pd.Timestamp(R["samples"]["bh_last"] + "-01").strftime("%B %Y"))
M("xKzLast", pd.Timestamp(R["samples"]["kaenzig_last"] + "-01").strftime("%B %Y"))
for t, r_ in [("A", A1), ("B", B1), ("Ca", C1), ("Cs", C2), ("Ck", C3), ("Dl", D1), ("Dw", D2), ("Dr", Dref),
              ("Ar", Aref)]:
    M(f"x{t}b", f(r_["b"])); M(f"x{t}p", fp(r_["p"])); M(f"x{t}bs", f(r_["b_std"], 2))
    M(f"x{t}lo", f(r_["ci90_std"][0], 2)); M(f"x{t}hi", f(r_["ci90_std"][1], 2)); M(f"x{t}tost", fp(r_["p_tost"]))
for t in H:
    M(f"xH{t[0]}{'abcd'[int(t[1]) - 1]}", fp(H[t]))
M("xBgLag", str(B2["lag"])); M("xBgp", fp(B2["p"])); M("xBrLag", str(B3["lag"])); M("xBrp", fp(B3["p"]))
M("xCcb", f(C_other["bh_consumption"]["b"])); M("xCcp", fp(C_other["bh_consumption"]["p"]))
M("xCib", f(C_other["bh_inventory"]["b"])); M("xCip", fp(C_other["bh_inventory"]["p"]))
M("xDescNo", f(desc["without_shocks"]["b"])); M("xDescWith", f(desc["with_shocks"]["b"]))
M("xDescWithp", fp(desc["with_shocks"]["p"]))
lw = LP["wti_on_epu"]
M("xLPzero", f(lw[0]["b"])); M("xLPfour", f(lw[4]["b"])); M("xLPeight", f(lw[8]["b"]))
le = LP["epu_on_wti"]
M("xLErzero", f(le[0]["b"])); M("xLErfour", f(le[4]["b"])); M("xLEreight", f(le[8]["b"]))
with open(TAB / "numbers_extension.tex", "w") as fh:
    fh.write("% numbers quoted in the extension section, generated by extension_analysis.py -- do not edit\n")
    for k, v in MAC.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
R["macros"] = MAC
json.dump(R, open(HERE / "results_extension.json", "w"), indent=1)
print("done;", len(MAC), "macros")
for t in H:
    print(t, "holm", round(H[t], 3), V[t])
