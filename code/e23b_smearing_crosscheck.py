#!/usr/bin/env python3
"""E23b (cross-check of e23_kuhn_retransformation.py): retransformation (smearing) correction of the wetland
model of Kuhn et al. (2025), with the smearing factor taken from residuals of an independent refit and a
site-group bootstrap (refit in each replicate). code/e23_lme4_check.R repeats the refit in lme4.

1. Reproduce their wetland upscaling from their published coefficient draws (wetland_coefs.csv) and per-cell
   inputs (bawld_full.csv): flux = 10^(I + TI*T + WI*WT_c + class_c) - 10, mean over 200 draws, x class fraction
   x gs_days1 x cell area; annual = growing season x non-growing-season factor (1/0.83; 1/0.70 for permafrost
   bogs). Target: 21.26 Tg growing season, 25.78 Tg annual (their Supplementary Table S1).
2. Refit their model, log10(CH4Av + 10) ~ Annual.Temp + Class + WTAv + (1 | TotalID), weights Occ.w, REML,
   on their published model data (BAWLD_Wetland_Cover_Monthly_Temps.csv), by profiling the variance ratio.
3. Duan smearing factor S on the (flux + 10) scale from marginal residuals (y - X beta), globally and per class,
   with a TotalID bootstrap (refit in each replicate); parametric lognormal factor for comparison.
4. Corrected upscaling: flux = 10^(...) * S - 10, otherwise identical; compare with their class-mean scaling
   (33.17 Tg annual).
5. Within their data: class arithmetic means against naive and smeared model predictions.
"""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import save_json, ci, RES, ROOT
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar

K = ROOT + "/ext/kuhn2025/"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 500
rng = np.random.default_rng(0)
LN10 = np.log(10.0)
CLASSES = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
out = {}

# ---------------------------------------------------------------- data and design (lme4 treatment coding, Bog = reference)
d = pd.read_csv(K + "BAWLD_Wetland_Cover_Monthly_Temps.csv")
d = d[["TotalID", "log.CH4", "CH4Av", "Class", "Occ.w", "Annual.Temp", "WTAv"]].dropna(subset=["TotalID", "log.CH4", "Class", "Occ.w", "Annual.Temp", "WTAv"]).reset_index(drop=True)
assert np.allclose(d["log.CH4"], np.log10(d["CH4Av"] + 10), atol=1e-6)
y = d["log.CH4"].values
w = d["Occ.w"].values
cls = d["Class"].values
X = np.column_stack([np.ones(len(d)), d["Annual.Temp"].values] + [(cls == c).astype(float) for c in CLASSES[1:]] + [d["WTAv"].values])
names = ["(Intercept)", "Annual.Temp", "ClassFen", "ClassMarshes", "ClassPermBog", "ClassPermWet", "WTAv"]
grp = pd.factorize(d["TotalID"])[0]
out["n_records"], out["n_groups"] = int(len(d)), int(grp.max() + 1)


def fit(idx_rows):
    """weighted random-intercept LMM by REML; residual variance sigma2 / w_i"""
    yy, XX, ww, gg = y[idx_rows], X[idx_rows], w[idx_rows], pd.factorize(grp[idx_rows])[0]
    n, p = XX.shape
    Z = np.zeros((n, gg.max() + 1)); Z[np.arange(n), gg] = 1.0
    ZZ = Z @ Z.T; Winv = np.diag(1.0 / ww)

    def parts(th):
        H = th * ZZ + Winv
        L = np.linalg.cholesky(H)
        Hi_X = np.linalg.solve(H, XX); Hi_y = np.linalg.solve(H, yy)
        A = XX.T @ Hi_X
        beta = np.linalg.solve(A, XX.T @ Hi_y)
        r = yy - XX @ beta
        s2 = r @ np.linalg.solve(H, r) / (n - p)
        nll = (n - p) * np.log(s2) + 2 * np.log(np.diag(L)).sum() + np.linalg.slogdet(A)[1]
        return nll, beta, s2, H, r, Z

    res = minimize_scalar(lambda lt: parts(np.exp(lt))[0], bounds=(-12, 6), method="bounded")
    th = np.exp(res.x)
    _, beta, s2, H, r, Z = parts(th)
    u = th * Z.T @ np.linalg.solve(H, r)
    return dict(beta=beta, sigma2=s2, sigma2_u=th * s2, u=u, resid_marg=yy - XX @ beta, resid_cond=yy - XX @ beta - Z @ u, cls=cls[idx_rows], w=ww)


def smear(f):
    em = f["resid_marg"]
    s = {"duan_marginal": float(np.mean(10 ** em)), "duan_marginal_weighted": float(np.sum(f["w"] * 10 ** em) / np.sum(f["w"])),
         "duan_conditional": float(np.mean(10 ** f["resid_cond"])),
         "lognormal_parametric": float(np.exp(LN10 ** 2 * (f["sigma2_u"] + f["sigma2"] / np.mean(f["w"])) / 2))}
    s["duan_marginal_by_class"] = {c: float(np.mean(10 ** em[f["cls"] == c])) for c in CLASSES}
    return s


F = fit(np.arange(len(d)))
out["refit"] = {"beta": dict(zip(names, F["beta"].round(5).tolist())), "sigma_u": float(np.sqrt(F["sigma2_u"])), "sigma_e": float(np.sqrt(F["sigma2"]))}
S = smear(F)
out["smearing"] = S
print("refit", out["refit"], flush=True)
print("smearing", S, flush=True)

# TotalID bootstrap of the smearing factor (refit in each replicate)
ug = np.arange(grp.max() + 1); gi = {g: np.where(grp == g)[0] for g in ug}
bs, bsc = [], {c: [] for c in CLASSES}
for b in range(B):
    rows = np.concatenate([gi[g] for g in rng.choice(ug, len(ug), replace=True)])
    try:
        fb = fit(rows)
    except np.linalg.LinAlgError:
        continue
    sb = smear(fb)
    bs.append(sb["duan_marginal"])
    for c in CLASSES:
        bsc[c].append(sb["duan_marginal_by_class"][c])
out["smearing_bootstrap"] = {"n": len(bs), "duan_marginal_ci95": ci(bs), "by_class_ci95": {c: ci(v) for c, v in bsc.items()}}
print("bootstrap", out["smearing_bootstrap"], flush=True)

# ---------------------------------------------------------------- within their data: class arithmetic means vs model
Xbar = []
chk = {}
for c in CLASSES:
    m = cls == c
    lp = X[m] @ F["beta"]
    chk[c] = {"n": int(m.sum()), "arithmetic_mean": float(d.loc[m, "CH4Av"].mean()),
              "naive_mean_prediction": float(np.mean(10 ** lp - 10)),
              "smeared_mean_prediction": float(np.mean(10 ** lp * S["duan_marginal"] - 10)),
              "smeared_by_class_mean_prediction": float(np.mean(10 ** lp * S["duan_marginal_by_class"][c] - 10))}
out["within_data_class_means"] = chk
print("within", chk, flush=True)

# ---------------------------------------------------------------- their upscaling, reproduced, then corrected
cells = pd.read_csv(K + "bawld_full.csv", usecols=["Cell_ID", "Shape_Area", "PermBog", "PermWet", "Marsh", "Bog", "Fen", "CD_Tmp_An", "gs_days1"])
co = pd.read_csv(K + "wetland_coefs.csv")
T = cells["CD_Tmp_An"].values
FR = {"Bog": "Bog", "Fen": "Fen", "Marshes": "Marsh", "PermBog": "PermBog", "PermWet": "PermWet"}
CI = {"Bog": None, "Fen": "FenI_coef", "Marshes": "MarI_coef", "PermBog": "PebI_coef", "PermWet": "PewI_coef"}
WTd = {"Bog": "BogI_coefW", "Fen": "FenI_coefW", "Marshes": "MarI_coefW", "PermBog": "PebI_coefW", "PermWet": "PewI_coefW"}
NGS = {"Bog": 1 / 0.83, "Fen": 1 / 0.83, "Marshes": 1 / 0.83, "PermWet": 1 / 0.83, "PermBog": 1 / 0.70}


def upscale(factor):
    """factor: dict class -> multiplicative factor on (flux + 10); returns per-class growing-season and annual Tg"""
    gs, an = {}, {}
    for c in CLASSES:
        lp = co["I_coef"].values[None, :] + co["TI_coef"].values[None, :] * T[:, None] + (co["WI_coef"] * co[WTd[c]]).values[None, :]
        if CI[c]:
            lp = lp + co[CI[c]].values[None, :]
        flux = (10 ** lp * factor[c] - 10).mean(axis=1)
        gs[c] = float((flux * cells[FR[c]].values / 100 * cells["gs_days1"].values * cells["Shape_Area"].values).sum() * 1e-15)
        an[c] = gs[c] * NGS[c]
    return {"gs_by_class": gs, "annual_by_class": an, "gs_total": sum(gs.values()), "annual_total": sum(an.values())}


one = {c: 1.0 for c in CLASSES}
out["upscale_reproduced"] = upscale(one)
out["upscale_smeared_global"] = upscale({c: S["duan_marginal"] for c in CLASSES})
out["upscale_smeared_global_ci95"] = [upscale({c: s for c in CLASSES})["annual_total"] for s in out["smearing_bootstrap"]["duan_marginal_ci95"]]
out["upscale_smeared_by_class"] = upscale(S["duan_marginal_by_class"])
out["upscale_smeared_weighted"] = upscale({c: S["duan_marginal_weighted"] for c in CLASSES})
out["upscale_smeared_parametric"] = upscale({c: S["lognormal_parametric"] for c in CLASSES})
out["kuhn_SI_annual"] = {"model": 25.78, "classmean_scaling": 33.17, "median_scaling": 21.35,
                         "model_by_class": {"Marshes": 5.30, "PermWet": 4.36, "Fen": 11.41, "Bog": 3.66, "PermBog": 1.04},
                         "classmean_by_class": {"Marshes": 5.31, "PermWet": 4.54, "Fen": 14.41, "Bog": 7.78, "PermBog": 1.33}}
for k_ in ["upscale_reproduced", "upscale_smeared_global", "upscale_smeared_by_class", "upscale_smeared_weighted", "upscale_smeared_parametric"]:
    v = out[k_]
    print(k_, round(v["gs_total"], 2), round(v["annual_total"], 2), {c: round(x, 2) for c, x in v["annual_by_class"].items()}, flush=True)
print("global CI", out["upscale_smeared_global_ci95"], flush=True)
save_json(out, "e23b_smearing_crosscheck.json")
print("E23_DONE")
