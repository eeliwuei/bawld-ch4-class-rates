#!/usr/bin/env python3
"""E23: retransformation correction of the Kuhn et al. (2025) wetland model, the random-intercept spread behind
level transfer, and the season term at the chamber sites that report annual flux.

A) Kuhn et al. (2025) published coefficients (200 draws, wetland_coefs.csv) and their fitting table
   (BAWLD_Wetland_Cover_Monthly_Temps.csv, 287 complete records): marginal residuals on the log10(flux + 10) scale
   give a Duan smearing factor S = mean(10^r); their per-cell scaling (bawld_full.csv: class fractions,
   gs_days1, CD_Tmp_An, Shape_Area) is recomputed without and with S and compared with their Supplementary
   Table S1 (growing season 21.26, annual 25.78, class-mean scaling 33.17 Tg yr-1). A weighted REML refit of
   log.CH4 ~ Annual.Temp + Class + WTAv + (1|TotalID), weights Occ.w, checks the published coefficients.
F) Random-intercept spread: log10(flux + 10) ~ Class + (1|block) on the static-chamber wetland records, and the
   level-transfer error it implies for linear-scale class rates.
B) Season term at the wetland chamber records that report both annual and growing-season mean flux: observed
   effective days (1000 CH4An / CH4Av) against WorldClim days above 0 degC (our term) and against the
   growing-season days of the enclosing cell times the non-growing-season factor (their term).
"""
import sys
sys.path.insert(0, "/deepet/zhu_wetland_ai/bg_v2/code")
from core import *
from scipy.optimize import minimize
import rasterio

K = ROOT + "/ext/kuhn2025/"
out = {}
CLS = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
CC = {"Fen": "FenI_coef", "Marshes": "MarI_coef", "PermBog": "PebI_coef", "PermWet": "PewI_coef"}
CW = {"Bog": "BogI_coefW", "Fen": "FenI_coefW", "Marshes": "MarI_coefW", "PermBog": "PebI_coefW", "PermWet": "PewI_coefW"}
NGS = {"Bog": 1 / 0.83, "Fen": 1 / 0.83, "Marshes": 1 / 0.83, "PermWet": 1 / 0.83, "PermBog": 1 / 0.70}

# ---------------------------------------------------------------- A) fitting table and residuals
W = pd.read_csv(K + "BAWLD_Wetland_Cover_Monthly_Temps.csv")
d = W[["TotalID", "log.CH4", "Class", "Occ.w", "Annual.Temp", "WTAv", "CH4Av"]].dropna().reset_index(drop=True)
coefs = pd.read_csv(K + "wetland_coefs.csv")
cen = coefs[["I_coef", "TI_coef", "WI_coef"] + list(CC.values())].mean()


def lp_records(c):
    return c["I_coef"] + c["TI_coef"] * d["Annual.Temp"].values + c["WI_coef"] * d["WTAv"].values + \
        np.array([c[CC[k]] if k in CC else 0.0 for k in d["Class"]])


r = d["log.CH4"].values - lp_records(cen)
w = d["Occ.w"].values
S = float(np.mean(10 ** r)); Sw = float(np.sum(w * 10 ** r) / w.sum())
S_cls = {k: float(np.mean(10 ** r[d["Class"].values == k])) for k in CLS}
out["A_residuals"] = {"n_records": int(len(d)), "n_TotalID": int(d["TotalID"].nunique()), "mean_marginal_residual": float(r.mean()),
                      "sd_marginal_residual": float(r.std()), "smearing_unweighted": S, "smearing_Occw_weighted": Sw,
                      "smearing_by_class": S_cls}
# check: arithmetic mean flux vs back-transformed fixed-part prediction over the fitting records
out["A_records_check"] = {"mean_CH4Av": float(d["CH4Av"].mean()), "mean_backtransformed": float((10 ** lp_records(cen) - 10).mean()),
                          "mean_smeared": float((10 ** lp_records(cen) * S - 10).mean())}
lpr = lp_records(cen)
out["A_records_check_by_class"] = {k: {"n": int((d["Class"] == k).sum()), "observed": float(d.loc[d["Class"] == k, "CH4Av"].mean()),
                                       "backtransformed": float((10 ** lpr[d["Class"].values == k] - 10).mean()),
                                       "smeared": float((10 ** lpr[d["Class"].values == k] * S - 10).mean()),
                                       "smeared_by_class": float((10 ** lpr[d["Class"].values == k] * S_cls[k] - 10).mean())} for k in CLS}
out["A_all_records_class_means"] = {k: float(W.loc[W["Class"] == k, "CH4Av"].mean()) for k in CLS}
out["A_coefficients_used_for_residuals"] = "means of the 200 published coefficient draws"
print("A residuals", out["A_residuals"], out["A_records_check"], flush=True)

# weighted REML refit (random intercept per TotalID, residual variance sigma2 / w)
Xd = pd.get_dummies(d["Class"])[["Fen", "Marshes", "PermBog", "PermWet"]].astype(float)
X = np.column_stack([np.ones(len(d)), d["Annual.Temp"].values, d["WTAv"].values, Xd.values])
y = d["log.CH4"].values
grp = pd.factorize(d["TotalID"])[0]; G = grp.max() + 1
idx = [np.where(grp == g)[0] for g in range(G)]


def reml(theta, ret=False):
    su2, se2 = np.exp(theta)
    XtVX = np.zeros((X.shape[1], X.shape[1])); XtVy = np.zeros(X.shape[1]); logdet = 0.0
    Vinv = []
    for ii in idx:
        V = su2 * np.ones((len(ii), len(ii))) + np.diag(se2 / w[ii])
        Vi = np.linalg.inv(V); Vinv.append(Vi)
        logdet += np.linalg.slogdet(V)[1]
        XtVX += X[ii].T @ Vi @ X[ii]; XtVy += X[ii].T @ Vi @ y[ii]
    b = np.linalg.solve(XtVX, XtVy)
    q = sum((y[ii] - X[ii] @ b) @ Vi @ (y[ii] - X[ii] @ b) for ii, Vi in zip(idx, Vinv))
    nll = 0.5 * (logdet + np.linalg.slogdet(XtVX)[1] + q)
    return (nll, b, su2, se2) if ret else nll


opt = minimize(reml, np.log([0.02, 0.02]), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
_, b, su2, se2 = reml(opt.x, ret=True)
names = ["I", "Annual.Temp", "WTAv", "Fen", "Marshes", "PermBog", "PermWet"]
pub = {"I": 1.65, "Annual.Temp": 0.0023, "WTAv": 0.011, "Fen": 0.29, "Marshes": 0.58, "PermBog": -0.23, "PermWet": 0.30}
out["A_refit"] = {"coef": dict(zip(names, map(float, b))), "published_central": pub, "sigma_u": float(np.sqrt(su2)), "sigma_e": float(np.sqrt(se2)),
                  "max_abs_diff_vs_published": float(max(abs(b[i] - pub[n]) for i, n in enumerate(names)))}
r_refit = y - X @ b
out["A_refit"]["smearing_unweighted"] = float(np.mean(10 ** r_refit))
out["A_refit"]["lognormal_factor"] = float(np.exp((np.log(10) ** 2) * (su2 + se2 / np.mean(w)) / 2))
print("A refit", out["A_refit"], flush=True)

# their per-cell scaling, without and with the smearing factor
B = pd.read_csv(K + "bawld_full.csv", usecols=["Cell_ID", "Shape_Area", "PermBog", "PermWet", "Marsh", "Bog", "Fen", "CD_Tmp_An", "gs_days1"])
FR = {"Bog": B["Bog"].values / 100, "Fen": B["Fen"].values / 100, "Marshes": B["Marsh"].values / 100,
      "PermBog": B["PermBog"].values / 100, "PermWet": B["PermWet"].values / 100}
T = B["CD_Tmp_An"].values; gsd = B["gs_days1"].values; area = B["Shape_Area"].values


def scale(Sk, season=None):
    """Sk: class -> multiplicative factor on the (flux + 10) scale; returns GS and annual Tg by class.
    season: per-cell annual days replacing gs_days1 x non-growing-season factor (our term: D0 x k0)"""
    gs, an = {}, {}
    for k in CLS:
        L = (coefs["I_coef"].values[None, :] + coefs["TI_coef"].values[None, :] * T[:, None]
             + coefs["WI_coef"].values[None, :] * coefs[CW[k]].values[None, :]
             + (coefs[CC[k]].values[None, :] if k in CC else 0.0))
        flux = (10 ** L * Sk[k] - 10).mean(axis=1)  # mean over the 200 draws, mg m-2 d-1
        gs[k] = float((flux * FR[k] * gsd * area).sum() * 1e-15)
        an[k] = gs[k] * NGS[k] if season is None else float((flux * FR[k] * season * area).sum() * 1e-15)
    return {"gs_total": sum(gs.values()), "annual_total": sum(an.values()), "annual_by_class": an}


out["A_scaling"] = {"uncorrected": scale({k: 1.0 for k in CLS}), "smeared_unweighted": scale({k: S for k in CLS}),
                    "smeared_Occw_weighted": scale({k: Sw for k in CLS}), "smeared_by_class": scale(S_cls),
                    "kuhn_SI": {"gs": 21.26, "annual": 25.78, "classmean_annual": 33.17, "median_annual": 21.35}}
# closure: their rates (uncorrected / smeared by class) with our season term, WorldClim days above 0 degC x k0
E19 = pd.read_csv(RES + "/e19_cells.csv", usecols=["Cell_ID", "D0"])
k0 = json.load(open(RES + "/e19_budget.json"))["annualisation"]["median_k_wetland"]["0.0"]
our_season = pd.Series(B["Cell_ID"].values).map(E19.set_index("Cell_ID")["D0"]).values * k0
out["A_scaling"]["k0"] = k0
out["A_scaling"]["uncorrected_our_season"] = scale({k: 1.0 for k in CLS}, our_season)
out["A_scaling"]["smeared_by_class_our_season"] = scale(S_cls, our_season)
out["A_scaling"]["smeared_unweighted_our_season"] = scale({k: S for k in CLS}, our_season)
print("A scaling", json.dumps({k_: (round(v["gs_total"], 2), round(v["annual_total"], 2)) for k_, v in out["A_scaling"].items() if isinstance(v, dict) and "gs_total" in v}), flush=True)

# ---------------------------------------------------------------- F) random-intercept spread on our records
import statsmodels.formula.api as smf
df = load()
wet = df[df["Class"].astype(str).str.strip().isin(CLS)].copy()
wet["cls"] = wet["Class"].astype(str).str.strip(); wet["yy"] = np.log10(wet["CH4Av"].astype(float) + 10)
fit = smf.mixedlm("yy ~ C(cls)", wet, groups=wet["block"]).fit(reml=True, method="bfgs")
su = float(np.sqrt(fit.cov_re.iloc[0, 0])); se = float(np.sqrt(fit.scale))
rng = np.random.default_rng(0)
cm = wet.groupby("cls")["yy"].mean()
imp, imp_inf, neg = {}, {}, {}
for k in CLS:
    m = cm[k]; u = rng.normal(0, su, 200000)
    rat = (10 ** (m + u) - 10) / (10 ** m - 10)
    neg[k] = float(np.mean(rat <= 0))
    lr = np.where(rat > 0, np.abs(np.log10(np.where(rat > 0, rat, 1.0))), np.inf)  # non-positive implied flux counted as unbounded
    imp[k] = float(np.median(np.abs(np.log10(rat[rat > 0]))))
    imp_inf[k] = float(np.median(lr))
out["F_random_intercept"] = {"n_records": int(len(wet)), "n_blocks": int(wet["block"].nunique()), "sigma_block": su, "sigma_resid": se,
                             "implied_median_abs_log10_ratio_by_class": imp,
                             "implied_median_abs_log10_ratio_pooled": float(np.median(list(imp.values()))),
                             "implied_with_nonpositive_unbounded": imp_inf, "share_draws_nonpositive_flux": neg,
                             "measured_level_transfer_median_abs_log10": [0.148, 0.195, 0.196]}
print("F", out["F_random_intercept"], flush=True)

# ---------------------------------------------------------------- B) season term at the annual-flux records
import csv
rows = list(csv.reader(open("/deepet/zhu_wetland_ai/flux_upscale/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace")))
h = rows[0]; ix = {c: i for i, c in enumerate(h)}; R = [x for x in rows[1:] if len(x) >= len(h)]
num = lambda x, c: float(x[ix[c]]) if x[ix[c]].strip() not in ("", "-", "NA") else np.nan
A = pd.DataFrame([dict(lat=num(x, "LatDec"), lon=num(x, "LongDec"), av=num(x, "CH4Av"), an=num(x, "CH4An"), gsl=num(x, "GrowSL"),
                       site=x[ix["SiteID"]].strip(), cls=x[ix["Class"]].strip()) for x in R if x[ix["Meth"]].strip() == "C"])
A = A[A["cls"].isin(CLS) & np.isfinite(A["an"]) & np.isfinite(A["av"]) & (A["av"] > 5) & (A["an"] > 0)].reset_index(drop=True)
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
Tm = np.zeros((len(A), 12))
for mth in range(12):
    with rasterio.open(ROOT + f"/ext/worldclim_tavg/wc2.1_10m_tavg_{mth + 1:02d}.tif") as rr:
        Tm[:, mth] = [v[0] for v in rr.sample(list(zip(A["lon"], A["lat"])))]
Tm[Tm < -1e30] = np.nan
A["D0"] = np.nansum(np.where(Tm > 0, DAYS, 0), axis=1)
from sklearn.neighbors import BallTree
Bc = pd.read_csv(K + "bawld_full.csv", usecols=["Lat.x", "Long.x", "gs_days1"])
j = BallTree(np.radians(Bc[["Lat.x", "Long.x"]].values), metric="haversine").query(np.radians(A[["lat", "lon"]].values), k=1)[1][:, 0]
A["gsd_cell"] = Bc["gs_days1"].values[j]
A["D_eff"] = A["an"] * 1000 / A["av"]
A["kuhn_days"] = A["gsd_cell"] * A["cls"].map(NGS)
A["cell_capped_180"] = A["gsd_cell"] >= 180
A = A[A["D0"] > 0]
A.to_csv(RES + "/e23_season_records.csv", index=False)
site = A.groupby("site")[["D_eff", "D0", "kuhn_days", "gsd_cell", "gsl"]].median()
out["B_season"] = {"n_records": int(len(A)), "n_sites": int(A["site"].nunique()),
                   "median_D_eff": float(A["D_eff"].median()), "range_D_eff": [float(A["D_eff"].min()), float(A["D_eff"].max())],
                   "sites_in_capped_cells": sorted(A.loc[A["cell_capped_180"], "site"].unique().tolist()), "median_D0": float(A["D0"].median()),
                   "median_kuhn_days": float(A["kuhn_days"].median()), "median_gsd_cell": float(A["gsd_cell"].median()),
                   "median_ratio_Deff_over_D0": float((A["D_eff"] / A["D0"]).median()),
                   "median_ratio_Deff_over_kuhn": float((A["D_eff"] / A["kuhn_days"]).median()),
                   "site_median_ratio_Deff_over_kuhn": float((site["D_eff"] / site["kuhn_days"]).median()),
                   "site_median_ratio_Deff_over_D0": float((site["D_eff"] / site["D0"]).median()),
                   "share_records_Deff_below_kuhn": float((A["D_eff"] < A["kuhn_days"]).mean()),
                   "median_reported_GrowSL": float(A["gsl"].median()) if A["gsl"].notna().any() else None,
                   "n_reported_GrowSL": int(A["gsl"].notna().sum()),
                   "by_class": {k: {"n": int((A["cls"] == k).sum()), "ratio_Deff_over_kuhn": float((A.loc[A["cls"] == k, "D_eff"] / A.loc[A["cls"] == k, "kuhn_days"]).median())}
                                for k in CLS if (A["cls"] == k).sum() >= 3}}
bs = [np.median((A["D_eff"] / A["kuhn_days"]).values[np.concatenate([np.where(A["site"] == s_)[0] for s_ in rng.choice(A["site"].unique(), A["site"].nunique())])]) for _ in range(4000)]
out["B_season"]["ratio_Deff_over_kuhn_site_bootstrap_ci95"] = ci(bs)
print("B", out["B_season"], flush=True)
save_json(out, "e23_kuhn_retransformation.json")
print("E23_DONE")
