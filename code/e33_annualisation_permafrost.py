#!/usr/bin/env python3
"""E33: does the annualisation factor differ between permafrost and non-permafrost wetlands, and between manual
chamber estimates and continuous measurements?

k = annual flux / (growing-season mean flux x days in months above 0 degC, WorldClim 2.1).
Sources: (1) BAWLD-CH4 static-chamber records with annual flux (results/e23_season_records.csv); (2) BAWLD-CH4
eddy-covariance records (results/e27_ec_season_records.csv); (3) records of Treat et al. (2018) without inconsistent
entries (results/e24_treat_season_records.csv; chambers, automatic chambers, eddy covariance); (4) FLUXNET-CH4 towers
(e31, July-September mean standing for the growing-season mean). Permafrost: classes PermBog and PermWet, the
permafrost flag of Treat et al., or the wet-tundra site class of FLUXNET-CH4. Continuous = eddy covariance or automatic
chambers. Records whose effective season (annual / growing-season mean) lies outside 30-365 days are set aside, as for
the second compilation. The main estimates use locations within 60 km of a BAWLD cell centre (the BAWLD domain).
Group factors are ratios of sums, as for k in e19: summed annual flux over summed growing-season mean x days, with one
source per 0.1 degree location (the first in the order above where locations repeat); intervals resample locations.
Medians of location values are reported as well. Budget sensitivities replace k0 for the PermBog and PermWet classes
(and, separately, for all classes) by the continuous-measurement factors, or scale k0 by the continuous/manual ratio.
"""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
from sklearn.neighbors import BallTree

rng = np.random.default_rng(0)
PERM = {"PermBog", "PermWet"}
C2CH4 = 16.04 / 12.01
rows = []
S = pd.read_csv(RES + "/e23_season_records.csv")
for _, r in S.iterrows():
    rows.append(dict(src="BAWLD chamber", lat=r["lat"], lon=r["lon"], perm=r["cls"] in PERM, cont=False, cls=r["cls"], an=r["an"], gs=r["av"], D0=r["D0"]))
E = pd.read_csv(RES + "/e27_ec_season_records.csv")
for _, r in E.iterrows():
    rows.append(dict(src="BAWLD tower", lat=r["lat"], lon=r["lon"], perm=r["cls"] in PERM, cont=True, cls=r["cls"], an=r["an"], gs=r["av"], D0=r["D0"]))
T = pd.read_csv(RES + "/e24_treat_season_records.csv")
T = T[~T["implausible"].astype(bool)]
for _, r in T.iterrows():
    m = str(r["Method"])
    rows.append(dict(src="Treat " + ("tower" if "EC" in m else ("automatic chamber" if "Auto" in m else "chamber")), lat=r["lat"], lon=r["lon"],
                     perm=r["cls"] in PERM, cont=("EC" in m) or ("Auto" in m), cls=r["cls"], an=r["annual"], gs=r["gs_mean"], D0=r["D0"]))
e31 = json.load(open(RES + "/e31_tower_season.json"))
F = pd.read_csv(ROOT + "/ext/fluxnetch4/delwiche2021_B3_sites.csv").set_index("SITE_ID")
for sid, kv in e31["JAS"]["implied_k"]["by_site"].items():
    an = float(F.loc[sid, "Ann_Flux_g_CH4-C_m-2"]) * C2CH4; gs = float(F.loc[sid, "JAS_flux_g_CH4-C_m-2"]) * C2CH4 * 1000 / 92
    rows.append(dict(src="FLUXNET-CH4 tower", lat=float(F.loc[sid, "LAT"]), lon=float(F.loc[sid, "LON"]), perm=F.loc[sid, "SITE_CLASSIFICATION"] == "Wet tundra",
                     cont=True, cls=F.loc[sid, "SITE_CLASSIFICATION"], an=an, gs=gs, D0=an * 1000 / (gs * float(kv))))
R = pd.DataFrame(rows)
R["k"] = 1000 * R["an"] / (R["gs"] * R["D0"]); R["D_eff"] = 1000 * R["an"] / R["gs"]
R = R[np.isfinite(R["k"]) & (R["k"] > 0)].copy()
cells = pd.read_csv(RES + "/e19_cells.csv")
R["km_bawld_cell"] = BallTree(np.radians(cells[["lat", "lon"]].values), metric="haversine").query(np.radians(R[["lat", "lon"]].values), k=1)[0][:, 0] * 6371.0
R_all = R.copy()
R = R[(R["D_eff"] >= 30) & (R["D_eff"] <= 365)].copy()
R["loc"] = R["lat"].round(1).astype(str) + "|" + R["lon"].round(1).astype(str)
R.to_csv(RES + "/e33_annualisation_records.csv", index=False)
ORDER = {s: i for i, s in enumerate(["BAWLD chamber", "BAWLD tower", "Treat chamber", "Treat automatic chamber", "Treat tower", "FLUXNET-CH4 tower"])}


def loc_table(D):
    D = D.assign(o=D["src"].map(ORDER))
    first = D.sort_values("o").groupby("loc")["src"].first()
    D = D[D["src"] == D["loc"].map(first)].assign(den=lambda d: d["gs"] * d["D0"] / 1000)
    return D.groupby("loc").agg(an=("an", "sum"), den=("den", "sum"), k_med=("k", "median"), perm=("perm", "first"), cont=("cont", "first"),
                                src=("src", "first"), km=("km_bawld_cell", "min")).reset_index()


def ros_ci(L):
    if len(L) == 0:
        return None
    a, d = L["an"].values, L["den"].values
    bs = []
    for _ in range(4000):
        ii = rng.choice(len(L), len(L), replace=True)
        bs.append(a[ii].sum() / d[ii].sum())
    mb = [np.median(rng.choice(L["k_med"].values, len(L))) for _ in range(2000)]
    return {"n_locations": int(len(L)), "ratio_of_sums": float(a.sum() / d.sum()), "ci95": ci(np.array(bs)),
            "median_of_locations": float(np.median(L["k_med"])), "median_ci95": ci(np.array(mb))}


def ratio_ci(A, B):
    bs = []
    for _ in range(4000):
        ia = rng.choice(len(A), len(A)); ib = rng.choice(len(B), len(B))
        bs.append((A["an"].values[ia].sum() / A["den"].values[ia].sum()) / (B["an"].values[ib].sum() / B["den"].values[ib].sum()))
    return {"ratio": float((A["an"].sum() / A["den"].sum()) / (B["an"].sum() / B["den"].sum())), "ci95": ci(np.array(bs))}


def analyse(Lsub):
    g = {}
    for cont in [False, True]:
        for perm in [False, True]:
            g[f"{'continuous' if cont else 'manual'}|{'permafrost' if perm else 'non-permafrost'}"] = ros_ci(Lsub[(Lsub["cont"] == cont) & (Lsub["perm"] == perm)])
    sel = lambda c, p: Lsub[(Lsub["cont"] == c) & (Lsub["perm"] == p)]
    rat = {"continuous_perm_over_nonperm": ratio_ci(sel(True, True), sel(True, False)), "manual_perm_over_nonperm": ratio_ci(sel(False, True), sel(False, False)),
           "perm_continuous_over_manual": ratio_ci(sel(True, True), sel(False, True)), "nonperm_continuous_over_manual": ratio_ci(sel(True, False), sel(False, False))}
    return g, rat


L = loc_table(R)
out = {"screen_effective_season_days": [30, 365], "n_records_before_screen": int(len(R_all)), "n_records_after_screen": int(len(R)),
       "excluded_by_screen": R_all.loc[~R_all.index.isin(R.index), ["src", "cls", "D_eff"]].round(1).astype(str).values.tolist(),
       "locations_outside_domain": L.loc[L["km"] > 60, ["loc", "src", "km"]].round(0).astype(str).values.tolist()}
g_dom, r_dom = analyse(L[L["km"] <= 60]); g_all, r_all = analyse(L)
out.update({"in_domain": {"groups": g_dom, "ratios": r_dom}, "all_locations": {"groups": g_all, "ratios": r_all}})

e19 = json.load(open(RES + "/e19_budget.json")); k0 = e19["annualisation"]["k_wetland"]["0.0"]
r_ = e19["point_estimates"]["record"]["rates"]
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
base = {c: float((cells["A_" + c] * r_[c] * cells["D0"]).sum() / 1e15) for c in WETC}
ref = float(sum(base[c] * k0 for c in WETC))
kp, kn = g_dom["continuous|permafrost"], g_dom["continuous|non-permafrost"]
bud = lambda kperm, knon: float(sum(base[c] * (kperm if c in PERM else knon) for c in WETC))
out["budget_0C_reference"] = ref; out["k0"] = k0
out["budget_share_permafrost_classes_reference"] = float(sum(base[c] for c in PERM) * k0 / ref)
out["budget_with_continuous_permafrost_k"] = {"value": bud(kp["ratio_of_sums"], k0), "lo": bud(kp["ci95"][0], k0), "hi": bud(kp["ci95"][1], k0)}
out["budget_with_continuous_k_all_classes"] = {"value": bud(kp["ratio_of_sums"], kn["ratio_of_sums"]), "lo": bud(kp["ci95"][0], kn["ci95"][0]), "hi": bud(kp["ci95"][1], kn["ci95"][1])}
rp, rn = r_dom["perm_continuous_over_manual"], r_dom["nonperm_continuous_over_manual"]
out["budget_k0_scaled_by_continuous_over_manual"] = {"permafrost_classes": bud(k0 * rp["ratio"], k0), "all_classes": bud(k0 * rp["ratio"], k0 * rn["ratio"])}
print(json.dumps(out), flush=True)
save_json(out, "e33_annualisation_permafrost.json")
print("E33_DONE")
