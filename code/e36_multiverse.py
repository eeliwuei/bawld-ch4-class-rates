#!/usr/bin/env python3
"""E36: specification curve. The 0-3 degC point budget and the season-term attribution over every combination of
defensible analysis choices:
  k estimator      ratio of sums (adopted), median of record ratios, mean of record ratios
  season threshold 0, 1, 2, 3 degC (D and k re-estimated together)
  rate weighting   records, sites, blocks (arithmetic class means)
  class areas      BAWLD central; peatland map four classes; peatland map with permafrost peat as permafrost bog
                   and BAWLD wet tundra; peatland map extent with BAWLD composition (marsh areas from BAWLD throughout)
For each specification: budget (Tg/yr) and the ratio of our season term to the published one on the same rates and
areas, sum A mu D k / sum A mu gsd NGS (gsd = the published growing-season days of each cell, NGS = 1/0.83, 1/0.70 for
permafrost bogs), as in the attribution of e19.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, itertools
sys.path.insert(0, _p.CODE)
from core import *
import rasterio

WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
cells = pd.read_csv(RES + "/e19_cells.csv"); H = pd.read_csv(RES + "/e29_cells.csv")
assert (cells["Cell_ID"].values == H["Cell_ID"].values).all()
e19 = json.load(open(RES + "/e19_budget.json")); an = e19["annualisation"]; pe = e19["point_estimates"]
lat = cells["lat"].values; lon = cells["lon"].values
T = np.zeros((len(cells), 12))
for m in range(12):
    with rasterio.open(ROOT + f"/ext/worldclim_tavg/wc2.1_10m_tavg_{m + 1:02d}.tif") as r:
        T[:, m] = [v[0] for v in r.sample(list(zip(lon, lat)))]
T[T < -1e30] = np.nan
miss = np.isnan(T).all(1)
if miss.any():  # as in e19: coastal cells take the nearest land cell
    from sklearn.neighbors import BallTree
    ok = np.where(~miss)[0]
    j = BallTree(np.radians(np.c_[lat[ok], lon[ok]]), metric="haversine").query(np.radians(np.c_[lat[miss], lon[miss]]), k=1)[1][:, 0]
    T[miss] = T[ok[j]]
D = {t: np.nansum(np.where(T > t, DAYS, 0.0), axis=1) for t in [0.0, 1.0, 2.0, 3.0]}
assert np.allclose(D[0.0], cells["D0"].values)
# published season days per cell (gs_days1 of Kuhn et al. 2025, matched by cell identifier as in e19)
kb_ = pd.read_csv(ROOT + "/ext/kuhn2025/bawld_full.csv", usecols=["Cell_ID", "gs_days1"])
gsd = cells["Cell_ID"].map(kb_.set_index("Cell_ID")["gs_days1"]).values.astype(float)
assert np.isfinite(gsd).all()
NGS = {"Bog": 1 / 0.83, "Fen": 1 / 0.83, "Marshes": 1 / 0.83, "PermWet": 1 / 0.83, "PermBog": 1 / 0.70}
Ab = {c: cells["A_" + c].values for c in WETC}
AREAS = {"BAWLD": Ab,
         "map_four_classes": {"Bog": H["H_Bog"].values, "Fen": H["H_Fen"].values, "Marshes": Ab["Marshes"], "PermBog": H["H_PermBog"].values, "PermWet": H["H_PermWet"].values},
         "map_permafrost_peat_as_bog": {"Bog": H["H_Bog"].values, "Fen": H["H_Fen"].values, "Marshes": Ab["Marshes"], "PermBog": H["H_PermBog"].values + H["H_PermWet"].values, "PermWet": Ab["PermWet"]},
         "map_extent_bawld_composition": {"Bog": H["C_Bog"].values, "Fen": H["C_Fen"].values, "Marshes": Ab["Marshes"], "PermBog": H["C_PermBog"].values, "PermWet": Ab["PermWet"]}}
KEST = {"ratio_of_sums": an["k_wetland"], "median_of_ratios": an["median_k_wetland"], "mean_of_ratios": an["mean_k_wetland"]}
RATES = {w: pe[w]["rates"] for w in ["record", "site", "block"]}
rows = []
for (ke, kd), t, (w, r_), (an_, A) in itertools.product(KEST.items(), [0.0, 1.0, 2.0, 3.0], RATES.items(), AREAS.items()):
    k = kd[str(t)]
    E = sum((A[c] * r_[c] * D[t] * k).sum() for c in WETC) / 1e15
    Ek = sum((A[c] * r_[c] * gsd * NGS[c]).sum() for c in WETC) / 1e15
    rows.append(dict(k_estimator=ke, threshold=t, weighting=w, areas=an_, k=k, budget_Tg=E, season_ratio_ours_over_published=E / Ek))
R = pd.DataFrame(rows)
R.to_csv(RES + "/e36_multiverse.csv", index=False)
q = lambda v: {"min": float(v.min()), "p05": float(np.percentile(v, 5)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
ref_ratio = float(R[(R.k_estimator == "ratio_of_sums") & (R.weighting == "record") & (R.areas == "BAWLD") & (R.threshold == 0.0)]["season_ratio_ours_over_published"].iloc[0])
assert abs(ref_ratio - e19["attribution"]["season_term_ratio_ours_over_kuhn"]) < 1e-9
out = {"n_specifications": int(len(R)), "budget": q(R["budget_Tg"]), "season_ratio": q(R["season_ratio_ours_over_published"]),
       "share_season_ratio_below_1": float((R["season_ratio_ours_over_published"] < 1).mean()),
       "by_choice": {col: {str(k): q(g["budget_Tg"]) for k, g in R.groupby(col)} for col in ["k_estimator", "threshold", "weighting", "areas"]},
       "season_ratio_by_k_estimator": {k: q(g["season_ratio_ours_over_published"]) for k, g in R.groupby("k_estimator")},
       "adopted_bawld": {"season_ratio_by_threshold": {str(t): float(R[(R.k_estimator == "ratio_of_sums") & (R.weighting == "record") & (R.areas == "BAWLD") & (R.threshold == t)]["season_ratio_ours_over_published"].iloc[0]) for t in [0.0, 1.0, 2.0, 3.0]},
                         "budget_by_threshold": {str(t): float(R[(R.k_estimator == "ratio_of_sums") & (R.weighting == "record") & (R.areas == "BAWLD") & (R.threshold == t)]["budget_Tg"].iloc[0]) for t in [0.0, 1.0, 2.0, 3.0]}},
       "variance_share_log_budget": {}}
ref0 = out["adopted_bawld"]["budget_by_threshold"]["0.0"]
out["adopted_0C_share_of_specifications_below"] = float((R["budget_Tg"] < ref0 - 1e-9).mean())
lb = np.log(R["budget_Tg"])
for col in ["k_estimator", "threshold", "weighting", "areas"]:
    out["variance_share_log_budget"][col] = float(R.assign(lb=lb).groupby(col)["lb"].mean().var(ddof=0) / lb.var(ddof=0))
print(json.dumps(out), flush=True)
save_json(out, "e36_multiverse.json")
print("E36_DONE")
