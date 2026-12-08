#!/usr/bin/env python3
"""E31: the season terms on year-round eddy-covariance records of FLUXNET-CH4.

Data: Delwiche et al. (2021, ESSD), Appendix B, table B3 (Zenodo 10.5281/zenodo.4672601, CC BY 4.0): for each site the
mean annual CH4 flux and the mean CH4 flux of each quarter (g CH4-C m-2), averaged over the site's years.
Sites: freshwater wetlands classified as bog, fen or wet tundra, north of 45 N, with all four quarters reported (so
that the annual total covers the whole year). Sites within 60 km of a BAWLD cell centre form the BAWLD-domain subset.

A chamber study reports the mean flux of the sampled summer months. Two quarterly approximations bracket it: the mean
daily flux of July-September, and of April-September. Each is converted to an annual flux with our annualisation
(mean flux x days in months above 0 degC at the site, WorldClim 2.1, x k at 0 degC) and with the season term of Kuhn et
al. (2025) (mean flux x 30 x min(months above 1 degC, 6) x 1/0.83, or 1/0.70 for permafrost bogs), and compared with
the measured annual flux. Summed prediction / summed observation, with 95 % intervals from resampling sites; the
implied k (annual / (mean flux x D)) per site is also reported.
"""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
import rasterio
from sklearn.neighbors import BallTree

rng = np.random.default_rng(0)
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
C2CH4 = 16.04 / 12.01
# sheet "B3 - Metadata and Data" of Delwiche_2020_ESSD_Appendix_B.xlsx, header row 3, exported to CSV unchanged
X = pd.read_csv(ROOT + "/ext/fluxnetch4/delwiche2021_B3_sites.csv")
Q = ["JFM_flux_g_CH4-C_m-2", "AMJ_flux_g_CH4-C_m-2", "JAS_flux_g_CH4-C_m-2", "OND_flux_g_CH4-C_m-2"]
for c in Q + ["Ann_Flux_g_CH4-C_m-2", "LAT", "LON"]:
    X[c] = pd.to_numeric(X[c], errors="coerce")
cls_map = {"Bog": "Bog", "Fen": "Fen", "Wet tundra": "PermWet"}
S = X[X["SITE_CLASSIFICATION"].isin(cls_map) & (X["LAT"] >= 45)].copy()
S["complete"] = S[Q].notna().all(axis=1) & S["Ann_Flux_g_CH4-C_m-2"].notna()
listing = S[["SITE_ID", "SITE_CLASSIFICATION", "LAT", "LON", "YEAR_START", "YEAR_END", "complete"]].astype(str).values.tolist()
S = S[S["complete"]].copy()
S["cls"] = S["SITE_CLASSIFICATION"].map(cls_map)

T = np.zeros((len(S), 12))
for m in range(12):
    with rasterio.open(ROOT + f"/ext/worldclim_tavg/wc2.1_10m_tavg_{m + 1:02d}.tif") as r:
        T[:, m] = [v[0] for v in r.sample(list(zip(S["LON"], S["LAT"])))]
S["D0"] = np.where(T > 0, DAYS, 0).sum(1)
S["gsd_kuhn"] = 30 * np.minimum((T > 1).sum(1), 6)
B = pd.read_csv(ROOT + "/ext/kuhn2025/bawld_full.csv", usecols=["Lat.x", "Long.x"])
bt = BallTree(np.radians(B[["Lat.x", "Long.x"]].values), metric="haversine")
S["km_bawld_cell"] = bt.query(np.radians(S[["LAT", "LON"]].values), k=1)[0][:, 0] * 6371.0
e19 = json.load(open(RES + "/e19_budget.json")); k0 = e19["annualisation"]["k_wetland"]["0.0"]
NGS = {"Bog": 1 / 0.83, "Fen": 1 / 0.83, "PermWet": 1 / 0.83, "PermBog": 1 / 0.70}
obs = S["Ann_Flux_g_CH4-C_m-2"].values * C2CH4  # g CH4 m-2 yr-1
windows = {"JAS": S["JAS_flux_g_CH4-C_m-2"].values * C2CH4 * 1000 / 92,
           "AMJ_JAS": (S["AMJ_flux_g_CH4-C_m-2"].values + S["JAS_flux_g_CH4-C_m-2"].values) * C2CH4 * 1000 / 183}  # mg CH4 m-2 d-1


def ratio_ci(pred, ob, mask):
    i = np.where(mask)[0]
    r = float(pred[i].sum() / ob[i].sum())
    bs = [pred[j].sum() / ob[j].sum() for j in (rng.choice(i, len(i), replace=True) for _ in range(4000))]
    return {"n_sites": int(len(i)), "sum_ratio": r, "ci95": ci(np.array(bs)), "median_site_ratio": float(np.median(pred[i] / ob[i]))}


dom = S["km_bawld_cell"].values <= 60
site_D0 = dict(zip(S["SITE_ID"], S["D0"].round(1).tolist())); site_km = dict(zip(S["SITE_ID"], S["km_bawld_cell"].round(0).tolist()))
out = {"sites_considered": listing, "k0": k0, "D0_by_site": site_D0, "km_to_nearest_cell_by_site": site_km, "sites_used": S["SITE_ID"].tolist(), "in_bawld_domain": S.loc[dom, "SITE_ID"].tolist()}
for w, g in windows.items():
    p_o = g * S["D0"].values * k0 / 1000; p_k = g * S["gsd_kuhn"].values * S["cls"].map(NGS).values / 1000
    k_imp = obs * 1000 / (g * S["D0"].values)
    out[w] = {"all": {"ours": ratio_ci(p_o, obs, np.ones(len(S), bool)), "kuhn": ratio_ci(p_k, obs, np.ones(len(S), bool))},
              "bawld_domain": {"ours": ratio_ci(p_o, obs, dom), "kuhn": ratio_ci(p_k, obs, dom)},
              "implied_k": {"median": float(np.median(k_imp)), "range": [float(k_imp.min()), float(k_imp.max())],
                            "by_site": dict(zip(S["SITE_ID"], np.round(k_imp, 3).tolist()))}}
out["season_share_outside_AMJ_JAS"] = {"median": float(np.median((S["JFM_flux_g_CH4-C_m-2"] + S["OND_flux_g_CH4-C_m-2"]) / S[Q].sum(axis=1))),
                                       "by_site": dict(zip(S["SITE_ID"], ((S["JFM_flux_g_CH4-C_m-2"] + S["OND_flux_g_CH4-C_m-2"]) / S[Q].sum(axis=1)).round(3).tolist()))}
df = load(); wc_ = df["Class"].astype(str).str.strip().isin(["Bog", "Fen", "Marshes", "PermBog", "PermWet"])
ms_ = df.loc[wc_, "months"].astype(str).str.split(";")
out["chamber_sampled_month_share"] = {str(m): float(ms_.apply(lambda x: str(m) in x).mean()) for m in range(4, 11)}
out["annual_vs_quarter_sum"] = dict(zip(S["SITE_ID"], (S["Ann_Flux_g_CH4-C_m-2"] / S[Q].sum(axis=1)).round(3).tolist()))
# distance of each site to the nearest site used to estimate k (no screen is applied; reported for the independence of the test)
KC = pd.read_csv(RES + "/e23_season_records.csv")[["lat", "lon"]].drop_duplicates().values
_bk = BallTree(np.radians(KC), metric="haversine")
out["km_to_nearest_k_site_by_site"] = dict(zip(S["SITE_ID"], (_bk.query(np.radians(S[["LAT", "LON"]].values), k=1)[0][:, 0] * 6371.0).round(1).tolist()))
print(json.dumps(out), flush=True)
save_json(out, "e31_tower_season.json")
print("E31_DONE")
