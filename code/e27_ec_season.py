#!/usr/bin/env python3
"""E27: the two season terms on BAWLD-CH4 eddy-covariance wetland records that report annual and growing-season flux
(not used to estimate our annualisation factor; two of the five screened sites lie within 10 km of its calibration sites,
so the test is also reported without them)."""
import paths as _p  # repository layout (code/paths.py)
import sys, csv
sys.path.insert(0, _p.CODE)
from core import *
import rasterio
from sklearn.neighbors import BallTree
rng = np.random.default_rng(0)
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
NGS = {"Bog": 1 / 0.83, "Fen": 1 / 0.83, "Marshes": 1 / 0.83, "PermWet": 1 / 0.83, "PermBog": 1 / 0.70}
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
rows = list(csv.reader(open(_p.SRC + "/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace")))
h = rows[0]; ix = {c: i for i, c in enumerate(h)}
num = lambda r, c: float(r[ix[c]]) if r[ix[c]].strip() not in ("", "-", "NA") else np.nan
E = pd.DataFrame([dict(lat=num(r, "LatDec"), lon=num(r, "LongDec"), av=num(r, "CH4Av"), an=num(r, "CH4An"), cls=r[ix["Class"]].strip(),
                       site=r[ix["SiteID"]].strip(), meth=r[ix["Meth"]].strip()) for r in rows[1:] if len(r) >= len(h)])
E = E[(E["meth"] == "E") & E["cls"].isin(WETC) & (E["av"] > 5) & (E["an"] > 0) & E["lat"].notna()].reset_index(drop=True)
T = np.zeros((len(E), 12))
for m in range(12):
    with rasterio.open(ROOT + f"/ext/worldclim_tavg/wc2.1_10m_tavg_{m + 1:02d}.tif") as r:
        T[:, m] = [v[0] for v in r.sample(list(zip(E["lon"], E["lat"])))]
T[T < -1e30] = np.nan
E["D0"] = np.nansum(np.where(T > 0, DAYS, 0), axis=1)
B = pd.read_csv(ROOT + "/ext/kuhn2025/bawld_full.csv", usecols=["Lat.x", "Long.x", "gs_days1"])
j = BallTree(np.radians(B[["Lat.x", "Long.x"]].values), metric="haversine").query(np.radians(E[["lat", "lon"]].values), k=1)[1][:, 0]
E["gsd"] = B["gs_days1"].values[j]
E = E[E["D0"] > 0].copy()
k0 = json.load(open(RES + "/e19_budget.json"))["annualisation"]["k_wetland"]["0.0"]
E["D_eff"] = 1000 * E["an"] / E["av"]
E["p_ours"] = E["av"] * E["D0"] * k0 / 1000; E["p_kuhn"] = E["av"] * E["gsd"] * E["cls"].map(NGS) / 1000
def summ(pred, D=None):
    D = E if D is None else D
    lr = np.log10(pred / D["an"].values); us = D["site"].unique(); idx = {u: np.where(D["site"].values == u)[0] for u in us}
    bs = [(lambda ii: (np.median(lr[ii]), pred[ii].sum() / D["an"].values[ii].sum()))(np.concatenate([idx[u] for u in rng.choice(us, len(us))])) for _ in range(4000)]
    return {"median_log10_bias": float(np.median(lr)), "bias_ci95": ci([b[0] for b in bs]), "sum_ratio": float(pred.sum() / D["an"].sum()), "sum_ratio_ci95": ci([b[1] for b in bs])}
out = {"n_records": int(len(E)), "n_sites": int(E["site"].nunique()), "classes": E["cls"].value_counts().to_dict(),
       "median_D_eff": float(E["D_eff"].median()), "range_D_eff": [float(E["D_eff"].min()), float(E["D_eff"].max())],
       "ours": summ(E["p_ours"].values), "kuhn_season_term": summ(E["p_kuhn"].values)}
# the screen applied to the second compilation: an effective season (annual / growing-season mean) of 30-365 days
Es = E[(E["D_eff"] >= 30) & (E["D_eff"] <= 365)].copy()
out["screened_30_365_days"] = {"n_records": int(len(Es)), "n_sites": int(Es["site"].nunique()), "excluded_D_eff": sorted(E.loc[~E.index.isin(Es.index), "D_eff"].round(1).tolist()),
                               "ours": summ(Es["p_ours"].values, Es), "kuhn_season_term": summ(Es["p_kuhn"].values, Es)}
# two BAWLD-CH4 towers share a site with the chamber records used to estimate k: screened records without sites within
# 10 km of a calibration site (the rule of e24 and e37); E and the records file are unchanged
KC = pd.read_csv(RES + "/e23_season_records.csv")[["lat", "lon"]].drop_duplicates().values
def km_to_k_site(lat, lon, flip=True):
    t = BallTree(np.radians(KC), metric="haversine")
    d1 = t.query(np.radians(np.c_[lat, lon]), k=1)[0][:, 0]
    if not flip:
        return d1 * 6371.0
    d2 = t.query(np.radians(np.c_[lat, -np.asarray(lon)]), k=1)[0][:, 0]  # longitude sign errors
    return np.minimum(d1, d2) * 6371.0
kmk = pd.Series(km_to_k_site(Es["lat"].values, Es["lon"].values), index=Es.index)               # screening rule (as in e37)
kmt = pd.Series(km_to_k_site(Es["lat"].values, Es["lon"].values, flip=False), index=Es.index)   # great-circle distance
out["screened_30_365_days"]["km_to_nearest_k_site_by_site"] = {s_: round(float(kmt[Es["site"] == s_].min()), 1) for s_ in Es["site"].unique()}
out["screened_30_365_days"]["km_k_site_rule_by_site"] = {s_: round(float(kmk[Es["site"] == s_].min()), 1) for s_ in Es["site"].unique()}
Ef = Es[kmk > 10].copy()
out["screened_far_from_k_sites"] = {"rule": "screened 30-365 days and more than 10 km from every site used to estimate k (results/e23_season_records.csv)",
                                    "n_records": int(len(Ef)), "n_sites": int(Ef["site"].nunique()),
                                    "sites_dropped": sorted(set(Es["site"]) - set(Ef["site"])),
                                    "ours": summ(Ef["p_ours"].values, Ef), "kuhn_season_term": summ(Ef["p_kuhn"].values, Ef)}
out["screened_far_from_k_sites"]["sum_ratio_by_site"] = {t_: {s_: float(g[c_].sum() / g["an"].sum()) for s_, g in Ef.groupby("site")}
                                                         for t_, c_ in (("ours", "p_ours"), ("kuhn_season_term", "p_kuhn"))}
print(json.dumps(out), flush=True)
E.to_csv(RES + "/e27_ec_season_records.csv", index=False)
save_json(out, "e27_ec_season.json")
print("E27_DONE")
