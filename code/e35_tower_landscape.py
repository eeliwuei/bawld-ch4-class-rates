#!/usr/bin/env python3
"""E35: the budget chain at landscape support. Do chamber class rates combined with the mapped wetland composition
reproduce eddy-covariance fluxes, on the linear scale that a budget sums?

Towers: (a) BAWLD-CH4 eddy-covariance records (growing-season mean flux), averaged per site; (b) FLUXNET-CH4 bog, fen
and wet-tundra sites north of 45 N with a July-September flux (Delwiche et al. 2021, table B3), July-September mean
daily flux; the main FLUXNET-CH4 result uses the towers within 60 km of a BAWLD cell centre.
Predictions of the growing-season mean, all trained on the static-chamber wetland records:
  own class     arithmetic mean of the tower's recorded class (BAWLD-CH4 towers with a wetland class)
  map, means    sum_c A_c mu_c / sum_c A_c over the BAWLD wetland classes of the nearest 0.5 degree cell
  map, medians  the same with class medians
  one rate      arithmetic mean of all wetland chamber records
  point model   tuned ridge on the 15 coordinate predictors of e28 (location, WorldClim, BAWLD cell fractions),
                back-transformed from log10(flux + 10) with a Duan smearing factor from its training residuals
Scores per tower set: summed prediction / summed observation (95 % interval from resampling sites), median
log10(prediction / observation) over sites with positive flux, Spearman correlation across sites.
"""
import sys, csv, struct
sys.path.insert(0, "/deepet/zhu_wetland_ai/bg_v2/code")
from core import *
import rasterio
from sklearn.neighbors import BallTree

rng = np.random.default_rng(0)
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
C2CH4 = 16.04 / 12.01
df = load()
cls = df["Class"].astype(str).str.strip().values; raw = df["CH4Av"].values.astype(float)
wet = np.isin(cls, WETC)
mu = {c: float(raw[cls == c].mean()) for c in WETC}; med = {c: float(np.median(raw[cls == c])) for c in WETC}
one = float(raw[wet].mean())
cells = pd.read_csv(RES + "/e19_cells.csv")
btc = BallTree(np.radians(cells[["lat", "lon"]].values), metric="haversine")

# point model, as in e28
FR = ["WET", "BOG", "FEN", "MAR", "PEB", "WTU", "TUN", "BOR", "LAK", "RIV"]
f_ = open("/deepet/zhu_wetland_ai/flux_upscale/data/bawld_lc/BAWLD_V1.dbf", "rb"); hdr = f_.read(32)
nrec, hlen, rlen = struct.unpack("<I H H", hdr[4:12]); flds = []
for _ in range((hlen - 33) // 32):
    d_ = f_.read(32)
    if d_[0:1] in (b"\r", b""): break
    flds.append((d_[0:11].split(b"\x00")[0].decode("latin1"), d_[16]))
f_.seek(hlen); bl = []
for _ in range(nrec):
    rr = f_.read(rlen)
    if len(rr) < rlen: break
    o = 1; v = {}
    for nm, ln in flds: v[nm] = rr[o:o + ln].decode("latin1").strip(); o += ln
    bl.append(v)
BC = pd.DataFrame({k: [float(x[k]) if x[k] not in ("", "-") else 0.0 for x in bl] for k in ["Lat", "Long"] + FR})
btb = BallTree(np.radians(BC[["Lat", "Long"]].values), metric="haversine")


def features(lat, lon):
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    T = np.zeros((len(lat), 12))
    for m in range(12):
        with rasterio.open(ROOT + f"/ext/worldclim_tavg/wc2.1_10m_tavg_{m + 1:02d}.tif") as r:
            T[:, m] = [v[0] for v in r.sample(list(zip(lon, lat)))]
    T[T < -1e30] = np.nan
    j = btb.query(np.radians(np.c_[lat, lon]), k=1)[1][:, 0]
    return np.column_stack([lat, lon, np.nanmean(T, 1), np.nanmean(T[:, 4:9], 1), np.nansum(np.where(T > 0, DAYS, 0), 1), BC[FR].values[j]])


Xtr = features(df["lat"].values[wet], df["lon"].values[wet]); ytr = df["y"].values[wet]
rm = GroupedRidge(df["block"].values[wet]).fit(Xtr, ytr)
smear = float(np.mean(10 ** (ytr - rm.predict(Xtr))))


def km_cell(lat, lon):
    return btc.query(np.radians(np.c_[lat, lon]), k=1)[0][:, 0] * 6371.0


def predict_all(lat, lon, own_cls=None):
    j = btc.query(np.radians(np.c_[lat, lon]), k=1)[1][:, 0]
    A = np.column_stack([cells["A_" + c].values[j] for c in WETC]); Aw = A.sum(1)
    P = {"map_means": np.where(Aw > 0, (A * np.array([mu[c] for c in WETC])).sum(1) / np.where(Aw > 0, Aw, 1), np.nan),
         "map_medians": np.where(Aw > 0, (A * np.array([med[c] for c in WETC])).sum(1) / np.where(Aw > 0, Aw, 1), np.nan),
         "one_rate": np.full(len(lat), one),
         "point_model": 10 ** rm.predict(np.nan_to_num(features(lat, lon))) * smear - 10}
    if own_cls is not None:
        P["own_class"] = np.array([mu.get(c, np.nan) for c in own_cls])
    return P


def score(obs, P, site):
    res = {}
    us = pd.unique(site)
    for k, p in P.items():
        ok = np.isfinite(p) & np.isfinite(obs)
        if ok.sum() < 3:
            continue
        o, q, s = obs[ok], p[ok], site[ok]
        idx = {u: np.where(s == u)[0] for u in pd.unique(s)}; uu = list(idx)
        bs = [q[ii].sum() / o[ii].sum() for ii in (np.concatenate([idx[u] for u in rng.choice(uu, len(uu), replace=True)]) for _ in range(4000))]
        pos = (o > 0) & (q > 0)
        res[k] = {"n_sites": int(len(uu)), "sum_ratio": float(q.sum() / o.sum()), "ci95": ci(np.array(bs)),
                  "median_log10_ratio": float(np.median(np.log10(q[pos] / o[pos]))) if pos.sum() else None,
                  "spearman": float(pd.Series(q).corr(pd.Series(o), method="spearman"))}
    return res


out = {"rates_mean": mu, "rates_median": med, "one_rate": one, "smearing_point_model": smear}
# (a) BAWLD-CH4 towers, one value per site
rows = list(csv.reader(open("/deepet/zhu_wetland_ai/flux_upscale/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace")))
h = rows[0]; ix = {c: i for i, c in enumerate(h)}
num = lambda r, c: float(r[ix[c]]) if r[ix[c]].strip() not in ("", "-", "NA") else np.nan
E = pd.DataFrame([dict(lat=num(r, "LatDec"), lon=num(r, "LongDec"), av=num(r, "CH4Av"), cls=r[ix["Class"]].strip(), site=r[ix["SiteID"]].strip(),
                       meth=r[ix["Meth"]].strip()) for r in rows[1:] if len(r) >= len(h)])
E = E[(E["meth"] == "E") & E["av"].notna() & E["lat"].notna()]
Ew = E[E["cls"].isin(WETC)]
Ea = E.groupby("site").agg(lat=("lat", "mean"), lon=("lon", "mean"), av=("av", "mean")).reset_index()
Pa = predict_all(Ea["lat"].values, Ea["lon"].values)
out["bawld_towers_all_records"] = {"n_records": int(len(E)), "n_sites": int(len(Ea)), "scores": score(Ea["av"].values, Pa, Ea["site"].values)}
Eb = Ew.groupby(["site", "cls"]).agg(lat=("lat", "mean"), lon=("lon", "mean"), av=("av", "mean")).reset_index()
Pb = predict_all(Eb["lat"].values, Eb["lon"].values, Eb["cls"].values)
out["bawld_towers_wetland_classes"] = {"n_records": int(len(Ew)), "n_site_classes": int(len(Eb)), "scores": score(Eb["av"].values, Pb, Eb["site"].values)}
# (b) FLUXNET-CH4 towers
F = pd.read_csv(ROOT + "/ext/fluxnetch4/delwiche2021_B3_sites.csv")
for c in ["LAT", "LON", "JAS_flux_g_CH4-C_m-2"]:
    F[c] = pd.to_numeric(F[c], errors="coerce")
F = F[F["SITE_CLASSIFICATION"].isin(["Bog", "Fen", "Wet tundra"]) & (F["LAT"] >= 45) & F["JAS_flux_g_CH4-C_m-2"].notna()].copy()
F["gs"] = F["JAS_flux_g_CH4-C_m-2"] * C2CH4 * 1000 / 92
cmap = {"Bog": "Bog", "Fen": "Fen", "Wet tundra": "PermWet"}
Pf = predict_all(F["LAT"].values, F["LON"].values, F["SITE_CLASSIFICATION"].map(cmap).values)
out["fluxnet_towers_JAS"] = {"n_sites": int(len(F)), "sites": F["SITE_ID"].tolist(), "scores": score(F["gs"].values, Pf, F["SITE_ID"].values)}
# towers within 60 km of a BAWLD cell centre (the BAWLD domain); the others take the composition of a distant cell
F["km_cell"] = km_cell(F["LAT"].values, F["LON"].values); dm = (F["km_cell"] <= 60).values
out["fluxnet_towers_JAS"]["km_to_nearest_cell"] = dict(zip(F["SITE_ID"], F["km_cell"].round(0).tolist()))
out["fluxnet_towers_JAS_in_domain"] = {"n_sites": int(dm.sum()), "sites": F.loc[dm, "SITE_ID"].tolist(),
                                       "scores": score(F["gs"].values[dm], {k: v[dm] for k, v in Pf.items()}, F["SITE_ID"].values[dm])}
out["bawld_towers_km_to_nearest_cell_max"] = float(max(km_cell(Ea["lat"].values, Ea["lon"].values).max(), km_cell(Eb["lat"].values, Eb["lon"].values).max()))
print(json.dumps(out), flush=True)
save_json(out, "e35_tower_landscape.json")
print("E35_DONE")
