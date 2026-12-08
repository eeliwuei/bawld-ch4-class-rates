#!/usr/bin/env python3
"""E28: point mode against class rates on independent records.

Training: BAWLD-CH4 static-chamber wetland records. Test: chamber records of Treat et al. (2018) that share no study
with BAWLD-CH4 and lie more than 10 km from its records (results/e24_treat_independent_chamber.csv).
Point models use predictors available for any coordinate: latitude, longitude, WorldClim 2.1 mean annual and
May-September temperature, months above 0 degC, and the BAWLD fractions of the nearest 0.5 degree cell; tuned ridge
(block-aware penalty) and the fixed gradient-boosting baseline. Class rates are the class means of the training records.
The BAWLD fractions are taken from the nearest cell without a distance limit, so outside the BAWLD domain they do not
describe the test location; the point models are therefore also fitted without them (location and climate only).
Scores: NSE on log10(flux + 10) and its gain over the training wetland mean; intervals resample test locations.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, struct
sys.path.insert(0, _p.CODE)
from core import *
import rasterio
from sklearn.neighbors import BallTree

rng = np.random.default_rng(0)
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
FR = ["WET", "BOG", "FEN", "MAR", "PEB", "WTU", "TUN", "BOR", "LAK", "RIV"]
f_ = open(_p.SRC + "/data/bawld_lc/BAWLD_V1.dbf", "rb"); hdr = f_.read(32)
nrec, hlen, rlen = struct.unpack("<I H H", hdr[4:12]); flds = []
for _ in range((hlen - 33) // 32):
    d_ = f_.read(32)
    if d_[0:1] in (b"\r", b""): break
    flds.append((d_[0:11].split(b"\x00")[0].decode("latin1"), d_[16]))
f_.seek(hlen); cells = []
for _ in range(nrec):
    rr = f_.read(rlen)
    if len(rr) < rlen: break
    o = 1; v = {}
    for nm, ln in flds: v[nm] = rr[o:o + ln].decode("latin1").strip(); o += ln
    cells.append(v)
C = pd.DataFrame({k: [float(x[k]) if x[k] not in ("", "-") else 0.0 for x in cells] for k in ["Lat", "Long"] + FR})
bt = BallTree(np.radians(C[["Lat", "Long"]].values), metric="haversine")


def features(lat, lon):
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    T = np.zeros((len(lat), 12))
    for m in range(12):
        with rasterio.open(ROOT + f"/ext/worldclim_tavg/wc2.1_10m_tavg_{m + 1:02d}.tif") as r:
            T[:, m] = [v[0] for v in r.sample(list(zip(lon, lat)))]
    T[T < -1e30] = np.nan
    j = bt.query(np.radians(np.c_[lat, lon]), k=1)[1][:, 0]
    X = np.column_stack([lat, lon, np.nanmean(T, 1), np.nanmean(T[:, 4:9], 1), np.nansum(np.where(T > 0, DAYS, 0), 1), C[FR].values[j]])
    return X


df = load()
cls = df["Class"].astype(str).str.strip().values
tr = np.isin(cls, WETC)
Xtr = features(df["lat"].values[tr], df["lon"].values[tr]); ytr = df["y"].values[tr]; btr = df["block"].values[tr]; ctr = cls[tr]
I = pd.read_csv(RES + "/e24_treat_independent_chamber.csv")
I = I[I["cls"].isin(WETC) & np.isfinite(I["gs_mean"])].reset_index(drop=True)
Xte = features(I["lat"].values, I["lon"].values); yte = np.log10(I["gs_mean"].values + 10); loc = I["loc"].values
dom = I["km_bawld_cell"].values <= 60
preds = {"wetland_mean": np.full(len(yte), ytr.mean()),
         "class_means": np.array([ytr[ctr == c].mean() for c in I["cls"]]),
         "point_ridge": GroupedRidge(btr).fit(Xtr, ytr).predict(Xte),
         "point_hgb_fixed": hgb().fit(np.nan_to_num(Xtr), ytr).predict(np.nan_to_num(Xte)),
         "point_ridge_no_map": GroupedRidge(btr).fit(Xtr[:, :5], ytr).predict(Xte[:, :5]),
         "point_hgb_fixed_no_map": hgb().fit(np.nan_to_num(Xtr[:, :5]), ytr).predict(np.nan_to_num(Xte[:, :5]))}
nse_ = lambda t, p: 1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)


def score(mask):
    us = pd.unique(loc[mask]); idx = {u: np.where(mask & (loc == u))[0] for u in us}
    res = {"n_records": int(mask.sum()), "n_locations": int(len(us))}
    for k, p in preds.items():
        if k == "wetland_mean":
            continue
        g = nse_(yte[mask], p[mask]) - nse_(yte[mask], preds["wetland_mean"][mask])
        bs = []
        for _ in range(4000):
            ii = np.concatenate([idx[u] for u in rng.choice(us, len(us), replace=True)])
            bs.append(nse_(yte[ii], p[ii]) - nse_(yte[ii], preds["wetland_mean"][ii]))
        res[k] = {"nse": float(nse_(yte[mask], p[mask])), "gain_over_wetland_mean": float(g), "gain_ci95": ci(bs)}
    # paired: class means minus point ridge
    bs = []
    for _ in range(4000):
        ii = np.concatenate([idx[u] for u in rng.choice(us, len(us), replace=True)])
        bs.append(nse_(yte[ii], preds["class_means"][ii]) - nse_(yte[ii], preds["point_ridge"][ii]))
    res["class_minus_point_ridge"] = {"diff": float(nse_(yte[mask], preds["class_means"][mask]) - nse_(yte[mask], preds["point_ridge"][mask])), "ci95": ci(bs)}
    return res


kmc = I["km_bawld_cell"].values
out = {"all_independent": score(np.ones(len(yte), bool)), "in_domain": score(dom), "n_features": int(Xtr.shape[1]), "n_features_no_map": 5,
       "outside_domain": {"n_records": int((~dom).sum()), "n_locations": int(pd.unique(loc[~dom]).size),
                          "km_to_nearest_cell_min_median_max": [float(np.min(kmc[~dom])), float(np.median(kmc[~dom])), float(np.max(kmc[~dom]))]}}
print(json.dumps(out), flush=True)
save_json(out, "e28_independent_point_vs_class.json")
print("E28_DONE")
