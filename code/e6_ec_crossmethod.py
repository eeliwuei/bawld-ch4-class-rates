#!/usr/bin/env python3
"""E6: cross-method transfer. Chamber-trained models predict the 35 eddy-covariance records of
BAWLD-CH4 (method flag E). For each EC record, every chamber record from the same connected
study-site block (if the EC site is also a chamber site) is removed from training, so the test is
independent in measurement type and in study-site component.
"""
import sys, csv, time
sys.path.insert(0, "/deepet/zhu_wetland_ai/bg_v2/code")
from core import *
import rasterio, struct
from scipy.stats import spearmanr

B = "/deepet/zhu_wetland_ai/flux_upscale"
MISS = {"", "-", "NA", "NAN", "NULL", "#N/A", "na", "nan"}


def fn(s):
    s = (s or "").strip()
    if s in MISS:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


rows = [r for r in csv.reader(open(B + "/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace"))]
h = rows[0]; ix = {c: i for i, c in enumerate(h)}
rec = [r for r in rows[1:] if len(r) >= len(h)]
C = lambda r, n: (r[ix[n]] if ix[n] < len(r) else "")
k545 = [r for r in rec if np.isfinite(fn(C(r, "log.CH4")))]
pr = [q for q in csv.reader(open(B + "/data/proxies_cache.csv", encoding="utf-8"))]
pj = {c: i for i, c in enumerate(pr[0])}
P545 = np.array([[fn(q[pj[c]]) for c in ("wad2m", "hand", "ccism_sm")] for q in pr[1:]])
em = np.array([C(r, "Meth").strip() == "E" for r in k545])
ec = [r for r, m in zip(k545, em) if m]
PE = P545[em]
lat = np.array([fn(C(r, "LatDec")) for r in ec]); lon = np.array([fn(C(r, "LongDec")) for r in ec])
with rasterio.open(B + "/data/worldclim/wc2.1_10m_bio_1.tif") as s1, rasterio.open(B + "/data/worldclim/wc2.1_10m_bio_12.tif") as s2:
    p = list(zip(lon, lat))
    maat = np.array([v[0] for v in s1.sample(p)], float); mapp = np.array([v[0] for v in s2.sample(p)], float)
E = pd.DataFrame({"SiteID": [C(r, "SiteID").strip() for r in ec], "Class": [C(r, "Class").strip() for r in ec],
                  "CH4Av": [fn(C(r, "CH4Av")) for r in ec], "lat": lat, "lon": lon, "wc_maat": maat, "wc_map": mapp,
                  "wad2m": PE[:, 0], "hand": PE[:, 1], "ccism_sm": PE[:, 2]})
E["y"] = np.log10(E["CH4Av"] + 10.0)

df = load()
y = df["y"].values; raw = df["CH4Av"].values.astype(float)
cls = df["Class"].astype(str).str.strip().values
site2blk = dict(zip(df["SiteID"], df["block"]))
X3 = df[["lat", "lon", "wc_maat", "wc_map", "wad2m", "hand", "ccism_sm"]].values.astype(float)
XE = E[["lat", "lon", "wc_maat", "wc_map", "wad2m", "hand", "ccism_sm"]].values.astype(float)

pred = {k: np.full(len(E), np.nan) for k in ["M2_classmean_log", "M2_classmean_raw", "M1_hgb", "M1_ridge", "null"]}
for i in range(len(E)):
    b = site2blk.get(E["SiteID"][i])
    tr = np.where(df["block"].values != b)[0] if b is not None else np.arange(len(df))
    c = E["Class"][i]
    m = pd.Series(y[tr]).groupby(cls[tr]).mean()
    mr = pd.Series(raw[tr]).groupby(cls[tr]).mean()
    pred["M2_classmean_log"][i] = m.get(c, y[tr].mean())
    pred["M2_classmean_raw"][i] = np.log10(max(mr.get(c, raw[tr].mean()), -9.99) + 10)
    pred["M1_hgb"][i] = hgb().fit(X3[tr], y[tr]).predict(XE[[i]])[0]
    pred["M1_ridge"][i] = ridge_pipe().fit(X3[tr], y[tr]).predict(XE[[i]])[0]
    pred["null"][i] = y[tr].mean()

yE = E["y"].values
out = {"n": len(E), "n_sites": E["SiteID"].nunique(), "n_with_class": int((E["Class"] != "-").sum()),
       "sites_shared_with_chamber": sorted(set(E["SiteID"]) & set(df["SiteID"]))}
rng = np.random.default_rng(0)
sites = E["SiteID"].values
for k, p in pred.items():
    bs = block_bootstrap(lambda idx: nse(yE[idx], p[idx]), sites, B=2000)
    out[k] = {"nse": round(nse(yE, p), 3), "ci_site_bootstrap": [round(v, 3) for v in ci(bs)],
              "spearman": round(float(spearmanr(yE, p).correlation), 3),
              "mean_bias_log10": round(float(np.mean(p - yE)), 3)}
    wc = E["Class"].values != "-"
    out[k]["nse_classed_only"] = round(nse(yE[wc], p[wc]), 3)
    print(k, out[k], flush=True)
E.assign(**pred).to_csv(RES + "/e6_ec_predictions.csv", index=False)
save_json(out, "e6_ec_crossmethod.json")
print("E6_DONE")
