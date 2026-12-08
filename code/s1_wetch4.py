#!/usr/bin/env python3
"""SI sec:s-wetch4 / fig:s-wetch4: cross-scale illustration with WetCH4 (Ying et al. 2025), eddy-covariance-trained,
0.1 deg daily 2016-2022. Growing-season (June-August) mean at each chamber coordinate of the canonical
510-record table, averaged to sites. Descriptive only: non-contemporaneous, footprint-mismatched."""
import paths as _p  # repository layout (code/paths.py)
import sys, math
sys.path.insert(0, _p.CODE)
from core import *
import netCDF4 as nc
from scipy.stats import spearmanr

NCF = _p.SRC + "/data/wetch4/fch4_intensity.nc"
NMOL_TO_MGD = 16.043e-6 * 86400.0
df = load()
d = nc.Dataset(NCF)
fvar = [v for v in d.variables if d.variables[v].ndim == 3][0]
la = d.variables[[v for v in d.variables if v.lower() in ("lat", "latitude")][0]][:]
lo = d.variables[[v for v in d.variables if v.lower() in ("lon", "longitude")][0]][:]
tv = d.variables["time"]
dates = nc.num2date(tv[:], tv.units, only_use_cftime_datetimes=False)
jja = np.where(np.isin([t.month for t in dates], [6, 7, 8]))[0]
C = df.groupby("coord_id").agg(lat=("lat", "first"), lon=("lon", "first"))
inside = (C["lat"] >= la.min()) & (C["lat"] <= la.max())
ij = {k: (int(np.abs(la - r.lat).argmin()), int(np.abs(lo - r.lon).argmin())) for k, r in C[inside].iterrows()}
s = {k: 0.0 for k in ij}; n = {k: 0 for k in ij}
F = d.variables[fvar]
for t in jja:
    sl = np.ma.masked_invalid(F[int(t)])
    for k, (j, i) in ij.items():
        v = sl[j, i]
        if v is not np.ma.masked and np.isfinite(v):
            s[k] += float(v); n[k] += 1
d.close()
C["wetch4"] = [s[k] / n[k] * NMOL_TO_MGD if k in n and n[k] > 0 else np.nan for k in C.index]
df["wetch4"] = df["coord_id"].map(C["wetch4"])
S = df.groupby("SiteID").agg(obs=("CH4Av", "mean"), pred=("wetch4", "mean")).dropna()
O, P = S["obs"].values, S["pred"].values
k = math.ceil(0.1 * len(S))
top_p, top_o = np.argsort(-P)[:k], np.argsort(-O)[:k]
pos = np.clip(O, 0, None)
out = {"product": "WetCH4 v1 (Ying et al. 2025)", "flux_var": fvar, "jja_steps": int(len(jja)),
       "coords_in_domain": int(inside.sum()), "n_sites": int(len(S)), "nonpositive_site_means": int((O <= 0).sum()),
       "pearson_linear": float(np.corrcoef(O, P)[0, 1]), "spearman": float(spearmanr(O, P).correlation),
       "capture_top10": float(pos[top_p].sum() / pos.sum()), "capture_oracle": float(pos[top_o].sum() / pos.sum()),
       "random": k / len(S), "network_bias": float((P.sum() - O.sum()) / O.sum()),
       "mean_obs": float(O.mean()), "mean_pred": float(P.mean())}
print(json.dumps(out, indent=1))
S.to_csv(RES + "/s1_wetch4_sites.csv")
save_json(out, "s1_wetch4.json")
