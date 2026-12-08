#!/usr/bin/env python3
"""E11: position of three temperate Northeast Asian wetland areas relative to the climate of the compiled
chamber sites: WorldClim mean annual temperature and TerraClimate v1.1 May-September mean temperature (1981-2010)."""
import paths as _p  # repository layout (code/paths.py)
import sys, json
sys.path.insert(0, _p.CODE)
from core import *
import rasterio, netCDF4 as nc

PTS = {"lower Tumen River wetlands": (42.45, 130.55), "Sanjiang Plain (Honghe)": (47.78, 133.68),
       "Hani peatland, Changbai Mountains": (42.22, 126.52)}
df = load()
tc = pd.read_csv(ROOT + "/ext/climate/terraclimate_coord_clim.csv")
col = [c for c in tc.columns if c.startswith("tcclim_tmean_gs")][0]
site = df.merge(tc[["coord_id", col]], on="coord_id").groupby("SiteID").agg(gs=(col, "mean"), maat=("wc_maat", "mean"))
out = {"training": {"gs_max": float(site["gs"].max()), "gs_p95": float(site["gs"].quantile(0.95)), "maat_max": float(site["maat"].max()),
                    "lat_min": float(df["lat"].min()), "n_sites": int(len(site)), "column": col}}
URL = "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_terraclimate_{v}_1950_CurrentYear_GLOBE.nc"
dsx, dsn = nc.Dataset(URL.format(v="tmax")), nc.Dataset(URL.format(v="tmin"))
lat, lon = dsx.variables["lat"][:], dsx.variables["lon"][:]
tv = dsx.variables["time"]; dates = nc.num2date(tv[:], tv.units, only_use_cftime_datetimes=False)
idx = np.array([i for i, d in enumerate(dates) if 1981 <= d.year <= 2010 and 5 <= d.month <= 9])
B = _p.SRC + "/data/worldclim/wc2.1_10m_bio_1.tif"
with rasterio.open(B) as r:
    for k, (la, lo) in PTS.items():
        i, j = int(np.abs(lat - la).argmin()), int(np.abs(lon - lo).argmin())
        tx = dsx.variables["tmax"][idx[0]:idx[-1] + 1, i, j][idx - idx[0]]
        tn = dsn.variables["tmin"][idx[0]:idx[-1] + 1, i, j][idx - idx[0]]
        gs = float(np.mean((np.asarray(tx) + np.asarray(tn)) / 2))
        maat = float(list(r.sample([(lo, la)]))[0][0])
        out[k] = {"lat": la, "lon": lo, "tc_gs_1981_2010": gs, "wc_maat": maat,
                  "gs_above_warmest_site": gs - out["training"]["gs_max"], "n_sites_warmer_gs": int((site["gs"] >= gs).sum()),
                  "n_sites_warmer_maat": int((site["maat"] >= maat).sum())}
        print(k, out[k], flush=True)
save_json(out, "e11_ne_asia_domain.json")
