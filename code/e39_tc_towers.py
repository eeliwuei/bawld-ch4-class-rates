#!/usr/bin/env python3
"""E39 input: TerraClimate monthly 2-m temperature at the ABCFlux v2 Tier 1 towers of the E37 publication set.

Purpose: a measurement-year temperature that does not come from the tower `tair` field (which is faulty at several
towers, see e39_season_functional_form.json "tair_audit"), so that season length D in the measurement year can be
recomputed (Fable E40). Read-only, anonymous OPeNDAP (no account, login or key), the same THREDDS aggregations as
ext/climate/PROVENANCE.md (TerraClimate v1.1, ERA5 anomalies on WorldClim climatology).
Tower locations: results/e37_sites.csv rows of the ec_main set (all Tier 1). For each location the nearest grid cell
with finite values in all requested months is used (search over the 5 x 5 block around the nearest cell).
tmean = (tmax + tmin) / 2, months 1970-01 to the last month served.
Output: ext/climate/towers_tc/tc_towers_monthly.csv (location x year x month), ext/climate/towers_tc/provenance.json.
"""
import paths as _p  # repository layout (code/paths.py)
import os, json, datetime, time
import numpy as np, pandas as pd, netCDF4

ROOT = _p.ROOT
OUT = ROOT + "/ext/climate/towers_tc"
os.makedirs(OUT, exist_ok=True)
URL = "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_terraclimate_{v}_1950_CurrentYear_GLOBE.nc"
S = pd.read_csv(ROOT + "/results/e37_sites.csv")
S = S[S["sets"].fillna("").str.split(";").map(lambda x: "ec_main" in x)]
assert (S["tier"] == "Tier1").all() and len(S) == 43, len(S)
L = S[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
prov = {"run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "url_pattern": URL, "n_locations": int(len(L))}
rows = []
cellinfo = []
for v in ["tmax", "tmin"]:
    for att in range(6):
        try:
            d = netCDF4.Dataset(URL.format(v=v)); break
        except Exception as e:
            time.sleep(10)
    else:
        raise RuntimeError("cannot open " + v)
    lat = d.variables["lat"][:].astype(float); lon = d.variables["lon"][:].astype(float)
    tt = netCDF4.num2date(d.variables["time"][:], d.variables["time"].units)
    yrs = np.array([t.year for t in tt]); mos = np.array([t.month for t in tt])
    i0 = int(np.where(yrs == 1970)[0][0]); i1 = len(tt)
    prov[v] = {"version": getattr(d, "version", "NA"), "date_modified": getattr(d, "date_modified", "NA"),
               "time_first_last": [f"{yrs[i0]}-{mos[i0]:02d}", f"{yrs[-1]}-{mos[-1]:02d}"], "grid": [int(len(lat)), int(len(lon))]}
    for j, r in L.iterrows():
        ia = int(np.argmin(np.abs(lat - r["lat"]))); io = int(np.argmin(np.abs(lon - r["lon"])))
        for att in range(6):
            try:
                blk = d.variables[v][i0:i1, ia - 2:ia + 3, io - 2:io + 3]; break
            except Exception:
                time.sleep(10)
        else:
            raise RuntimeError(f"fetch failed {v} {j}")
        blk = np.ma.filled(blk.astype(float), np.nan)
        ok = np.isfinite(blk).all(0)
        best = None
        for a in range(5):
            for b in range(5):
                if ok[a, b]:
                    dd = np.hypot(lat[ia - 2 + a] - r["lat"], (lon[io - 2 + b] - r["lon"]) * np.cos(np.radians(r["lat"])))
                    if best is None or dd < best[0]:
                        best = (dd, a, b)
        assert best is not None, (v, j)
        ser = blk[:, best[1], best[2]]
        if v == "tmax":
            cellinfo.append({"lat": r["lat"], "lon": r["lon"], "cell_lat": float(lat[ia - 2 + best[1]]), "cell_lon": float(lon[io - 2 + best[2]]),
                             "km": float(best[0] * 111.2), "nearest_cell_valid": bool(best[1] == 2 and best[2] == 2)})
        for t_, x in zip(range(i0, i1), ser):
            rows.append({"lat": r["lat"], "lon": r["lon"], "year": int(yrs[t_]), "month": int(mos[t_]), "var": v, "value": float(x)})
    d.close()
T = pd.DataFrame(rows).pivot_table(index=["lat", "lon", "year", "month"], columns="var", values="value").reset_index()
T["tmean"] = (T["tmax"] + T["tmin"]) / 2
T.to_csv(OUT + "/tc_towers_monthly.csv", index=False)
prov["cells"] = cellinfo
json.dump(prov, open(OUT + "/provenance.json", "w"), indent=1)
print(json.dumps(prov)[:2000]); print("TC_TOWERS_DONE", len(T))
