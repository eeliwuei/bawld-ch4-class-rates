#!/usr/bin/env python3
"""E29: the area term. The 0 degC budget with class areas from an independent peatland map instead of BAWLD.

Areas: Hugelius et al. (2020, PNAS; Bolin Centre version 2), 10 km grids in the World Azimuthal Equidistant projection
(centred at 0 N, 0 E) of the percentage of each pixel covered by permafrost peatland (Histel) and non-permafrost
peatland (Histosol), and the regional percentage of each that is ombrotrophic or minerotrophic. True pixel areas
divide the nominal 100 km2 by the areal scale of the projection at the pixel centre. Pixels are assigned to the
0.5 degree BAWLD cell that contains their centre; pixels outside the 23 469 budget cells are ignored.

Class mapping, as for the labels of the second compilation: Histosol ombrotrophic -> Bog, Histosol minerotrophic -> Fen,
Histel ombrotrophic -> PermBog, Histel minerotrophic -> PermWet. The map has no marsh class, so marsh areas stay BAWLD.
Variants: (a) all four classes from the peatland map; (b) Histels all to PermBog, wet tundra from BAWLD (BAWLD wet
tundra includes mineral wetlands that a peat map does not cover); (c) peat extent from the map, split among the BAWLD
peat classes of each cell by their BAWLD shares (cells without BAWLD peat classes use the map's own split); this
separates extent from composition. Rates (arithmetic class means), D (months above 0 degC) and k as in e19.
"""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
import rasterio
from pyproj import CRS, Proj, Transformer

WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
D_ = ROOT + "/ext/hugelius2020v2/Northern_peatland_maps_Hugeliusetal2020/Hugelius_etal_2020_PNAS_supplement_grids_10km_Int_WAED/"


def grid(name):
    with rasterio.open(D_ + name + ".tif") as r:
        a = r.read(1).astype(float); a[a == r.nodata] = np.nan
        return a, r.transform, r.crs


hel, tr, crs = grid("Histel_fraction"); hsl, _, _ = grid("Histosol_fraction")
hel_o, _, _ = grid("Histel_ombrotrophic"); hel_m, _, _ = grid("Histel_minerotrophic")
hsl_o, _, _ = grid("Histosol_ombrotrophic"); hsl_m, _, _ = grid("Histosol_minerotrophic")
rows, cols = np.indices(hel.shape)
x = tr.c + (cols + 0.5) * tr.a; y = tr.f + (rows + 0.5) * tr.e
src = CRS.from_wkt(crs.to_wkt())
lon, lat = Transformer.from_crs(src, CRS.from_epsg(4326), always_xy=True).transform(x.ravel(), y.ravel())
lon = np.asarray(lon); lat = np.asarray(lat)
ok = np.isfinite(lat) & np.isfinite(lon) & (lat >= 23)
fac = Proj(src).get_factors(lon[ok], lat[ok])
area = np.full(lat.size, np.nan); area[ok] = 1e8 / np.asarray(fac.areal_scale)  # m2
H = {k: np.nan_to_num(v.ravel()) / 100 for k, v in dict(hel=hel, hsl=hsl, hel_o=hel_o, hel_m=hel_m, hsl_o=hsl_o, hsl_m=hsl_m).items()}
tot_hel = np.nansum(H["hel"][ok] * area[ok]) / 1e12; tot_hsl = np.nansum(H["hsl"][ok] * area[ok]) / 1e12
out = {"map_totals_north_of_23N_Mkm2": {"Histel": float(tot_hel), "Histosol": float(tot_hsl), "peatland": float(tot_hel + tot_hsl)},
       "areal_scale_range": [float(np.min(fac.areal_scale)), float(np.max(fac.areal_scale))]}
print(json.dumps(out), flush=True)

# assign to BAWLD cells
cells = pd.read_csv(RES + "/e19_cells.csv")
key = lambda la, lo: (np.round((np.floor(la * 2) / 2 + 0.25) * 100).astype(int) * 100000 + np.round((np.floor(lo * 2) / 2 + 0.25) * 100).astype(int))
ckey = key(cells["lat"].values - 0.25 + 1e-9, cells["lon"].values - 0.25 + 1e-9)
idx = pd.Series(np.arange(len(cells)), index=ckey)
m = ok & (lat >= 44)
pk = key(lat[m], lon[m]); ci_ = idx.reindex(pk).values
inn = np.isfinite(ci_); ci_ = ci_[inn].astype(int)
am = area[m][inn]
def per_cell(v):
    return np.bincount(ci_, weights=v[m][inn] * am, minlength=len(cells))
Hc = {"Bog": per_cell(H["hsl"] * H["hsl_o"]), "Fen": per_cell(H["hsl"] * H["hsl_m"]),
      "PermBog": per_cell(H["hel"] * H["hel_o"]), "PermWet": per_cell(H["hel"] * H["hel_m"])}
peat_c = per_cell(H["hsl"] + H["hel"])
out["pixels_in_budget_cells"] = int(inn.sum()); out["cells_with_map_peat"] = int((peat_c > 0).sum())
out["map_peat_in_budget_cells_Mkm2"] = float(peat_c.sum() / 1e12)

e19 = json.load(open(RES + "/e19_budget.json"))
r_ = e19["point_estimates"]["record"]["rates"]; k0 = e19["annualisation"]["k_wetland"]["0.0"]
D0 = cells["D0"].values; LAT = cells["lat"].values
Ab = {c: cells["A_" + c].values for c in WETC}


def budget(A):
    by = {c: float((A[c] * r_[c] * D0 * k0).sum() / 1e15) for c in WETC}
    return {"total_Tg": float(sum(by.values())), "by_class_Tg": by, "areas_Mkm2": {c: float(A[c].sum() / 1e12) for c in WETC},
            "by_lat_band_Tg": {f"{lo_}-{lo_ + 10}": float((sum(A[c] * r_[c] for c in WETC) * D0 * k0)[(LAT >= lo_) & (LAT < lo_ + 10)].sum() / 1e15)
                               for lo_ in range(40, 90, 10)}}


ref = budget(Ab)
va = budget({"Bog": Hc["Bog"], "Fen": Hc["Fen"], "Marshes": Ab["Marshes"], "PermBog": Hc["PermBog"], "PermWet": Hc["PermWet"]})
vb = budget({"Bog": Hc["Bog"], "Fen": Hc["Fen"], "Marshes": Ab["Marshes"], "PermBog": Hc["PermBog"] + Hc["PermWet"], "PermWet": Ab["PermWet"]})
peatB = Ab["Bog"] + Ab["Fen"] + Ab["PermBog"]
sh = {c: np.where(peatB > 0, Ab[c] / np.where(peatB > 0, peatB, 1), np.nan) for c in ["Bog", "Fen", "PermBog"]}
mapB = Hc["Bog"] + Hc["Fen"] + Hc["PermBog"] + Hc["PermWet"]
vc_A = {"Marshes": Ab["Marshes"], "PermWet": Ab["PermWet"]}
for c, own in [("Bog", Hc["Bog"]), ("Fen", Hc["Fen"]), ("PermBog", Hc["PermBog"] + Hc["PermWet"])]:
    vc_A[c] = np.where(peatB > 0, mapB * np.nan_to_num(sh[c]), own)
vc = budget(vc_A)
out.update({"rates": r_, "k0": k0, "reference_bawld_areas": ref, "a_map_four_classes": va, "b_map_bog_fen_permbog_bawld_wet_tundra": vb,
            "c_map_extent_bawld_composition": vc,
            "ratios_to_reference": {"a": va["total_Tg"] / ref["total_Tg"], "b": vb["total_Tg"] / ref["total_Tg"], "c": vc["total_Tg"] / ref["total_Tg"]},
            "bawld_areas_only_mc": e19["monte_carlo"]["areas_only"]})
# cell-level agreement of peat extent: BAWLD bog+fen+permafrost bog against map peat
both = (peatB > 0) | (mapB > 0)
w_ = cells["wet_m2"].values
out["cell_peat_extent"] = {"spearman": float(pd.Series(peatB[both]).corr(pd.Series(mapB[both]), method="spearman")),
                           "bawld_peat_Mkm2": float(peatB.sum() / 1e12), "map_peat_Mkm2": float(mapB.sum() / 1e12)}
print(json.dumps({k: v for k, v in out.items() if k not in ("rates",)}), flush=True)
pd.DataFrame({"Cell_ID": cells["Cell_ID"], **{"H_" + c: Hc[c] for c in ["Bog", "Fen", "PermBog", "PermWet"]},
              **{"C_" + c: vc_A[c] for c in ["Bog", "Fen", "PermBog"]}}).to_csv(RES + "/e29_cells.csv", index=False)
save_json(out, "e29_area_term.json")
print("E29_DONE")
