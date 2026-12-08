#!/usr/bin/env python3
"""E21: paired difference to the climatology for every point-mode predictor family and extraction.

For each feature set (map products x radii, terrain/soil/permafrost/optical/radar groups, time-matched
TerraClimate, Sentinel-2), alone and added to the legacy tier T3: block-aware ridge, leave-one-block-out.
Delta NSE = NSE(set) - NSE(climatology), paired block bootstrap (blocks resampled jointly).
Per family the extraction with the highest Delta is reported, which favours point mode.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time
sys.path.insert(0, _p.CODE)
from core import *
from features import build, merged
import warnings
warnings.filterwarnings("ignore")

t0 = time.time()
df = load(); M = merged(df)
y = df["y"].values; blk = df["block"].values; N = len(df)
lobo = groups_to_folds(blk)
T3 = legacy_tiers(df)["T3"]
null = oof_fn(lambda tr, te: np.full(len(te), y[tr].mean()), lobo, N)
has = lambda c: c in M.columns
X_of = lambda cl: M[cl].apply(pd.to_numeric, errors="coerce").values.astype(float)

WC = ["tree", "shrub", "grass", "herbwet", "mosslichen", "water", "bare", "snowice"]
CCI = ["tree", "shrub", "grass", "herb_all", "flooded", "flooded_tree", "flooded_shrubherb", "lichenmoss", "sparse", "water", "bare", "snow"]
GLWD = ["g_peat_ab_open", "g_peat_ab_forest", "g_nonpeat_open", "g_nonpeat_forest", "g_openwater", "g_wet_all",
        "g_peat_all", "g_saturated", "g_flooded", "c00_dryland"]
GSW = ["occ_mean", "occ_gt0", "occ_gt50", "seas_mean"]
FAM = {}  # family -> {extraction: columns}
FAM["BAWLD 0.5deg"] = {"cell": ["g_WET", "g_PEB", "g_WTU", "g_MAR", "g_BOG", "g_FEN", "g_TUN", "g_BOR", "g_LAK", "g_RIV"]}
FAM["GLWD v2"] = {r: [f"glwd_{c}_{'px' if r == 0 else 'r%d' % r}" for c in GLWD] for r in [0, 1000, 2000, 5000, 10000, 25000]}
FAM["ESA CCI LC"] = {r: [f"cci_{c}_r{r}" for c in CCI] for r in [300, 1000, 3000]}
FAM["WorldCover"] = {r: [f"wc10_{c}_r{r}" for c in WC] for r in [50, 100, 250, 500, 1000, 2000, 5000]}
FAM["JRC surface water"] = {r: [f"gsw_{c}_r{r}" for c in GSW] for r in [50, 100, 250, 500, 1000, 2000, 5000]}
FAM["PEATMAP"] = {int(c.split("_r")[-1]): [c] for c in M.columns if c.startswith("peatmap_frac_r")}
pick = lambda pre, r=None: [p if r is None else f"{p}_r{r}" for p in pre if has(p if r is None else f"{p}_r{r}")]
FAM["Terrain"] = {r: pick(["hand_med", "hand_mean", "hand_p10", "hand_p90", "hand_lt1", "hand_lt5", "twi_med", "twi_mean", "twi_p10", "twi_p90",
                           "slope_mean", "tpi300_mean", "tpi1000_mean", "elev_mean"], r) for r in [0, 100, 250, 500, 1000, 2000]}
FAM["SoilGrids"] = {"all": [c for c in M.columns if c.startswith("sg_")]}
FAM["Permafrost"] = {"all": [c for c in M.columns if c.startswith("pf_") and c != "pf_zone"]}
FAM["MODIS"] = {"all": pick(["modis_ndvi_ja_px", "modis_evi_ja_px", "modis_ndvi_ja_3x3", "modis_evi_ja_3x3"])}
FAM["ALOS PALSAR"] = {r: pick(["palsar_hh_db", "palsar_hv_db", "palsar_waterfrac"], r) for r in [0, 100, 250, 500, 1000]}
FAM["Sentinel-1"] = {r: pick(["s1_vv_db", "s1_vh_db"], r) for r in [0, 100, 250, 500, 1000]}
FAM["Sentinel-2"] = {r: pick(["s2_ndvi", "s2_ndwi", "s2_ndmi"], r) for r in [100, 250, 500, 1000]}
FAM = {f: {k: v for k, v in d.items() if v and all(has(c) for c in v)} for f, d in FAM.items()}
FAM = {f: d for f, d in FAM.items() if d}
TC = {"samp": "re:^tc_(tmean|ppt|soil|aet|pet|def)_samp$", "samp_s3": "re:^tc_(tmean|ppt|soil|aet|pet|def)_samp_s3$",
      "gs": "re:^tc_(tmean|ppt|soil|aet|def)_gs$|^tc_gdd0_gs$", "clim": "re:^tcclim_", "anom": "re:^tcanom_.*_samp$"}

out = {"null_nse": nse(y, null), "sets": {}}
rows = []


def run(fam, ext, X):
    for mode, Z in [("alone", X), ("T3+", np.column_stack([T3, X]))]:
        p = oof_gridge(Z, y, lobo, blk)
        d = nse(y, p) - nse(y, null)
        (lo, hi), p_le0 = paired_diff_ci(y, null, p, blk, B=2000)
        rows.append(dict(family=fam, extraction=str(ext), mode=mode, n_cols=Z.shape[1], nse=nse(y, p), delta=d, lo=lo, hi=hi, p_le0=p_le0))
        print(fam, ext, mode, round(d, 4), [round(lo, 4), round(hi, 4)], flush=True)


for fam, d in FAM.items():
    for ext, cl in d.items():
        run(fam, ext, X_of(cl))
for ext, spec in TC.items():
    X, _ = build(df, spec)
    run("TerraClimate", ext, X)
R = pd.DataFrame(rows)
R.to_csv(RES + "/e21_family_delta.csv", index=False)
best = R.loc[R.groupby("family")["delta"].idxmax()]
out["best_per_family"] = best.set_index("family")[["extraction", "mode", "nse", "delta", "lo", "hi"]].to_dict("index")
out["max_upper_bound_over_all_sets"] = float(R["hi"].max())
out["max_upper_bound_of_best_per_family"] = float(best["hi"].max())
out["n_sets"] = int(len(R)); out["n_sets_lo_above_zero"] = int((R["lo"] > 0).sum())
save_json(out, "e21_family_delta.json")
print(json.dumps({k: v for k, v in out.items() if k != "best_per_family"}))
print(best.round(4).to_string())
print("E21_DONE %.0fs" % (time.time() - t0))
