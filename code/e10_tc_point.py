#!/usr/bin/env python3
"""E10: time-matched TerraClimate predictors in point mode (fixed HGBR and fold-internal ridge, LOBO)."""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
from features import build
df = load(); y = df["y"].values; blk = df["block"].values; lobo = groups_to_folds(blk)
SAMP = "re:^tc_(tmean|ppt|soil|aet|pet|def)_samp$"
SETS = {"TC_samp": SAMP, "TC_samp_s3": "re:^tc_(tmean|ppt|soil|aet|pet|def)_samp_s3$", "TC_gs": "re:^tc_(tmean|ppt|soil|aet|def)_gs$|^tc_gdd0_gs$",
        "TC_clim": "re:^tcclim_", "TC_anom": "re:^tcanom_.*_samp$", "TC_tmean_samp": "tc_tmean_samp",
        "T3+TC_samp": "LOC+CLIM+HYD+" + SAMP, "T3+TC_gs": "LOC+CLIM+HYD+re:^tc_(tmean|ppt|soil|aet|def)_gs$|^tc_gdd0_gs$",
        "T3+TC_samp+anom": "LOC+CLIM+HYD+" + SAMP + "+re:^tcanom_.*_samp$", "LOC+TC_samp": "LOC+" + SAMP}
out = {}
for k, spec in SETS.items():
    X, names = build(df, spec)
    ph, pr = oof(X, y, lobo), oof_gridge(X, y, lobo, blk)
    out[k] = {"n_cols": len(names), "hgb": nse(y, ph), "ridge": nse(y, pr), "ridge_ci": nse_ci(y, pr, blk, B=1000)}
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in out[k].items()}, flush=True)
save_json(out, "e10_tc_point.json")
print("E10_DONE")
