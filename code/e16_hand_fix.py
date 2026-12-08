#!/usr/bin/env python3
"""E16: sensitivity of the legacy gridded tier to the corrected HAND value (tile-edge fix, metres)."""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
from features import merged
df = load(); M = merged(df); y = df["y"].values; blk = df["block"].values; lobo = groups_to_folds(blk)
fixed = M["hand_r0_native_fixed"].values.astype(float)
legacy = df["hand"].values.astype(float)
X0 = df[["lat", "lon", "wc_maat", "wc_map", "wad2m", "hand", "ccism_sm"]].values.astype(float)
X1 = X0.copy(); X1[:, 5] = np.log1p(fixed)
out = {"records_changed": int(np.sum(np.abs(np.log1p(fixed) - legacy) > 1e-9)),
       "legacy_hgb": nse(y, oof(X0, y, lobo)), "fixed_hgb": nse(y, oof(X1, y, lobo)),
       "legacy_gridge": nse(y, oof_gridge(X0, y, lobo, blk)), "fixed_gridge": nse(y, oof_gridge(X1, y, lobo, blk))}
print(out)
save_json(out, "e16_hand_fix.json")
