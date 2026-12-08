#!/usr/bin/env python3
"""E1b: leave-one-study-out and leave-one-site-out with tuned point-mode comparators (block-aware ridge)."""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
df = load(); y = df["y"].values; blk = df["block"].values; T = legacy_tiers(df)
cls = df["Class"].astype(str).str.strip().values
out = {}
for dn, g in [("leave_study", df["RefID"].values), ("leave_site", df["SiteID"].values), ("leave_block", blk)]:
    f = groups_to_folds(g)
    out[dn] = {"T3_gridge": nse(y, oof_gridge(T["T3"], y, f, blk)), "T4_gridge": nse(y, oof_gridge(T["T4"], y, f, blk))}
    print(dn, out[dn], flush=True)
save_json(out, "e1b_tuned_ladder.json")
