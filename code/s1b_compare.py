#!/usr/bin/env python3
"""S1b: site rankings on the 78 WetCH4 sites: WetCH4, class rates (known class) and the tuned point model."""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
from scipy.stats import spearmanr
load()
w = pd.read_csv(RES + "/s1_wetch4_sites.csv", index_col=0)
s = pd.read_csv(RES + "/e5_tuned_sites.csv", index_col=0)
m = w.join(s[["m1", "m2"]], how="inner")
out = {"n_sites": len(m), "spearman_class_rates": float(spearmanr(m.obs, m.m2).correlation),
       "spearman_point_tuned_ridge": float(spearmanr(m.obs, m.m1).correlation), "spearman_wetch4": float(spearmanr(m.obs, m.pred).correlation)}
print(out); save_json(out, "s1b_wetch4_compare.json")
