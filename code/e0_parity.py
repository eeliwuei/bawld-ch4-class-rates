#!/usr/bin/env python3
"""E0: reproduce the published core numbers with the v2 library before extending anything."""
import paths as _p  # repository layout (code/paths.py)
import sys, time
sys.path.insert(0, _p.CODE)
from core import *

t0 = time.time()
df = load()
y = df["y"].values
blk = df["block"].values
T = legacy_tiers(df)
lobo = groups_to_folds(blk)

PUB = {"T1": -0.249, "T2": -0.297, "T3": -0.263, "T35": -0.339, "T4": 0.328, "T5": 0.373, "CLS": 0.492}
out = {"fingerprint": fingerprint(df), "n": len(df), "lobo": {}, "pub": PUB}
P = {}
for k in ["T1", "T2", "T3", "T35", "T4", "T5", "CLS"]:
    p = oof(T[k], y, lobo)
    P[k] = p
    out["lobo"][k] = round(nse(y, p), 3)
    print(f"{k:4s} LOBO NSE {nse(y, p):+.3f}   published {PUB[k]:+.3f}", flush=True)

# leave-block-out climatology null
pn = np.full(len(y), np.nan)
for tr, te in lobo:
    pn[te] = y[tr].mean()
out["null"] = round(nse(y, pn), 3)
print(f"null {nse(y, pn):+.3f} (published -0.017)")

# single random partition as in the published Table 5 (finish_all.py: rng(0).permutation, array_split 5)
rng = np.random.default_rng(0)
rf = [(np.setdiff1d(np.arange(len(y)), te), te) for te in np.array_split(rng.permutation(len(y)), 5)]
out["random_single"] = {}
for k in ["T1", "T2", "T3", "T4", "T5"]:
    out["random_single"][k] = round(nse(y, oof(T[k], y, rf)), 3)
print("random single partition", out["random_single"], "(published -0.024 -0.077 -0.096 +0.535 +0.531)")

# weighting (published Table 3b): per site / per block
out["weighting"] = {}
for k in ["T1", "T2", "T3", "T4", "T5"]:
    s, _ = group_mean_nse(y, P[k], df["SiteID"].values)
    b, _ = group_mean_nse(y, P[k], blk)
    out["weighting"][k] = [round(nse(y, P[k]), 3), round(s, 3), round(b, 3)]
print("weighting rec/site/block", out["weighting"])

# CIs on the headline arms
out["ci"] = {k: [round(v, 3) for v in nse_ci(y, P[k], blk, B=1000, seed=0)] for k in ["T1", "T2", "T3", "T4", "T5", "T35"]}
print("CIs", out["ci"])
save_oof({k: P[k] for k in P} | {"null": pn}, "e0_lobo_legacy.csv", df)
save_json(out, "e0_parity.json")
print("E0_DONE %.0fs" % (time.time() - t0))
