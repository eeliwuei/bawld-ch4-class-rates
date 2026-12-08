#!/usr/bin/env python3
"""E8b: skill of class rates when the class is supplied by an oracle map that reports the majority
field class of each published coordinate (the best any map could do at these coordinates)."""
import paths as _p  # repository layout (code/paths.py)
import sys, collections
sys.path.insert(0, _p.CODE)
from core import *
df = load(); y = df["y"].values; blk = df["block"].values; cid = df["coord_id"].values
cls = df["Class"].astype(str).str.strip().values
SCH = {"7class": None,
       "4group": {"Bog": "ombro", "PermBog": "ombro", "Fen": "minero", "Marshes": "minero", "PermWet": "pfwet", "UpTundra": "upland", "Boreal": "upland"},
       "2group": {"Bog": "wet", "Fen": "wet", "Marshes": "wet", "PermBog": "wet", "PermWet": "wet", "UpTundra": "upland", "Boreal": "upland"}}
out = {}
for sn, mp in SCH.items():
    lab = cls if mp is None else np.array([mp.get(c, "-") for c in cls])
    maj = {}
    for k in set(cid):
        v = lab[(cid == k) & (lab != "-")]
        maj[k] = collections.Counter(v).most_common(1)[0][0] if len(v) else "-"
    olab = np.array([maj[k] for k in cid])
    def fp(tr, te, lab=lab, olab=olab):
        g = y[tr].mean(); m = pd.Series(y[tr]).groupby(lab[tr]).mean().to_dict()
        return np.array([m.get(c, g) for c in olab[te]])
    p = oof_fn(fp, groups_to_folds(blk), len(y))
    v = lab != "-"
    out[sn] = {"oracle_accuracy": float(np.mean(olab[v] == lab[v])), "nse": nse(y, p), "ci": nse_ci(y, p, blk, B=2000)}
    print(sn, out[sn], flush=True)
# interpolated label-noise thresholds from E5
e5 = json.load(open(RES + "/e5_legacy.json"))
thr = {}
for sn, cur in e5["label_noise"].items():
    a = np.array(sorted(float(k) for k in cur)); m = np.array([cur[f"{x:.3f}"][0] for x in a])
    i = np.where((m[:-1] < 0) & (m[1:] >= 0))[0][0]
    thr[sn] = float(a[i] + (0 - m[i]) * (a[i + 1] - a[i]) / (m[i + 1] - m[i]))
out["label_noise_zero_crossing"] = thr
print("thresholds", thr)
save_json(out, "e8b_oracle_map.json")
