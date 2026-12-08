#!/usr/bin/env python3
"""E7: refit-based uncertainty and robustness of the headline contrasts.

a) refit block bootstrap: resample blocks with replacement, rerun leave-one-block-out inside the
   resample (all copies of an original block are held out together), score the resample.
b) block influence: drop one block entirely, rerun LOBO on the remainder.
c) temporal transfer: hold out an observation period and every record sharing a block with it.
d) environmental transfer: train in one biome / permafrost region, test in another.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time
sys.path.insert(0, _p.CODE)
from core import *

t0 = time.time()
df = load()
y = df["y"].values
blk = df["block"].values
cls = df["Class"].astype(str).str.strip().values
T = legacy_tiers(df)
N = len(df)
B_REFIT = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def cm_pred(tr, te):
    g = y[tr].mean()
    m = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
    return np.array([m.get(c, g) for c in cls[te]])


def arm_preds(idx_list, folds):
    """predictions for a set of arms on an index set; folds index into idx_list"""
    out = {}
    Xs = {"T3": T["T3"], "T4": T["T4"]}
    for an, X in Xs.items():
        p = np.full(len(idx_list), np.nan)
        for tr, te in folds:
            p[te] = hgb().fit(X[idx_list[tr]], y[idx_list[tr]]).predict(X[idx_list[te]])
        out[an] = p
    p = np.full(len(idx_list), np.nan)
    for tr, te in folds:
        g = y[idx_list[tr]].mean()
        m = pd.Series(y[idx_list[tr]]).groupby(cls[idx_list[tr]]).mean().to_dict()
        p[te] = [m.get(c, g) for c in cls[idx_list[te]]]
    out["CM"] = p
    return out


ub = pd.unique(blk)
bi = {b: np.where(blk == b)[0] for b in ub}


def one_refit(seed):
    rng = np.random.default_rng(seed)
    pick = rng.choice(ub, len(ub), replace=True)
    idx = np.concatenate([bi[b] for b in pick])
    orig = np.concatenate([[b] * len(bi[b]) for b in pick])
    folds = [(np.where(orig != b)[0], np.where(orig == b)[0]) for b in pd.unique(orig)]
    P = arm_preds(idx, folds)
    yy = y[idx]
    r = {k: nse(yy, v) for k, v in P.items()}
    r["d_T4_T3"] = r["T4"] - r["T3"]
    r["d_CM_T3"] = r["CM"] - r["T3"]
    r["d_CM_T4"] = r["CM"] - r["T4"]
    return r


res = Parallel(n_jobs=N_JOBS)(delayed(one_refit)(s) for s in range(B_REFIT))
R = pd.DataFrame(res)
out = {"refit_bootstrap": {k: {"mean": float(R[k].mean()), "ci": ci(R[k].values), "p_le0": float(np.mean(R[k] <= 0))}
                           for k in R.columns}, "B": B_REFIT}
print("refit", json.dumps(out["refit_bootstrap"]), flush=True)

# b) block influence (drop one block, rerun LOBO on the rest)
def drop_one(b):
    keep = np.where(blk != b)[0]
    sub_blk = blk[keep]
    folds = [(np.where(sub_blk != u)[0], np.where(sub_blk == u)[0]) for u in pd.unique(sub_blk)]
    P = arm_preds(keep, folds)
    return dict(block=int(b), n=int((blk == b).sum()), n_sites=int(df.loc[blk == b, "SiteID"].nunique()),
                **{k: nse(y[keep], v) for k, v in P.items()})


infl = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(drop_one)(b) for b in ub))
infl.to_csv(RES + "/e7_block_influence.csv", index=False)
out["influence"] = {k: {"min": float(infl[k].min()), "max": float(infl[k].max()),
                        "argmin_block": int(infl.loc[infl[k].idxmin(), "block"]),
                        "argmax_block": int(infl.loc[infl[k].idxmax(), "block"])} for k in ["T3", "T4", "CM"]}
out["influence"]["largest_block"] = int(infl.loc[infl["n"].idxmax(), "block"])
out["influence"]["drop_largest"] = infl.loc[infl["n"].idxmax(), ["T3", "T4", "CM"]].to_dict()
print("influence", json.dumps(out["influence"]), flush=True)

# c) temporal transfer: hold out a period (and all records of blocks touching it)
per = np.where(df["year_last"].values < 1995, "pre1995", np.where(df["year_last"].values < 2005, "1995-2004", "2005+"))
temporal = {}
for P_ in ["pre1995", "1995-2004", "2005+"]:
    te = np.where(per == P_)[0]
    bad = set(blk[te])
    tr = np.where(~np.isin(blk, list(bad)))[0]
    if len(tr) < 40:
        continue
    row = {"n_test": len(te), "n_train": len(tr)}
    row["CM"] = nse(y[te], cm_pred(tr, te))
    row["T3"] = nse(y[te], hgb().fit(T["T3"][tr], y[tr]).predict(T["T3"][te]))
    row["T4"] = nse(y[te], hgb().fit(T["T4"][tr], y[tr]).predict(T["T4"][te]))
    row["T3_ridge"] = nse(y[te], ridge_pipe().fit(T["T3"][tr], y[tr]).predict(T["T3"][te]))
    row["null"] = nse(y[te], np.full(len(te), y[tr].mean()))
    temporal[P_] = row
    print("temporal", P_, row, flush=True)
out["temporal"] = temporal

# d) environmental transfer: biome and permafrost region
env = {}
biome = df["BIOME"].astype(str).str.strip().values  # 11 tundra, 6 boreal forest
pf = df["PfReg"].astype(str).str.strip().values
for name, lab, pairs in [("biome", biome, [("11", "6"), ("6", "11")]),
                         ("permafrost", np.where(np.isin(pf, ["C"]), "continuous", "discontinuous_or_none"),
                          [("continuous", "discontinuous_or_none"), ("discontinuous_or_none", "continuous")])]:
    for a, b in pairs:
        te = np.where(lab == b)[0]
        tr = np.where((lab == a) & ~np.isin(blk, list(set(blk[te]))))[0]
        if len(tr) < 40 or len(te) < 20:
            continue
        row = {"n_train": len(tr), "n_test": len(te),
               "CM": nse(y[te], cm_pred(tr, te)),
               "T3": nse(y[te], hgb().fit(T["T3"][tr], y[tr]).predict(T["T3"][te])),
               "T3_ridge": nse(y[te], ridge_pipe().fit(T["T3"][tr], y[tr]).predict(T["T3"][te])),
               "null": nse(y[te], np.full(len(te), y[tr].mean()))}
        # rate drift: class means in train vs test domain (log10 units)
        mt = pd.Series(y[tr]).groupby(cls[tr]).mean()
        ms = pd.Series(y[te]).groupby(cls[te]).mean()
        common = [c for c in mt.index if c in ms.index and c != "-"]
        row["class_mean_shift_log10"] = {c: round(float(ms[c] - mt[c]), 3) for c in common}
        env[f"{name}:{a}->{b}"] = row
        print("env", name, a, b, row, flush=True)
out["environment"] = env
save_json(out, "e7_robust.json")
print("E7_DONE %.0fs" % (time.time() - t0))
