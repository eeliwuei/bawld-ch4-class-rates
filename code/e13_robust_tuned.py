#!/usr/bin/env python3
"""E13: headline robustness contrasts with tuned point-mode comparators (block-aware ridge).

a) refitting block bootstrap (200): class mean vs tuned ridge on the gridded tier (T3) and on
   gridded tier + field class (T4)
b) buffered leave-one-block-out 0-800 km
c) repeated random vs block-grouped five-fold (100 draws)
d) temporal transfer: train on the other two periods (shared blocks removed), with block-bootstrap CIs
e) environmental transfer by biome and by an independent permafrost map (Obu et al. 2019),
   classes with fewer than 10 training records fall back to the training mean; CIs
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time
sys.path.insert(0, _p.CODE)
from core import *
from features import merged

t0 = time.time()
df = load(); M = merged(df)
y = df["y"].values; blk = df["block"].values; cls = df["Class"].astype(str).str.strip().values
T = legacy_tiers(df); N = len(df)
B_REFIT = int(sys.argv[1]) if len(sys.argv) > 1 else 200
MIN_N = 10


def cm(tr, te, min_n=1):
    g = y[tr].mean()
    s = pd.Series(y[tr]).groupby(cls[tr])
    m, n = s.mean().to_dict(), s.size().to_dict()
    return np.array([m[c] if c in m and n[c] >= min_n else g for c in cls[te]])


def gr(X, tr, te):
    return GroupedRidge(blk[tr]).fit(X[tr], y[tr]).predict(X[te])


out = {}
# ---------------------------------------------------------------- a) refit bootstrap
ub = pd.unique(blk); bi = {b: np.where(blk == b)[0] for b in ub}


def one(seed):
    rng = np.random.default_rng(seed)
    pick = rng.choice(ub, len(ub), replace=True)
    idx = np.concatenate([bi[b] for b in pick]); orig = np.concatenate([[b] * len(bi[b]) for b in pick])
    P = {k: np.full(len(idx), np.nan) for k in ["CM", "T3_gridge", "T4_gridge"]}
    for b in pd.unique(orig):
        tr_l, te_l = np.where(orig != b)[0], np.where(orig == b)[0]
        tr, te = idx[tr_l], idx[te_l]
        g = y[tr].mean(); m = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
        P["CM"][te_l] = [m.get(c, g) for c in cls[te]]
        for k, X in (("T3_gridge", T["T3"]), ("T4_gridge", T["T4"])):
            P[k][te_l] = GroupedRidge(orig[tr_l]).fit(X[tr], y[tr]).predict(X[te])
    yy = y[idx]
    r = {k: nse(yy, v) for k, v in P.items()}
    r["d_CM_T3"] = r["CM"] - r["T3_gridge"]; r["d_CM_T4"] = r["CM"] - r["T4_gridge"]
    return r


R = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(one)(s) for s in range(B_REFIT)))
out["refit_bootstrap"] = {k: {"mean": float(R[k].mean()), "ci": ci(R[k].values), "p_le0": float(np.mean(R[k] <= 0))} for k in R.columns}
print("a", json.dumps(out["refit_bootstrap"]), flush=True)

# ---------------------------------------------------------------- b) buffered LOBO
buf = {}
for Rkm in [0, 25, 100, 200, 400, 800]:
    f = buffered_block_folds(df, Rkm) if Rkm > 0 else groups_to_folds(blk)
    row = {"median_km": float(np.nanmedian(nearest_train_km(df, f)))}
    p = oof_fn(lambda tr, te: cm(tr, te), f, N); row["CM"] = nse(y, p); row["CM_ci"] = nse_ci(y, p, blk, B=1000)
    for k, X in (("T3_gridge", T["T3"]), ("T4_gridge", T["T4"])):
        row[k] = nse(y, oof_gridge(X, y, f, blk))
    row["null"] = nse(y, oof_fn(lambda tr, te: np.full(len(te), y[tr].mean()), f, N))
    buf[str(Rkm)] = row
    print("b", Rkm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
out["buffered"] = buf

# ---------------------------------------------------------------- c) repeated random vs grouped five-fold
rep = {k: {"random": [], "grouped": []} for k in ["CM", "T3_gridge", "T4_gridge"]}
for s_ in range(100):
    for lab, f in (("random", random_kfold(N, 5, seed=s_)), ("grouped", grouped_kfold(blk, 5, seed=s_))):
        rep["CM"][lab].append(nse(y, oof_fn(lambda tr, te: cm(tr, te), f, N)))
        rep["T3_gridge"][lab].append(nse(y, oof_gridge(T["T3"], y, f, blk)))
        rep["T4_gridge"][lab].append(nse(y, oof_gridge(T["T4"], y, f, blk)))
out["repeated"] = {k: {"random_mean": float(np.mean(v["random"])), "grouped_mean": float(np.mean(v["grouped"])),
                       "inflation_mean": float(np.mean(np.array(v["random"]) - np.array(v["grouped"]))),
                       "inflation_ci": ci(np.array(v["random"]) - np.array(v["grouped"]))} for k, v in rep.items()}
print("c", json.dumps(out["repeated"]), flush=True)

# ---------------------------------------------------------------- d/e) temporal and environmental transfer with CIs
zone = M["pf_zone"].fillna("none").astype(str).values
pf_obu = np.where(zone == "Cont", "continuous", "not_continuous")
per = np.where(df["year_last"].values < 1995, "pre1995", np.where(df["year_last"].values < 2005, "1995-2004", "2005+"))
biome = df["BIOME"].astype(str).str.strip().values
tests = {f"period:{p_}": (per != p_, per == p_) for p_ in ["pre1995", "1995-2004", "2005+"]}
tests.update({"biome:tundra->boreal": (biome == "11", biome == "6"), "biome:boreal->tundra": (biome == "6", biome == "11"),
              "obu_pf:continuous->not_continuous": (pf_obu == "continuous", pf_obu == "not_continuous"),
              "obu_pf:not_continuous->continuous": (pf_obu == "not_continuous", pf_obu == "continuous")})
env = {}
for k, (trm, tem) in tests.items():
    te = np.where(tem)[0]
    tr = np.where(trm & ~np.isin(blk, np.unique(blk[te])))[0]
    p_cm = cm(tr, te, MIN_N); p_cm1 = cm(tr, te, 1)
    p_g3 = gr(T["T3"], tr, te)
    p_null = np.full(len(te), y[tr].mean())
    bt = blk[te]

    def ci_of(p):
        return ci(block_bootstrap(lambda idx: nse(y[te][idx], p[idx]), bt, B=2000))
    mt = pd.Series(y[tr]).groupby(cls[tr]); ms = pd.Series(y[te]).groupby(cls[te])
    shift = {c: {"shift": float(ms.mean()[c] - mt.mean()[c]), "n_train": int(mt.size()[c]), "n_test": int(ms.size()[c]),
                 "blocks_train": int(len(set(blk[tr][cls[tr] == c])))}
             for c in mt.mean().index if c in ms.mean().index and c != "-"}
    env[k] = {"n_train": len(tr), "n_test": len(te), "CM_min10": nse(y[te], p_cm), "CM_min10_ci": ci_of(p_cm),
              "CM_all": nse(y[te], p_cm1), "T3_gridge": nse(y[te], p_g3), "T3_gridge_ci": ci_of(p_g3),
              "null": nse(y[te], p_null), "class_shift": shift}
    print("e", k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in env[k].items() if a != "class_shift"}, flush=True)
out["transfer"] = env
save_json(out, "e13_robust_tuned.json")
print("E13_DONE %.0fs" % (time.time() - t0))
