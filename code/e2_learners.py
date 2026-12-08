#!/usr/bin/env python3
"""E2: learner sensitivity with nested, block-grouped tuning (no test-fold leakage).

For each outer leave-one-block-out fold, every learner's hyperparameters are chosen by a
5-fold block-grouped inner CV on the outer training blocks only; a super learner stacks the
tuned learners with non-negative weights fitted on inner out-of-fold predictions.

Usage: e2_learners.py <tag> <featureset>   featureset names are defined in features.py
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time, itertools
sys.path.insert(0, _p.CODE)
from core import *
from features import build
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.svm import SVR
from scipy.optimize import nnls
from sklearn.linear_model import ElasticNet
import warnings
warnings.filterwarnings("ignore")

t0 = time.time()
tag, fs = sys.argv[1], sys.argv[2]
df = load()
X, names = build(df, fs)
y = df["y"].values
blk = df["block"].values
N = len(df)
print(tag, fs, X.shape, flush=True)


def pipe(est, scale=True):
    st = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else []) + [est]
    return make_pipeline(*st)


GRID = {
    "ridge": [lambda a=a: pipe(Ridge(alpha=a)) for a in np.logspace(-2, 4, 13)],
    "enet": [lambda a=a, l=l: pipe(ElasticNet(alpha=a, l1_ratio=l, max_iter=20000))
             for a in np.logspace(-3, 0, 7) for l in (0.2, 0.5, 0.8)],
    "knn": [lambda k=k: pipe(KNeighborsRegressor(k, weights="distance")) for k in (5, 10, 20, 40, 80)],
    "rf": [lambda l=l, f=f: pipe(RandomForestRegressor(300, min_samples_leaf=l, max_features=f, random_state=42, n_jobs=1), scale=False)
           for l in (3, 10, 25) for f in (0.33, 0.67, 1.0)],
    "et": [lambda l=l: pipe(ExtraTreesRegressor(300, min_samples_leaf=l, max_features=0.67, random_state=42, n_jobs=1), scale=False)
           for l in (3, 10, 25)],
    "hgb": [lambda lr=lr, lf=lf, ml=ml, it=it: hgb(learning_rate=lr, max_leaf_nodes=lf, min_samples_leaf=ml, max_iter=it, l2_regularization=1.0)
            for lr, lf, ml, it in itertools.product((0.02, 0.05), (4, 8, 31), (15, 40), (100, 400))],
    "svr": [lambda c=c, g=g: pipe(SVR(C=c, gamma=g, epsilon=0.05)) for c in (0.1, 1, 10) for g in ("scale", 0.01, 0.1)],
    "gp": [lambda: pipe(GaussianProcessRegressor(ConstantKernel(1.0) * RBF(np.ones(X.shape[1])) + WhiteKernel(0.1),
                                                 normalize_y=True, n_restarts_optimizer=0, random_state=0))],
}


def inner_oof(make, tr, inner):
    p = np.full(len(tr), np.nan)
    for itr, ite in inner:
        m = make()
        m.fit(X[tr][itr], y[tr][itr])
        p[ite] = m.predict(X[tr][ite])
    return p


def outer_fold(tr, te):
    inner = grouped_kfold(blk[tr], 5, seed=1)
    out, chosen, inner_preds = {}, {}, {}
    for ln, cands in GRID.items():
        best, bscore, bp = None, -np.inf, None
        for j, mk in enumerate(cands):
            try:
                ip = inner_oof(mk, tr, inner)
                s = nse(y[tr], ip)
            except Exception:
                continue
            if s > bscore:
                best, bscore, bp = j, s, ip
        if best is None:
            out[ln] = np.full(len(te), np.nan)
            continue
        m = cands[best]()
        m.fit(X[tr], y[tr])
        out[ln] = m.predict(X[te])
        chosen[ln] = (best, round(bscore, 3))
        inner_preds[ln] = bp
    # super learner: NNLS weights on inner OOF predictions (+ intercept via centred fit)
    L = [l for l in inner_preds if np.all(np.isfinite(inner_preds[l]))]
    A = np.column_stack([inner_preds[l] for l in L])
    mu = y[tr].mean()
    w, _ = nnls(A - mu, y[tr] - mu)
    if w.sum() > 0:
        out["super"] = mu + np.column_stack([out[l] for l in L]) @ w - mu * w.sum()
    else:
        out["super"] = np.full(len(te), mu)
    # inner-CV model selection: the single learner with the best inner score
    bestl = max(chosen, key=lambda l: chosen[l][1])
    out["select"] = out[bestl]
    return te, out, chosen, dict(zip(L, w.round(3))), bestl


folds = groups_to_folds(blk)
res = Parallel(n_jobs=N_JOBS)(delayed(outer_fold)(tr, te) for tr, te in folds)
P = {}
log = []
for te, out, chosen, w, bestl in res:
    for k, v in out.items():
        P.setdefault(k, np.full(N, np.nan))[te] = v
    log.append({"n_te": len(te), "chosen": chosen, "super_w": w, "select": bestl})
summary = {"tag": tag, "featureset": fs, "features": names, "learners": {}}
for k, p in P.items():
    summary["learners"][k] = {"nse": round(nse(y, p), 3), "ci": [round(v, 3) for v in nse_ci(y, p, blk, B=1000)],
                              "site_nse": round(group_mean_nse(y, p, df["SiteID"].values)[0], 3)}
    print(k, summary["learners"][k], flush=True)
summary["fold_log"] = log
save_json(summary, f"e2_{tag}.json")
save_oof(P, f"e2_{tag}_lobo.csv", df)
print("E2_DONE %.0fs" % (time.time() - t0))
