#!/usr/bin/env python3
"""E18: spatially explicit and neural learners, and regionally adjusted class rates.

a) point mode on the legacy gridded tier: neural network (MLP, tuned by block-grouped inner CV),
   regression kriging (tuned ridge + Gaussian-process interpolation of its residuals on the sphere),
   and pure spatial interpolation of the target (Gaussian process on location only)
b) class rates with Gaussian-process interpolation of their residuals (regionally adjusted class rates)
   under leave-one-block-out, buffered leave-one-block-out and the purged geographic designs
c) Sentinel-2 indices as a further point-mode family
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time, itertools
sys.path.insert(0, _p.CODE)
from core import *
from features import merged
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.model_selection import GroupKFold
import warnings
warnings.filterwarnings("ignore")

t0 = time.time()
df = load(); M = merged(df)
y = df["y"].values; blk = df["block"].values; cls = df["Class"].astype(str).str.strip().values
N = len(df); T = legacy_tiers(df); lobo = groups_to_folds(blk)
U = unit_vec(df["lat"].values, df["lon"].values)
geo = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
out = {}


def gp_fit(Xs, r):
    k = ConstantKernel(0.05, (1e-4, 1.0)) * RBF(0.05, (1.5e-3, 1.0)) + WhiteKernel(0.05, (1e-4, 1.0))
    return GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=2, random_state=0).fit(Xs, r - r.mean()), r.mean()


def mlp_tuned(tr, te, X):
    grid = [((16,), 1e-2), ((16,), 1e-1), ((32, 16), 1e-2), ((32, 16), 1e-1), ((32, 16), 1.0), ((64, 32), 1e-1)]
    best, bs = None, -np.inf
    for h, a in grid:
        pr = np.full(len(tr), np.nan)
        for itr, ite in GroupKFold(5).split(X[tr], y[tr], blk[tr]):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              MLPRegressor(h, alpha=a, max_iter=3000, early_stopping=True, random_state=0)).fit(X[tr][itr], y[tr][itr])
            pr[ite] = m.predict(X[tr][ite])
        sc = nse(y[tr], pr)
        if sc > bs:
            best, bs = (h, a), sc
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      MLPRegressor(best[0], alpha=best[1], max_iter=3000, early_stopping=True, random_state=0)).fit(X[tr], y[tr])
    return m.predict(X[te])


def rk(tr, te, X):
    m = GroupedRidge(blk[tr]).fit(X[tr], y[tr])
    gp, mu = gp_fit(U[tr], y[tr] - m.predict(X[tr]))
    return m.predict(X[te]) + gp.predict(U[te]) + mu


def gp_loc(tr, te):
    gp, mu = gp_fit(U[tr], y[tr])
    return gp.predict(U[te]) + mu


def cm(tr, te):
    g = y[tr].mean(); mm = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
    return np.array([mm.get(c, g) for c in cls[te]])


def cm_gp(tr, te):
    base_tr, base_te = cm(tr, tr), cm(tr, te)
    gp, mu = gp_fit(U[tr], y[tr] - base_tr)
    return base_te + gp.predict(U[te]) + mu


# a) point mode
X3 = T["T3"]
a = {"null": nse(y, oof_fn(lambda tr, te: np.full(len(te), y[tr].mean()), lobo, N))}
for nm, fp in [("mlp_tuned", lambda tr, te: mlp_tuned(tr, te, X3)), ("regression_kriging", lambda tr, te: rk(tr, te, X3)),
               ("gp_location_only", gp_loc)]:
    p = oof_fn(fp, lobo, N)
    a[nm] = {"nse": nse(y, p), "ci": nse_ci(y, p, blk, B=1000)}
    print("a", nm, a[nm], flush=True)
out["point_mode"] = a

# b) regionally adjusted class rates
b = {}
DES = {"leave_block": lobo, "buffer_100km": buffered_block_folds(df, 100), "buffer_400km": buffered_block_folds(df, 400),
       "geo_purged": purged_folds(geo, blk), "country_purged": purged_folds(df["Country"].values, blk)}
UNIT = {"leave_block": blk, "buffer_100km": blk, "buffer_400km": blk, "geo_purged": geo, "country_purged": df["Country"].values}
for dn, f in DES.items():
    p0 = oof_fn(cm, f, N); p1 = oof_fn(cm_gp, f, N)
    d, ple = paired_diff_ci(y, p0, p1, UNIT[dn], B=2000)
    b[dn] = {"class_mean": nse(y, p0), "class_mean_plus_gp": nse(y, p1), "delta": nse(y, p1) - nse(y, p0), "delta_ci": d,
             "country_bias_after": {c: float(np.mean((p1 - y)[df["Country"].values == c])) for c in ["Canada", "Russia", "USA"]} if dn == "country_purged" else None}
    print("b", dn, b[dn], flush=True)
out["class_rates_gp"] = b

# c) Sentinel-2 family
c = {}
for r in [100, 250, 500, 1000]:
    cols_ = [f"s2_{v}_r{r}" for v in ("ndvi", "ndwi", "ndmi") if f"s2_{v}_r{r}" in M.columns]
    if not cols_:
        continue
    Xs = M[cols_].values.astype(float)
    c[str(r)] = {"alone_gridge": nse(y, oof_gridge(Xs, y, lobo, blk)), "T3_gridge": nse(y, oof_gridge(np.column_stack([X3, Xs]), y, lobo, blk)),
                 "alone_hgb": nse(y, oof(Xs, y, lobo)), "T3_hgb": nse(y, oof(np.column_stack([X3, Xs]), y, lobo)),
                 "nan_share": float(np.isnan(Xs).mean())}
    print("c", r, c[str(r)], flush=True)
out["sentinel2"] = c
save_json(out, "e18_spatial_neural.json")
print("E18_DONE %.0fs" % (time.time() - t0))
