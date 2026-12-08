"""Shared library for the v2 experiments: data, fold designs, learners, metrics.

Everything that touches the held-out fold (imputation, scaling, tuning, smearing)
is fitted inside the outer training fold.
"""
import paths as _p  # repository layout (code/paths.py)
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, hashlib, math
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV, Ridge, ElasticNetCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = _p.ROOT
DATA = ROOT + "/data"
RES = ROOT + "/results"
N_JOBS = int(os.environ.get("BG_NJOBS", "24"))

# ---------------------------------------------------------------- data
_FP = {}


def load():
    df = pd.read_csv(DATA + "/canonical_records.csv", keep_default_na=False, na_values=["nan", "NaN", ""])
    df["y"] = np.log10(df["CH4Av"].astype(float) + 10.0)
    _FP["fingerprint"] = fingerprint(df)
    return df


FIELD_CLASSES = ["Bog", "Boreal", "Fen", "Marshes", "PermBog", "PermWet", "UpTundra"]


def onehot(series, levels=None, miss=("-", "", "nan")):
    s = series.astype(str).str.strip()
    if levels is None:
        levels = sorted(v for v in s.unique() if v not in miss)
    return np.column_stack([(s == l).astype(float).values for l in levels]), list(levels)


def veg_onehot(df):
    cols, names = [], []
    for c in ["Sedge", "Sphag", "Moss", "Trees", "Shrubs"]:
        X, lv = onehot(df[c].astype(str).str.strip().str[:1])
        cols.append(X)
        names += [c + "_" + l for l in lv]
    return np.column_stack(cols), names


def legacy_tiers(df):
    LOC = df[["lat", "lon"]].values.astype(float)
    CLIM = df[["wc_maat", "wc_map"]].values.astype(float)
    HYD = df[["wad2m", "hand", "ccism_sm"]].values.astype(float)
    CLS, _ = onehot(df["Class"])
    VEG, _ = veg_onehot(df)
    G10 = df[["g_WET", "g_PEB", "g_WTU", "g_MAR", "g_BOG", "g_FEN", "g_TUN", "g_BOR", "g_LAK", "g_RIV"]].values.astype(float)
    T1 = LOC
    T2 = np.column_stack([LOC, CLIM])
    T3 = np.column_stack([LOC, CLIM, HYD])
    return dict(T1=T1, T2=T2, T3=T3, T35=np.column_stack([T3, G10]), T4=np.column_stack([T3, CLS]),
                T5=np.column_stack([T3, CLS, VEG]), CLS=CLS, G10=G10, LOC=LOC, CLIM=CLIM, HYD=HYD, VEG=VEG)


# ---------------------------------------------------------------- fold designs
def groups_to_folds(g):
    g = np.asarray(g)
    return [(np.where(g != u)[0], np.where(g == u)[0]) for u in pd.unique(g)]


def purged_folds(groups, blocks):
    """hold out one group; drop from training every record whose block also occurs in the held-out group"""
    groups = np.asarray(groups); blocks = np.asarray(blocks)
    out = []
    for u in pd.unique(groups):
        te = np.where(groups == u)[0]
        tr = np.where((groups != u) & ~np.isin(blocks, np.unique(blocks[te])))[0]
        out.append((tr, te))
    return out


def random_kfold(n, k=5, seed=0):
    rng = np.random.default_rng(seed)
    lab = np.empty(n, int)
    lab[rng.permutation(n)] = np.arange(n) % k
    return groups_to_folds(lab)


def grouped_kfold(groups, k=5, seed=0, sizes=None):
    """Assign whole groups to k folds, greedily balancing record counts after a random shuffle."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    ug = list(pd.unique(groups))
    rng.shuffle(ug)
    cnt = {u: int((groups == u).sum()) for u in ug}
    ug.sort(key=lambda u: -cnt[u] + rng.random() * 0.5)  # large first, random tie-break
    load_ = np.zeros(k)
    assign = {}
    for u in ug:
        j = int(np.argmin(load_ + rng.random(k) * 1e-6))
        assign[u] = j
        load_[j] += cnt[u]
    lab = np.array([assign[u] for u in groups])
    return groups_to_folds(lab)


def unit_vec(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def geo_clusters(lat, lon, k=10, seed=0):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit(unit_vec(lat, lon)).labels_


def gc_km(lat1, lon1, lat2, lon2):
    """great-circle distance matrix (km) between point sets"""
    a = unit_vec(np.atleast_1d(lat1), np.atleast_1d(lon1))
    b = unit_vec(np.atleast_1d(lat2), np.atleast_1d(lon2))
    return 6371.0 * np.arccos(np.clip(a @ b.T, -1, 1))


def buffered_block_folds(df, radius_km):
    """Leave-one-block-out, additionally removing from training every record within radius_km
    of any held-out record (spatial buffer)."""
    lat, lon, blk = df["lat"].values, df["lon"].values, df["block"].values
    D = gc_km(lat, lon, lat, lon)
    out = []
    for u in pd.unique(blk):
        te = np.where(blk == u)[0]
        near = (D[te].min(0) <= radius_km)
        tr = np.where((blk != u) & ~near)[0]
        out.append((tr, te))
    return out


def nearest_train_km(df, folds):
    lat, lon = df["lat"].values, df["lon"].values
    d = np.full(len(df), np.nan)
    for tr, te in folds:
        if len(tr):
            d[te] = gc_km(lat[te], lon[te], lat[tr], lon[tr]).min(1)
    return d


# ---------------------------------------------------------------- learners
def hgb(**kw):
    p = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
             min_samples_leaf=15, random_state=42)
    p.update(kw)
    return HistGradientBoostingRegressor(**p)


def ridge_pipe():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))


def knn_pipe(k=5):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsRegressor(k))


def rf_pipe():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(500, min_samples_leaf=3, random_state=42, n_jobs=1))


def gb_pipe():
    return make_pipeline(SimpleImputer(strategy="median"),
                         GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, random_state=42))


class GroupedRidge:
    """Ridge with fold-internal imputation and scaling; the penalty is chosen by 5-fold grouped CV
    over the training groups (blocks), not by record-level GCV. Groups are passed via set_groups."""
    alphas = np.logspace(-2, 4, 13)

    def __init__(self, groups=None):
        self.groups = groups

    def fit(self, X, y):
        from sklearn.model_selection import GroupKFold
        g = self.groups if self.groups is not None and len(self.groups) == len(y) else np.arange(len(y))
        k = min(5, len(np.unique(g)))
        best, bs = None, -np.inf
        for a in self.alphas:
            pr = np.full(len(y), np.nan)
            for itr, ite in GroupKFold(k).split(X, y, g):
                m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=a)).fit(X[itr], y[itr])
                pr[ite] = m.predict(X[ite])
            sc = 1 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2)
            if sc > bs:
                best, bs = a, sc
        self.alpha_ = best
        self.m_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=best)).fit(X, y)
        return self

    def predict(self, X):
        return self.m_.predict(X)


def oof_gridge(X, y, folds, blocks, min_train=40, n_jobs=None):
    """out-of-fold predictions with the block-aware ridge (blocks give the inner CV groups)"""
    X = np.asarray(X, float); y = np.asarray(y, float)

    def fp(tr, te):
        tr = tr[np.isfinite(y[tr])]
        if len(tr) < min_train:
            return np.full(len(te), np.nan)
        return GroupedRidge(blocks[tr]).fit(X[tr], y[tr]).predict(X[te])
    return oof_fn(fp, folds, len(y), n_jobs=n_jobs)


LEARNERS = {"HGBR": hgb, "RF": rf_pipe, "GB": gb_pipe, "ridge": ridge_pipe, "kNN": knn_pipe}


# ---------------------------------------------------------------- out-of-fold prediction
def _fit_predict(make, X, y, tr, te, min_train):
    tr = tr[np.isfinite(y[tr])]
    if len(tr) < min_train or len(te) == 0:
        return te, np.full(len(te), np.nan)
    m = make()
    m.fit(X[tr], y[tr])
    return te, m.predict(X[te])


def oof(X, y, folds, make=hgb, min_train=40, n_jobs=None):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    p = np.full(len(y), np.nan)
    res = Parallel(n_jobs=n_jobs or N_JOBS)(delayed(_fit_predict)(make, X, y, tr, te, min_train) for tr, te in folds)
    for te, pr in res:
        p[te] = pr
    return p


def oof_fn(fit_predict, folds, n, n_jobs=None):
    """generic: fit_predict(tr, te) -> predictions for te"""
    p = np.full(n, np.nan)
    res = Parallel(n_jobs=n_jobs or N_JOBS)(delayed(lambda tr, te: (te, fit_predict(tr, te)))(tr, te) for tr, te in folds)
    for te, pr in res:
        p[te] = pr
    return p


# ---------------------------------------------------------------- metrics
def nse(t, p):
    t = np.asarray(t, float)
    p = np.asarray(p, float)
    o = np.isfinite(t) & np.isfinite(p)
    t, p = t[o], p[o]
    d = np.sum((t - t.mean()) ** 2)
    return 1 - np.sum((t - p) ** 2) / d if d > 0 else float("nan")


def group_mean_nse(y, p, groups):
    """equal weight per group: average obs and predictions within group, then NSE over groups"""
    o = np.isfinite(y) & np.isfinite(p)
    d = pd.DataFrame(dict(y=y[o], p=p[o], g=np.asarray(groups)[o])).groupby("g").mean()
    return nse(d["y"].values, d["p"].values), len(d)


def block_bootstrap(stat, blocks, B=2000, seed=0):
    """stat(idx) -> float, idx = record indices of a resampled evaluation set (duplicates kept)"""
    rng = np.random.default_rng(seed)
    ub = pd.unique(blocks)
    bi = {b: np.where(blocks == b)[0] for b in ub}
    out = []
    for _ in range(B):
        pick = rng.choice(ub, len(ub), replace=True)
        idx = np.concatenate([bi[b] for b in pick])
        v = stat(idx)
        if np.isfinite(v):
            out.append(v)
    return np.array(out)


def ci(a, q=(2.5, 97.5)):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, q[0])), float(np.percentile(a, q[1]))] if len(a) else [np.nan, np.nan]


def nse_ci(y, p, blocks, B=2000, seed=0):
    bs = block_bootstrap(lambda idx: nse(y[idx], p[idx]), blocks, B, seed)
    return ci(bs)


def paired_diff_ci(y, pa, pb, blocks, B=4000, seed=0):
    """CI of NSE(pb) - NSE(pa), resampling blocks jointly"""
    bs = block_bootstrap(lambda idx: nse(y[idx], pb[idx]) - nse(y[idx], pa[idx]), blocks, B, seed)
    return ci(bs), float(np.mean(bs <= 0))


# ---------------------------------------------------------------- io helpers
def save_json(obj, name):
    os.makedirs(RES, exist_ok=True)
    if isinstance(obj, dict) and _FP:
        obj = {"data_fingerprint": _FP["fingerprint"], **obj}
    with open(RES + "/" + name, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def save_oof(preds: dict, name, df):
    out = pd.DataFrame({"rec": df["rec"].values, "block": df["block"].values, "SiteID": df["SiteID"].values,
                        "y": df["y"].values})
    for k, v in preds.items():
        out[k] = v
    os.makedirs(RES + "/oof", exist_ok=True)
    out.to_csv(RES + "/oof/" + name, index=False)


def fingerprint(df):
    return hashlib.sha256(df[["rec", "SiteID", "RefID", "block", "y"]].to_csv(index=False).encode()).hexdigest()[:16]
