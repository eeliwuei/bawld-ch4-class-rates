#!/usr/bin/env python3
"""E14: map requirements under structured confusion, block CV+ prediction intervals, hotspot capture
with random tie-breaking and with map-inferred class probabilities.

a) label noise: uniform confusion (as before), within-group confusion (errors stay among wetland
   classes or among upland classes), and the empirical confusion of the best map-to-class classifier
b) CV+ intervals (Barber et al. 2021) with blocks as the leave-out unit, nested inside leave-one-block-out:
   for a held-out block, the interval uses the inner leave-one-block-out models and residuals of the
   remaining 55 blocks; coverage per record, per class and per block
c) hotspot capture (91 sites): class rates with random tie-breaking (500 permutations); a deployable
   variant in which class probabilities come from the map-to-class classifier
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time, math
sys.path.insert(0, _p.CODE)
from core import *
from features import merged
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings("ignore")

t0 = time.time()
df = load(); M = merged(df)
y = df["y"].values; raw = df["CH4Av"].values.astype(float); blk = df["block"].values
site = df["SiteID"].values; cls = df["Class"].astype(str).str.strip().values
N = len(df); lobo = groups_to_folds(blk); T = legacy_tiers(df)
UP = {"UpTundra", "Boreal"}
levels = sorted(set(cls) - {"-"})
rng = np.random.default_rng(0)
out = {}

# ---------------------------------------------------------------- chain classifier (best product in E3: CCI 1000 m, RF)
CCI = ["tree", "shrub", "grass", "herb_all", "flooded", "flooded_tree", "flooded_shrubherb", "lichenmoss", "sparse", "water", "bare", "snow"]
Xm = M[[f"cci_{c}_r1000" for c in CCI]].values.astype(float)
Pchain = np.full((N, len(levels)), np.nan); hard = np.array(["-"] * N, dtype=object)
for tr, te in lobo:
    ok = cls[tr] != "-"
    clf = RandomForestClassifier(300, min_samples_leaf=5, random_state=42, n_jobs=8).fit(Xm[tr][ok], cls[tr][ok])
    P = clf.predict_proba(Xm[te])
    full = np.zeros((len(te), len(levels)))
    for j, c in enumerate(clf.classes_):
        full[:, levels.index(c)] = P[:, j]
    Pchain[te] = full; hard[te] = np.array(levels)[full.argmax(1)]
v = cls != "-"
conf = pd.crosstab(pd.Series(cls[v], name="true"), pd.Series(hard[v], name="pred"), normalize="index")
out["chain_classifier"] = {"product": "CCI LC year-matched, r=1000 m, random forest", "accuracy": float(np.mean(hard[v] == cls[v])),
                           "confusion_row_normalised": conf.round(3).to_dict()}
print("chain acc", out["chain_classifier"]["accuracy"], flush=True)

# ---------------------------------------------------------------- a) label-noise curves
tabs = []
for tr, te in lobo:
    g = y[tr].mean(); mm = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
    tabs.append((te, mm, g))
emp = {c: conf.loc[c].reindex(levels).fillna(0).values for c in conf.index}


def corrupt(labs, acc, mode):
    labs = labs.copy()
    for i in range(len(labs)):
        c = labs[i]
        if c == "-":
            continue
        if mode == "empirical":
            labs[i] = rng.choice(levels, p=emp[c] / emp[c].sum())
            continue
        if rng.random() <= acc:
            continue
        pool = [l for l in levels if l != c]
        if mode == "within_group":
            pool = [l for l in pool if (l in UP) == (c in UP)]
        labs[i] = rng.choice(pool)
    return labs


noise = {}
for mode in ["uniform", "within_group"]:
    curve = {}
    for acc in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]:
        vals, accs = [], []
        for r_ in range(200):
            p = np.full(N, np.nan); labs_all = cls.copy()
            for te, mm, g in tabs:
                lb = corrupt(cls[te], acc, mode); labs_all[te] = lb
                p[te] = [mm.get(c, g) for c in lb]
            vals.append(nse(y, p)); accs.append(np.mean(labs_all[v] == cls[v]))
        curve[f"{acc:.2f}"] = [float(np.mean(vals)), ci(vals), float(np.mean(accs))]
    noise[mode] = curve
    print("noise", mode, {k: round(x[0], 3) for k, x in curve.items()}, flush=True)
vals, accs = [], []
for r_ in range(200):
    p = np.full(N, np.nan); labs_all = cls.copy()
    for te, mm, g in tabs:
        lb = corrupt(cls[te], None, "empirical"); labs_all[te] = lb
        p[te] = [mm.get(c, g) for c in lb]
    vals.append(nse(y, p)); accs.append(np.mean(labs_all[v] == cls[v]))
noise["empirical_chain_confusion"] = {"nse": float(np.mean(vals)), "ci": ci(vals), "accuracy": float(np.mean(accs))}
print("noise empirical", noise["empirical_chain_confusion"], flush=True)


def zero_cross(curve):
    a = np.array(sorted(float(k) for k in curve)); m = np.array([curve[f"{x:.2f}"][0] for x in a])
    i = np.where((m[:-1] < 0) & (m[1:] >= 0))[0]
    return float(a[i[0]] + (0 - m[i[0]]) * (a[i[0] + 1] - a[i[0]]) / (m[i[0] + 1] - m[i[0]])) if len(i) else None


noise["zero_crossing"] = {k: zero_cross(noise[k]) for k in ["uniform", "within_group"]}
print("zero crossing", noise["zero_crossing"], flush=True)
out["label_noise"] = noise

# ---------------------------------------------------------------- b) block CV+ intervals (nested in LOBO)
def model_pred(kind, tr, te):
    if kind == "CM":
        g = y[tr].mean(); mm = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
        return np.array([mm.get(c, g) for c in cls[te]])
    return GroupedRidge(blk[tr]).fit(T["T3"][tr], y[tr]).predict(T["T3"][te])


def cvplus_block(kind, alpha_list=(0.1, 0.2, 0.5)):
    def fold(tr, te):
        inner_blocks = pd.unique(blk[tr])
        lo_s, hi_s = {a: [] for a in alpha_list}, {a: [] for a in alpha_list}
        preds_te, res = [], []
        for b in inner_blocks:
            itr = tr[blk[tr] != b]; ite = tr[blk[tr] == b]
            p_ite = model_pred(kind, itr, ite)
            p_te = model_pred(kind, itr, te)
            r = np.abs(y[ite] - p_ite)
            for j in range(len(ite)):
                preds_te.append(p_te); res.append(r[j])
        Pm = np.array(preds_te)  # n_train x n_te
        Rv = np.array(res)[:, None]
        outd = {}
        for a in alpha_list:
            n = len(Rv)
            k_lo = int(np.floor(a * (n + 1)))
            k_hi = int(np.ceil((1 - a) * (n + 1)))
            lo_v = np.sort(Pm - Rv, axis=0)[max(k_lo - 1, 0)]
            hi_v = np.sort(Pm + Rv, axis=0)[min(k_hi - 1, n - 1)]
            outd[a] = (lo_v, hi_v)
        return te, outd
    res = Parallel(n_jobs=N_JOBS)(delayed(fold)(tr, te) for tr, te in lobo)
    L = {a: np.full(N, np.nan) for a in alpha_list}; H = {a: np.full(N, np.nan) for a in alpha_list}
    for te, d in res:
        for a, (lo_v, hi_v) in d.items():
            L[a][te], H[a][te] = lo_v, hi_v
    rep = {}
    for a in alpha_list:
        cov = (y >= L[a]) & (y <= H[a])
        bcov = pd.Series(cov).groupby(blk).mean()
        rep[f"{1 - a:.0%}"] = {"coverage": float(cov.mean()), "mean_width_log10_F10": float(np.mean(H[a] - L[a])),
                               "factor_on_F_plus_10": float(10 ** (np.mean(H[a] - L[a]) / 2)),
                               "coverage_by_class": pd.Series(cov).groupby(cls).mean().round(3).to_dict(),
                               "blocks_below_nominal_minus_10pt": float(np.mean(bcov < (1 - a) - 0.10)),
                               "block_coverage_median": float(bcov.median())}
    return rep


out["cvplus"] = {k: cvplus_block(k) for k in ["CM", "T3_gridge"]}
print("cv+", json.dumps({k: {a: (round(v["coverage"], 3), round(v["factor_on_F_plus_10"], 2)) for a, v in d.items()} for k, d in out["cvplus"].items()}), flush=True)

# ---------------------------------------------------------------- c) hotspot capture
def cm_raw(tr, te):
    g = raw[tr].mean(); mm = pd.Series(raw[tr]).groupby(cls[tr]).mean().to_dict()
    return np.array([mm.get(c, g) for c in cls[te]])


p_cm = oof_fn(cm_raw, lobo, N)


def chain_raw(tr, te):
    g = raw[tr].mean(); mm = pd.Series(raw[tr]).groupby(cls[tr]).mean()
    rates = np.array([mm.get(c, g) for c in levels])
    return Pchain[te] @ rates


p_chain = oof_fn(chain_raw, lobo, N)
S = pd.DataFrame({"site": site, "obs": raw, "cm": p_cm, "chain": p_chain, "blk": blk}).groupby("site").agg(
    obs=("obs", "mean"), cm=("cm", "mean"), chain=("chain", "mean"), blk=("blk", "first"))
n = len(S); pos = S["obs"].clip(lower=0).values


def cap(score, k, idx=None, tieperm=0):
    s = S if idx is None else S.iloc[idx]
    sc = s[score].values.copy()
    if tieperm:
        r_ = np.random.default_rng(tieperm).random(len(sc)) * 1e-9 * np.nanstd(sc)
        sc = sc + r_
    kk = int(np.ceil(k * len(s))); top = np.argsort(-sc)[:kk]
    pp = s["obs"].clip(lower=0).values
    return pp[top].sum() / pp.sum()


hc = {}
for k in [0.05, 0.1, 0.2, 0.3]:
    row = {"random": int(np.ceil(k * n)) / n, "oracle": cap("obs", k)}
    for sc in ["cm", "chain"]:
        perms = [cap(sc, k, tieperm=t + 1) for t in range(500)]
        row[sc] = {"mean_over_ties": float(np.mean(perms)), "range_over_ties": [float(np.min(perms)), float(np.max(perms))],
                   "ci": ci(block_bootstrap(lambda idx: cap(sc, k, idx, tieperm=1), S["blk"].values, B=2000))}
    hc[f"k={k}"] = row
    print("capture", k, {a: (b if not isinstance(b, dict) else round(b["mean_over_ties"], 3)) for a, b in row.items()}, flush=True)
from scipy.stats import spearmanr
hc["spearman_site"] = {"cm": float(spearmanr(S["obs"], S["cm"]).correlation), "chain": float(spearmanr(S["obs"], S["chain"]).correlation)}
out["hotspot"] = hc
save_json(out, "e14_maps_conformal.json")
print("E14_DONE %.0fs" % (time.time() - t0))
