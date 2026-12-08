#!/usr/bin/env python3
"""E5: budget-facing evaluation of class-conditional rates (M2) against point-mode prediction (M1).

a) aggregate fidelity of held-out regions (geo clusters, countries, blocks)
b) class granularity: how much skill survives coarser class schemes a 10 m map can deliver
c) label-noise curve: class accuracy needed for positive point-scale transfer
d) conformal prediction intervals (block-grouped, CV+ style), coverage and width
e) decision diagnostics: capture / regret curves at k = 0.05 .. 0.30 with nested smearing
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time
sys.path.insert(0, _p.CODE)
from core import *
from features import build

t0 = time.time()
tag = sys.argv[1] if len(sys.argv) > 1 else "legacy"
m1spec = sys.argv[2] if len(sys.argv) > 2 else "LOC+CLIM+HYD"
m1learner = sys.argv[3] if len(sys.argv) > 3 else "hgb"
M1MAKE = {"hgb": hgb, "ridge": ridge_pipe, "gridge": None}[m1learner]
df = load()
y = df["y"].values
raw = df["CH4Av"].values.astype(float)
blk = df["block"].values
site = df["SiteID"].values
cls = df["Class"].astype(str).str.strip().values
N = len(df)
X1, _ = build(df, m1spec)
geo = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
rng = np.random.default_rng(0)

SCHEMES = {
    "7class": {c: c for c in set(cls)},
    "4group": {"Bog": "ombro", "PermBog": "ombro", "Fen": "minero", "Marshes": "minero", "PermWet": "pfwet",
               "UpTundra": "upland", "Boreal": "upland", "-": "-"},
    "3group": {"Bog": "wet", "Fen": "wet", "Marshes": "wet", "PermBog": "pf", "PermWet": "pf",
               "UpTundra": "upland", "Boreal": "upland", "-": "-"},
    "2group": {"Bog": "wet", "Fen": "wet", "Marshes": "wet", "PermBog": "wet", "PermWet": "wet",
               "UpTundra": "upland", "Boreal": "upland", "-": "-"},
}


def cm_pred(lab, tr, te, tgt):
    g = tgt[tr].mean()
    m = pd.Series(tgt[tr]).groupby(lab[tr]).mean().to_dict()
    return np.array([m.get(c, g) for c in lab[te]])


def smear_factor(resid):
    return float(np.mean(10.0 ** resid))


def m1_fold(tr, te):
    """deployable HGBR on log scale; Duan smearing from block-grouped inner CV on the training blocks"""
    inner = grouped_kfold(blk[tr], 5, seed=1)
    r = np.full(len(tr), np.nan)
    for itr, ite in inner:
        m = (GroupedRidge(blk[tr][itr]) if M1MAKE is None else M1MAKE()).fit(X1[tr][itr], y[tr][itr])
        r[ite] = y[tr][ite] - m.predict(X1[tr][ite])
    m = (GroupedRidge(blk[tr]) if M1MAKE is None else M1MAKE()).fit(X1[tr], y[tr])
    pl = m.predict(X1[te])
    return pl, 10.0 ** pl * smear_factor(r[np.isfinite(r)]) - 10.0, r


def m2_fold(tr, te, lab=cls):
    pl = cm_pred(lab, tr, te, y)
    praw = cm_pred(lab, tr, te, raw)  # arithmetic class means: the budget quantity
    inner = grouped_kfold(blk[tr], 5, seed=1)
    r = np.full(len(tr), np.nan)
    for itr, ite in inner:
        r[ite] = y[tr][ite] - cm_pred(lab[tr], itr, ite, y[tr])
    return pl, praw, r


out = {"tag": tag, "m1spec": m1spec, "m1learner": m1learner}

# ------------------------------------------------ a) aggregate fidelity of held-out units
agg = {}
for dn, g in [("block", blk), ("geocluster10", geo), ("country", df["Country"].values)]:
    rows = []
    for tr, te in (groups_to_folds(g) if dn == "block" else purged_folds(g, blk)):
        _, m1raw, _ = m1_fold(tr, te)
        _, m2raw, _ = m2_fold(tr, te)
        obs = raw[te].mean()
        rows.append(dict(unit=str(g[te][0]), n=len(te), obs=obs, m1=float(np.mean(m1raw)), m2=float(np.mean(m2raw)),
                         null=float(raw[tr].mean())))
    R = pd.DataFrame(rows)
    big = R[R["obs"] > 5]  # log-ratio only defined for clearly positive unit means
    res = {}
    for k in ["m1", "m2", "null"]:
        lr = np.log10(big[k].clip(lower=0.1) / big["obs"])
        res[k] = {"median_abs_log10_ratio": float(np.median(np.abs(lr))),
                  "share_within_factor2": float(np.mean(np.abs(lr) <= np.log10(2))),
                  "share_within_50pct": float(np.mean((big[k] / big["obs"]).between(0.5, 1.5))),
                  "weighted_rel_error": float((R[k] * R["n"]).sum() / (R["obs"] * R["n"]).sum() - 1),
                  "rmse": float(np.sqrt(np.mean((R[k] - R["obs"]) ** 2)))}
    from scipy.stats import wilcoxon
    a = np.abs(np.log10(big["m2"].clip(lower=0.1) / big["obs"]))
    b = np.abs(np.log10(big["m1"].clip(lower=0.1) / big["obs"]))
    c = np.abs(np.log10(big["null"].clip(lower=0.1) / big["obs"]))
    res["wilcoxon_m2_vs_m1_p"] = float(wilcoxon(a, b).pvalue) if len(a) > 5 else None
    res["wilcoxon_m2_vs_null_p"] = float(wilcoxon(a, c).pvalue) if len(a) > 5 else None
    res["n_units"] = len(R)
    res["n_units_positive"] = len(big)
    agg[dn] = res
    R.to_csv(RES + f"/e5_{tag}_agg_{dn}.csv", index=False)
    print("agg", dn, json.dumps(res), flush=True)
out["aggregate"] = agg

# ------------------------------------------------ b) class granularity under LOBO / geo / country
gran = {}
for sn, mp in SCHEMES.items():
    lab = np.array([mp.get(c, c) for c in cls])
    gran[sn] = {"n_levels": len(set(lab) - {"-"})}
    for dn, g in [("block", blk), ("geocluster10", geo), ("country", df["Country"].values)]:
        p = oof_fn(lambda tr, te, lab=lab: cm_pred(lab, tr, te, y), groups_to_folds(g) if dn == "block" else purged_folds(g, blk), N)
        gran[sn][dn] = round(nse(y, p), 3)
        if dn == "block":
            gran[sn]["block_ci"] = [round(v, 3) for v in nse_ci(y, p, blk, B=1000)]
            gran[sn]["block_site"] = round(group_mean_nse(y, p, site)[0], 3)
    print("granularity", sn, gran[sn], flush=True)
out["granularity"] = gran

# ------------------------------------------------ c) label-noise curve (LOBO, 7 classes and 2 groups)
lobo = groups_to_folds(blk)
noise = {}
for sn in ["7class", "4group", "2group"]:
    lab = np.array([SCHEMES[sn].get(c, c) for c in cls])
    levels = sorted(set(lab) - {"-"})
    base_pred = {}
    tabs = []
    for tr, te in lobo:
        g = y[tr].mean()
        mm = pd.Series(y[tr]).groupby(lab[tr]).mean().to_dict()
        tabs.append((te, mm, g))
    curve = {}
    for acc in [1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 1.0 / len(levels)]:
        vals = []
        for rep in range(200):
            p = np.full(N, np.nan)
            for te, mm, g in tabs:
                labs = lab[te].copy()
                flip = rng.random(len(te)) > acc
                for i in np.where(flip & (labs != "-"))[0]:
                    labs[i] = rng.choice([l for l in levels if l != labs[i]])
                p[te] = [mm.get(c, g) for c in labs]
            vals.append(nse(y, p))
        curve[f"{acc:.3f}"] = [float(np.mean(vals)), ci(vals)]
    noise[sn] = curve
    print("noise", sn, {k: round(v[0], 3) for k, v in curve.items()}, flush=True)
out["label_noise"] = noise

# ------------------------------------------------ d) conformal intervals (block-grouped CV+ style)
conf = {}
for mode in ["M1", "M2"]:
    lo = {a: np.full(N, np.nan) for a in (0.1, 0.2, 0.5)}
    hi = {a: np.full(N, np.nan) for a in (0.1, 0.2, 0.5)}
    lo_c = {a: np.full(N, np.nan) for a in (0.1, 0.2)}
    hi_c = {a: np.full(N, np.nan) for a in (0.1, 0.2)}
    for tr, te in lobo:
        if mode == "M1":
            pl, _, r = m1_fold(tr, te)
        else:
            pl, _, r = m2_fold(tr, te)
        assert np.all(np.isfinite(r)) and len(r) == len(tr)
        for a in lo:
            q = np.quantile(np.abs(r), min(1.0, np.ceil((1 - a) * (len(r) + 1)) / len(r)))
            lo[a][te], hi[a][te] = pl - q, pl + q
        if mode == "M2":  # Mondrian: class-conditional residual quantiles (pooled if <10 training records)
            ctr = cls[tr]
            for a in lo_c:
                for c in set(cls[te]):
                    rc = np.abs(r[ctr == c]) if (ctr == c).sum() >= 10 else np.abs(r)
                    q = np.quantile(rc, min(1.0, np.ceil((1 - a) * (len(rc) + 1)) / len(rc)))
                    sel = cls[te] == c
                    lo_c[a][te[sel]] = pl[sel] - q
                    hi_c[a][te[sel]] = pl[sel] + q
    row = {}
    for a in lo:
        cov = np.mean((y >= lo[a]) & (y <= hi[a]))
        w = np.mean(hi[a] - lo[a])
        cs = pd.Series((y >= lo[a]) & (y <= hi[a])).groupby(cls).mean().round(3).to_dict()
        row[f"{1 - a:.0%}"] = {"coverage": round(float(cov), 3), "mean_width_log10": round(float(w), 3),
                               "width_factor": round(float(10 ** (w / 2)), 2), "coverage_by_class": cs}
    for a in lo_c:
        cov = np.mean((y >= lo_c[a]) & (y <= hi_c[a]))
        w = np.mean(hi_c[a] - lo_c[a])
        row[f"mondrian_{1 - a:.0%}"] = {"coverage": round(float(cov), 3), "mean_width_log10": round(float(w), 3),
                                        "coverage_by_class": pd.Series((y >= lo_c[a]) & (y <= hi_c[a])).groupby(cls).mean().round(3).to_dict()} if mode == "M2" else None
    conf[mode] = row
    print("conformal", mode, json.dumps(row), flush=True)
out["conformal"] = conf

# ------------------------------------------------ e) decision diagnostics at site level (nested smearing)
p1 = np.full(N, np.nan)
p2 = np.full(N, np.nan)
for tr, te in lobo:
    _, p1[te], _ = m1_fold(tr, te)
    _, p2[te], _ = m2_fold(tr, te)
S = pd.DataFrame({"site": site, "blk": blk, "obs": raw, "m1": p1, "m2": p2}).groupby("site").agg(
    obs=("obs", "mean"), m1=("m1", "mean"), m2=("m2", "mean"), blk=("blk", "first"))
n = len(S)
pos = S["obs"].clip(lower=0)


def capture(score, idx, k):
    s = S.iloc[idx]
    kk = int(np.ceil(k * len(s)))
    top = np.argsort(-s[score].values)[:kk]
    return s["obs"].clip(lower=0).values[top].sum() / s["obs"].clip(lower=0).values.sum()


dec = {}
sblk = S["blk"].values
for k in [0.05, 0.1, 0.2, 0.3]:
    row = {"oracle": round(capture("obs", np.arange(n), k), 3), "random": round(int(np.ceil(k * n)) / n, 3)}
    for mname in ["m1", "m2"]:
        bs = block_bootstrap(lambda idx: capture(mname, idx, k), sblk, B=2000)
        row[mname] = [round(capture(mname, np.arange(n), k), 3), [round(v, 3) for v in ci(bs)]]
    dec[f"k={k}"] = row
for mname in ["m1", "m2"]:
    B_ = (S[mname].sum() - S["obs"].sum()) / S["obs"].sum()
    bs = block_bootstrap(lambda idx: (S[mname].values[idx].sum() - S["obs"].values[idx].sum()) / S["obs"].values[idx].sum(), sblk, B=2000)
    dec["aggregate_error_" + mname] = [round(float(B_), 3), [round(v, 3) for v in ci(bs)]]
    dec["site_nse_linear_" + mname] = round(nse(S["obs"].values, S[mname].values), 3)
    from scipy.stats import spearmanr
    dec["site_spearman_" + mname] = round(float(spearmanr(S["obs"], S[mname]).correlation), 3)
kg = np.round(np.arange(0.02, 0.51, 0.02), 2)
dec["curve_k"] = kg.tolist()
for mname in ["obs", "m1", "m2"]:
    dec["curve_" + mname] = [round(capture(mname, np.arange(n), k), 4) for k in kg]
S.to_csv(RES + f"/e5_{tag}_sites.csv")
out["decision"] = dec
print("decision", json.dumps(dec), flush=True)
save_json(out, f"e5_{tag}.json")
print("E5_DONE %.0fs" % (time.time() - t0))
