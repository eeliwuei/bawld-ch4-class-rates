#!/usr/bin/env python3
"""E1: validation ladder for point-mode (M1) and class-conditional-rate (M2) estimators.

Designs: repeated record-random 5-fold (x100), repeated block-grouped 5-fold (x100, same
training fraction as random 5-fold), leave-one-study/site/block-out, leave-one-geo-cluster-out
(spherical k-means, k=10), leave-one-country-out, and leave-one-block-out with spatial buffers.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time
sys.path.insert(0, _p.CODE)
from core import *

t0 = time.time()
df = load()
y = df["y"].values
raw = df["CH4Av"].values.astype(float)
blk = df["block"].values
site = df["SiteID"].values
cls = df["Class"].astype(str).str.strip().values
T = legacy_tiers(df)
N = len(df)


def classmean_fp(log=True):
    def fp(tr, te):
        tgt = y if log else raw
        g = tgt[tr].mean()
        m = pd.Series(tgt[tr]).groupby(cls[tr]).mean().to_dict()
        v = np.array([m.get(c, g) for c in cls[te]])
        return v if log else np.log10(np.clip(v, -9.99, None) + 10.0)
    return fp


def null_fp(tr, te):
    return np.full(len(te), y[tr].mean())


ARMS = {
    "M1_deployable_T3": lambda f: oof(T["T3"], y, f),
    "M1_T3+BAWLDmap": lambda f: oof(T["T35"], y, f),
    "M2_classmean_log": lambda f: oof_fn(classmean_fp(True), f, N),
    "M2_classmean_raw": lambda f: oof_fn(classmean_fp(False), f, N),
    "M2_class_HGBR": lambda f: oof(T["CLS"], y, f),
    "field_tier_T4": lambda f: oof(T["T4"], y, f),
    "null": lambda f: oof_fn(null_fp, f, N),
}

res = {"designs": {}, "repeated": {}, "buffered": {}}
geo = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
DESIGNS = {
    "leave_study": groups_to_folds(df["RefID"].values),
    "leave_site": groups_to_folds(site),
    "leave_block": groups_to_folds(blk),
    "leave_geocluster10": groups_to_folds(geo),
    "leave_country": groups_to_folds(df["Country"].values),
}
for dn, f in DESIGNS.items():
    d = nearest_train_km(df, f)
    row = {"folds": len(f), "median_km": float(np.nanmedian(d)), "p10_km": float(np.nanpercentile(d, 10)),
           "p90_km": float(np.nanpercentile(d, 90)), "train_frac": float(np.mean([len(tr) / N for tr, _ in f]))}
    for an, fn_ in ARMS.items():
        p = fn_(f)
        row[an] = round(nse(y, p), 3)
        row[an + "_site"] = round(group_mean_nse(y, p, site)[0], 3)
        if dn in ("leave_block", "leave_geocluster10", "leave_country"):
            row[an + "_ci"] = [round(v, 3) for v in nse_ci(y, p, blk if dn == "leave_block" else
                                                         (geo if dn == "leave_geocluster10" else df["Country"].values), B=1000)]
    res["designs"][dn] = row
    print(dn, {k: v for k, v in row.items() if not k.endswith("_ci")}, flush=True)

# repeated random vs repeated block-grouped 5-fold (matched training fraction)
REP = 100
rep = {an: {"random": [], "grouped": []} for an in ARMS}
for s in range(REP):
    fr = random_kfold(N, 5, seed=s)
    fg = grouped_kfold(blk, 5, seed=s)
    for an, fn_ in ARMS.items():
        rep[an]["random"].append(nse(y, fn_(fr)))
        rep[an]["grouped"].append(nse(y, fn_(fg)))
    if s % 10 == 9:
        print("rep", s + 1, {an: (round(np.mean(v["random"]), 3), round(np.mean(v["grouped"]), 3)) for an, v in rep.items()}, flush=True)
for an, v in rep.items():
    r, g = np.array(v["random"]), np.array(v["grouped"])
    res["repeated"][an] = {"random_mean": float(r.mean()), "random_ci": ci(r), "grouped_mean": float(g.mean()),
                           "grouped_ci": ci(g), "inflation_mean": float((r - g).mean()), "inflation_ci": ci(r - g),
                           "frac_draws_random_gt_grouped": float(np.mean(r > g))}
print("repeated", json.dumps(res["repeated"], indent=0), flush=True)

# distance-decay: leave-one-block-out with spatial buffers
for R in [0, 10, 25, 50, 100, 200, 400, 800]:
    f = buffered_block_folds(df, R) if R > 0 else groups_to_folds(blk)
    row = {"train_frac": float(np.mean([len(tr) / N for tr, _ in f])),
           "median_km": float(np.nanmedian(nearest_train_km(df, f)))}
    for an in ["M1_deployable_T3", "M2_classmean_log", "M2_class_HGBR", "field_tier_T4", "null"]:
        p = ARMS[an](f)
        row[an] = round(nse(y, p), 3)
        row[an + "_ci"] = [round(v, 3) for v in nse_ci(y, p, blk, B=1000)]
    res["buffered"][str(R)] = row
    print("buffer", R, {k: v for k, v in row.items() if not k.endswith("_ci")}, flush=True)

save_json(res, "e1_ladder.json")
print("E1_DONE %.0fs" % (time.time() - t0))
