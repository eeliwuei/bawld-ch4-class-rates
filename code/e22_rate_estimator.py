#!/usr/bin/env python3
"""E22: which class-rate estimator transfers in level to the quantity a budget needs?

Target: arithmetic mean flux of a held-out unit's records of a wetland class (linear scale).
Estimators from the training records of the class:
  arith   : arithmetic mean
  backlog : 10^(mean log10(flux+10)) - 10, records weighted equally (no retransformation correction)
  backsite: as backlog, sites weighted equally (closer to a random-intercept model)
  median  : median flux
Designs: leave-one-block-out, purged geographic clusters, purged countries.
Summaries per class and pooled: median log10(estimate / held-out) over unit-class pairs, and the ratio of
summed predicted to summed observed flux over held-out records (a budget over held-out records).
Intervals resample held-out units.
"""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *

df = load()
raw = df["CH4Av"].values.astype(float); cls = df["Class"].astype(str).str.strip().values; blk = df["block"].values
site = df["SiteID"].values; N = len(df)
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
lg = np.log10(raw + 10)
rng = np.random.default_rng(0)


def est(idx):
    s = pd.DataFrame({"l": lg[idx], "s": site[idx]}).groupby("s")["l"].mean()
    return {"arith": raw[idx].mean(), "backlog": 10 ** lg[idx].mean() - 10, "backsite": 10 ** s.mean() - 10, "median": float(np.median(raw[idx]))}


def purge(groups):
    for u in pd.unique(groups):
        te = np.where(groups == u)[0]
        tr = np.where((groups != u) & ~np.isin(blk, np.unique(blk[te])))[0]
        yield u, tr, te


geo = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
DES = {"leave_block": blk, "geo_purged": geo, "country_purged": df["Country"].values}
EST = ["arith", "backlog", "backsite", "median"]
out = {"all_records": {c: est(np.where(cls == c)[0]) for c in WETC}}
rows = []
for dn, g in DES.items():
    for u, tr, te in purge(g):
        for c in WETC:
            mte, mtr = te[cls[te] == c], tr[cls[tr] == c]
            if len(mte) < 3 or len(mtr) < 5:
                continue
            e = est(mtr)
            rows.append(dict(design=dn, unit=str(u), cls=c, n_te=len(mte), obs=raw[mte].mean(), **e))
R = pd.DataFrame(rows)
R.to_csv(RES + "/e22_rate_estimator.csv", index=False)


def summ(d):
    s = {"pairs": int(len(d)), "records": int(d["n_te"].sum())}
    units = d["unit"].unique()
    for e in EST:
        ok = (d[e] > 0) & (d["obs"] > 0)
        s[e] = {"median_log10_ratio": float(np.median(np.log10(d.loc[ok, e] / d.loc[ok, "obs"]))),
                "sum_ratio": float((d[e] * d["n_te"]).sum() / (d["obs"] * d["n_te"]).sum())}
        bs = []
        for _ in range(2000):
            dd = pd.concat([d[d["unit"] == u] for u in rng.choice(units, len(units), replace=True)])
            bs.append((dd[e] * dd["n_te"]).sum() / (dd["obs"] * dd["n_te"]).sum())
        s[e]["sum_ratio_ci95"] = ci(bs)
    return s


out["designs"] = {}
for dn in DES:
    d = R[R["design"] == dn]
    out["designs"][dn] = {"pooled": summ(d), **{c: summ(d[d["cls"] == c]) for c in WETC if (d["cls"] == c).sum() >= 3}}
    p = out["designs"][dn]["pooled"]
    print(dn, p["pairs"], {e: (round(p[e]["median_log10_ratio"], 3), round(p[e]["sum_ratio"], 3), [round(x, 2) for x in p[e]["sum_ratio_ci95"]]) for e in EST}, flush=True)
print("all-record class rates", json.dumps(out["all_records"]), flush=True)
save_json(out, "e22_rate_estimator.json")
print("E22_DONE")
