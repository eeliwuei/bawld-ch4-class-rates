#!/usr/bin/env python3
"""E25: how far below the arithmetic mean do median-based and back-transformed log-scale rate estimators fall,
across compilations, classes, transforms and flux definitions?

Data: BAWLD-CH4 terrestrial records (static chamber, eddy covariance), Treat et al. (2018) growing-season means
(chamber, eddy covariance) and measured annual fluxes. Wetland classes Bog, Fen, Marshes, PermBog, PermWet (Treat
classes mapped as in e24). For each class and estimator, the ratio estimator / arithmetic mean, with an interval from
resampling sites (0.1 degree locations); a budget-level factor weights the class estimates by BAWLD class areas:
  F = sum_c A_c est_c / sum_c A_c mean_c.
Estimators: median; back-transformed mean of log10(x + 10) (records, and sites weighted equally); geometric mean
of positive values (back-transformed mean of ln x); back-transformed mean of ln(x + 1).
"""
import paths as _p  # repository layout (code/paths.py)
import sys, csv
sys.path.insert(0, _p.CODE)
from core import *

rng = np.random.default_rng(0)
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
AREA = {k: v[1] for k, v in json.load(open(RES + "/e19_budget.json"))["wetland_area_Mkm2"].items() if k in WETC}

EST = {
    "median": lambda x, s: np.median(x),
    "backlog10p10": lambda x, s: 10 ** np.mean(np.log10(x + 10)) - 10,
    "backlog10p10_sites": lambda x, s: 10 ** pd.Series(np.log10(x + 10)).groupby(s).mean().mean() - 10,
    "geomean_positive": lambda x, s: np.exp(np.mean(np.log(x[x > 0]))) if (x > 0).sum() >= 2 else np.nan,
    "backln1p": lambda x, s: np.exp(np.mean(np.log1p(np.clip(x, -0.99, None)))) - 1,
}

# ---------------------------------------------------------------- data sets
rows = list(csv.reader(open(_p.SRC + "/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace")))
h = rows[0]; ix = {c: i for i, c in enumerate(h)}
num = lambda r, c: float(r[ix[c]]) if r[ix[c]].strip() not in ("", "-", "NA") else np.nan
BW = pd.DataFrame([dict(lat=num(r, "LatDec"), lon=num(r, "LongDec"), x=num(r, "CH4Av"), cls=r[ix["Class"]].strip(), meth=r[ix["Meth"]].strip())
                   for r in rows[1:] if len(r) >= len(h)])
BW = BW[BW["cls"].isin(WETC) & BW["x"].notna() & BW["lat"].notna()]
BW["loc"] = BW["lat"].round(1).astype(str) + "|" + BW["lon"].round(1).astype(str)

T = pd.read_csv(ROOT + "/ext/treat2018/Annual CH4 estimates_v6a2.txt", sep="\t", encoding="latin1")
T = T.rename(columns={"Mean daily grow CH4 (mg CH4 m-2 d-1)": "gs_mean", "Annual_gCH4_m2_y": "annual", "Lat_N": "lat", "Long_E": "lon",
                      "Measured or estimated annual flux": "annual_type"})
for c in ["gs_mean", "annual", "lat", "lon"]:
    T[c] = pd.to_numeric(T[c], errors="coerce")
T = T[(T["RemoveQC"].astype(str).str.upper() != "TRUE") & T["lat"].notna()].copy()
pf = T["Permafrost"].astype(str).str.upper() == "TRUE"; w = T["WetlandClass"].astype(str).str.strip()
T["cls"] = [("PermBog" if p else "Bog") if a == "Bog" else (("PermWet" if p else "Fen") if a == "Fen" else ("Marshes" if a == "Marsh" else None)) for a, p in zip(w, pf)]
T = T[T["cls"].notna()].copy()
T = T[~(T["annual"].notna() & np.isclose(T["gs_mean"], T["annual"], rtol=1e-4))].copy()  # value copied between the two fields
T["loc"] = T["lat"].round(1).astype(str) + "|" + T["lon"].round(1).astype(str)
ch = T["Method"].astype(str).str.contains("Chamber|chamber|Autoch")
ec = T["Method"].astype(str).str.contains("EC") & ~ch

SETS = {
    "BAWLD-CH4 chamber, growing-season mean": BW[BW["meth"] == "C"].rename(columns={}),
    "BAWLD-CH4 eddy covariance, growing-season mean": BW[BW["meth"] == "E"],
    "Treat 2018 chamber, growing-season mean": T[ch & T["gs_mean"].notna()].assign(x=lambda d: d["gs_mean"]),
    "Treat 2018 eddy covariance, growing-season mean": T[ec & T["gs_mean"].notna()].assign(x=lambda d: d["gs_mean"]),
    "Treat 2018 measured annual flux": T[(T["annual_type"].astype(str).str.strip() == "Measured") & T["annual"].notna()].assign(x=lambda d: d["annual"]),
}


def class_estimates(D):
    out = {}
    for c in WETC:
        d = D[D["cls"] == c]
        if len(d) < 3:
            continue
        x = d["x"].values.astype(float); s = d["loc"].values
        out[c] = {"n": int(len(d)), "n_loc": int(d["loc"].nunique()), "mean": float(x.mean()),
                  **{e: float(f(x, s)) for e, f in EST.items()}}
    return out


def budget_factor(ce, e):
    cs = [c for c in WETC if c in ce and np.isfinite(ce[c][e])]
    if len(cs) < 3:
        return np.nan, cs
    return float(sum(AREA[c] * ce[c][e] for c in cs) / sum(AREA[c] * ce[c]["mean"] for c in cs)), cs


res = {}
for name, D in SETS.items():
    D = D[np.isfinite(D["x"])]
    ce = class_estimates(D)
    r = {"n_records": int(len(D)), "n_locations": int(D["loc"].nunique()), "classes": {c: v["n"] for c, v in ce.items()},
         "class_ratio": {c: {e: v[e] / v["mean"] for e in EST} for c, v in ce.items()}}
    # pooled (all wetland records as one stratum)
    x = D["x"].values.astype(float); s = D["loc"].values
    r["pooled_ratio"] = {e: float(f(x, s) / x.mean()) for e, f in EST.items()}
    # area-weighted budget factor with a location bootstrap
    locs = pd.unique(D["loc"]); li = {u: np.where(D["loc"].values == u)[0] for u in locs}
    r["budget_factor"] = {}
    for e in EST:
        F, cs = budget_factor(ce, e)
        bs = []
        for _ in range(1000):
            ii = np.concatenate([li[u] for u in rng.choice(locs, len(locs), replace=True)])
            fb, _ = budget_factor(class_estimates(D.iloc[ii]), e)
            bs.append(fb)
        r["budget_factor"][e] = {"factor": F, "ci95": ci(np.array(bs, float)), "classes_used": cs}
    res[name] = r
    print(name, r["n_records"], r["n_locations"], {e: round(v["factor"], 3) if np.isfinite(v["factor"]) else None for e, v in r["budget_factor"].items()},
          "pooled", {e: round(v, 3) for e, v in r["pooled_ratio"].items()}, flush=True)
save_json(res, "e25_estimator_bias.json")
print("E25_DONE")
