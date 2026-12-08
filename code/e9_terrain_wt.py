#!/usr/bin/env python3
"""E9: terrain/soil/permafrost/RS predictors in point mode, and recoverability of water table.

a) point mode (M1) with each predictor group, alone and on top of the legacy deployable tier
b) water table (WTAv, in-situ) predicted from deployable predictor sets under LOBO
c) deployable water-table chain on top of class rates: WT is cross-fitted inside every outer
   training fold (training records carry inner out-of-fold WT predictions, held-out records carry
   predictions from the model fitted on the outer training fold), then added to the class-rate model
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time
sys.path.insert(0, _p.CODE)
from core import *
from features import build, merged
import warnings
warnings.filterwarnings("ignore")

t0 = time.time()
df = load()
M = merged(df)
y = df["y"].values
blk = df["block"].values
cls = df["Class"].astype(str).str.strip().values
N = len(df)
lobo = groups_to_folds(blk)
T3 = legacy_tiers(df)["T3"]
WT = df["WTAv"].values.astype(float)
has = lambda c: c in M.columns


def cols(prefixes, r=None):
    out = []
    for p in prefixes:
        c = p if r is None else f"{p}_r{r}"
        if has(c):
            out.append(c)
    return out


GROUPS = {}
for r in [0, 100, 250, 500, 1000, 2000]:
    GROUPS[f"HAND_r{r}"] = cols(["hand_med", "hand_mean", "hand_p10", "hand_p90", "hand_lt1", "hand_lt5"], r)
    GROUPS[f"TWI_r{r}"] = cols(["twi_med", "twi_mean", "twi_p10", "twi_p90"], r)
    GROUPS[f"TERRAIN_r{r}"] = GROUPS[f"HAND_r{r}"] + GROUPS[f"TWI_r{r}"] + cols(["slope_mean", "tpi300_mean", "tpi1000_mean", "elev_mean"], r)
GROUPS["SOIL"] = [c for c in M.columns if c.startswith("sg_")]
GROUPS["PERMAFROST"] = [c for c in M.columns if c.startswith("pf_") and c not in ("pf_zone",)]
GROUPS["MODIS_clim"] = cols(["modis_ndvi_ja_px", "modis_evi_ja_px", "modis_ndvi_ja_3x3", "modis_evi_ja_3x3"])
for r in [0, 100, 250, 500, 1000]:
    GROUPS[f"PALSAR_r{r}"] = cols(["palsar_hh_db", "palsar_hv_db", "palsar_waterfrac"], r)
    GROUPS[f"S1_r{r}"] = cols(["s1_vv_db", "s1_vh_db"], r)
GROUPS = {k: v for k, v in GROUPS.items() if v}
GROUPS["RICH_terrain_soil_pf_rs"] = sorted(set(GROUPS.get("TERRAIN_r500", []) + GROUPS.get("SOIL", []) + GROUPS.get("PERMAFROST", [])
                                               + GROUPS.get("MODIS_clim", []) + GROUPS.get("PALSAR_r250", []) + GROUPS.get("S1_r250", [])))


def X_of(cols_):
    return M[cols_].apply(pd.to_numeric, errors="coerce").values.astype(float)


out = {"groups": {k: v for k, v in GROUPS.items()}, "m1": {}, "wt": {}, "wt_chain": {}}
for g, cl in GROUPS.items():
    X = X_of(cl)
    row = {"n_cols": len(cl), "nan_share": float(np.isnan(X).mean())}
    row["alone_hgb"] = nse(y, oof(X, y, lobo))
    row["alone_ridge"] = nse(y, oof_gridge(X, y, lobo, blk))
    row["T3_plus_hgb"] = nse(y, oof(np.column_stack([T3, X]), y, lobo))
    row["T3_plus_ridge"] = nse(y, oof_gridge(np.column_stack([T3, X]), y, lobo, blk))
    out["m1"][g] = row
    print("m1", g, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

# b) water-table recoverability (records with in-situ WT only; folds still by block)
w = np.isfinite(WT)
wi = np.where(w)[0]
fw = [(np.where(blk[wi] != u)[0], np.where(blk[wi] == u)[0]) for u in pd.unique(blk[wi])]
rnd = random_kfold(len(wi), 5, seed=0)
WTSETS = {"legacy_T3": T3, "T3+TERRAIN_r500": np.column_stack([T3, X_of(GROUPS.get("TERRAIN_r500", []))]),
          "T3+RICH": np.column_stack([T3, X_of(GROUPS["RICH_terrain_soil_pf_rs"])])}
for k in ["TERRAIN_r0", "TERRAIN_r250", "TERRAIN_r1000", "PALSAR_r250", "S1_r250", "SOIL", "PERMAFROST"]:
    if k in GROUPS:
        WTSETS["T3+" + k] = np.column_stack([T3, X_of(GROUPS[k])])
for k, X in WTSETS.items():
    Xw, yw = X[wi], WT[wi]
    row = {}
    for ln, mk in [("hgb", hgb), ("ridge", None), ("rf", rf_pipe)]:
        if mk is None:
            pb = oof_gridge(Xw, yw, fw, blk[wi]); pr = oof_gridge(Xw, yw, rnd, blk[wi])
        else:
            pb = oof(Xw, yw, fw, make=mk); pr = oof(Xw, yw, rnd, make=mk)
        row[ln] = {"block_R2": nse(yw, pb), "random_R2": nse(yw, pr),
                   "block_ci": nse_ci(yw, pb, blk[wi], B=1000)}
    out["wt"][k] = row
    print("wt", k, {ln: (round(v["block_R2"], 3), round(v["random_R2"], 3)) for ln, v in row.items()}, flush=True)
out["wt_n"] = {"records": int(w.sum()), "sites": int(df.loc[w, "SiteID"].nunique()), "blocks": int(len(set(blk[w])))}

# c) deployable WT chain on top of class rates
def chain_fp(Xd, wt_model):
    def fp(tr, te):
        trw = tr[np.isfinite(WT[tr])]
        # inner cross-fitted WT for all training records (block-grouped)
        inner = grouped_kfold(blk[tr], 5, seed=2)
        wt_tr = np.full(len(tr), np.nan)
        for itr, ite in inner:
            a = tr[itr]
            a = a[np.isfinite(WT[a])]
            if len(a) < 30:
                continue
            mdl_ = GroupedRidge(blk[a]) if wt_model is None else wt_model()
            wt_tr[ite] = mdl_.fit(Xd[a], WT[a]).predict(Xd[tr[ite]])
        mdl_ = GroupedRidge(blk[trw]) if wt_model is None else wt_model()
        wt_te = mdl_.fit(Xd[trw], WT[trw]).predict(Xd[te])
        g = y[tr].mean()
        mu = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
        f = lambda idx: np.array([mu.get(c, g) for c in cls[idx]])
        r = y[tr] - f(tr)
        mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))
        mdl.fit(wt_tr[:, None], r)
        return f(te) + mdl.predict(wt_te[:, None])
    return fp


def cm_fp(tr, te):
    g = y[tr].mean()
    mu = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
    return np.array([mu.get(c, g) for c in cls[te]])


base = oof_fn(cm_fp, lobo, N)
class _GR:
    def __init__(self): pass
    def fit(self, X, y_):
        self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))).fit(X, y_); return self
    def predict(self, X): return self.m.predict(X)


for k in ["legacy_T3", "T3+TERRAIN_r500", "T3+RICH"]:
    for ln, mk in [("ridge", None), ("hgb", hgb)]:
        p = oof_fn(chain_fp(WTSETS[k], mk), lobo, N)
        d, ple = paired_diff_ci(y, base, p, blk, B=2000)
        out["wt_chain"][f"{k}|{ln}"] = {"nse": nse(y, p), "delta_vs_classmean": nse(y, p) - nse(y, base), "delta_ci": d}
        print("wt_chain", k, ln, out["wt_chain"][f"{k}|{ln}"], flush=True)
save_json(out, "e9_terrain_wt.json")
print("E9_DONE %.0fs" % (time.time() - t0))
