#!/usr/bin/env python3
"""E3: does wetland information mapped at finer resolution recover transferable skill?

For each product x extraction radius:
 a) point mode (M1): map features alone, and legacy deployable tier + map features,
    HGBR (fixed published configuration) and ridge (in-fold imputation/scaling/penalty), LOBO NSE
 b) deployable class-stratified chain: a classifier trained in-fold predicts the field class
    (7 classes and wetland/upland) from map features; the flux prediction is the probability-
    weighted mean of in-fold class rates, sum_c P(c|x) mu_c. Accuracy and NSE under LOBO.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time
sys.path.insert(0, _p.CODE)
from core import *
from features import build, merged
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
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
grp2 = np.array({"Bog": "wet", "Fen": "wet", "Marshes": "wet", "PermBog": "wet", "PermWet": "wet",
                 "UpTundra": "upland", "Boreal": "upland"}.get(c, "-") for c in cls) if False else \
    np.array([{"Bog": "wet", "Fen": "wet", "Marshes": "wet", "PermBog": "wet", "PermWet": "wet",
               "UpTundra": "upland", "Boreal": "upland"}.get(c, "-") for c in cls])

WC = ["tree", "shrub", "grass", "herbwet", "mosslichen", "water", "bare", "snowice"]
CCI = ["tree", "shrub", "grass", "herb_all", "flooded", "flooded_tree", "flooded_shrubherb", "lichenmoss", "sparse", "water", "bare", "snow"]
GLWD = ["g_peat_ab_open", "g_peat_ab_forest", "g_nonpeat_open", "g_nonpeat_forest", "g_openwater", "g_wet_all",
        "g_peat_all", "g_saturated", "g_flooded", "c00_dryland"]
GSW = ["occ_mean", "occ_gt0", "occ_gt50", "seas_mean"]


def cols_for(prod, r):
    if prod == "BAWLD_0.5deg":
        return ["g_WET", "g_PEB", "g_WTU", "g_MAR", "g_BOG", "g_FEN", "g_TUN", "g_BOR", "g_LAK", "g_RIV"]
    if prod == "GLWDv2_500m":
        return [f"glwd_{c}_{'px' if r == 0 else 'r%d' % r}" for c in GLWD]
    if prod == "CCI_300m_yearmatched":
        return [f"cci_{c}_r{r}" for c in CCI]
    if prod == "WorldCover_10m":
        return [f"wc10_{c}_r{r}" for c in WC]
    if prod == "JRC_GSW_30m":
        return [f"gsw_{c}_r{r}" for c in GSW]
    if prod == "peatmap":
        return [f"peatmap_frac_r{r}"]
    raise KeyError(prod)


PRODUCTS = {"BAWLD_0.5deg": [0], "GLWDv2_500m": [0, 1000, 2000, 5000, 10000, 25000],
            "CCI_300m_yearmatched": [300, 1000, 3000],
            "WorldCover_10m": [50, 100, 250, 500, 1000, 2000, 5000],
            "JRC_GSW_30m": [50, 100, 250, 500, 1000, 2000, 5000]}
if any(c.startswith("peatmap_frac") for c in M.columns):
    PRODUCTS["peatmap"] = sorted(int(c.split("_r")[-1]) for c in M.columns if c.startswith("peatmap_frac_r"))


def chain_fp(Xm, labels, clf_kind):
    def fp(tr, te):
        lab_tr = labels[tr]
        ok = lab_tr != "-"
        imp = SimpleImputer(strategy="median").fit(Xm[tr])
        sc = StandardScaler().fit(imp.transform(Xm[tr]))
        Z = sc.transform(imp.transform(Xm))
        if clf_kind == "logit":
            clf = LogisticRegression(C=1.0, max_iter=2000)
        else:
            clf = RandomForestClassifier(300, min_samples_leaf=5, random_state=42, n_jobs=1)
        clf.fit(Z[tr][ok], lab_tr[ok])
        P = clf.predict_proba(Z[te])
        mu = pd.Series(y[tr]).groupby(labels[tr]).mean()
        g = y[tr].mean()
        rates = np.array([mu.get(c, g) for c in clf.classes_])
        pred = P @ rates
        hard = clf.classes_[P.argmax(1)]
        return np.column_stack([pred, (hard == labels[te]).astype(float), (labels[te] != "-").astype(float)])
    return fp


def run_chain(Xm, labels, kind):
    out = np.full((N, 3), np.nan)
    res = Parallel(n_jobs=N_JOBS)(delayed(lambda tr, te: (te, chain_fp(Xm, labels, kind)(tr, te)))(tr, te) for tr, te in lobo)
    for te, v in res:
        out[te] = v
    p, hit, valid = out[:, 0], out[:, 1], out[:, 2] == 1
    return nse(y, p), float(hit[valid].mean())


rows = []
for prod, radii in PRODUCTS.items():
    for r in radii:
        cols = cols_for(prod, r)
        cols = [c for c in cols if c in M.columns]
        Xm = M[cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
        row = {"product": prod, "radius_m": r, "n_cols": len(cols), "nan_share": float(np.isnan(Xm).mean())}
        row["M1_map_hgb"] = nse(y, oof(Xm, y, lobo))
        row["M1_map_ridge"] = nse(y, oof_gridge(Xm, y, lobo, blk))
        row["M1_T3map_hgb"] = nse(y, oof(np.column_stack([T3, Xm]), y, lobo))
        row["M1_T3map_ridge"] = nse(y, oof_gridge(np.column_stack([T3, Xm]), y, lobo, blk))
        for lab_name, labels in [("7class", cls), ("2group", grp2)]:
            for kind in ["logit", "rf"]:
                n_, acc = run_chain(Xm, labels, kind)
                row[f"chain_{lab_name}_{kind}_nse"] = n_
                row[f"chain_{lab_name}_{kind}_acc"] = acc
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

R = pd.DataFrame(rows)
R.to_csv(RES + "/e3_resolution.csv", index=False)
# majority-class baselines for the accuracy columns
base = {}
for lab_name, labels in [("7class", cls), ("2group", grp2)]:
    hits = []
    for tr, te in lobo:
        maj = pd.Series(labels[tr][labels[tr] != "-"]).mode()[0]
        v = labels[te] != "-"
        hits += list(labels[te][v] == maj)
    base[lab_name] = float(np.mean(hits))
save_json({"majority_class_accuracy": base}, "e3_resolution_baselines.json")
print("majority baselines", base)
print("E3_DONE %.0fs" % (time.time() - t0))
