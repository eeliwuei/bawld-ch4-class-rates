#!/usr/bin/env python3
"""E8: structural limits of point-mode prediction, area of applicability, and value of field information.

a) structure: variance within shared coordinates, coordinate-level ceiling, coordinate precision,
   class accuracy attainable by an oracle map that reports each coordinate's majority class
b) area of applicability (Meyer & Pebesma 2021) per fold; skill inside vs outside
c) value of field information on top of class rates (M2): water table, vegetation, soil temperature
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time, collections
sys.path.insert(0, _p.CODE)
from core import *
from features import build

t0 = time.time()
df = load()
y = df["y"].values
blk = df["block"].values
cls = df["Class"].astype(str).str.strip().values
cid = df["coord_id"].values
N = len(df)
lobo = groups_to_folds(blk)
out = {}

# ---------------------------------------------------------------- a) structure
tot = ((y - y.mean()) ** 2).sum()
def within(g):
    return sum(((y[g == u] - y[g == u].mean()) ** 2).sum() for u in pd.unique(g)) / tot
cc = np.array([f"{a}|{b}" for a, b in zip(cid, cls)])
v = cls != "-"
SCH = {"7class": {c: c for c in set(cls)},
       "4group": {"Bog": "ombro", "PermBog": "ombro", "Fen": "minero", "Marshes": "minero", "PermWet": "pfwet",
                  "UpTundra": "upland", "Boreal": "upland", "-": "-"},
       "2group": {"Bog": "wet", "Fen": "wet", "Marshes": "wet", "PermBog": "wet", "PermWet": "wet",
                  "UpTundra": "upland", "Boreal": "upland", "-": "-"}}
oracle = {}
for sn, mp in SCH.items():
    lab = np.array([mp.get(c, c) for c in cls])
    hits = sum(collections.Counter(lab[(cid == k) & v]).most_common(1)[0][1] for k in set(cid[v]))
    oracle[sn] = {"oracle_coordinate_accuracy": hits / v.sum(),
                  "majority_class_accuracy": collections.Counter(lab[v]).most_common(1)[0][1] / v.sum()}
multi = [k for k in set(cid) if len(set(cls[cid == k]) - {"-"}) > 1]
out["structure"] = {
    "within_coordinate_SS_share": within(cid), "within_site_SS_share": within(df["SiteID"].values),
    "within_coordinate_x_class_SS_share": within(cc), "coordinate_mean_R2_ceiling": 1 - within(cid),
    "n_coords": int(len(set(cid))), "coords_with_multiple_classes": len(multi),
    "records_at_multiclass_coords": int(np.isin(cid, multi).sum()),
    "lat_decimals": collections.Counter(df["lat_dec"].astype(int)).most_common(),
    "lon_decimals": collections.Counter(df["lon_dec"].astype(int)).most_common(),
    "max_lat_decimals": int(df["lat_dec"].max()),
    "oracle_map": oracle}
print("structure", json.dumps(out["structure"], default=str), flush=True)

# ---------------------------------------------------------------- b) area of applicability
def aoa_inside(X, folds):
    Z = SimpleImputer(strategy="median").fit_transform(X)
    inside = np.zeros(N, bool)
    di = np.full(N, np.nan)
    for tr, te in folds:
        mu, sd = Z[tr].mean(0), Z[tr].std(0)
        sd[sd == 0] = 1
        A, Bt = (Z[tr] - mu) / sd, (Z[te] - mu) / sd
        D = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(D, np.inf)
        dtr = D.min(1)
        # training-sample DI from cross-validated distances: nearest training point in another block
        btr = blk[tr]
        Dx = D.copy()
        Dx[btr[:, None] == btr[None, :]] = np.inf
        dcv = Dx.min(1)
        mdist = np.mean(D[np.isfinite(D)])
        thr_di = dcv / mdist
        q1, q3 = np.percentile(thr_di[np.isfinite(thr_di)], [25, 75])
        thr = q3 + 1.5 * (q3 - q1)
        dte = np.sqrt(((Bt[:, None, :] - A[None, :, :]) ** 2).sum(-1)).min(1) / mdist
        di[te] = dte
        inside[te] = dte <= thr
    return inside, di


T = legacy_tiers(df)
aoa = {}
arms = {"M1_T3": (T["T3"], lambda f: oof(T["T3"], y, f)),
        "M2_class_HGBR": (T["CLS"], lambda f: oof(T["CLS"], y, f)),
        "M2_class+clim": (np.column_stack([T["CLS"], T["CLIM"]]), lambda f: oof(np.column_stack([T["CLS"], T["CLIM"]]), y, f, make=ridge_pipe))}
for an, (X, pfun) in arms.items():
    ins, di = aoa_inside(X, lobo)
    p = pfun(lobo)
    aoa[an] = {"frac_inside": float(ins.mean()), "nse_inside": nse(y[ins], p[ins]) if ins.sum() > 20 else None,
               "nse_outside": nse(y[~ins], p[~ins]) if (~ins).sum() > 20 else None,
               "mae_inside": float(np.mean(np.abs(y - p)[ins])) if ins.any() else None,
               "mae_outside": float(np.mean(np.abs(y - p)[~ins])) if (~ins).any() else None,
               "spearman_DI_abs_error": float(pd.Series(di).corr(pd.Series(np.abs(y - p)), method="spearman"))}
    print("aoa", an, aoa[an], flush=True)
out["aoa"] = aoa

# ---------------------------------------------------------------- c) value of field information on top of class rates
WT = df["WTAv"].values.astype(float)
TS = df[["TSoilA", "TsoilB"]].apply(pd.to_numeric, errors="coerce").mean(axis=1).values
VEG, _ = veg_onehot(df)
CLS = T["CLS"]


def resid_fp(Z):
    def fp(tr, te):
        g = y[tr].mean()
        m = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
        f = lambda idx: np.array([m.get(c, g) for c in cls[idx]])
        mdl = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                            RidgeCV(alphas=np.logspace(-2, 3, 11)))
        mdl.fit(Z[tr], y[tr] - f(tr))
        return f(te) + mdl.predict(Z[te])
    return fp


def cm_fp(tr, te):
    g = y[tr].mean()
    m = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
    return np.array([m.get(c, g) for c in cls[te]])


base = oof_fn(cm_fp, lobo, N)
voi = {"class_mean": {"nse": nse(y, base)}}
cands = {"+water_table": WT[:, None], "+vegetation": VEG, "+soil_temperature": TS[:, None],
         "+water_table+vegetation": np.column_stack([WT, VEG]),
         "+water_table+vegetation+soil_temperature": np.column_stack([WT, VEG, TS])}
for k, Z in cands.items():
    p = oof_fn(resid_fp(Z), lobo, N)
    d, ple = paired_diff_ci(y, base, p, blk, B=4000)
    voi[k] = {"nse": nse(y, p), "delta": nse(y, p) - nse(y, base), "delta_ci": d, "p_le0": ple,
              "coverage_of_measurement": float(np.mean(np.isfinite(Z).all(1))) if Z.shape[1] == 1 else None}
    # complete-case view for the single-variable arms
    if Z.shape[1] == 1:
        cc_ = np.isfinite(Z[:, 0])
        voi[k]["nse_complete_case"] = nse(y[cc_], p[cc_])
        voi[k]["class_mean_complete_case"] = nse(y[cc_], base[cc_])
    print("voi", k, voi[k], flush=True)
out["value_of_field_information"] = voi
# HGBR versions for comparison with the published +0.328 -> +0.477 water-table result
for k, Z in {"T4": T["T4"], "T4+WT": np.column_stack([T["T4"], WT]), "CLS+WT": np.column_stack([CLS, WT])}.items():
    out.setdefault("hgbr_wt", {})[k] = nse(y, oof(Z, y, lobo))
print("hgbr_wt", out["hgbr_wt"], flush=True)
save_json(out, "e8_structure_voi.json")
print("E8_DONE %.0fs" % (time.time() - t0))
