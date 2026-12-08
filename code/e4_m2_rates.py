#!/usr/bin/env python3
"""E4: class-conditional rate transfer (deployment mode M2) and within-class climate gain.

M2 predicts the flux of a given wetland class at a given place and time; in a class-stratified
budget the map supplies the class areas, so the class enters as a stratum, not as a point label.
Question: do class-conditional rates transfer to held-out study-site blocks, and do gridded,
time-matched climate covariates add transferable skill *within* class?

Usage: e4_m2_rates.py <tag> <extra_csv_or_none> <colA,colB,...>   (extra columns joined on rec)
"""
import paths as _p  # repository layout (code/paths.py)
import sys, time
sys.path.insert(0, _p.CODE)
from core import *
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings("ignore")

t0 = time.time()
tag = sys.argv[1] if len(sys.argv) > 1 else "base"
extra = sys.argv[2] if len(sys.argv) > 2 else "none"
df = load()
if extra != "none":
    ex = pd.read_csv(extra)
    df = df.merge(ex, on="rec", how="left", suffixes=("", "_x"))
    assert len(df) == 510
y = df["y"].values
blk = df["block"].values
cls = df["Class"].astype(str).str.strip().values
N = len(df)
CLS, levels = onehot(df["Class"])
Zsets = {}
for spec in (sys.argv[3].split(";") if len(sys.argv) > 3 else ["wc_maat", "AveGridTemp", "wc_maat,wc_map", "AveGridTemp,wc_map"]):
    cols = spec.split(",")
    Zsets[spec] = df[cols].values.astype(float)


def cm_fit(tr):
    g = y[tr].mean()
    m = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
    return lambda idx: np.array([m.get(c, g) for c in cls[idx]])


def fp_classmean(tr, te):
    return cm_fit(tr)(te)


def make_fp_resid(Z, alpha_grid=np.logspace(-2, 3, 11)):
    """class mean + ridge on within-class residuals using Z (imputer/scaler/penalty in-fold)"""
    def fp(tr, te):
        f = cm_fit(tr)
        r = y[tr] - f(tr)
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=alpha_grid))
        m.fit(Z[tr], r)
        return f(te) + m.predict(Z[te])
    return fp


def make_fp_lin(Z, interact=False):
    """ridge on [class dummies, Z (, class x Z)] with in-fold imputation/scaling"""
    def fp(tr, te):
        imp = SimpleImputer(strategy="median").fit(Z[tr])
        sc = StandardScaler().fit(imp.transform(Z[tr]))
        Zs = sc.transform(imp.transform(Z))
        X = np.column_stack([CLS, Zs] + ([CLS[:, [j]] * Zs for j in range(CLS.shape[1])] if interact else []))
        m = RidgeCV(alphas=np.logspace(-2, 3, 11)).fit(X[tr], y[tr])
        return m.predict(X[te])
    return fp


def make_fp_mixed(Z):
    """linear mixed model, class + Z fixed, random intercept per block; predict fixed part"""
    def fp(tr, te):
        imp = SimpleImputer(strategy="median").fit(Z[tr])
        Zi = imp.transform(Z)
        d = pd.DataFrame({"y": y, "c": cls, "g": blk})
        zc = []
        for j in range(Zi.shape[1]):
            mu, sd = Zi[tr, j].mean(), Zi[tr, j].std() or 1.0
            d[f"z{j}"] = (Zi[:, j] - mu) / sd
            zc.append(f"z{j}")
        form = "y ~ C(c) + " + " + ".join(zc)
        try:
            import patsy
            from statsmodels.regression.mixed_linear_model import MixedLM
            rhs = form.split("~", 1)[1]
            dm = patsy.dmatrix(rhs, d.iloc[tr], return_type="dataframe")
            fit = MixedLM(y[tr], dm, groups=blk[tr]).fit(reml=True, method="bfgs")
            di = dm.design_info
            dte = d.iloc[te].copy()
            known = set(d.iloc[tr]["c"])
            gm = y[tr].mean()
            ok = dte["c"].isin(known).values
            pr = np.full(len(te), gm)
            if ok.any():
                Xn = np.asarray(patsy.build_design_matrices([di], dte[ok])[0])
                pr[ok] = Xn @ np.asarray(fit.fe_params)
            return pr
        except Exception as e:
            MIXED_FAIL.append(repr(e)[:120])
            g = y[tr].mean(); mu = pd.Series(y[tr]).groupby(cls[tr]).mean().to_dict()
            return np.array([mu.get(c, g) for c in cls[te]])  # documented fallback: class mean
    return fp


def make_fp_hgb_mono(Z, mono_first=1):
    def fp(tr, te):
        X = np.column_stack([CLS, Z])
        cst = [0] * CLS.shape[1] + [mono_first] + [0] * (Z.shape[1] - 1)
        m = hgb(max_iter=200, max_depth=3, min_samples_leaf=20, monotonic_cst=cst)
        m.fit(X[tr], y[tr])
        return m.predict(X[te])
    return fp


geo = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
DES = {"leave_block": groups_to_folds(blk), "leave_geocluster10": purged_folds(geo, blk),
       "leave_country": purged_folds(df["Country"].values, blk)}
UNIT = {"leave_block": blk, "leave_geocluster10": geo, "leave_country": df["Country"].values}
MIXED_FAIL = []
out = {"tag": tag, "Z": list(Zsets), "designs": {}}
for dn, folds in DES.items():
    base = oof_fn(fp_classmean, folds, N)
    row = {"classmean": round(nse(y, base), 3)}
    P = {"classmean": base}
    for zn, Z in Zsets.items():
        for an, fp in [("resid_ridge", make_fp_resid(Z)), ("lin_ridge", make_fp_lin(Z)),
                       ("lin_ridge_interact", make_fp_lin(Z, True)), ("mixed_block", make_fp_mixed(Z)),
                       ("hgb_mono", make_fp_hgb_mono(Z))]:
            p = oof_fn(fp, folds, N)
            key = f"{an}[{zn}]"
            P[key] = p
            assert np.all(np.isfinite(p)), key
            d_ci, p_le0 = paired_diff_ci(y, base, p, UNIT[dn], B=2000)
            row[key] = {"nse": round(nse(y, p), 3), "d_vs_cm": round(nse(y, p) - nse(y, base), 3),
                        "d_ci": [round(v, 3) for v in d_ci], "p_le0": round(p_le0, 4),
                        "site_nse": round(group_mean_nse(y, p, df["SiteID"].values)[0], 3)}
            print(dn, key, row[key], flush=True)
    out["designs"][dn] = row
    if dn == "leave_block":
        save_oof(P, f"e4_{tag}_lobo.csv", df)

# temperature coefficient stability (full-data mixed model, standardized and per degree)
for zn, Z in Zsets.items():
    d = pd.DataFrame({"y": y, "c": cls, "g": blk})
    Zi = SimpleImputer(strategy="median").fit_transform(Z)
    for j in range(Zi.shape[1]):
        d[f"z{j}"] = Zi[:, j]
    form = "y ~ C(c) + " + " + ".join(f"z{j}" for j in range(Zi.shape[1]))
    fit = smf.mixedlm(form, d, groups=d["g"]).fit(reml=True, method="bfgs")
    out.setdefault("mixed_full", {})[zn] = {k: [float(fit.params[k]), float(fit.bse[k])] for k in fit.params.index if k.startswith("z")}
    print("mixed full", zn, out["mixed_full"][zn], flush=True)
out["mixed_model_failures"] = len(MIXED_FAIL)
save_json(out, f"e4_{tag}.json")
print("E4_DONE %.0fs" % (time.time() - t0))
