#!/usr/bin/env python3
"""E12: analyses requested in the internal review round.

a) geographic-cluster and country designs with shared blocks purged from training
b) per-class level transfer on the linear scale (held-out vs training arithmetic class means)
c) class-mode skill on wetland records only; unclassified records excluded
d) variance decomposition: between class, between site within class, within site
e) regional budget transfer: sum_c A_c mu_c with BAWLD class areas around each geographic cluster,
   in-cluster rates vs rates from outside the cluster (shared blocks purged)
f) sampling-window covariates (number of sampled months, shoulder months) added to class rates
g) oracle maps: majority class and class proportions per coordinate; coordinate-constant ceiling
h) asinh target sensitivity
i) environmental transfer with an independent permafrost map (Obu et al. 2019)
j) within-class temperature range and minimum detectable slope
k) eddy-covariance test at site level
"""
import paths as _p  # repository layout (code/paths.py)
import sys, struct, collections
sys.path.insert(0, _p.CODE)
from core import *
from features import merged
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings("ignore")

df = load()
M = merged(df)
y = df["y"].values
raw = df["CH4Av"].values.astype(float)
blk = df["block"].values
site = df["SiteID"].values
cls = df["Class"].astype(str).str.strip().values
cid = df["coord_id"].values
N = len(df)
T = legacy_tiers(df)
WET = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
out = {}


def cm_pred(lab, tr, te, tgt=y):
    g = tgt[tr].mean()
    m = pd.Series(tgt[tr]).groupby(lab[tr]).mean().to_dict()
    return np.array([m.get(c, g) for c in lab[te]])


def purge(groups):
    """hold out one group; remove from training every record whose block also occurs in the test group"""
    f = []
    for u in pd.unique(groups):
        te = np.where(groups == u)[0]
        tr = np.where((groups != u) & ~np.isin(blk, np.unique(blk[te])))[0]
        f.append((tr, te))
    return f


geo = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
ctry = df["Country"].values
DES = {"leave_block": groups_to_folds(blk), "geo_purged": purge(geo), "country_purged": purge(ctry)}
out["purge_counts"] = {"geo_records_with_shared_block": int(sum(np.isin(blk[te], blk[np.setdiff1d(np.arange(N), te)]).sum()
                                                                for _, te in groups_to_folds(geo))),
                       "country_records_with_shared_block": int(sum(np.isin(blk[te], blk[np.setdiff1d(np.arange(N), te)]).sum()
                                                                    for _, te in groups_to_folds(ctry)))}

# ---------------------------------------------------------------- a) purged designs
a = {}
for dn, f in DES.items():
    row = {"train_frac": float(np.mean([len(tr) / N for tr, _ in f]))}
    pcm = oof_fn(lambda tr, te: cm_pred(cls, tr, te), f, N)
    pcr = oof_fn(lambda tr, te: np.log10(np.clip(cm_pred(cls, tr, te, raw), -9.99, None) + 10), f, N)
    row["CM"] = nse(y, pcm); row["CM_raw"] = nse(y, pcr)
    row["T3_hgb"] = nse(y, oof(T["T3"], y, f)); row["T3_ridge"] = nse(y, oof(T["T3"], y, f, make=ridge_pipe))
    row["T4_hgb"] = nse(y, oof(T["T4"], y, f))
    row["T3_gridge"] = nse(y, oof_gridge(T["T3"], y, f, blk))
    row["T4_gridge"] = nse(y, oof_gridge(T["T4"], y, f, blk))
    if dn != "leave_block":
        gl_ = geo if dn == "geo_purged" else ctry
        reg = {}
        for u in pd.unique(gl_):
            mm = gl_ == u
            reg[str(u)] = {"n": int(mm.sum()), "nse": float(nse(y[mm], pcm[mm])) if mm.sum() > 5 else None,
                           "bias_log10": float(np.mean(pcm[mm] - y[mm]))}
        row["per_unit"] = reg
    row["null"] = nse(y, oof_fn(lambda tr, te: np.full(len(te), y[tr].mean()), f, N))
    gl = blk if dn == "leave_block" else (geo if dn == "geo_purged" else ctry)
    row["CM_ci"] = nse_ci(y, pcm, gl, B=2000)
    row["CM_equal_site"] = group_mean_nse(y, pcm, site)[0]
    a[dn] = row
    print("a", dn, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
out["purged_designs"] = a

# ---------------------------------------------------------------- b) per-class level transfer (linear scale)
b = {}
for dn, f in DES.items():
    rows = []
    for tr, te in f:
        for c in set(cls[te]) - {"-"}:
            mte = te[cls[te] == c]
            mtr = tr[cls[tr] == c]
            if len(mte) < 3 or len(mtr) < 5:
                continue
            ho, trm = raw[mte].mean(), raw[mtr].mean()
            rows.append(dict(cls=c, n_test=len(mte), unit=str(blk[mte][0]) if dn == "leave_block" else str((geo if dn == "geo_purged" else ctry)[mte][0]),
                             held_out=ho, train=trm, ratio=(ho / trm) if (ho > 0 and trm > 0) else np.nan, diff=ho - trm))
    R = pd.DataFrame(rows)
    R.to_csv(RES + f"/e12_class_level_{dn}.csv", index=False)
    per = {}
    for c, g in R.groupby("cls"):
        lr = np.log10(g["ratio"].dropna())
        per[c] = {"units": len(g), "records": int(g["n_test"].sum()),
                  "median_log10_ratio": float(np.median(lr)) if len(lr) else None,
                  "median_abs_log10_ratio": float(np.median(np.abs(lr))) if len(lr) else None,
                  "share_within_factor2": float(np.mean(np.abs(lr) <= np.log10(2))) if len(lr) else None,
                  "median_abs_diff": float(np.median(np.abs(g["diff"])))}
    lr = np.log10(R["ratio"].dropna())
    w = R["ratio"].notna() & R["cls"].isin(WET)
    b[dn] = {"per_class": per, "all_units": len(R), "wetland_median_abs_log10_ratio": float(np.median(np.abs(np.log10(R.loc[w, "ratio"])))),
             "wetland_share_within_factor2": float(np.mean(np.abs(np.log10(R.loc[w, "ratio"])) <= np.log10(2))),
             "wetland_median_log10_ratio": float(np.median(np.log10(R.loc[w, "ratio"]))), "wetland_units": int(w.sum())}
    print("b", dn, json.dumps(b[dn]), flush=True)
out["class_level_transfer"] = b

# ---------------------------------------------------------------- c) wetland-only and classified-only skill
c_ = {}
wet = np.isin(cls, WET)
known = cls != "-"
for dn, f in DES.items():
    pcm = oof_fn(lambda tr, te: cm_pred(cls, tr, te), f, N)
    c_[dn] = {"classified_only": nse(y[known], pcm[known]), "wetland_only": nse(y[wet], pcm[wet]),
              "n_wetland": int(wet.sum()), "n_classified": int(known.sum())}
print("c", c_, flush=True)
out["subset_skill"] = c_

# ---------------------------------------------------------------- d) variance decomposition (log scale, classified records)
k = known
yy, cc, ss = y[k], cls[k], site[k]
tot = ((yy - yy.mean()) ** 2).sum()
cmean = pd.Series(yy).groupby(cc).transform("mean").values
csmean = pd.Series(yy).groupby([cc, ss]).transform("mean").values
out["variance_decomposition"] = {"between_class": float(((cmean - yy.mean()) ** 2).sum() / tot),
                                 "between_site_within_class": float(((csmean - cmean) ** 2).sum() / tot),
                                 "within_site_class": float(((yy - csmean) ** 2).sum() / tot)}
print("d", out["variance_decomposition"], flush=True)

# ---------------------------------------------------------------- e) regional budget transfer with BAWLD class areas
B = _p.SRC + "/data/bawld_lc/BAWLD_V1.dbf"
f_ = open(B, "rb"); hdr = f_.read(32); nrec, hlen, rlen = struct.unpack("<I H H", hdr[4:12])
flds = []
for _ in range((hlen - 33) // 32):
    d_ = f_.read(32)
    if d_[0:1] in (b"\r", b""): break
    flds.append((d_[0:11].split(b"\x00")[0].decode("latin1"), d_[16]))
f_.seek(hlen); cells = []
for _ in range(nrec):
    rr = f_.read(rlen)
    if len(rr) < rlen: break
    o = 1; v = {}
    for nm, ln in flds:
        v[nm] = rr[o:o + ln].decode("latin1").strip(); o += ln
    cells.append(v)
MAPC = {"Bog": "BOG", "Fen": "FEN", "Marshes": "MAR", "PermBog": "PEB", "PermWet": "WTU", "UpTundra": "TUN", "Boreal": "BOR"}
clat = np.array([float(v["Lat"]) for v in cells]); clon = np.array([float(v["Long"]) for v in cells])
area = (111.32 * 0.5) * (111.32 * 0.5 * np.cos(np.radians(clat)))  # km2 per 0.5 deg cell
frac = {c: np.array([float(v[m]) if v[m] not in ("", "-") else 0.0 for v in cells]) / 100.0 for c, m in MAPC.items()}
e = []
RAD = 250.0
for gcl in sorted(set(geo)):
    te = np.where(geo == gcl)[0]
    tr = np.where((geo != gcl) & ~np.isin(blk, np.unique(blk[te])))[0]
    D = gc_km(df["lat"].values[te], df["lon"].values[te], clat, clon).min(0)
    sel = D <= RAD
    A = {c: float((frac[c][sel] * area[sel]).sum()) for c in MAPC}
    present = [c for c in MAPC if (cls[te] == c).sum() >= 2 and (cls[tr] == c).sum() >= 5 and A[c] > 0]
    if not present:
        continue
    mu_in = {c: raw[te][cls[te] == c].mean() for c in present}
    mu_out = {c: raw[tr][cls[tr] == c].mean() for c in present}
    gl_out = raw[tr][np.isin(cls[tr], present)].mean()
    F_in = sum(A[c] * mu_in[c] for c in present); F_out = sum(A[c] * mu_out[c] for c in present)
    F_null = sum(A[c] for c in present) * gl_out
    e.append(dict(cluster=int(gcl), n_records=len(te), classes=";".join(present), area_km2=sum(A[c] for c in present),
                  F_in=F_in, F_out=F_out, F_null=F_null, ratio_out=F_out / F_in if F_in > 0 else np.nan,
                  ratio_null=F_null / F_in if F_in > 0 else np.nan))
E = pd.DataFrame(e)
E.to_csv(RES + "/e12_budget_transfer.csv", index=False)
lo, ln_ = np.log10(E["ratio_out"].dropna()), np.log10(E["ratio_null"].dropna())
out["budget_transfer"] = {"radius_km": RAD, "clusters": len(E), "median_abs_log10_ratio_class_rates": float(np.median(np.abs(lo))),
                          "median_abs_log10_ratio_single_rate": float(np.median(np.abs(ln_))),
                          "share_within_factor2_class_rates": float(np.mean(np.abs(lo) <= np.log10(2))),
                          "share_within_factor2_single_rate": float(np.mean(np.abs(ln_) <= np.log10(2))),
                          "median_log10_ratio_class_rates": float(np.median(lo)), "ratios_class": E["ratio_out"].round(3).tolist(),
                          "ratios_single": E["ratio_null"].round(3).tolist()}
print("e", out["budget_transfer"], flush=True)

# ---------------------------------------------------------------- f) sampling window covariates
nmon = df["months"].astype(str).str.count(";").values + 1.0
mons = df["months"].astype(str).str.split(";")
shoulder = np.array([any(m in ("4", "5", "9", "10") for m in ms) for ms in mons]).astype(float)
Zs = {"n_months": nmon[:, None], "shoulder": shoulder[:, None], "n_months+shoulder": np.column_stack([nmon, shoulder])}
fw = {}
for zn, Z in Zs.items():
    for dn, f in DES.items():
        def fp(tr, te, Z=Z):
            base_tr, base_te = cm_pred(cls, tr, tr), cm_pred(cls, tr, te)
            mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11))).fit(Z[tr], y[tr] - base_tr)
            return base_te + mdl.predict(Z[te])
        p = oof_fn(fp, f, N)
        base = oof_fn(lambda tr, te: cm_pred(cls, tr, te), f, N)
        d, ple = paired_diff_ci(y, base, p, blk, B=2000)
        fw[f"{zn}|{dn}"] = {"delta": nse(y, p) - nse(y, base), "ci": d}
print("f", fw, flush=True)
out["sampling_window"] = fw

# ---------------------------------------------------------------- g) oracle maps
og = {}
lobo = groups_to_folds(blk)
for sn, mp in {"7class": None, "2group": {c: ("upland" if c in ("UpTundra", "Boreal") else "wet") for c in set(cls) if c != "-"}}.items():
    lab = cls if mp is None else np.array([mp.get(c, "-") for c in cls])
    props = {kk: collections.Counter(lab[(cid == kk) & (lab != "-")]) for kk in set(cid)}

    def fp_prop(tr, te, lab=lab):
        g = y[tr].mean(); mu = pd.Series(y[tr]).groupby(lab[tr]).mean().to_dict()
        outp = []
        for i in te:
            cnt = props[cid[i]]
            tot_ = sum(cnt.values())
            outp.append(sum(n_ * mu.get(c, g) for c, n_ in cnt.items()) / tot_ if tot_ else g)
        return np.array(outp)
    p = oof_fn(fp_prop, lobo, N)
    og[sn] = {"proportion_oracle_nse": nse(y, p), "proportion_oracle_ci": nse_ci(y, p, blk, B=2000),
              "proportion_oracle_coordinate_mean_nse": group_mean_nse(y, p, cid)[0]}
og["coordinate_constant_ceiling_in_sample"] = 1 - sum(((y[cid == u] - y[cid == u].mean()) ** 2).sum() for u in set(cid)) / ((y - y.mean()) ** 2).sum()
print("g", og, flush=True)
out["oracle"] = og

# ---------------------------------------------------------------- h) asinh target
h = {}
for cdiv in (10.0, 30.0):
    ya = np.arcsinh(raw / cdiv)
    pcm = oof_fn(lambda tr, te: cm_pred(cls, tr, te, ya), lobo, N)
    h[f"asinh_{int(cdiv)}"] = {"CM": nse(ya, pcm), "T3_hgb": nse(ya, oof(T["T3"], ya, lobo)),
                               "T3_ridge": nse(ya, oof(T["T3"], ya, lobo, make=ridge_pipe)),
                               "null": nse(ya, oof_fn(lambda tr, te: np.full(len(te), ya[tr].mean()), lobo, N))}
print("h", h, flush=True)
out["asinh"] = h

# ---------------------------------------------------------------- i) environmental transfer with Obu permafrost zonation
zone = M["pf_zone"].fillna("none").astype(str).values
pf_obu = np.where(zone == "Cont", "continuous", "not_continuous")
env = {"crosstab_compiler_vs_obu": pd.crosstab(df["PfReg"], zone).to_dict()}
for a_, b_ in [("continuous", "not_continuous"), ("not_continuous", "continuous")]:
    te = np.where(pf_obu == b_)[0]
    tr = np.where((pf_obu == a_) & ~np.isin(blk, np.unique(blk[te])))[0]
    mt = pd.Series(y[tr]).groupby(cls[tr]).mean(); ms = pd.Series(y[te]).groupby(cls[te]).mean()
    ntr = pd.Series(cls[tr]).value_counts().to_dict(); nte = pd.Series(cls[te]).value_counts().to_dict()
    env[f"obu:{a_}->{b_}"] = {"n_train": len(tr), "n_test": len(te), "CM": nse(y[te], cm_pred(cls, tr, te)),
                              "T3_ridge": nse(y[te], ridge_pipe().fit(T["T3"][tr], y[tr]).predict(T["T3"][te])),
                              "null": nse(y[te], np.full(len(te), y[tr].mean())),
                              "class_shift": {c: [round(float(ms[c] - mt[c]), 3), int(ntr.get(c, 0)), int(nte.get(c, 0))] for c in mt.index if c in ms.index and c != "-"}}
    print("i", a_, b_, env[f"obu:{a_}->{b_}"], flush=True)
# compiler flag, with the three southern-Finland sites flagged C removed
bad = np.isin(site, ["Siikaneva", "Southern", "SouthernFin"])
pfc = np.where(df["PfReg"].values == "C", "continuous", "not_continuous")
te = np.where((pfc == "not_continuous") & ~bad)[0]
tr = np.where((pfc == "continuous") & ~bad & ~np.isin(blk, np.unique(blk[te])))[0]
env["compiler_flag_without_southern_finland:continuous->not_continuous"] = {"n_train": len(tr), "n_test": len(te),
                                                                           "CM": nse(y[te], cm_pred(cls, tr, te))}
print("i compiler w/o S Finland", env["compiler_flag_without_southern_finland:continuous->not_continuous"], flush=True)
out["environment_obu"] = env

# ---------------------------------------------------------------- j) within-class temperature range and detectable slope
tcol = "tc_tmean_samp" if "tc_tmean_samp" in M.columns else "wc_maat"
tt = M[tcol].values.astype(float)
rng_ = {c: [float(np.nanpercentile(tt[cls == c], 5)), float(np.nanpercentile(tt[cls == c], 95)), int((cls == c).sum())] for c in WET + ["UpTundra", "Boreal"]}
dd = pd.DataFrame({"y": y, "c": cls, "g": blk, "t": tt}).dropna()
dd = dd[dd["c"] != "-"]
fit = smf.mixedlm("y ~ C(c) + t", dd, groups=dd["g"]).fit(reml=True, method="bfgs")
slope, se = float(fit.params["t"]), float(fit.bse["t"])
mds = 2.8 * se  # 80 % power, two-sided 5 % test
out["temperature_power"] = {"variable": tcol, "within_class_5_95_range": rng_, "slope": slope, "se": se,
                            "min_detectable_slope_log10_per_C": mds,
                            "note": "slope on log10(F+10); at F=50 mg m-2 d-1 a slope s corresponds to d ln F / dT = s*ln(10)*(F+10)/F"}
print("j", out["temperature_power"], flush=True)

# ---------------------------------------------------------------- k) eddy covariance, site level
ec = pd.read_csv(RES + "/e6_ec_predictions.csv")
S = ec.groupby("SiteID")[["y", "M2_classmean_log", "M1_ridge", "M1_hgb", "null"]].mean()
out["ec_site_level"] = {"n_sites": len(S), **{k_: float(spearmanr(S["y"], S[k_]).correlation) for k_ in ["M2_classmean_log", "M1_ridge", "M1_hgb"]}}
print("k", out["ec_site_level"], flush=True)

save_json(out, "e12_revision.json")
print("E12_DONE")
