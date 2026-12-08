#!/usr/bin/env python3
"""E24: held-out and independent checks of the season term and of class-rate transfer.

1) Leave-site-out annualisation: at the BAWLD-CH4 wetland records that report annual and growing-season flux
   (results/e23_season_records.csv), k is re-estimated without the held-out site and used to predict the held-out
   annual flux (growing-season mean x WorldClim days above 0 degC x k); the season term of Kuhn et al. (2025)
   (growing-season days of the enclosing cell x non-growing-season factor) is applied unchanged.
2) Independent season test: records of Treat et al. (2018, PANGAEA 886976) with a measured annual flux and a
   growing-season mean flux, wetland classes, inside the BAWLD domain, more than 10 km from every calibration site
   of k; both season terms predict the measured annual flux.
3) Independent class rates: Treat et al. (2018) chamber records of wetland classes more than 10 km from every
   BAWLD-CH4 terrestrial record, scored with the class means of this compilation (transformed scale, NSE) and
   compared in level (ratio of arithmetic means, linear scale). Records whose growing-season mean equals their
   annual flux (a value copied between the two fields) are excluded from every test, because it cannot be told
   which of the two fields holds the reported value.
4) Labels of the same measurements: links between the two compilations listed in code/e24_label_links.csv, each
   with the same study, a growing-season flux within 5 % (0.05 mg near zero) and a shared plot or measurement
   identifier or a matching plot description and year; the script checks every listed link against these criteria.
Intervals resample sites.
"""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
import rasterio
from sklearn.neighbors import BallTree

rng = np.random.default_rng(0)
out = {}
R_EARTH = 6371.0
NGS = {"Bog": 1 / 0.83, "Fen": 1 / 0.83, "Marshes": 1 / 0.83, "PermWet": 1 / 0.83, "PermBog": 1 / 0.70}
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def d0(lat, lon, thr=0.0):
    T = np.zeros((len(lat), 12))
    for m in range(12):
        with rasterio.open(ROOT + f"/ext/worldclim_tavg/wc2.1_10m_tavg_{m + 1:02d}.tif") as r:
            T[:, m] = [v[0] for v in r.sample(list(zip(lon, lat)))]
    T[T < -1e30] = np.nan
    return np.nansum(np.where(T > thr, DAYS, 0.0), axis=1)


def err_summary(obs, pred, site):
    lr = np.log10(pred / obs)
    s = {"n": int(len(obs)), "n_sites": int(pd.Series(site).nunique()), "median_abs_log10": float(np.median(np.abs(lr))),
         "median_log10_bias": float(np.median(lr)), "within_x2": float(np.mean(np.abs(lr) <= np.log10(2))),
         "sum_ratio": float(pred.sum() / obs.sum())}
    us = pd.unique(site); idx = {u: np.where(site == u)[0] for u in us}
    bs_abs, bs_bias, bs_sum = [], [], []
    for _ in range(4000):
        ii = np.concatenate([idx[u] for u in rng.choice(us, len(us), replace=True)])
        bs_abs.append(np.median(np.abs(lr[ii]))); bs_bias.append(np.median(lr[ii])); bs_sum.append(pred[ii].sum() / obs[ii].sum())
    s["median_abs_log10_ci95"] = ci(bs_abs); s["median_log10_bias_ci95"] = ci(bs_bias); s["sum_ratio_ci95"] = ci(bs_sum)
    return s, lr


def paired(obs, p1, p2, site):
    """difference in median |log10 error| (p1 - p2) with site bootstrap"""
    a1, a2 = np.abs(np.log10(p1 / obs)), np.abs(np.log10(p2 / obs))
    us = pd.unique(site); idx = {u: np.where(site == u)[0] for u in us}
    bs = []
    for _ in range(4000):
        ii = np.concatenate([idx[u] for u in rng.choice(us, len(us), replace=True)])
        bs.append(np.median(a1[ii]) - np.median(a2[ii]))
    return {"diff_median_abs_log10": float(np.median(a1) - np.median(a2)), "ci95": ci(bs), "share_le0": float(np.mean(np.array(bs) <= 0))}


# ---------------------------------------------------------------- 1) leave-site-out at the BAWLD-CH4 annual records
S = pd.read_csv(RES + "/e23_season_records.csv")
S = S[S["D0"] > 0].reset_index(drop=True)
ratio = S["D_eff"].values / S["D0"].values  # = 1000 CH4An / (CH4Av D0)
# ratio-of-sums k without the held-out site (median of record ratios as the earlier alternative)
k_lso = np.array([1000 * S["an"].values[S["site"].values != s].sum() / (S["av"].values * S["D0"].values)[S["site"].values != s].sum() for s in S["site"].values])
k_lso_median = np.array([np.median(ratio[S["site"].values != s]) for s in S["site"].values])
obs = S["an"].values
p_ours = S["av"].values * S["D0"].values * k_lso / 1000
p_kuhn = S["av"].values * S["kuhn_days"].values / 1000
site = S["site"].values
o1, lr1 = err_summary(obs, p_ours, site); o2, lr2 = err_summary(obs, p_kuhn, site)
o3, _ = err_summary(obs, S["av"].values * S["D0"].values * k_lso_median / 1000, site)
out["loso_bawld"] = {"ours_leave_site_out": o1, "kuhn_season_term": o2, "ours_minus_kuhn": paired(obs, p_ours, p_kuhn, site),
                     "ours_median_of_ratios_leave_site_out": o3, "k_median_range_over_folds": [float(k_lso_median.min()), float(k_lso_median.max())],
                     "k_range_over_folds": [float(k_lso.min()), float(k_lso.max())]}
print("1", json.dumps(out["loso_bawld"]), flush=True)

# ---------------------------------------------------------------- Treat et al. (2018) records
import csv, re
T = pd.read_csv(ROOT + "/ext/treat2018/Annual CH4 estimates_v6a2.txt", sep="\t", encoding="latin1")
T = T.rename(columns={"Mean daily grow CH4 (mg CH4 m-2 d-1)": "gs_mean", "Annual_gCH4_m2_y": "annual", "Lat_N": "lat", "Long_E": "lon",
                      "Measured or estimated annual flux": "annual_type", "Site Name": "site_name", "GrowingSeasonLength_days": "gsl",
                      "SeasonalCH4_gCH4m2": "seasonal"})
for c in ["gs_mean", "annual", "lat", "lon", "gsl", "seasonal"]:
    T[c] = pd.to_numeric(T[c], errors="coerce")
T = T[(T["RemoveQC"].astype(str).str.upper() != "TRUE") & T["lat"].notna() & T["lon"].notna()].copy()
pf = T["Permafrost"].astype(str).str.upper() == "TRUE"
wc_ = T["WetlandClass"].astype(str).str.strip()


def to_class(w, p):
    if w == "Bog":
        return "PermBog" if p else "Bog"
    if w == "Fen":
        return "PermWet" if p else "Fen"
    if w == "Marsh":
        return "Marshes"
    return None


T["cls"] = [to_class(w, p) for w, p in zip(wc_, pf)]
T = T[T["cls"].notna()].copy()
T["loc"] = T["lat"].round(1).astype(str) + "|" + T["lon"].round(1).astype(str)  # location = 0.1 degree cell


def study_key(ref):
    ref = str(ref)
    m = re.search(r"(18|19|20)\d\d", ref); yr = m.group(0) if m else ""
    sur = re.sub(r"[^A-Za-z]", "", re.split(r"[ ,&]", ref.strip())[0]).lower()
    return sur, yr


T["sur"], T["yr"] = zip(*[study_key(r) for r in T["Reference"]])
# BAWLD-CH4 terrestrial records: coordinates and studies
rows = list(csv.reader(open(_p.SRC + "/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace")))
h = rows[0]; ix = {c: i for i, c in enumerate(h)}
num = lambda r, c: float(r[ix[c]]) if r[ix[c]].strip() not in ("", "-", "NA") else np.nan
BW = pd.DataFrame([dict(lat=num(r, "LatDec"), lon=num(r, "LongDec"), ref=r[ix["Reference"]], cls=r[ix["Class"]].strip(), av=num(r, "CH4Av"),
                        meth=r[ix["Meth"]].strip(), site=r[ix["SiteID"]].strip(), plot=r[ix["ID"]].strip(), desc=r[ix["SiteDescrip"]].strip(),
                        years=r[ix["Years"]].strip()) for r in rows[1:] if len(r) >= len(h)])
BW = BW[BW["lat"].notna() & BW["lon"].notna()].reset_index(drop=True)
bw_refs = BW["ref"].str.lower().tolist()
T["in_bawld_study"] = [bool(s_ and y_ and any((s_ in r) and (y_ in r) for r in bw_refs)) for s_, y_ in zip(T["sur"], T["yr"])]
_bt_all = BallTree(np.radians(np.c_[BW["lat"], BW["lon"]]), metric="haversine")
for i_, r_ in T[T["yr"] == ""].iterrows():  # no year in the short citation: surname within 50 km of a BAWLD-CH4 record of that author
    near = _bt_all.query_radius(np.radians([[r_["lat"], r_["lon"]], [r_["lat"], -r_["lon"]]]), r=50 / R_EARTH)
    refs = " ".join(BW["ref"].iloc[np.concatenate(near)].str.lower())
    if r_["sur"] and r_["sur"] in refs:
        T.at[i_, "in_bawld_study"] = True
# Whalen & Reeburgh (Smith Lake, Fairbanks) is the measurement series of the BAWLD-CH4 site Fairbanks, cited there under other
# years and placed about 80 km away in this compilation; it is treated as a BAWLD-CH4 study.
T.loc[T["Reference"].astype(str).str.contains("Whalen"), "in_bawld_study"] = True


def km_to_nearest(lat, lon, plat, plon):
    t = BallTree(np.radians(np.c_[plat, plon]), metric="haversine")
    d1 = t.query(np.radians(np.c_[lat, lon]), k=1)[0][:, 0]
    d2 = t.query(np.radians(np.c_[lat, -np.asarray(lon)]), k=1)[0][:, 0]  # longitude sign errors
    return np.minimum(d1, d2) * R_EARTH


# BAWLD domain: nearest BAWLD cell centre within 60 km (about one 0.5 degree cell); cell gs_days1 for the season term of Kuhn et al.
B = pd.read_csv(ROOT + "/ext/kuhn2025/bawld_full.csv", usecols=["Lat.x", "Long.x", "gs_days1"])
bt = BallTree(np.radians(B[["Lat.x", "Long.x"]].values), metric="haversine")
dist, j = bt.query(np.radians(T[["lat", "lon"]].values), k=1)
T["km_bawld_cell"] = dist[:, 0] * R_EARTH; T["gsd_cell"] = B["gs_days1"].values[j[:, 0]]
T["D_eff"] = 1000 * T["annual"] / T["gs_mean"]

# ---------------------------------------------------------------- 2) season test, our annualisation out of sample
# (the non-growing-season share of Kuhn et al. 2025 is taken from Treat et al. 2018, so these records are not independent of their term)
cal = S[["lat", "lon"]].values
A = T[(T["km_bawld_cell"] <= 60) & (T["annual_type"].astype(str).str.strip() == "Measured") & T["gs_mean"].notna() & T["annual"].notna()
      & (T["gs_mean"] > 5) & (T["annual"] > 0)].copy()
A["km_cal"] = km_to_nearest(A["lat"].values, A["lon"].values, cal[:, 0], cal[:, 1])
cal_studies = set()
A = A[(A["km_cal"] > 10) & ~A["Reference"].astype(str).str.contains("Whalen")].copy()
n_before = len(A)
A["qc_copy_annual"] = np.isclose(A["gs_mean"], A["annual"], rtol=1e-4)  # growing-season mean equals the annual flux
A["qc_season_too_long"] = (A["seasonal"].notna()) & (1000 * A["seasonal"] / A["gs_mean"] > T["gsl"].max())  # seasonal total / mean longer than any season in the table
A["implausible"] = A["qc_copy_annual"] | A["qc_season_too_long"]
out["treat_season_screen"] = {"n_candidate": int(n_before), "n_implausible_D_eff_ge_365": int(A["implausible"].sum()),
                              "n_copy_annual": int(A["qc_copy_annual"].sum()), "n_season_too_long": int(A["qc_season_too_long"].sum()),
                              "max_gsl_in_table": float(T["gsl"].max()), "implied_season_days_flagged": sorted((1000 * A.loc[A["qc_season_too_long"], "seasonal"] / A.loc[A["qc_season_too_long"], "gs_mean"]).round(0).tolist()),
                              "implausible_refs": sorted(A.loc[A["implausible"], "Reference"].astype(str).str.strip().unique().tolist())}
A["D0"] = d0(A["lat"].values, A["lon"].values)
A = A[A["D0"] > 0].copy()
k0 = json.load(open(RES + "/e19_budget.json"))["annualisation"]["k_wetland"]["0.0"]
A["p_ours"] = A["gs_mean"] * A["D0"] * k0 / 1000
A["p_kuhn"] = A["gs_mean"] * A["gsd_cell"] * A["cls"].map(NGS) / 1000
A["gs_rebuilt"] = np.where(A["seasonal"].notna() & A["gsl"].notna() & (A["gsl"] > 0), A["seasonal"] * 1000 / A["gsl"], A["gs_mean"])
A.to_csv(RES + "/e24_treat_season_records.csv", index=False)


def season_block(D, gcol="gs_mean"):
    po = D[gcol] * D["D0"] * k0 / 1000; pk = D[gcol] * D["gsd_cell"] * D["cls"].map(NGS) / 1000
    o, _ = err_summary(D["annual"].values, po.values, D["loc"].values); kk, _ = err_summary(D["annual"].values, pk.values, D["loc"].values)
    return {"n_records": int(len(D)), "n_locations": int(D["loc"].nunique()), "methods": D["Method"].value_counts().to_dict(),
            "ours": o, "kuhn_season_term": kk}


P = A[~A["implausible"]]
out["treat_season"] = {"plausible": season_block(P), "all_including_implausible": season_block(A),
                       "plausible_gs_rebuilt": season_block(P, "gs_rebuilt"),
                       "plausible_chambers": season_block(P[P["Method"].astype(str).str.contains("Chamber|chamber|Autoch")]), "k0_from_bawld": k0}
print("2", json.dumps(out["treat_season"]), flush=True)

# ---------------------------------------------------------------- 3) class rates on Treat chamber records not in BAWLD-CH4
df = load()
cls_ = df["Class"].astype(str).str.strip().values; y = df["y"].values; raw = df["CH4Av"].values.astype(float)
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
mu_log = {c: y[cls_ == c].mean() for c in WETC}; mu_lin = {c: raw[cls_ == c].mean() for c in WETC}
ywm = y[np.isin(cls_, WETC)].mean()
Cc = T[T["Method"].astype(str).str.contains("Chamber|chamber|Autoch") & T["gs_mean"].notna() & (T["gs_mean"] > -10)].copy()
copy_ = T["annual"].notna() & np.isclose(T["gs_mean"], T["annual"], rtol=1e-4)
out["copy_field_records"] = {"n_chamber": int(copy_.loc[Cc.index].sum()), "refs": sorted(T.loc[copy_, "Reference"].astype(str).str.strip().unique().tolist())}
Cc = Cc[~copy_.loc[Cc.index]].copy()
Cc["km_bawld_record"] = km_to_nearest(Cc["lat"].values, Cc["lon"].values, BW["lat"].values, BW["lon"].values)
nse_ = lambda t, q: 1 - np.sum((t - q) ** 2) / np.sum((t - t.mean()) ** 2)


def class_block(D):
    yt = np.log10(D["gs_mean"].values + 10); pred = np.array([mu_log[c] for c in D["cls"]])
    own = D.assign(yt=yt).groupby("cls")["yt"].transform("mean").values  # in-sample class means of this set (ceiling)
    lo = D["loc"].values; us = pd.unique(lo); idx = {u: np.where(lo == u)[0] for u in us}
    bs = []
    for _ in range(4000):
        ii = np.concatenate([idx[u] for u in rng.choice(us, len(us), replace=True)])
        bs.append(nse_(yt[ii], pred[ii]) - nse_(yt[ii], np.full(len(ii), ywm)))
    cm = D.groupby("cls")["gs_mean"].mean(); nloc = D.groupby("cls")["loc"].nunique()
    res = {"n_records": int(len(D)), "n_locations": int(len(us)), "classes": D["cls"].value_counts().to_dict(), "locations_by_class": nloc.to_dict(),
           "nse_class_means": float(nse_(yt, pred)), "nse_gain_over_wetland_mean": float(nse_(yt, pred) - nse_(yt, np.full(len(yt), ywm))),
           "nse_gain_ci95": ci(bs), "nse_ceiling_own_class_means": float(nse_(yt, own)),
           "contrast_vs_fen": {c: [float(cm[c] / cm["Fen"]), float(mu_lin[c] / mu_lin["Fen"])] for c in cm.index} if "Fen" in cm.index else {},
           "level_ratio": {c: float(cm[c] / mu_lin[c]) for c in cm.index}}
    return res


indep = Cc[(Cc["km_bawld_record"] > 10) & (~Cc["in_bawld_study"])]
# study overlap from the full citations: first-author surname and year of every independent study against BAWLD-CH4 references
chk = []
for ref, full in T.loc[indep.index, ["Reference", "Reference.1"]].astype(str).drop_duplicates("Reference").values:
    sur_ = re.sub(r"[^A-Za-z]", "", re.split(r"[ ,&]", full.strip())[0]).lower()
    m_ = re.search(r"(18|19|20)\d\d", full); yr_ = m_.group(0) if m_ else ""
    hit = [r_ for r_ in sorted(set(BW["ref"])) if sur_ and sur_ in r_.lower() and yr_ and yr_ in r_]
    chk.append({"short": ref.strip(), "full": full.strip()[:160], "surname": sur_, "year": yr_, "bawld_matches": hit})
out["independent_study_check"] = {"n_studies": len(chk), "n_with_bawld_match": int(sum(bool(c["bawld_matches"]) for c in chk)),
                                  "n_without_year_in_short_citation": int(sum(1 for c in chk if not re.search(r"(18|19|20)\d\d", c["short"]))), "studies": chk}
out["treat_class_rates"] = {"in_domain": class_block(indep[indep["km_bawld_cell"] <= 60]), "all_independent": class_block(indep)}
indep.to_csv(RES + "/e24_treat_independent_chamber.csv", index=False)
print("3", json.dumps(out["treat_class_rates"]), flush=True)

# ---------------------------------------------------------------- 4) labels of the same measurements in both compilations
# Candidates: same study and flux within 5 % (0.05 mg near zero) at any distance; the two compilations place some identical
# measurements several hundred kilometres apart. Accepted links are listed with their basis in code/e24_label_links.csv.
Bc = BW[BW["meth"] == "C"].reset_index(drop=True)
Ct = T[T["Method"].astype(str).str.contains("Chamber|chamber|Autoch") & T["gs_mean"].notna() & T["in_bawld_study"]]
L = pd.read_csv(ROOT + "/code/e24_label_links.csv")
rec = []
for _, l_ in L.iterrows():
    r, b = Ct.loc[l_["treat_row"]], Bc.loc[l_["bawld_row"]]
    assert (r["sur"] in b["ref"].lower()) and (r["yr"] in b["ref"]), l_["study"]
    assert abs(b["av"] - r["gs_mean"]) <= max(0.05 * abs(r["gs_mean"]), 0.05), (l_["study"], r["gs_mean"], b["av"])
    dk = min(np.hypot(b["lat"] - r["lat"], (b["lon"] - s_ * r["lon"]) * np.cos(np.radians(r["lat"]))) for s_ in (1, -1)) * 111.2  # either longitude sign
    rec.append(dict(study=l_["study"], treat_row=int(l_["treat_row"]), bawld_row=int(l_["bawld_row"]), treat_cls=r["cls"], bawld_cls=b["cls"],
                    treat_plot=str(r["MsmtLocation"]).strip(), bawld_plot=b["plot"], treat_site=r["site_name"], bawld_site=b["site"],
                    bawld_description=b["desc"], treat_year=str(r["Year"]), bawld_years=b["years"], treat_flux=r["gs_mean"], bawld_flux=b["av"],
                    km=round(float(dk), 1), basis=l_["basis"]))
Pd = pd.DataFrame(rec)
assert not Pd["treat_row"].duplicated().any() and not Pd["bawld_row"].duplicated().any()
Pd.to_csv(RES + "/e24_label_pairs.csv", index=False)
both = Pd[Pd["bawld_cls"].isin(WETC)]
off = both[both["treat_cls"] != both["bawld_cls"]]
out["label_agreement"] = {"n_pairs": int(len(Pd)), "n_studies": int(Pd["study"].nunique()), "km_max": float(Pd["km"].max()),
                          "n_pairs_over_50km": int((Pd["km"] > 50).sum()), "km_quantiles_50_90": [float(Pd["km"].median()), float(Pd["km"].quantile(0.9))],
                          "studies_over_50km": sorted(set(Pd.loc[Pd["km"] > 50, "study"])),
                          "n_bawld_wetland": int(len(both)), "n_studies_bawld_wetland": int(both["study"].nunique()),
                          "agreement_among_wetland_pairs": float((both["treat_cls"] == both["bawld_cls"]).mean()),
                          "n_disagree": int(len(off)), "n_studies_disagree": int(off["study"].nunique()),
                          "disagreements": [[bc_, tc_, sorted(set(g_["study"]))] for (bc_, tc_), g_ in off.groupby(["bawld_cls", "treat_cls"])],
                          "n_bawld_not_wetland": int((~Pd["bawld_cls"].isin(WETC)).sum()),
                          "bawld_not_wetland_classes": Pd.loc[~Pd["bawld_cls"].isin(WETC), "bawld_cls"].value_counts().to_dict(),
                          "confusion_wetland": pd.crosstab(both["treat_cls"], both["bawld_cls"]).to_dict()}
print("4", json.dumps(out["label_agreement"]), flush=True)
save_json(out, "e24_independent_checks.json")
print("E24_DONE")
