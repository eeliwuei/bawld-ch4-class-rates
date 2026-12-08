#!/usr/bin/env python3
"""E37: out-of-sample test of the two season terms on monthly wetland CH4 fluxes of ABCFlux v2.

Data: ABCFlux v2 (Virkkala et al. 2026, ESSD 18:6357; ORNL DAAC doi:10.3334/ORNLDAAC/2448), terrestrial file;
monthly CH4 flux ch4_flux_total in g C m-2 month-1, -9999 = missing.
Unit of analysis: one tower or plot (site_reference) in one calendar year with all twelve monthly CH4 fluxes, BAWLD
wetland classes (Bog, Fen, Marsh, Wet Tundra, Permafrost Bog), snow-diffusion rows excluded. Rows carrying an
expert flag for a known problem (codes 1-4 of expert_flag_ch4, data guide Table 1) are removed before completeness is
checked, so a unit with a flagged month drops out. Eddy covariance is the main set; year-round chambers a secondary set.
For each unit: measured annual flux = sum of the twelve months; chamber-like growing-season mean daily flux from
(a) July-September, (b) months weighted by the monthly count of ABCFlux wetland chamber CH4 rows with CH4 data usage Tier1
(Tier2 rows are not used in any form: weights, units and results are Tier1 only), (c) May-September,
(d) months weighted by the sampled-month shares of the BAWLD-CH4 wetland chamber records (results/e31).
Our term: k(threshold) x mean x D; D = days in months with mean air temperature above 0-3 degC, from WorldClim 2.1 10'
at the site (as e19/e31) or from the site's own monthly air temperature in the same year; k = ratio of sums (e19).
Kuhn et al. (2025): mean x 30 x min(months above 1 degC, 6) x 1/0.83 (1/0.70 permafrost bogs); months from WorldClim,
from the site's air temperature, or gs_days1 of the nearest BAWLD cell of their input table (as e19/e24/e27).
Summed prediction / summed measurement, intervals from resampling site clusters (sites within 10 km joined);
decomposition into window bias (mean x D / flux of the months inside the season) and non-growing-season increment
(annual / flux of the months inside the season). Units within 10 km of a calibration site of k are excluded.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, csv, re, hashlib, datetime
sys.path.insert(0, _p.CODE)
from core import *
import rasterio
from sklearn.neighbors import BallTree
from scipy.sparse.csgraph import connected_components

SEED, NB = 37, 2000
MIN_CL_CI = 5  # site clusters needed before an interval is reported
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTHS = np.arange(1, 13)
C2CH4 = 16.04 / 12.01
R_EARTH = 6371.0
THR = [0.0, 1.0, 2.0, 3.0]
WET = ["Bog", "Fen", "Marsh", "Wet Tundra", "Permafrost Bog"]
PF_CLASSES = ["Wet Tundra", "Permafrost Bog"]
NGS = {c: (1 / 0.70 if c == "Permafrost Bog" else 1 / 0.83) for c in WET}
ABC = ROOT + "/ext/abcflux_v2/data/"
SHA_EXPECTED = {"Arctic_Boreal_CO2_Flux_V2_Terrestrial.csv": "5da8bc4a70268b6dc6ed6b1fa7dbba04c2eda5ab4ba81ff5a7cf09b7118641c1",
                "Arctic_Boreal_CO2_Flux_V2_Aquatic.csv": "c45408cf1b01f9441f8ca54846ee86612684e482071a23a2f0aa66c400e5e627"}
out = {"experiment": "E37: season terms on ABCFlux v2 monthly wetland CH4", "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "seed": SEED, "n_boot": NB, "min_clusters_for_interval": MIN_CL_CI,
       "bootstrap": "site clusters resampled with replacement; numpy default_rng(seed) re-created for every set x subset x group, "
                    "the same draws shared by all windows and variants of that set x subset x group (paired comparisons)"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


out["inputs"] = {}
for fn, s in SHA_EXPECTED.items():
    got = sha256(ABC + fn)
    assert got == s, (fn, got)
    out["inputs"][fn] = got

# ---------------------------------------------------------------- data, counts
d = pd.read_csv(ABC + "Arctic_Boreal_CO2_Flux_V2_Terrestrial.csv", low_memory=False)
assert d.shape == (19069, 93), d.shape
d = d.replace([-9999, -9999.0, "-9999"], np.nan)
for c in ["latitude", "longitude", "year", "month", "ch4_flux_total", "tair", "gap_fill_perc_ch4", "chamber_nr_measurement_days_ch4"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
v = d[d["ch4_flux_total"].notna()].copy()
wv = v[v["bawld_class"].isin(WET)]
g_ = wv.groupby(["flux_method", "site_name", "year"])["month"].nunique()
fs_ = g_[g_ == 12].reset_index()
out["counts_check"] = {"valid_rows": int(len(v)), "valid_sites": int(v["site_name"].nunique()),
                       "valid_by_method_rows_sites": {m: [int(len(x)), int(x["site_name"].nunique())] for m, x in v.groupby("flux_method")},
                       "wetland_full_years_by_site_name_rows_sites": {m: [int(len(x)), int(x["site_name"].nunique())] for m, x in fs_.groupby("flux_method")},
                       "stated_in_brief": {"valid_rows": 7522, "valid_sites": 173, "Chamber": [4814, 128], "EC": [2490, 57],
                                           "wetland_full_years": {"EC": [72, 21], "Chamber": [12, 4]}}}


def codes(s):
    return frozenset() if pd.isna(s) else frozenset(str(s).replace(" ", "").split(","))


def tier(s):
    if pd.isna(s):
        return "unspecified"
    m = re.search(r"CH4:\s*(Tier\s*\d)", str(s))
    t = (m.group(1) if m else str(s)).replace(" ", "")
    return t if t in ("Tier1", "Tier2") else "other"


v["fl"] = v["expert_flag_ch4"].map(codes)
v["flag_134"] = v["fl"].map(lambda c: bool(c & {"1", "3", "4"}))
v["flag_2"] = v["fl"].map(lambda c: "2" in c)
v["tier_ch4"] = v["data_usage"].map(tier)
out["valid_rows_flag_by_method"] = pd.crosstab(v["flux_method"], v["expert_flag_ch4"].fillna("NA").astype(str)).to_dict()
out["valid_rows_tier_by_method"] = pd.crosstab(v["flux_method"], v["tier_ch4"]).to_dict()

# ---------------------------------------------------------------- candidate units: site_reference x year with 12 months
c = v[v["bawld_class"].isin(WET) & (v["flux_method"] != "Snow diffusion")].copy()
assert not c.duplicated(["flux_method", "site_reference", "year", "month"]).any()
key = ["flux_method", "site_name", "site_reference", "year"]
c["nm"] = c.groupby(key)["month"].transform("nunique")
c = c[c["nm"] == 12].sort_values(key + ["month"])


def pf_norm(s):
    s = str(s).strip().lower()
    return "Yes" if s == "yes" else ("No" if s == "no" else "unknown")


rows = []
for k_, g in c.groupby(key, sort=True):
    assert g["latitude"].nunique() == 1 and g["longitude"].nunique() == 1 and g["bawld_class"].nunique() == 1, k_
    assert list(g["month"].astype(int)) == list(range(1, 13)), k_
    t = g["tier_ch4"]
    rows.append(dict(flux_method=k_[0], site_name=k_[1], site_reference=k_[2], year=int(k_[3]), lat=float(g["latitude"].iloc[0]),
                     lon=float(g["longitude"].iloc[0]), cls=g["bawld_class"].iloc[0], pf_reported=pf_norm(g["permafrost"].iloc[0]),
                     F=g["ch4_flux_total"].values.astype(float), TA=g["tair"].values.astype(float),
                     n_flag134=int(g["flag_134"].sum()), n_flag2=int(g["flag_2"].sum()), n_flag_na=int(g["expert_flag_ch4"].isna().sum()),
                     flag_codes="|".join(sorted(set(g["expert_flag_ch4"].fillna("NA").astype(str)))),
                     tier="Tier1" if (t == "Tier1").all() else ("Tier2" if (t == "Tier2").any() else "unspecified"),
                     n_gf90=int((g["gap_fill_perc_ch4"] >= 90).sum()), n_gf_na=int(g["gap_fill_perc_ch4"].isna().sum()),
                     n_tair=int(g["tair"].notna().sum()), source="|".join(sorted(set(g["extraction_source"].astype(str)))),
                     method_detail="|".join(sorted(set(g["flux_method_detail"].fillna("NA").astype(str))))))
U = pd.DataFrame(rows)
# ABCFlux v2 data usage: only units whose twelve CH4 months are all Tier1 are kept (Tier2 data may be used only after their
# producers have been consulted, which was not arranged); dropped units are counted by name only, no values are kept
_t1 = (U["tier"] == "Tier1").values
out["dropped_not_tier1"] = {"n_units": int((~_t1).sum()), "by_tier": U.loc[~_t1, "tier"].value_counts().to_dict(),
                            "units": U.loc[~_t1, ["flux_method", "site_reference", "year", "tier"]].values.tolist()}
U = U[_t1].reset_index(drop=True)
F = np.vstack(U.pop("F").values)       # g C m-2 month-1
TA = np.vstack(U.pop("TA").values)     # site air temperature, degC
N = len(U)
out["candidate_units"] = {"n": N, "by_method": U["flux_method"].value_counts().to_dict(),
                          "sites_by_method": U.groupby("flux_method")["site_name"].nunique().to_dict()}

# ---------------------------------------------------------------- calibration sites of k (e19 filter) and distances
rws = list(csv.reader(open(_p.SRC + "/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace")))
h = rws[0]; ix = {cc: i for i, cc in enumerate(h)}
num = lambda r, cc: float(r[ix[cc]]) if r[ix[cc]].strip() not in ("", "-", "NA") else np.nan
KR = pd.DataFrame([dict(lat=num(r, "LatDec"), lon=num(r, "LongDec"), av=num(r, "CH4Av"), an=num(r, "CH4An"), site=r[ix["SiteID"]].strip(),
                        cls=r[ix["Class"]].strip()) for r in rws[1:] if len(r) >= len(h) and r[ix["Meth"]].strip() == "C"])
KR = KR[np.isfinite(KR["an"]) & np.isfinite(KR["av"]) & (KR["av"] > 5) & (KR["an"] > 0)
        & KR["cls"].isin(["Bog", "Fen", "Marshes", "PermBog", "PermWet"])].reset_index(drop=True)
e19a = json.load(open(RES + "/e19_budget.json"))["annualisation"]
assert len(KR) == e19a["n_wetland_records"] and KR["site"].nunique() == e19a["n_wetland_sites"], (len(KR), KR["site"].nunique())
KS = KR.groupby(["site", "lat", "lon"]).size().reset_index(name="n_records")
out["k_calibration_sites"] = {"n_records": int(len(KR)), "n_sites": int(KR["site"].nunique()), "n_locations": int(len(KS)),
                              "locations": KS.round(4).values.tolist(),
                              "filter": "bawld_terrestrial.csv, Meth C, CH4An and CH4Av finite, CH4Av > 5, CH4An > 0, wetland class (e19 ann_all & wsel)"}


def km_nearest(lat, lon, plat, plon):
    """great-circle km to the nearest point, also trying a flipped longitude sign (as e24)"""
    t = BallTree(np.radians(np.c_[plat, plon]), metric="haversine")
    d1, j1 = t.query(np.radians(np.c_[lat, lon]), k=1)
    d2, j2 = t.query(np.radians(np.c_[lat, -np.asarray(lon)]), k=1)
    use2 = d2[:, 0] < d1[:, 0]
    return np.where(use2, d2[:, 0], d1[:, 0]) * R_EARTH, np.where(use2, j2[:, 0], j1[:, 0])


U["km_k_site_rule"], _ = km_nearest(U["lat"].values, U["lon"].values, KS["lat"].values, KS["lon"].values)  # 10 km rule (with flipped-longitude check)
dk_, jk = BallTree(np.radians(np.c_[KS["lat"], KS["lon"]]), metric="haversine").query(np.radians(U[["lat", "lon"]].values), k=1)
U["km_k_site"] = dk_[:, 0] * R_EARTH; U["nearest_k_site"] = KS["site"].values[jk[:, 0]]  # true nearest calibration site
kn = [s.lower() for s in KS["site"].unique()]
U["k_site_name_match"] = [";".join(s for s in kn if len(s) > 3 and (s in a.lower() or s in b.lower())) for a, b in zip(U["site_name"], U["site_reference"])]

# BAWLD domain and the gs_days1 of Kuhn et al. (2025): nearest cell centre (as e24/e27/e31)
B = pd.read_csv(ROOT + "/ext/kuhn2025/bawld_full.csv")
CDm = B[[f"CD_Tmp_m{i}" for i in range(12)]].values.astype(float)
bt = BallTree(np.radians(B[["Lat.x", "Long.x"]].values), metric="haversine")
dist, jc = bt.query(np.radians(U[["lat", "lon"]].values), k=1)
U["km_bawld_cell"] = dist[:, 0] * R_EARTH
U["gsd_cell"] = B["gs_days1"].values[jc[:, 0]].astype(float)
U["in_domain"] = U["km_bawld_cell"] <= 60
TC = CDm[jc[:, 0]]  # their monthly temperature of the nearest cell
pc1 = (CDm > 1).sum(1)
out["verification"] = {"kuhn_gs_days1": {
    "n_cells": int(len(B)), "share_Pos_Count1_equals_months_CD_Tmp_above_1C": float((pc1 == B["Pos_Count1"].values).mean()),
    "share_gs_days1_equals_30_x_min(Pos_Count1,6)": float((B["gs_days1"].values == 30 * np.minimum(B["Pos_Count1"].values, 6)).mean()),
    "share_gs_days1_equals_30_x_min(months_CD_Tmp_above_1C,6)": float((B["gs_days1"].values == 30 * np.minimum(pc1, 6)).mean()),
    "gs_days1_values": sorted(int(x) for x in B["gs_days1"].unique()),
    "warmest_CD_Tmp_month_index_mode": int(pd.Series(CDm.argmax(1)).mode().iloc[0]),
    "code": "Terrestrial_Methane_Emissions.R uses gs_vec = gs_days1 for growing-season emission; no non-growing-season factor in the public code"}}
e23 = json.load(open(RES + "/e23_kuhn_retransformation.json"))
out["verification"]["kuhn_ngs_factors"] = {
    "used": {"Permafrost Bog": 1 / 0.70, "other wetland classes": 1 / 0.83},
    "source": "Kuhn et al. (2025) SI sheet 'S1 -Wetlands emissions': header 'Non-growing season factor' 1.4285714 and 1.2048193; "
              "PermBog annual = growing season x 1.4286, other classes x 1.2048; sheet S4: non-growing-season share 0.17 'used as current model assumption'",
    "e23_reproduction_annual_from_their_coefs_Tg": e23["A_scaling"]["uncorrected"]["annual_total"],
    "e23_reproduction_growing_season_Tg": e23["A_scaling"]["uncorrected"]["gs_total"], "kuhn_SI_annual_Tg": 25.78, "kuhn_SI_growing_season_Tg": 21.26}

# site clusters: single linkage of site locations within 10 km
loc = U[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
Dm = gc_km(loc["lat"].values, loc["lon"].values, loc["lat"].values, loc["lon"].values)
ncomp, lab = connected_components(Dm <= 10.0, directed=False)
loc["cl"] = lab
U = U.merge(loc, on=["lat", "lon"], how="left")
assert len(U) == N
names = U.groupby("cl")["site_name"].apply(lambda s: "+".join(sorted(set(s)))).to_dict()
U["cluster"] = U["cl"].map(names)

# WorldClim 2.1 10' monthly mean temperature at the site (nearest valid pixel if the site pixel is missing)
def wc(lons, lats):
    T_ = np.zeros((len(lats), 12))
    for m in range(12):
        with rasterio.open(ROOT + f"/ext/worldclim_tavg/wc2.1_10m_tavg_{m + 1:02d}.tif") as r:
            T_[:, m] = [x[0] for x in r.sample(list(zip(lons, lats)))]
    T_[T_ < -1e30] = np.nan
    return T_


TW = wc(U["lon"].values, U["lat"].values)
filled = []
for i in np.where(np.isnan(TW).any(1))[0]:
    for rr in range(1, 7):
        cand = np.array([(U["lat"][i] + dy / 6, U["lon"][i] + dx / 6) for dy in range(-rr, rr + 1) for dx in range(-rr, rr + 1) if max(abs(dy), abs(dx)) == rr])
        Tc = wc(cand[:, 1], cand[:, 0]); ok = ~np.isnan(Tc).any(1)
        if ok.any():
            dd = gc_km(U["lat"][i], U["lon"][i], cand[ok, 0], cand[ok, 1])[0]
            TW[i] = Tc[ok][np.argmin(dd)]; filled.append([U["site_reference"][i], float(dd.min())]); break
out["worldclim_pixels_filled_from_nearest_valid"] = filled

# ---------------------------------------------------------------- windows, means, season days
ch = v[(v["flux_method"] == "Chamber") & v["bawld_class"].isin(WET) & (v["tier_ch4"] == "Tier1")]
w_abc = ch["month"].value_counts().reindex(MONTHS, fill_value=0).values.astype(float)
chk_ = ch.groupby(["site_reference", "year"])["month"].transform("nunique")
w_abc_campaign = ch[chk_ < 12]["month"].value_counts().reindex(MONTHS, fill_value=0).values.astype(float)
e31 = json.load(open(RES + "/e31_tower_season.json"))
w_bawld = np.array([e31["chamber_sampled_month_share"].get(str(m), 0.0) for m in MONTHS])
WIN = {"JAS": np.where(np.isin(MONTHS, [7, 8, 9]), DAYS, 0.0),
       "w_abcflux_chamber": w_abc,
       "MJJAS": np.where(np.isin(MONTHS, [5, 6, 7, 8, 9]), DAYS, 0.0),
       "w_bawld_chamber": w_bawld,
       "w_abcflux_chamber_campaign_posthoc": w_abc_campaign}
out["windows"] = {"weight_share_Nov_Apr": {w: float(u[np.isin(MONTHS, [11, 12, 1, 2, 3, 4])].sum() / u.sum()) for w, u in WIN.items()},
                  "definition": "mean daily flux = sum_m u_m f_m / sum_m u_m, f_m = monthly flux / days in month; JAS and MJJAS use u_m = days "
                                "(= flux of the window / its days, as e31: JAS / 92 d); weighted windows use u_m = month weight",
                  "w_abcflux_chamber_row_counts": dict(zip(MONTHS.tolist(), w_abc.tolist())),
                  "w_abcflux_chamber_campaign_only_row_counts": dict(zip(MONTHS.tolist(), w_abc_campaign.tolist())),
                  "w_abcflux_chamber_campaign_posthoc_note": "added after the first run: (b) without chamber series that have all 12 months in a year; a sensitivity, not part of the pre-declared design",
                  "w_bawld_chamber_month_share_from_e31": dict(zip(MONTHS.tolist(), w_bawld.tolist())),
                  "abcflux_count_basis": "valid ch4_flux_total, flux_method Chamber, bawld_class in the five wetland classes, CH4 data usage Tier1, no flag screen",
                  "abcflux_count_tier_note": "first runs (before 2026-12-07 evening) counted chamber rows of all tiers; restricted to Tier1 so that no Tier2 data enter the publication set"}
fdaily = F / DAYS
MEAN = {w: (fdaily @ u) / u.sum() * C2CH4 * 1000 for w, u in WIN.items()}  # mg CH4 m-2 d-1
OBS = F.sum(1) * C2CH4  # g CH4 m-2 yr-1
out["units"] = {"flux": "ch4_flux_total g C m-2 month-1 x 16.04/12.01 -> g CH4; mean daily flux in mg CH4 m-2 d-1 (x1000 / days); "
                         "predicted annual g CH4 m-2 yr-1 = mean x days / 1000, as e31; days in months 31, 28.25, 31, ... (e19)"}
TS = {"wc": TW, "tair": TA, "cell": TC}


def D_of(T, thr):
    return np.where(np.isnan(T).any(1), np.nan, np.where(T > thr, DAYS, 0.0).sum(1))


def GS_of(T, thr):
    return np.where(np.isnan(T).any(1), np.nan, (F * (T > thr)).sum(1) * C2CH4)


def gsd_of(T):
    return np.where(np.isnan(T).any(1), np.nan, 30.0 * np.minimum((T > 1).sum(1), 6))


K = {t: e19a["k_wetland"][str(t)] for t in THR}
K_MED0 = e19a["median_k_wetland"]["0.0"]
out["k"] = {"ratio_of_sums_by_threshold": {str(t): K[t] for t in THR}, "median_of_ratios_0C": K_MED0, "source": "results/e19_budget.json annualisation"}
NGSa = U["cls"].map(NGS).values
GSD = {"wc": gsd_of(TW), "tair": gsd_of(TA), "cell": U["gsd_cell"].values}
DD = {(s, t): D_of(TS[s], t) for s in ["wc", "tair"] for t in THR}
GS = {(s, t): GS_of(TS[s], t) for s in ["wc", "tair", "cell"] for t in THR}
PRED = {}
for w in WIN:
    for s in ["wc", "tair"]:
        for t in THR:
            PRED[(w, f"ours_{s}_{t:g}C")] = K[t] * MEAN[w] * DD[(s, t)] / 1000
        PRED[(w, f"ours_{s}_0C_median_k")] = K_MED0 * MEAN[w] * DD[(s, 0.0)] / 1000
    for s in ["wc", "tair", "cell"]:
        PRED[(w, f"kuhn_{s}")] = MEAN[w] * GSD[s] * NGSa / 1000
tair_ok = U["n_tair"].values == 12

# ---------------------------------------------------------------- bootstrap machinery
class Boot:
    def __init__(self, clusters, wts):
        self.uc, self.inv = np.unique(clusters, return_inverse=True)
        self.n = len(self.uc); self.w = wts
        rng = np.random.default_rng(SEED)
        dr = rng.integers(0, self.n, size=(NB, self.n))
        self.M = np.zeros((NB, self.n))
        np.add.at(self.M, (np.repeat(np.arange(NB), self.n), dr.ravel()), 1.0)

    def cs(self, x):
        return np.bincount(self.inv, weights=x * self.w, minlength=self.n)

    def ratio(self, num_, den_):
        a, b = self.cs(num_), self.cs(den_)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(a.sum() / b.sum()), (self.M @ a) / (self.M @ b)


def summ(pt, bs, n_cl):
    r = {"sum_ratio": pt}
    if n_cl >= MIN_CL_CI:
        good = np.isfinite(bs) & (bs > 0)
        se = float(np.std(np.log(bs[good]), ddof=1))
        r.update({"ci95": ci(bs), "ci90": ci(bs, (5, 95)), "se_log": se,
                  "min_detectable_ratio_vs_1_alpha05_power80": [float(np.exp(-2.8 * se)), float(np.exp(2.8 * se))],
                  "n_boot_nonpositive": int((~good).sum())})
    return r


def ratio_entry(Bt, pred, obs, sel_w):
    pt, bs = Bt.ratio(pred, obs)
    e = summ(pt, bs, Bt.n)
    pos = obs > 0
    e["median_unit_ratio_obs_pos"] = float(np.median(pred[pos] / obs[pos])) if pos.any() else None
    return e


def paired_entry(Bt, pO, pK, obs):
    ptO, bO = Bt.ratio(pO, obs); ptK, bK = Bt.ratio(pK, obs); ptKO, bKO = Bt.ratio(pK, pO)
    e = {"kuhn_over_ours": summ(ptKO, bKO, Bt.n)}
    with np.errstate(divide="ignore", invalid="ignore"):
        dpt = float(abs(np.log(ptK)) - abs(np.log(ptO))); db = np.abs(np.log(bK)) - np.abs(np.log(bO))
    a = {"point": dpt}
    if Bt.n >= MIN_CL_CI:
        a.update({"ci95": ci(db), "share_boot_ours_closer_to_1": float(np.mean(db[np.isfinite(db)] > 0)),
                  "min_detectable_difference_alpha05_power80": float(2.8 * np.nanstd(db, ddof=1))})
    e["abs_log_bias_kuhn_minus_ours"] = a
    return e


def groups_of(X, full):
    G = {"all": np.ones(len(X), bool), "permafrost_classes": X["cls"].isin(PF_CLASSES).values,
         "nonpermafrost_classes": ~X["cls"].isin(PF_CLASSES).values}
    if full:
        G.update({"permafrost_reported_yes": (X["pf_reported"] == "Yes").values, "permafrost_reported_no": (X["pf_reported"] == "No").values})
        G.update({"class_" + c.replace(" ", "_"): (X["cls"] == c).values for c in WET})
    return G


def analyse(mask, wts, full):
    res = {}
    variants_O = [f"ours_{s}_{t:g}C" for s in ["wc", "tair"] for t in (THR if full else [0.0, 1.0])] + ["ours_wc_0C_median_k", "ours_tair_0C_median_k"]
    variants_K = ["kuhn_wc", "kuhn_tair", "kuhn_cell"]
    pairs = [(f"ours_{s}_{t:g}C", f"kuhn_{s}") for s in ["wc", "tair"] for t in (THR if full else [0.0])] + [("ours_wc_0C", "kuhn_cell")]
    for sub, smask in [("all_units", np.ones(N, bool)), ("tair_complete", tair_ok)]:
        base = mask & smask
        if not base.any():
            continue
        res[sub] = {}
        for gname, gm in groups_of(U, full).items():
            idx = np.where(base & gm)[0]
            if len(idx) == 0:
                continue
            Bt = Boot(U["cluster"].values[idx], wts[idx])
            ob = OBS[idx]
            R = {"n_units": int(len(idx)), "n_sites": int(len(set(U["site_name"].values[idx]))),
                 "n_clusters": int(Bt.n), "sum_obs_g_CH4": float((ob * wts[idx]).sum()), "windows": {}}
            for w in WIN:
                W_ = {"mean_flux_unit_median_mg_CH4_m2_d": float(np.median(MEAN[w][idx]))}
                for vn in variants_O + variants_K:
                    if (sub == "all_units") and ("tair" in vn):
                        continue
                    p = PRED[(w, vn)][idx]
                    W_[vn] = ratio_entry(Bt, p, ob, wts[idx])
                W_["pairs"] = {}
                for a, b in pairs:
                    if sub == "all_units" and ("tair" in a or "tair" in b):
                        continue
                    W_["pairs"][f"{b}_vs_{a}"] = paired_entry(Bt, PRED[(w, a)][idx], PRED[(w, b)][idx], ob)
                # decomposition
                dec = {}
                for s in (["wc", "tair"] if sub == "tair_complete" else ["wc"]):
                    for t in (THR if full else [0.0]):
                        md = MEAN[w][idx] * DD[(s, t)][idx] / 1000; gs = GS[(s, t)][idx]
                        wb = Bt.ratio(md, gs); ng = Bt.ratio(ob, gs); ik = Bt.ratio(ob, md)
                        dec[f"ours_{s}_{t:g}C"] = {"window_bias_meanxD_over_season_flux": summ(*wb, Bt.n),
                                                   "ngs_increment_annual_over_season_flux": summ(*ng, Bt.n),
                                                   "implied_k_annual_over_meanxD": summ(*ik, Bt.n), "k_used": K[t],
                                                   "identity_check_k_x_wb_over_ngs": K[t] * wb[0] / ng[0]}
                for s in (["wc", "tair", "cell"] if sub == "tair_complete" else ["wc", "cell"]):
                    md = MEAN[w][idx] * GSD[s][idx] / 1000; gs = GS[(s, 1.0)][idx]
                    wb = Bt.ratio(md, gs); ng = Bt.ratio(ob, gs)
                    nshare = 1 - 1 / ng[1]
                    dec[f"kuhn_{s}"] = {"window_bias_meanxgsdays_over_flux_months_above_1C": summ(*wb, Bt.n),
                                        "ngs_increment_annual_over_flux_months_above_1C": summ(*ng, Bt.n),
                                        "measured_ngs_share_1_minus_season_over_annual": {"point": float(1 - 1 / ng[0]),
                                                                                          **({"ci95": ci(nshare)} if Bt.n >= MIN_CL_CI else {})},
                                        "applied_ngs_factor_flux_weighted": float((NGSa[idx] * md * wts[idx]).sum() / (md * wts[idx]).sum()),
                                        "assumed_ngs_share": "0.17 (permafrost bogs 0.30)"}
                W_["decomposition"] = dec
                R["windows"][w] = W_
            res[sub][gname] = R
    return res


# ---------------------------------------------------------------- sets
ec = (U["flux_method"] == "EC").values; chm = (U["flux_method"] == "Chamber").values
clean = (U["n_flag134"] == 0).values & (U["n_flag2"] == 0).values
no134 = (U["n_flag134"] == 0).values
far = (U["km_k_site_rule"] > 10).values; dom = U["in_domain"].values
t1 = (U["tier"] == "Tier1").values; gf_ok = (U["n_gf90"] == 0).values
ones = np.ones(N)
w_site = 1.0 / U.groupby("site_reference")["year"].transform(lambda s: ((ec & clean & far & dom)[s.index]).sum()).replace(0, np.nan).fillna(1).values
SETS = {
    "ec_main": (ec & clean & far & dom, ones, True, "EC; no flagged month (codes 1-4); >10 km from every k calibration site; within 60 km of a BAWLD cell centre; CH4 data_usage Tier1 in all 12 months (all units are Tier1)"),
    "ec_all_sites": (ec & clean & dom, ones, False, "ec_main without the 10 km exclusion"),
    "ec_incl_out_of_domain": (ec & clean & far, ones, False, "ec_main without the BAWLD-domain restriction"),
    "ec_no_flag_screen": (ec & far & dom, ones, False, "ec_main including units with flagged months"),
    "ec_gapfill_lt90": (ec & clean & far & dom & gf_ok, ones, False, "ec_main without units that have any month with reported CH4 gap-filling >= 90 %"),
    "ec_equal_weight_per_tower": (ec & clean & far & dom, w_site, False, "ec_main, each unit weighted 1 / number of ec_main years of its tower"),
    "chamber_main": (chm & clean & far & dom, ones, False, "chamber; no flagged month (codes 1-4); >10 km; in domain"),
    "chamber_incl_flag2": (chm & no134 & far & dom, ones, False, "chamber; months with flag 2 (<= 3 measurement days, no gap-fill model) kept"),
}
out["screening"] = {
    "EC": {"candidate_units": int(ec.sum()), "with_flag_1_3_4": int((ec & ~no134).sum()), "with_flag_2": int((ec & (U["n_flag2"] > 0).values).sum()),
           "clean": int((ec & clean).sum()), "clean_within_10km_of_k_site": int((ec & clean & ~far).sum()),
           "clean_far_out_of_domain": int((ec & clean & far & ~dom).sum()), "main": int((ec & clean & far & dom).sum()),
           "main_tier": U[ec & clean & far & dom]["tier"].value_counts().to_dict(),
           "main_with_month_gapfill_ge90": int((ec & clean & far & dom & ~gf_ok).sum()),
           "main_gapfill_unreported_all_12": int((ec & clean & far & dom & (U["n_gf_na"] == 12).values).sum()),
           "main_tair_complete": int((ec & clean & far & dom & tair_ok).sum()),
           "main_from_BAWLD_CH4_source": int((ec & clean & far & dom & U["source"].str.contains("BAWLD").values).sum())},
    "Chamber": {"candidate_units": int(chm.sum()), "with_flag_1_3_4": int((chm & ~no134).sum()), "with_flag_2": int((chm & (U["n_flag2"] > 0).values).sum()),
                "clean": int((chm & clean).sum()), "main": int((chm & clean & far & dom).sum()), "incl_flag2": int((chm & no134 & far & dom).sum())},
    "within_10km_of_k_site_units": U.loc[~far, ["flux_method", "site_reference", "year", "nearest_k_site", "km_k_site_rule"]].round(2).values.tolist(),
    "min_km_to_k_site_main_EC": float(U.loc[ec & clean & dom, "km_k_site_rule"].min()),
    "k_site_name_matches": U.loc[U["k_site_name_match"] != "", ["site_reference", "k_site_name_match", "km_k_site"]].drop_duplicates("site_reference").round(1).values.tolist(),
    "out_of_domain_units": U.loc[~dom, ["flux_method", "site_reference", "year", "km_bawld_cell"]].round(1).values.tolist(),
    "flagged_units": U.loc[~no134 | (U["n_flag2"] > 0).values, ["flux_method", "site_reference", "year", "flag_codes", "n_flag134", "n_flag2"]].values.tolist()}
out["sets"] = {}
for nm, (mask, wts, full, desc) in SETS.items():
    X = U[mask]
    print("set", nm, int(mask.sum()), flush=True)
    out["sets"][nm] = {"definition": desc, "n_units": int(mask.sum()), "n_sites": int(X["site_name"].nunique()), "n_site_references": int(X["site_reference"].nunique()),
                       "n_clusters": int(X["cluster"].nunique()), "clusters": X.groupby("cluster").size().to_dict(),
                       "units_by_class": X["cls"].value_counts().to_dict(), "units_by_tier": X["tier"].value_counts().to_dict(),
                       "results": analyse(mask, wts, full) if mask.any() else {}}

# ---------------------------------------------------------------- headline (taken from the results above)
M0 = out["sets"]["ec_main"]["results"]["all_units"]
hl = {}
for gname in ["all", "permafrost_classes", "nonpermafrost_classes"]:
    if gname not in M0:
        continue
    hl[gname] = {}
    for w in WIN:
        W_ = M0[gname]["windows"][w]
        hl[gname][w] = {"n_units": M0[gname]["n_units"], "n_clusters": M0[gname]["n_clusters"],
                        "ours_wc_0C": {k_: W_["ours_wc_0C"].get(k_) for k_ in ["sum_ratio", "ci95"]},
                        "kuhn_wc": {k_: W_["kuhn_wc"].get(k_) for k_ in ["sum_ratio", "ci95"]},
                        "kuhn_cell": {k_: W_["kuhn_cell"].get(k_) for k_ in ["sum_ratio", "ci95"]},
                        "kuhn_over_ours_wc": {k_: W_["pairs"]["kuhn_wc_vs_ours_wc_0C"]["kuhn_over_ours"].get(k_) for k_ in ["sum_ratio", "ci95", "ci90", "min_detectable_ratio_vs_1_alpha05_power80"]},
                        "window_bias_ours_wc_0C": W_["decomposition"]["ours_wc_0C"]["window_bias_meanxD_over_season_flux"].get("sum_ratio"),
                        "ngs_increment_ours_wc_0C": W_["decomposition"]["ours_wc_0C"]["ngs_increment_annual_over_season_flux"].get("sum_ratio"),
                        "implied_k_wc_0C": W_["decomposition"]["ours_wc_0C"]["implied_k_annual_over_meanxD"].get("sum_ratio")}
out["headline_ec_main_all_units"] = hl
out["main_specification"] = {"set": "ec_main", "subset": "all_units", "group": "all", "window": "w_abcflux_chamber (b); a, c, d reported alongside",
                             "ours": "ours_wc_0C (k 0 degC x WorldClim days above 0 degC)", "kuhn": "kuhn_wc (30 x min(WorldClim months > 1 degC, 6) x factor); kuhn_cell = their gs_days1",
                             "note": "fixed before the ratios were computed; all other entries are sensitivities"}

# ---------------------------------------------------------------- sanity checks
S_ = ec & clean & far & dom
out["sanity"] = {
    "main_monthly_flux_g_C": {"min": float(F[S_].min()), "max": float(F[S_].max()), "share_negative_months": float((F[S_] < 0).mean()),
                              "peak_month_counts": {int(k_): int(v_) for k_, v_ in pd.Series(F[S_].argmax(1) + 1).value_counts().sort_index().items()}},
    "main_annual_g_C": {"min": float(F[S_].sum(1).min()), "median": float(np.median(F[S_].sum(1))), "max": float(F[S_].sum(1).max()),
                        "n_annual_le_0": int((F[S_].sum(1) <= 0).sum())},
    "main_share_of_annual_in_JAS_median": float(np.median(F[S_][:, 6:9].sum(1) / F[S_].sum(1))),
    "main_share_of_annual_in_MJJAS_median": float(np.median(F[S_][:, 4:9].sum(1) / F[S_].sum(1))),
    "main_D0_wc_vs_tair": {"median_wc": float(np.nanmedian(DD[("wc", 0.0)][S_])), "median_tair": float(np.nanmedian(DD[("tair", 0.0)][S_ & tair_ok])),
                           "median_diff_tair_minus_wc_days": float(np.nanmedian((DD[("tair", 0.0)] - DD[("wc", 0.0)])[S_ & tair_ok]))},
    "main_gsdays_agreement": {"share_wc_eq_cell": float((GSD["wc"][S_] == GSD["cell"][S_]).mean()),
                              "share_tair_eq_wc_tair_complete": float((GSD["tair"][S_ & tair_ok] == GSD["wc"][S_ & tair_ok]).mean()),
                              "median_wc": float(np.median(GSD["wc"][S_])), "median_cell": float(np.median(GSD["cell"][S_])),
                              "share_capped_180_wc": float((GSD["wc"][S_] >= 180).mean())}}
# overlap with FLUXNET-CH4 (Delwiche et al. 2021, table B3) annual means at the same towers
X = pd.read_csv(ROOT + "/ext/fluxnetch4/delwiche2021_B3_sites.csv")
for cc in ["JFM_flux_g_CH4-C_m-2", "AMJ_flux_g_CH4-C_m-2", "JAS_flux_g_CH4-C_m-2", "OND_flux_g_CH4-C_m-2", "Ann_Flux_g_CH4-C_m-2", "LAT", "LON"]:
    X[cc] = pd.to_numeric(X[cc], errors="coerce")
U["fluxnet_id"] = U["site_reference"].str.extract(r"([A-Z]{2}-[A-Za-z0-9]{3})", expand=False)
cmp_ = []
for fid, gg in U[ec].groupby("fluxnet_id"):
    r_ = X[X["SITE_ID"] == fid]
    if len(r_) and np.isfinite(r_["Ann_Flux_g_CH4-C_m-2"].iloc[0]):
        a_ = F[gg.index].sum(1)
        cmp_.append({"site_id": fid, "abcflux_mean_annual_g_C": float(a_.mean()), "abcflux_years": sorted(gg["year"].tolist()),
                     "delwiche_annual_g_C": float(r_["Ann_Flux_g_CH4-C_m-2"].iloc[0]), "delwiche_years": [str(r_["YEAR_START"].iloc[0]), str(r_["YEAR_END"].iloc[0])],
                     "ratio_abcflux_over_delwiche": float(a_.mean() / r_["Ann_Flux_g_CH4-C_m-2"].iloc[0]), "in_ec_main": bool(S_[gg.index].any())})
out["sanity"]["fluxnet_ch4_overlap"] = {"towers": cmp_, "median_ratio": float(np.median([x_["ratio_abcflux_over_delwiche"] for x_ in cmp_])) if cmp_ else None,
                                        "e31_sites_also_in_ec_main": sorted(set(x_["site_id"] for x_ in cmp_ if x_["in_ec_main"]) & set(e31["sites_used"]))}
# reproduction of e31 (its code path, deterministic point values)
cls_map = {"Bog": "Bog", "Fen": "Fen", "Wet tundra": "PermWet"}
Q = ["JFM_flux_g_CH4-C_m-2", "AMJ_flux_g_CH4-C_m-2", "JAS_flux_g_CH4-C_m-2", "OND_flux_g_CH4-C_m-2"]
S3 = X[X["SITE_CLASSIFICATION"].isin(cls_map) & (X["LAT"] >= 45)].copy()
S3 = S3[S3[Q].notna().all(axis=1) & S3["Ann_Flux_g_CH4-C_m-2"].notna()].copy(); S3["cls"] = S3["SITE_CLASSIFICATION"].map(cls_map)
T3 = np.zeros((len(S3), 12))
for m in range(12):
    with rasterio.open(ROOT + f"/ext/worldclim_tavg/wc2.1_10m_tavg_{m + 1:02d}.tif") as r:
        T3[:, m] = [x[0] for x in r.sample(list(zip(S3["LON"], S3["LAT"])))]
D3 = np.where(T3 > 0, DAYS, 0).sum(1); g3 = 30 * np.minimum((T3 > 1).sum(1), 6)
km3 = bt.query(np.radians(S3[["LAT", "LON"]].values), k=1)[0][:, 0] * R_EARTH
ngs3 = S3["cls"].map({"Bog": 1 / 0.83, "Fen": 1 / 0.83, "PermWet": 1 / 0.83}).values
ob3 = S3["Ann_Flux_g_CH4-C_m-2"].values * C2CH4
win3 = {"JAS": S3["JAS_flux_g_CH4-C_m-2"].values * C2CH4 * 1000 / 92,
        "AMJ_JAS": (S3["AMJ_flux_g_CH4-C_m-2"].values + S3["JAS_flux_g_CH4-C_m-2"].values) * C2CH4 * 1000 / 183}
rep, diffs = {}, []
for w, gw in win3.items():
    po = gw * D3 * K[0.0] / 1000; pk = gw * g3 * ngs3 / 1000
    for dname, dm in [("all", np.ones(len(S3), bool)), ("bawld_domain", km3 <= 60)]:
        for tn, p in [("ours", po), ("kuhn", pk)]:
            val = float(p[dm].sum() / ob3[dm].sum()); ref = e31[w][dname][tn]["sum_ratio"]
            rep[f"{w}_{dname}_{tn}"] = [val, ref]; diffs.append(abs(val - ref))
out["verification"]["e31_reproduction_point_sum_ratios_[recomputed,e31_json]"] = rep
out["verification"]["e31_reproduction_max_abs_diff"] = float(max(diffs))

# ---------------------------------------------------------------- unit table and site list
cols = ["flux_method", "site_name", "site_reference", "year", "lat", "lon", "cls", "pf_reported", "cluster", "km_k_site", "nearest_k_site", "km_k_site_rule",
        "km_bawld_cell", "in_domain", "tier", "flag_codes", "n_flag134", "n_flag2", "n_gf90", "n_gf_na", "n_tair", "source", "fluxnet_id"]
T_ = U[cols].copy()
T_["pf_class_group"] = np.where(U["cls"].isin(PF_CLASSES), "permafrost_classes", "nonpermafrost_classes")
T_["annual_g_C_m2"] = F.sum(1); T_["annual_g_CH4_m2"] = OBS
for w in WIN:
    T_[f"mean_{w}_mg_CH4_m2_d"] = MEAN[w]
T_["D0_wc"] = DD[("wc", 0.0)]; T_["D0_tair"] = DD[("tair", 0.0)]
T_["gsdays_kuhn_wc"] = GSD["wc"]; T_["gsdays_kuhn_tair"] = GSD["tair"]; T_["gsdays_kuhn_cell"] = GSD["cell"]
T_["pred_ours_wc_0C_w_abcflux_g_CH4"] = PRED[("w_abcflux_chamber", "ours_wc_0C")]; T_["pred_kuhn_wc_w_abcflux_g_CH4"] = PRED[("w_abcflux_chamber", "kuhn_wc")]
T_["sets"] = [";".join(nm for nm, (mask, *_r) in SETS.items() if mask[i]) for i in range(N)]
reason = []
for i in range(N):
    r_ = []
    if U["n_flag134"][i] or U["n_flag2"][i]:
        r_.append(f"flagged months {U['flag_codes'][i]}")
    if not far[i]:
        r_.append("within 10 km of k site")
    if not dom[i]:
        r_.append("outside BAWLD domain")
    reason.append("; ".join(r_))
T_["exclusion_from_main_reason"] = reason
T_.round(5).to_csv(RES + "/e37_sites.csv", index=False)
sl = U[S_].groupby(["site_name", "site_reference"]).agg(lat=("lat", "first"), lon=("lon", "first"), cls=("cls", "first"),
                                                        years=("year", lambda s: sorted(s.tolist())), km_k_site=("km_k_site", "first"), km_k_site_rule=("km_k_site_rule", "first"),
                                                        nearest_k_site=("nearest_k_site", "first"), cluster=("cluster", "first"), tier=("tier", lambda s: sorted(set(s))))
out["sites_ec_main"] = [dict(site_name=a, site_reference=b, **{k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in r_.items()}) for (a, b), r_ in sl.iterrows()]
slc = U[chm & clean & far & dom].groupby(["site_name", "site_reference"]).agg(lat=("lat", "first"), lon=("lon", "first"), cls=("cls", "first"),
                                                                             years=("year", lambda s: sorted(s.tolist())), km_k_site=("km_k_site", "first"))
out["sites_chamber_main"] = [dict(site_name=a, site_reference=b, **{k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in r_.items()}) for (a, b), r_ in slc.iterrows()]
out["choices"] = [
    "Unit = site_reference x calendar year with 12 valid monthly CH4 fluxes (site_name grouping would join different towers); no duplicate months exist.",
    "Expert flags: expert_flag_ch4 is a comma list; a month is a known problem if it carries code 1, 2, 3 or 4 (0 = no issue); flagged months are removed, "
    "so units with any flagged month leave the 12-month sets. Missing flag (chamber only) = no information, kept. Chamber variant keeps flag-2 months.",
    "Tier: CH4 tier from data_usage ('CO2: Tier1 CH4: Tier2' -> Tier2); a unit is Tier1 only if all 12 months are CH4 Tier1; missing = unspecified. "
    "Tier2 data may be used only once its producers have been offered collaboration/consultation (data guide); units that are not Tier1 in all 12 months are dropped when the units are built, so no Tier2 value enters any set, result or table.",
    "Main set restricted to the BAWLD domain (nearest BAWLD cell centre within 60 km, as e24/e31) because the budget applies there; variant without it.",
    "k calibration sites = locations of the 34 wetland chamber records (15 sites) entering k in e19; the 10 km rule uses the great-circle distance, minimum over the true and a flipped longitude (e24, km_k_site_rule); km_k_site / nearest_k_site report the true nearest site.",
    "Site clusters for resampling: site locations joined by single linkage at 10 km (towers in one mire complex share climate and D).",
    "Chamber month weights (b) count valid wetland chamber CH4 rows with CH4 data usage Tier1 per month, no flag screen; weights of (d) are the BAWLD-CH4 sampled-month shares from e31.",
    "Window means are mean daily flux: sum of monthly fluxes / days for JAS and MJJAS (e31 convention), weighted mean of monthly mean daily fluxes for (b), (d).",
    "D from site air temperature needs 12 months of tair in that year; otherwise the unit is outside the tair subset; WorldClim results are also given on that subset.",
    "k(threshold) estimated with WorldClim days is applied unchanged with site-temperature days.",
    "Kuhn term: 30 x min(months > 1 degC, 6) x 1/0.83 (1/0.70 Permafrost Bog), months from WorldClim at the site (as e31), site tair, or gs_days1 of nearest BAWLD cell (as e19/e24/e27).",
    "Permafrost split by class (Wet Tundra, Permafrost Bog vs Bog, Fen, Marsh; the paper's grouping) and, separately, by the reported permafrost column.",
    "Decomposition season months: months above the threshold of the same temperature source; for Kuhn, months above 1 degC (uncapped), cell source uses their CD_Tmp of the nearest cell.",
    "Minimum detectable ratio: true summed ratio outside exp(+-2.8 x bootstrap SE of log ratio) is detected at alpha 0.05 with 80 % power (normal approximation).",
    f"Intervals only when at least {MIN_CL_CI} site clusters; percentile intervals.",
    "Window w_abcflux_chamber_campaign_posthoc was added after the first run, once (b) was seen to carry winter weight from year-round chamber series; it is a sensitivity only.",
]
save_json(out, "e37_abcflux_season.json")
print(json.dumps(out["headline_ec_main_all_units"], default=str), flush=True)
print(json.dumps(out["screening"], default=str)[:3000], flush=True)
print(json.dumps(out["verification"], default=str), flush=True)
print("E37_DONE")
