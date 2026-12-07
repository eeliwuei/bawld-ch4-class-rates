#!/usr/bin/env python3.11
"""check_r6_fable_independent.py -- independent local verification for round r6 (Fable).

Written from scratch; it imports nothing from, and copies nothing out of, e37_*.py, e38_*.py or e39_*.py.
Runs on the Mac only (numpy, pandas, scipy, PIL). Output: results/check_r6_fable_independent.json.

Inputs
  ext_data/Arctic_Boreal_CO2_Flux_V2_2448/data/Arctic_Boreal_CO2_Flux_V2_Terrestrial.csv   (rows with data_usage == 'Tier1' only)
  results/e19_budget.json (k, class rates), results/e19_cells.csv (cell areas, D0, region), results/e31_tower_season.json
  (month shares of BAWLD-CH4 chamber records), results/e30_hierarchical_levels.json (variance components for part d),
  data_mirror/canonical_records.csv (390 wetland chamber records, part d),
  results/e37_sites.csv: used for ONE thing only, the distance of each tower to the nearest k calibration site (the
  calibration-site list is not on this machine), and afterwards as a comparison target for the values recomputed here.
  WorldClim 2.1 10' monthly mean temperature (public file wc2.1_10m_tavg.zip), read from $WC_TAVG_DIR
  (default /tmp/wc21_tavg_10m_dl); it is downloaded there if absent. Nothing is written inside the project except the JSON.

Parts
  a  small-cluster inference for ratios of sums (9 / 6 / 3 site clusters): delete-one-cluster jackknife with t(G-1),
     CR2 variance with Satterthwaite degrees of freedom, exact 2^G sign-flip tests, leave-one-cluster-out influence
  b  audit of the tower air temperature field against the WorldClim monthly normal, all 43 site-years
  c  functional form of the annualisation: ln(annual / window mean) on ln D; domain budget under each form
  d  local Monte Carlo: coverage of few-cluster intervals, and of bootstrap intervals for the rate x transfer core
"""
import os, sys, json, math, hashlib, itertools, zipfile, datetime, urllib.request
import numpy as np, pandas as pd
from scipy import stats, optimize
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ABC = os.path.join(ROOT, "ext_data/Arctic_Boreal_CO2_Flux_V2_2448/data/Arctic_Boreal_CO2_Flux_V2_Terrestrial.csv")
WCD = os.environ.get("WC_TAVG_DIR", "/tmp/wc21_tavg_10m_dl")
WC_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_tavg.zip"
MDAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
CH4_PER_C = 16.04 / 12.01
WETC = ["Bog", "Fen", "Marsh", "Wet Tundra", "Permafrost Bog"]
PFC = ["Wet Tundra", "Permafrost Bog"]
BCLS = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
OUT = {"script": "code/check_r6_fable_independent.py", "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "independence": "no code shared with e37_*.py / e38_*.py / e39_*.py; Tier1 rows only (data_usage == 'Tier1')"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def rnd(x, n=4):
    if isinstance(x, dict):
        return {str(k): rnd(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rnd(v, n) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(f"{float(x):.{n + 2}g}") if abs(x) < 1e-3 else round(float(x), n)
    return x


# =============================================================== 0. data
raw = pd.read_csv(ABC, low_memory=False)
OUT["inputs"] = {"abcflux_terrestrial_sha256": sha(ABC), "abcflux_rows": int(len(raw))}
t1 = raw[raw["data_usage"] == "Tier1"].copy()                      # strict: the mixed 'CO2: Tier1 CH4: Tier2' label is excluded too
for c in ["ch4_flux_total", "tair", "latitude", "longitude", "year", "month", "gap_fill_perc_ch4"]:
    t1[c] = pd.to_numeric(t1[c], errors="coerce").where(lambda s: s != -9999)
t1 = t1[t1["ch4_flux_total"].notna() & t1["bawld_class"].isin(WETC)]
OUT["inputs"]["tier1_valid_wetland_ch4_rows"] = int(len(t1))

# window b weights: number of Tier1 wetland chamber rows per calendar month
ch = t1[t1["flux_method"] == "Chamber"]
u_b = np.array([(ch["month"] == m).sum() for m in range(1, 13)], float)
e31 = json.load(open(os.path.join(RES, "e31_tower_season.json")))["chamber_sampled_month_share"]
u_d = np.array([float(e31.get(str(m), 0.0)) for m in range(1, 13)])
WIN = {"b": u_b, "d": u_d}

# tower site-years: EC, 12 months, every month Tier1 (guaranteed by the filter: a non-Tier1 month is absent, so n < 12)
ec = t1[t1["flux_method"] == "EC"]
flagset = lambda s: set() if pd.isna(s) else set(str(s).replace(" ", "").split(","))
units = []
for (ref, yr), g in ec.groupby(["site_reference", "year"]):
    g = g.sort_values("month")
    if list(g["month"].astype(int)) != list(range(1, 13)):
        continue
    fl = set().union(*[flagset(s) for s in g["expert_flag_ch4"]])
    units.append(dict(ref=ref, site=g["site_name"].iloc[0], year=int(yr), lat=float(g["latitude"].iloc[0]), lon=float(g["longitude"].iloc[0]),
                      cls=g["bawld_class"].iloc[0], pf_col=str(g["permafrost"].iloc[0]), flagged=bool(fl & {"1", "2", "3", "4"}),
                      F=g["ch4_flux_total"].values.astype(float), TA=g["tair"].values.astype(float),
                      gf=g["gap_fill_perc_ch4"].values.astype(float)))
U = pd.DataFrame(units)
n_full = len(U)
U = U[~U["flagged"]].reset_index(drop=True)
cells = pd.read_csv(os.path.join(RES, "e19_cells.csv"))
clat, clon = cells["lat"].values, cells["lon"].values
U["km_cell"] = [hav(a, b, clat, clon).min() for a, b in zip(U["lat"], U["lon"])]
U = U[U["km_cell"] <= 60].reset_index(drop=True)
e37s = pd.read_csv(os.path.join(RES, "e37_sites.csv"))
e37s = e37s[e37s["flux_method"] == "EC"]
kmk = {(r, int(y)): v for r, y, v in zip(e37s["site_reference"], e37s["year"], e37s["km_k_site"])}
U["km_k"] = [kmk.get((r, y), np.nan) for r, y in zip(U["ref"], U["year"])]
n_before_k = len(U)
U = U[U["km_k"] > 10].reset_index(drop=True)
N = len(U)
main37 = e37s[e37s["sets"].fillna("").str.contains("ec_main")]
set37 = set(zip(main37["site_reference"], main37["year"].astype(int)))
setme = set(zip(U["ref"], U["year"]))
OUT["site_years"] = {"tier1_ec_wetland_full_years": n_full, "after_flag_1to4_screen_and_60km_domain": n_before_k, "after_10km_from_k_sites": N,
                     "same_set_as_e37_ec_main": setme == set37, "only_here": sorted(map(str, setme - set37)), "only_e37": sorted(map(str, set37 - setme)),
                     "note": "the >10 km rule uses km_k_site from results/e37_sites.csv (k calibration sites not available locally)"}
assert N == 43 and setme == set37, OUT["site_years"]

# site clusters: single linkage at 10 km (union-find)
par = list(range(N))
def find(i):
    while par[i] != i:
        par[i] = par[par[i]]; i = par[i]
    return i
for i in range(N):
    for j in range(i):
        if hav(U.lat[i], U.lon[i], U.lat[j], U.lon[j]) <= 10:
            par[find(i)] = find(j)
root = [find(i) for i in range(N)]
names = {r: "+".join(sorted(set(U.site[[i for i in range(N) if root[i] == r]]))) for r in set(root)}
U["cluster"] = [names[r] for r in root]
U["pf_class"] = U["cls"].isin(PFC)

# WorldClim normal at the sites
if not os.path.exists(os.path.join(WCD, "wc2.1_10m_tavg_01.tif")):
    os.makedirs(WCD, exist_ok=True)
    zp = os.path.join(WCD, "wc2.1_10m_tavg.zip")
    urllib.request.urlretrieve(WC_URL, zp)
    zipfile.ZipFile(zp).extractall(WCD)
Image.MAX_IMAGE_PIXELS = None
WC = np.stack([np.array(Image.open(os.path.join(WCD, f"wc2.1_10m_tavg_{m:02d}.tif")), dtype=float) for m in range(1, 13)])
WC[WC < -1e30] = np.nan
assert WC.shape == (12, 1080, 2160)
zp = os.path.join(WCD, "wc2.1_10m_tavg.zip")
OUT["inputs"]["worldclim"] = {"file": "wc2.1_10m_tavg.zip (WorldClim 2.1, 10 arc-min, 1970-2000)", "sha256_zip": sha(zp) if os.path.exists(zp) else None,
                              "tif_01_sha256": sha(os.path.join(WCD, "wc2.1_10m_tavg_01.tif"))}

def wc_at(lat, lon):
    r0, c0 = int((90 - lat) * 6), int((lon + 180) * 6) % 2160
    if np.isfinite(WC[0, r0, c0]):
        return WC[:, r0, c0], 0.0
    best = None
    for rad in range(1, 8):
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                r, c = r0 + dr, (c0 + dc) % 2160
                if 0 <= r < 1080 and np.isfinite(WC[0, r, c]):
                    km = hav(lat, lon, 90 - (r + .5) / 6, -180 + (c + .5) / 6)
                    if best is None or km < best[0]:
                        best = (km, r, c)
        if best:
            return WC[:, best[1], best[2]], float(best[0])
    raise RuntimeError("no WorldClim pixel")

W = np.vstack([wc_at(a, b)[0] for a, b in zip(U.lat, U.lon)])
U["wc_fill_km"] = [wc_at(a, b)[1] for a, b in zip(U.lat, U.lon)]
F = np.vstack(U["F"].values); TA = np.vstack(U["TA"].values); GF = np.vstack(U["gf"].values)
U["D"] = (MDAYS[None, :] * (W > 0)).sum(1)
U["mon_gt1"] = (W > 1).sum(1)
U["obs"] = F.sum(1) * CH4_PER_C                                           # g CH4 m-2 yr-1
k0 = json.load(open(os.path.join(RES, "e19_budget.json")))["annualisation"]["k_wetland"]["0.0"]
for w, u in WIN.items():
    U["mean_" + w] = (F / MDAYS[None, :] * u[None, :]).sum(1) / u.sum() * CH4_PER_C * 1000      # mg CH4 m-2 d-1
    U["B_" + w] = U["mean_" + w] * U["D"] / 1000                           # window mean x D; ours = k0 x this
    U["P_" + w] = U["mean_" + w] * 30 * np.minimum(U["mon_gt1"], 6) * np.where(U["cls"] == "Permafrost Bog", 1 / 0.70, 1 / 0.83) / 1000

# comparison with the values stored by E37 (not an input to anything below)
m37 = main37.set_index(["site_reference", "year"])
cmp_ = {}
for mine, theirs in [("obs", "annual_g_CH4_m2"), ("mean_b", "mean_w_abcflux_chamber_mg_CH4_m2_d"), ("mean_d", "mean_w_bawld_chamber_mg_CH4_m2_d"),
                     ("D", "D0_wc"), ("P_b", "pred_kuhn_wc_w_abcflux_g_CH4")]:
    t = np.array([m37.loc[(r, y), theirs] for r, y in zip(U.ref, U.year)], float)
    cmp_[mine + "_max_abs_diff_vs_e37_sites"] = float(np.max(np.abs(U[mine].values - t)))
t = np.array([m37.loc[(r, y), "pred_ours_wc_0C_w_abcflux_g_CH4"] for r, y in zip(U.ref, U.year)], float)
cmp_["ours_b_max_abs_diff_vs_e37_sites"] = float(np.max(np.abs(k0 * U["B_b"].values - t)))
_c37 = [m37.loc[(r, y), "cluster"] for r, y in zip(U.ref, U.year)]
cmp_["cluster_partition_equal_e37"] = bool(all((_c37[i] == _c37[j]) == (U.cluster[i] == U.cluster[j]) for i in range(N) for j in range(i)))
cmp_["window_b_month_counts"] = u_b.tolist()
OUT["reproduction_of_e37_inputs"] = rnd(cmp_, 6)

GROUPS = {"all": np.ones(N, bool), "permafrost_classes": U["pf_class"].values, "nonpermafrost_classes": ~U["pf_class"].values}


def csum(col, mask):
    s = U[mask].groupby("cluster")[col].sum()
    return s


# =============================================================== a. small-cluster inference
def jack_log_ratio(Nu, De):
    G = len(Nu); th = math.log(Nu.sum() / De.sum())
    lo = np.log((Nu.sum() - Nu) / (De.sum() - De))
    se = math.sqrt((G - 1) / G * ((lo - lo.mean()) ** 2).sum())
    return th, se, lo


def cr2_satt(Nu, De):
    """ratio of sums = weighted mean of cluster ratios, weights De; CR2 variance and Satterthwaite df"""
    G = len(Nu); c = De / De.sum(); r = Nu / De; th = (c * r).sum(); e = r - th
    V = (c ** 2 * e ** 2 / (1 - c)).sum()
    IH = np.eye(G) - np.outer(np.ones(G), c)
    M = IH.T @ np.diag(c ** 2 / (1 - c)) @ IH
    def df(Om):
        MO = M @ Om
        return float(np.trace(MO) ** 2 / np.trace(MO @ MO))
    return th, math.sqrt(V), df(np.eye(G)), df(np.diag(1 / c)), float(1 / (c ** 2).sum())


def signflip(x):
    x = np.asarray(x, float); G = len(x)
    S = np.array(list(itertools.product([-1.0, 1.0], repeat=G)))
    t = np.abs(S @ x)
    return float((t >= abs(x.sum()) - 1e-12 * max(1.0, np.abs(x).sum())).mean())


def ratio_block(Nu, De, label, invert_with=None):
    """inference for theta = sum(Nu) / sum(De) over clusters"""
    Nu, De = np.asarray(Nu, float), np.asarray(De, float); G = len(Nu)
    th, se, _ = jack_log_ratio(Nu, De)
    tq = stats.t.ppf(0.975, G - 1)
    lin, se_cr2, df_h, df_w, kish = cr2_satt(Nu, De)
    dfm = max(min(df_h, df_w), 1.0)
    o = {"what": label, "G": G, "point": math.exp(th), "jackknife_se_log": se, "t_df": G - 1, "t_crit": tq,
         "jackknife_t_ci95": [math.exp(th - tq * se), math.exp(th + tq * se)],
         "normal_approx_ci95_for_contrast": [math.exp(th - 1.96 * se * math.sqrt((G - 1) / G)), math.exp(th + 1.96 * se * math.sqrt((G - 1) / G))],
         "cr2_se": se_cr2, "satterthwaite_df_equal_variance": df_h, "satterthwaite_df_variance_inverse_to_weight": df_w,
         "kish_effective_clusters": kish, "cr2_satterthwaite_ci95": [lin - stats.t.ppf(0.975, dfm) * se_cr2, lin + stats.t.ppf(0.975, dfm) * se_cr2],
         "largest_cluster_weight": float((De / De.sum()).max()),
         "mdd_ratio_alpha05_power80_t": math.exp((tq + stats.t.ppf(0.80, G - 1)) * se)}
    return o


def part_a(mask, w, gname):
    A = csum("obs", mask); B = csum("B_" + w, mask).loc[A.index]; P = csum("P_" + w, mask).loc[A.index]
    a, b, p = A.values, B.values, P.values; G = len(a)
    assert (a > 0).all() and (b > 0).all()
    o = {"G": G, "site_years": int(mask.sum()), "min_attainable_two_sided_signflip_p": 2 / 2 ** G}
    o["required_k"] = ratio_block(a, b, "sum(annual) / sum(window mean x D)")
    ours = ratio_block(k0 * b, a, "ours: k0 x sum(window mean x D) / sum(annual)")
    pub = ratio_block(p, a, "published term: sum(pred) / sum(annual)")
    o["ours_over_obs"], o["published_over_obs"] = ours, pub
    kg = a / b
    lk = np.log(kg / k0)
    tt = stats.ttest_1samp(lk, 0.0)
    gm_se = lk.std(ddof=1) / math.sqrt(G)
    o["cluster_equal"] = {"geometric_mean_required_k": float(np.exp(np.log(kg).mean())), "median_required_k": float(np.median(kg)),
                          "t_ci95_geometric_mean_k": [float(k0 * math.exp(lk.mean() - stats.t.ppf(.975, G - 1) * gm_se)),
                                                      float(k0 * math.exp(lk.mean() + stats.t.ppf(.975, G - 1) * gm_se))],
                          "t_test_ln_k_vs_ln_k0": {"t": float(tt.statistic), "df": G - 1, "p": float(tt.pvalue)},
                          "sd_ln_k_cluster": float(np.log(kg).std(ddof=1)),
                          "n_clusters_ours_below_obs": int((k0 * b < a).sum()), "n_clusters_published_below_obs": int((p < a).sum()),
                          "sign_test_p_ours_low": float(stats.binomtest(int((k0 * b < a).sum()), G, 0.5).pvalue)}
    eo, ep = np.abs(np.log(k0 * b / a)), np.abs(np.log(p / a))
    q = p.sum() / (k0 * b.sum())
    thr = 1 / math.sqrt(q)
    th, se = math.log(ours["point"]), ours["jackknife_se_log"]
    o["exact_signflip_p"] = {
        "H0_k_equals_k0__cluster_log_ratios": signflip(lk),
        "H0_k_equals_k0__flux_weighted_scores": signflip(a - k0 * b),
        "H0_published_unbiased__cluster_log_ratios": signflip(np.log(p / a)),
        "H0_published_unbiased__flux_weighted_scores": signflip(a - p),
        "H0_equal_abs_log_error__paired_cluster_log_errors": signflip(eo - ep)}
    o["which_term_closer"] = {"published_over_ours_pooled": q, "n_clusters_published_closer": int((ep < eo).sum()),
                              "sign_test_p": float(stats.binomtest(int((ep < eo).sum()), G, 0.5).pvalue),
                              "mean_abs_log_error_ours": float(eo.mean()), "mean_abs_log_error_published": float(ep.mean()),
                              "pooled_event_published_closer_is_ours_ratio_below": thr,
                              "jackknife_t_ci95_ours_excludes_that_value": bool(not (ours["jackknife_t_ci95"][0] <= thr <= ours["jackknife_t_ci95"][1])),
                              "t_p_two_sided_H0_ours_equals_that_value": float(2 * stats.t.sf(abs((th - math.log(thr)) / se), G - 1))}
    # leave-one-cluster-out influence
    infl = {}
    for i, name in enumerate(A.index):
        kp = np.arange(G) != i
        kr = a[kp].sum() / b[kp].sum()
        infl[name] = {"site_years": int((U.cluster[mask] == name).sum()), "share_of_sum_annual": float(a[i] / a.sum()), "D_days": float(U.D[mask & (U.cluster == name).values].mean()),
                      "cluster_required_k": float(kg[i]), "cluster_eff_season_days": float(kg[i] * U.D[mask & (U.cluster == name).values].mean()),
                      "cluster_ours_over_obs": float(k0 * b[i] / a[i]), "cluster_published_over_obs": float(p[i] / a[i]),
                      "required_k_without": float(kr), "change_in_required_k_pct": float(100 * (kr / (a.sum() / b.sum()) - 1)),
                      "ours_over_obs_without": float(k0 / kr), "published_over_obs_without": float(p[kp].sum() / a[kp].sum())}
        if G - 1 >= 3:
            r2 = ratio_block(a[kp], b[kp], "")
            infl[name]["required_k_without_jackknife_t_ci95"] = r2["jackknife_t_ci95"]
            infl[name]["signflip_p_k0_scores_without"] = signflip(a[kp] - k0 * b[kp])
    o["leave_one_cluster_out"] = infl
    return o


OUT["a_small_cluster_inference"] = {"k0": k0, "method": "clusters = towers within 10 km (single linkage); statistic = ratio of sums over site-years; "
                                    "jackknife = delete one cluster, se on the log ratio, t(G-1); CR2 = bias-reduced linearisation of the weighted mean of cluster ratios "
                                    "with Satterthwaite df under (i) equal cluster variances and (ii) variance inverse to weight (the smaller df is used); "
                                    "sign-flip = all 2^G sign vectors, statistic |sum|",
                                    "windows": {"b": "ABCFlux Tier1 chamber rows per month", "d": "share of BAWLD-CH4 chamber records sampling each month"}}
for gname, mask in GROUPS.items():
    OUT["a_small_cluster_inference"][gname] = {w: part_a(mask, w, gname) for w in WIN}

# budget consequence of the required k with small-sample intervals
e19 = json.load(open(os.path.join(RES, "e19_budget.json")))
rates = np.array([e19["point_estimates"]["record"]["rates"][c] for c in BCLS])
AC = cells[["A_" + c for c in BCLS]].values; Dc = cells["D0"].values
by_class0 = (AC * Dc[:, None]).sum(0) * rates * k0 / 1e15
base_tot = float(by_class0.sum())
assert abs(base_tot - e19["point_estimates"]["record"]["total_Tg"]) < 1e-6, base_tot
pf_Tg, npf_Tg = float(by_class0[3:].sum()), float(by_class0[:3].sum())
bc = {"reproduced_e19_point_total_Tg": base_tot, "permafrost_class_share_of_budget": pf_Tg / base_tot,
      "permafrost_class_share_of_tower_site_years": float(U.pf_class.mean()),
      "permafrost_class_share_of_tower_sum_annual": float(U.obs[U.pf_class].sum() / U.obs.sum())}
A9 = csum("obs", GROUPS["all"])
for w in WIN:
    ra = OUT["a_small_cluster_inference"]["all"][w]["required_k"]
    one = {"total_Tg": base_tot * ra["point"] / k0, "jackknife_t_ci95_Tg": [base_tot * x / k0 for x in ra["jackknife_t_ci95"]]}
    # composition-matched: class-group k, delete-one-cluster jackknife over the 9 clusters jointly
    def split(keep):
        m = np.isin(U.cluster.values, keep)
        kp_ = U.obs[m & U.pf_class.values].sum() / U["B_" + w][m & U.pf_class.values].sum()
        kn_ = U.obs[m & ~U.pf_class.values].sum() / U["B_" + w][m & ~U.pf_class.values].sum()
        return pf_Tg * kp_ / k0 + npf_Tg * kn_ / k0, kp_, kn_
    full = split(list(A9.index))
    jk = np.log([split([c for c in A9.index if c != d])[0] for d in A9.index])
    se = math.sqrt(8 / 9 * ((jk - jk.mean()) ** 2).sum())
    tq = stats.t.ppf(.975, 8)
    bc[w] = {"one_factor": one, "class_group_factors": {"total_Tg": full[0], "k_permafrost_classes": full[1], "k_nonpermafrost_classes": full[2],
                                                           "jackknife_t8_ci95_Tg": [full[0] * math.exp(-tq * se), full[0] * math.exp(tq * se)],
                                                           "note": "non-permafrost factor rests on 3 clusters; the interval is wide for that reason"}}
OUT["a_budget_consequence"] = bc

# =============================================================== b. tower air temperature audit
MN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
rows = []
for i in range(N):
    ta, wc = TA[i], W[i]
    n = int(np.isfinite(ta).sum())
    r = {"site_reference": U.ref[i], "year": int(U.year[i]), "cluster": U.cluster[i], "lat": float(U.lat[i]), "n_tair_months": n, "D_worldclim": float(U.D[i])}
    fl = []
    if n < 12:
        fl.append("incomplete")
    if n >= 6:
        an = ta - wc
        ok = np.isfinite(an)
        warm = ok & np.isin(np.arange(12), [4, 5, 6, 7, 8, 9])
        r.update({"mean_anomaly_C": float(np.nanmean(an)), "max_abs_anomaly_C": float(np.nanmax(np.abs(an))),
                  "month_of_max_abs_anomaly": MN[int(np.nanargmax(np.abs(an)))], "may_oct_mean_anomaly_C": float(an[warm].mean()) if warm.any() else None,
                  "may_oct_max_abs_anomaly_C": float(np.abs(an[warm]).max()) if warm.any() else None,
                  "amplitude_ratio_tair_over_wc": float((np.nanmax(ta) - np.nanmin(ta)) / (wc.max() - wc.min())),
                  "warmest_month_tair": MN[int(np.nanargmax(ta))], "warmest_month_wc": MN[int(np.argmax(wc))]})
        if np.nanmax(np.abs(ta)) > 60 or np.nanmean(ta) > 100:
            fl.append("unit")
        if n == 12:
            rms = {L: float(np.sqrt(np.mean((ta - np.roll(wc, L) - np.mean(ta - np.roll(wc, L))) ** 2))) for L in range(-3, 4)}
            best = min(rms, key=rms.get)
            r.update({"rms_about_mean_lag0_C": rms[0], "best_lag_months": int(best), "rms_about_mean_best_lag_C": rms[best],
                      "D_tair": float((MDAYS * (ta > 0)).sum()), "D_tair_minus_worldclim": float((MDAYS * (ta > 0)).sum() - U.D[i]),
                      "months_with_tair_within_1.5C_of_zero": [MN[m] for m in range(12) if abs(ta[m]) < 1.5]})
            if best != 0 and rms[0] > 3 and rms[best] < 0.6 * rms[0]:
                fl.append("phase")
            if r["amplitude_ratio_tair_over_wc"] < 0.6 or r["amplitude_ratio_tair_over_wc"] > 1.5:
                fl.append("amplitude")
        if warm.any() and (np.abs(an[warm]).max() > 6 or abs(an[warm].mean()) > 4):
            fl.append("warm_season_implausible")
        if np.nanmax(np.abs(an)) > 12:
            fl.append("monthly_anomaly_gt12C")
        if fl and fl != ["incomplete"]:
            r["tair_monthly_C"] = [None if not np.isfinite(x) else round(float(x), 1) for x in ta]
            r["worldclim_monthly_C"] = [round(float(x), 1) for x in wc]
    r["tflags"] = fl
    r["severity"] = ("hard" if ("phase" in fl or "unit" in fl or "monthly_anomaly_gt12C" in fl or abs(r.get("mean_anomaly_C", 0)) > 6) else
                     "soft" if any(x != "incomplete" for x in fl) else "none")
    rows.append(r)
TB = pd.DataFrame(rows)
bad = TB[TB["tflags"].map(lambda f: any(x not in ("incomplete",) for x in f))]
comp = TB[TB["n_tair_months"] == 12]
dspread = comp.groupby("cluster")["D_tair"].agg(["min", "max", "count"])
OUT["b_tair_audit"] = {
    "rule": "anomaly = tower monthly tair minus WorldClim 1970-2000 normal at the tower pixel. Flags: unit (|T| > 60 or mean > 100); "
            "phase (best circular lag of the normal in -3..3 months is not 0, rms about the mean offset > 3 C at lag 0 and < 0.6 of it at the best lag); "
            "amplitude (annual range < 0.6 or > 1.5 of the normal's); warm_season_implausible (May-Oct: any |anomaly| > 6 C or mean |anomaly| > 4 C); "
            "monthly_anomaly_gt12C. Thresholds allow for the 1-3 C warming since the normal period.",
    "n_site_years": N, "n_tair_complete": int((TB.n_tair_months == 12).sum()), "n_tair_absent": int((TB.n_tair_months == 0).sum()),
    "n_tair_partial": int(((TB.n_tair_months > 0) & (TB.n_tair_months < 12)).sum()),
    "n_site_years_flagged": int(len(bad)), "n_hard": int((TB.severity == "hard").sum()), "n_soft": int((TB.severity == "soft").sum()),
    "hard_flag_towers": sorted(set(TB.site_reference[TB.severity == "hard"])),
    "severity_rule": "hard = phase shift, unit error, a monthly anomaly above 12 C, or a mean annual anomaly above 6 C; soft = warm-season rule only (can be a real warm month)", "flagged": [f"{a} {b}: {','.join(c)}" for a, b, c in zip(bad.site_reference, bad.year, bad.tflags)],
    "flag_counts": pd.Series([x for f in TB.tflags for x in f]).value_counts().to_dict(),
    "flagged_share_of_tair_complete_sum_annual": float(U.obs[[i for i in range(N) if i in set(bad.index) and TB.n_tair_months[i] == 12]].sum() / U.obs[(TB.n_tair_months == 12).values].sum()),
    "complete_site_years_with_D_tair_ne_worldclim": int((comp.D_tair_minus_worldclim != 0).sum()),
    "median_D_tair_minus_worldclim_days": float(comp.D_tair_minus_worldclim.median()),
    "unflagged_complete": {"n": int(len(comp.drop(bad.index, errors="ignore"))),
                           "median_mean_anomaly_C": float(comp.drop(bad.index, errors="ignore").mean_anomaly_C.median()),
                           "n_D_changed": int((comp.drop(bad.index, errors="ignore").D_tair_minus_worldclim != 0).sum()),
                           "n_D_changed_by_month_within_1.5C_of_zero": int(sum(1 for _, x in comp.drop(bad.index, errors="ignore").iterrows()
                                                                             if x.D_tair_minus_worldclim != 0 and len(x["months_with_tair_within_1.5C_of_zero"]) > 0))},
    "D_tair_range_within_cluster_days": {k: [float(v["min"]), float(v["max"]), int(v["count"])] for k, v in dspread.iterrows()},
    "site_years": rnd(json.loads(TB.to_json(orient="records")), 2)}

# =============================================================== c. functional form
def ols(X, y):
    XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ y; e = y - X @ b
    df = len(y) - X.shape[1]
    s2 = e @ e / df if df > 0 else np.nan
    return b, np.sqrt(np.diag(XtX) * s2), df


def cluster_table(mask, w, drop=()):
    g = U[mask & ~U.cluster.isin(drop).values].groupby("cluster")
    t = pd.DataFrame({"A": g["obs"].sum(), "M": g["mean_" + w].sum() / 1000, "MD": g["B_" + w].sum(), "pf": g["pf_class"].mean(), "n": g["obs"].size()})
    t["D"] = t["MD"] / t["M"]                                             # flux-weighted D of the cluster (towers of a cluster share one D here)
    t["S"] = t["A"] / t["M"]                                              # effective season, days
    return t


PERM9 = None
def perm_p(x, y):
    """exact permutation p for the slope of y on x (all G! orders for G <= 9)"""
    global PERM9
    G = len(x)
    if G > 9:
        return None
    P = np.array(list(itertools.permutations(range(G))))
    xc = x - x.mean()
    s = (y[P] * xc[None, :]).sum(1)
    return float((np.abs(s) >= abs((y * xc).sum()) - 1e-12).mean())


def form_fit(t):
    G = len(t); x = np.log(t["D"].values); y = np.log(t["S"].values)
    X = np.column_stack([np.ones(G), x])
    b, se, df = ols(X, y)
    jb = np.array([ols(X[np.arange(G) != i], y[np.arange(G) != i])[0] for i in range(G)])
    sej = np.sqrt((G - 1) / G * ((jb - jb.mean(0)) ** 2).sum(0))
    tq = stats.t.ppf(.975, df)
    o = {"G": G, "distinct_D_values": sorted(set(np.round(t["D"].values, 1))), "beta": float(b[1]), "intercept": float(b[0]),
         "se_classical": float(se[1]), "se_jackknife": float(sej[1]), "df": int(df),
         "ci95_jackknife_t": [float(b[1] - tq * sej[1]), float(b[1] + tq * sej[1])],
         "p_beta_eq_1_jackknife_t": float(2 * stats.t.sf(abs((b[1] - 1) / sej[1]), df)), "p_beta_eq_0_jackknife_t": float(2 * stats.t.sf(abs(b[1] / sej[1]), df)),
         "p_beta_eq_1_classical_t": float(2 * stats.t.sf(abs((b[1] - 1) / se[1]), df)), "p_beta_eq_0_classical_t": float(2 * stats.t.sf(abs(b[1] / se[1]), df)),
         "p_beta_eq_1_exact_permutation": perm_p(x, y - x), "p_beta_eq_0_exact_permutation": perm_p(x, y),
         "residual_sd_ln_S": float(np.sqrt(((y - X @ b) ** 2).sum() / df)), "sd_ln_S_constant_model": float(y.std(ddof=1)), "sd_ln_k_proportional_model": float((y - x).std(ddof=1)),
         "geometric_mean_S_days": float(np.exp(y.mean())), "median_S_days": float(np.median(t["S"])), "flux_weighted_S_days": float(t["A"].sum() / t["M"].sum())}
    if t["pf"].nunique() > 1 and G >= 5:
        X3 = np.column_stack([X, (t["pf"].values > 0.5).astype(float)])
        b3, se3, df3 = ols(X3, y)
        jb3 = np.array([ols(X3[np.arange(G) != i], y[np.arange(G) != i])[0] for i in range(G)])
        sej3 = np.sqrt((G - 1) / G * ((jb3 - jb3.mean(0)) ** 2).sum(0))
        Xp = np.column_stack([np.ones(G), X3[:, 2]]); bp, sep, dfp = ols(Xp, y - x)
        o["permafrost_dummy_given_lnD"] = {"coef": float(b3[2]), "se_classical": float(se3[2]), "se_jackknife": float(sej3[2]), "df": int(df3),
                                           "p_classical_t": float(2 * stats.t.sf(abs(b3[2] / se3[2]), df3)), "p_jackknife_t": float(2 * stats.t.sf(abs(b3[2] / sej3[2]), df3)),
                                           "beta_lnD_in_same_model": float(b3[1]), "se_beta_classical": float(se3[1])}
        o["permafrost_dummy_in_k_times_D_model"] = {"coef_ln_k_ratio": float(bp[1]), "k_ratio_pf_over_nonpf": float(math.exp(bp[1])), "se_classical": float(sep[1]), "df": int(dfp),
                                                    "p_classical_t": float(2 * stats.t.sf(abs(bp[1] / sep[1]), dfp))}
    return o


def flux_weighted_form(mask, w, drop=()):
    m = mask & ~U.cluster.isin(drop).values
    a, mm, d = U.obs.values[m], U["mean_" + w].values[m] / 1000, U.D.values[m]
    c_of = lambda b: a.sum() / (mm * d ** b).sum()
    g = lambda b: ((a - c_of(b) * mm * d ** b) * np.log(d)).sum()
    try:
        b = optimize.brentq(g, -4, 5)
        return float(b), float(c_of(b))
    except ValueError:
        return None, None


def budget(fD):
    """Tg per class for a season function of cell D (days); cells with D = 0 emit nothing in every form"""
    s = np.where(Dc > 0, fD(np.maximum(Dc, 1e-9)), 0.0)
    return (AC * s[:, None]).sum(0) * rates / 1e15


LATB = {"45-60N": (cells.lat < 60).values, "60-70N": ((cells.lat >= 60) & (cells.lat < 70)).values, "70N+": (cells.lat >= 70).values}
def budget_lat(fD):
    s = np.where(Dc > 0, fD(np.maximum(Dc, 1e-9)), 0.0)
    return {k: float(((AC[m] * s[m, None]).sum(0) * rates).sum() / 1e15) for k, m in LATB.items()}


wAD = (AC * rates[None, :]).sum(1)                                         # rate-weighted wetland area of each cell
wshare = lambda m: float((wAD * Dc)[m].sum() / (wAD * Dc).sum())
Dmin, Dmax = float(U.D.min()), float(U.D.max())
C = {"model": "ln S = a + beta ln D per site cluster, S = sum(annual) / sum(window mean) in days; beta = 1 is k x D (proportional), beta = 0 a constant effective season",
     "tower_D_range_days": [Dmin, Dmax], "cell_D_area_rate_weighted_mean_days": float((wAD * Dc).sum() / wAD.sum()),
     "share_of_k0_budget_in_cells_with_D_below_tower_range": wshare(Dc < Dmin), "share_inside_tower_range": wshare((Dc >= Dmin) & (Dc <= Dmax)),
     "share_above_tower_range": wshare(Dc > Dmax), "baseline_k0_times_D_Tg": base_tot, "baseline_by_lat_band_Tg": budget_lat(lambda D: k0 * D)}
YKD = [c for c in U.cluster.unique() if c.startswith("YKD")]
SWE = [c for c in U.cluster.unique() if c.startswith("Halmyran")]
for w in WIN:
    cw = {}
    for tag, drop in [("all_9_clusters", ()), ("without_YKD", tuple(YKD)), ("without_Swedish_fen_cluster", tuple(SWE))]:
        t = cluster_table(GROUPS["all"], w, drop)
        fit = form_fit(t)
        fb, fc = flux_weighted_form(GROUPS["all"], w, drop)
        fit["flux_weighted_beta"], fit["flux_weighted_c"] = fb, fc
        if tag == "all_9_clusters":
            fit["clusters"] = {k: {"D": float(v.D), "S_days": float(v.S), "k": float(v.S / v.D), "site_years": int(v.n), "permafrost_class": bool(v.pf > 0.5)} for k, v in t.iterrows()}
            # site-year level regression with cluster jackknife (positive annual sums only)
            m = (U.obs > 0).values
            xs, ys = np.log(U.D.values[m]), np.log((U.obs / U["mean_" + w] * 1000).values[m]); cl = U.cluster.values[m]
            Xs = np.column_stack([np.ones(m.sum()), xs]); bs = ols(Xs, ys)[0]
            jb = np.array([ols(Xs[cl != c], ys[cl != c])[0] for c in np.unique(cl)]); Gc = len(jb)
            sej = np.sqrt((Gc - 1) / Gc * ((jb - jb.mean(0)) ** 2).sum(0)); tq = stats.t.ppf(.975, Gc - 1)
            fit["site_year_level"] = {"n": int(m.sum()), "n_dropped_nonpositive_annual": int((~m).sum()), "beta": float(bs[1]), "se_cluster_jackknife": float(sej[1]),
                                      "ci95_t": [float(bs[1] - tq * sej[1]), float(bs[1] + tq * sej[1])],
                                      "p_beta_eq_1": float(2 * stats.t.sf(abs((bs[1] - 1) / sej[1]), Gc - 1)), "p_beta_eq_0": float(2 * stats.t.sf(abs(bs[1] / sej[1]), Gc - 1))}
        # budgets under each form, with delete-one-cluster jackknife t intervals
        def forms(tt, fbc):
            x, y = np.log(tt["D"].values), np.log(tt["S"].values)
            b = ols(np.column_stack([np.ones(len(tt)), x]), y)[0]
            kreq = tt["A"].sum() / tt["MD"].sum(); Sfw = tt["A"].sum() / tt["M"].sum(); Sgm = float(np.exp(y.mean())); Smed = float(np.median(tt["S"]))
            f = {"one_factor_k_times_D": lambda D: kreq * D, "constant_S_flux_weighted": lambda D: Sfw + 0 * D, "constant_S_cluster_geometric_mean": lambda D: Sgm + 0 * D,
                 "constant_S_cluster_median": lambda D: Smed + 0 * D,
                 "fitted_power_law": lambda D: np.exp(b[0]) * D ** b[1],
                 "fitted_power_law_D_clamped_to_tower_range": lambda D: np.exp(b[0]) * np.clip(D, Dmin, Dmax) ** b[1],
                 "constant_S_gm_inside_tower_range_else_k0D": lambda D: np.where((D >= Dmin) & (D <= Dmax), Sgm, k0 * D)}
            if fbc[0] is not None:
                f["flux_weighted_power_law_D_clamped"] = lambda D: fbc[1] * np.clip(D, Dmin, Dmax) ** fbc[0]
            return f
        F0 = forms(t, (fb, fc))
        jk = []
        for dcl in t.index:
            t2 = t.drop(dcl)
            fb2 = flux_weighted_form(GROUPS["all"], w, tuple(drop) + (dcl,))
            jk.append({k: float(budget(f).sum()) for k, f in forms(t2, fb2).items()})
        G = len(t); tq = stats.t.ppf(.975, G - 1)
        bud = {}
        for kf, f in F0.items():
            tot = budget(f)
            vals = np.log([j[kf] for j in jk if kf in j])
            se = math.sqrt((len(vals) - 1) / len(vals) * ((vals - vals.mean()) ** 2).sum())
            bud[kf] = {"total_Tg": float(tot.sum()), "jackknife_t_ci95_Tg": [float(tot.sum() * math.exp(-tq * se)), float(tot.sum() * math.exp(tq * se))],
                       "over_k0_budget": float(tot.sum() / base_tot)}
            if tag == "all_9_clusters":
                bud[kf]["by_class_Tg"] = dict(zip(BCLS, map(float, tot))); bud[kf]["by_lat_band_Tg"] = budget_lat(f)
        fit["domain_budget_Tg"] = bud
        cw[tag] = fit
    # composition-matched constant season: class-group S from that group's clusters
    tp, tn = cluster_table(GROUPS["permafrost_classes"], w), cluster_table(GROUPS["nonpermafrost_classes"], w)
    comp_ = {}
    for nm, fn in [("flux_weighted", lambda t_: t_["A"].sum() / t_["M"].sum()), ("cluster_geometric_mean", lambda t_: float(np.exp(np.log(t_["S"]).mean())))]:
        sp, sn = fn(tp), fn(tn)
        s = np.where(Dc > 0, 1.0, 0.0)
        tot = (AC * s[:, None]).sum(0) * rates / 1e15 * np.array([sn, sn, sn, sp, sp])
        comp_[nm] = {"S_permafrost_classes_days": float(sp), "S_nonpermafrost_classes_days": float(sn), "total_Tg": float(tot.sum())}
    cw["class_group_constant_S"] = comp_
    cw["permafrost_group_6_clusters"] = form_fit(tp)
    C[w] = cw
OUT["c_functional_form"] = C

# =============================================================== d. Monte Carlo
rng = np.random.default_rng(20261207)
D_ = {}

# ---- d1: few-cluster intervals for a ratio of sums
td = cluster_table(GROUPS["all"], "d")
tau_obs = float(np.log(td["S"] / td["D"]).std(ddof=1)); sigB_obs = float(np.log(td["MD"] / td["n"]).std(ddof=1))
sizes = {"G9_observed_sizes": td["n"].values.astype(int), "G6_permafrost_sizes": cluster_table(GROUPS["permafrost_classes"], "d")["n"].values.astype(int),
         "G3_nonpermafrost_sizes": cluster_table(GROUPS["nonpermafrost_classes"], "d")["n"].values.astype(int), "G9_equal_sizes": np.full(9, 5),
         "G20_equal_sizes": np.full(20, 5)}
R1, B1, s_in = 4000, 999, 0.15


def sim_clusters(ng, tau, rho, heavy, rg, R):
    G = len(ng)
    zb = rg.standard_normal((R, G)); zk = rho * zb + math.sqrt(1 - rho ** 2) * rg.standard_normal((R, G))
    Bg = np.exp(sigB_obs * zb); kg = np.exp(tau * zk)
    if heavy:
        kg = kg * np.where(rg.random((R, G)) < 1 / 9, 2.0, 1.0)
    A = np.zeros((R, G)); B = np.zeros((R, G))
    for j, n in enumerate(ng):
        b = Bg[:, [j]] * np.exp(s_in * rg.standard_normal((R, n)))
        A[:, j] = (kg[:, [j]] * b * np.exp(s_in * rg.standard_normal((R, n)))).sum(1); B[:, j] = b.sum(1)
    return A, B


def run_d1(ng, tau, rho, heavy):
    At, Bt = sim_clusters(ng, tau, rho, heavy, np.random.default_rng(1), 400000)
    truth = math.log(At.sum() / Bt.sum())
    A, B = sim_clusters(ng, tau, rho, heavy, rng, R1); G = len(ng)
    th = np.log(A.sum(1) / B.sum(1))
    lo = np.log((A.sum(1, keepdims=True) - A) / (B.sum(1, keepdims=True) - B))
    se = np.sqrt((G - 1) / G * ((lo - lo.mean(1, keepdims=True)) ** 2).sum(1))
    tq = stats.t.ppf(.975, G - 1)
    cov = {"jackknife_t": [th - tq * se, th + tq * se], "jackknife_normal": [th - 1.96 * se, th + 1.96 * se]}
    pl, ph, share = np.zeros(R1), np.zeros(R1), np.zeros(R1)
    q = 1.18; thr = -0.5 * math.log(q)
    for i in range(R1):
        cnt = rng.multinomial(G, np.full(G, 1 / G), size=B1)
        bt = np.log((cnt @ A[i]) / (cnt @ B[i]))
        pl[i], ph[i] = np.percentile(bt, [2.5, 97.5])
        share[i] = (bt - truth + thr < thr).mean()       # after shifting the truth to the equal-distance point: share of resamples 'second term closer'
    cov["percentile_bootstrap"] = [pl, ph]
    # CR2 + Satterthwaite on the natural scale
    c = B / B.sum(1, keepdims=True); r = A / B; lin = (c * r).sum(1); V = (c ** 2 * (r - lin[:, None]) ** 2 / (1 - c)).sum(1)
    dfs = np.array([min(cr2_satt(A[i], B[i])[2:4]) for i in range(0, R1)])
    tqs = stats.t.ppf(.975, np.maximum(dfs, 1.0))
    cov["cr2_satterthwaite"] = [np.log(np.maximum(lin - tqs * np.sqrt(V), 1e-12)), np.log(lin + tqs * np.sqrt(V))]
    o = {"G": G, "tau": tau, "rho": rho, "one_in_nine_clusters_k_doubled": heavy, "truth_ratio": math.exp(truth), "median_satterthwaite_df": float(np.median(dfs))}
    for k, (l, h) in cov.items():
        o[k] = {"coverage95": float(((l <= truth) & (truth <= h)).mean()), "miss_truth_below_interval": float((truth < l).mean()), "miss_truth_above_interval": float((truth > h).mean()),
                "median_width_log": float(np.median(h - l))}
    if G <= 9:
        Sg = np.array(list(itertools.product([-1.0, 1.0], repeat=G)))
        sc_ = A - math.exp(truth) * B
        pv = (np.abs(sc_ @ Sg.T) >= np.abs(sc_.sum(1, keepdims=True)) - 1e-12).mean(1)
        o["exact_signflip_score_test_size_at_0.05"] = float((pv <= 0.05).mean())
    o["size_of_rule_share_closer_ge_0.975_or_le_0.025_under_equal_distance_null"] = float(((share >= 0.975) | (share <= 0.025)).mean())
    o["size_of_rule_share_closer_ge_0.99_one_sided"] = float((share >= 0.99).mean())
    return o


D_["d1_few_cluster_ratio_coverage"] = {"replicates": R1, "bootstrap_resamples": B1, "mc_se_of_coverage_near_0.95": round(math.sqrt(.95 * .05 / R1), 4),
                                       "dgp": "ln(cluster level) ~ N(0, sigma_B^2), ln k_cluster ~ N(0, tau^2), correlation rho between them; site-years within a cluster "
                                              "lognormal sd 0.15 on level and on k; statistic = ratio of sums; truth from 4e5 clusters sets",
                                       "sigma_B_from_window_d_cluster_means": sigB_obs, "tau_observed_window_d": tau_obs, "configs": {}}
for sname, ng in sizes.items():
    for tau, rho, heavy in [(round(tau_obs, 3), 0.0, False), (0.20, 0.0, False), (round(tau_obs, 3), -0.5, False), (0.20, 0.0, True)]:
        if sname in ("G9_equal_sizes", "G20_equal_sizes") and (rho != 0 or heavy):
            continue
        D_["d1_few_cluster_ratio_coverage"]["configs"][f"{sname}|tau={tau}|rho={rho}|heavy={int(heavy)}"] = run_d1(ng, tau, rho, heavy)

# ---- d2: bootstrap intervals for the rate x regional-transfer core of the budget, real design, synthetic fluxes
rec = pd.read_csv(os.path.join(ROOT, "data_mirror/canonical_records.csv"))
rec = rec[rec["Class"].isin(BCLS)].reset_index(drop=True)
assert len(rec) == 390
obs_means = rec.groupby("Class")["CH4Av"].mean().reindex(BCLS).values
assert np.allclose(obs_means, rates, rtol=1e-9), (obs_means, rates)
reg_of = np.array([cells["region"].values[np.argmin(hav(a, b, clat, clon))] for a, b in zip(rec["lat"], rec["lon"])])
ci = rec["Class"].map({c: i for i, c in enumerate(BCLS)}).values
bi = pd.factorize(rec["block"])[0]; nb = bi.max() + 1; nr = 390
OH = np.eye(5)[ci]                                                         # 390 x 5
regs = np.arange(10)
ADrc = np.array([[(AC[(cells.region == r).values, c] * Dc[(cells.region == r).values]).sum() for c in range(5)] for r in regs]) * k0 / 1e15   # Tg per (mg m-2 d-1)
cnt_rc = np.array([[((reg_of == r) & (ci == c)).sum() for c in range(5)] for r in regs])
e30 = json.load(open(os.path.join(RES, "e30_hierarchical_levels.json")))
beta = np.array([e30["beta"][c] for c in BCLS]); v_cl, v_cc, v_bl, v_e = e30["var_cluster"], e30["var_cluster_class"], e30["var_block"], e30["var_residual"]
L10 = math.log(10)
R2, B2 = 500, 400


def profiles(Fv):
    """held-out / training class mean for each region with >= 3 held-out and >= 5 training records of the class; floored at 0, centred to mean 1 per class"""
    P = np.full((10, 5), np.nan)
    for r in regs:
        te = reg_of == r
        for c in range(5):
            a, b = te & (ci == c), ~te & (ci == c)
            if a.sum() >= 3 and b.sum() >= 5 and Fv[b].mean() > 0:
                P[r, c] = max(Fv[a].mean(), 0) / Fv[b].mean()
    mu = np.array([np.nanmean(P[:, c]) if np.isfinite(P[:, c]).any() else 1.0 for c in range(5)])
    return P / np.where(mu > 0, mu, 1.0)


def wmedian(Fv, Wt):
    out = np.zeros((Wt.shape[0], 5))
    for c in range(5):
        idx = np.where(ci == c)[0]; o = idx[np.argsort(Fv[idx])]
        cw_ = np.cumsum(Wt[:, o], 1); half = cw_[:, -1:] / 2
        out[:, c] = Fv[o][np.minimum((cw_ < half).sum(1), len(o) - 1)]
    return out


def world(rho, scale, heavy, rg):
    u = rg.normal(0, math.sqrt(v_cl * scale), 10); wv = rg.normal(0, math.sqrt(v_cc * scale), (10, 5)); vb = rg.normal(0, math.sqrt(v_bl), nb)
    if heavy:
        e = rg.laplace(0, math.sqrt(v_e / 2.0), nr)                         # Laplace with the residual variance; E[10^e] is finite
    else:
        e = rg.normal(0, math.sqrt(v_e), nr)
    Fv = 10 ** (beta[ci] + u[reg_of] + wv[reg_of, ci] + vb[bi] + e) - 10
    ut = rho * u + math.sqrt(1 - rho ** 2) * rg.normal(0, math.sqrt(v_cl * scale), 10)
    wt = rho * wv + math.sqrt(1 - rho ** 2) * rg.normal(0, math.sqrt(v_cc * scale), (10, 5))
    if heavy:
        m = math.exp(L10 ** 2 * v_bl / 2) / (1 - (math.sqrt(v_e / 2.0) * L10) ** 2)
    else:
        m = math.exp(L10 ** 2 * (v_bl + v_e) / 2)
    truth = float((ADrc * (10 ** (beta[None, :] + ut[:, None] + wt) * m - 10)).sum())
    return Fv, truth


def estimators(Fv, rg):
    ADc = ADrc.sum(0)
    wb = rg.multinomial(nb, np.full(nb, 1 / nb), size=B2)[:, bi].astype(float)     # block bootstrap weights per record
    wr = rg.multinomial(nr, np.full(nr, 1 / nr), size=B2).astype(float)            # record bootstrap
    def cmeans(Wt, vals):
        den = Wt @ OH
        return np.where(den > 0, (Wt @ (OH * vals[:, None])) / np.maximum(den, 1e-12), (OH * vals[:, None]).sum(0) / OH.sum(0))
    pt = (OH * Fv[:, None]).sum(0) / OH.sum(0)
    out = {"arithmetic_record_bootstrap": (pt @ ADc, cmeans(wr, Fv) @ ADc), "arithmetic_block_bootstrap": (pt @ ADc, cmeans(wb, Fv) @ ADc)}
    P = profiles(Fv)
    pools = [P[np.isfinite(P[:, c]), c] for c in range(5)]
    j = rg.integers(0, 10, size=(B2, 10)); tf = P[j]                                # each region takes one unit's profile
    for c in range(5):
        fill = pools[c][rg.integers(0, len(pools[c]), size=(B2, 10))] if len(pools[c]) else np.ones((B2, 10))
        tf[:, :, c] = np.where(np.isfinite(tf[:, :, c]), tf[:, :, c], fill)
    rb = cmeans(wb, Fv)
    out["arithmetic_block_bootstrap_x_regional_transfer"] = (pt @ ADc, (ADrc[None, :, :] * rb[:, None, :] * tf).sum((1, 2)))
    out["regional_transfer_only"] = (pt @ ADc, (ADrc[None, :, :] * pt[None, None, :] * tf).sum((1, 2)))
    yl = np.log10(Fv + 10)
    out["backtransformed_log_mean_block_bootstrap"] = ((10 ** ((OH * yl[:, None]).sum(0) / OH.sum(0)) - 10) @ ADc, (10 ** cmeans(wb, yl) - 10) @ ADc)
    out["class_median_block_bootstrap"] = (wmedian(Fv, np.ones((1, nr)))[0] @ ADc, wmedian(Fv, wb) @ ADc)
    return out


d2 = {"replicates": R2, "bootstrap_resamples": B2, "mc_se_of_coverage_near_0.95": round(math.sqrt(.95 * .05 / R2), 3),
      "design": "390 wetland chamber records with their real class, block and region (region = region of the nearest BAWLD cell in e19_cells.csv); areas, D and k fixed; "
                "y = log10(F + 10) = beta_class + u_region + w_region,class + v_block + e with the E30 variance components; truth = sum over regions and classes of "
                "area x D x k x true regional arithmetic mean; rho = correlation between the effect of the sampled sites of a region and the regional truth",
      "note_on_heavy_tails": "a Student-t residual on the log10 scale has an infinite arithmetic mean after back-transformation (no moment generating function), "
                             "so a t3 or t4 scenario has no finite true budget unless the residuals are truncated; the heavy-tail case here uses Laplace residuals",
      "differences_from_e19": "own re-implementation; profiles from leave-one-region-out without the distance purge; no area, threshold or k draws (rate x transfer core only)",
      "records_per_region_class": cnt_rc.tolist(), "units_with_profile_per_class_real_data": np.isfinite(profiles(rec["CH4Av"].values)).sum(0).tolist(),
      "e19_units_per_class": [e19["transfer_profiles"]["geo"]["n_per_class"][c] for c in BCLS], "scenarios": {}}
# real-data check of the re-implementation against e19 component intervals
realE = estimators(rec["CH4Av"].values.astype(float), np.random.default_rng(7))
d2["real_data_reimplementation"] = {k: {"point_Tg": float(v[0]), "ci95_Tg": [float(x) for x in np.percentile(v[1], [2.5, 97.5])]} for k, v in realE.items()}
d2["real_data_e19_json"] = {"rates_only_ci95": e19["monte_carlo"]["rates_only"]["ci95"], "transfer_geo_regional_only_ci95": e19["monte_carlo"]["transfer_geo_regional_only"]["ci95"],
                            "rates_and_transfer_geo_regional_ci95": e19["monte_carlo"]["rates_and_transfer_geo_regional"]["ci95"]}
for sc, (rho, scale, heavy) in {"rho1_sampled_sites_equal_region": (1.0, 1.0, False), "rho0.5": (0.5, 1.0, False), "rho0_sites_uninformative_about_region": (0.0, 1.0, False),
                                "rho0.5_regional_variance_x2": (0.5, 2.0, False), "rho0.5_laplace_residuals": (0.5, 1.0, True)}.items():
    acc = {}
    for i in range(R2):
        Fv, truth = world(rho, scale, heavy, rng)
        for k, (pt, dr) in estimators(Fv, rng).items():
            lo, hi = np.percentile(dr, [2.5, 97.5])
            acc.setdefault(k, []).append((pt / truth, lo <= truth <= hi, truth < lo, truth > hi, (hi - lo) / truth))
    d2["scenarios"][sc] = {k: {"median_point_over_truth": float(np.median([x[0] for x in v])), "coverage95": float(np.mean([x[1] for x in v])),
                               "miss_truth_below_interval": float(np.mean([x[2] for x in v])), "miss_truth_above_interval": float(np.mean([x[3] for x in v])),
                               "median_width_over_truth": float(np.median([x[4] for x in v]))} for k, v in acc.items()}
D_["d2_budget_core_coverage"] = d2

# ---- d3: variance propagation on the log scale from the E19 component intervals
mc = e19["monte_carlo"]
lv = lambda k: (math.log(mc[k]["ci95"][1] / mc[k]["ci95"][0]) / 3.92) ** 2
D_["d3_variance_propagation_e19"] = {
    "log_variance_from_ci95": {k: lv(k) for k in ["rates_only", "areas_only", "season_k_only", "transfer_geo_regional_only", "rates_and_transfer_geo_regional", "all_no_transfer", "all_geo_regional"]},
    "rates_plus_transfer_sum_vs_joint": [lv("rates_only") + lv("transfer_geo_regional_only"), lv("rates_and_transfer_geo_regional")],
    "four_components_sum_vs_all_geo_regional": [lv("rates_only") + lv("areas_only") + lv("season_k_only") + lv("transfer_geo_regional_only"), lv("all_geo_regional")],
    "implied_ci95_from_sum_of_components_Tg": [mc["all_geo_regional"]["median"] * math.exp(s * 1.96 * math.sqrt(lv("rates_only") + lv("areas_only") + lv("season_k_only") + lv("transfer_geo_regional_only"))) for s in (-1, 1)],
    "all_geo_regional_ci95_Tg": mc["all_geo_regional"]["ci95"]}
OUT["d_monte_carlo"] = D_

path = os.path.join(RES, "check_r6_fable_independent.json")
with open(path, "w") as f:
    json.dump(rnd(OUT, 4), f, indent=1)
print("wrote", path, os.path.getsize(path), "bytes")
