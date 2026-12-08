#!/usr/bin/env python3
"""E39: small-cluster re-inference of E37, tower air-temperature audit, functional form of the season term, and full
Monte Carlo domain budgets for recalibrated season terms (round r6). ABCFlux v2: Tier 1 site-years only (the E37
publication set ec_main, 43 site-years, 17 towers, 9 site clusters); no Tier 2 value is read into any result.

Definitions are executed unchanged from code/e37_abcflux_season.py (above its "sets" marker) and code/e19_budget.py
(above its "# ---- Monte Carlo" marker); SHA-256 of both recorded. Interval machinery from code/e38_coverage_simulation.py
(intervals_all, the E38b-calibrated small-cluster methods).

1. E37 re-inference (windows b = ABCFlux Tier1 chamber-month weights, d = BAWLD-CH4 sampled months, a = JAS):
   ratio of sums of measured annual flux over mean x D (required k), our term (k0 x mean x D) and the published term;
   percentile interval (E37 bootstrap, reproduced exactly), the E38b-chosen method and the other small-cluster methods,
   exact 2^G sign-flip p-values (H0 our term unbiased: required k = 0.953; H0 published term unbiased; H0 both terms
   equally far from 1 given their pooled ratio), per-cluster table, cluster-equal summaries (median, geometric mean with
   t_{G-1} interval, sign test), tower-equal weighting, leave-one-cluster-out influence, without YKD, without
   site-years with >= 90 % gap-filled months.
2. Tower air temperature audit: ABCFlux `tair` vs WorldClim 2.1 normals vs TerraClimate v1.1 of the measurement year
   (ext/climate/towers_tc, code/e39_tc_towers.py); flags; season length D from TerraClimate (E40) and the E37 ratios
   recomputed with it.
3. Functional form: ln S = a + b ln D, S = annual / window mean (effective season, days). Proportional k x D (b = 1),
   constant effective season (b = 0), free power, capped min(D, Dmax). Cluster-level OLS with jackknife-t and the exact
   wild-cluster restricted (Rademacher, 2^G) test of b = 1 and b = 0; site-year OLS with CR2/Bell-McCaffrey;
   flux-weighted score fit (ratio-of-sums analogue); leave-one-cluster-out prediction of cluster annual sums for each form;
   permafrost indicator with and without ln D / cap; same on the 33 BAWLD-CH4 chamber k records and on the pooled
   location set of e33 (results/e33_annualisation_records.csv).
4. Full Monte Carlo domain budgets (NMC draws): block bootstrap of rates x regional geo level transfer x BAWLD areas x
   threshold 0-3 degC x season-term parameters (tower site clusters resampled, chamber k sites resampled), for
   V0 e19 baseline, V1 pooled tower k, V2 composition-matched split k (permafrost / non-permafrost classes),
   V3 constant effective season (towers; chamber k records), V4 power form c x D^b (flux-weighted, towers),
   V5 capped k x min(D, Dmax), V6 the published season term. Tower parameter draws are given raw (percentile cluster
   bootstrap) and, for the ratio parameters of V1-V3, small-sample adjusted: log deviations from the point value scaled by
   the width ratio of the E38b-chosen interval (bootstrap-t) to the percentile interval on the real clusters.
r6 addendum (key r6_addendum; E39_ADDENDUM_ONLY=1 merges it into the existing JSON without rerunning parts 1-4): CR2 + Satterthwaite
   (min df) intervals for the ratios, their coverage under the E38b data-generating process, and a screen of tower tair against the
   WorldClim normal for all 43 site-years.
Output: results/e39_season_functional_form.json, logs/e39_season_form.log.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, os, json, hashlib, datetime, importlib.util, warnings
warnings.filterwarnings("ignore")
ROOT = _p.ROOT; CODE = ROOT + "/code"; RESD = ROOT + "/results"
NMC = int(os.environ.get("E39_NMC", "10000"))
sys.path.insert(0, CODE)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def exec_above(src, mark, argv=None):
    s = open(src).read(); assert s.count(mark) == 1, (src, mark)
    ns = {"__name__": "defs_" + os.path.basename(src)}
    a0 = sys.argv
    if argv is not None:
        sys.argv = argv
    exec(compile(s.split(mark)[0], src, "exec"), ns)
    sys.argv = a0
    return ns


import numpy as np, pandas as pd
from scipy import stats
spec = importlib.util.spec_from_file_location("e38", CODE + "/e38_coverage_simulation.py"); e38 = importlib.util.module_from_spec(spec)
sys.argv_save = sys.argv; sys.argv = ["e38", "none"]; spec.loader.exec_module(e38); sys.argv = sys.argv_save

out = {"experiment": "E39 season term: small-cluster inference, tair audit, functional form, full-MC budgets (r6)",
       "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "sources": {f: sha(CODE + "/" + f) for f in ["e37_abcflux_season.py", "e19_budget.py", "e38_coverage_simulation.py", "e39_season_functional_form.py", "e39_tc_towers.py"]}}
E38 = json.load(open(RESD + "/e38_coverage_simulation.json"))
CHOSEN = E38["part_b"]["choice"]["chosen"]
out["e38b_choice"] = E38["part_b"]["choice"]
print("E38b chosen", CHOSEN, flush=True)

# ============================================================== E37 definitions (Tier 1 units only)
N37 = exec_above(CODE + "/e37_abcflux_season.py", "# ---------------------------------------------------------------- sets")
U = N37["U"]; F = N37["F"]; TA = N37["TA"]; TW = N37["TW"]; MEAN = N37["MEAN"]; OBS = N37["OBS"]; DD = N37["DD"]; GSD = N37["GSD"]
NGSa = N37["NGSa"]; K = N37["K"]; DAYS = N37["DAYS"]; Boot = N37["Boot"]; C2CH4 = N37["C2CH4"]
assert (U["tier"] == "Tier1").all()
ec = (U["flux_method"] == "EC").values; clean = (U["n_flag134"] == 0).values & (U["n_flag2"] == 0).values
far = (U["km_k_site_rule"] > 10).values; dom = U["in_domain"].values
MAIN = np.where(ec & clean & far & dom)[0]
assert len(MAIN) == 43, len(MAIN)
X = U.iloc[MAIN].reset_index(drop=True)
obs = OBS[MAIN]; clu = X["cluster"].values; pfc = X["cls"].isin(N37["PF_CLASSES"]).values
WINS = {"b": "w_abcflux_chamber", "d": "w_bawld_chamber", "a": "JAS"}
k0 = K[0.0]
T1J = json.load(open(RESD + "/e37_tier1.json"))["table"]
GROUPS = {"all": np.ones(43, bool), "permafrost_classes": pfc, "nonpermafrost_classes": ~pfc,
          "permafrost_reported_yes": (X["pf_reported"] == "Yes").values, "permafrost_reported_no": (X["pf_reported"] == "No").values}
gf_ok = (X["n_gf90"] == 0).values
ykd = X["cluster"].str.startswith("YKD").values
out["set"] = {"n_site_years": 43, "n_towers": int(X["site_reference"].nunique()), "n_clusters": int(X["cluster"].nunique()),
              "tier": X["tier"].value_counts().to_dict(), "clusters": X.groupby("cluster").size().to_dict()}


def csum(x, cl, sel, w=None):
    u = sorted(set(cl[sel])); w = np.ones(len(x)) if w is None else w
    return np.array([np.sum((x * w)[sel & (cl == v)]) for v in u]), u


def all_methods(A, B, seed):
    g = np.random.default_rng(seed)
    G = len(A)
    iv = e38.intervals_all(A, B, g, 2000)
    df = iv.pop("_bm_df")
    return {m: [float(v[0]), float(v[1])] for m, v in iv.items()}, float(df)


def sfp(A, B, R0):
    return e38.signflip_p(A, B, R0, e38.signs(len(A), np.random.default_rng(0)))


def ratio_block(sel, win, w=None, seed=39, tag=""):
    """required k, our and published ratios for site-years sel in window win"""
    m = MEAN[win][MAIN]; D = DD[("wc", 0.0)][MAIN]
    md = m * D / 1000; pO = k0 * md; pK = m * GSD["wc"][MAIN] * NGSa[MAIN] / 1000
    A, u = csum(obs, clu, sel, w); Bm, _ = csum(md, clu, sel, w); BK, _ = csum(pK, clu, sel, w)
    G = len(A)
    r = {"n_site_years": int(sel.sum()), "n_clusters": G, "required_k": float(A.sum() / Bm.sum()),
         "ours_ratio": float(k0 * Bm.sum() / A.sum()), "published_ratio": float(BK.sum() / A.sum()),
         "published_over_ours": float(BK.sum() / (k0 * Bm.sum()))}
    if G >= 3:
        mk, df = all_methods(A, Bm, seed)
        r["required_k_intervals"] = mk; r["bm_df"] = df
        r["required_k_chosen_method"] = {"method": CHOSEN, "ci95": mk[CHOSEN]}
        r["ours_ratio_chosen_method_ci95"] = [k0 / mk[CHOSEN][1] if mk[CHOSEN][1] > 0 else 0.0, k0 / mk[CHOSEN][0] if mk[CHOSEN][0] > 0 else float("inf")]
        mp, _ = all_methods(BK, A, seed + 1)
        r["published_ratio_intervals"] = mp
        r["published_ratio_chosen_method_ci95"] = mp[CHOSEN]
        r["ours_ratio_jackknife_t_ci95"] = [k0 / mk["jackknife_t"][1], k0 / mk["jackknife_t"][0]]
        rho = r["published_over_ours"]
        r["signflip_p"] = {"H0_ours_unbiased_required_k_eq_k0": sfp(A, Bm, k0), "H0_published_unbiased": sfp(BK, A, 1.0),
                           "H0_equally_far_ours_ratio_eq_1_over_sqrt_pub_over_ours": sfp(k0 * Bm, A, 1 / np.sqrt(rho)),
                           "min_attainable_two_sided": float(2 / 2 ** G), "exact_all_sign_vectors": bool(G <= 12)}
        kc = A / Bm; oc = k0 * Bm / A; pc = BK / A
        closer_pub = np.abs(np.log(np.where(pc > 0, pc, np.nan))) < np.abs(np.log(np.where(oc > 0, oc, np.nan)))
        r["per_cluster"] = [{"cluster": u[i], "n": int(((clu == u[i]) & sel).sum()), "share_of_annual_sum": float(A[i] / A.sum()),
                             "D0_wc": float(np.median(D[(clu == u[i]) & sel])), "required_k": float(kc[i]), "ours_ratio": float(oc[i]),
                             "published_ratio": float(pc[i]), "effective_season_days": float(kc[i] * np.median(D[(clu == u[i]) & sel])),
                             "published_closer": bool(closer_pub[i])} for i in range(G)]
        npos = int((kc > k0).sum()); npub = int(np.nansum(closer_pub))
        lk = np.log(kc[kc > 0]); tq = stats.t.ppf(0.975, len(lk) - 1)
        r["cluster_equal"] = {"n_clusters_required_k_above_k0": npos, "sign_test_p_two_sided": float(stats.binomtest(npos, G, 0.5).pvalue),
                              "n_clusters_published_closer": npub, "sign_test_published_closer_p": float(stats.binomtest(npub, G, 0.5).pvalue),
                              "median_required_k": float(np.median(kc)), "geomean_required_k": float(np.exp(lk.mean())),
                              "geomean_t_ci95": [float(np.exp(lk.mean() - tq * lk.std(ddof=1) / np.sqrt(len(lk)))), float(np.exp(lk.mean() + tq * lk.std(ddof=1) / np.sqrt(len(lk))))],
                              "t_test_ln_k_vs_ln_k0_p": float(stats.ttest_1samp(lk, np.log(k0)).pvalue),
                              "signflip_ln_k_vs_ln_k0_p": float(np.mean(np.abs(e38.signs(len(lk), np.random.default_rng(0)) @ (lk - np.log(k0))) >= abs((lk - np.log(k0)).sum()) - 1e-12)),
                              "ours_ratio_geomean": float(k0 / np.exp(lk.mean())), "published_ratio_geomean": float(np.exp(np.mean(np.log(pc[pc > 0]))))}
        r["leave_one_cluster_out"] = {u[i]: {"required_k": float((A.sum() - A[i]) / (Bm.sum() - Bm[i])), "ours_ratio": float(k0 * (Bm.sum() - Bm[i]) / (A.sum() - A[i])),
                                             "published_ratio": float((BK.sum() - BK[i]) / (A.sum() - A[i]))} for i in range(G)}
    return r


# ============================================================== r6 addendum (deterministic parts + its own RNG; added after the main run)
# (i) CR2 variance of the ratio of sums written as the weighted mean of cluster ratios (weights = cluster denominators), with
#     Satterthwaite df taken as the smaller of the df under equal cluster variances and under variances inverse to the weight
#     (Bell and McCaffrey 2002; the variant of code/check_r6_fable_independent.py, which reached nominal coverage in that check);
#     coverage of this interval under the E38b data-generating process (same configurations, new seed).
# (ii) tower air-temperature screen of all 43 site-years against the WorldClim 2.1 normal at the tower pixel, with the flag rules of
#     code/check_r6_fable_independent.py (phase shift, monthly anomaly > 12 C, mean anomaly > 6 C = hard).
# The main run's keys are not touched; E39_ADDENDUM_ONLY=1 computes only this block and merges it into the existing JSON.
def cr2_satt(Nu, De):
    Nu, De = np.asarray(Nu, float), np.asarray(De, float); G = len(Nu)
    c = De / De.sum(); r = Nu / De; th = float((c * r).sum()); e = r - th
    V = float((c ** 2 * e ** 2 / (1 - c)).sum())
    IH = np.eye(G) - np.outer(np.ones(G), c)
    Mq = IH.T @ np.diag(c ** 2 / (1 - c)) @ IH
    def dfo(Om):
        MO = Mq @ Om
        return float(np.trace(MO) ** 2 / np.trace(MO @ MO))
    dfh, dfw = dfo(np.eye(G)), dfo(np.diag(1 / c))
    dfm = max(min(dfh, dfw), 1.0); tq = stats.t.ppf(0.975, dfm); se = np.sqrt(V)
    return {"point": th, "se": float(se), "df_equal_variance": dfh, "df_variance_inverse_to_weight": dfw, "df_used": float(dfm),
            "ci95": [th - tq * se, th + tq * se], "kish_effective_clusters": float(1 / (c ** 2).sum()), "largest_cluster_weight": float(c.max())}


def addendum():
    A_ = {"note": "r6 addendum, computed after the main E39 run; main keys unchanged. CR2 + Satterthwaite (min df) on the natural scale; "
                  "ours_ratio interval = k0 / required-k bounds (upper bound infinite if the lower k bound is <= 0).",
          "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
          "code_sha256": sha(CODE + "/e39_season_functional_form.py")}
    D = DD[("wc", 0.0)][MAIN]
    grp = {"all": np.ones(43, bool), "permafrost_classes": pfc, "nonpermafrost_classes": ~pfc, "all_without_YKD": ~ykd}
    cr = {}
    for wk in ["b", "d"]:
        m = MEAN[WINS[wk]][MAIN]; md = m * D / 1000; pK = m * GSD["wc"][MAIN] * NGSa[MAIN] / 1000
        cr[wk] = {}
        for gname, sel in grp.items():
            A, _ = csum(obs, clu, sel); Bm, _ = csum(md, clu, sel); BK, _ = csum(pK, clu, sel)
            rk = cr2_satt(A, Bm); pb = cr2_satt(BK, A)
            lo, hi = rk["ci95"]
            cr[wk][gname] = {"G": len(A), "required_k": rk, "published_ratio": pb,
                             "ours_ratio_ci95": [k0 / hi, (k0 / lo) if lo > 0 else float("inf")]}
    A_["cr2_satterthwaite"] = cr
    # (i b) coverage under the E38b DGP
    sizes9 = sorted(X.groupby("cluster").size().tolist())
    szs = {9: sizes9, 6: sorted(X[pfc].groupby("cluster").size().tolist()), 5: sorted(X[(X["pf_reported"] == "Yes").values].groupby("cluster").size().tolist())}
    RB = int(os.environ.get("E39_ADD_R", "5000"))
    cfgs = [(G, tau, rho, mix, sB) for sB in [0.91, 1.2] for G in [5, 6, 9, 15, 30] for tau in [0.29, 0.20] for rho in [-0.5, 0.0, 0.5] for mix in [False, True]]
    ss = np.random.SeedSequence(3939).spawn(len(cfgs))
    def one_cfg(cfg, sd_):
        G, tau, rho, mix, sB = cfg
        g = np.random.default_rng(sd_); s = 0.15
        zB = g.standard_normal(10 ** 6); z = g.standard_normal(10 ** 6)
        lk = -tau ** 2 / 2 + rho * tau * zB + np.sqrt(1 - rho ** 2) * tau * z
        if mix:
            lk = np.where(g.random(10 ** 6) < 1 / 9, np.log(2.0), lk)
        Bv = np.exp(sB * zB); Rt = float(np.sum(np.exp(lk) * Bv) / np.sum(Bv))
        cov = []; dfs = []; below = []; above = []; wid = []
        for _ in range(RB):
            n = np.array(szs[G]) if G in szs else g.choice(sizes9, G)
            n = g.permutation(n)
            zb = g.standard_normal(G); zz = g.standard_normal(G)
            lkg = -tau ** 2 / 2 + rho * tau * zb + np.sqrt(1 - rho ** 2) * tau * zz
            if mix:
                lkg = np.where(g.random(G) < 1 / 9, np.log(2.0), lkg)
            Bg = np.exp(sB * zb); Aa = np.zeros(G); Bb = np.zeros(G)
            for j in range(G):
                b = Bg[j] * np.exp(g.normal(0, s, n[j])); a = np.exp(lkg[j]) * b * np.exp(g.normal(0, s, n[j]))
                Aa[j] = a.sum(); Bb[j] = b.sum()
            o = cr2_satt(Aa, Bb); lo, hi = o["ci95"]
            cov.append(lo <= Rt <= hi); below.append(Rt < lo); above.append(Rt > hi); dfs.append(o["df_used"]); wid.append(hi - lo)
        return {"G": G, "tau": tau, "rho": rho, "mixture": mix, "sB": sB, "coverage95": float(np.mean(cov)), "miss_below": float(np.mean(below)),
                "miss_above": float(np.mean(above)), "median_df": float(np.median(dfs)), "median_width_over_truth": float(np.median(wid) / Rt)}
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=min(int(os.environ.get("E39_NJ", "60")), len(cfgs)))(delayed(one_cfg)(c, s_) for c, s_ in zip(cfgs, ss))
    A_["cr2_satterthwaite_coverage_e38b_dgp"] = {
        "R": RB, "seed": 3939, "configs": res,
        "mean_coverage_by_G_sB": {f"G{G}|sB{sb}": float(np.mean([o["coverage95"] for o in res if o["G"] == G and o["sB"] == sb])) for G in [5, 6, 9, 15, 30] for sb in [0.91, 1.2]},
        "min_coverage_by_G_sB": {f"G{G}|sB{sb}": float(np.min([o["coverage95"] for o in res if o["G"] == G and o["sB"] == sb])) for G in [5, 6, 9, 15, 30] for sb in [0.91, 1.2]}}
    # (ii) tair screen against the WorldClim normal
    MN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rows = []
    for i in range(43):
        ta, wc = TA[MAIN][i], TW[MAIN][i]; n = int(np.isfinite(ta).sum()); fl = []
        r = {"site_reference": X["site_reference"][i], "year": int(X["year"][i]), "cluster": X["cluster"][i], "n_tair_months": n}
        if n < 12:
            fl.append("incomplete")
        if n >= 6:
            an = ta - wc; ok = np.isfinite(an); warm = ok & np.isin(np.arange(12), [4, 5, 6, 7, 8, 9])
            r.update({"mean_anomaly_C": float(np.nanmean(an)), "max_abs_anomaly_C": float(np.nanmax(np.abs(an))),
                      "month_of_max_abs_anomaly": MN[int(np.nanargmax(np.abs(an)))]})
            if np.nanmax(np.abs(ta)) > 60 or np.nanmean(ta) > 100:
                fl.append("unit")
            if n == 12:
                rms = {L: float(np.sqrt(np.mean((ta - np.roll(wc, L) - np.mean(ta - np.roll(wc, L))) ** 2))) for L in range(-3, 4)}
                best = min(rms, key=rms.get)
                r.update({"best_lag_months": int(best), "rms_about_mean_lag0_C": rms[0], "rms_about_mean_best_lag_C": rms[best],
                          "D_tair": float((DAYS * (ta > 0)).sum()), "D_worldclim": float((DAYS * (wc > 0)).sum())})
                if best != 0 and rms[0] > 3 and rms[best] < 0.6 * rms[0]:
                    fl.append("phase")
            if warm.any() and (np.abs(an[warm]).max() > 6 or abs(an[warm].mean()) > 4):
                fl.append("warm_season_implausible")
            if np.nanmax(np.abs(an)) > 12:
                fl.append("monthly_anomaly_gt12C")
        r["flags"] = fl
        r["severity"] = ("hard" if ("phase" in fl or "unit" in fl or "monthly_anomaly_gt12C" in fl or abs(r.get("mean_anomaly_C", 0)) > 6) else
                         "soft" if any(x != "incomplete" for x in fl) else "none")
        rows.append(r)
    hard = [r for r in rows if r["severity"] == "hard"]
    A_["tair_screen_worldclim"] = {
        "rule": "anomaly = tower monthly tair minus WorldClim 2.1 1970-2000 normal at the tower pixel; hard = phase shift (best lag in -3..3 not 0, "
                "rms about mean offset > 3 C at lag 0 and < 0.6 of it at the best lag), unit error, a monthly anomaly > 12 C, or mean anomaly > 6 C; "
                "soft = warm-season rule only (May-Oct max |anomaly| > 6 C or mean > 4 C)",
        "n_site_years": 43, "n_tair_complete": int(sum(r["n_tair_months"] == 12 for r in rows)),
        "n_tair_partial": int(sum(0 < r["n_tair_months"] < 12 for r in rows)), "n_tair_absent": int(sum(r["n_tair_months"] == 0 for r in rows)),
        "n_hard": len(hard), "hard_towers": sorted(set(r["site_reference"] for r in hard)),
        "hard_site_years": [f"{r['site_reference']} {r['year']}" for r in hard],
        "n_soft": int(sum(r["severity"] == "soft" for r in rows)), "soft_site_years": [f"{r['site_reference']} {r['year']}" for r in rows if r["severity"] == "soft"],
        "hard_mean_anomaly_C_range": [float(min(abs(r["mean_anomaly_C"]) for r in hard)), float(max(abs(r["mean_anomaly_C"]) for r in hard))] if hard else None,
        "site_years": rows}
    return A_


if os.environ.get("E39_ADDENDUM_ONLY") == "1":
    J = json.load(open(RESD + "/e39_season_functional_form.json"))
    J["r6_addendum"] = addendum()
    json.dump(J, open(RESD + "/e39_season_functional_form.json", "w"), indent=1, default=float)
    print("ADDENDUM", json.dumps({k: v for k, v in J["r6_addendum"].items() if k in ("cr2_satterthwaite",)})[:3000])
    print(json.dumps(J["r6_addendum"]["cr2_satterthwaite_coverage_e38b_dgp"]["mean_coverage_by_G_sB"]))
    print(json.dumps({k: v for k, v in J["r6_addendum"]["tair_screen_worldclim"].items() if k != "site_years"}))
    print("E39_ADDENDUM_DONE")
    sys.exit(0)

R1 = {}
for wk, win in WINS.items():
    R1[wk] = {}
    for gname, gm in GROUPS.items():
        R1[wk][gname] = ratio_block(gm, win)
    # percentile reproduction against e37_tier1 (same Boot draws)
    for gname in ["all", "permafrost_classes", "nonpermafrost_classes"]:
        sel = GROUPS[gname]
        if gname in T1J and win in T1J[gname]["windows"]:
            ref = T1J[gname]["windows"][win]["required_k"]
            assert abs(ref["sum_ratio"] - R1[wk][gname]["required_k"]) < 1e-9, (wk, gname)
            idx = MAIN[sel]; Bt = Boot(U["cluster"].values[idx], np.ones(len(idx)))
            md = MEAN[win][idx] * DD[("wc", 0.0)][idx] / 1000
            pt, bs = Bt.ratio(OBS[idx], md)
            R1[wk][gname]["required_k_percentile_e37"] = {"ci95": N37["ci"](bs) if Bt.n >= 5 else None, "e37_tier1_json": ref.get("ci95")}
            if ref.get("ci95") is not None:
                assert np.allclose(N37["ci"](bs), ref["ci95"]), (wk, gname)
    R1[wk]["all_without_YKD"] = ratio_block(~ykd, win)
    R1[wk]["permafrost_without_YKD"] = ratio_block(pfc & ~ykd, win)
    R1[wk]["all_gapfill_lt90"] = ratio_block(gf_ok, win)
    wt = 1.0 / X.groupby("site_reference")["year"].transform("size").values
    R1[wk]["all_equal_weight_per_tower"] = ratio_block(np.ones(43, bool), win, w=wt)
out["e37_reinference"] = R1
print("part1 done", json.dumps({w: [R1[w]["all"]["required_k"], R1[w]["all"]["required_k_chosen_method"], R1[w]["all"]["signflip_p"]] for w in WINS}), flush=True)

# ============================================================== 2. tair audit and TerraClimate season length
TC = pd.read_csv(ROOT + "/ext/climate/towers_tc/tc_towers_monthly.csv")
tcp = json.load(open(ROOT + "/ext/climate/towers_tc/provenance.json"))
TCm = np.full((43, 12), np.nan)
for i, r in X.iterrows():
    s = TC[(np.isclose(TC["lat"], r["lat"], rtol=0, atol=1e-4)) & (np.isclose(TC["lon"], r["lon"], rtol=0, atol=1e-4)) & (TC["year"] == r["year"])].sort_values("month")
    if len(s) == 12:
        TCm[i] = s["tmean"].values
TCclim = np.full((43, 12), np.nan)
for i, r in X.iterrows():
    s = TC[(np.isclose(TC["lat"], r["lat"], rtol=0, atol=1e-4)) & (np.isclose(TC["lon"], r["lon"], rtol=0, atol=1e-4)) & TC["year"].between(1970, 2000)]
    if len(s):
        TCclim[i] = s.groupby("month")["tmean"].mean().reindex(range(1, 13)).values
TAm = TA[MAIN]; TWm = TW[MAIN]
aud = []
for i in range(43):
    ta, tw, tc = TAm[i], TWm[i], TCm[i]
    rec = {"site_reference": X["site_reference"][i], "year": int(X["year"][i]), "cluster": X["cluster"][i], "n_tair": int(np.isfinite(ta).sum())}
    rec["tc_minus_wc_JJA"] = float(np.mean(tc[5:8] - tw[5:8])); rec["tc_minus_wc_annual"] = float(np.mean(tc - tw))
    rec["tc_1970_2000_minus_wc_annual"] = float(np.nanmean(TCclim[i] - tw))
    rec["D0_wc"] = float(np.where(tw > 0, DAYS, 0).sum()); rec["D0_tc_year"] = float(np.where(tc > 0, DAYS, 0).sum())
    if np.isfinite(ta).sum() == 12:
        d = ta - tc
        lags = {L: float(np.corrcoef(np.roll(ta, -L), tc)[0, 1]) for L in range(-3, 4)}
        bl = max(lags, key=lags.get)
        rec.update({"tair_minus_tc_JJA": float(np.mean(d[5:8])), "tair_minus_tc_max_abs": float(np.max(np.abs(d))), "tair_minus_tc_month_of_max": int(np.argmax(np.abs(d)) + 1),
                    "tair_minus_tc_rmse": float(np.sqrt(np.mean(d ** 2))), "best_lag_months_tair_vs_tc": int(bl), "corr_lag0": lags[0], "corr_best": lags[bl],
                    "tair_monthly": [round(float(x), 2) for x in ta], "tc_monthly": [round(float(x), 2) for x in tc], "wc_monthly": [round(float(x), 2) for x in tw],
                    "D0_tair": float(np.where(ta > 0, DAYS, 0).sum())})
        fl = []
        if abs(rec["tair_minus_tc_JJA"]) > 3: fl.append("JJA |tair - TC| > 3 C")
        if rec["tair_minus_tc_max_abs"] > 6: fl.append("a month |tair - TC| > 6 C")
        if bl != 0: fl.append(f"seasonal cycle shifted {bl} month(s)")
        if rec["D0_tair"] != rec["D0_tc_year"]: fl.append(f"D0 tair {rec['D0_tair']:.0f} vs TC {rec['D0_tc_year']:.0f} d")
        rec["flags"] = fl
    else:
        rec["flags"] = ["tair incomplete"]
    aud.append(rec)
AUD = pd.DataFrame(aud)
serious = AUD["flags"].map(lambda f: any(("> 3" in x) or ("> 6" in x) or ("shifted" in x) for x in f))
out["tair_audit"] = {"terraclimate": {"source": "TerraClimate v1.1 (ERA5 anomalies on WorldClim climatology), anonymous OPeNDAP, code/e39_tc_towers.py",
                                      "provenance": tcp, "n_site_years_with_tc": int(np.isfinite(TCm).all(1).sum())},
                     "n_site_years_tair_complete": int((AUD["n_tair"] == 12).sum()),
                     "n_flagged_serious": int(serious.sum()), "flagged_serious": AUD.loc[serious, ["site_reference", "year", "flags"]].values.tolist(),
                     "site_years": aud,
                     "summary": {"median_abs_tair_minus_tc_JJA_unflagged": float(AUD.loc[~serious & (AUD["n_tair"] == 12), "tair_minus_tc_JJA"].abs().median()),
                                 "median_tc_minus_wc_annual": float(AUD["tc_minus_wc_annual"].median()),
                                 "median_tc_1970_2000_minus_wc_annual": float(AUD["tc_1970_2000_minus_wc_annual"].median()),
                                 "n_D0_tc_ne_wc": int((AUD["D0_tc_year"] != AUD["D0_wc"]).sum()),
                                 "D0_tc_minus_wc_days": AUD["D0_tc_year"].sub(AUD["D0_wc"]).value_counts().sort_index().to_dict()}}
# E40: ratios with measurement-year TerraClimate season days
Dtc = np.where(TCm > 0, DAYS, 0).sum(1); gtc = 30.0 * np.minimum((TCm > 1).sum(1), 6)
E40 = {}
for wk, win in WINS.items():
    m = MEAN[win][MAIN]
    E40[wk] = {}
    for gname, gm in [("all", GROUPS["all"]), ("permafrost_classes", pfc), ("nonpermafrost_classes", ~pfc)]:
        A, u = csum(obs, clu, gm); Bt_, _ = csum(m * Dtc / 1000, clu, gm); BK, _ = csum(m * gtc * NGSa[MAIN] / 1000, clu, gm)
        Bw, _ = csum(m * DD[("wc", 0.0)][MAIN] / 1000, clu, gm)
        e = {"required_k_tc": float(A.sum() / Bt_.sum()), "ours_ratio_tc": float(k0 * Bt_.sum() / A.sum()), "published_ratio_tc": float(BK.sum() / A.sum()),
             "required_k_wc_same_units": float(A.sum() / Bw.sum()), "n_clusters": len(A)}
        if len(A) >= 3:
            mk, _ = all_methods(A, Bt_, 391)
            e["required_k_tc_chosen_ci95"] = mk[CHOSEN]; e["required_k_tc_jackknife_t_ci95"] = mk["jackknife_t"]
            e["signflip_p_H0_ours_unbiased"] = sfp(A, Bt_, k0)
        E40[wk][gname] = e
out["e40_terraclimate_season"] = E40
print("part2 done", out["tair_audit"]["n_flagged_serious"], json.dumps(E40["d"]["all"]), flush=True)

# ============================================================== 3. functional form
def wcr_test(y, x, b0, clusters=None, extra=None):
    """cluster-level regression y = a + b x (+ extra); exact wild restricted Rademacher test of b = b0 (2^G); jackknife-t"""
    G = len(y)
    Xm = np.c_[np.ones(G), x] if extra is None else np.c_[np.ones(G), x, extra]
    beta = np.linalg.lstsq(Xm, y, rcond=None)[0]
    # jackknife
    bj = np.array([np.linalg.lstsq(np.delete(Xm, i, 0), np.delete(y, i), rcond=None)[0][1] for i in range(G)])
    sej = np.sqrt((G - 1) / G * np.sum((bj - bj.mean()) ** 2)); p_ = Xm.shape[1]
    tq = stats.t.ppf(0.975, G - p_)
    # restricted fit
    yr = y - b0 * x
    Xr = np.delete(Xm, 1, 1); gr = np.linalg.lstsq(Xr, yr, rcond=None)[0]; er = yr - Xr @ gr; fr = Xr @ gr + b0 * x
    def tstat(yy):
        bb = np.linalg.lstsq(Xm, yy, rcond=None)[0]; e = yy - Xm @ bb
        XtXi = np.linalg.inv(Xm.T @ Xm); V = XtXi @ (Xm.T * e ** 2) @ Xm @ XtXi * G / (G - p_)
        return (bb[1] - b0) / np.sqrt(V[1, 1])
    t0 = tstat(y); S = e38.signs(G, np.random.default_rng(0))
    ts = np.array([tstat(fr + s * er) for s in S])
    p = float(np.mean(np.abs(ts) >= abs(t0) - 1e-12))
    return {"b": float(beta[1]), "a": float(beta[0]), **({"gamma": float(beta[2])} if extra is not None else {}),
            "jackknife_se": float(sej), "jackknife_t_ci95": [float(beta[1] - tq * sej), float(beta[1] + tq * sej)], "df": int(G - p_),
            "wcr_p": p, "jackknife_t_p": float(2 * stats.t.sf(abs((beta[1] - b0) / sej), G - p_)), "G": G}


def season_forms(win, sel, thr=0.0, Dsrc="wc", label=""):
    m = MEAN[win][MAIN]
    D = DD[(Dsrc, thr)][MAIN] if Dsrc in ("wc", "tair") else Dtc
    ok = sel & (obs > 0) & (D > 0) & (m > 0)
    S = obs * 1000 / m
    dfc = pd.DataFrame({"c": clu[ok], "lnS": np.log(S[ok]), "lnD": np.log(D[ok]), "pf": pfc[ok].astype(float), "A": obs[ok], "m": m[ok], "D": D[ok]})
    cg = dfc.groupby("c").agg(lnS=("lnS", "mean"), lnD=("lnD", "mean"), pf=("pf", "mean"), A=("A", "sum"))
    r = {"n_site_years": int(ok.sum()), "n_clusters": int(len(cg)), "n_site_years_dropped_nonpositive": int((sel & ~ok).sum())}
    r["cluster_level_b_test_b1"] = wcr_test(cg["lnS"].values, cg["lnD"].values, 1.0)
    r["cluster_level_b_test_b0"] = wcr_test(cg["lnS"].values, cg["lnD"].values, 0.0)
    r["cluster_level_with_pf"] = wcr_test(cg["lnS"].values, cg["lnD"].values, 0.0, extra=cg["pf"].values)
    # permafrost contrast without ln D (ln k = ln S - ln D on pf) and with ln D
    lk = cg["lnS"].values - cg["lnD"].values
    Xp = np.c_[np.ones(len(cg)), cg["pf"].values]; bp = np.linalg.lstsq(Xp, lk, rcond=None)[0]
    r["pf_contrast_in_ln_k_without_lnD"] = float(bp[1])
    r["pf_contrast_in_ln_S_given_lnD"] = r["cluster_level_with_pf"]["gamma"]
    # pf coefficient jackknife given ln D
    G = len(cg); Xf = np.c_[np.ones(G), cg["lnD"].values, cg["pf"].values]
    gj = np.array([np.linalg.lstsq(np.delete(Xf, i, 0), np.delete(cg["lnS"].values, i), rcond=None)[0][2] for i in range(G)])
    gpt = np.linalg.lstsq(Xf, cg["lnS"].values, rcond=None)[0][2]; sg = np.sqrt((G - 1) / G * np.sum((gj - gj.mean()) ** 2))
    r["pf_gamma_given_lnD_jackknife_t_ci95"] = [float(gpt - stats.t.ppf(0.975, G - 3) * sg), float(gpt + stats.t.ppf(0.975, G - 3) * sg)] if G > 3 else None
    gj2 = np.array([np.linalg.lstsq(np.delete(Xp, i, 0), np.delete(lk, i), rcond=None)[0][1] for i in range(G)])
    sg2 = np.sqrt((G - 1) / G * np.sum((gj2 - gj2.mean()) ** 2))
    r["pf_contrast_in_ln_k_without_lnD_jackknife_t_ci95"] = [float(bp[1] - stats.t.ppf(0.975, G - 2) * sg2), float(bp[1] + stats.t.ppf(0.975, G - 2) * sg2)]
    # site-year OLS with CR2 / BM df
    Xs = np.c_[np.ones(len(dfc)), dfc["lnD"].values]; ys = dfc["lnS"].values
    bs = np.linalg.lstsq(Xs, ys, rcond=None)[0]; es = ys - Xs @ bs
    XtXi = np.linalg.inv(Xs.T @ Xs); H = Xs @ XtXi @ Xs.T
    meat = np.zeros((2, 2)); cl_ = dfc["c"].values; Gs = []
    for v in pd.unique(cl_):
        ii = np.where(cl_ == v)[0]; Hg = H[np.ix_(ii, ii)]
        w_, V_ = np.linalg.eigh(np.eye(len(ii)) - Hg); Ag = V_ @ np.diag(np.where(w_ > 1e-10, w_ ** -0.5, 0)) @ V_.T
        ug = Xs[ii].T @ (Ag @ es[ii]); meat += np.outer(ug, ug); Gs.append(ii)
    Vcr2 = XtXi @ meat @ XtXi
    r["site_year_ols_cr2"] = {"b": float(bs[1]), "se_cr2": float(np.sqrt(Vcr2[1, 1])),
                              "t_b1": float((bs[1] - 1) / np.sqrt(Vcr2[1, 1])), "t_b0": float(bs[1] / np.sqrt(Vcr2[1, 1])), "df_G_minus_1": int(len(Gs) - 1),
                              "p_b1_tG1": float(2 * stats.t.sf(abs((bs[1] - 1) / np.sqrt(Vcr2[1, 1])), len(Gs) - 1)),
                              "p_b0_tG1": float(2 * stats.t.sf(abs(bs[1] / np.sqrt(Vcr2[1, 1])), len(Gs) - 1))}
    # flux-weighted fit and forms; LOCO prediction of cluster annual sums
    u = sorted(set(dfc["c"]))
    Acl = np.array([dfc.loc[dfc["c"] == v, "A"].sum() for v in u])
    def csm(f):
        return np.array([np.sum((dfc["m"] * f(dfc["D"]) / 1000)[dfc["c"] == v]) for v in u])
    bgrid = np.round(np.arange(-1.0, 2.0001, 0.01), 3); cgrid = np.arange(92, 366, 1.0)
    Bpow = np.array([csm(lambda D, b=b: D ** b) for b in bgrid]).T           # G x nb
    Lpow = np.array([np.array([np.sum((dfc["m"] * dfc["D"] ** b * np.log(dfc["D"]) / 1000)[dfc["c"] == v]) for v in u]) for b in bgrid]).T
    AL = np.array([np.sum((dfc["A"] * np.log(dfc["D"]))[dfc["c"] == v]) for v in u])
    Bcap = np.array([csm(lambda D, c=c: np.minimum(D, c)) for c in cgrid]).T
    Bconst = csm(lambda D: np.ones_like(D)); Bprop = csm(lambda D: D)
    def fit_pow(w):
        a = w @ Acl; bb = w @ Bpow; c = a / bb; sc = (w @ AL) - c * (w @ Lpow)
        j = np.where(np.diff(np.sign(sc)) != 0)[0]
        if len(j) == 0:
            jj = int(np.argmin(np.abs(sc))); return float(bgrid[jj]), float(c[jj])
        j = j[0]; f_ = sc[j] / (sc[j] - sc[j + 1]); b_ = bgrid[j] + f_ * (bgrid[j + 1] - bgrid[j])
        return float(b_), float(np.interp(b_, bgrid, c))
    def fit_cap(w):
        a = w @ Acl; bb = w @ Bcap; k_ = a / bb
        sse = ((Acl[:, None] - k_[None, :] * Bcap) ** 2 / Bcap * w[:, None]).sum(0)
        j = int(np.argmin(sse)); return float(cgrid[j]), float(k_[j])
    w1 = np.ones(len(u))
    bfw, cfw = fit_pow(w1); dmx, kcap = fit_cap(w1)
    r["flux_weighted_power"] = {"b": bfw, "c": cfw, "S_at_D_122_153_184_214": [float(cfw * D ** bfw) for D in (122, 153, 184, 214)]}
    r["capped"] = {"Dmax": dmx, "k": kcap}
    r["constant_effective_season_days"] = float(Acl.sum() / Bconst.sum())
    r["proportional_k"] = float(Acl.sum() / Bprop.sum())
    # jackknife of flux-weighted b
    bj = []
    for i in range(len(u)):
        w = w1.copy(); w[i] = 0; bj.append(fit_pow(w)[0])
    bj = np.array(bj); G = len(u); sej = np.sqrt((G - 1) / G * np.sum((bj - bj.mean()) ** 2))
    r["flux_weighted_power"]["jackknife_t_ci95"] = [float(bfw - stats.t.ppf(0.975, G - 2) * sej), float(bfw + stats.t.ppf(0.975, G - 2) * sej)]
    r["flux_weighted_power"]["loco_b"] = dict(zip(u, bj.round(4).tolist()))
    # LOCO: fit each form without cluster i, predict cluster i annual sum
    loco = {f: [] for f in ["proportional", "constant", "power", "capped", "published"]}
    BK = np.array([np.sum((dfc["m"] * 0 + 0)[dfc["c"] == v]) for v in u])
    for i in range(G):
        w = w1.copy(); w[i] = 0
        kp = (w @ Acl) / (w @ Bprop); loco["proportional"].append(np.log(kp * Bprop[i] / Acl[i]))
        sc_ = (w @ Acl) / (w @ Bconst); loco["constant"].append(np.log(sc_ * Bconst[i] / Acl[i]))
        b_, c_ = fit_pow(w); loco["power"].append(np.log(c_ * np.interp(b_, bgrid, Bpow[i]) / Acl[i]))
        d_, k_ = fit_cap(w); loco["capped"].append(np.log(k_ * Bcap[i, int(np.where(cgrid == d_)[0][0])] / Acl[i]))
    r["loco_log_error"] = {f: {"rmse": float(np.sqrt(np.mean(np.square(v)))), "mae": float(np.mean(np.abs(v))), "by_cluster": dict(zip(u, np.round(v, 4).tolist()))}
                           for f, v in loco.items() if len(v)}
    r["_internal"] = dict(u=u, Acl=Acl, Bpow=Bpow, Lpow=Lpow, AL=AL, Bcap=Bcap, Bconst=Bconst, Bprop=Bprop, bgrid=bgrid, cgrid=cgrid)
    return r


R3 = {}
INTERNAL = {}
for wk in ["b", "d", "a"]:
    win = WINS[wk]
    for lab, sel, thr, src in [("all", GROUPS["all"], 0.0, "wc"), ("without_YKD", ~ykd, 0.0, "wc"), ("gapfill_lt90", gf_ok, 0.0, "wc"),
                               ("thr1C", GROUPS["all"], 1.0, "wc"), ("thr2C", GROUPS["all"], 2.0, "wc"), ("thr3C", GROUPS["all"], 3.0, "wc"),
                               ("D_terraclimate_year", GROUPS["all"], 0.0, "tc")]:
        rr = season_forms(win, sel, thr, src)
        INTERNAL[(wk, lab)] = rr.pop("_internal")
        R3[f"{wk}|{lab}"] = rr
    print("form", wk, json.dumps({k: R3[f"{wk}|all"][k] for k in ["cluster_level_b_test_b1", "flux_weighted_power", "constant_effective_season_days", "loco_log_error"]}, default=float)[:1500], flush=True)
# chamber k records (BAWLD-CH4, the records behind k; in-sample for k) and the pooled location set of e33
N19 = exec_above(CODE + "/e19_budget.py", "# ---- Monte Carlo", argv=[CODE + "/e19_budget.py", "1"])
wsel = N19["wsel"]; kw = np.where(wsel)[0]
AN_ = N19["AN_"][kw]; AV_ = N19["AV_"][kw]; D_ = N19["DD_"][0.0][kw]; ks_ = N19["ksite"][kw]
okk = D_ > 0
dk = pd.DataFrame({"s": ks_[okk], "lnS": np.log(AN_[okk] * 1000 / AV_[okk]), "lnD": np.log(D_[okk]), "cls": [N19["ann_all"][i][5] for i in kw[okk]]})
dk["pf"] = dk["cls"].isin(["PermBog", "PermWet"]).astype(float)
cg = dk.groupby("s").agg(lnS=("lnS", "mean"), lnD=("lnD", "mean"), pf=("pf", "mean"))
R3["chamber_k_records"] = {"n_records": int(okk.sum()), "n_sites": int(len(cg)), "b_test_b1": wcr_test(cg["lnS"].values, cg["lnD"].values, 1.0),
                           "b_test_b0": wcr_test(cg["lnS"].values, cg["lnD"].values, 0.0), "with_pf": wcr_test(cg["lnS"].values, cg["lnD"].values, 0.0, extra=cg["pf"].values),
                           "constant_effective_season_days_ratio_of_sums": float(1000 * AN_[okk].sum() / AV_[okk].sum()), "note": "in-sample: these records define k"}
P33 = pd.read_csv(RESD + "/e33_annualisation_records.csv")
ORDER = {s: i for i, s in enumerate(["BAWLD chamber", "BAWLD tower", "Treat chamber", "Treat automatic chamber", "Treat tower", "FLUXNET-CH4 tower"])}
P33 = P33.assign(o=P33["src"].map(ORDER)); first = P33.sort_values("o").groupby("loc")["src"].first()
P33 = P33[P33["src"] == P33["loc"].map(first)]
L33 = P33.groupby("loc").agg(an=("an", "sum"), gs=("gs", "sum"), D0=("D0", "first"), perm=("perm", "first"), cont=("cont", "first"), km=("km_bawld_cell", "min")).reset_index()
L33 = L33[(L33["km"] <= 60) & (L33["D0"] > 0)]
for lab, sub in [("pooled_locations_in_domain", L33), ("pooled_locations_continuous_in_domain", L33[L33["cont"]])]:
    y = np.log(1000 * sub["an"].values / sub["gs"].values); x = np.log(sub["D0"].values)
    R3[lab] = {"n_locations": int(len(sub)), "b_test_b1": wcr_test(y, x, 1.0), "b_test_b0": wcr_test(y, x, 0.0),
               "with_pf": wcr_test(y, x, 0.0, extra=sub["perm"].astype(float).values),
               "note": "locations = 0.1 degree, one source per location (e33 rule), effective season 30-365 d; sign flips random 4096 when G > 12"}
out["functional_form"] = R3
print("part3 done", json.dumps({k: (R3[k]["b_test_b1"]["b"], R3[k]["b_test_b1"]["wcr_p"], R3[k]["b_test_b0"]["wcr_p"]) for k in ["chamber_k_records", "pooled_locations_in_domain"]}), flush=True)

# ============================================================== 4. full Monte Carlo budgets
ctx, ns = e38.build_context()
assert abs(ctx["grid_point_total"] - ctx["E_point"]) < 1e-6
THR = ctx["THR"]; ZG = ctx["ZG"]
A19, AL19, AH19, region = ns["A"], ns["AL"], ns["AH"], ns["region"]
Dt = {t: ns["season"](t) for t in THR}
UD = np.unique(np.concatenate([Dt[t] for t in THR]))
dix = {t: np.searchsorted(UD, Dt[t]) for t in THR}
ADd = np.zeros((4, len(ZG), 10, 5, len(UD)), dtype=np.float64)
for j, c in enumerate(e38.WETC):
    up = (AH19[c] - A19[c]) / 1.645; dn = (A19[c] - AL19[c]) / 1.645
    for zi, z in enumerate(ZG):
        a = np.maximum(A19[c] + z * (up if z >= 0 else dn), 0)
        for ti, t in enumerate(THR):
            ADd[ti, zi, :, j, :] = np.bincount(region * len(UD) + dix[t], weights=a, minlength=10 * len(UD)).reshape(10, len(UD))
gsd = np.nan_to_num(ns["gsd"], nan=0.0); NGSF = ns["NGSF"]
z0i = int(np.argmin(np.abs(ZG)))
AK0 = np.array([[np.sum((A19[c] * gsd * NGSF[c])[region == g]) for c in e38.WETC] for g in range(10)])
r_pt = ctx["r_point"]
# check: baseline point from the D-binned grid
base_pt = float((ADd[0, z0i] * UD[None, None, :]).sum(-1).__mul__(r_pt[None, :]).sum() * k0 / 1e15)
assert abs(base_pt - ctx["E_point"]) < 1e-6, (base_pt, ctx["E_point"])
out["budget_check_point_e19"] = [base_pt, ctx["E_point"]]


def AD_draw(ti, z):
    zc = np.clip(z, ZG[0], ZG[-1] - 1e-9); pos = (zc - ZG[0]) / 0.01; lo = np.floor(pos).astype(int); f = pos - lo
    o = np.empty((len(ti), 10, 5, len(UD)))
    for j in range(5):
        o[:, :, j, :] = ADd[ti, lo[:, j], :, j, :] * (1 - f[:, j, None, None]) + ADd[ti, lo[:, j] + 1, :, j, :] * f[:, j, None, None]
    return o


# tower cluster sums for each window and threshold (all, pf, npf)
u9 = sorted(set(clu)); G9 = len(u9); ci9 = np.array([u9.index(v) for v in clu])
def cs9(x, sel=None):
    sel = np.ones(43, bool) if sel is None else sel
    return np.bincount(ci9[sel], weights=x[sel], minlength=G9)
TW_ = {}
for wk in ["b", "d"]:
    m = MEAN[WINS[wk]][MAIN]
    TW_[wk] = {"A": cs9(obs), "Apf": cs9(obs, pfc), "Anp": cs9(obs, ~pfc), "Bm": cs9(m / 1000),
               "BD": np.array([cs9(m * DD[("wc", t)][MAIN] / 1000) for t in THR]),
               "BDpf": np.array([cs9(m * DD[("wc", t)][MAIN] / 1000, pfc) for t in THR]),
               "BDnp": np.array([cs9(m * DD[("wc", t)][MAIN] / 1000, ~pfc) for t in THR]),
               "Dsy": np.array([DD[("wc", t)][MAIN] for t in THR]), "m": m}
bgrid = np.round(np.arange(-1.0, 2.0001, 0.01), 3); cgrid = np.arange(92, 366, 1.0)
for wk in ["b", "d"]:
    T_ = TW_[wk]; m = T_["m"]
    T_["Bpow"] = np.array([[cs9(m * np.where(T_["Dsy"][ti] > 0, T_["Dsy"][ti], 1) ** b / 1000 * (T_["Dsy"][ti] > 0)) for b in bgrid] for ti in range(4)])  # 4 x nb x G
    T_["Lpow"] = np.array([[cs9(m * np.where(T_["Dsy"][ti] > 0, T_["Dsy"][ti], 1) ** b * np.log(np.where(T_["Dsy"][ti] > 0, T_["Dsy"][ti], 1)) / 1000) for b in bgrid] for ti in range(4)])
    T_["AL"] = np.array([cs9(obs * np.log(np.where(T_["Dsy"][ti] > 0, T_["Dsy"][ti], 1))) for ti in range(4)])
    T_["Bcap"] = np.array([[cs9(m * np.minimum(T_["Dsy"][ti], c) / 1000) for c in cgrid] for ti in range(4)])


def tower_params(wk, M, ti):
    """M: (n, G) cluster multiplicities; returns dict of season parameters per draw"""
    T_ = TW_[wk]; n = len(M)
    ti = np.full(n, ti, dtype=int) if np.ndim(ti) == 0 else np.asarray(ti, dtype=int)
    A = M @ T_["A"]
    k1 = A / np.einsum("ij,ij->i", M, T_["BD"][ti])
    kpf = (M @ T_["Apf"]) / np.einsum("ij,ij->i", M, T_["BDpf"][ti])
    knp = (M @ T_["Anp"]) / np.einsum("ij,ij->i", M, T_["BDnp"][ti])
    S = 1000 * 0 + A / (M @ T_["Bm"])  # constant effective season, days (mean in mg -> /1000 already in Bm)
    # power: per draw root of flux-weighted score
    bb = np.einsum("ij,ikj->ik", M, T_["Bpow"][ti])          # n x nb
    ll = np.einsum("ij,ikj->ik", M, T_["Lpow"][ti]); al = np.einsum("ij,ij->i", M, T_["AL"][ti])
    cc = A[:, None] / bb; sc = al[:, None] - cc * ll
    sg = np.sign(sc); ch = np.diff(sg, axis=1) != 0
    j = np.where(ch.any(1), ch.argmax(1), np.argmin(np.abs(sc), 1))
    j = np.minimum(j, len(bgrid) - 2)
    s0, s1 = sc[np.arange(n), j], sc[np.arange(n), j + 1]
    f = np.where(ch.any(1), s0 / np.where(s0 != s1, s0 - s1, 1), 0.0)
    bpow = bgrid[j] + f * (bgrid[j + 1] - bgrid[j])
    cpow = cc[np.arange(n), j] * (1 - f) + cc[np.arange(n), j + 1] * f
    # cap
    Bc = np.einsum("ij,ikj->ik", M, T_["Bcap"][ti]); kc = A[:, None] / Bc
    Bct = T_["Bcap"][ti]                                        # n x ncap x G
    SSE = np.zeros((n, len(cgrid)))
    for g in range(G9):
        bg = np.where(Bct[:, :, g] > 0, Bct[:, :, g], np.nan)
        SSE += np.nan_to_num(M[:, g, None] * (T_["A"][g] - kc * bg) ** 2 / bg)
    jc = SSE.argmin(1)
    return {"k1": k1, "kpf": kpf, "knp": knp, "S": S, "bpow": bpow, "cpow": cpow, "Dmax": cgrid[jc], "kcap": kc[np.arange(n), jc]}


def jack_factor(wk, ti=0):
    """t_{G-1} se_jackknife / (1.96 sd_bootstrap) per log parameter (small-sample adjustment of the tower draws)"""
    G = G9; eye = np.ones((G, G)) - np.eye(G)
    pj = tower_params(wk, eye, ti); p0 = tower_params(wk, np.ones((1, G)), ti)
    g = np.random.default_rng(3901); Mb = np.zeros((4000, G)); np.add.at(Mb, (np.repeat(np.arange(4000), G), g.integers(0, G, 4000 * G)), 1.0)
    pb = tower_params(wk, Mb, ti)
    fac = {}
    # ratio parameters: width ratio (log scale) of the E38b-chosen interval to the percentile interval on the real clusters
    T_ = TW_[wk]
    for k_, An, Bn, key in [("k1", T_["A"], T_["BD"][0], None), ("S", T_["A"], T_["Bm"], None), ("kpf", T_["Apf"], T_["BDpf"][0], "Apf"), ("knp", T_["Anp"], T_["BDnp"][0], "Anp")]:
        sel = (T_[key] > 0) if key else np.ones(G, bool)
        iv = e38.intervals_all(An[sel], Bn[sel], np.random.default_rng(3902), 2000)
        wc_ = np.log(iv[CHOSEN][1] / iv[CHOSEN][0]); wp_ = np.log(iv["percentile"][1] / iv["percentile"][0])
        fac[k_] = float(wc_ / wp_); fac[k_ + "_n_clusters"] = int(sel.sum())
        fac[k_ + "_chosen_ci95"] = [float(iv[CHOSEN][0]), float(iv[CHOSEN][1])]; fac[k_ + "_percentile_ci95"] = [float(iv["percentile"][0]), float(iv["percentile"][1])]
    fac["method"] = f"{CHOSEN} / percentile log-width ratio on the real tower clusters (threshold 0 degC)"
    return fac, {k_: float(v[0]) for k_, v in p0.items()}
    for k_ in ["k1", "S", "cpow", "kcap"]:
        lj = np.log(pj[k_]); sej = np.sqrt((G - 1) / G * np.sum((lj - lj.mean()) ** 2)); sdb = np.nanstd(np.log(pb[k_][np.isfinite(pb[k_]) & (pb[k_] > 0)]))
        fac[k_] = float(stats.t.ppf(0.975, G - 1) * sej / (1.96 * sdb))
    lj = pj["bpow"]; sej = np.sqrt((G - 1) / G * np.sum((lj - lj.mean()) ** 2)); fac["bpow"] = float(stats.t.ppf(0.975, G - 2) * sej / (1.96 * np.std(pb["bpow"])))
    # class-group factors: jackknife over the clusters of that group only, t with (clusters of the group - 1) df
    for k_, key in [("kpf", "Apf"), ("knp", "Anp")]:
        cl_ = [i for i in range(G) if TW_[wk][key][i] > 0]; Gn = len(cl_); lj = []
        for i in cl_:
            M1 = np.ones((1, G)); M1[0, i] = 0; lj.append(np.log(tower_params(wk, M1, ti)[k_][0]))
        lj = np.array(lj); sej = np.sqrt((Gn - 1) / Gn * np.sum((lj - lj.mean()) ** 2))
        good = np.isfinite(pb[k_]) & (pb[k_] > 0)
        fac[k_] = float(stats.t.ppf(0.975, Gn - 1) * sej / (1.96 * np.std(np.log(pb[k_][good]))))
        fac[k_ + "_n_clusters"] = Gn
    return fac, {k_: float(v[0]) for k_, v in p0.items()}


FAC = {wk: jack_factor(wk) for wk in ["b", "d"]}
out["tower_parameter_points_0C_and_adjust_factors"] = {wk: {"points": FAC[wk][1], "small_sample_factor": FAC[wk][0]} for wk in FAC}
print("tower params", json.dumps(out["tower_parameter_points_0C_and_adjust_factors"]), flush=True)


def season_vec(kind, P, ti, i):
    """per-draw season value S(D) on UD (n x nD) [days], and class-group split for split k"""
    D = UD[None, :]
    if kind == "k":
        return P[:, None] * D
    if kind == "const":
        return P[:, None] * (D > 0)
    if kind == "pow":
        b, c = P
        return c[:, None] * np.where(D > 0, D, 1) ** b[:, None] * (D > 0)
    if kind == "cap":
        k_, dm = P
        return k_[:, None] * np.minimum(D, dm[:, None])


def run_budget(variant, wk, adjust, n, seed):
    g = np.random.default_rng(seed)
    nb_all = ctx["nblk_all"]
    S_, Nn = e38.class_stats(ctx["raw_w"], ctx["cls_w"], ctx["blk_w"], nb_all)
    pt_rate = S_.sum(0) / Nn.sum(0)
    P, pools = e38.profiles_np(ctx["raw_w"], ctx["cls_w"], ctx["blk_w"], ctx["geo_w"])
    Kreal = dict(AN=ctx["AN"], AV=ctx["AV"], DDk=ctx["DDk"], ksi=ctx["ksi"], nks=ctx["nks"])
    num, den = e38.kparts(Kreal)
    tots = []; bycls = []; pars = []
    for ch in range(0, n, 2000):
        m_ = min(2000, n - ch)
        Mb = np.zeros((m_, nb_all)); np.add.at(Mb, (np.repeat(np.arange(m_), nb_all), g.integers(0, nb_all, m_ * nb_all)), 1.0)
        SN, NN = Mb @ S_, Mb @ Nn
        rb = np.where(NN > 0, SN / np.where(NN > 0, NN, 1), pt_rate[None, :])
        z = e38.zdraw_np(ctx["RHO"], g, m_); ti = g.integers(0, 4, m_)
        tf = e38.draw_transfer(P, pools, g, m_, 10)
        ADb = AD_draw(ti, z)                                        # m x 10 x 5 x nD
        RT = rb[:, None, :] * tf                                    # m x 10 x 5
        W = np.einsum("igcd,igc->icd", ADb, RT)                     # m x 5 x nD : sum over regions of A x rate x transfer per D bin
        if variant == "V6_published":
            ADk = e38.areak_grid(ctx, z)
            E = (ADk * RT).sum((1, 2)) / 1e15
            tots.append(E); bycls.append((ADk * RT).sum(1) / 1e15); continue
        if variant == "V0_baseline":
            Mk = np.zeros((m_, ctx["nks"])); np.add.at(Mk, (np.repeat(np.arange(m_), ctx["nks"]), g.integers(0, ctx["nks"], m_ * ctx["nks"])), 1.0)
            kb = 1000 * np.einsum("ij,ij->i", Mk, num[ti]) / np.einsum("ij,ij->i", Mk, den[ti])
            sv = kb[:, None] * UD[None, :]; svc = np.repeat(sv[:, None, :], 5, 1); pars.append(kb)
        elif variant == "V3c_const_chamber":
            Mk = np.zeros((m_, ctx["nks"])); np.add.at(Mk, (np.repeat(np.arange(m_), ctx["nks"]), g.integers(0, ctx["nks"], m_ * ctx["nks"])), 1.0)
            ANs = np.bincount(ctx["ksi"][ctx["DDk"][0] > 0], weights=ctx["AN"][ctx["DDk"][0] > 0], minlength=ctx["nks"])
            AVs = np.bincount(ctx["ksi"][ctx["DDk"][0] > 0], weights=ctx["AV"][ctx["DDk"][0] > 0], minlength=ctx["nks"])
            Sc = 1000 * (Mk @ ANs) / (Mk @ AVs); pars.append(Sc)
            svc = np.repeat((Sc[:, None] * (UD[None, :] > 0))[:, None, :], 5, 1)
        else:
            # tower cluster draws; split k needs both class groups present (conditional redraw)
            M9 = np.zeros((m_, G9)); np.add.at(M9, (np.repeat(np.arange(m_), G9), g.integers(0, G9, m_ * G9)), 1.0)
            if variant == "V2_split_k":
                npm = TW_[wk]["Anp"] > 0
                bad = (M9[:, npm].sum(1) == 0) | (M9[:, ~npm].sum(1) == 0)
                while bad.any():
                    Mr = np.zeros((bad.sum(), G9)); np.add.at(Mr, (np.repeat(np.arange(bad.sum()), G9), g.integers(0, G9, bad.sum() * G9)), 1.0)
                    M9[bad] = Mr; bad = (M9[:, npm].sum(1) == 0) | (M9[:, ~npm].sum(1) == 0)
            pp = tower_params(wk, M9, ti)
            if adjust:
                f_, p0 = FAC[wk]
                p0t = {t_: tower_params(wk, np.ones((1, G9)), np.array([t_]))  for t_ in range(4)}
                for k_ in ["k1", "S", "kpf", "knp"]:
                    ref = np.array([p0t[t_][k_][0] for t_ in range(4)])[ti]
                    pp[k_] = ref * np.exp(f_[k_] * (np.log(pp[k_]) - np.log(ref)))
                # keep the power form's level consistent: c from the adjusted b so that the pooled tower total is reproduced
            if variant == "V1_pooled_k":
                svc = np.repeat((pp["k1"][:, None] * UD[None, :])[:, None, :], 5, 1); pars.append(pp["k1"])
            elif variant == "V2_split_k":
                spf = pp["kpf"][:, None] * UD[None, :]; snp = pp["knp"][:, None] * UD[None, :]
                svc = np.stack([snp, snp, snp, spf, spf], 1); pars.append(np.c_[pp["kpf"], pp["knp"]])
            elif variant == "V3_const_towers":
                svc = np.repeat((pp["S"][:, None] * (UD[None, :] > 0))[:, None, :], 5, 1); pars.append(pp["S"])
            elif variant == "V4_power":
                if adjust:  # re-derive c for the adjusted b from the drawn clusters (ratio of sums at that b)
                    bb = np.einsum("ij,ikj->ik", M9, TW_[wk]["Bpow"][ti]); A9 = M9 @ TW_[wk]["A"]
                    jb = np.clip(np.searchsorted(bgrid, pp["bpow"]) - 1, 0, len(bgrid) - 2); fb = np.clip((pp["bpow"] - bgrid[jb]) / 0.01, 0, 1)
                    pp["cpow"] = A9 / (bb[np.arange(m_), jb] * (1 - fb) + bb[np.arange(m_), jb + 1] * fb)
                Dp = np.where(UD > 0, UD, 1)[None, :]
                svc = np.repeat((pp["cpow"][:, None] * Dp ** pp["bpow"][:, None] * (UD[None, :] > 0))[:, None, :], 5, 1); pars.append(np.c_[pp["bpow"], pp["cpow"]])
            elif variant == "V5_capped":
                svc = np.repeat((pp["kcap"][:, None] * np.minimum(UD[None, :], pp["Dmax"][:, None]))[:, None, :], 5, 1); pars.append(np.c_[pp["kcap"], pp["Dmax"]])
        Ec = (W * svc).sum(-1) / 1e15                               # m x 5
        tots.append(Ec.sum(1)); bycls.append(Ec)
    t_ = np.concatenate(tots); bc = np.concatenate(bycls)
    good = np.isfinite(t_)
    r = {"median": float(np.median(t_[good])), "mean": float(np.mean(t_[good])), "ci95": [float(x) for x in np.percentile(t_[good], [2.5, 97.5])],
         "ci68": [float(x) for x in np.percentile(t_[good], [16, 84])], "n": int(good.sum()), "n_nonfinite": int((~good).sum()),
         "by_class_median": {c: float(np.median(bc[good, j])) for j, c in enumerate(e38.WETC)}}
    if pars:
        pa = np.concatenate(pars) if np.ndim(pars[0]) == 1 else np.vstack(pars)
        r["season_parameter_ci95"] = (np.nanpercentile(pa, [2.5, 50, 97.5], axis=0).T.tolist())
    return r


def point_budget(svals):
    """svals: (5, nD) season days per class on UD; central areas, point rates, threshold 0 (UD restricted to D0 bins)"""
    AD0d = ADd[0, z0i]                                              # 10 x 5 x nD
    Ec = np.einsum("gcd,c,cd->c", AD0d, r_pt, svals) / 1e15
    lat = ns["lat"]
    return float(Ec.sum()), {c: float(Ec[j]) for j, c in enumerate(e38.WETC)}


PTS = {}
for wk in ["b", "d"]:
    p0 = FAC[wk][1]
    PTS[wk] = {"V1_pooled_k": point_budget(np.repeat((p0["k1"] * UD)[None, :], 5, 0)),
               "V2_split_k": point_budget(np.stack([p0["knp"] * UD] * 3 + [p0["kpf"] * UD] * 2)),
               "V3_const_towers": point_budget(np.repeat((p0["S"] * (UD > 0))[None, :], 5, 0)),
               "V4_power": point_budget(np.repeat((p0["cpow"] * np.where(UD > 0, UD, 1) ** p0["bpow"] * (UD > 0))[None, :], 5, 0)),
               "V5_capped": point_budget(np.repeat((p0["kcap"] * np.minimum(UD, p0["Dmax"]))[None, :], 5, 0))}
Sch = 1000 * ctx["AN"][ctx["DDk"][0] > 0].sum() / ctx["AV"][ctx["DDk"][0] > 0].sum()
PTS["chamber"] = {"V0_baseline": point_budget(np.repeat((k0 * UD)[None, :], 5, 0)), "V3c_const_chamber": point_budget(np.repeat((Sch * (UD > 0))[None, :], 5, 0)),
                  "V6_published": (float((AK0 * r_pt[None, :]).sum() / 1e15), None), "S_chamber_days": float(Sch)}
assert abs(PTS["chamber"]["V0_baseline"][0] - ctx["E_point"]) < 1e-6
# latitude-band redistribution (points, threshold 0): baseline vs constant season vs power form
lat = ns["lat"]; bands = pd.cut(lat, [45, 55, 60, 65, 70, 90]).astype(str)
def band_budget(fS):
    tot = {}
    for b in sorted(set(bands)):
        mk = bands == b
        tot[b] = float(sum((A19[c][mk] * r_pt[j] * fS(Dt[0.0][mk])).sum() for j, c in enumerate(e38.WETC)) / 1e15)
    return tot
out["lat_band_points"] = {"V0_baseline": band_budget(lambda D: k0 * D)}
for wk in ["b", "d"]:
    p0 = FAC[wk][1]
    out["lat_band_points"][f"V3_const_towers|{wk}"] = band_budget(lambda D, s=p0["S"]: s * (D > 0))
    out["lat_band_points"][f"V4_power|{wk}"] = band_budget(lambda D, c=p0["cpow"], b=p0["bpow"]: c * np.where(D > 0, D, 1) ** b * (D > 0))
    out["lat_band_points"][f"V1_pooled_k|{wk}"] = band_budget(lambda D, k=p0["k1"]: k * D)
out["budget_points_0C"] = PTS
MC = {}
sd = 39000
MC["V0_baseline"] = run_budget("V0_baseline", None, False, NMC, sd); sd += 1
MC["V3c_const_chamber"] = run_budget("V3c_const_chamber", None, False, NMC, sd); sd += 1
MC["V6_published"] = run_budget("V6_published", None, False, NMC, sd); sd += 1
for wk in ["b", "d"]:
    for v in ["V1_pooled_k", "V2_split_k", "V3_const_towers", "V4_power", "V5_capped"]:
        adjs = [False, True] if v in ("V1_pooled_k", "V3_const_towers") else [False]
        if v == "V2_split_k" and all(np.isfinite([FAC[wk][0]["kpf"], FAC[wk][0]["knp"]])):
            adjs = [False, True]
        elif v == "V2_split_k":
            MC[f"{v}|{wk}|adjusted"] = {"skipped": True, "reason": "the E38b-chosen interval for the non-permafrost k from "
                                        f"{FAC[wk][0]['knp_n_clusters']} clusters is unbounded ({FAC[wk][0]['knp_chosen_ci95']}), so no finite small-sample adjustment exists"}
        for adj in adjs:
            MC[f"{v}|{wk}|{'adjusted' if adj else 'raw'}"] = run_budget(v, wk, adj, NMC, sd); sd += 1
            print(v, wk, adj, json.dumps(MC[f"{v}|{wk}|{'adjusted' if adj else 'raw'}"])[:300], flush=True)
e19j = json.load(open(RESD + "/e19_budget.json"))
out["budget_mc"] = MC
out["budget_mc_reference_e19_all_geo_regional"] = e19j["monte_carlo"]["all_geo_regional"]
out["budget_mc_note"] = ("All variants: block bootstrap of rates, regional geo level transfer, BAWLD areas (L/H as 5/95 %, rho 0.1), threshold 0-3 degC, "
                         "and the season-term parameters (V0: chamber k site bootstrap; V1-V5: Tier 1 tower site clusters resampled, split k conditional "
                         "on both class groups being drawn; 'adjusted' (V1-V3 only) = log deviations of the tower ratio parameter scaled by the width ratio of "
                         "the E38b-chosen small-cluster interval to the percentile interval on the real clusters; V4/V5 raw only, their parameters are "
                         "jointly fitted and the power form extrapolates beyond the tower D range of 122-214 d, so their raw intervals are too narrow). V6 = published term "
                         "(gs_days1 x non-growing-season factor), no parameter uncertainty in the season term. Percentile intervals of NMC draws.")
out["r6_addendum"] = addendum()
json.dump(out, open(RESD + "/e39_season_functional_form.json", "w"), indent=1, default=float)
print(json.dumps({k: ([v["median"], v["ci95"]] if "median" in v else v) for k, v in MC.items()}), flush=True)
print("E39_DONE")
