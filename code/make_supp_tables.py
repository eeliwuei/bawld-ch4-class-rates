#!/usr/bin/env python3
"""Generate the supplement's LaTeX tables directly from the stored result files (no hand transcription)."""
import json, os
import numpy as np
import pandas as pd

R = os.path.join(os.path.dirname(__file__), "..", "results")
D = os.path.join(os.path.dirname(__file__), "..", "data")
OUT = os.path.join(os.path.dirname(__file__), "..", "manuscript_cee", "supp_tables.tex")
J = lambda n: json.load(open(os.path.join(R, n)))
f3 = lambda v: "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"${v:+.3f}$"
tex = []

# tab:s-corr: field class vs mapped composition (record medians)
can = pd.read_csv(os.path.join(D, "canonical_records.csv"))
lc = pd.read_csv(os.path.join(D, "..", "ext", "landcover", "landcover_coord.csv"))
lr = pd.read_csv(os.path.join(D, "..", "ext", "landcover", "landcover_record.csv"))
m = can.merge(lc.drop(columns=[c for c in lc.columns if c in can.columns and c != "coord_id"]), on="coord_id").merge(
    lr[["rec"] + [c for c in lr.columns if c.startswith("cci_")]], on="rec")
cols = [("wc10_herbwet_r500", "WC herb.\\ wetland 0.5\\,km"), ("wc10_mosslichen_r500", "WC moss/lichen 0.5\\,km"),
        ("wc10_tree_r500", "WC tree 0.5\\,km"), ("gsw_occ_gt0_r500", "GSW water ever 0.5\\,km"),
        ("glwd_g_peat_all_r2000", "GLWD peat 2\\,km"), ("glwd_g_nonpeat_open_r2000", "GLWD non-peat open 2\\,km"),
        ("cci_flooded_r1000", "CCI flooded 1\\,km"), ("g_BOG", "BAWLD bog (\\%)"), ("g_FEN", "BAWLD fen (\\%)")]
rows = []
for c, g in m[m["Class"] != "-"].groupby("Class"):
    rows.append(f"{c} & {len(g)} & " + " & ".join(f"{g[k].median():.3f}" if not k.startswith("g_") else f"{g[k].median():.1f}" for k, _ in cols) + " \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Median mapped composition around chamber records, by field wetland class. WC: ESA WorldCover 2021; GSW: JRC Global Surface Water (share of the circle ever observed as water); GLWD: GLWD v2 groups; CCI: ESA CCI land cover in the observation year; BAWLD: 0.5$^\circ$ cell percentage.}
\label{tab:s-corr}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{lr""" + "r" * len(cols) + r"""}
\toprule
Class & $n$ & """ + " & ".join(n for _, n in cols) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}""")

# tab:s-lc: land cover products x radius
e3 = pd.read_csv(os.path.join(R, "e3_resolution.csv"))
pn = {"BAWLD_0.5deg": "BAWLD 0.5$^\\circ$", "GLWDv2_500m": "GLWD v2", "CCI_300m_yearmatched": "CCI LC (year)", "WorldCover_10m": "WorldCover",
      "JRC_GSW_30m": "JRC GSW", "peatmap": "PEATMAP"}
rows = []
for _, r in e3.iterrows():
    rad = "px" if r["radius_m"] == 0 else f"{int(r['radius_m'])}"
    acc7 = max(r["chain_7class_logit_acc"], r["chain_7class_rf_acc"]); acc2 = max(r["chain_2group_logit_acc"], r["chain_2group_rf_acc"])
    n7 = max(r["chain_7class_logit_nse"], r["chain_7class_rf_nse"]); n2 = max(r["chain_2group_logit_nse"], r["chain_2group_rf_nse"])
    rows.append(f"{pn[r['product']]} & {rad} & {f3(r['M1_map_ridge'])} & {f3(r['M1_map_hgb'])} & {f3(r['M1_T3map_ridge'])} & {f3(r['M1_T3map_hgb'])} & {acc7:.2f} & {f3(n7)} & {acc2:.2f} & {f3(n2)} \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Point mode and map-to-class chain for each land-cover product and extraction radius (m; px = native pixel), leave-one-block-out. ``Map'' uses the mapped composition alone, ``+T3'' adds the legacy gridded predictors. T3: legacy gridded predictors (coordinates, WorldClim mean annual temperature and precipitation, WAD2M, HAND and ESA-CCI soil moisture); HGBR: the fixed gradient-boosting baseline; ridge: tuned ridge regression with a block-aware penalty. Chain columns give the better of logistic regression and random forest: class accuracy and NSE of the probability-weighted class rates. Always predicting the commonest class is correct for 0.217 of classified records (seven classes) and 0.814 (wetland/upland).}
\label{tab:s-lc}
\scriptsize
\begin{tabular}{lrcccccccc}
\toprule
Product & radius & map, ridge & map, HGBR & +T3, ridge & +T3, HGBR & acc.\ 7 & NSE 7 & acc.\ 2 & NSE 2 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")

# tab:s-terrain: terrain / soil / permafrost / RS groups
e9 = J("e9_terrain_wt.json")
rows = [f"{g.replace('_', ' ')} & {r['n_cols']} & {r['nan_share']:.2f} & {f3(r['alone_ridge'])} & {f3(r['alone_hgb'])} & {f3(r['T3_plus_ridge'])} & {f3(r['T3_plus_hgb'])} \\\\"
        for g, r in e9["m1"].items()]
tex.append(r"""\begin{table*}[h]
\caption{Point mode with terrain, soil, permafrost and remote-sensing predictor groups (leave-one-block-out NSE); r = radius in m, r0 = native pixel. Missing values are imputed inside each training fold for ridge and handled natively by HGBR. T3: legacy gridded predictors (coordinates, WorldClim mean annual temperature and precipitation, WAD2M, HAND and ESA-CCI soil moisture); HGBR: the fixed gradient-boosting baseline; ridge: tuned ridge regression with a block-aware penalty. RICH: terrain at 500\,m, soil, permafrost, MODIS, PALSAR and Sentinel-1 combined.}
\label{tab:s-terrain}
\scriptsize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{\begin{tabular}{lrrcccc}
\toprule
Group & columns & missing & alone, ridge & alone, HGBR & +T3, ridge & +T3, HGBR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}""")

# tab:s-wt: water-table recoverability
rows = []
for k, r in e9["wt"].items():
    rows.append(f"{k.replace('_', ' ')} & " + " & ".join(f"{f3(r[l]['block_R2'])} & {f3(r[l]['random_R2'])}" for l in ["hgb", "ridge", "rf"]) + " \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Recoverability of in-situ water table (WTAv; 362 records, 73 sites, 45 blocks) from deployable predictor sets: $R^2$ under leave-one-block-out and under record-random five-fold cross-validation. Ridge uses the block-aware penalty. T3: legacy gridded predictors (coordinates, WorldClim mean annual temperature and precipitation, WAD2M, HAND and ESA-CCI soil moisture); HGBR: the fixed gradient-boosting baseline; ridge: tuned ridge regression with a block-aware penalty. RF: random forest; RICH: terrain at 500\,m, soil, permafrost, MODIS, PALSAR and Sentinel-1 combined.}
\label{tab:s-wt}
\scriptsize
\begin{tabular}{lcccccc}
\toprule
Predictor set & HGBR block & HGBR random & ridge block & ridge random & RF block & RF random \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")

# tab:s-within: within-class covariates (all forms, three designs)
FORMS = {"resid_ridge": "resid.\\ ridge", "lin_ridge": "ridge", "lin_ridge_interact": "ridge $\\times$ class", "mixed_block": "mixed", "hgb_mono": "HGB mono"}
VARS = {"wc_maat": "WC MAAT", "wc_map": "WC MAP", "AveGridTemp": "grid T", "tc_tmean_samp": "TC T", "tc_ppt_samp": "TC P", "tc_soil_samp": "TC SM",
        "tc_aet_samp": "TC AET", "tc_def_samp": "TC DEF", "tc_tmean_gs": "TC T May--Sep", "tcanom_tmean_samp": "TC T anomaly"}
rows = []
for tag, lab in [("e4_base.json", "WorldClim / compiler"), ("e4_tc.json", "TerraClimate, time-matched")]:
    e4 = J(tag)
    for d, r in e4["designs"].items():
        for k, v in r.items():
            if k == "classmean":
                continue
            form, var = k.split("[")
            var = ", ".join(VARS.get(x, x) for x in var.rstrip("]").split(","))
            rows.append(f"{lab} & {d.replace('leave_', '').replace('geocluster10', 'geo-cluster')} & {FORMS.get(form, form)} [{var}] & {f3(v['nse'])} & {f3(v['d_vs_cm'])} & [{v['d_ci'][0]:+.3f}, {v['d_ci'][1]:+.3f}] \\\\")
tex.append(r"""\begin{longtable}{p{2.2cm}p{1.5cm}p{5.4cm}ccc}
\caption{Within-class covariates added to the class-mean model. We report NSE, the change in NSE relative to the class-mean model under the same validation design, and paired 95\,\% bootstrap intervals of the change, obtained by resampling the held-out units of each design (blocks, geographic clusters or countries). Forms: resid.\ ridge, ridge regression of class-mean residuals on the covariates; ridge, ridge regression on class indicators and covariates; ridge $\times$ class, the same with class--covariate interactions; mixed, linear mixed model with a random intercept per block; HGB mono, gradient boosting with a monotone constraint on temperature. Covariates: WC MAAT and MAP, WorldClim mean annual temperature and precipitation; grid T, the compiler's gridded temperature of the sampled months; TC, TerraClimate in the sampled months (T temperature, P precipitation, SM soil moisture, AET actual evapotranspiration, DEF climatic water deficit), TC T May--Sep, the May--September mean of the observation years, and TC T anomaly, the anomaly from 1981--2010.\label{tab:s-within}}\\
\toprule
Covariates & design & form [variables] & NSE & $\Delta$ & 95\,\% CI \\
\midrule
\endfirsthead
\caption[]{(continued)}\\
\toprule
Covariates & design & form [variables] & NSE & $\Delta$ & 95\,\% CI \\
\midrule
\endhead
""" + "\n".join(rows) + r"""
\bottomrule
\end{longtable}""")

# tab:s-learners: nested learners
rows = []
FAM = [("e2_legacyT3.json", "gridded tier"), ("e2_tcT3.json", "gridded tier + time-matched climate")] + [
    (f"e2_{t}.json", lab) for t, lab in [("fam_gsw250", "+ JRC GSW 250 m"), ("fam_wc1000", "+ WorldCover 1 km"), ("fam_cci300", "+ CCI LC 300 m"),
                                         ("fam_glwd2000", "+ GLWD v2 2 km"), ("fam_terrain250", "+ terrain 250 m"), ("fam_tcanom", "+ TerraClimate anomalies"),
                                         ("fam_all", "+ all families")] if os.path.exists(os.path.join(R, f"e2_{t}.json"))]
for tag, lab in FAM:
    e2 = J(tag)
    for k, v in e2["learners"].items():
        rows.append(f"{lab} & {k} & {f3(v['nse'])} & [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] & {f3(v['site_nse'])} \\\\")
if os.path.exists(os.path.join(R, "e18_spatial_neural.json")):
    e18 = J("e18_spatial_neural.json")["point_mode"]
    for k, lab in [("mlp_tuned", "neural network (tuned)"), ("regression_kriging", "regression kriging"), ("gp_location_only", "Gaussian process, location only")]:
        v = e18[k]
        rows.append(f"gridded tier & {lab} & {f3(v['nse'])} & [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] & -- \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Nested-tuned learners in point mode (leave-one-block-out). ``super'' is the non-negative stacked super learner; ``select'' takes, per outer fold, the learner with the best inner score.}
\label{tab:s-learners}
\scriptsize
\begin{tabular}{llccc}
\toprule
Predictors & learner & NSE & 95\,\% CI & equal-site NSE \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")

# tab:s-env: temporal and environmental transfer (tuned comparators, independent permafrost map)
e13 = J("e13_robust_tuned.json")
ARROW = "$\\rightarrow$"
rows = []
for k, r in e13["transfer"].items():
    sh = "; ".join(f"{c} {v['shift']:+.2f} ({v['n_train']}/{v['n_test']})" for c, v in r["class_shift"].items())
    kk = k.replace('_', ' ').replace('->', ARROW).replace('obu pf', 'permafrost (Obu)')
    rows.append(f"{kk} & {r['n_train']} & {r['n_test']} & {f3(r['CM_all'])} & {f3(r['CM_min10'])} [{r['CM_min10_ci'][0]:+.2f}, {r['CM_min10_ci'][1]:+.2f}] & {f3(r['T3_gridge'])} & {f3(r['null'])} & \\tiny {sh} \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Transfer in time and across environments. Records sharing a block with the test set are removed from training. Class mean uses every class rate; ``min 10'' replaces classes with fewer than ten training records by the training mean (95\\,\\% block-bootstrap interval). T3 (legacy gridded predictors: coordinates, WorldClim climate and legacy hydrology) uses tuned ridge. The last column gives, per class, the test-domain minus training-domain class mean in $\\log_{10}$ units with the training/test record counts.}
\label{tab:s-env}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{lrrcccc p{5.0cm}}
\toprule
Held out & $n$ train & $n$ test & class mean & class mean, min 10 & T3 ridge & null & class-mean shift \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}""")

# tab:s-level: class-level transfer
e12 = J("e12_revision.json")
rows = []
for dn, lab in [("leave_block", "block"), ("geo_purged", "geo-cluster"), ("country_purged", "country")]:
    for c, v in e12["class_level_transfer"][dn]["per_class"].items():
        lr = "--" if v["median_log10_ratio"] is None else f"{v['median_log10_ratio']:+.2f}"
        alr = "--" if v["median_abs_log10_ratio"] is None else f"{v['median_abs_log10_ratio']:.2f}"
        w2 = "--" if v["share_within_factor2"] is None else f"{v['share_within_factor2']:.2f}"
        rows.append(f"{lab} & {c} & {v['units']} & {v['records']} & {lr} & {alr} & {w2} & {v['median_abs_diff']:.1f} \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Level transfer of class rates on the linear scale: for each held-out unit and class (at least three held-out and five training records), the $\log_{10}$ ratio of the held-out arithmetic class mean to the training class mean. Ratios are undefined where a mean is not positive (boreal uplands); the last column gives the median absolute difference in mg\,CH$_4$\,m$^{-2}$\,d$^{-1}$.}
\label{tab:s-level}
\scriptsize
\begin{tabular}{llrrcccc}
\toprule
Design & class & units & records & median log ratio & median |log ratio| & within $\times$2 & median |difference| \\\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")

# tab:s-budget: regional rate transfer per cluster (e20: k = 10, 250 km) and its sensitivity
E = pd.read_csv(os.path.join(R, "e20_regional_test.csv"))
E = E[(E["scope"] == "all_classes") & (E["k"] == 10) & (E["radius"] == 250)]
C = {c["cluster"]: c for c in J("e12b_composition.json")["clusters"]}
rows = []
for _, r in E.iterrows():
    cc = C.get(int(r["cluster"]), {})
    rows.append(f"{int(r['cluster'])} & {int(r['n_records'])} & \\tiny {r['n_in'].replace(';', ', ')} & {r['wet_area_share']:.2f} & {cc.get('wetland_share_records', float('nan')):.2f} & {r['r_class']:.2f} & {r['r_two']:.2f} & {r['r_one']:.2f} \\\\")
e20 = J("e20_regional_test.json")
srows = []
for scope, lab in [("all_classes", "all classes"), ("wetland_only", "wetland classes")]:
    for key, v in e20[scope].items():
        k_, r_ = key.split("_")
        cells = " & ".join(f"{v[m]['median_abs_log10']:.3f} [{v[m]['ci95'][0]:.2f}, {v[m]['ci95'][1]:.2f}] ({v[m]['within_x2']})" for m in (["class", "two", "one"] if scope == "all_classes" else ["class", "one"]))
        if scope == "wetland_only":
            cells = cells.split(" & ")[0] + " & -- & " + cells.split(" & ")[1]
        dd = " & ".join("--" if (scope == "wetland_only" and m == "two") else f"[{v['class_minus_' + m]['ci95'][0]:+.2f}, {v['class_minus_' + m]['ci95'][1]:+.2f}]" for m in ["two", "one"])
        srows.append(f"{lab} & {k_[1:]} & {r_[1:]} & {v['clusters']} & {cells} & {dd} \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Regional rate transfer under mapped class areas. Top: for each geographic cluster ($k=10$, BAWLD cells within 250\,km of its chamber sites), the in-cluster records per represented class, the share of the represented area and of the chamber records belonging to wetland classes, and the ratio of $\sum_c A_c\mu_c$ computed with out-of-cluster rates to the same estimate with in-cluster rates, for class rates, one wetland and one upland rate, and a single rate. Bottom: median absolute $\log_{10}$ ratio with 95\,\% cluster-bootstrap interval and, in parentheses, the number of clusters within a factor of two, for 8, 10 and 12 clusters and radii of 100, 250 and 500\,km, and 95\,\% intervals of the paired difference between class rates and the two comparators (clusters resampled jointly); with wetland classes only, the single rate is a single wetland rate.}
\label{tab:s-budget}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{rrp{4.6cm}ccccc}
\toprule
Cluster & records & in-cluster records per class & wetland share, area & wetland share, records & class rates & wetland + upland & single rate \\\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}

\vspace{2mm}
\resizebox{\textwidth}{!}{\begin{tabular}{lrrrccccc}
\toprule
Classes & $k$ & radius (km) & clusters & class rates & wetland + upland & single rate & class $-$ two & class $-$ single \\\\
\midrule
""" + "\n".join(srows) + r"""
\bottomrule
\end{tabular}}
\end{table*}""")

# tab:s-units: per held-out unit NSE and bias
rows = []
for dn, lab in [("geo_purged", "geo-cluster"), ("country_purged", "country")]:
    for u, v in sorted(e12["purged_designs"][dn]["per_unit"].items(), key=lambda kv: -kv[1]["n"]):
        nn = "--" if v["nse"] is None or v["n"] < 20 else f"{v['nse']:+.2f}"
        rows.append(f"{lab} & {u} & {v['n']} & {nn} & {v['bias_log10']:+.2f} \\\\")
tex.append(r"""\begin{table}[h]
\caption{Class-mean skill and mean bias (prediction minus observation, $\log_{10}$ units) for each held-out geographic cluster and country, with shared blocks removed from training. NSE is not shown for units with fewer than 20 records.}
\label{tab:s-units}
\scriptsize
\begin{tabular}{llrcc}
\toprule
Design & unit & records & NSE & bias \\\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# tab:s-cvplus: CV+ coverage by class
e14 = J("e14_maps_conformal.json")
PCT = "\\,\\%"
rows = []
for m, lab in [("CM", "class rates"), ("T3_gridge", "point mode (tuned ridge)")]:
    for a in ["90%", "80%", "50%"]:
        v = e14["cvplus"][m][a]
        cbc = "; ".join(f"{k} {x:.2f}" for k, x in v["coverage_by_class"].items())
        aa = a.replace("%", PCT)
        rows.append(f"{lab} & {aa} & {v['coverage']:.3f} & {v['factor_on_F_plus_10']:.2f} & {v['blocks_below_nominal_minus_10pt']:.2f} & \\tiny {cbc} \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Block CV+ prediction intervals: coverage; the multiplicative factor corresponding to the mean interval half-width on the $\log_{10}$(flux + 10) scale; the share of blocks whose coverage is more than 10 percentage points below nominal coverage; and coverage by class.}
\label{tab:s-cvplus}
\scriptsize
\begin{tabular}{llcccp{6.0cm}}
\toprule
Model & nominal & coverage & factor & blocks below & coverage by class \\\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")

# tab:s-delta: point-mode feature sets against the climatology (e21)
e21 = pd.read_csv(os.path.join(R, "e21_family_delta.csv"))
best = e21.loc[e21.groupby("family")["delta"].idxmax()].sort_values("delta", ascending=False)
rows = [f"{r['family']} & {r['extraction']} & {'alone' if r['mode'] == 'alone' else 'with legacy'} & {r['n_cols']} & ${r['delta']:+.4f}$ & $[{r['lo']:+.4f}, {r['hi']:+.4f}]$ \\\\" for _, r in best.iterrows()]
tex.append(r"""\begin{table}[h]
\caption{Point mode against the climatology: for each predictor product or group, the feature set (extraction radius or aggregation, alone or added to the legacy predictors) with the largest change in leave-one-block-out NSE relative to the climatology under tuned ridge, with the paired 95\,\% block-bootstrap interval. Over all """ + str(len(e21)) + r""" feature sets, """ + str(int((e21["lo"] > 0).sum())) + r""" have an interval above zero and the largest upper bound is """ + f"{e21['hi'].max():+.3f}" + r""".}
\label{tab:s-delta}
\scriptsize
\begin{tabular}{llcrcc}
\toprule
Family & extraction & set & columns & $\Delta$NSE & 95\,\% CI \\\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# tab:s-domain: wetland budget sensitivity (e19) and rate estimators (e22)
e19 = J("e19_budget.json"); e22 = J("e22_rate_estimator.json")
P = e19["point_estimates"]; M = e19["monte_carlo"]; AL_ = e19["monte_carlo_alternatives_main_errors"]
fmt = lambda v: f"{v['median']:.1f} [{v['ci95'][0]:.1f}, {v['ci95'][1]:.1f}]"
rows = [r"\multicolumn{2}{l}{\emph{Point estimates, 0\,$^\circ$C threshold}}\\"]
for lab, v in [("arithmetic class means, records (main)", P["record"]["total_Tg"]), ("arithmetic class means, sites weighted equally", P["site"]["total_Tg"]),
               ("arithmetic class means, blocks weighted equally", P["block"]["total_Tg"]), ("back-transformed log means", P["backlog"]["total_Tg"]),
               ("non-permafrost and permafrost wetland rates", P["record_group2"]["total_Tg"]), ("single wetland rate", P["record_single"]["total_Tg"]),
               ("without the highest-emitting site", P["record_drop_max_site"]["total_Tg"]), ("annualisation from all classes", P["record_k_all_classes"]),
               ("annualisation including wetland records with means of 0--5\\,mg\\,m$^{-2}$\\,d$^{-1}$", P["record_k_flux_above_0"])]:
    rows.append(f"{lab} & {v:.1f} \\\\")
th = P["record_by_threshold"]; jk = P["country_jackknife"]
rows.append("season threshold 0, 1, 2, 3\\,$^\\circ$C & " + ", ".join(f"{th[t]:.1f}" for t in sorted(th, key=float)) + " \\\\")
rows.append(f"one country left out & {min(jk.values()):.1f}--{max(jk.values()):.1f} \\\\")
rows.append(r"\multicolumn{2}{l}{\emph{Monte Carlo, median [95\,\% interval]}}\\")
for lab, key in [("block bootstrap of rates", "rates_only"), ("class areas", "areas_only"), ("season threshold and annualisation", "season_k_only"),
                 ("level transfer, regional", "transfer_geo_regional_only"), ("level transfer, regional, uncentred ratios", "transfer_geo_regional_uncentred_only"),
                 ("level transfer, domain-wide", "transfer_geo_domain_only"),
                 ("all sources, no transfer error", "all_no_transfer"), ("all sources, regional transfer (main)", "all_geo_regional"), ("all sources, regional transfer, uncentred ratios", "all_geo_regional_uncentred"),
                 ("all sources, regional transfer, countries", "all_country_regional"), ("all sources, domain-wide transfer", "all_geo_domain"),
                 ("all sources, domain-wide transfer, countries", "all_country_domain")]:
    rows.append(f"{lab} & {fmt(M[key])} \\\\")
for lab, key in [("main errors, two wetland groups", "group2"), ("main errors, single wetland rate", "single"), ("main errors, class areas independent", "areas_independent"),
                 ("main errors, season term of \\citet{kuhn2025} in half of the draws", "season_structural")]:
    rows.append(f"{lab} & {fmt(AL_[key])} \\\\")
at = e19["attribution"]
rows.append(r"\multicolumn{2}{l}{\emph{With the season term of \citet{kuhn2025}}}\\")
rows.append(f"arithmetic class means & {at['arith_record_kuhn_season']:.1f} \\\\")
rows.append(f"back-transformed log means & {at['backlog_kuhn_season']:.1f} \\\\")
erows = []
for dn, lab in [("leave_block", "leave-one-block-out"), ("geo_purged", "geographic clusters"), ("country_purged", "countries")]:
    p = e22["designs"][dn]["pooled"]
    erows.append(f"{lab} & {p['pairs']} & " + " & ".join(f"{p[e]['sum_ratio']:.2f} [{p[e]['sum_ratio_ci95'][0]:.2f}, {p[e]['sum_ratio_ci95'][1]:.2f}]" for e in ["arith", "backsite", "backlog", "median"]) + " \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Boreal--Arctic wetland emission (Tg\,CH$_4$\,yr$^{-1}$) from BAWLD class areas and chamber class rates: sensitivity of the point estimate, Monte Carlo intervals by source of uncertainty (10\,000 draws), and the estimate with the per-cell growing-season days and non-growing-season factors of \citet{kuhn2025}. Bottom: ratio of predicted to observed summed flux of held-out wetland chamber records for four rate estimators, with 95\,\% intervals from resampling held-out units.}
\label{tab:s-domain}
\scriptsize
\begin{tabular}{lc}
\toprule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\vspace{2mm}
\resizebox{\textwidth}{!}{\begin{tabular}{lrcccc}
\toprule
Design & unit--class pairs & arithmetic mean & back-transformed, sites & back-transformed, records & median \\\\
\midrule
""" + "\n".join(erows) + r"""
\bottomrule
\end{tabular}}
\end{table*}""")

# tab:s-kuhn: retransformation of the Kuhn et al. (2025) model, random-intercept spread, season term at annual-flux records (e23)
e23 = J("e23_kuhn_retransformation.json")
a_ = e23["A_residuals"]; f_ = e23["A_refit"]; sc = e23["A_scaling"]; F = e23["F_random_intercept"]; Bs = e23["B_season"]
rows = [r"\multicolumn{2}{l}{\emph{Model of \citet{kuhn2025}: reproduction and retransformation}}\\"]
rows.append(f"fitting records (site--class units) & {a_['n_records']} ({a_['n_TotalID']}) \\\\")
rows.append(f"largest difference of refitted from published coefficients & {f_['max_abs_diff_vs_published']:.4f} \\\\")
rows.append(f"random-intercept and residual SD (refit) & {f_['sigma_u']:.3f}, {f_['sigma_e']:.3f} \\\\")
rows.append(f"Duan smearing factor: records, weighted, by class & {a_['smearing_unweighted']:.3f}, {a_['smearing_Occw_weighted']:.3f}, {min(a_['smearing_by_class'].values()):.2f}--{max(a_['smearing_by_class'].values()):.2f} \\\\")
rows.append(f"growing season and annual emission, reproduced (Tg\\,yr$^{{-1}}$) & {sc['uncorrected']['gs_total']:.2f}, {sc['uncorrected']['annual_total']:.2f} \\\\")
rows.append(f"annual emission with smearing: records, weighted, by class & {sc['smeared_unweighted']['annual_total']:.1f}, {sc['smeared_Occw_weighted']['annual_total']:.1f}, {sc['smeared_by_class']['annual_total']:.1f} \\\\")
import glob
xc = sorted(glob.glob(os.path.join(R, "e23*cross*check*.json")) + glob.glob(os.path.join(R, "e23_kuhn_smearing.json")))
if xc:
    xj = json.load(open(xc[0]))
    rows.append(f"site--class bootstrap of the refit (500): smearing factor; annual emission & [{xj['smearing_bootstrap']['duan_marginal_ci95'][0]:.2f}, {xj['smearing_bootstrap']['duan_marginal_ci95'][1]:.2f}]; [{xj['upscale_smeared_global_ci95'][0]:.1f}, {xj['upscale_smeared_global_ci95'][1]:.1f}] \\\\")
rc = e23["A_records_check"]
rows.append(f"fitting records, mean flux observed / back-transformed / smeared (mg\\,m$^{{-2}}$\\,d$^{{-1}}$) & {rc['mean_CH4Av']:.1f} / {rc['mean_backtransformed']:.1f} / {rc['mean_smeared']:.1f} \\\\")
rows.append("by class, observed / smeared by class & " + "; ".join(f"{k} {v['observed']:.1f} / {v['smeared_by_class']:.1f}" for k, v in e23["A_records_check_by_class"].items()) + " \\\\")
rows.append("class means of all 417 records of their table & " + ", ".join(f"{k} {v:.1f}" for k, v in e23["A_all_records_class_means"].items()) + " \\\\")
rows.append(f"their class-mean and class-median scaling (their Table S1) & {sc['kuhn_SI']['classmean_annual']:.1f}, {sc['kuhn_SI']['median_annual']:.1f} \\\\")
rows.append(f"their rates with our season term: uncorrected, smeared by class & {sc['uncorrected_our_season']['annual_total']:.1f}, {sc['smeared_by_class_our_season']['annual_total']:.1f} \\\\")
rows.append(r"\multicolumn{2}{l}{\emph{Spread of class levels between blocks (this compilation)}}\\")
rows.append(f"wetland records (blocks) & {F['n_records']} ({F['n_blocks']}) \\\\")
rows.append(f"random-intercept and residual SD, $\\log_{{10}}$(flux + 10) & {F['sigma_block']:.3f}, {F['sigma_resid']:.3f} \\\\")
rows.append("implied median $|\\log_{10}|$ ratio of linear-scale class rates & " + ", ".join(f"{k} {v:.2f}" for k, v in F["implied_median_abs_log10_ratio_by_class"].items()) + " \\\\")
rows.append("share of draws implying non-positive flux & " + ", ".join(f"{k} {v:.2f}" for k, v in F["share_draws_nonpositive_flux"].items()) + " \\\\")
rows.append(r"\multicolumn{2}{l}{\emph{Season term at wetland records with annual and growing-season flux}}\\")
rows.append(f"records (sites); range of observed effective days & {Bs['n_records']} ({Bs['n_sites']}); {Bs['range_D_eff'][0]:.0f}--{Bs['range_D_eff'][1]:.0f} \\\\")
rows.append(f"median effective days, observed; WorldClim days above 0\\,$^\\circ$C; their days $\\times$ factor & {Bs['median_D_eff']:.0f}; {Bs['median_D0']:.0f}; {Bs['median_kuhn_days']:.0f} \\\\")
rows.append(f"observed / their term: records, sites (95\\,\\% site bootstrap) & {Bs['median_ratio_Deff_over_kuhn']:.2f}, {Bs['site_median_ratio_Deff_over_kuhn']:.2f} [{Bs['ratio_Deff_over_kuhn_site_bootstrap_ci95'][0]:.2f}, {Bs['ratio_Deff_over_kuhn_site_bootstrap_ci95'][1]:.2f}] \\\\")
rows.append("observed / their term by class (records) & " + ", ".join(f"{k} {v['ratio_Deff_over_kuhn']:.2f} ({v['n']})" for k, v in Bs["by_class"].items()) + " \\\\")
tex.append(r"""\begin{table*}[h]
\caption{The wetland model of \citet{kuhn2025}: reproduction of their scaling from their published coefficient draws and input table \citep{kuhn2025code}, a weighted restricted-maximum-likelihood refit on their fitting table, and their annual emission with a Duan smearing factor from the marginal residuals of their fitting records; the spread of class levels between blocks in this compilation; and the season term at the wetland chamber records that report both annual and growing-season mean flux (effective days = annual flux / growing-season mean flux).}
\label{tab:s-kuhn}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{lc}
\toprule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}""")

# tab:s-indep: held-out and independent checks (e24)
e24 = J("e24_independent_checks.json")
f = lambda v: f"{v['median_abs_log10']:.2f}; {v['median_log10_bias']:+.2f}; {v['sum_ratio']:.2f} [{v['sum_ratio_ci95'][0]:.2f}, {v['sum_ratio_ci95'][1]:.2f}]"
L_ = e24["loso_bawld"]; Ts = e24["treat_season"]; sc_ = e24["treat_season_screen"]
rows = [r"\multicolumn{3}{l}{\emph{Season term: median $|\log_{10}|$ error; median $\log_{10}$ bias; summed prediction / observed [95\,\% interval over resampled sites]}}\\"]
rows.append(f"BAWLD-CH$_4$ annual records, leave-site-out ({L_['ours_leave_site_out']['n']} records, {L_['ours_leave_site_out']['n_sites']} sites) & {f(L_['ours_leave_site_out'])} & {f(L_['kuhn_season_term'])} \\\\")
for k_, lab in [("plausible", "\\citet{treat2018}, without records with inconsistent entries"), ("plausible_gs_rebuilt", "\\quad growing-season means rebuilt from seasonal totals"),
                ("plausible_chambers", "\\quad chamber records only"), ("all_including_implausible", "\\citet{treat2018}, all records")]:
    v = Ts[k_]
    rows.append(f"{lab} ({v['n_records']} records, {v['n_locations']} locations) & {f(v['ours'])} & {f(v['kuhn_season_term'])} \\\\")
rows.append(r"\multicolumn{3}{l}{\emph{Class rates on chamber records of \citet{treat2018} not in BAWLD-CH$_4$: NSE gain over a single wetland mean [95\,\% interval]; gain with the records' own class means; class mean relative to fens (this compilation in parentheses)}}\\")
for k_, lab in [("all_independent", "all locations"), ("in_domain", "inside the BAWLD domain")]:
    v = e24["treat_class_rates"][k_]
    con = ", ".join(f"{c} {r[0]:.2f} ({r[1]:.2f})" for c, r in v["contrast_vs_fen"].items() if c != "Fen")
    own_gain = v['nse_ceiling_own_class_means'] - (v['nse_class_means'] - v['nse_gain_over_wetland_mean'])  # as a gain over the wetland mean
    rows.append(f"{lab} ({v['n_records']} records, {v['n_locations']} locations) & {v['nse_gain_over_wetland_mean']:+.2f} [{v['nse_gain_ci95'][0]:+.2f}, {v['nse_gain_ci95'][1]:+.2f}]; own {own_gain:+.2f} & \\tiny {con} \\\\")
La = e24["label_agreement"]
conf = "; ".join(f"BAWLD {b}: " + ", ".join(f"{t} {n}" for t, n in d.items() if n) for b, d in La["confusion_wetland"].items())
nw = ", ".join(f"{k} {v}" for k, v in La["bawld_not_wetland_classes"].items())
rows.append(f"linked records of the same measurement ({La['n_pairs']} links, {La['n_studies']} studies; {La['n_pairs_over_50km']} more than 50\\,km apart) & same class {La['agreement_among_wetland_pairs']:.2f} of {La['n_bawld_wetland']} wetland links & \\tiny {conf}; not wetland in BAWLD-CH$_4$: {nw} \\\\")
tex.append(r"""\begin{table*}[h]
\caption{Held-out and independent checks. Season term: our annualisation (re-estimated without the held-out site for the BAWLD-CH$_4$ records; estimated on all BAWLD-CH$_4$ annual records for the other rows) and the season term of \citet{kuhn2025}, predicting measured annual flux. The records of \citet{treat2018} are independent of our annualisation but not of the season term of \citet{kuhn2025}, whose non-growing-season share is taken from them. """ + f"Of {sc_['n_candidate']} records, {sc_['n_copy_annual']} give a growing-season mean equal to the annual flux and {sc_['n_season_too_long']} a seasonal total that implies a season of {int(min(sc_['implied_season_days_flagged']))}--{int(max(sc_['implied_season_days_flagged']))} days (longest in the table {int(sc_['max_gsl_in_table'])} days)." + r""" Class rates: the class means of this compilation scored on chamber records of \citet{treat2018} from studies that BAWLD-CH$_4$ does not contain and more than 10\,km from its records; records whose growing-season mean equals their annual flux are excluded. Labels: records of the same study linked by plot or measurement identifier, or by plot description and year, and by flux within 5\,\%; each link and its basis are listed in \texttt{results/e24\_label\_pairs.csv} (counts by class in the other compilation).}
\label{tab:s-indep}
\resizebox{\textwidth}{!}{\begin{tabular}{lll}
\toprule
 & our annualisation / class means & season term of \citet{kuhn2025} / contrasts and labels \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table*}""")

# tab:s-kperm: annualisation by permafrost and measurement type (e33)
e33 = J("e33_annualisation_permafrost.json")
lab33 = {"manual|non-permafrost": "manual chambers, non-permafrost", "manual|permafrost": "manual chambers, permafrost",
         "continuous|non-permafrost": "towers and automatic chambers, non-permafrost", "continuous|permafrost": "towers and automatic chambers, permafrost"}
rows = []
for sc, sl in [("in_domain", "BAWLD domain (main)"), ("all_locations", "all locations")]:
    rows.append(r"\multicolumn{4}{l}{\emph{" + sl + r"}}\\")
    for k, v in e33[sc]["groups"].items():
        rows.append(f"\\quad {lab33[k]} & {v['n_locations']} & {v['ratio_of_sums']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] & {v['median_of_locations']:.2f} \\\\")
    rr = e33[sc]["ratios"]
    rows += [f"\\quad {a} & & {rr[k]['ratio']:.2f} [{rr[k]['ci95'][0]:.2f}, {rr[k]['ci95'][1]:.2f}] & \\\\" for k, a in
             [("continuous_perm_over_nonperm", "continuous, permafrost / non-permafrost"), ("manual_perm_over_nonperm", "manual, permafrost / non-permafrost"),
              ("perm_continuous_over_manual", "permafrost, continuous / manual"), ("nonperm_continuous_over_manual", "non-permafrost, continuous / manual")]]
bp = e33["budget_with_continuous_permafrost_k"]; ba = e33["budget_with_continuous_k_all_classes"]; bsc = e33["budget_k0_scaled_by_continuous_over_manual"]
tex.append(r"""\begin{table}[h]
\caption{Annualisation factor $k$ (annual flux divided by growing-season mean flux times days in months above 0\,$^\circ$C) by permafrost and measurement type, pooled over BAWLD-CH$_4$ chamber and tower records, records of \citet{treat2018} without inconsistent entries and FLUXNET-CH$_4$ towers (July--September mean). Factors are ratios of sums over 0.1$^\circ$ locations (one source per location), whereas the budget factor is a ratio of sums over records; medians of the location values are given for comparison. Records with an effective season outside 30--365 days are set aside """ + f"({e33['n_records_before_screen'] - e33['n_records_after_screen']} of {e33['n_records_before_screen']})" + r"""; the main estimates use locations within 60\,km of a BAWLD cell centre; 95\,\% intervals resample locations. Permafrost for FLUXNET-CH$_4$ towers is their wet-tundra site class. """ + f"Scaling the budget factor by the continuous-to-manual ratio gives a 0\\,$^\\circ$C budget of {bsc['permafrost_classes']:.1f} for the permafrost classes alone and {bsc['all_classes']:.1f} for all classes, against {e33['budget_0C_reference']:.1f}\\,Tg\\,yr$^{{-1}}$; replacing it by the pooled continuous factors gives {bp['value']:.1f} and {ba['value']:.1f}, but pooled over locations even manual chambers give a lower non-permafrost factor than the budget factor." + r"""}
\label{tab:s-kperm}
\small
\begin{tabular}{lccc}
\toprule
Group & locations & ratio of sums [95\,\% interval] & median \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")

# tab:s-tower: budget chain at tower support (e35)
e35 = J("e35_tower_landscape.json")
lab35 = {"own_class": "class mean of the recorded class", "map_means": "class means $\\times$ BAWLD wetland composition", "map_medians": "class medians $\\times$ BAWLD wetland composition",
         "one_rate": "one wetland rate", "point_model": "point model (ridge), smeared"}
rows = []
for key, lab in [("bawld_towers_wetland_classes", "BAWLD-CH$_4$ towers with a wetland class"), ("bawld_towers_all_records", "BAWLD-CH$_4$ towers, all records"),
                 ("fluxnet_towers_JAS_in_domain", "FLUXNET-CH$_4$ towers in the BAWLD domain, July--September mean"), ("fluxnet_towers_JAS", "FLUXNET-CH$_4$ towers, all, July--September mean")]:
    rows.append(r"\multicolumn{5}{l}{\emph{" + lab + r"}}\\")
    for m in ["own_class", "map_means", "map_medians", "one_rate", "point_model"]:
        v = e35[key]["scores"].get(m)
        if v is None:
            continue
        ml = "--" if v["median_log10_ratio"] is None else f"{v['median_log10_ratio']:+.2f}"
        sp = "--" if v["spearman"] != v["spearman"] else f"{v['spearman']:+.2f}"
        rows.append(f"\\quad {lab35[m]} & {v['n_sites']} & {v['sum_ratio']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] & {ml} & {sp} \\\\")
tex.append(r"""\begin{table*}[h]
\caption{The budget chain at landscape support: growing-season mean flux of eddy-covariance towers predicted from the static-chamber wetland records. Map predictions weight class rates by the BAWLD wetland class areas of the nearest 0.5$^\circ$ cell; the BAWLD-CH$_4$ towers and the FLUXNET-CH$_4$ towers of the domain set lie within 36 and 60\,km of a cell centre, the five other FLUXNET-CH$_4$ towers 297--1251\,km. Sum ratio: summed prediction over summed observation, 95\,\% interval from resampling sites; median $\log_{10}$ ratio over sites; Spearman correlation across sites.}
\label{tab:s-tower}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
Prediction & sites & sum ratio [95\,\% interval] & median $\log_{10}$ ratio & Spearman \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}""")

# tab:s-multiverse: specification curve (e36)
e36 = J("e36_multiverse.json")
nm36 = {"k_estimator": "$k$ estimator", "threshold": "season threshold ($^\\circ$C)", "weighting": "rate weighting", "areas": "class areas"}
lv36 = {"ratio_of_sums": "ratio of sums (adopted)", "median_of_ratios": "median of record ratios", "mean_of_ratios": "mean of record ratios",
        "record": "records (adopted)", "site": "sites", "block": "blocks", "BAWLD": "BAWLD (adopted)", "map_four_classes": "peatland map, four classes",
        "map_permafrost_peat_as_bog": "peatland map, permafrost peat as permafrost bog", "map_extent_bawld_composition": "peatland map extent, BAWLD composition"}
rows = []
for col in ["k_estimator", "threshold", "weighting", "areas"]:
    rows.append(r"\multicolumn{3}{l}{\emph{" + nm36[col] + f" (share of variance of log budget {e36['variance_share_log_budget'][col]:.2f})" + r"}}\\")
    for lv, q in e36["by_choice"][col].items():
        rows.append(f"\\quad {lv36.get(lv, lv)} & {q['median']:.1f} & {q['min']:.1f}--{q['max']:.1f} \\\\")
b_ = e36["budget"]; sr = e36["season_ratio"]
tex.append(r"""\begin{table}[h]
\caption{Specification curve: the point budget over all """ + f"{e36['n_specifications']}" + r""" combinations of the analysis choices listed (marsh areas from BAWLD throughout). """ + f"Over all combinations the budget ranges from {b_['min']:.1f} to {b_['max']:.1f}\\,Tg\\,yr$^{{-1}}$ (5th--95th percentile {b_['p05']:.1f}--{b_['p95']:.1f}, median {b_['median']:.1f}; the adopted 0\\,$^\\circ$C estimate lies above {100 * e36['adopted_0C_share_of_specifications_below']:.0f}\\,\\% of them), and our season term is {sr['min']:.2f}--{sr['max']:.2f} of the published one on the same rates and areas, below it in every combination." + r""" Variance shares are between-level variances of the log budget divided by its total variance; they depend on the levels included, here one alternative map in three variants and two estimators of $k$ that the held-out test does not favour.}
\label{tab:s-multiverse}
\small
\begin{tabular}{lcc}
\toprule
Choice & median (Tg\,yr$^{-1}$) & range \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}""")

txt = "\n\n".join(tex) + "\n"
# undo double escaping introduced in some captions and row ends
txt = txt.replace("95\\\\,\\\\%", "95\\,\\%").replace("$\\\\log", "$\\log").replace(" \\\\\\\\\n", " \\\\\n")
open(OUT, "w").write(txt)
print("wrote", OUT)
