#!/usr/bin/env python3
"""E32: the budget term by term. One table of how far each term moves the 0 degC budget.

Reference: arithmetic class means of the static-chamber wetland records, BAWLD central class areas, our season term
(days in months above 0 degC x k), 26.1 Tg yr-1 (e19). Each row changes one term and keeps the others:
estimator (class medians, computed here; back-transformed log means, e19), season term (the published term, e19;
thresholds of 1-3 degC, e19), class areas (an independent peatland map, e29), class definitions (relabelling with
the observed transitions, e26), stratification (one or two wetland rates, e19). Sampling and transfer terms are the
95 % intervals of the Monte Carlo of e19 for each source alone and of the hierarchical model of e30.
"""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *

WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
cells = pd.read_csv(RES + "/e19_cells.csv")
e19 = json.load(open(RES + "/e19_budget.json")); k0 = e19["annualisation"]["k_wetland"]["0.0"]
df = load()
cls = df["Class"].astype(str).str.strip().values; raw = df["CH4Av"].values.astype(float)
med = {c: float(np.median(raw[cls == c])) for c in WETC}
budget = lambda r: float(sum((cells["A_" + c] * r[c] * cells["D0"] * k0).sum() for c in WETC) / 1e15)
pe = e19["point_estimates"]; ref = pe["record"]["total_Tg"]
assert abs(budget(pe["record"]["rates"]) - ref) < 1e-6
e26 = json.load(open(RES + "/e26_label_impact.json")); e29 = json.load(open(RES + "/e29_area_term.json")); e30 = json.load(open(RES + "/e30_hierarchical_levels.json"))
mc = e19["monte_carlo"]
thr = pe["record_by_threshold"]
rows = {
    "estimator_class_medians": budget(med),
    "estimator_backtransformed_log_means": pe["backlog"]["total_Tg"],
    "season_published_term": e19["attribution"]["arith_record_kuhn_season"],
    "season_threshold_1_to_3C": [min(thr[t] for t in ["1.0", "2.0", "3.0"]), max(thr[t] for t in ["1.0", "2.0", "3.0"])],
    "areas_peat_map_four_classes": e29["a_map_four_classes"]["total_Tg"],
    "areas_peat_map_histels_as_permafrost_bog": e29["b_map_bog_fen_permbog_bawld_wet_tundra"]["total_Tg"],
    "areas_peat_map_extent_bawld_composition": e29["c_map_extent_bawld_composition"]["total_Tg"],
    "class_definitions_relabelled_median": e26["budget_relabelled"]["median"],
    "class_definitions_ci95_study_resampled": e26["budget_relabelled_study_bootstrap"]["ci95"],
    "season_k_scaled_continuous_over_manual_permafrost_classes": json.load(open(RES + "/e33_annualisation_permafrost.json"))["budget_k0_scaled_by_continuous_over_manual"]["permafrost_classes"],
    "season_k_scaled_continuous_over_manual_all_classes": json.load(open(RES + "/e33_annualisation_permafrost.json"))["budget_k0_scaled_by_continuous_over_manual"]["all_classes"],
    "season_k_median_of_record_ratios": pe["record_median_of_ratios_k"],
    "season_k_mean_of_record_ratios": float(pd.read_csv(RES + "/e36_multiverse.csv").query("k_estimator == 'mean_of_ratios' and weighting == 'record' and areas == 'BAWLD' and threshold == 0.0")["budget_Tg"].iloc[0]),
    "stratification_single_wetland_rate": pe["record_single"]["total_Tg"],
    "stratification_two_rates": pe["record_group2"]["total_Tg"],
    "mc_rates_only_ci95": mc["rates_only"]["ci95"], "mc_areas_only_ci95": mc["areas_only"]["ci95"],
    "mc_season_k_only_ci95": mc["season_k_only"]["ci95"], "mc_transfer_regional_only_ci95": mc["transfer_geo_regional_only"]["ci95"],
    "hierarchical_rates_and_regions_ci95": e30["rates_and_new_regions"]["ci95"], "mc_all_ci95": mc["all_geo_regional"]["ci95"],
    "mc_rates_and_transfer_ci95": mc["rates_and_transfer_geo_regional"]["ci95"],
    "medians": {k: mc[k]["median"] for k in ["rates_only", "areas_only", "season_k_only", "transfer_geo_regional_only", "rates_and_transfer_geo_regional", "all_geo_regional"]},
    "hierarchical_median": e30["rates_and_new_regions"]["median"],
}
ratios = {k: ([x / ref for x in v] if isinstance(v, list) else v / ref) for k, v in rows.items() if k != "medians"}
own = {"mc_rates_only_ci95": "rates_only", "mc_areas_only_ci95": "areas_only", "mc_season_k_only_ci95": "season_k_only",
       "mc_transfer_regional_only_ci95": "transfer_geo_regional_only", "mc_rates_and_transfer_ci95": "rates_and_transfer_geo_regional", "mc_all_ci95": "all_geo_regional"}
ratios_own_median = {k: [x / rows["medians"][m] for x in rows[k]] for k, m in own.items()}
ratios_own_median["hierarchical_rates_and_regions_ci95"] = [x / rows["hierarchical_median"] for x in rows["hierarchical_rates_and_regions_ci95"]]
out = {"reference_Tg": ref, "class_medians": med, "budgets_Tg": rows, "ratios_to_reference": ratios, "intervals_relative_to_own_median": ratios_own_median}
print(json.dumps(out), flush=True)
save_json(out, "e32_term_table.json")
print("E32_DONE")
