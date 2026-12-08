#!/usr/bin/env python3
"""E37 Tier1: the season-term test of e37_abcflux_season.py on the publication set.

ABCFlux v2 Tier2 data may be used only once their producers have had the opportunity to collaborate and consult (data
guide, data_usage), which cannot be arranged before submission. Units that are not Tier1 in all twelve
CH4 months are dropped when e37_abcflux_season.py builds its units, so the publication set is its ec_main set. Units, windows, season days, predictions,
site clusters and the bootstrap are those of e37_abcflux_season.py: its definitions (everything above its "sets"
marker, which reads data and writes nothing) are executed unchanged here, and the SHA-256 of that file is recorded.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, hashlib
sys.path.insert(0, _p.CODE)
SRC = _p.CODE + "/e37_abcflux_season.py"
MARK = "# ---------------------------------------------------------------- sets"
_src = open(SRC).read()
assert _src.count(MARK) == 1
exec(compile(_src.split(MARK)[0], SRC, "exec"))

res = {"experiment": "E37 Tier1 publication set", "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "definitions_from": {"file": "code/e37_abcflux_season.py", "sha256": hashlib.sha256(_src.encode()).hexdigest(), "part": "above the 'sets' marker"},
       "inputs": out["inputs"], "seed": SEED, "n_boot": NB, "min_clusters_for_interval": MIN_CL_CI, "bootstrap": out["bootstrap"],
       "k": out["k"], "windows": out["windows"], "units": out["units"],
       "set_definition": "ec_main_tier1 = EC; no month with expert flag 1-4; > 10 km from every k calibration site; within 60 km of a BAWLD cell "
                         "centre; CH4 data_usage Tier1 in all 12 months (data_usage 'CO2: Tier1 CH4: Tier2' counts as Tier2)"}
ec = (U["flux_method"] == "EC").values
clean = (U["n_flag134"] == 0).values & (U["n_flag2"] == 0).values
far = (U["km_k_site_rule"] > 10).values; dom = U["in_domain"].values; t1 = (U["tier"] == "Tier1").values
MAIN_ALL = ec & clean & far & dom
MASK = MAIN_ALL & t1
ONES = np.ones(N)
res["dropped_not_tier1"] = out["dropped_not_tier1"]["n_units"]

# counts per subset and group
G = groups_of(U, True)
res["counts"] = {}
for sub, smask in [("all_units", np.ones(N, bool)), ("tair_complete", tair_ok)]:
    res["counts"][sub] = {}
    for g, gm in G.items():
        m = MASK & smask & gm
        if not m.any():
            continue
        X = U[m]
        res["counts"][sub][g] = {"site_years": int(m.sum()), "towers": int(X["site_reference"].nunique()), "sites": int(X["site_name"].nunique()),
                                 "clusters": int(X["cluster"].nunique()), "interval_reported": bool(X["cluster"].nunique() >= MIN_CL_CI),
                                 "cluster_site_years": X.groupby("cluster").size().to_dict()}
res["groups_without_interval_lt5_clusters"] = sorted({f"{sub}:{g}" for sub, d_ in res["counts"].items() for g, c_ in d_.items() if not c_["interval_reported"]})

print("set ec_main_tier1", int(MASK.sum()), flush=True)
R = analyse(MASK, ONES, True)
res["results"] = R

# compact table
def pk(e, keys=("sum_ratio", "ci95", "ci90", "se_log", "min_detectable_ratio_vs_1_alpha05_power80")):
    return {k_: e[k_] for k_ in keys if k_ in e}


tab = {}
for g in ["all", "permafrost_classes", "nonpermafrost_classes"] + [k_ for k_ in G if k_.startswith("class_")]:
    if g not in R["all_units"]:
        continue
    tab[g] = {"counts": res["counts"]["all_units"][g], "windows": {}}
    for w in WIN:
        W_ = R["all_units"][g]["windows"][w]; P_ = W_["pairs"]["kuhn_wc_vs_ours_wc_0C"]; D_ = W_["decomposition"]
        e = {"ours_wc_0C": pk(W_["ours_wc_0C"]), "kuhn_wc": pk(W_["kuhn_wc"]), "kuhn_over_ours": pk(P_["kuhn_over_ours"]),
             "abs_log_bias_kuhn_minus_ours": P_["abs_log_bias_kuhn_minus_ours"],
             "ngs_increment": pk(D_["ours_wc_0C"]["ngs_increment_annual_over_season_flux"]),
             "window_bias": pk(D_["ours_wc_0C"]["window_bias_meanxD_over_season_flux"]),
             "required_k": pk(D_["ours_wc_0C"]["implied_k_annual_over_meanxD"]), "k_used": D_["ours_wc_0C"]["k_used"],
             "kuhn_measured_ngs_share": D_["kuhn_wc"]["measured_ngs_share_1_minus_season_over_annual"]}
        if w in ("JAS", "w_bawld_chamber"):
            e["thresholds"] = {f"{t:g}C": {"ours": pk(W_[f"ours_wc_{t:g}C"]), "kuhn_over_ours": pk(W_["pairs"][f"kuhn_wc_vs_ours_wc_{t:g}C"]["kuhn_over_ours"]),
                                          "share_boot_ours_closer_to_1": W_["pairs"][f"kuhn_wc_vs_ours_wc_{t:g}C"]["abs_log_bias_kuhn_minus_ours"].get("share_boot_ours_closer_to_1"),
                                          "required_k": pk(D_[f"ours_wc_{t:g}C"]["implied_k_annual_over_meanxD"]), "k_used": D_[f"ours_wc_{t:g}C"]["k_used"]}
                               for t in THR}
        if g in R.get("tair_complete", {}):
            Wt = R["tair_complete"][g]["windows"][w]; Pt = Wt["pairs"]["kuhn_tair_vs_ours_tair_0C"]
            e["site_tair_subset"] = {"counts": res["counts"]["tair_complete"][g], "ours_tair_0C": pk(Wt["ours_tair_0C"]), "kuhn_tair": pk(Wt["kuhn_tair"]),
                                     "kuhn_over_ours_tair": pk(Pt["kuhn_over_ours"]), "abs_log_bias_kuhn_minus_ours_tair": Pt["abs_log_bias_kuhn_minus_ours"],
                                     "ours_wc_0C_same_units": pk(Wt["ours_wc_0C"]), "kuhn_wc_same_units": pk(Wt["kuhn_wc"]),
                                     "required_k_tair": pk(Wt["decomposition"]["ours_tair_0C"]["implied_k_annual_over_meanxD"])}
        tab[g]["windows"][w] = e
res["table"] = tab

# consistency with the ec_main set of e37_abcflux_season.json (same units and draws); skipped if that file is absent
import os
_E = RES + "/e37_abcflux_season.json"
E = json.load(open(_E))["sets"]["ec_main"]["results"] if os.path.exists(_E) else {}
nd, nc = [], 0
def walk(a, b, p):
    global nc
    if isinstance(a, dict):
        for k_ in a:
            if isinstance(b, dict) and k_ in b:
                walk(a[k_], b[k_], p + "/" + k_)
    elif isinstance(a, list):
        if isinstance(b, list) and len(a) == len(b):
            for i_, (x_, y_) in enumerate(zip(a, b)):
                walk(x_, y_, f"{p}[{i_}]")
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        nc += 1
        if isinstance(b, (int, float)) and abs(a - b) > 1e-12:
            nd.append([p, a, b])
walk(E, json.loads(json.dumps(R, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))), "")
res["consistency_with_e37_ec_main"] = {"file_present": os.path.exists(_E), "numbers_compared": nc, "n_differences": len(nd), "first_differences": nd[:5]}
res["sites"] = [dict(site_name=a, site_reference=b, **{k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in r_.items()})
                for (a, b), r_ in U[MASK].groupby(["site_name", "site_reference"]).agg(
                    lat=("lat", "first"), lon=("lon", "first"), cls=("cls", "first"), years=("year", lambda s: sorted(s.tolist())),
                    km_k_site=("km_k_site", "first"), nearest_k_site=("nearest_k_site", "first"), cluster=("cluster", "first")).iterrows()]
# sensitivity: without site-years that have a month with reported CH4 gap-filling >= 90 % (added 2026-12-07 evening, after review)
gf_ok = (U["n_gf90"] == 0).values
res["gapfill"] = {"site_years": int(MASK.sum()), "with_month_gapfill_ge90": int((MASK & ~gf_ok).sum()),
                  "gapfill_share_unreported_all_12_months": int((MASK & (U["n_gf_na"] == 12).values).sum())}
print("set ec_main_tier1_gapfill_lt90", int((MASK & gf_ok).sum()), flush=True)
Rg = analyse(MASK & gf_ok, ONES, False)
res["gapfill"]["sensitivity_without_ge90"] = {}
for g in ["all", "permafrost_classes", "nonpermafrost_classes"]:
    if g not in Rg["all_units"]:
        continue
    res["gapfill"]["sensitivity_without_ge90"][g] = {"n_units": Rg["all_units"][g].get("n_units"), "n_clusters": Rg["all_units"][g].get("n_clusters"), "windows": {}}
    for w in WIN:
        W_ = Rg["all_units"][g]["windows"][w]; P_ = W_["pairs"]["kuhn_wc_vs_ours_wc_0C"]; D_ = W_["decomposition"]
        res["gapfill"]["sensitivity_without_ge90"][g]["windows"][w] = {
            "ours_wc_0C": pk(W_["ours_wc_0C"]), "kuhn_wc": pk(W_["kuhn_wc"]),
            "share_boot_ours_closer_to_1": P_["abs_log_bias_kuhn_minus_ours"].get("share_boot_ours_closer_to_1"),
            "ngs_increment": pk(D_["ours_wc_0C"]["ngs_increment_annual_over_season_flux"]),
            "required_k": pk(D_["ours_wc_0C"]["implied_k_annual_over_meanxD"])}
res["choices"] = ["All choices of e37_abcflux_season.py apply unchanged (its JSON 'choices').",
                  "Groups with fewer than 5 site clusters are reported with point values only (no interval, no minimum detectable difference).",
                  "Window w_abcflux_chamber_campaign_posthoc (b2) remains a post-hoc sensitivity."]
save_json(res, "e37_tier1.json")
print(json.dumps({g: {w: [v["ours_wc_0C"]["sum_ratio"], v["kuhn_wc"]["sum_ratio"]] for w, v in t["windows"].items()} for g, t in tab.items()}), flush=True)
print(json.dumps(res["consistency_with_e37_ec_main"]), flush=True)
print(json.dumps({g: {w: [v["ours_wc_0C"].get("sum_ratio"), v["kuhn_wc"].get("sum_ratio"), v["required_k"].get("sum_ratio")] for w, v in t["windows"].items()} for g, t in res["gapfill"]["sensitivity_without_ge90"].items()}), flush=True)
print("E37_TIER1_DONE")
