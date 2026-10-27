#!/usr/bin/env python3
"""Independent recomputation of key r4 numbers from tables and raw inputs, with code separate from the analysis
scripts. Prints each check as: name, recomputed, reported, pass/fail."""
import json, os
import numpy as np, pandas as pd

R = os.path.join(os.path.dirname(__file__), "..", "results")
J = lambda f: json.load(open(os.path.join(R, f)))
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
e19 = J("e19_budget.json"); cells = pd.read_csv(os.path.join(R, "e19_cells.csv"))
rates = e19["point_estimates"]["record"]["rates"]; k_rep = e19["annualisation"]["k_wetland"]["0.0"]
checks = []


def chk(name, got, rep, tol):
    checks.append((name, got, rep, abs(got - rep) <= tol))


# 1. annualisation factor as a ratio of sums over the BAWLD-CH4 wetland chamber records with annual flux
S = pd.read_csv(os.path.join(R, "e23_season_records.csv"))
S = S[S["cls"].isin(WETC) & (S["av"] > 5) & (S["an"] > 0) & (S["D0"] > 0)]
k_ros = 1000 * S["an"].sum() / (S["av"] * S["D0"]).sum()
chk("k, ratio of sums (records %d)" % len(S), k_ros, k_rep, 1e-6)
chk("k, median of ratios", float(np.median(1000 * S["an"] / (S["av"] * S["D0"]))), e19["annualisation"]["median_k_wetland"]["0.0"], 1e-6)

# 2. 0 degC budget from cell areas, class rates, D and k
E0 = sum((cells["A_" + c] * rates[c] * cells["D0"]).sum() for c in WETC) * k_rep / 1e15
chk("budget 0 degC (Tg/yr)", E0, e19["point_estimates"]["record"]["total_Tg"], 1e-6)
by = {c: float((cells["A_" + c] * rates[c] * cells["D0"]).sum() * k_rep / 1e15) for c in WETC}
for c in WETC:
    chk(f"budget 0 degC, {c}", by[c], e19["point_estimates"]["record"]["by_class_Tg"][c], 1e-6)

# 3. area term with the peatland map (variant a) from the per-cell map areas
H = pd.read_csv(os.path.join(R, "e29_cells.csv")); e29 = J("e29_area_term.json")
Aa = {"Bog": H["H_Bog"], "Fen": H["H_Fen"], "Marshes": cells["A_Marshes"], "PermBog": H["H_PermBog"], "PermWet": H["H_PermWet"]}
Ea = sum((Aa[c] * rates[c] * cells["D0"]).sum() for c in WETC) * k_rep / 1e15
chk("budget with map areas, four classes", Ea, e29["a_map_four_classes"]["total_Tg"], 1e-6)

# 4. multiverse: the adopted specification reproduces the e19 point estimates at every threshold
M = pd.read_csv(os.path.join(R, "e36_multiverse.csv"))
for t in ["0.0", "1.0", "2.0", "3.0"]:
    row = M[(M.k_estimator == "ratio_of_sums") & (M.weighting == "record") & (M.areas == "BAWLD") & (M.threshold == float(t))]
    chk(f"multiverse adopted spec, {t} degC", float(row["budget_Tg"].iloc[0]), e19["point_estimates"]["record_by_threshold"][t], 1e-6)
chk("multiverse: share of specifications with our season term below the published one",
    float((M["season_ratio_ours_over_published"] < 1).mean()), J("e36_multiverse.json")["share_season_ratio_below_1"], 1e-12)

# 5. FLUXNET-CH4 season test (BAWLD domain, Jul-Sep): sum ratio of our term from the implied k per site
e31 = J("e31_tower_season.json")
FP = [p for p in [os.path.join(R, "..", "data_mirror", "fluxnetch4", "delwiche2021_B3_sites.csv"),
                  os.path.join(R, "..", "github_repo", "data_mirror", "fluxnetch4", "delwiche2021_B3_sites.csv")] if os.path.exists(p)][0]
F = pd.read_csv(FP)
F = F.set_index("SITE_ID"); C2 = 16.04 / 12.01
dom = e31["in_bawld_domain"]; kim = e31["JAS"]["implied_k"]["by_site"]
obs = np.array([float(F.loc[s, "Ann_Flux_g_CH4-C_m-2"]) * C2 for s in dom]); ki = np.array([kim[s] for s in dom])
chk("FLUXNET-CH4 domain, Jul-Sep, our sum ratio", float(k_rep * (obs / ki).sum() / obs.sum()), e31["JAS"]["bawld_domain"]["ours"]["sum_ratio"], 2e-3)

# 6. tower landscape test (FLUXNET-CH4, map with class means): nearest BAWLD cell by great-circle distance
e35 = J("e35_tower_landscape.json")
G = F[F["SITE_CLASSIFICATION"].isin(["Bog", "Fen", "Wet tundra"]) & (pd.to_numeric(F["LAT"]) >= 45) & pd.to_numeric(F["JAS_flux_g_CH4-C_m-2"], errors="coerce").notna()]
la1 = np.radians(cells["lat"].values); lo1 = np.radians(cells["lon"].values)
pred, gs = [], []
for s, r in G.iterrows():
    la2, lo2 = np.radians(float(r["LAT"])), np.radians(float(r["LON"]))
    d = np.arccos(np.clip(np.sin(la1) * np.sin(la2) + np.cos(la1) * np.cos(la2) * np.cos(lo1 - lo2), -1, 1))
    j = int(np.argmin(d)); A = np.array([cells["A_" + c].iloc[j] for c in WETC])
    pred.append((A * np.array([rates[c] for c in WETC])).sum() / A.sum() if A.sum() > 0 else np.nan)
    gs.append(float(r["JAS_flux_g_CH4-C_m-2"]) * C2 * 1000 / 92)
pred, gs = np.array(pred), np.array(gs); ok = np.isfinite(pred)
chk("tower landscape, FLUXNET-CH4, map with class means", float(pred[ok].sum() / gs[ok].sum()), e35["fluxnet_towers_JAS"]["scores"]["map_means"]["sum_ratio"], 1e-6)

# 6b. the same restricted to towers within 60 km of a BAWLD cell centre
km = []
for s_, r in G.iterrows():
    la2, lo2 = np.radians(float(r["LAT"])), np.radians(float(r["LON"]))
    km.append(6371.0 * np.min(np.arccos(np.clip(np.sin(la1) * np.sin(la2) + np.cos(la1) * np.cos(la2) * np.cos(lo1 - lo2), -1, 1))))
dm = np.array(km) <= 60
chk("tower landscape, FLUXNET-CH4 in domain, map with class means", float(pred[ok & dm].sum() / gs[ok & dm].sum()),
    e35["fluxnet_towers_JAS_in_domain"]["scores"]["map_means"]["sum_ratio"], 1e-6)

# 6c. permafrost annualisation: ratio of sums for continuous measurements at permafrost locations in the domain
A33 = pd.read_csv(os.path.join(R, "e33_annualisation_records.csv"))
order = ["BAWLD chamber", "BAWLD tower", "Treat chamber", "Treat automatic chamber", "Treat tower", "FLUXNET-CH4 tower"]
A33["o"] = A33["src"].map({s_: i for i, s_ in enumerate(order)})
first = A33.sort_values("o").groupby("loc")["src"].first()
A33 = A33[A33["src"] == A33["loc"].map(first)]
locs = A33.groupby("loc").agg(an=("an", "sum"), cont=("cont", "first"), perm=("perm", "first"), km=("km_bawld_cell", "min"))
locs["den"] = A33.assign(d=A33["gs"] * A33["D0"] / 1000).groupby("loc")["d"].sum()
e33 = J("e33_annualisation_permafrost.json")
for cont, perm, key in [(True, True, "continuous|permafrost"), (True, False, "continuous|non-permafrost"), (False, True, "manual|permafrost"), (False, False, "manual|non-permafrost")]:
    g = locs[(locs["cont"] == cont) & (locs["perm"] == perm) & (locs["km"] <= 60)]
    chk(f"annualisation ratio of sums, {key}, domain", float(g["an"].sum() / g["den"].sum()), e33["in_domain"]["groups"][key]["ratio_of_sums"], 1e-9)

# 7. term table consistency: medians budget and ratio
e32 = J("e32_term_table.json")
chk("term table reference equals e19", e32["reference_Tg"], e19["point_estimates"]["record"]["total_Tg"], 1e-9)

w = max(len(c[0]) for c in checks)
for n, g, r, ok_ in checks:
    print(f"{n:<{w}}  recomputed {g:.6g}  reported {r:.6g}  {'ok' if ok_ else 'MISMATCH'}")
print("all ok" if all(c[3] for c in checks) else "MISMATCHES PRESENT")
