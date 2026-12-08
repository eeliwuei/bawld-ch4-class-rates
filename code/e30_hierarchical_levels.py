#!/usr/bin/env python3
"""E30: a hierarchical model for the level of class rates in unsampled regions.

Model (wetland static-chamber records, transformed scale y = log10(flux + 10)):
  y = beta_class + u_cluster + u_cluster:class + v_block + e
with random intercepts for the ten geographic clusters of the purged geo design, cluster-by-class deviations and
blocks (statsmodels MixedLM, REML). The regional arithmetic mean flux of class c with regional effects u is
  m_c(u) = mean_i 10 ** (beta_c + u + r_i) - 10,
where r_i are the block-plus-residual deviations of the class-c records (Duan smearing within class), so the
retransformation needed for an areal sum is part of the model. Each Voronoi region of e19 draws its own u_cluster and
u_cluster:class from the fitted variances. Parameter uncertainty: 1000 block-bootstrap refits (resampled blocks keep
distinct identities), each with 20 draws of new regional effects. Areas (BAWLD central), D (months above 0 degC) and
k are fixed, so the interval covers the rate term and its regional level only, comparable with the rates-only and
level-transfer-only Monte Carlo of e19.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, warnings
sys.path.insert(0, _p.CODE)
from core import *
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
df = load()
df["cluster"] = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
cls = df["Class"].astype(str).str.strip()
W = df[cls.isin(WETC)].copy(); W["cls"] = cls[cls.isin(WETC)].values
cells = pd.read_csv(RES + "/e19_cells.csv")
e19 = json.load(open(RES + "/e19_budget.json")); k0 = e19["annualisation"]["k_wetland"]["0.0"]
A = {c: cells["A_" + c].values for c in WETC}; D0 = cells["D0"].values; reg = cells["region"].values.astype(int)
NREG = 10
AD = {c: np.bincount(reg, weights=A[c] * D0, minlength=NREG) for c in WETC}  # per region sum of A_c * D


def fit(D):
    md = smf.mixedlm("y ~ 0 + C(cls)", D, groups=D["cluster"], re_formula="1",
                     vc_formula={"block": "0 + C(block)", "cc": "0 + C(cls)"})
    r = md.fit(reml=True, method="lbfgs")
    beta = {c: float(r.fe_params[f"C(cls)[{c}]"]) for c in WETC}
    vc = dict(zip(r.model.exog_vc.names, np.asarray(r.vcomp)))
    s2_cl = float(r.cov_re.iloc[0, 0]); s2_cc = float(vc.get("cc", 0.0)); s2_bl = float(vc.get("block", 0.0))
    # block-plus-residual deviations: y minus fixed effect minus predicted cluster and cluster:class effects
    re_ = r.random_effects
    dev = np.empty(len(D))
    for i, (g, c, yv) in enumerate(zip(D["cluster"].values, D["cls"].values, D["y"].values)):
        e = re_[g]
        u = e.get("Group", 0.0) + sum(v for k_, v in e.items() if k_.startswith("cc[") and f"[{c}]" in k_)
        dev[i] = yv - beta[c] - u
    return beta, s2_cl, s2_cc, s2_bl, float(r.scale), dev


def budget(beta, dev, D, ucl, ucc):
    """ucl: (NREG,), ucc: (NREG, 5)"""
    tot = 0.0; by = {}
    for j, c in enumerate(WETC):
        rc = dev[D["cls"].values == c]
        m = np.array([np.mean(10 ** (beta[c] + ucl[g] + ucc[g, j] + rc)) - 10 for g in range(NREG)])
        by[c] = float((AD[c] * m).sum() * k0 / 1e15); tot += by[c]
    return tot, by


beta, s2_cl, s2_cc, s2_bl, s2_e, dev = fit(W)
zero = np.zeros(NREG); zero2 = np.zeros((NREG, 5))
B_typ, by_typ = budget(beta, dev, W, zero, zero2)
# expectation over new regions (Monte Carlo over regional effects, point parameters)
draws_pt = [budget(beta, dev, W, rng.normal(0, np.sqrt(s2_cl), NREG), rng.normal(0, np.sqrt(s2_cc), (NREG, 5)))[0] for _ in range(4000)]
out = {"n_records": int(len(W)), "n_blocks": int(W["block"].nunique()), "n_clusters": int(W["cluster"].nunique()),
       "beta": beta, "var_cluster": s2_cl, "var_cluster_class": s2_cc, "var_block": s2_bl, "var_residual": s2_e,
       "budget_typical_region_Tg": B_typ, "by_class_typical_region_Tg": by_typ,
       "budget_new_regions_point_params": {"median": float(np.median(draws_pt)), "mean": float(np.mean(draws_pt)), "ci95": ci(np.array(draws_pt))},
       "reference_arithmetic_class_means_Tg": float(e19["point_estimates"]["record"]["total_Tg"])}
print(json.dumps(out), flush=True)

blocks = W["block"].unique(); by_block = {b: W[W["block"] == b] for b in blocks}
bt_par, bt_new, var_bt = [], [], []
for b_ in range(1000):
    pick = rng.choice(blocks, len(blocks), replace=True)
    Db = pd.concat([by_block[b].assign(block=f"{b}_{i}") for i, b in enumerate(pick)], ignore_index=True)
    if Db["cls"].nunique() < 5:
        continue
    try:
        bb, c1, c2, c3, c4, dv = fit(Db)
    except Exception:
        continue
    var_bt.append([c1, c2, c3, c4])
    bt_par.append(budget(bb, dv, Db, zero, zero2)[0])
    for _ in range(20):
        bt_new.append(budget(bb, dv, Db, rng.normal(0, np.sqrt(c1), NREG), rng.normal(0, np.sqrt(c2), (NREG, 5)))[0])
    if b_ % 200 == 0:
        print("boot", b_, flush=True)
bt_par = np.array(bt_par); bt_new = np.array(bt_new); var_bt = np.array(var_bt)
mc = e19["monte_carlo"]
out.update({"n_boot_ok": int(len(bt_par)),
            "rates_typical_region": {"median": float(np.median(bt_par)), "ci95": ci(bt_par)},
            "rates_and_new_regions": {"median": float(np.median(bt_new)), "ci95": ci(bt_new), "ci68": [float(np.percentile(bt_new, 16)), float(np.percentile(bt_new, 84))]},
            "variance_components_ci95": {k: ci(var_bt[:, i]) for i, k in enumerate(["cluster", "cluster_class", "block", "residual"])},
            "e19_rates_only": mc["rates_only"], "e19_transfer_geo_regional_only": mc["transfer_geo_regional_only"]})
print(json.dumps({k: v for k, v in out.items() if k not in ("beta",)}), flush=True)
save_json(out, "e30_hierarchical_levels.json")
print("E30_DONE")
