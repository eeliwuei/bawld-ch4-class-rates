#!/usr/bin/env python3
"""E26: how much would the budget move if wetland classes were assigned as in the other compilation?

The one-to-one pairs of e24 give, for each BAWLD-CH4 wetland class, how often the same measurement carries each class
in the compilation of Treat et al. (2018). Transition probabilities are drawn from a Dirichlet over the observed transitions only (classes with fewer than four pairs keep their label),
every static-chamber wetland record is relabelled accordingly, class arithmetic means are recomputed and the 0 degC
budget (BAWLD class areas, WorldClim season, annualisation k) is recomputed. 2000 draws.
"""
import sys
sys.path.insert(0, "/deepet/zhu_wetland_ai/bg_v2/code")
from core import *

rng = np.random.default_rng(0)
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
P = pd.read_csv(RES + "/e24_label_pairs.csv")
P = P[P["bawld_cls"].isin(WETC) & P["treat_cls"].isin(WETC)]
C = pd.crosstab(P["bawld_cls"], P["treat_cls"]).reindex(index=WETC, columns=WETC, fill_value=0)
e19 = json.load(open(RES + "/e19_budget.json"))
cells = pd.read_csv(RES + "/e19_cells.csv")
k0 = e19["annualisation"]["median_k_wetland"]["0.0"]
# per-class area-weighted season days: budget_c = A_c * rate_c * sum_cells(frac_c * area * D0) * k0
w_c = {c: float((cells["A_" + c] * cells["D0"]).sum()) for c in WETC}
df = load()
cls = df["Class"].astype(str).str.strip().values; raw = df["CH4Av"].values.astype(float)
wet = np.isin(cls, WETC); cw = cls[wet]; xw = raw[wet]
base = {c: xw[cw == c].mean() for c in WETC}
budget = lambda r: sum(r[c] * w_c[c] for c in WETC) * k0 / 1e15
B0 = budget(base)
draws, rates = [], []
for _ in range(2000):
    T_ = {}
    for c in WETC:  # only transitions that were observed; classes with fewer than four pairs keep their label
        cnt = C.loc[c].values.astype(float)
        if cnt.sum() < 4:
            T_[c] = np.array([1.0 if x == c else 0.0 for x in WETC]); continue
        p = np.zeros(len(WETC)); obs_ = cnt > 0
        p[obs_] = rng.dirichlet(cnt[obs_]); T_[c] = p
    new = np.array([rng.choice(WETC, p=T_[c]) for c in cw])
    r = {c: (xw[new == c].mean() if (new == c).sum() else base[c]) for c in WETC}
    rates.append(r); draws.append(budget(r))
draws = np.array(draws)
out = {"pairs_used": int(len(P)), "confusion_counts": C.to_dict(), "budget_0C_reference": float(B0),
       "budget_relabelled": {"median": float(np.median(draws)), "ci95": ci(draws), "ratio_to_reference_ci95": ci(draws / B0)},
       "rates_relabelled_median": {c: float(np.median([r[c] for r in rates])) for c in WETC}, "rates_reference": base}
print(json.dumps(out), flush=True)
save_json(out, "e26_label_impact.json")
print("E26_DONE")
