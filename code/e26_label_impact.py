#!/usr/bin/env python3
"""E26: how much would the budget move if wetland classes were assigned as in the other compilation?

The linked records of e24 give, for each BAWLD-CH4 wetland class, how often the same measurement carries each class
in the compilation of Treat et al. (2018). Transition probabilities are drawn from a Dirichlet over the observed transitions only (classes with fewer than four pairs keep their label),
every static-chamber wetland record is relabelled accordingly, class arithmetic means are recomputed and the 0 degC
budget (BAWLD class areas, WorldClim season, annualisation k) is recomputed, with class areas and season term held fixed. 2000 draws.
A second set of draws first resamples the studies that contribute links, so that the interval reflects how few studies
carry the observed transitions.
"""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *

rng = np.random.default_rng(0)
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
P = pd.read_csv(RES + "/e24_label_pairs.csv")
P = P[P["bawld_cls"].isin(WETC) & P["treat_cls"].isin(WETC)]
C = pd.crosstab(P["bawld_cls"], P["treat_cls"]).reindex(index=WETC, columns=WETC, fill_value=0)
e19 = json.load(open(RES + "/e19_budget.json"))
cells = pd.read_csv(RES + "/e19_cells.csv")
k0 = e19["annualisation"]["k_wetland"]["0.0"]
# per-class area-weighted season days: budget_c = A_c * rate_c * sum_cells(frac_c * area * D0) * k0
w_c = {c: float((cells["A_" + c] * cells["D0"]).sum()) for c in WETC}
df = load()
cls = df["Class"].astype(str).str.strip().values; raw = df["CH4Av"].values.astype(float)
wet = np.isin(cls, WETC); cw = cls[wet]; xw = raw[wet]
base = {c: xw[cw == c].mean() for c in WETC}
budget = lambda r: sum(r[c] * w_c[c] for c in WETC) * k0 / 1e15
B0 = budget(base)


def relabel_draws(n, study_bootstrap):
    draws, rates = [], []
    studies = P["study"].unique()
    for _ in range(n):
        if study_bootstrap:
            Pb = pd.concat([P[P["study"] == s_] for s_ in rng.choice(studies, len(studies), replace=True)])
            Cb = pd.crosstab(Pb["bawld_cls"], Pb["treat_cls"]).reindex(index=WETC, columns=WETC, fill_value=0)
        else:
            Cb = C
        T_ = {}
        for c in WETC:  # only transitions that were observed; classes with fewer than four pairs keep their label
            cnt = Cb.loc[c].values.astype(float)
            if cnt.sum() < 4:
                T_[c] = np.array([1.0 if x == c else 0.0 for x in WETC]); continue
            p = np.zeros(len(WETC)); obs_ = cnt > 0
            p[obs_] = rng.dirichlet(cnt[obs_]); T_[c] = p
        new = np.array([rng.choice(WETC, p=T_[c]) for c in cw])
        r = {c: (xw[new == c].mean() if (new == c).sum() else base[c]) for c in WETC}
        rates.append(r); draws.append(budget(r))
    return np.array(draws), rates


draws, rates = relabel_draws(2000, False)
draws_s, _ = relabel_draws(2000, True)
off = P[P["bawld_cls"] != P["treat_cls"]]
out = {"pairs_used": int(len(P)), "n_studies": int(P["study"].nunique()), "n_studies_with_transitions": int(off["study"].nunique()),
       "transitions_by_study": {f"{a}->{b}": sorted(set(g["study"])) for (a, b), g in off.groupby(["bawld_cls", "treat_cls"])},
       "confusion_counts": C.to_dict(), "budget_0C_reference": float(B0),
       "budget_relabelled": {"median": float(np.median(draws)), "ci95": ci(draws), "ratio_to_reference_ci95": ci(draws / B0),
                             "ratio_median": float(np.median(draws / B0))},
       "budget_relabelled_study_bootstrap": {"median": float(np.median(draws_s)), "ci95": ci(draws_s), "ratio_to_reference_ci95": ci(draws_s / B0),
                                             "ratio_median": float(np.median(draws_s / B0))},
       "rates_relabelled_median": {c: float(np.median([r[c] for r in rates])) for c in WETC}, "rates_reference": base}
print(json.dumps(out), flush=True)
save_json(out, "e26_label_impact.json")
print("E26_DONE")
