#!/usr/bin/env python3
"""E8c: area of applicability under two threshold conventions (cross-validated vs within-training)."""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
df = load(); y = df["y"].values; blk = df["block"].values; T = legacy_tiers(df); lobo = groups_to_folds(blk)
out = {}
for an, X in {"gridded_T3": T["T3"], "class": T["CLS"]}.items():
    res = {"cv": np.zeros(len(y), bool), "within": np.zeros(len(y), bool)}
    for tr, te in lobo:
        Z = SimpleImputer(strategy="median").fit(X[tr]).transform(X)
        mu, sd = Z[tr].mean(0), Z[tr].std(0); sd[sd == 0] = 1
        A, Bt = (Z[tr] - mu) / sd, (Z[te] - mu) / sd
        D = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
        mdist = np.mean(D[np.isfinite(D)])
        dte = np.sqrt(((Bt[:, None, :] - A[None, :, :]) ** 2).sum(-1)).min(1) / mdist
        for conv in res:
            Dx = D.copy()
            if conv == "cv":
                Dx[blk[tr][:, None] == blk[tr][None, :]] = np.inf
            d = Dx.min(1) / mdist
            d = d[np.isfinite(d)]
            q1, q3 = np.percentile(d, [25, 75])
            res[conv][te] = dte <= q3 + 1.5 * (q3 - q1)
    out[an] = {k: float(v.mean()) for k, v in res.items()}
    print(an, out[an])
save_json(out, "e8c_aoa.json")
