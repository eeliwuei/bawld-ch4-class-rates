#!/usr/bin/env python3
"""E17b: distances of the purged designs and record-selection counts (provenance for text numbers)."""
import sys, csv
sys.path.insert(0, "/deepet/zhu_wetland_ai/bg_v2/code")
from core import *
df = load(); blk = df["block"].values
geo = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
out = {"geo_purged_median_km": float(np.nanmedian(nearest_train_km(df, purged_folds(geo, blk)))),
       "country_purged_median_km": float(np.nanmedian(nearest_train_km(df, purged_folds(df["Country"].values, blk))))}
rows = list(csv.reader(open("/deepet/zhu_wetland_ai/flux_upscale/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace")))
h = rows[0]; ix = {c: i for i, c in enumerate(h)}; rec = [r for r in rows[1:] if len(r) >= len(h)]
out["terrestrial_records"] = len(rec)
out["chamber_flag_records"] = sum(1 for r in rec if r[ix["Meth"]].strip() == "C")
out["median_publication_lag_years"] = json.load(open(DATA + "/canonical_summary.json"))["median_pub_lag"]
print(out); save_json(out, "e17b_provenance.json")
