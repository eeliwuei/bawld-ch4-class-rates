#!/usr/bin/env python3
"""E17: data-quality numbers quoted in the supplement, computed from the extraction tables."""
import paths as _p  # repository layout (code/paths.py)
import sys
sys.path.insert(0, _p.CODE)
from core import *
from features import merged
df = load(); M = merged(df)
o = lambda a, b: (np.isfinite(a) & np.isfinite(b))
a, b = M["tc_tmean_ann"].values, M["wc_maat"].values; m = o(a, b)
c, d = M["tc_tmean_samp"].values, M["AveGridTemp"].values.astype(float); m2 = o(c, d)
lc = pd.read_csv(ROOT + "/ext/landcover/landcover_record.csv")
coords = pd.read_csv(ROOT + "/ext/landcover/landcover_coord.csv")
out = {"tc_vs_worldclim_maat": {"n": int(m.sum()), "r": float(np.corrcoef(a[m], b[m])[0, 1]), "bias": float(np.mean(a[m] - b[m]))},
       "tc_samp_vs_AveGridTemp": {"n": int(m2.sum()), "r": float(np.corrcoef(c[m2], d[m2])[0, 1]), "bias": float(np.mean(c[m2] - d[m2]))},
       "cci_records_using_1992_map": int((lc["cci_year"] == 1992).sum()),
       "cci_records_target_before_1992": int((lc["cci_year_target"] < 1992).sum()),
       "worldcover_water_coords": int((coords["wc10_px"] == 80).sum()),
       "hand_fix_records_changed": int(np.sum(np.abs(np.log1p(M["hand_r0_native_fixed"].values) - df["hand"].values) > 1e-9)),
       "lat_decimals": df["lat_dec"].value_counts().to_dict(),
       "records_lat_le1_decimal": int((df["lat_dec"] <= 1).sum()), "coords_lat_le1_decimal": int(df.loc[df["lat_dec"] <= 1, "coord_id"].nunique())}
print(out)
save_json(out, "e17_qc.json")
