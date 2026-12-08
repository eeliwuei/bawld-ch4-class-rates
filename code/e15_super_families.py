#!/usr/bin/env python3
"""E15: nested super learner (e2_learners.py) on the best extraction of each predictor family and on all families combined."""
import paths as _p  # repository layout (code/paths.py)
import subprocess, sys
SPECS = {
 "fam_gsw250": "LOC+CLIM+HYD+re:^gsw_(occ_mean|occ_gt0|occ_gt50|seas_mean)_r250$",
 "fam_wc1000": "LOC+CLIM+HYD+re:^wc10_(tree|shrub|grass|herbwet|mosslichen|water|bare|snowice)_r1000$",
 "fam_cci300": "LOC+CLIM+HYD+re:^cci_(tree|shrub|grass|herb_all|flooded|lichenmoss|sparse|water|bare|snow)_r300$",
 "fam_glwd2000": "LOC+CLIM+HYD+re:^glwd_g_(peat_ab_open|peat_ab_forest|nonpeat_open|nonpeat_forest|openwater|wet_all)_r2000$",
 "fam_terrain250": "LOC+CLIM+HYD+re:^(hand_med|hand_mean|hand_p10|hand_p90|hand_lt1|hand_lt5|twi_med|twi_mean|slope_mean|tpi300_mean)_r250$",
 "fam_tcanom": "LOC+CLIM+HYD+re:^tcanom_(tmean|soil|ppt)_samp$",
 "fam_all": "LOC+CLIM+HYD+re:^tc_(tmean|ppt|soil|aet|pet|def)_samp$+re:^gsw_(occ_mean|occ_gt0)_r250$+re:^wc10_(tree|shrub|grass|herbwet|mosslichen|water)_r1000$+re:^cci_(flooded|lichenmoss|tree|water)_r300$+re:^glwd_g_(peat_all|nonpeat_open|openwater)_r2000$+re:^(hand_med|twi_med|slope_mean)_r250$+re:^sg_soc_0_5_r500$+re:^pf_perprob_r0$+re:^modis_ndvi_ja_3x3$",
}
for tag, spec in SPECS.items():
    print("RUN", tag, flush=True)
    subprocess.run([sys.executable, _p.CODE + "/e2_learners.py", tag, spec], check=False)
print("E15_DONE")
