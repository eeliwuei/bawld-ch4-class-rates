"""Feature-set registry. A spec is a '+'-joined list of tokens; each token resolves to columns.

Legacy tokens: LOC, CLIM (WorldClim), HYD (WAD2M/HAND/CCI-SM), BAWLD (0.5 deg fractions), CLS (field
class one-hot, non-deployable for point mode), VEG (field vegetation, non-deployable).
Extended tokens read the external extraction tables (joined on rec or coord_id) and select columns
by regular expression: e.g. 're:^wc10_.*_r500$'. Named shortcuts are in SHORT.
"""
import os, re
import numpy as np
import pandas as pd
from core import onehot, veg_onehot, ROOT

EXT = {
    "tc_rec": ROOT + "/ext/climate/terraclimate_record.csv",
    "tc_coord": ROOT + "/ext/climate/terraclimate_coord_clim.csv",
    "lc_coord": ROOT + "/ext/landcover/landcover_coord.csv",
    "lc_rec": ROOT + "/ext/landcover/landcover_record.csv",
    "ts_coord": ROOT + "/ext/terrain_rs/terrain_soil_coord.csv",
    "rs_coord": ROOT + "/ext/terrain_rs/rs_coord.csv",
    "rs_rec": ROOT + "/ext/terrain_rs/rs_record.csv",
}
LEGACY = {
    "LOC": ["lat", "lon"],
    "CLIM": ["wc_maat", "wc_map"],
    "HYD": ["wad2m", "hand", "ccism_sm"],
    "BAWLD": ["g_WET", "g_PEB", "g_WTU", "g_MAR", "g_BOG", "g_FEN", "g_TUN", "g_BOR", "g_LAK", "g_RIV"],
    "AGT": ["AveGridTemp"],
}
SHORT = {}


def merged(df):
    """df joined with every external table that exists (rec-level then coord-level)."""
    out = df.copy()
    for k, path in EXT.items():
        if not os.path.exists(path) and k == "tc_rec" and os.path.exists(path.replace(".csv", "_interim.csv")):
            path = path.replace(".csv", "_interim.csv")
        if not os.path.exists(path):
            continue
        t = pd.read_csv(path)
        key = "rec" if k.endswith("_rec") else "coord_id"
        if key not in t.columns:
            continue
        t = t.drop(columns=[c for c in t.columns if c in out.columns and c != key])
        out = out.merge(t, on=key, how="left")
    assert len(out) == len(df)
    return out


def resolve(m, tok):
    if tok in LEGACY:
        return LEGACY[tok]
    if tok in SHORT:
        return [c for t in SHORT[tok].split("+") for c in resolve(m, t)]
    if tok.startswith("re:"):
        rx = re.compile(tok[3:])
        cols = [c for c in m.columns if rx.search(c)]
        if not cols:
            raise KeyError("no columns match " + tok)
        return cols
    if tok in m.columns:
        return [tok]
    raise KeyError(tok)


def build(df, spec, return_frame=False):
    m = merged(df)
    blocks, names = [], []
    for tok in spec.split("+"):
        tok = tok.strip()
        if tok == "CLS":
            X, lv = onehot(df["Class"])
            blocks.append(X); names += ["cls_" + l for l in lv]
        elif tok == "VEG":
            X, nm = veg_onehot(df)
            blocks.append(X); names += nm
        else:
            cols = resolve(m, tok)
            blocks.append(m[cols].apply(pd.to_numeric, errors="coerce").values.astype(float)); names += cols
    X = np.column_stack(blocks)
    return (X, names, m) if return_frame else (X, names)
