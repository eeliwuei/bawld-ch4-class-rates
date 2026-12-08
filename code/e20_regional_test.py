#!/usr/bin/env python3
"""E20: regional area-weighted test with a two-stratum comparator and sensitivity.

For each geographic cluster (spherical k-means on record coordinates), BAWLD class areas within a radius
of the cluster's records are weighted by
  in   : the cluster's own class means (reference)
  class: class means from records outside the cluster, shared blocks purged
  two  : one wetland and one upland rate from outside the cluster (two strata)
  one  : a single rate from outside the cluster over all represented classes
Variants: all represented classes, and wetland classes only (then "one" is a single wetland rate).
Sensitivity: radius 100/250/500 km, k = 8/10/12. Cluster bootstrap interval of the median |log10 ratio|.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, struct
sys.path.insert(0, _p.CODE)
from core import *

df = load()
raw = df["CH4Av"].values.astype(float); cls = df["Class"].astype(str).str.strip().values; blk = df["block"].values
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]; UPC = ["UpTundra", "Boreal"]
MAPC = {"Bog": "BOG", "Fen": "FEN", "Marshes": "MAR", "PermBog": "PEB", "PermWet": "WTU", "UpTundra": "TUN", "Boreal": "BOR"}
f_ = open(_p.SRC + "/data/bawld_lc/BAWLD_V1.dbf", "rb"); hdr = f_.read(32)
nrec, hlen, rlen = struct.unpack("<I H H", hdr[4:12]); flds = []
for _ in range((hlen - 33) // 32):
    d_ = f_.read(32)
    if d_[0:1] in (b"\r", b""): break
    flds.append((d_[0:11].split(b"\x00")[0].decode("latin1"), d_[16]))
f_.seek(hlen); cells = []
for _ in range(nrec):
    rr = f_.read(rlen)
    if len(rr) < rlen: break
    o = 1; v = {}
    for nm, ln in flds: v[nm] = rr[o:o + ln].decode("latin1").strip(); o += ln
    cells.append(v)
clat = np.array([float(v["Lat"]) for v in cells]); clon = np.array([float(v["Long"]) for v in cells])
area = np.array([float(v["Shp_Area"]) for v in cells]) / 1e6
frac = {c: np.array([float(v[m]) if v[m] not in ("", "-") else 0.0 for v in cells]) / 100.0 for c, m in MAPC.items()}
LAT, LON = df["lat"].values, df["lon"].values
rng = np.random.default_rng(0)


def one_config(k, RAD, classes):
    geo = geo_clusters(LAT, LON, k=k, seed=0)
    rows = []
    for gcl in sorted(set(geo)):
        te = np.where(geo == gcl)[0]
        tr = np.where((geo != gcl) & ~np.isin(blk, np.unique(blk[te])))[0]
        D = gc_km(LAT[te], LON[te], clat, clon).min(0)
        sel = D <= RAD
        A = {c: float((frac[c][sel] * area[sel]).sum()) for c in classes}
        present = [c for c in classes if (cls[te] == c).sum() >= 2 and (cls[tr] == c).sum() >= 5 and A[c] > 0]
        if not present:
            continue
        mu_in = {c: raw[te][cls[te] == c].mean() for c in present}
        mu_out = {c: raw[tr][cls[tr] == c].mean() for c in present}
        F_in = sum(A[c] * mu_in[c] for c in present)
        if F_in <= 0:
            continue
        F_cls = sum(A[c] * mu_out[c] for c in present)
        F_one = sum(A[c] for c in present) * raw[tr][np.isin(cls[tr], present)].mean()
        F_two = 0.0
        for grp in (WETC, UPC):
            pg = [c for c in present if c in grp]
            if pg:
                F_two += sum(A[c] for c in pg) * raw[tr][np.isin(cls[tr], pg)].mean()
        rows.append(dict(k=k, radius=RAD, cluster=int(gcl), n_records=len(te), classes=";".join(present),
                         n_in=";".join(f"{c}:{(cls[te] == c).sum()}" for c in present),
                         wet_area_share=sum(A[c] for c in present if c in WETC) / sum(A[c] for c in present),
                         F_in=F_in, r_class=F_cls / F_in, r_two=F_two / F_in, r_one=F_one / F_in))
    return pd.DataFrame(rows)


def summarise(E):
    """median |log10 ratio| per comparator; clusters resampled jointly for all comparators (paired)"""
    s = {"clusters": int(len(E))}
    a = {m: np.abs(np.log10(E["r_" + m].values)) for m in ["class", "two", "one"]}
    idx = [rng.integers(0, len(E), len(E)) for _ in range(4000)]
    bs = {m: np.array([np.median(a[m][i]) for i in idx]) for m in a}
    for m in a:
        s[m] = {"median_abs_log10": float(np.median(a[m])), "ci95": ci(bs[m]), "within_x2": int((a[m] <= np.log10(2)).sum()),
                "median_log10": float(np.median(np.log10(E["r_" + m].values)))}
    for m in ["two", "one"]:
        dlt = bs["class"] - bs[m]
        s["class_minus_" + m] = {"median_diff": float(np.median(a["class"]) - np.median(a[m])), "ci95": ci(dlt), "share_le0": float(np.mean(dlt <= 0))}
    return s


out = {}
allrows = []
for scope, classes in [("all_classes", list(MAPC)), ("wetland_only", WETC)]:
    out[scope] = {}
    for k in [8, 10, 12]:
        for RAD in [100, 250, 500]:
            E = one_config(k, RAD, classes)
            E["scope"] = scope
            allrows.append(E)
            out[scope][f"k{k}_r{RAD}"] = summarise(E)
            s = out[scope][f"k{k}_r{RAD}"]
            print(scope, k, RAD, s["clusters"], {m: (round(s[m]["median_abs_log10"], 3), s[m]["within_x2"]) for m in ["class", "two", "one"]}, {m: [round(x, 3) for x in s["class_minus_" + m]["ci95"]] for m in ["two", "one"]}, flush=True)
pd.concat(allrows).to_csv(RES + "/e20_regional_test.csv", index=False)
save_json(out, "e20_regional_test.json")
print("E20_DONE")
