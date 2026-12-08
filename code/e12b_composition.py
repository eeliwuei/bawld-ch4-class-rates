#!/usr/bin/env python3
"""E12b: class composition of chamber records vs mapped (BAWLD) class areas around each geographic cluster."""
import paths as _p  # repository layout (code/paths.py)
import sys, struct
sys.path.insert(0, _p.CODE)
from core import *
df = load(); cls = df["Class"].astype(str).str.strip().values
geo = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
E = pd.read_csv(RES + "/e12_budget_transfer.csv")
B = _p.SRC + "/data/bawld_lc/BAWLD_V1.dbf"
f_ = open(B, "rb"); hdr = f_.read(32); nrec, hlen, rlen = struct.unpack("<I H H", hdr[4:12]); flds = []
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
MAPC = {"Bog": "BOG", "Fen": "FEN", "Marshes": "MAR", "PermBog": "PEB", "PermWet": "WTU", "UpTundra": "TUN", "Boreal": "BOR"}
clat = np.array([float(v["Lat"]) for v in cells]); clon = np.array([float(v["Long"]) for v in cells])
area = (111.32 * 0.5) * (111.32 * 0.5 * np.cos(np.radians(clat)))
frac = {c: np.array([float(v[m]) if v[m] not in ("", "-") else 0.0 for v in cells]) / 100.0 for c, m in MAPC.items()}
rows = []
for _, r in E.iterrows():
    te = np.where(geo == r["cluster"])[0]
    present = r["classes"].split(";")
    D = gc_km(df["lat"].values[te], df["lon"].values[te], clat, clon).min(0); sel = D <= 250
    A = np.array([(frac[c][sel] * area[sel]).sum() for c in present]); A = A / A.sum()
    n = np.array([(cls[te] == c).sum() for c in present], float); n = n / n.sum()
    tvd = 0.5 * np.abs(A - n).sum()
    wet = [i for i, c in enumerate(present) if c not in ("UpTundra", "Boreal")]
    rows.append(dict(cluster=int(r["cluster"]), classes=r["classes"], total_variation_distance=float(tvd),
                     wetland_share_area=float(A[wet].sum()), wetland_share_records=float(n[wet].sum())))
R = pd.DataFrame(rows)
R["ratio_finite"] = np.isfinite(E["ratio_out"].values)
print(R.round(3).to_string())
R = R[R["ratio_finite"]]
save_json({"clusters": rows, "median_tvd": float(R["total_variation_distance"].median()),
           "median_wetland_share_area": float(R["wetland_share_area"].median()),
           "median_wetland_share_records": float(R["wetland_share_records"].median())}, "e12b_composition.json")
