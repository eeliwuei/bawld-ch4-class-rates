#!/usr/bin/env python3
"""Build the canonical analysis table for the v2 experiments.

Selection rule (unchanged from the published analysis): BAWLD-CH4 terrestrial,
finite log.CH4, method flag C  ->  510 records, 91 sites, 102 studies, 56 blocks.
Record order is identical to the legacy scripts so fold indices are comparable.

Outputs (data/):
  canonical_records.csv   one row per record, ids, target, legacy predictors,
                          field attributes, parsed observation years and months
  coords.csv              the distinct record coordinates with their precision
  record_months.csv       long table (rec, year, month) for time matching
"""
import csv, re, struct, sys, json
import numpy as np
import rasterio

B = "/deepet/zhu_wetland_ai/flux_upscale"
OUT = "/deepet/zhu_wetland_ai/bg_v2/data"
MISS = {"", "-", "NA", "NAN", "NULL", "#N/A", "na", "nan"}


def fn(s):
    s = (s or "").strip()
    if s in MISS:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


rows = [r for r in csv.reader(open(B + "/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace"))]
h = rows[0]
ix = {c: i for i, c in enumerate(h)}
rec_all = [(k, r) for k, r in enumerate(rows[1:]) if len(r) >= len(h)]
C = lambda r, n: (r[ix[n]] if ix[n] < len(r) else "")
k545 = [(k, r) for k, r in rec_all if np.isfinite(fn(C(r, "log.CH4")))]

pr = [q for q in csv.reader(open(B + "/data/proxies_cache.csv", encoding="utf-8"))]
pj = {c: i for i, c in enumerate(pr[0])}
P545 = np.array([[fn(q[pj[c]]) for c in ("wad2m", "hand", "ccism_sm")] for q in pr[1:]])
assert len(P545) == len(k545), (len(P545), len(k545))
cm = np.array([C(r, "Meth").strip() == "C" for _, r in k545])
keep = [kr for kr, m in zip(k545, cm) if m]
PX = P545[cm]
N = len(keep)

lat = np.array([fn(C(r, "LatDec")) for _, r in keep])
lon = np.array([fn(C(r, "LongDec")) for _, r in keep])
with rasterio.open(B + "/data/worldclim/wc2.1_10m_bio_1.tif") as s1, \
        rasterio.open(B + "/data/worldclim/wc2.1_10m_bio_12.tif") as s2:
    p = list(zip(lon, lat))
    maat = np.array([v[0] for v in s1.sample(p)], float)
    mapp = np.array([v[0] for v in s2.sample(p)], float)
maat[maat < -1e30] = np.nan
mapp[mapp < -1e30] = np.nan

# BAWLD v1 land cover, nearest cell centroid (same rule as the published tier-3.5 arm)
f = open(B + "/data/bawld_lc/BAWLD_V1.dbf", "rb")
hdr = f.read(32)
nrec, hlen, rlen = struct.unpack("<I H H", hdr[4:12])
flds = []
for _ in range((hlen - 33) // 32):
    d = f.read(32)
    if d[0:1] in (b"\r", b""):
        break
    flds.append((d[0:11].split(b"\x00")[0].decode("latin1"), d[16]))
f.seek(hlen)
GCLS = ["GLA", "ROC", "TUN", "BOR", "WET", "PEB", "WTU", "MAR", "BOG", "FEN", "LAK", "RIV"]
cells = []
for _ in range(nrec):
    rr = f.read(rlen)
    if len(rr) < rlen:
        break
    off = 1
    v = {}
    for nm, ln in flds:
        v[nm] = rr[off:off + ln].decode("latin1").strip()
        off += ln
    cells.append(v)
clon = np.array([float(v["Long"]) for v in cells])
clat = np.array([float(v["Lat"]) for v in cells])
CL = np.array([[fn(v.get(c, "")) for c in GCLS] for v in cells])
G = np.full((N, len(GCLS)), np.nan)
goff = np.full(N, np.nan)
gidx = np.full(N, -1)
for i in range(N):
    dlon = (clon - lon[i] + 180) % 360 - 180
    d = (clat - lat[i]) ** 2 + (dlon * np.cos(np.radians(lat[i]))) ** 2
    j = int(np.argmin(d))
    G[i] = CL[j]
    goff[i] = np.sqrt(d[j])
    gidx[i] = j

# connected study-site blocks (union-find on RefID x SiteID), same id assignment order
site = np.array([C(r, "SiteID").strip() for _, r in keep])
ref = np.array([C(r, "RefID").strip() for _, r in keep])
par = {}


def find(x):
    par.setdefault(x, x)
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


for a, b in zip(ref, site):
    par[find(("R", a))] = find(("S", b))
rid = {}
blk = []
for s in site:
    r_ = find(("S", s))
    if r_ not in rid:
        rid[r_] = len(rid)
    blk.append(rid[r_])
blk = np.array(blk)

# ---- observation years ----
def parse_years(s):
    s = (s or "").strip()
    if s in MISS:
        return []
    out = []
    for part in re.split(r"[,;/]", s):
        part = part.strip()
        m = re.match(r"^(\d{4})\s*-\s*(\d{4})$", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out += list(range(min(a, b), max(a, b) + 1))
            continue
        m = re.match(r"^(\d{4})$", part)
        if m:
            out.append(int(m.group(1)))
    return sorted(set(out))


MONTH_TOK = [("Ap", 4), ("Jn", 6), ("M", 5), ("J", 7), ("A", 8), ("S", 9), ("O", 10)]


def parse_months(s):
    s = (s or "").strip()
    if s in MISS:
        return []
    out, i = [], 0
    while i < len(s):
        for tok, mo in MONTH_TOK:
            if s.startswith(tok, i):
                out.append(mo)
                i += len(tok)
                break
        else:
            raise ValueError("unparsed month code %r in %r" % (s[i:], s))
    return sorted(set(out))


years = [parse_years(C(r, "Years")) for _, r in keep]
ypub = np.array([fn(C(r, "Year.P")) for _, r in keep])
months = [parse_months(C(r, "SampMonths")) for _, r in keep]
mnum = np.array([fn(C(r, "Month.Numbers")) for _, r in keep])
# consistency check between parsed months and the compiler's month count
bad = [(i, C(keep[i][1], "SampMonths"), mnum[i]) for i in range(N)
       if months[i] and np.isfinite(mnum[i]) and len(months[i]) != int(mnum[i])]
# imputation rules, each flagged: missing years -> publication year minus the median
# observed lag; missing months -> the modal window (July-August)
lag = [ypub[i] - max(years[i]) for i in range(N) if years[i] and np.isfinite(ypub[i])]
med_lag = int(np.median(lag))
year_imp = np.zeros(N, int)
mon_imp = np.zeros(N, int)
for i in range(N):
    if not years[i]:
        years[i] = [int(ypub[i] - med_lag)] if np.isfinite(ypub[i]) else [2000]
        year_imp[i] = 1
    if not months[i]:
        months[i] = [7, 8]
        mon_imp[i] = 1

def decimals(s):
    s = (s or "").strip()
    return len(s.split(".")[1]) if "." in s else 0


latdec = np.array([decimals(C(r, "LatDec")) for _, r in keep])
londec = np.array([decimals(C(r, "LongDec")) for _, r in keep])
coord_key = np.array(["%.6f,%.6f" % (a, b) for a, b in zip(lat, lon)])
ucoord = list(dict.fromkeys(coord_key))
cid = np.array([ucoord.index(k) for k in coord_key])

FIELD_COLS = ["Class", "Country", "Ecosystem", "Seas", "BIOME", "PfReg", "PfConA",
              "Sedge", "Sphag", "Moss", "Trees", "Shrubs", "Dataset"]
NUM_COLS = ["CH4Av", "log.CH4", "WTAv", "MAAT", "MAP", "AveGridTemp", "Annual.Temp", "CD_Pcp_An",
            "TSoilA", "TsoilB", "pH"]
hdr_out = (["rec", "src_row", "SiteID", "RefID", "block", "coord_id", "lat", "lon", "lat_dec", "lon_dec",
            "y_log10p10", "wc_maat", "wc_map", "wad2m", "hand", "ccism_sm", "bawld_cell", "bawld_off_deg"]
           + ["g_" + c for c in GCLS]
           + [c.replace(".", "_") for c in NUM_COLS] + [c for c in FIELD_COLS]
           + ["years", "year_first", "year_last", "year_imputed", "months", "months_imputed", "SampMonths"])
with open(OUT + "/canonical_records.csv", "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(hdr_out)
    for i, (k, r) in enumerate(keep):
        av = fn(C(r, "CH4Av"))
        w.writerow([i, k, site[i], ref[i], int(blk[i]), int(cid[i]), lat[i], lon[i], latdec[i], londec[i],
                    np.log10(av + 10.0), maat[i], mapp[i], PX[i, 0], PX[i, 1], PX[i, 2], int(gidx[i]), goff[i]]
                   + list(G[i])
                   + [fn(C(r, c)) for c in NUM_COLS] + [C(r, c).strip() for c in FIELD_COLS]
                   + [";".join(map(str, years[i])), min(years[i]), max(years[i]), year_imp[i],
                      ";".join(map(str, months[i])), mon_imp[i], C(r, "SampMonths").strip()])
with open(OUT + "/coords.csv", "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(["coord_id", "lat", "lon", "lat_dec", "lon_dec", "n_records", "sites"])
    for j, k in enumerate(ucoord):
        m = cid == j
        w.writerow([j, lat[m][0], lon[m][0], latdec[m].min(), londec[m].min(), int(m.sum()),
                    ";".join(sorted(set(site[m])))])
with open(OUT + "/record_months.csv", "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(["rec", "coord_id", "year", "month"])
    for i in range(N):
        for yy in years[i]:
            for mo in months[i]:
                w.writerow([i, int(cid[i]), yy, mo])

summary = dict(n_records=N, n_sites=len(set(site)), n_studies=len(set(ref)), n_blocks=int(blk.max() + 1),
               n_coords=len(ucoord), year_imputed=int(year_imp.sum()), months_imputed=int(mon_imp.sum()),
               median_pub_lag=med_lag, month_count_mismatch=len(bad), month_mismatch_examples=bad[:8],
               year_range=[int(min(min(y) for y in years)), int(max(max(y) for y in years))],
               negative_records=int((np.array([fn(C(r, 'CH4Av')) for _, r in keep]) < 0).sum()))
json.dump(summary, open(OUT + "/canonical_summary.json", "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
