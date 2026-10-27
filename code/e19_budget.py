#!/usr/bin/env python3
"""E19: boreal-Arctic wetland CH4 budget from BAWLD class areas and chamber class rates, with uncertainty,
compared with the gridded product of Kuhn et al. (2025).

cell emission (mg yr-1) = sum_c A_c,cell * rate_c,region(cell) * D_cell * k_ann
  A_c,cell : BAWLD class fraction x cell area (classes BOG FEN MAR PEB WTU)
  rate_c   : arithmetic mean growing-season chamber flux of the matching field class (mg m-2 d-1)
  D_cell   : growing-season length, days in months with WorldClim 2.1 mean temperature above a threshold
  k_ann    : annual / (growing-season mean x season days), from wetland-class chamber records reporting both,
             estimated as a ratio of sums (summed annual flux / summed growing-season mean x days), the flux-weighted
             estimator that an areal sum needs; the median of record ratios is reported as an alternative,
             computed with the same temperature threshold as D_cell
Uncertainty (Monte Carlo):
  rates    : block bootstrap of the chamber records
  transfer : regional level-transfer ratios (held-out / training class mean, purged geo-cluster or country
             designs, floored at zero and divided by each class's mean ratio so that the term widens the
             interval without moving its expectation); each region (the Voronoi cell of a chamber cluster)
             draws the ratio profile of one held-out unit, independently across regions ("regional"), or one
             profile for the whole domain ("domain-wide"); uncentred ratios as a sensitivity
  areas    : BAWLD low/high class fractions taken as 5th/95th percentiles, one draw per class shared by all cells,
             between-class correlation calibrated so that the summed wetland area reproduces WET_L/WET_H
  season   : threshold 0, 1, 2 or 3 degC (Kuhn et al. 2025 use 1 degC)
  k_ann    : site bootstrap of the annualisation ratio
Also: estimator, class-scheme and country-jackknife sensitivities, and attribution against Kuhn et al. (2025)
using their per-cell growing-season days and non-growing-season factors.
"""
import sys, struct, csv
sys.path.insert(0, "/deepet/zhu_wetland_ai/bg_v2/code")
from core import *
import rasterio, geopandas as gpd
from scipy.stats import spearmanr

rng = np.random.default_rng(0)
rng_s = np.random.default_rng(1)
NMC = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
df = load()
raw = df["CH4Av"].values.astype(float); cls = df["Class"].astype(str).str.strip().values; blk = df["block"].values
site = df["SiteID"].values; N = len(df)
MAP = {"Bog": "BOG", "Fen": "FEN", "Marshes": "MAR", "PermBog": "PEB", "PermWet": "WTU"}
WETC = list(MAP)
out = {}

# ---- BAWLD cells
f_ = open("/deepet/zhu_wetland_ai/flux_upscale/data/bawld_lc/BAWLD_V1.dbf", "rb"); hdr = f_.read(32)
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
fl = lambda k: np.array([float(x[k]) if x[k] not in ("", "-") else 0.0 for x in cells])
cid = fl("Cell_ID").astype(int); lat = fl("Lat"); lon = fl("Long"); area = fl("Shp_Area")
A = {c: fl(m) / 100 * area for c, m in MAP.items()}
AL = {c: np.minimum(fl(m + "_L") / 100 * area, A[c]) for c, m in MAP.items()}
AH = {c: np.maximum(fl(m + "_H") / 100 * area, A[c]) for c, m in MAP.items()}
Awet = sum(A.values())
WL, WH = fl("WET_L") / 100 * area, fl("WET_H") / 100 * area
from scipy.stats import norm


def area_draw(z):
    """z: dict class -> standard normal; L/H are the 5th/95th percentiles, all cells share the draw"""
    return {c: np.maximum(np.where(z[c] >= 0, A[c] + z[c] / 1.645 * (AH[c] - A[c]), A[c] + z[c] / 1.645 * (A[c] - AL[c])), 0) for c in WETC}


def zdraw(rho, g):
    z0 = g.standard_normal()
    return {c: np.sqrt(rho) * z0 + np.sqrt(1 - rho) * g.standard_normal() for c in WETC}


tgt = (WL.sum(), WH.sum()); best = None
for rho in np.linspace(0, 1, 21):
    g_ = np.random.default_rng(1)
    tot = np.array([sum(v.sum() for v in area_draw(zdraw(rho, g_)).values()) for _ in range(2000)])
    q = np.percentile(tot, [5, 95]); err = abs(q[0] - tgt[0]) + abs(q[1] - tgt[1])
    if best is None or err < best[1]:
        best = (rho, err, q)
RHO = float(best[0])
out["area_correlation"] = {"rho": RHO, "wet_L_H_Mkm2": [tgt[0] / 1e12, tgt[1] / 1e12], "reproduced_5_95_Mkm2": [best[2][0] / 1e12, best[2][1] / 1e12]}
print("area rho", out["area_correlation"], flush=True)
out["n_cells"] = int(len(lat))
out["wetland_area_Mkm2"] = {c: [float(AL[c].sum() / 1e12), float(A[c].sum() / 1e12), float(AH[c].sum() / 1e12)] for c in WETC}
out["wetland_area_Mkm2"]["total"] = [float(sum(AL[c].sum() for c in WETC) / 1e12), float(Awet.sum() / 1e12), float(sum(AH[c].sum() for c in WETC) / 1e12)]

# ---- WorldClim 2.1 10' monthly mean temperature
W = ROOT + "/ext/worldclim_tavg/wc2.1_10m_tavg_{:02d}.tif"
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def wc(lons, lats):
    T_ = np.zeros((len(lats), 12))
    for m in range(12):
        with rasterio.open(W.format(m + 1)) as r:
            T_[:, m] = [v[0] for v in r.sample(list(zip(lons, lats)))]
    T_[T_ < -1e30] = np.nan
    return T_


T = wc(lon, lat)
miss = np.isnan(T).all(1)
if miss.any():  # coastal cells whose centre falls on sea: nearest land cell
    from sklearn.neighbors import BallTree
    ok = np.where(~miss)[0]
    j = BallTree(np.radians(np.c_[lat[ok], lon[ok]]), metric="haversine").query(np.radians(np.c_[lat[miss], lon[miss]]), k=1)[1][:, 0]
    T[miss] = T[ok[j]]
out["cells_without_climate_filled"] = int(miss.sum())


def season(thr, T_=T):
    return np.nansum(np.where(T_ > thr, DAYS, 0.0), axis=1)


D0 = season(0.0)
gs_T = np.nanmean(T[:, 4:9], axis=1)  # May-Sep mean
Tr = wc(df["lon"].values, df["lat"].values)
out["season_days"] = {"cell_area_weighted_mean_wetland": float((D0 * Awet).sum() / Awet.sum()),
                      "chamber_records_median": float(np.median(season(0.0, Tr)))}

# ---- annualisation factor (wetland-class chamber records reporting both annual and growing-season flux)
rows = list(csv.reader(open("/deepet/zhu_wetland_ai/flux_upscale/data/bawld_terrestrial.csv", encoding="utf-8", errors="replace")))
h = rows[0]; ix = {c: i for i, c in enumerate(h)}; R = [r for r in rows[1:] if len(r) >= len(h)]
num = lambda r, c: float(r[ix[c]]) if r[ix[c]].strip() not in ("", "-", "NA") else np.nan
ann = [(num(r, "LatDec"), num(r, "LongDec"), num(r, "CH4Av"), num(r, "CH4An"), r[ix["SiteID"]].strip(), r[ix["Class"]].strip()) for r in R
       if r[ix["Meth"]].strip() == "C" and np.isfinite(num(r, "CH4An")) and np.isfinite(num(r, "CH4Av"))]
n_ann_all = len(ann)
wet_both = [a for a in ann if a[5] in WETC]
ann_all = [a for a in ann if a[2] > 5 and a[3] > 0]
ann_lo = [a for a in ann if a[5] in WETC and a[2] > 0 and a[3] > 0]
d_lo = season(0.0, wc([a[1] for a in ann_lo], [a[0] for a in ann_lo]))
k_lo = float(1000 * sum(a[3] for a, d in zip(ann_lo, d_lo) if d > 0) / sum(a[2] * d for a, d in zip(ann_lo, d_lo) if d > 0))
Tann = wc([a[1] for a in ann_all], [a[0] for a in ann_all])
wsel = np.array([a[5] in WETC for a in ann_all])
THR = [0.0, 1.0, 2.0, 3.0]
KR = {t: np.array([a[3] * 1000 / (a[2] * d) if d > 0 else np.nan for a, d in zip(ann_all, season(t, Tann))]) for t in THR}
ksite = np.array([a[4] for a in ann_all])
AN_ = np.array([a[3] for a in ann_all]); AV_ = np.array([a[2] for a in ann_all]); DD_ = {t: season(t, Tann) for t in THR}


def kest(t, sel):
    """ratio of sums over the selected records (indices or boolean mask) with a season at threshold t"""
    sel = np.asarray(sel)
    if sel.dtype == bool:
        sel = np.where(sel)[0]
    sel = sel[DD_[t][sel] > 0]
    return float(1000 * AN_[sel].sum() / (AV_[sel] * DD_[t][sel]).sum())
out["annualisation"] = {"n_records_both": n_ann_all, "n_wetland_both": len(wet_both), "n_wetland_both_sites": len(set(a[4] for a in wet_both)),
                        "excluded_wetland_low_flux": {cl: int(n) for cl, n in pd.Series([a[5] for a in wet_both if not (a[2] > 5 and a[3] > 0)]).value_counts().items()},
                        "k_0C_wetland_flux_above_0": k_lo, "n_wetland_flux_above_0": len(ann_lo), "n_records_positive": int(len(ann_all)), "n_wetland_records": int(wsel.sum()),
                        "n_wetland_sites": int(len(set(ksite[wsel]))), "classes": pd.Series([a[5] for a in ann_all]).value_counts().to_dict(),
                        "median_k_wetland": {str(t): float(np.nanmedian(KR[t][wsel])) for t in THR}, "n_zero_season": {str(t): int(np.isnan(KR[t][wsel]).sum()) for t in THR},
                        "iqr_k_wetland_0C": [float(np.nanpercentile(KR[0.0][wsel], 25)), float(np.nanpercentile(KR[0.0][wsel], 75))],
                        "median_k_all_classes": {str(t): float(np.nanmedian(KR[t])) for t in THR},
                        "ratio_of_sums_k_wetland": {str(t): kest(t, wsel) for t in THR},
                        "mean_k_wetland": {str(t): float(np.nanmean(KR[t][wsel])) for t in THR},
                        "estimator": "ratio_of_sums"}
out["annualisation"]["k_wetland"] = out["annualisation"]["ratio_of_sums_k_wetland"]
k0 = kest(0.0, wsel)
usite = pd.unique(ksite[wsel]); ksi = {s_: np.where(wsel & (ksite == s_))[0] for s_ in usite}
print("k_ann", out["annualisation"], flush=True)


GROUP2 = {"Bog": "nonpf", "Fen": "nonpf", "Marshes": "nonpf", "PermBog": "pf", "PermWet": "pf"}


def class_means(idx, weight="record", scheme="class"):
    """returns dict class -> rate (mg m-2 d-1); scheme class | group2 | single; weight record | site | block | backlog"""
    d = pd.DataFrame({"r": raw[idx], "c": cls[idx], "s": site[idx], "b": blk[idx]})
    d = d[d["c"].isin(WETC)]
    key = d["c"] if scheme == "class" else (d["c"].map(GROUP2) if scheme == "group2" else pd.Series("all", index=d.index))
    d = d.assign(k=key.values)
    if weight == "backlog":
        m = d.groupby("k")["r"].apply(lambda v: 10 ** np.log10(v + 10).mean() - 10).to_dict()
    else:
        if weight in ("site", "block"):
            d = d.groupby(["k", "s" if weight == "site" else "b"])["r"].mean().reset_index()
        m = d.groupby("k")["r"].mean().to_dict()
    if scheme == "class":
        return m
    return {c: m[GROUP2[c] if scheme == "group2" else "all"] for c in WETC}


def emission(rate_cell, D, k, areas):
    """rate_cell: dict class -> rate (scalar or per-cell array, mg m-2 d-1); returns per-cell Tg yr-1"""
    return sum(areas[c] * rate_cell[c] for c in WETC) * D * k / 1e15


one = np.ones(len(lat))
ALL = np.arange(N)
point = {}
for w in ["record", "site", "block", "backlog"]:
    r_ = class_means(ALL, w)
    point[w] = {"rates": r_, "total_Tg": float(emission(r_, D0, k0, A).sum()),
                "by_class_Tg": {c: float((A[c] * r_[c] * D0 * k0).sum() / 1e15) for c in WETC}}
r_point = point["record"]["rates"]
E_point = emission(r_point, D0, k0, A)
for sc in ["group2", "single"]:
    point["record_" + sc] = {"rates": class_means(ALL, "record", sc), "total_Tg": float(emission(class_means(ALL, "record", sc), D0, k0, A).sum())}
mx = df.loc[np.isin(cls, WETC)].groupby("SiteID")["CH4Av"].mean().idxmax()
point["record_drop_max_site"] = {"site": str(mx), "total_Tg": float(emission(class_means(np.where(site != mx)[0]), D0, k0, A).sum())}
point["country_jackknife"] = {str(ct): float(emission(class_means(np.where(df["Country"].values != ct)[0]), D0, k0, A).sum())
                              for ct in pd.unique(df["Country"].values)}
k_all0 = kest(0.0, np.ones(len(ann_all), bool))
point["record_k_all_classes"] = float(emission(r_point, D0, k_all0, A).sum())
point["record_k_flux_above_0"] = float(emission(r_point, D0, k_lo, A).sum())
point["record_by_threshold"] = {str(t): float(emission(r_point, season(t), kest(t, wsel), A).sum()) for t in THR}
point["record_median_of_ratios_k"] = float(emission(r_point, D0, float(np.nanmedian(KR[0.0][wsel])), A).sum())
out["point_estimates"] = point
out["record_share_vs_area_share"] = {c: [float((cls == c).sum() / np.isin(cls, WETC).sum()), float(A[c].sum() / Awet.sum())] for c in WETC}
print("point", json.dumps({k_: (v["total_Tg"] if isinstance(v, dict) and "total_Tg" in v else v) for k_, v in point.items()}, default=float), flush=True)

# ---- attribution against Kuhn et al. (2025): their season term (gs_days1, months > 1 degC) and non-growing-season factors
kb_ = pd.read_csv(ROOT + "/ext/kuhn2025/bawld_full.csv", usecols=["Cell_ID", "gs_days1"])
gsd = pd.Series(cid).map(kb_.set_index("Cell_ID")["gs_days1"]).values.astype(float)
NGSF = {"Bog": 1 / 0.83, "Fen": 1 / 0.83, "Marshes": 1 / 0.83, "PermWet": 1 / 0.83, "PermBog": 1 / 0.70}
kuhn_season = lambda r_: float(sum((A[c] * r_[c] * gsd * NGSF[c]).sum() for c in WETC) / 1e15)
out["attribution"] = {"cells_with_gsd": int(np.isfinite(gsd).sum()),
                      "arith_record_kuhn_season": kuhn_season(r_point),
                      "backlog_kuhn_season": kuhn_season(point["backlog"]["rates"]),
                      "arith_record_kuhn_season_by_class": {c: float((A[c] * r_point[c] * gsd * NGSF[c]).sum() / 1e15) for c in WETC},
                      "kuhn_SI_model_annual": 25.78, "kuhn_SI_classmean_scaling_annual": 33.17,
                      "season_term_ratio_ours_over_kuhn": float((sum(A[c] * r_point[c] for c in WETC) * D0 * k0).sum() / sum((A[c] * r_point[c] * gsd * NGSF[c]) for c in WETC).sum())}
print("attribution", json.dumps(out["attribution"]), flush=True)


# ---- regions: nearest geo-cluster centroid (same clusters as the purged geo design)
geo = geo_clusters(df["lat"].values, df["lon"].values, k=10, seed=0)
U = unit_vec(df["lat"].values, df["lon"].values)
cent = np.array([U[geo == g].mean(0) for g in range(10)]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
region = np.argmax(unit_vec(lat, lon) @ cent.T, axis=1)
out["region_wetland_share"] = {int(g): float(Awet[region == g].sum() / Awet.sum()) for g in range(10)}


def purge(groups):
    f = []
    for u in pd.unique(groups):
        te = np.where(groups == u)[0]
        tr = np.where((groups != u) & ~np.isin(blk, np.unique(blk[te])))[0]
        f.append((u, tr, te))
    return f


def profiles(groups, min_te=3, min_tr=5):
    """per held-out unit: class -> held-out mean / training mean (linear scale), floored at zero"""
    P = []
    for u, tr, te in purge(groups):
        p = {}
        for c in WETC:
            mte, mtr = te[cls[te] == c], tr[cls[tr] == c]
            if len(mte) >= min_te and len(mtr) >= min_tr and raw[mtr].mean() > 0:
                p[c] = max(raw[mte].mean(), 0.0) / raw[mtr].mean()
        if p:
            P.append(p)
    return P


PROF = {"geo_raw": profiles(geo), "country_raw": profiles(df["Country"].values)}
for d_ in ["geo", "country"]:
    m_ = {c: np.mean([p[c] for p in PROF[d_ + "_raw"] if c in p]) for c in WETC}
    PROF[d_] = [{c: v / m_[c] for c, v in p.items()} for p in PROF[d_ + "_raw"]]
POOL = {d: {c: np.array([p[c] for p in P if c in p]) for c in WETC} for d, P in PROF.items()}
out["transfer_profiles"] = {d: {"n_units": len(P), "n_per_class": {c: int(len(POOL[d][c])) for c in WETC},
                                "median_ratio": {c: float(np.median(POOL[d][c])) for c in WETC},
                                "mean_ratio": {c: float(np.mean(POOL[d][c])) for c in WETC}} for d, P in PROF.items()}
print("profiles", json.dumps(out["transfer_profiles"]), flush=True)


def draw_profile(d):
    p = PROF[d][rng.integers(len(PROF[d]))]
    return {c: p[c] if c in p else rng.choice(POOL[d][c]) for c in WETC}


def transfer(d, mode):
    """per-cell multiplicative factor per class"""
    if d is None:
        return {c: one for c in WETC}
    if mode == "domain":
        p = draw_profile(d)
        return {c: p[c] * one for c in WETC}
    reg = [draw_profile(d) for _ in range(10)]
    return {c: np.array([reg[g][c] for g in range(10)])[region] for c in WETC}



# ---- Monte Carlo
ub = pd.unique(blk); bi = {b: np.where(blk == b)[0] for b in ub}
SC = {  # name: (rates, transfer design, transfer mode, areas, season, k)
    "rates_only": (1, None, None, 0, 0, 0),
    "areas_only": (0, None, None, 1, 0, 0),
    "season_k_only": (0, None, None, 0, 1, 1),
    "transfer_geo_regional_only": (0, "geo", "regional", 0, 0, 0),
    "transfer_geo_domain_only": (0, "geo", "domain", 0, 0, 0),
    "all_no_transfer": (1, None, None, 1, 1, 1),
    "all_geo_regional": (1, "geo", "regional", 1, 1, 1),
    "rates_and_transfer_geo_regional": (1, "geo", "regional", 0, 0, 0),
    "transfer_geo_regional_uncentred_only": (0, "geo_raw", "regional", 0, 0, 0),
    "all_geo_regional_uncentred": (1, "geo_raw", "regional", 1, 1, 1),
    "all_country_regional": (1, "country", "regional", 1, 1, 1),
    "all_geo_domain": (1, "geo", "domain", 1, 1, 1),
    "all_country_domain": (1, "country", "domain", 1, 1, 1),
}
MAIN = "all_geo_regional"
res = {s: [] for s in SC}; alt = {"group2": [], "single": [], "areas_independent": [], "season_structural": []}
bycls = {c: [] for c in WETC}; band_res = []
bands = pd.cut(lat, [45, 55, 60, 65, 70, 90]).astype(str)
UB = sorted(set(bands))
for i in range(NMC):
    idx = np.concatenate([bi[b] for b in rng.choice(ub, len(ub), replace=True)])
    rb = class_means(idx); rb = {c: rb.get(c, r_point[c]) for c in WETC}
    Ab = area_draw(zdraw(RHO, rng))
    thr = float(rng.choice(THR)); Db = season(thr)
    ks = np.concatenate([ksi[s_] for s_ in rng.choice(usite, len(usite), replace=True)])
    kb = kest(thr, ks)
    tf = {s: transfer(d, m) for s, (_, d, m, *_r) in SC.items()}
    for s, (fr, d, m, fa, fs, fk) in SC.items():
        rr_ = rb if fr else r_point
        E = emission({c: rr_[c] * tf[s][c] for c in WETC}, Db if fs else D0, kb if fk else k0, Ab if fa else A)
        res[s].append(E.sum())
        if s == MAIN:
            for c in WETC:
                bycls[c].append(float((Ab[c] * rr_[c] * tf[s][c] * Db * kb).sum() / 1e15))
            band_res.append([E[bands == b].sum() for b in UB])
    for sc in ["group2", "single"]:
        r2 = class_means(idx, "record", sc)
        alt[sc].append(emission({c: r2[c] * tf[MAIN][c] for c in WETC}, Db, kb, Ab).sum())
    alt["areas_independent"].append(emission({c: rb[c] * tf[MAIN][c] for c in WETC}, Db, kb, area_draw(zdraw(0.0, rng))).sum())
    if rng_s.random() < 0.5:  # season structure (separate generator, so the other draws are unchanged): our annualisation or the season term of Kuhn et al. (2025), equally likely
        alt["season_structural"].append(emission({c: rb[c] * tf[MAIN][c] for c in WETC}, Db, kb, Ab).sum())
    else:
        alt["season_structural"].append(float(sum((Ab[c] * rb[c] * tf[MAIN][c] * gsd * NGSF[c]).sum() for c in WETC) / 1e15))


def summ(v):
    v = np.asarray(v, float); nbad = int((~np.isfinite(v)).sum()); v = v[np.isfinite(v)]
    return {"n_nonfinite": nbad, "median": float(np.median(v)), "mean": float(v.mean()), "ci95": ci(v), "ci68": ci(v, (16, 84)), "n": int(len(v))}


out["monte_carlo"] = {s: summ(v) for s, v in res.items()}
out["monte_carlo_alternatives_main_errors"] = {s: summ(v) for s, v in alt.items()}
out["monte_carlo_by_class_main"] = {c: summ(v) for c, v in bycls.items()}
br = np.array(band_res)
out["monte_carlo_by_lat_band_main"] = {b: summ(br[:, j]) for j, b in enumerate(UB)}
out["main_scenario"] = MAIN
print("MC", json.dumps({s: [round(v["median"], 2)] + [round(x, 2) for x in v["ci95"]] for s, v in out["monte_carlo"].items()}), flush=True)
print("MC alt", json.dumps({s: [round(v["median"], 2)] + [round(x, 2) for x in v["ci95"]] for s, v in out["monte_carlo_alternatives_main_errors"].items()}), flush=True)

# ---- extrapolation share: cells warmer (May-Sep mean) than any chamber record
tmax = float(np.nanmax(np.nanmean(Tr[:, 4:9], axis=1)))
warm = gs_T > tmax
out["extrapolation"] = {"chamber_max_MaySep_tavg": tmax, "wetland_area_share_warmer": float(Awet[warm].sum() / Awet.sum()),
                        "emission_share_warmer": float(E_point[warm].sum() / E_point.sum())}
print("extrap", out["extrapolation"], flush=True)

# ---- comparison with Kuhn et al. (2025) gridded product
g = gpd.read_file(ROOT + "/ext/kuhn2025/Kuhn_BAWLD_CH4_Map.shp")
ga = g.to_crs("ESRI:54034").geometry.area.values
kuhn = pd.DataFrame({"Cell_ID": g["Cell_ID"].astype(int).values, "kuhn_wet_Tg": g["wet_an"].values * ga / 1e12,
                     "kuhn_total_Tg": g["total"].values * ga / 1e12})
ours = pd.DataFrame({"Cell_ID": cid, "ours_Tg": E_point, "lat": lat, "lon": lon, "wet_m2": Awet, "D0": D0, "gsT": gs_T,
                     "region": region, **{"A_" + c: A[c] for c in WETC}})
mm = ours.merge(kuhn, on="Cell_ID", how="inner")
w_ = mm["wet_m2"] > 1e6
inten = lambda col: mm.loc[w_, col] * 1e15 / mm.loc[w_, "wet_m2"] / 1e3  # g CH4 m-2 (wetland) yr-1
rho = spearmanr(inten("ours_Tg"), inten("kuhn_wet_Tg")).correlation
lr_ = np.log10(mm.loc[w_, "ours_Tg"] / mm.loc[w_, "kuhn_wet_Tg"]).replace([np.inf, -np.inf], np.nan).dropna()
mb = pd.cut(mm["lat"], [45, 55, 60, 65, 70, 90]).astype(str)
main = out["monte_carlo"][MAIN]
out["kuhn2025"] = {
    "wetland_total_Tg": float(mm["kuhn_wet_Tg"].sum()), "all_ecosystems_total_Tg": float(mm["kuhn_total_Tg"].sum()),
    "cells_matched": int(len(mm)), "spearman_cell_total": float(spearmanr(mm["ours_Tg"], mm["kuhn_wet_Tg"]).correlation),
    "spearman_cell_intensity": float(rho), "n_cells_intensity": int(w_.sum()),
    "median_cell_log10_ratio_ours_over_kuhn": float(lr_.median()), "iqr_cell_log10_ratio": ci(lr_.values, (25, 75)),
    "kuhn_inside_main_ci95": bool(main["ci95"][0] <= mm["kuhn_wet_Tg"].sum() <= main["ci95"][1]),
    "kuhn_quantile_in_main_mc": float((np.array(res[MAIN]) < mm["kuhn_wet_Tg"].sum()).mean()),
    "by_lat_band": {b: [float(v["ours_Tg"]), float(v["kuhn_wet_Tg"])] for b, v in mm.groupby(mb).sum(numeric_only=True).iterrows()},
    "by_region": {int(r_): [float(v["ours_Tg"]), float(v["kuhn_wet_Tg"])] for r_, v in mm.groupby("region").sum(numeric_only=True).iterrows()},
    "intensity_wetland_weighted_g_m2_yr": [float(mm["ours_Tg"].sum() * 1e12 / mm["wet_m2"].sum()), float(mm["kuhn_wet_Tg"].sum() * 1e12 / mm["wet_m2"].sum())],
}
print("kuhn", json.dumps(out["kuhn2025"]), flush=True)
mm.to_csv(RES + "/e19_cells.csv", index=False)
np.save(RES + "/e19_mc_main.npy", np.array(res[MAIN]))
save_json(out, "e19_budget.json")
print("E19_DONE")
