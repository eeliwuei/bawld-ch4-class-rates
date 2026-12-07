#!/usr/bin/env python3
"""E37 budget variants: the e19 point budget with the annualisation factor k replaced by the k that the ABCFlux v2
Tier1 towers require.

Budget (e19 point estimate): sum over BAWLD cells and wetland classes of central class area x arithmetic mean
growing-season chamber flux of the class (all static-chamber records, e19 class_means 'record') x D0 (days in months
with WorldClim 2.1 mean temperature above 0 degC, coastal cells filled from the nearest land cell) x k. With k = 0.953
(e19 ratio of sums) this reproduces e19 point_estimates.record.total_Tg.
Required k (Tier1 towers, ec_main_tier1 of e37_tier1): sum of measured annual flux / sum of chamber-like growing-season
mean x D0 at the tower (WorldClim, 0 degC), for window d (BAWLD-CH4 sampled months) and window a (July-September);
window b (ABCFlux chamber-month weights, the pre-declared main window of E37) for reference.
Variants: (i) one k for all classes; (ii) k for permafrost classes (PermBog, PermWet = Permafrost Bog, Wet Tundra towers)
and for non-permafrost classes (Bog, Fen, Marshes = Bog, Fen, Marsh towers).
Interval: tower site clusters resampled with replacement (the E37 bootstrap: 2000 draws, seed 37), required k recomputed
in every replicate; class rates, class areas, D0 and the threshold are held fixed.
"""
import sys, struct, hashlib
sys.path.insert(0, "/deepet/zhu_wetland_ai/bg_v2/code")
SRC = "/deepet/zhu_wetland_ai/bg_v2/code/e37_abcflux_season.py"
MARK = "# ---------------------------------------------------------------- sets"
_src = open(SRC).read()
assert _src.count(MARK) == 1
exec(compile(_src.split(MARK)[0], SRC, "exec"))

res = {"experiment": "E37 budget variants with the Tier1 required k",
       "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "definitions_from": {"file": "code/e37_abcflux_season.py", "sha256": hashlib.sha256(_src.encode()).hexdigest(), "part": "above the 'sets' marker"},
       "seed": SEED, "n_boot": NB,
       "fixed": {"class_rates": "arithmetic mean CH4Av of all static-chamber records per wetland class (e19 class_means(ALL, 'record'))",
                 "areas": "BAWLD central class fractions x cell area (BOG FEN MAR PEB WTU)",
                 "season_days": "D0 = days in months with WorldClim 2.1 10' mean temperature > 0 degC at the cell centre (coastal cells: nearest land cell)",
                 "threshold": "0 degC", "varied": "only k; its interval comes from resampling Tier1 tower site clusters (rates, areas and D0 not resampled)"}}

# ---------------------------------------------------------------- e19 point budget (code as in e19_budget.py)
dfr = load()
raw = dfr["CH4Av"].values.astype(float); cls = dfr["Class"].astype(str).str.strip().values
MAP = {"Bog": "BOG", "Fen": "FEN", "Marshes": "MAR", "PermBog": "PEB", "PermWet": "WTU"}
WETC = list(MAP)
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
    o = 1; v_ = {}
    for nm, ln in flds: v_[nm] = rr[o:o + ln].decode("latin1").strip(); o += ln
    cells.append(v_)
fl = lambda k_: np.array([float(x[k_]) if x[k_] not in ("", "-") else 0.0 for x in cells])
clat = fl("Lat"); clon = fl("Long"); area = fl("Shp_Area")
A = {c: fl(m) / 100 * area for c, m in MAP.items()}
Tc = wc(clon, clat)
miss = np.isnan(Tc).all(1)
if miss.any():
    ok = np.where(~miss)[0]
    j = BallTree(np.radians(np.c_[clat[ok], clon[ok]]), metric="haversine").query(np.radians(np.c_[clat[miss], clon[miss]]), k=1)[1][:, 0]
    Tc[miss] = Tc[ok[j]]
D0c = np.nansum(np.where(Tc > 0.0, DAYS, 0.0), axis=1)
d_ = pd.DataFrame({"r": raw, "c": cls}); d_ = d_[d_["c"].isin(WETC)]
rate = d_.groupby("c")["r"].mean().to_dict()
base = {c: float((A[c] * rate[c] * D0c).sum() / 1e15) for c in WETC}  # Tg yr-1 per unit k
e19 = json.load(open(RES + "/e19_budget.json")); k0 = e19["annualisation"]["k_wetland"]["0.0"]
rep_tot = sum(base[c] * k0 for c in WETC)
res["reproduction_e19"] = {"k": k0, "total_Tg_reproduced": rep_tot, "total_Tg_e19_json": e19["point_estimates"]["record"]["total_Tg"],
                           "by_class_Tg_reproduced": {c: base[c] * k0 for c in WETC}, "by_class_Tg_e19_json": e19["point_estimates"]["record"]["by_class_Tg"],
                           "rates_mg_m2_d": rate, "n_cells": int(len(clat)), "cells_climate_filled": int(miss.sum()),
                           "max_abs_diff_Tg": float(max([abs(rep_tot - e19["point_estimates"]["record"]["total_Tg"])] +
                                                        [abs(base[c] * k0 - e19["point_estimates"]["record"]["by_class_Tg"][c]) for c in WETC]))}
assert res["reproduction_e19"]["max_abs_diff_Tg"] < 1e-6, res["reproduction_e19"]
print("reproduced", rep_tot, flush=True)

# ---------------------------------------------------------------- Tier1 required k with the E37 bootstrap
ec = (U["flux_method"] == "EC").values
clean = (U["n_flag134"] == 0).values & (U["n_flag2"] == 0).values
far = (U["km_k_site_rule"] > 10).values; dom = U["in_domain"].values; t1 = (U["tier"] == "Tier1").values
idx = np.where(ec & clean & far & dom & t1)[0]
Bt = Boot(U["cluster"].values[idx], np.ones(len(idx)))  # identical draws to the 'all' group of e37_tier1 (same clusters, seed)
pf = U["cls"].isin(PF_CLASSES).values[idx]
ob = OBS[idx]
GROUP = {"PermBog": "pf", "PermWet": "pf", "Bog": "npf", "Fen": "npf", "Marshes": "npf"}
res["towers"] = {"set": "ec_main_tier1 (e37_tier1.json)", "n_site_years": int(len(idx)), "n_clusters": int(Bt.n),
                 "n_clusters_permafrost_classes": int(len(set(U["cluster"].values[idx][pf]))),
                 "n_clusters_nonpermafrost_classes": int(len(set(U["cluster"].values[idx][~pf]))),
                 "resampling": "site clusters of all Tier1 units drawn jointly; k for each class group recomputed from the units of that group in the drawn clusters"}
T1 = json.load(open(RES + "/e37_tier1.json"))["table"]


def kboot(md, sel):
    a, b = Bt.cs(ob * sel), Bt.cs(md * sel)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(a.sum() / b.sum()), (Bt.M @ a) / (Bt.M @ b)


def budget_block(kpt, kbs):
    """kpt/kbs: dict class -> point k / bootstrap array"""
    tot = sum(base[c] * kpt[c] for c in WETC); tb = sum(base[c] * kbs[c] for c in WETC)
    good = np.isfinite(tb)
    return {"total_Tg": tot, "total_ci95": ci(tb), "n_boot_undefined": int((~good).sum()),
            "total_over_k0953_budget": tot / rep_tot, "total_over_k0953_ci95": ci(tb / rep_tot),
            "by_class_Tg": {c: base[c] * kpt[c] for c in WETC}, "by_class_ci95": {c: ci(base[c] * kbs[c]) for c in WETC}}


res["variants"] = {}
for w, label in [("w_bawld_chamber", "d: BAWLD-CH4 sampled months"), ("JAS", "a: July-September"), ("w_abcflux_chamber", "b: ABCFlux chamber-month weights (reference)")]:
    md = MEAN[w][idx] * DD[("wc", 0.0)][idx] / 1000
    ka, kab = kboot(md, np.ones(len(idx)))
    kp, kpb = kboot(md, pf.astype(float)); kn, knb = kboot(md, (~pf).astype(float))
    chk = {"all": [ka, T1["all"]["windows"][w]["required_k"]["sum_ratio"]],
           "permafrost_classes": [kp, T1["permafrost_classes"]["windows"][w]["required_k"]["sum_ratio"]],
           "nonpermafrost_classes": [kn, T1["nonpermafrost_classes"]["windows"][w]["required_k"]["sum_ratio"]]}
    assert all(abs(a - b) < 1e-12 for a, b in chk.values()), chk
    v1 = budget_block({c: ka for c in WETC}, {c: kab for c in WETC})
    v1["k"] = {"point": ka, "ci95": ci(kab)}
    v2 = budget_block({c: (kp if GROUP[c] == "pf" else kn) for c in WETC}, {c: (kpb if GROUP[c] == "pf" else knb) for c in WETC})
    v2["k_permafrost_classes"] = {"point": kp, "ci95": ci(kpb)}; v2["k_nonpermafrost_classes"] = {"point": kn, "ci95": ci(knb)}
    v2["note"] = (f"non-permafrost k rests on {res['towers']['n_clusters_nonpermafrost_classes']} site clusters (Bog, Fen towers; no Marsh tower), "
                  "fewer than the 5 needed for an interval elsewhere in E37; its interval is indicative only. "
                  f"In {int(np.isnan(knb).sum())} of {NB} draws no non-permafrost cluster is drawn (permafrost: {int(np.isnan(kpb).sum())}), "
                  "the k of that group is undefined, and those draws are left out of the split-k intervals (percentiles over the defined draws)")
    res["variants"][w] = {"window": label, "required_k_matches_e37_tier1": chk, "i_one_k": v1, "ii_permafrost_split_k": v2}
res["baseline_k0953"] = {"total_Tg": rep_tot, "by_class_Tg": {c: base[c] * k0 for c in WETC}}
save_json(res, "e37_budget_variants.json")
print(json.dumps({w: {"one_k": [v["i_one_k"]["k"]["point"], v["i_one_k"]["total_Tg"], v["i_one_k"]["total_ci95"]],
                      "split": [v["ii_permafrost_split_k"]["k_permafrost_classes"]["point"], v["ii_permafrost_split_k"]["k_nonpermafrost_classes"]["point"],
                                v["ii_permafrost_split_k"]["total_Tg"], v["ii_permafrost_split_k"]["total_ci95"]]} for w, v in res["variants"].items()}), flush=True)
print("E37_BUDGET_DONE")
