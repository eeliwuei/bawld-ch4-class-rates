#!/usr/bin/env python3
"""Figures for the v2 manuscript. Every plotted number is read from results/ files."""
import paths as _p  # repository layout (code/paths.py)
import sys, json, os
sys.path.insert(0, _p.CODE)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from core import load, RES

FIG = RES + "/figs"
os.makedirs(FIG, exist_ok=True)
C_M2, C_M1, C_T4, C_NULL, C_OR = "#0072B2", "#D55E00", "#E69F00", "#7f7f7f", "#000000"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
J = lambda n: json.load(open(RES + "/" + n))
df = load()


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ fig:sites (main text) map
def fig_map():
    import geopandas as gpd
    from shapely.geometry import box
    land = gpd.read_file(_p.EXT + "/basemap/ne_50m_land/ne_50m_land.shp")
    land = land.clip(box(-180, 40, 180, 90)).to_crs("EPSG:3995")
    s = df.groupby("SiteID").agg(lat=("lat", "mean"), lon=("lon", "mean"), y=("y", "mean"), n=("y", "size"),
                                 blk=("block", "first"))
    ec = pd.read_csv(RES + "/e6_ec_predictions.csv").groupby("SiteID").agg(lat=("lat", "mean"), lon=("lon", "mean"))
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3995", always_xy=True)
    sx, sy = tf.transform(s["lon"].values, s["lat"].values)
    ex, ey = tf.transform(ec["lon"].values, ec["lat"].values)
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    land.plot(ax=ax, color="#ececec", edgecolor="#bdbdbd", linewidth=0.3)
    for latc in (50, 60, 70, 80):
        lo = np.linspace(-180, 180, 361)
        gx, gy = tf.transform(lo, np.full_like(lo, latc))
        ax.plot(gx, gy, color="#d9d9d9", lw=0.4, zorder=1)
    for lonc in range(-180, 180, 30):  # meridians every 30 degrees, labelled every 60 degrees
        la = np.linspace(46, 84, 50)
        gx, gy = tf.transform(np.full_like(la, lonc), la)
        ax.plot(gx, gy, color="#d9d9d9", lw=0.4, zorder=1)
        if lonc % 60 == 0:
            tx, ty = tf.transform(lonc, 51.5)
            lab = "0°" if lonc == 0 else ("180°" if lonc == -180 else f"{abs(lonc)}°{'E' if lonc > 0 else 'W'}")
            ax.text(tx, ty, lab, fontsize=6.5, color="#525252", ha="center", va="center", zorder=2,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    for latc in (50, 60, 70, 80):  # parallel labels along 150 degrees E, clear of the site clusters
        tx, ty = tf.transform(150, latc)
        ax.text(tx, ty, f"{latc}°N", fontsize=6.5, color="#525252", ha="center", va="center", zorder=2,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    sc = ax.scatter(sx, sy, c=s["y"], s=8 + 3 * np.sqrt(s["n"]) * 4, cmap="viridis", edgecolor="k", linewidth=0.3, zorder=3)
    ax.scatter(ex, ey, marker="^", s=28, facecolor="none", edgecolor=C_M1, linewidth=0.9, zorder=4,
               label="eddy-covariance sites (cross-method test)")
    lim = 4.6e6
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.axis("off")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.01)
    fl = np.array([0, 10, 30, 100, 300])
    cb.set_ticks(np.log10(fl + 10)); cb.set_ticklabels([str(v) for v in fl])
    cb.set_label("site mean flux (mg CH$_4$ m$^{-2}$ d$^{-1}$, log scale of flux + 10)")
    for nrec in (1, 5, 20):
        ax.scatter([], [], s=8 + 3 * np.sqrt(nrec) * 4, facecolor="none", edgecolor="k", linewidth=0.4, label=f"{nrec} record{'s' if nrec > 1 else ''}")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    save(fig, "fig1_map")


# ------------------------------------------------------------------ fig:s-modes (SI) schematic of the two modes
def fig_modes():
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2)

    def bx(x, y, w, h, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#555555", lw=0.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7)

    def ar(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#444444"))
    bx(0.1, 1.6, 2.2, 1.0, "chamber compilation\nflux, coordinates, year/months,\nfield class, vegetation", "#f2f2f2")
    bx(3.0, 2.85, 3.0, 1.15, "point mode (chamber-trained)\n$\\hat y = f(\\mathbf{x}_{grid}, t)$\nneeds predictors that resolve\nthe chamber at its coordinates", "#fbe3d6")
    bx(3.0, 0.2, 3.0, 1.15, "class mode\n$\\hat\\mu_c$ = class mean (± covariates),\nclass entered as a stratum;\nneeds rates that transfer", "#d6e6f4")
    bx(6.7, 2.85, 3.2, 1.15, "pixel map from chamber data\nevaluated: held-out NSE with\n13 deployable predictor families", "#fbe3d6")
    bx(6.7, 0.2, 3.2, 1.15, "budget $\\sum_c A_c\\,\\hat\\mu_c$\nevaluated: rates, and regional\ntransfer with mapped $A_c$", "#d6e6f4")
    ar(2.3, 2.3, 3.0, 3.35); ar(2.3, 1.9, 3.0, 0.8); ar(6.0, 3.4, 6.7, 3.4); ar(6.0, 0.78, 6.7, 0.78)
    save(fig, "fig2_modes")


# ------------------------------------------------------------------ fig:ladder (main text) validation ladder (purged, tuned)
@matplotlib.rc_context({"font.size": 9.5, "axes.labelsize": 9.5, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
def fig_ladder():
    e1 = J("e1_ladder.json"); e1b = J("e1b_tuned_ladder.json"); e12 = J("e12_revision.json"); e13 = J("e13_robust_tuned.json")
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    D = e1["designs"]; P = e12["purged_designs"]; PV = J("e17b_provenance.json")
    KM_GEO, KM_CTRY = PV["geo_purged_median_km"], PV["country_purged_median_km"]
    pts = [("study", D["leave_study"]["median_km"], D["leave_study"]["M2_classmean_log"], e1b["leave_study"]["T4_gridge"], e1b["leave_study"]["T3_gridge"], D["leave_study"]["null"]),
           ("site", D["leave_site"]["median_km"], D["leave_site"]["M2_classmean_log"], e1b["leave_site"]["T4_gridge"], e1b["leave_site"]["T3_gridge"], D["leave_site"]["null"]),
           ("block", D["leave_block"]["median_km"], P["leave_block"]["CM"], P["leave_block"]["T4_gridge"], P["leave_block"]["T3_gridge"], P["leave_block"]["null"]),
           ("geo-cluster", KM_GEO, P["geo_purged"]["CM"], P["geo_purged"]["T4_gridge"], P["geo_purged"]["T3_gridge"], P["geo_purged"]["null"]),
           ("country", KM_CTRY, P["country_purged"]["CM"], P["country_purged"]["T4_gridge"], P["country_purged"]["T3_gridge"], P["country_purged"]["null"])]
    for j, (col, nm, mk) in enumerate([(C_M2, "class mode (class mean)", "o"), (C_T4, "gridded + field class (tuned ridge)", "s"),
                                       (C_M1, "point mode, gridded tier (tuned ridge)", "D"), (C_NULL, "climatology null", "v")]):
        ax.plot([p_[1] for p_ in pts], [p_[2 + j] for p_ in pts], mk, color=col, ms=4, label=nm, zorder=3)
    for key, km in (("leave_block", D["leave_block"]["median_km"]), ("geo_purged", KM_GEO), ("country_purged", KM_CTRY)):
        ax.plot([km] * 2, P[key]["CM_ci"], color=C_M2, lw=0.8)
    B = e13["buffered"]; R = sorted(B, key=lambda r: int(r))
    for an, col in [("CM", C_M2), ("T4_gridge", C_T4), ("T3_gridge", C_M1), ("null", C_NULL)]:
        ax.plot([B[r]["median_km"] for r in R], [B[r][an] for r in R], "-", color=col, lw=1.0, alpha=0.7)
    for lab_, km, *_ in pts:
        ha_, y_ = {"country": ("right", -0.2), "geo-cluster": ("left", -0.235), "site": ("right", -0.2), "block": ("left", -0.2)}.get(lab_, ("center", -0.2))
        ax.annotate(lab_, (km, y_), ha=ha_, fontsize=8.5, color="#555555")
    ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.5); ax.set_xlim(15, 4000)
    ax.set_xlabel("median distance from held-out record\nto nearest training record (km)")
    ax.set_ylabel("record-level NSE"); ax.set_ylim(-0.25, 0.65)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    ax.set_title("(a) designs (points) and\nbuffered leave-block-out (lines)", loc="left", fontsize=9.5)
    ax = axs[1]
    Rp = e13["repeated"]
    names = [("T3_gridge", "point\nmode", C_M1), ("T4_gridge", "gridded +\nfield class", C_T4), ("CM", "class\nmode", C_M2)]
    for i, (k, nm, col) in enumerate(names):
        r = Rp[k]
        ax.plot([i - 0.12], [r["random_mean"]], "o", mfc="white", color=col, ms=5)
        ax.plot([i + 0.12], [r["grouped_mean"]], "o", color=col, ms=5)
        ax.plot([i - 0.12, i + 0.12], [r["random_mean"], r["grouped_mean"]], "-", color=col, lw=0.8)
        ax.text(i, 0.62, f"+{r['inflation_mean']:.2f}", ha="center", fontsize=8.5, color=col)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n, _ in names], fontsize=8.5)
    ax.axhline(0, color="k", lw=0.5); ax.set_ylim(-0.25, 0.68); ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("mean NSE over\n100 five-fold draws")
    ax.set_title("(b) random (open) vs\nblock-grouped (filled)", loc="left", fontsize=9.5)
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    save(fig, "fig3_ladder")


# ------------------------------------------------------------------ fig:s-maps (SI) what a map must deliver
def fig_maps():
    e14 = J("e14_maps_conformal.json"); e8 = J("e8_structure_voi.json"); e12 = J("e12_revision.json"); e8b = J("e8b_oracle_map.json")
    e3 = pd.read_csv(RES + "/e3_resolution.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ax = axs[0]
    for mode, col, lab in (("uniform", C_M2, "errors spread over all classes"), ("within_group", "#009E73", "errors stay within wetland or upland")):
        cur = e14["label_noise"][mode]
        a = np.array([v[2] for v in cur.values()]); m = np.array([v[0] for v in cur.values()])
        lo = np.array([v[1][0] for v in cur.values()]); hi = np.array([v[1][1] for v in cur.values()])
        o = np.argsort(a)
        ax.plot(a[o], m[o], "-", color=col, lw=1.2, label=lab); ax.fill_between(a[o], lo[o], hi[o], color=col, alpha=0.15, lw=0)
    em = e14["label_noise"]["empirical_chain_confusion"]
    ax.errorbar([em["accuracy"]], [em["nse"]], yerr=[[em["nse"] - em["ci"][0]], [em["ci"][1] - em["nse"]]], fmt="X", color=C_M1, ms=6, label="best map-derived classes (CCI 1 km)")
    orc = e8["structure"]["oracle_map"]["7class"]["oracle_coordinate_accuracy"]
    ax.plot([orc], [e8b["7class"]["nse"]], "s", color="k", ms=5, label="oracle map, majority class")
    ax.axhline(e12["oracle"]["7class"]["proportion_oracle_nse"], color="k", ls=":", lw=0.9)
    ax.annotate("oracle map, class fractions", (0.12, e12["oracle"]["7class"]["proportion_oracle_nse"] + 0.02), fontsize=6)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("seven-class accuracy at held-out records"); ax.set_ylabel("record-level NSE (leave-one-block-out)")
    ax.set_xlim(0.1, 1.0); ax.set_ylim(-0.8, 0.55); ax.legend(frameon=False, loc="lower right", fontsize=5.8)
    ax.set_title("(a) class accuracy and class-rate skill", loc="left", fontsize=8)
    ax = axs[1]
    res = {"BAWLD_0.5deg": 55000, "GLWDv2_500m": 463, "CCI_300m_yearmatched": 300, "WorldCover_10m": 10, "JRC_GSW_30m": 30, "peatmap": 1000}
    mk = {"BAWLD_0.5deg": "s", "GLWDv2_500m": "o", "CCI_300m_yearmatched": "^", "WorldCover_10m": "D", "JRC_GSW_30m": "v", "peatmap": "P"}
    nm = {"BAWLD_0.5deg": "BAWLD 0.5°", "GLWDv2_500m": "GLWD v2", "CCI_300m_yearmatched": "CCI LC (year-matched)",
          "WorldCover_10m": "WorldCover", "JRC_GSW_30m": "JRC surface water", "peatmap": "PEATMAP (vector)"}
    for p, g in e3.groupby("product"):
        ax.scatter([res[p]] * len(g), g["M1_map_ridge"], marker=mk[p], s=16, color=C_M1, alpha=0.85, label=nm[p])
        ax.scatter([res[p] * 1.25] * len(g), g[["chain_7class_logit_nse", "chain_7class_rf_nse"]].max(axis=1), marker=mk[p], s=16, facecolor="none", edgecolor=C_M2, alpha=0.85)
    ax.scatter([], [], marker="o", facecolor="none", edgecolor=C_M2, label="map-to-class chain (open)")
    ax.axhline(J("e1_ladder.json")["designs"]["leave_block"]["null"], color=C_NULL, ls="--", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xscale("log"); ax.set_xlabel("native resolution of the land-cover product (m)")
    ax.set_ylabel("record-level NSE (leave-one-block-out)"); ax.set_ylim(-0.3, 0.08)
    ax.legend(frameon=False, fontsize=5.6, loc="lower left", ncol=2)
    ax.set_title("(b) point mode (filled) and chain (open) by product", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_maps")


# ------------------------------------------------------------------ fig:budget (SI) budgets, targeting, intervals
def fig_budget():
    e12 = J("e12_revision.json"); e14 = J("e14_maps_conformal.json"); e5 = J("e5_tuned.json")
    E = pd.read_csv(RES + "/e20_regional_test.csv")
    E = E[(E["scope"] == "all_classes") & (E["k"] == 10) & (E["radius"] == 250)].reset_index(drop=True)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
    ax = axs[0]
    yy = np.arange(len(E))
    ax.scatter(np.log10(E["r_class"]), yy, color=C_M2, s=18, label="class rates from outside")
    ax.scatter(np.log10(E["r_two"]), yy, color=C_T4, marker="s", s=14, label="wetland + upland rate")
    ax.scatter(np.log10(E["r_one"]), yy, color=C_NULL, marker="x", s=18, label="single rate from outside")
    ax.axvspan(-np.log10(2), np.log10(2), color="#eeeeee", zorder=0)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(yy); ax.set_yticklabels([f"cluster {int(c)}" for c in E["cluster"]], fontsize=6)
    ax.set_xlabel(r"$\log_{10}$($F_{out}$ / $F_{in}$)")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=1); ax.set_title("(a) regional estimate", loc="left", fontsize=8)
    ax = axs[1]
    H = e14["hotspot"]; ks = [0.05, 0.1, 0.2, 0.3]
    ax.plot(ks, [H[f"k={k}"]["oracle"] for k in ks], "k-", lw=1.0, label="oracle")
    ax.plot(ks, [H[f"k={k}"]["cm"]["mean_over_ties"] for k in ks], "o-", color=C_M2, ms=3, label="class rates, class known")
    ax.plot(ks, [H[f"k={k}"]["chain"]["mean_over_ties"] for k in ks], "o--", color="#009E73", ms=3, label="class rates, class from map")
    ax.plot(ks, [e5["decision"][f"k={k}"]["m1"][0] for k in ks], "o-", color=C_M1, ms=3, label="point mode (tuned ridge)")
    ax.plot(ks, [H[f"k={k}"]["random"] for k in ks], ":", color=C_NULL, label="random")
    for k in ks:
        ax.plot([k, k], H[f"k={k}"]["cm"]["ci"], color=C_M2, lw=0.8)
    ax.set_xlabel("share of sites targeted, $q$"); ax.set_ylabel("share of positive flux captured")
    ax.legend(frameon=False, fontsize=5.6); ax.set_title("(b) hotspot capture", loc="left", fontsize=8)
    ax = axs[2]
    cf = e14["cvplus"]; nom = [0.5, 0.8, 0.9]
    for mode, col, lab in (("T3_gridge", C_M1, "point mode"), ("CM", C_M2, "class mode")):
        cov = [cf[mode][f"{int(n*100)}%"]["coverage"] for n in nom]
        fct = [cf[mode][f"{int(n*100)}%"]["factor_on_F_plus_10"] for n in nom]
        ax.plot(nom, cov, "o-", color=col, ms=3, label=lab)
        for n_, c_, f_ in zip(nom, cov, fct):
            ax.annotate(f"×{f_:.1f}", (n_, c_), textcoords="offset points", xytext=(4, -9 if mode == "T3_gridge" else 4), fontsize=5.5, color=col)
    ax.plot([0.45, 0.95], [0.45, 0.95], "k", lw=0.5)
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage")
    ax.legend(frameon=False, loc="upper left", fontsize=6); ax.set_title("(c) block CV+ intervals", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig5_budget")


# ------------------------------------------------------------------ fig:robust (SI) stability of class-rate transfer
def fig_robust():
    e13 = J("e13_robust_tuned.json"); e8 = J("e8_structure_voi.json")
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8))
    ax = axs[0]
    rb = e13["refit_bootstrap"]
    for i, (k, col) in enumerate([("T3_gridge", C_M1), ("T4_gridge", C_T4), ("CM", C_M2)]):
        ax.errorbar([i], [rb[k]["mean"]], yerr=[[rb[k]["mean"] - rb[k]["ci"][0]], [rb[k]["ci"][1] - rb[k]["mean"]]], fmt="o", color=col, capsize=2, ms=4)
    ax.set_xticks(range(3)); ax.set_xticklabels(["point", "gridded\n+field", "class"], fontsize=6.5)
    ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("NSE, refitting block bootstrap")
    ax.set_title("(a) refitting uncertainty", loc="left", fontsize=8)
    ax = axs[1]
    T_ = e13["transfer"]
    rows = [("pre-1995", "period:pre1995"), ("1995–2004", "period:1995-2004"), ("2005+", "period:2005+"),
            ("tundra→boreal", "biome:tundra->boreal"), ("boreal→tundra", "biome:boreal->tundra"),
            ("cont. pf→other", "obu_pf:continuous->not_continuous"), ("other→cont. pf", "obu_pf:not_continuous->continuous")]
    yy = np.arange(len(rows))[::-1]
    for y_, (lab, k) in zip(yy, rows):
        r = T_[k]
        ax.errorbar([r["CM_min10"]], [y_ + 0.15], xerr=[[r["CM_min10"] - r["CM_min10_ci"][0]], [r["CM_min10_ci"][1] - r["CM_min10"]]], fmt="o", color=C_M2, ms=3.5, capsize=1.5)
        ax.plot([r["CM_all"]], [y_ + 0.15], "o", mfc="white", color=C_M2, ms=4)
        ax.errorbar([r["T3_gridge"]], [y_ - 0.15], xerr=[[r["T3_gridge"] - r["T3_gridge_ci"][0]], [r["T3_gridge_ci"][1] - r["T3_gridge"]]], fmt="D", color=C_M1, ms=3, capsize=1.5)
    ax.set_yticks(yy); ax.set_yticklabels([l for l, _ in rows], fontsize=6)
    ax.plot([], [], "o", mfc="white", color=C_M2, label="class rates, all classes")
    ax.plot([], [], "o", color=C_M2, label="class rates, min. 10 records")
    ax.plot([], [], "D", color=C_M1, label="point mode (tuned ridge)")
    ax.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.axvline(0, color="k", lw=0.5); ax.set_xlabel("NSE on held-out period or domain")
    ax.set_title("(b) transfer in time and environment", loc="left", fontsize=8)
    ax = axs[2]
    v = e8["value_of_field_information"]
    ks = ["+water_table", "+vegetation", "+soil_temperature"]
    ax.bar(range(3), [v[k]["delta"] for k in ks], color=["#009E73", "#bbbbbb", "#bbbbbb"])
    for i, k in enumerate(ks):
        ax.plot([i, i], v[k]["delta_ci"], color="k", lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels(["water\ntable", "vegetation", "soil\ntemperature"], fontsize=6.5); ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("ΔNSE over class rates")
    ax.set_title("(c) value of a field measurement", loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig6_robust")


# ------------------------------------------------------------------ fig:s-wetch4 (SI) WetCH4 illustration
def fig_wetch4():
    S = pd.read_csv(RES + "/s1_wetch4_sites.csv", index_col=0)
    w = J("s1_wetch4.json")
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    pos = S["obs"] > 0
    ax.scatter(S.loc[pos, "obs"], S.loc[pos, "pred"], s=12, color=C_M2, label=f"site mean > 0 (n = {int(pos.sum())})")
    ax.scatter(S.loc[~pos, "obs"], S.loc[~pos, "pred"], s=16, marker="x", color=C_M1, label=f"site mean \u2264 0 (n = {int((~pos).sum())})")
    ax.set_xscale("symlog", linthresh=1); ax.set_yscale("symlog", linthresh=1)
    lim = [-12, 600]
    ax.plot(lim, lim, "k", lw=0.5); ax.set_xlim(lim); ax.set_ylim([0, 600])
    ax.set_xlabel("chamber site mean (mg CH$_4$ m$^{-2}$ d$^{-1}$)"); ax.set_ylabel("WetCH4 June–August mean (mg CH$_4$ m$^{-2}$ d$^{-1}$)")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.text(0.98, 0.04, f"Spearman {w['spearman']:.2f}\nbias {w['network_bias']:+.2f}", transform=ax.transAxes, ha="right", fontsize=6.5)
    save(fig, "figS1_wetch4")


# ------------------------------------------------------------------ fig:domain (main text) boreal-Arctic wetland budget
@matplotlib.rc_context({"font.size": 9.5, "axes.labelsize": 9.5, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
def fig_domain():
    import openpyxl
    e19 = J("e19_budget.json"); e22 = J("e22_rate_estimator.json")
    ws = openpyxl.load_workbook(_p.EXT + "/kuhn2025/kuhn2025_SI.xlsx", data_only=True)["S1 -Wetlands emissions"]
    rows = [r for r in ws.iter_rows(values_only=True)]
    hdr = next(r for r in rows if r[0] == "Model")
    col = {v: i for i, v in enumerate(hdr) if v}
    ann0 = hdr.index("Model", 1)  # second block = annual emissions
    getrow = lambda key, start: next(r for r in rows if r[start] is not None and str(r[start]).strip().startswith(key))
    K_model = getrow("Central", ann0); K_mean = getrow("paint_mean", ann0)
    KCOL = {"Bog": "Bog_c", "Fen": "Fen_c", "Marshes": "Marsh_c", "PermBog": "PermBog_c", "PermWet": "Tundra_Wetlands"}
    kidx = lambda name: ann0 + 1 + [h for h in hdr[ann0 + 1:]].index(name)
    MC = e19["monte_carlo"]; AL_ = e19["monte_carlo_alternatives_main_errors"]
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 6.2))
    ax = axs[0, 0]
    items = [("rates", MC["rates_only"]), ("class areas", MC["areas_only"]), ("season and annualisation", MC["season_k_only"]),
             ("level transfer, regional", MC["transfer_geo_regional_only"]), ("level transfer, domain-wide", MC["transfer_geo_domain_only"]),
             ("all, no transfer error", MC["all_no_transfer"]), ("all, regional transfer", MC["all_geo_regional"]),
             ("all, domain-wide transfer", MC["all_geo_domain"]), ("single wetland rate", AL_["single"])]
    for i, (nm, v) in enumerate(items[::-1]):
        c = C_M2 if nm.startswith("all, regional") else ("#999999" if nm == "single wetland rate" else "#555555")
        ax.plot(v["ci95"], [i, i], color=c, lw=1.0); ax.plot(v["ci68"], [i, i], color=c, lw=3.0); ax.plot([v["median"]], [i], "o", color="white", mec=c, ms=4)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _ in items[::-1]], fontsize=8.5)
    kt = e19["kuhn2025"]["wetland_total_Tg"]
    K_lo, K_hi = getrow("total low", ann0)[ann0 + 1], getrow("total high", ann0)[ann0 + 1]
    ax.axvspan(K_lo, K_hi, color=C_M1, alpha=0.10, lw=0)
    xt = max(K_hi, items[0][1]["ci95"][1], items[1][1]["ci95"][1]) + 1.0   # right of the two top intervals
    ax.axvline(kt, color=C_M1, lw=1.0, ls="--"); ax.text(xt, len(items) - 1.4, "Kuhn et al. (2025)\nand their bounds", color=C_M1, fontsize=8.5, va="center")
    ax.set_ylim(-0.7, len(items) - 0.4)
    ax.set_xlabel("wetland emission (Tg CH$_4$ yr$^{-1}$)"); ax.set_title("(a) sources of uncertainty", loc="left", fontsize=9.5)
    ax = axs[0, 1]
    W = list(KCOL); x = np.arange(len(W))
    bc = e19["monte_carlo_by_class_main"]
    ax.bar(x - 0.27, [bc[c]["median"] for c in W], 0.27, color=C_M2, label="this study")
    ax.errorbar(x - 0.27, [bc[c]["median"] for c in W], yerr=np.array([[bc[c]["median"] - bc[c]["ci95"][0], bc[c]["ci95"][1] - bc[c]["median"]] for c in W]).T,
                fmt="none", ecolor="k", lw=0.7)
    ax.bar(x, [K_mean[kidx(KCOL[c])] for c in W], 0.27, color="#BBBBBB", label="Kuhn et al., class means")
    ax.bar(x + 0.27, [K_model[kidx(KCOL[c])] for c in W], 0.27, color=C_M1, label="Kuhn et al., model")
    ax.set_xticks(x); ax.set_xticklabels(["bog", "fen", "marsh", "permafrost bog", "wet tundra"], fontsize=8.5, rotation=30, ha="right", rotation_mode="anchor"); ax.set_ylim(0, 36)
    ax.set_ylabel("Tg CH$_4$ yr$^{-1}$"); ax.legend(frameon=False, fontsize=8, loc="upper right", handlelength=1.0, handletextpad=0.4, borderaxespad=0.2); ax.set_title("(b) by class", loc="left", fontsize=9.5)
    ax = axs[1, 0]
    lb = e19["monte_carlo_by_lat_band_main"]; kb = e19["kuhn2025"]["by_lat_band"]
    B_ = sorted(lb, key=lambda s_: float(s_.strip("(]").split(",")[0])); xb = np.arange(len(B_))
    ax.bar(xb - 0.2, [lb[b]["median"] for b in B_], 0.4, color=C_M2, label="this study")
    ax.errorbar(xb - 0.2, [lb[b]["median"] for b in B_], yerr=np.array([[lb[b]["median"] - lb[b]["ci95"][0], lb[b]["ci95"][1] - lb[b]["median"]] for b in B_]).T, fmt="none", ecolor="k", lw=0.7)
    ax.bar(xb + 0.2, [kb[b][1] for b in B_], 0.4, color=C_M1, label="Kuhn et al. (2025)")
    ax.set_xticks(xb); ax.set_xticklabels([b.replace("(", "").replace("]", "").replace(", ", "–").replace("90", "84") for b in B_], fontsize=8.5, rotation=30, ha="right", rotation_mode="anchor"); ax.set_xlabel("latitude band (°N)"); ax.set_ylim(0, 18)
    ax.set_ylabel("Tg CH$_4$ yr$^{-1}$"); ax.legend(frameon=False, fontsize=8.5, loc="upper right"); ax.set_title("(c) by latitude", loc="left", fontsize=9.5)
    ax = axs[1, 1]
    EST = [("arith", "arithmetic mean"), ("backsite", "back-transformed\nlog mean, sites"), ("backlog", "back-transformed\nlog mean, records"), ("median", "median")]
    DS = [("leave_block", "leave-one-block-out", "o"), ("geo_purged", "geographic clusters", "s"), ("country_purged", "countries", "D")]
    for j, (dn, dl, mk) in enumerate(DS):
        P = e22["designs"][dn]["pooled"]
        for i, (e, el) in enumerate(EST):
            yv = i + (j - 1) * 0.22
            ax.plot(P[e]["sum_ratio_ci95"], [yv, yv], color=C_M2 if e == "arith" else "#777777", lw=0.9)
            ax.plot([P[e]["sum_ratio"]], [yv], mk, color=C_M2 if e == "arith" else "#777777", ms=3.5, label=dl if i == 0 else None)
    ax.axvline(1, color="k", lw=0.5); ax.set_yticks(range(len(EST))); ax.set_yticklabels([el for _, el in EST], fontsize=8.5)
    ax.invert_yaxis(); ax.set_xlabel("predicted / observed summed flux\nof held-out chambers")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=2, columnspacing=1.0); ax.set_title("(d) rate estimator, held-out test", loc="left", fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig7_domain_budget")


# ------------------------------------------------------------------ fig:estimators (main text) estimator bias, attribution and independent checks
def fig_estimators():
    e25 = J("e25_estimator_bias.json"); e23 = J("e23_kuhn_retransformation.json"); e24 = J("e24_independent_checks.json")
    e27 = J("e27_ec_season.json"); e28 = J("e28_independent_point_vs_class.json"); e19 = J("e19_budget.json")
    fig = plt.figure(figsize=(5.4, 4.82))
    gt = fig.add_gridspec(1, 2, left=0.235, right=0.975, top=0.915, bottom=0.645, wspace=1.15)
    gb = fig.add_gridspec(1, 1, left=0.43, right=0.975, top=0.42, bottom=0.1)
    axs = [fig.add_subplot(gt[0, 0]), fig.add_subplot(gt[0, 1]), fig.add_subplot(gb[0, 0])]
    ax = axs[0]
    sets = [("BAWLD-CH4 chamber, growing-season mean", "BAWLD-CH$_4$ chamber"), ("Treat 2018 chamber, growing-season mean", "Treat et al. chamber"),
            ("Treat 2018 measured annual flux", "Treat et al. annual"), ("BAWLD-CH4 eddy covariance, growing-season mean", "BAWLD-CH$_4$ tower"),
            ("Treat 2018 eddy covariance, growing-season mean", "Treat et al. tower")]
    ests = [("median", "median", "o", C_M1), ("backlog10p10", "back-transformed mean of log$_{10}$(F+10)", "s", C_T4), ("geomean_positive", "geometric mean", "D", C_NULL)]
    for j, (e, lab, mk, col) in enumerate(ests):
        for i, (key, _) in enumerate(sets):
            v = e25[key]["budget_factor"][e]
            if not np.isfinite(v["factor"]):
                continue
            yv = i + (j - 1) * 0.22
            ax.plot(v["ci95"], [yv, yv], color=col, lw=0.8); ax.plot([v["factor"]], [yv], mk, color=col, ms=3.5, label=lab if i == 0 else None)
    ax.axvline(1, color="k", lw=0.5); ax.set_yticks(range(len(sets))); ax.set_yticklabels([l for _, l in sets], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("budget with estimator /\nwith arithmetic means"); fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.56, 0.522), ncol=3, handletextpad=0.3, columnspacing=1.2)
    ax.set_title("(a) rate estimators", loc="left", fontsize=8)
    ax = axs[1]
    sc = e23["A_scaling"]
    bars = [("their model", sc["uncorrected"]["annual_total"], C_M1), ("their model,\nsmeared", sc["smeared_by_class"]["annual_total"], C_T4),
            ("their class\nmeans", sc["kuhn_SI"]["classmean_annual"], "#BBBBBB"), ("their class\nmedians", sc["kuhn_SI"]["median_annual"], "#DDDDDD"),
            ("smeared, our\nseason term", sc["smeared_by_class_our_season"]["annual_total"], "#88AACC"), ("this study\n(0 °C)", e19["point_estimates"]["record"]["total_Tg"], C_M2)]
    yb = np.arange(len(bars))
    ax.barh(yb, [b[1] for b in bars], color=[b[2] for b in bars])
    for i, b in enumerate(bars):
        ax.text(b[1] + 0.4, i, f"{b[1]:.1f}", va="center", fontsize=7)
    ax.set_yticks(yb); ax.set_yticklabels([b[0] for b in bars], fontsize=7, linespacing=0.9); ax.invert_yaxis(); ax.set_xlim(0, 42)
    ax.set_xlabel("wetland emission (Tg CH$_4$ yr$^{-1}$)"); ax.set_title("(b) attribution to\nKuhn et al. (2025)", loc="left", fontsize=8)
    ax = axs[2]
    L = e24["loso_bawld"]; Ts = e24["treat_season"]
    rows = [("held-out sites", L["ours_leave_site_out"], L["kuhn_season_term"]), ("Treat et al., all", Ts["all_including_implausible"]["ours"], Ts["all_including_implausible"]["kuhn_season_term"]),
            ("Treat et al., screened", Ts["plausible"]["ours"], Ts["plausible"]["kuhn_season_term"]), ("Treat et al., rebuilt", Ts["plausible_gs_rebuilt"]["ours"], Ts["plausible_gs_rebuilt"]["kuhn_season_term"]),
            ("BAWLD-CH$_4$ towers, screened", e27["screened_30_365_days"]["ours"], e27["screened_30_365_days"]["kuhn_season_term"])]
    e31 = J("e31_tower_season.json"); f31 = lambda v: {"sum_ratio": v["sum_ratio"], "sum_ratio_ci95": v["ci95"]}
    rows += [("FLUXNET-CH$_4$, Jul–Sep mean", f31(e31["JAS"]["bawld_domain"]["ours"]), f31(e31["JAS"]["bawld_domain"]["kuhn"])),
             ("FLUXNET-CH$_4$, Apr–Sep mean", f31(e31["AMJ_JAS"]["bawld_domain"]["ours"]), f31(e31["AMJ_JAS"]["bawld_domain"]["kuhn"]))]
    # ABCFlux v2 (r6): nine site clusters, so CR2 + Satterthwaite intervals from e39 (r6_addendum) replace the percentile intervals of e37
    e39 = J("e39_season_functional_form.json"); cr = e39["r6_addendum"]["cr2_satterthwaite"]; ri = e39["e37_reinference"]
    f39 = lambda w: ({"sum_ratio": ri[w]["all"]["ours_ratio"], "sum_ratio_ci95": cr[w]["all"]["ours_ratio_ci95"]},
                     {"sum_ratio": ri[w]["all"]["published_ratio"], "sum_ratio_ci95": cr[w]["all"]["published_ratio"]["ci95"]})
    rows += [("ABCFlux v2, ABCFlux chamber months", *f39("b")), ("ABCFlux v2, BAWLD-CH$_4$ chamber months", *f39("d"))]
    for i, (lab, o, k_) in enumerate(rows):
        ax.plot(o["sum_ratio_ci95"], [i - 0.12] * 2, color=C_M2, lw=0.9); ax.plot([o["sum_ratio"]], [i - 0.12], "o", color=C_M2, ms=3.5, label="our annualisation" if i == 0 else None)
        ax.plot(k_["sum_ratio_ci95"], [i + 0.12] * 2, color=C_M1, lw=0.9); ax.plot([k_["sum_ratio"]], [i + 0.12], "s", color=C_M1, ms=3.5, label="their season term" if i == 0 else None)
    ax.axvline(1, color="k", lw=0.5); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("predicted / measured annual flux"); ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("(c) season term on held-out records", loc="left", fontsize=8)
    save(fig, "fig_estimators_gbc")


# ------------------------------------------------------------------ SI figure: effective season against season length at ABCFlux v2 towers (E39)
def fig_seasonform():
    e39 = J("e39_season_functional_form.json"); ri = e39["e37_reinference"]; ff = e39["functional_form"]
    short = {"ARM-NSA": "Barrow", "Atqasuk": "Atqasuk", "Cherskii": "Cherskii", "Churchill": "Churchill", "Halmyran": "Swedish fens",
             "Iskoras": "Iskoras", "Scotty": "Scotty Creek", "Stordalen": "Stordalen", "YKD": "YKD"}
    nm = lambda c: next(v for k, v in short.items() if c.startswith(k))
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
    for ax, (w, title) in zip(axs, [("d", "(a) BAWLD-CH$_4$ chamber months"), ("b", "(b) ABCFlux v2 chamber months")]):
        A = ri[w]["all"]; k0 = A["ours_ratio"] * A["required_k"]
        pc = A["per_cluster"]
        Dg = np.array([c["D0_wc"] for c in pc]); Sg = np.array([c["effective_season_days"] for c in pc])
        Pg = np.array([c["published_ratio"] * c["effective_season_days"] for c in pc]); sh = np.array([c["share_of_annual_sum"] for c in pc])
        ykd = np.array([c["cluster"].startswith("YKD") for c in pc])
        xs = np.linspace(110, 226, 50)
        ax.plot(xs, k0 * xs, color=C_M2, lw=1.0, label="our term, $Dk$")
        S0 = ff[f"{w}|all"]["constant_effective_season_days"]
        ax.axhline(S0, color=C_NULL, lw=0.9, ls="--", label="constant effective season")
        ax.scatter(Dg[~ykd], Sg[~ykd], s=20 + 400 * sh[~ykd], color=C_M1, alpha=0.8, edgecolor="k", lw=0.4, zorder=3, label="tower cluster (area $\\propto$ flux share)")
        ax.scatter(Dg[ykd], Sg[ykd], s=20 + 400 * sh[ykd], facecolor="none", edgecolor=C_M1, lw=1.0, zorder=3)
        ax.scatter(Dg, Pg, marker="s", s=10, color="#555555", zorder=1, label="published term")
        pos = {"Atqasuk": (-6, 0, "right"), "Barrow": (-6, 0, "right"), "Cherskii": (8, 3, "left"), "Churchill": (8, -4, "left"),
               "Swedish fens": (0, -15, "center"), "Iskoras": (7, -8, "left"), "Stordalen": (9, 0, "left"), "Scotty Creek": (8, 3, "left"), "YKD": (7, 0, "left")}
        for x, y, c in zip(Dg, Sg, pc):
            n = nm(c["cluster"]); dx, dy, ha = pos[n]
            ax.annotate(n, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6, ha=ha, va="center",
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85), zorder=4)
        ax.set_xlim(98, 232); ax.set_ylim(90, 400); ax.set_xticks([122, 153, 184, 214])
        ax.set_xlabel("season length $D$ (days above 0 °C)"); ax.set_title(title, loc="left", fontsize=8)
    axs[0].set_ylabel("effective season (days)\nannual flux / window mean")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, handletextpad=0.3, columnspacing=1.0, markerscale=0.6)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.2, wspace=0.08)
    save(fig, "figS6_seasonform")


if __name__ == "__main__":
    which = sys.argv[1:] or ["map", "modes", "ladder", "maps", "budget", "robust"]
    for w in which:
        {"seasonform": fig_seasonform, "estimators": fig_estimators, "domain": fig_domain, "wetch4": fig_wetch4, "map": fig_map, "modes": fig_modes, "ladder": fig_ladder, "maps": fig_maps, "budget": fig_budget, "robust": fig_robust}[w]()
        print("done", w, flush=True)
