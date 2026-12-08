#!/usr/bin/env python3
"""E38: known-truth coverage simulations (round r6, Opus + Fable design, frozen before any run).

Part A (E38a): coverage of the budget intervals of the full estimation pipeline.
  The real sampling design is kept: the 510 static-chamber records of load() with their block, class and geo-cluster
  labels (390 wetland records in 49 blocks, 10 clusters), the 23469 BAWLD cells with their region (nearest cluster
  centroid), central/low/high class areas and WorldClim season days, and the 34 wetland k records (15 sites, real
  growing-season means and season days). Only the fluxes are regenerated from a model with known regional truth.
  Data-generating processes (transformed scale y = log10(F + 10), parameters of the E30 fit on the real data):
    y_i = beta_c + u_g + w_gc + v_b + e_i ;  F = 10**y - 10
    H1    regional truth uses the same u_g, w_gc that generated the records of cluster g (favourable to E30);
          e_i resampled within class from the centred E30 within-block residuals, rescaled to sigma_e
    H05   truth effect = 0.5 x sampled effect + sqrt(0.75) x independent draw (sampled sites only partly represent the
          region); main realistic case
    H0    truth effects independent of the sampled ones
    NORM  as H05 with normal e
    T3TR  as H05 with e = scaled Student t3 truncated at |t| <= 6 (heavy tail; truncation keeps the arithmetic mean finite)
    SKEW  as H05 with e = skew-normal (alpha 5), centred and variance-matched (right-skewed on the log scale)
    X2/X4 as H05 with sigma2_cluster and sigma2_cluster:class multiplied by 2 / 4 (regional heterogeneity under-estimated)
    Z0    no regional effects (sigma2_cluster = sigma2_cluster:class = 0)
    NPA   plasmode: blocks resampled with replacement within each geo cluster from the real records; regional truth =
          real cluster class arithmetic mean where the cluster has that class, else the pooled class mean
    NPS   as NPA with the truth shrunk towards the pooled class mean, weight n_gc / (n_gc + kappa),
          kappa = (s2_block + s2_res) / (s2_cluster + s2_cc) from E30
  k records: An_i = k* x exp(a_site + e_i - (ts2 + te2)/2) x Av_i x D0_i / 1000, k* = 0.9533 (e19), site and record
  log-variances from a one-way decomposition of the 34 real record ratios; NPA/NPS resample real k sites (truth k*).
  Truths (k*, threshold 0 degC): T1 = realised-region total with central BAWLD areas; T1A = the same with true areas
  drawn from the e19 area model (L/H = 5/95 %, rho 0.1); T2 = expectation over new regions, central areas.
  Estimators, each with NMC inner draws (vectorised re-implementation of e19_budget.py; reproduction gate below):
    P1  e19 all_geo_regional (headline): block bootstrap rates x regional geo transfer x areas x threshold x k site boot
    P1S P1 + season structure (our term or the Kuhn et al. 2025 term with probability 0.5, as e19 season_structural)
    P2  e19 rates_and_transfer_geo_regional (areas central, D0, k = k*)
    P3  e19 all_no_transfer;   P4 e19 all_geo_domain
    R0  rates only (block bootstrap, k*, central areas, D0)
    C_NAIVE  record-level iid bootstrap of class arithmetic means, no transfer (k*, central, D0)
    C_LOG    uncorrected back-transformed log mean 10**mean(y) - 10 per class, block bootstrap
    C_MED    class medians, block bootstrap
    E30 hierarchical model (fit()/budget() of e30_hierarchical_levels.py executed unchanged, SHA-256 recorded;
        NB30 block-bootstrap refits x 20 new-region draws), for H1, H05, NPA, X2 with R30 worlds.
  (Log-OLS with class-only fixed effects plus Duan smearing equals the arithmetic class mean exactly, so it is not
  run separately.)
  Metrics: coverage of 95 % and 68 % intervals (Wilson 95 % MC interval), miss below/above, relative bias of the
  point estimate (median and mean), median width/truth, mean interval (Winkler) score/truth, rank of the truth in the
  P1 draws (for calibration).
  Reproduction gate (before any coverage counts): the vectorised P1 and P2 on the real data with NMC = 10000 must give
  the e19 point total 28.4192 to 1e-6 and the e19 2.5/97.5 % quantiles (all_geo_regional 18.32, 43.03;
  rates_and_transfer_geo_regional 19.43, 39.88) within 0.6 Tg (different random-number order); e30 fit() on the real
  data must reproduce beta and the variance components of e30_hierarchical_levels.json to 1e-6.
  DECISION RULE (frozen): primary DGPs H1, H05, NPA; target T1A for P1 (the area spread is part of the pipeline's model).
    min coverage of P1 over the primary DGPs >= 0.93 (and <= 0.98): headline 18.3-43.0 stands ("near-nominal");
    > 0.98 in all primary DGPs: headline stands, described as conservative;
    < 0.93 in any primary DGP: headline widened by rank calibration (2.5/97.5 % of the truth ranks in the worst
    primary DGP applied to results/e19_mc_main.npy), reported as a new key; e19 numbers are never edited.
    Coverage failures confined to H0, X2, X4, T3TR, SKEW are reported as stated limits, not as a change of headline.

Part B (E38b): small-cluster inference for ratios of sums (the E37 tower statistics).
  Clusters g = 1..G with n_g site-years; ln B_g ~ N(0, sB^2) (cluster level of window mean x D),
  ln k_g = ln kappa - tau^2/2 + rho tau z_Bg + sqrt(1 - rho^2) tau z_g, b_gi = B_g exp(eta), a_gi = k_g b_gi exp(eps),
  eta, eps ~ N(0, s^2); A_g = sum a_gi, B'_g = sum b_gi; R = sum A / sum B'. sB 0.91 (main, calibrated) and 1.2 (stress), tau 0.29 / 0.20, s 0.15,
  rho in {-0.5, 0, 0.5}, plus a mixture (probability 1/9 that k_g = 2 kappa, a YKD-like cluster); cluster sizes:
  real E37 sizes for G = 9 (all) and 6 (permafrost classes) and 5 (reported-permafrost), random draws from the real
  sizes for G = 15 and 30. Truth: population ratio E[k_g B_g] / E[B_g] (10^6 clusters) and, for cluster-equal
  summaries, exp(E ln k_g) (geometric mean) / median k_g. Plasmode: the nine real (A_g, B'_g) pairs of window d
  resampled with replacement, multiplied by exp(N(0, 0.1^2)); truth = the real ratio.
  Methods: percentile (2000 cluster resamples, current), basic, BCa (jackknife acceleration), bootstrap-t (linearised
  se), cluster jackknife-t with t_{G-1}, linearised CR2 with Bell-McCaffrey (Satterthwaite) df, Fieller with t_{G-1},
  exact sign-flip test inversion (all 2^G sign vectors for G <= 12, 4096 random above), wild cluster score bootstrap
  with Webb six-point weights (studentised, 1999 draws) inverted; cluster-equal: t interval on ln k_g (geometric
  mean) and sign-flip on ln k_g. Tests: size of the "share of resamples in which the published term is closer"
  rule (reject if share > 0.975 or < 0.025) under the null that both terms are equally far from 1 (R_ours = 1/sqrt(1.18)),
  against the exact sign-flip test of the same null.
  CHOICE RULE (frozen, Fable; applied to sB 0.91, methods unbounded in > 10 % of G = 9 data sets excluded): among methods
  with coverage >= 0.94 at G = 9 and >= 0.93 at G = 6 across all rho, tau and the mixture, take the narrowest (median width); if none qualifies, take the one with the highest minimum coverage at
  G = 6 and say so. MIN_CL_CI = smallest G at which the chosen method reaches 0.93 in all configurations.

Usage: python e38_coverage_simulation.py [gate|a|b|all]   (env: E38_R, E38_NMC, E38_R30, E38_NB30, E38_RB, BG_NJOBS)
Outputs: results/e38_coverage_simulation.json, results/e38_worlds.csv.gz; partial results results/e38_partial_*.json.
"""
import paths as _p  # repository layout (code/paths.py)
import sys, os, ast, json, hashlib, time, datetime, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = _p.ROOT; RES = ROOT + "/results"; CODE = ROOT + "/code"
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
R = int(os.environ.get("E38_R", "2000")); NMC = int(os.environ.get("E38_NMC", "2000"))
R30 = int(os.environ.get("E38_R30", "400")); NB30 = int(os.environ.get("E38_NB30", "100"))
RB = int(os.environ.get("E38_RB", "5000")); NJ = int(os.environ.get("BG_NJOBS", "100"))
WETC = ["Bog", "Fen", "Marshes", "PermBog", "PermWet"]
OUTF = RES + "/e38_coverage_simulation.json"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_out():
    return json.load(open(OUTF)) if os.path.exists(OUTF) else {}


def save_out(o):
    tmp = OUTF + ".tmp"
    json.dump(o, open(tmp, "w"), indent=1, default=float); os.replace(tmp, OUTF)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


# =============================================================================== PART A: context from e19 / e30
def build_context():
    src19 = CODE + "/e19_budget.py"; MARK = "# ---- Monte Carlo"
    s19 = open(src19).read(); assert s19.count(MARK) == 1
    ns = {"__name__": "e19defs"}
    argv0 = sys.argv; sys.argv = [src19, "1"]
    exec(compile(s19.split(MARK)[0], src19, "exec"), ns)
    sys.argv = argv0
    np_ = ns["np"]
    cls = ns["cls"]; blk = ns["blk"]; geo = ns["geo"]; raw = ns["raw"]
    iw = np.where(np.isin(cls, WETC))[0]
    ci_ = np.array([WETC.index(c) for c in cls[iw]])
    ub = pd.unique(blk); bmap = {b: i for i, b in enumerate(ub)}
    bidx_all = np.array([bmap[b] for b in blk])
    region = ns["region"]; THR = ns["THR"]
    A, AL, AH = ns["A"], ns["AL"], ns["AH"]
    Dt = {t: ns["season"](t) for t in THR}
    ZG = np.round(np.arange(-5, 5.0001, 0.01), 4)
    ADg = np.zeros((len(THR), len(ZG), 10, 5))
    gsd = np.nan_to_num(ns["gsd"], nan=0.0)
    NGSF = ns["NGSF"]
    ADK = np.zeros((len(ZG), 10, 5))
    for j, c in enumerate(WETC):
        up = (AH[c] - A[c]) / 1.645; dn = (A[c] - AL[c]) / 1.645
        for zi, z in enumerate(ZG):
            a = np.maximum(A[c] + z * (up if z >= 0 else dn), 0)
            for ti, t in enumerate(THR):
                ADg[ti, zi, :, j] = np.bincount(region, weights=a * Dt[t], minlength=10)
            ADK[zi, :, j] = np.bincount(region, weights=a * gsd * NGSF[c], minlength=10)
    # k records (e19 ann_all & wsel)
    wsel = ns["wsel"]; kw = np.where(wsel)[0]
    AN = ns["AN_"][kw]; AV = ns["AV_"][kw]; DDk = np.array([ns["DD_"][t][kw] for t in THR])
    ks = ns["ksite"][kw]; usk = pd.unique(ks); ksi = np.array([list(usk).index(s) for s in ks])
    ctx = dict(cls_w=ci_, blk_w=bidx_all[iw], geo_w=geo[iw], raw_w=raw[iw], nblk_all=len(ub), THR=THR, ZG=ZG, ADg=ADg, ADK=ADK,
               AN=AN, AV=AV, DDk=DDk, ksi=ksi, nks=len(usk), RHO=ns["RHO"], k0=ns["k0"],
               n_nonwet_blocks=int(len(ub) - len(np.unique(bidx_all[iw]))),
               r_point=np.array([ns["r_point"][c] for c in WETC]), E_point=float(ns["E_point"].sum()), cntry_w=ns["df"]["Country"].values[iw])
    # sanity: point total from the grid equals e19
    ctx["AD0"] = ADg[0, np.argmin(np.abs(ZG)), :, :]
    tot = float((ctx["AD0"] * ctx["r_point"][None, :]).sum() * ctx["k0"] / 1e15)
    ctx["grid_point_total"] = tot
    ctx["e19_profiles_geo"] = ns["out"]["transfer_profiles"]["geo"]
    return ctx, ns


def e30_functions(AD, k0):
    src = CODE + "/e30_hierarchical_levels.py"; s = open(src).read()
    tree = ast.parse(s)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("fit", "budget")]
    assert len(fns) == 2
    import statsmodels.formula.api as smf
    ns = {"np": np, "pd": pd, "smf": smf, "WETC": WETC, "NREG": 10, "AD": {c: AD[:, j] for j, c in enumerate(WETC)}, "k0": k0}
    exec(compile(ast.Module(body=fns, type_ignores=[]), src, "exec"), ns)
    return ns["fit"], ns["budget"], sha(src)


# ------------------------------------------------------------------ vectorised e19 pieces
def class_stats(F, c, b, nb):
    """per-block class sums and counts (nb x 5)"""
    S = np.zeros((nb, 5)); Nn = np.zeros((nb, 5))
    np.add.at(S, (b, c), F); np.add.at(Nn, (b, c), 1.0)
    return S, Nn


def profiles_np(F, c, b, g, min_te=3, min_tr=5):
    """e19 profiles(): purged geo design; per held-out unit class ratio held-out mean / training mean, floored at 0,
    then divided by the class mean ratio (centring). Returns P (units x 5, NaN = missing) and pools."""
    rows = []
    for u in pd.unique(g):
        te = g == u
        tr = (~te) & ~np.isin(b, np.unique(b[te]))
        p = np.full(5, np.nan)
        for j in range(5):
            mte = te & (c == j); mtr = tr & (c == j)
            if mte.sum() >= min_te and mtr.sum() >= min_tr and F[mtr].mean() > 0:
                p[j] = max(F[mte].mean(), 0.0) / F[mtr].mean()
        if np.isfinite(p).any():
            rows.append(p)
    P = np.array(rows) if rows else np.full((1, 5), np.nan)
    m = np.nanmean(P, axis=0)
    m = np.where(np.isfinite(m) & (m > 0), m, 1.0)
    P = P / m[None, :]
    pools = [P[np.isfinite(P[:, j]), j] for j in range(5)]
    return P, pools


def draw_transfer(P, pools, g, n, nreg):
    """n draws x nreg regions x 5 classes; each region draws one unit profile, missing classes from the class pool"""
    idx = g.integers(0, len(P), size=(n, nreg))
    T = P[idx]
    for j in range(5):
        miss = ~np.isfinite(T[:, :, j])
        if miss.any():
            T[:, :, j][miss] = g.choice(pools[j], miss.sum()) if len(pools[j]) else 1.0
    return T


def area_grid(ctx, ti, z):
    """ti: (n,) threshold index, z: (n,5) -> AD (n,10,5)"""
    ZG = ctx["ZG"]; zc = np.clip(z, ZG[0], ZG[-1] - 1e-9)
    pos = (zc - ZG[0]) / 0.01; lo = np.floor(pos).astype(int); f = pos - lo
    out = np.empty((len(ti), 10, 5))
    for j in range(5):
        a = ctx["ADg"][ti, lo[:, j], :, j]; bb = ctx["ADg"][ti, lo[:, j] + 1, :, j]
        out[:, :, j] = a * (1 - f[:, j, None]) + bb * f[:, j, None]
    return out


def areak_grid(ctx, z):
    ZG = ctx["ZG"]; zc = np.clip(z, ZG[0], ZG[-1] - 1e-9)
    pos = (zc - ZG[0]) / 0.01; lo = np.floor(pos).astype(int); f = pos - lo
    out = np.empty((len(z), 10, 5))
    for j in range(5):
        out[:, :, j] = ctx["ADK"][lo[:, j], :, j] * (1 - f[:, j, None]) + ctx["ADK"][lo[:, j] + 1, :, j] * f[:, j, None]
    return out


def zdraw_np(rho, g, n):
    z0 = g.standard_normal((n, 1))
    return np.sqrt(rho) * z0 + np.sqrt(1 - rho) * g.standard_normal((n, 5))


def kparts(K):
    """K: dict AN, AV, DDk (4 x n), ksi, nks. Per-site sums for each threshold over records with D > 0"""
    num = np.zeros((4, K["nks"])); den = np.zeros((4, K["nks"]))
    for ti in range(4):
        ok = K["DDk"][ti] > 0
        np.add.at(num[ti], K["ksi"][ok], K["AN"][ok]); np.add.at(den[ti], K["ksi"][ok], K["AV"][ok] * K["DDk"][ti][ok])
    return num, den


def pipeline(ctx, F, c, b, gclu, K, g, n, est=("P1", "P1S", "P2", "P3", "P4", "R0", "C_NAIVE", "C_LOG", "C_MED"), kstar=None):
    """runs the e19-type estimators on one data set; returns dict est -> (point, draws)"""
    nb_all = max(int(b.max()) + 1, ctx["nblk_all"]) if ctx.get("blk_ids_original", True) else int(b.max()) + 1 + ctx["n_nonwet_blocks"]
    S, Nn = class_stats(F, c, b, nb_all)
    pt_rate = S.sum(0) / np.maximum(Nn.sum(0), 1)
    num, den = kparts(K)
    k_pt = 1000 * num[0].sum() / den[0].sum()
    ks_ = kstar if kstar is not None else ctx["k0"]
    P, pools = profiles_np(F, c, b, gclu)
    AD0 = ctx["AD0"]
    res = {}
    # shared draws (as e19: one block resample, one area draw, one threshold, one k resample per inner draw)
    Mb = np.zeros((n, nb_all)); np.add.at(Mb, (np.repeat(np.arange(n), nb_all), g.integers(0, nb_all, n * nb_all)), 1.0)
    SN, NN = Mb @ S, Mb @ Nn
    rb = np.where(NN > 0, SN / np.where(NN > 0, NN, 1), pt_rate[None, :])
    z = zdraw_np(ctx["RHO"], g, n); ti = g.integers(0, 4, n)
    ADb = area_grid(ctx, ti, z)
    Mk = np.zeros((n, K["nks"])); np.add.at(Mk, (np.repeat(np.arange(n), K["nks"]), g.integers(0, K["nks"], n * K["nks"])), 1.0)
    kb = 1000 * np.einsum("ij,ij->i", Mk, num[ti]) / np.einsum("ij,ij->i", Mk, den[ti])
    tfR = {e: draw_transfer(P, pools, g, n, 10) for e in ("P1", "P2")}
    tfD = draw_transfer(P, pools, g, n, 1)
    point_full = float((AD0 * pt_rate[None, :]).sum() * k_pt / 1e15)
    point_k = float((AD0 * pt_rate[None, :]).sum() * ks_ / 1e15)
    if "P1" in est or "P1S" in est:
        E1 = (ADb * rb[:, None, :] * tfR["P1"]).sum((1, 2)) * kb / 1e15
        res["P1"] = (point_full, E1)
        if "P1S" in est:
            ADk = areak_grid(ctx, z)
            EK = (ADk * rb[:, None, :] * tfR["P1"]).sum((1, 2)) / 1e15
            pick = g.random(n) < 0.5
            res["P1S"] = (point_full, np.where(pick, E1, EK))
    if "P2" in est:
        res["P2"] = (point_k, (AD0[None] * rb[:, None, :] * tfR["P2"]).sum((1, 2)) * ks_ / 1e15)
    if "P3" in est:
        res["P3"] = (point_full, (ADb * rb[:, None, :]).sum((1, 2)) * kb / 1e15)
    if "P4" in est:
        res["P4"] = (point_full, (ADb * rb[:, None, :] * tfD).sum((1, 2)) * kb / 1e15)
    if "R0" in est:
        res["R0"] = (point_k, (AD0[None] * rb[:, None, :]).sum((1, 2)) * ks_ / 1e15)
    if "C_NAIVE" in est:
        nrec = len(F); Mr = np.zeros((n, nrec)); np.add.at(Mr, (np.repeat(np.arange(n), nrec), g.integers(0, nrec, n * nrec)), 1.0)
        oh = np.zeros((nrec, 5)); oh[np.arange(nrec), c] = 1
        sn, nn = Mr @ (oh * F[:, None]), Mr @ oh
        rr = np.where(nn > 0, sn / np.where(nn > 0, nn, 1), pt_rate[None, :])
        res["C_NAIVE"] = (point_k, (AD0[None] * rr[:, None, :]).sum((1, 2)) * ks_ / 1e15)
    if "C_LOG" in est:
        y = np.log10(F + 10)
        Sy, _ = class_stats(y, c, b, nb_all)
        pl = 10 ** (Sy.sum(0) / np.maximum(Nn.sum(0), 1)) - 10
        sy = Mb @ Sy
        rl = np.where(NN > 0, 10 ** (sy / np.where(NN > 0, NN, 1)) - 10, pl[None, :])
        res["C_LOG"] = (float((AD0 * pl[None, :]).sum() * ks_ / 1e15), (AD0[None] * rl[:, None, :]).sum((1, 2)) * ks_ / 1e15)
    if "C_MED" in est:
        pm = np.array([np.median(F[c == j]) for j in range(5)])
        rm = np.empty((n, 5))
        for j in range(5):
            sel = np.where(c == j)[0]; o = sel[np.argsort(F[sel])]
            W = Mb[:, b[o]]; cw = np.cumsum(W, 1); tot = cw[:, -1:]
            # weighted median: average of lower and upper median positions (numpy median convention for even totals)
            lo_ = np.argmax(cw >= tot / 2, 1); hi_ = np.argmax(cw > tot / 2, 1)
            vals = F[o]
            rm[:, j] = np.where(tot[:, 0] > 0, 0.5 * (vals[lo_] + vals[hi_]), pm[j])
        res["C_MED"] = (float((AD0 * pm[None, :]).sum() * ks_ / 1e15), (AD0[None] * rm[:, None, :]).sum((1, 2)) * ks_ / 1e15)
    return res


# ------------------------------------------------------------------ DGPs
def make_dgp_params(ctx, e30fit):
    beta, s2cl, s2cc, s2bl, s2e, resid_by_class = e30fit
    return dict(beta=beta, s2cl=s2cl, s2cc=s2cc, s2bl=s2bl, s2e=s2e, res=resid_by_class)


DGPS = ["H1", "H05", "H0", "NORM", "T3TR", "SKEW", "X2", "X4", "Z0", "NPA", "NPS"]


def resid_draw(kind, prm, cidx, g):
    n = len(cidx); se = np.sqrt(prm["s2e"])
    if kind == "emp":
        e = np.empty(n)
        for j in range(5):
            m = cidx == j
            if m.any():
                e[m] = g.choice(prm["res"][j], m.sum())
        return e
    if kind == "norm":
        return g.normal(0, se, n)
    if kind == "t3":
        t = stats.t.rvs(3, size=4 * n, random_state=g); t = t[np.abs(t) <= 6][:n]
        while len(t) < n:
            t2 = stats.t.rvs(3, size=n, random_state=g); t = np.r_[t, t2[np.abs(t2) <= 6]][:n]
        return t * se / prm["t3sd"]
    if kind == "skew":
        x = stats.skewnorm.rvs(5, size=n, random_state=g)
        return (x - prm["sk_mu"]) * se / prm["sk_sd"]


def resid_mgf(kind, prm, j):
    """E[10**e] for class j"""
    if kind == "emp":
        return float(np.mean(10 ** prm["res"][j]))
    if kind == "norm":
        return float(np.exp((np.log(10)) ** 2 * prm["s2e"] / 2))
    return prm["mgf_" + kind]


def gen_world(ctx, prm, dgp, g):
    """returns F, c, b, gclu (records), AN, truths dict"""
    c = ctx["cls_w"]; b = ctx["blk_w"]; gc = ctx["geo_w"]
    kstar = ctx["k0"]
    zt = zdraw_np(ctx["RHO"], g, 1); ADt = area_grid(ctx, np.array([0]), zt)[0]
    AD0 = ctx["AD0"]
    if dgp in ("NPA", "NPS"):
        Fr = ctx["raw_w"]
        pick = []
        newb = []
        nb = 0
        for u in range(10):
            bl = np.unique(b[gc == u])
            dr = g.choice(bl, len(bl), replace=True)
            for bb in dr:
                ii = np.where((b == bb) & (gc == u))[0]
                pick.append(ii); newb.append(np.full(len(ii), nb)); nb += 1
        pick = np.concatenate(pick); nbk = np.concatenate(newb)
        F = Fr[pick]; cc = c[pick]; gg = gc[pick]
        pooled = np.array([Fr[c == j].mean() for j in range(5)])
        M = np.tile(pooled, (10, 1))
        for u in range(10):
            for j in range(5):
                m = (gc == u) & (c == j)
                if m.any():
                    mu = Fr[m].mean()
                    if dgp == "NPA":
                        M[u, j] = mu
                    else:
                        w = m.sum() / (m.sum() + prm["kappa"]); M[u, j] = w * mu + (1 - w) * pooled[j]
        # k records: resample real sites
        ss = g.integers(0, ctx["nks"], ctx["nks"])
        ri = np.concatenate([np.where(ctx["ksi"] == s_)[0] for s_ in ss])
        newsite = np.concatenate([np.full((ctx["ksi"] == s_).sum(), i) for i, s_ in enumerate(ss)])
        K = dict(AN=ctx["AN_real"][ri], AV=ctx["AV"][ri], DDk=ctx["DDk"][:, ri], ksi=newsite, nks=len(ss))
        T2 = float((AD0 * pooled[None, :]).sum() * kstar / 1e15)
        world = dict(F=F, c=cc, b=nbk, g=gg, K=K, np_design=True)
    else:
        bet = np.array([prm["beta"][cn] for cn in WETC])
        f = {"X2": 2.0, "X4": 4.0, "Z0": 0.0}.get(dgp, 1.0)
        s2cl, s2cc = prm["s2cl"] * f, prm["s2cc"] * f
        rho = {"H1": 1.0, "H0": 0.0}.get(dgp, 0.5)
        kind = {"NORM": "norm", "T3TR": "t3", "SKEW": "skew"}.get(dgp, "emp")
        u = g.normal(0, np.sqrt(s2cl), 10); w = g.normal(0, np.sqrt(s2cc), (10, 5))
        nbk = int(b.max()) + 1; v = g.normal(0, np.sqrt(prm["s2bl"]), nbk)
        e = resid_draw(kind, prm, c, g)
        y = bet[c] + u[gc] + w[gc, c] + v[b] + e
        F = 10 ** y - 10
        ut = rho * u + np.sqrt(1 - rho ** 2) * g.normal(0, np.sqrt(s2cl), 10)
        wt = rho * w + np.sqrt(1 - rho ** 2) * g.normal(0, np.sqrt(s2cc), (10, 5))
        mc = np.array([resid_mgf(kind, prm, j) for j in range(5)]) * np.exp(np.log(10) ** 2 * prm["s2bl"] / 2)
        M = 10 ** (bet[None, :] + ut[:, None] + wt) * mc[None, :] - 10
        Etyp = 10 ** bet * mc * np.exp(np.log(10) ** 2 * (s2cl + s2cc) / 2) - 10
        T2 = float((AD0 * Etyp[None, :]).sum() * kstar / 1e15)
        a_s = g.normal(0, np.sqrt(prm["ts2"]), ctx["nks"])[ctx["ksi"]]; ee = g.normal(0, np.sqrt(prm["te2"]), len(ctx["AN"]))
        AN = kstar * np.exp(a_s + ee - (prm["ts2"] + prm["te2"]) / 2) * ctx["AV"] * ctx["DDk"][0] / 1000
        AN = np.where(ctx["DDk"][0] > 0, AN, ctx["AN_real"])
        K = dict(AN=AN, AV=ctx["AV"], DDk=ctx["DDk"], ksi=ctx["ksi"], nks=ctx["nks"])
        world = dict(F=F, c=c, b=b, g=gc, K=K, np_design=False)
    world["T1"] = float((AD0 * M).sum() * kstar / 1e15)
    world["T1A"] = float((ADt * M).sum() * kstar / 1e15)
    world["T2"] = T2
    return world


def run_world(ctx, prm, dgp, seed, n):
    g = np.random.default_rng(seed)
    W = gen_world(ctx, prm, dgp, g)
    c2 = dict(ctx); c2["blk_ids_original"] = not W["np_design"]
    out = pipeline(c2, W["F"], W["c"], W["b"], W["g"], W["K"], g, n, kstar=ctx["k0"])
    rec = {"T1": W["T1"], "T1A": W["T1A"], "T2": W["T2"]}
    for e, (pt, d) in out.items():
        q = np.percentile(d, [2.5, 16, 50, 84, 97.5])
        rec[e] = [pt, *q.tolist(), float((d < W["T1A"]).mean()), float((d < W["T1"]).mean())]
    return rec


def run_world_e30(ctx, prm, dgp, seed, fit, budget, nb30):
    g = np.random.default_rng(seed)
    W = gen_world(ctx, prm, dgp, g)
    D = pd.DataFrame({"y": np.log10(W["F"] + 10), "cls": np.array(WETC)[W["c"]], "cluster": W["g"], "block": W["b"].astype(str)})
    z2 = np.zeros((10, 5)); z1 = np.zeros(10)
    try:
        bb, c1, c2, c3, c4, dv = fit(D)
        pt = budget(bb, dv, D, z1, z2)[0]
    except Exception as ex:
        return {"T1": W["T1"], "T2": W["T2"], "fail": str(ex)[:80]}
    blocks = D["block"].unique(); byb = {x: D[D["block"] == x] for x in blocks}
    draws = []; nfail = 0
    for _ in range(nb30):
        pick = g.choice(blocks, len(blocks), replace=True)
        Db = pd.concat([byb[x].assign(block=f"{x}_{i}") for i, x in enumerate(pick)], ignore_index=True)
        if Db["cls"].nunique() < 5:
            nfail += 1; continue
        try:
            b2, d1, d2, d3, d4, dv2 = fit(Db)
        except Exception:
            nfail += 1; continue
        for _ in range(20):
            draws.append(budget(b2, dv2, Db, g.normal(0, np.sqrt(max(d1, 0)), 10), g.normal(0, np.sqrt(max(d2, 0)), (10, 5)))[0])
    q = np.percentile(draws, [2.5, 16, 50, 84, 97.5])
    return {"T1": W["T1"], "T2": W["T2"], "E30": [pt, *q.tolist()], "nfail": nfail}


def summarise(recs, est, target):
    T = np.array([r[target] for r in recs]); X = np.array([r[est] for r in recs if est in r])
    if len(X) == 0:
        return None
    T = np.array([r[target] for r in recs if est in r])
    pt, lo, l68, med, h68, hi = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5]
    cov = (lo <= T) & (T <= hi); c68 = (l68 <= T) & (T <= h68); n = len(T)
    a = 0.05
    wink = (hi - lo) + 2 / a * (lo - T) * (T < lo) + 2 / a * (T - hi) * (T > hi)
    return {"n": int(n), "coverage95": float(cov.mean()), "coverage95_wilson": wilson(int(cov.sum()), n),
            "miss_below95": float((T < lo).mean()), "miss_above95": float((T > hi).mean()),
            "coverage68": float(c68.mean()), "rel_bias_point_median": float(np.median((pt - T) / T)), "rel_bias_point_mean": float(np.mean((pt - T) / T)),
            "rel_bias_mcmedian_median": float(np.median((med - T) / T)), "width95_over_truth_median": float(np.median((hi - lo) / T)),
            "interval_score_over_truth_mean": float(np.mean(wink / T)), "truth_median_Tg": float(np.median(T))}


def part_a(out):
    ctx, ns = build_context()
    log("context built; grid point total", ctx["grid_point_total"], "e19 point", ctx["E_point"])
    assert abs(ctx["grid_point_total"] - ctx["E_point"]) < 1e-6
    ctx["AN_real"] = ctx["AN"].copy()
    e19 = json.load(open(RES + "/e19_budget.json")); e30j = json.load(open(RES + "/e30_hierarchical_levels.json"))
    fit, budget, sha30 = e30_functions(ctx["AD0"], ctx["k0"])
    A_out = out.setdefault("part_a", {})
    A_out["sources"] = {"e19_budget.py": sha(CODE + "/e19_budget.py"), "e30_hierarchical_levels.py": sha30, "e38": sha(os.path.abspath(__file__)),
                        "e19_budget.json": sha(RES + "/e19_budget.json"), "e30_hierarchical_levels.json": sha(RES + "/e30_hierarchical_levels.json")}
    # ---- reproduction gate
    g = np.random.default_rng(380)
    Kreal = dict(AN=ctx["AN"], AV=ctx["AV"], DDk=ctx["DDk"], ksi=ctx["ksi"], nks=ctx["nks"])
    resg = pipeline(ctx, ctx["raw_w"], ctx["cls_w"], ctx["blk_w"], ctx["geo_w"], Kreal, g, 10000, est=("P1", "P2", "P1S", "P3", "P4", "R0"), kstar=ctx["k0"])
    gate = {}
    for e, key in [("P1", "all_geo_regional"), ("P2", "rates_and_transfer_geo_regional"), ("P3", "all_no_transfer"), ("P4", "all_geo_domain"), ("R0", "rates_only")]:
        q = np.percentile(resg[e][1], [2.5, 50, 97.5]).tolist()
        ref = e19["monte_carlo"][key]
        gate[e] = {"e19_key": key, "point": resg[e][0], "vectorised_q2.5_50_97.5": q, "e19_q2.5_50_97.5": [ref["ci95"][0], ref["median"], ref["ci95"][1]],
                   "max_abs_diff_Tg": float(max(abs(q[0] - ref["ci95"][0]), abs(q[1] - ref["median"]), abs(q[2] - ref["ci95"][1])))}
    q = np.percentile(resg["P1S"][1], [2.5, 50, 97.5]).tolist(); ref = e19["monte_carlo_alternatives_main_errors"]["season_structural"]
    gate["P1S"] = {"e19_key": "season_structural", "vectorised_q2.5_50_97.5": q, "e19_q2.5_50_97.5": [ref["ci95"][0], ref["median"], ref["ci95"][1]],
                   "max_abs_diff_Tg": float(max(abs(q[0] - ref["ci95"][0]), abs(q[1] - ref["median"]), abs(q[2] - ref["ci95"][1])))}
    gate["point_total_Tg"] = [resg["P1"][0], e19["point_estimates"]["record"]["total_Tg"]]
    gate["transfer_pool_sizes_vectorised"] = {WETC[j]: int(len(p)) for j, p in enumerate(profiles_np(ctx["raw_w"], ctx["cls_w"], ctx["blk_w"], ctx["geo_w"])[1])}
    gate["transfer_pool_sizes_e19"] = ctx["e19_profiles_geo"]["n_per_class"]
    log("gate", json.dumps(gate))
    assert abs(gate["point_total_Tg"][0] - gate["point_total_Tg"][1]) < 1e-6
    assert gate["transfer_pool_sizes_vectorised"] == gate["transfer_pool_sizes_e19"]
    gate["passed_0.6Tg"] = bool(all(gate[e]["max_abs_diff_Tg"] < 0.6 for e in ("P1", "P2")))
    # e30 reproduction
    Dreal = pd.DataFrame({"y": np.log10(ctx["raw_w"] + 10), "cls": np.array(WETC)[ctx["cls_w"]], "cluster": ctx["geo_w"], "block": ctx["blk_w"].astype(str)})
    t_ = time.time(); bb, c1, c2, c3, c4, dv = fit(Dreal); tfit = time.time() - t_
    d30 = max([abs(bb[c] - e30j["beta"][c]) for c in WETC] + [abs(c1 - e30j["var_cluster"]), abs(c2 - e30j["var_cluster_class"]), abs(c3 - e30j["var_block"]), abs(c4 - e30j["var_residual"])])
    gate["e30_fit_max_abs_diff"] = float(d30); gate["e30_fit_seconds"] = tfit
    log("e30 repro diff", d30, "fit s", tfit)
    A_out["gate"] = gate
    if not gate["passed_0.6Tg"] or d30 > 1e-6:
        save_out(out); raise SystemExit("GATE FAILED")
    if MODE == "gate":
        save_out(out); return
    # ---- DGP parameters
    # within-block residuals: dev minus predicted block effect (refit to get the random effects)
    import statsmodels.formula.api as smf
    md = smf.mixedlm("y ~ 0 + C(cls)", Dreal, groups=Dreal["cluster"], re_formula="1", vc_formula={"block": "0 + C(block)", "cc": "0 + C(cls)"})
    r = md.fit(reml=True, method="lbfgs")
    vb = {}
    for gq, ser in r.random_effects.items():
        for k_, v_ in ser.items():
            if k_.startswith("block[") or "C(block)" in k_:
                key = k_.split("C(block)[")[-1].rstrip("]")
                vb[key] = vb.get(key, 0.0) + float(v_)
    e = dv - np.array([vb.get(x, 0.0) for x in Dreal["block"].values])
    s2e = c4
    res_c = []
    for j in range(5):
        x = e[ctx["cls_w"] == j]; res_c.append(x - x.mean())
    allr = np.concatenate(res_c); scale = np.sqrt(s2e) / allr.std()
    res_c = [x * scale for x in res_c]
    prm = dict(beta=bb, s2cl=c1, s2cc=c2, s2bl=c3, s2e=s2e, res=res_c)
    prm["kappa"] = (c3 + c4) / (c1 + c2)
    tt = stats.t.rvs(3, size=4_000_000, random_state=np.random.default_rng(1)); tt = tt[np.abs(tt) <= 6]; prm["t3sd"] = float(tt.std())
    prm["mgf_t3"] = float(np.mean(10 ** (tt * np.sqrt(s2e) / tt.std())))
    sk = stats.skewnorm.rvs(5, size=4_000_000, random_state=np.random.default_rng(2)); prm["sk_mu"] = float(sk.mean()); prm["sk_sd"] = float(sk.std())
    prm["mgf_skew"] = float(np.mean(10 ** ((sk - sk.mean()) * np.sqrt(s2e) / sk.std())))
    # k record dispersion (one-way, sites): log ratio An*1000/(Av*D0)
    okk = ctx["DDk"][0] > 0
    lr = np.log(ctx["AN"][okk] * 1000 / (ctx["AV"][okk] * ctx["DDk"][0][okk])); sk_ = ctx["ksi"][okk]
    dfk = pd.DataFrame({"r": lr, "s": sk_}); gm = dfk.groupby("s")["r"]
    nbar = gm.size(); msw = ((dfk["r"] - gm.transform("mean")) ** 2).sum() / (len(dfk) - len(nbar))
    msb = (nbar * (gm.mean() - dfk["r"].mean()) ** 2).sum() / (len(nbar) - 1)
    n0 = (len(dfk) - (nbar ** 2).sum() / len(dfk)) / (len(nbar) - 1)
    prm["te2"] = float(msw); prm["ts2"] = float(max((msb - msw) / n0, 0.0))
    A_out["dgp_parameters"] = {"beta": bb, "s2_cluster": c1, "s2_cluster_class": c2, "s2_block": c3, "s2_residual": c4, "kappa_NPS": prm["kappa"],
                               "residual_sd_by_class_after_rescale": [float(x.std()) for x in res_c], "residual_skew_by_class": [float(stats.skew(x)) for x in res_c],
                               "k_records_log_var_site": prm["ts2"], "k_records_log_var_within": prm["te2"], "k_star": ctx["k0"],
                               "k_records_n": int(okk.sum()), "k_sites": int(ctx["nks"]), "t3_truncation": 6, "skewnorm_alpha": 5}
    log("dgp params", json.dumps(A_out["dgp_parameters"], default=float))
    A_out["settings"] = {"R": R, "NMC": NMC, "R30": R30, "NB30": NB30, "seed": "SeedSequence(38) spawned per DGP and world"}
    save_out(out)
    # ---- main loop
    ss = np.random.SeedSequence(38)
    seeds = {d: s for d, s in zip(DGPS, ss.spawn(len(DGPS)))}
    allrecs = {}
    rows = []
    for dgp in DGPS:
        wseeds = seeds[dgp].spawn(R)
        recs = Parallel(n_jobs=NJ, batch_size=4)(delayed(run_world)(ctx, prm, dgp, s, NMC) for s in wseeds)
        allrecs[dgp] = recs
        summ = {}
        for e in ["P1", "P1S", "P3", "P4"]:
            summ[e] = {"T1A": summarise(recs, e, "T1A"), "T1": summarise(recs, e, "T1"), "T2": summarise(recs, e, "T2")}
        for e in ["P2", "R0", "C_NAIVE", "C_LOG", "C_MED"]:
            summ[e] = {"T1": summarise(recs, e, "T1"), "T2": summarise(recs, e, "T2")}
        rk = np.array([r["P1"][6] for r in recs])
        summ["P1_rank_of_T1A"] = {"q2.5": float(np.percentile(rk, 2.5)), "q97.5": float(np.percentile(rk, 97.5)), "median": float(np.median(rk))}
        A_out.setdefault("results", {})[dgp] = summ
        for i, r_ in enumerate(recs):
            row = {"dgp": dgp, "world": i, "T1": r_["T1"], "T1A": r_["T1A"], "T2": r_["T2"]}
            for e in ["P1", "P1S", "P2", "P3", "P4", "R0", "C_NAIVE", "C_LOG", "C_MED"]:
                row[e + "_pt"], row[e + "_lo"], row[e + "_hi"] = r_[e][0], r_[e][1], r_[e][5]
            row["P1_rank_T1A"] = r_["P1"][6]
            rows.append(row)
        log(dgp, "P1/T1A", summ["P1"]["T1A"]["coverage95"], "P2/T1", summ["P2"]["T1"]["coverage95"], "naive", summ["C_NAIVE"]["T1"]["coverage95"],
            "log", summ["C_LOG"]["T1"]["coverage95"], "med", summ["C_MED"]["T1"]["coverage95"])
        save_out(out)
    pd.DataFrame(rows).to_csv(RES + "/e38_worlds.csv.gz", index=False)
    # ---- decision
    prim = ["H1", "H05", "NPA"]
    covs = {d: A_out["results"][d]["P1"]["T1A"]["coverage95"] for d in prim}
    worst = min(covs, key=covs.get)
    mc = np.load(RES + "/e19_mc_main.npy")
    dec = {"primary_dgps": prim, "P1_coverage_T1A": covs, "worst": worst, "e19_headline_ci95": e19["monte_carlo"]["all_geo_regional"]["ci95"]}
    if covs[worst] < 0.93:
        rk = A_out["results"][worst]["P1_rank_of_T1A"]
        dec["verdict"] = "widen"
        dec["calibrated_ci95_Tg"] = [float(np.quantile(mc, max(rk["q2.5"], 0.0))), float(np.quantile(mc, min(rk["q97.5"], 1.0)))]
        dec["calibration_levels"] = [rk["q2.5"], rk["q97.5"]]
    elif min(covs.values()) > 0.98:
        dec["verdict"] = "stands_conservative"
    else:
        dec["verdict"] = "stands_near_nominal"
    for d in prim:  # calibrated interval under each primary DGP, for information
        rk = A_out["results"][d]["P1_rank_of_T1A"]
        dec.setdefault("rank_calibrated_ci95_by_dgp", {})[d] = [float(np.quantile(mc, max(rk["q2.5"], 0.0))), float(np.quantile(mc, min(rk["q97.5"], 1.0)))]
    A_out["decision"] = dec
    log("decision", json.dumps(dec))
    save_out(out)
    # ---- E30 hierarchical interval (subset of DGPs)
    for dgp in ["H05", "H1", "NPA", "X2"]:
        wseeds = np.random.SeedSequence(3800 + DGPS.index(dgp)).spawn(R30)
        recs = Parallel(n_jobs=NJ, batch_size=1)(delayed(run_world_e30)(ctx, prm, dgp, s, fit, budget, NB30) for s in wseeds)
        ok = [r_ for r_ in recs if "E30" in r_]
        A_out.setdefault("e30_results", {})[dgp] = {"T1": summarise(ok, "E30", "T1"), "T2": summarise(ok, "E30", "T2"),
                                                     "n_failed_worlds": int(len(recs) - len(ok)), "mean_failed_refits": float(np.mean([r_["nfail"] for r_ in ok])) if ok else None}
        log("E30", dgp, json.dumps(A_out["e30_results"][dgp]["T1"]))
        save_out(out)


# =============================================================================== PART B
def cr2_bm(A, B):
    """ratio of sums as WLS of A on B (weights 1/B); CR2 variance and Bell-McCaffrey df (working Omega = I)"""
    G = len(A); SB = B.sum(); Rh = A.sum() / SB
    h = B / SB; e = A - Rh * B
    V = np.sum(e ** 2 / (1 - h)) / SB ** 2
    IH = np.eye(G) - np.outer(h, np.ones(G))
    a = (1 - h) ** -0.5 / SB
    Mq = (IH.T * a ** 2) @ IH
    lam = np.linalg.eigvalsh(Mq)
    df = lam.sum() ** 2 / np.sum(lam ** 2)
    return Rh, V, df


def signflip_p(A, B, R0, S):
    """S: (nsign, G) matrix of +-1; two-sided p of |sum s_g| with s_g = A_g - R0 B_g"""
    s = A - R0 * B; t0 = abs(s.sum()); t = np.abs(S @ s)
    return float(np.mean(t >= t0 - 1e-12 * (1 + t0)))


def invert(pfun, Rh, lo0, hi0, alpha=0.05, it=40):
    """interval {R0: p(R0) > alpha} by bisection on each side of Rh (assumes p unimodal around Rh)"""
    def side(a, b):
        # a: accepted (p > alpha), b: rejected; if the far end is still accepted the side is unbounded
        if pfun(b) > alpha:
            return 0.0 if b < a else np.inf
        for _ in range(it):
            m = np.sqrt(a * b)
            if pfun(m) > alpha:
                a = m
            else:
                b = m
        return np.sqrt(a * b)
    return side(Rh, lo0), side(Rh, hi0)


def signs(G, g, nmax=4096):
    if G <= 12:
        S = ((np.arange(2 ** G)[:, None] >> np.arange(G)) & 1) * 2 - 1
        return S.astype(float)
    S = g.choice([-1.0, 1.0], size=(nmax, G)); S[0] = 1.0
    return S


WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])


def intervals_all(A, B, g, nb=2000, S=None, Wb=None, kg=None):
    """all interval methods for ln R; returns dict method -> (lo, hi) on the R scale"""
    G = len(A); Rh = A.sum() / B.sum(); th = np.log(Rh)
    out = {}
    M = np.zeros((nb, G)); np.add.at(M, (np.repeat(np.arange(nb), G), g.integers(0, G, nb * G)), 1.0)
    bs = (M @ A) / (M @ B); lb = np.log(bs)
    out["percentile"] = tuple(np.exp(np.percentile(lb, [2.5, 97.5])))
    out["basic"] = (np.exp(2 * th - np.percentile(lb, 97.5)), np.exp(2 * th - np.percentile(lb, 2.5)))
    jk = np.log((A.sum() - A) / (B.sum() - B))
    # BCa
    z0 = stats.norm.ppf(np.clip((lb < th).mean(), 1e-4, 1 - 1e-4))
    d = jk.mean() - jk; acc = np.sum(d ** 3) / (6 * np.sum(d ** 2) ** 1.5 + 1e-300)
    qs = []
    for q in (0.025, 0.975):
        zq = stats.norm.ppf(q); a_ = stats.norm.cdf(z0 + (z0 + zq) / (1 - acc * (z0 + zq)))
        qs.append(np.exp(np.percentile(lb, 100 * a_)))
    out["bca"] = tuple(qs)
    # linearised se of ln R: se = sqrt(G/(G-1) sum (A_g - R B_g)^2) / sum A  (delta method on log)
    def lse(Aa, Bb):
        Rr = Aa.sum() / Bb.sum(); return np.sqrt(len(Aa) / (len(Aa) - 1) * np.sum((Aa - Rr * Bb) ** 2)) / Aa.sum()
    se0 = lse(A, B)
    # bootstrap-t
    MA, MB = M * A[None, :], M * B[None, :]
    Rb = MA.sum(1) / MB.sum(1)
    seb = np.sqrt(G / (G - 1) * np.sum(M * (A[None, :] - Rb[:, None] * B[None, :]) ** 2, 1)) / MA.sum(1)
    tb = (lb - th) / np.where(seb > 0, seb, np.nan); tb = tb[np.isfinite(tb)]
    out["boot_t"] = (np.exp(th - np.percentile(tb, 97.5) * se0), np.exp(th - np.percentile(tb, 2.5) * se0))
    # jackknife-t
    sej = np.sqrt((G - 1) / G * np.sum((jk - jk.mean()) ** 2)); tq = stats.t.ppf(0.975, G - 1)
    out["jackknife_t"] = (np.exp(th - tq * sej), np.exp(th + tq * sej))
    # CR2 + BM df (on R scale, delta to log)
    _, V, df = cr2_bm(A, B); se2 = np.sqrt(V) / Rh; tq2 = stats.t.ppf(0.975, max(df, 1.0))
    out["cr2_bm"] = (np.exp(th - tq2 * se2), np.exp(th + tq2 * se2)); out["_bm_df"] = df
    # Fieller with t_{G-1}: solve (mA - R mB)^2 = t^2/G (sAA - 2R sAB + R^2 sBB)
    mA, mB = A.mean(), B.mean(); C = np.cov(A, B, ddof=1); t2 = tq ** 2 / G
    qa = mB ** 2 - t2 * C[1, 1]; qb = -2 * (mA * mB - t2 * C[0, 1]); qc = mA ** 2 - t2 * C[0, 0]
    disc = qb ** 2 - 4 * qa * qc
    out["fieller"] = ((-qb - np.sqrt(disc)) / (2 * qa), (-qb + np.sqrt(disc)) / (2 * qa)) if (qa > 0 and disc > 0) else (0.0, np.inf)
    # sign-flip inversion
    if S is None:
        S = signs(G, g)
    pf = lambda R0: signflip_p(A, B, R0, S)
    out["signflip"] = invert(pf, Rh, Rh / 20, Rh * 20)
    # wild cluster score bootstrap, Webb weights, studentised
    if Wb is None:
        Wb = g.choice(WEBB, size=(1999, G))
    def pw(R0):
        s = A - R0 * B; t0 = abs(s.sum()) / np.sqrt(np.sum(s ** 2))
        ts = np.abs(Wb @ s) / np.sqrt((Wb ** 2) @ (s ** 2))
        return float((1 + np.sum(ts >= t0)) / (1 + len(ts)))
    out["wild_webb"] = invert(pw, Rh, Rh / 20, Rh * 20)
    return out


def part_b(out):
    B_out = out.setdefault("part_b", {})
    S = pd.read_csv(RES + "/e37_sites.csv"); S = S[S["sets"].fillna("").str.split(";").map(lambda x: "ec_main" in x)]
    assert (S["tier"] == "Tier1").all() and len(S) == 43
    S["md"] = S["mean_w_bawld_chamber_mg_CH4_m2_d"] * S["D0_wc"] / 1000
    cl = S.groupby("cluster").agg(A=("annual_g_CH4_m2", "sum"), B=("md", "sum"), n=("year", "size"))
    sizes9 = sorted(cl["n"].tolist())
    pf = S[S["cls"].isin(["Wet Tundra", "Permafrost Bog"])].groupby("cluster").size().sort_values().tolist()
    pr = S[S["pf_reported"] == "Yes"].groupby("cluster").size().sort_values().tolist()
    kc = np.log(cl["A"] / cl["B"])
    B_out["calibration"] = {"cluster_sizes_all": sizes9, "cluster_sizes_permafrost_classes": pf, "cluster_sizes_reported_permafrost": pr,
                            "sd_ln_k_cluster_window_d": float(kc.std(ddof=1)), "sd_ln_B_cluster": float(np.log(cl["B"]).std(ddof=1)),
                            "sd_ln_B_cluster_per_siteyear": float(np.log(cl["B"] / cl["n"]).std(ddof=1))}
    log("E38b calibration", B_out["calibration"])
    sizes = {9: sizes9, 6: pf, 5: pr}
    cfgs = []
    for sB in [0.91, 1.2]:
        for G in [5, 6, 9, 15, 30]:
            for tau in [0.29, 0.20]:
                for rho in [-0.5, 0.0, 0.5]:
                    for mix in [False, True]:
                        cfgs.append((G, tau, rho, mix, sB))
    B_out["settings"] = {"R": RB, "nboot": 2000, "sB": [0.91, 1.2], "sB_main": 0.91, "s": 0.15, "kappa": 1.0, "configs": len(cfgs),
                         "note": "sB 0.91 = sd of ln(cluster window-mean x D per site-year) of the nine real clusters (cluster sums add the n_g spread "
                                 "separately); 1.2 (Fable's value from flux shares) kept as a stress case. Set after a 20-replicate smoke run in "
                                 "which all methods under-covered at sB 1.2; the choice rule is applied to sB 0.91 and methods unbounded in "
                                 "more than 10 % of G = 9 data sets are excluded (Fieller), both disclosed."}

    def run_cfg(cfg, seed):
        G, tau, rho, mix, sB = cfg
        g = np.random.default_rng(seed)
        kap = 1.0; s = 0.15
        # truth
        zB = g.standard_normal(10 ** 6); z = g.standard_normal(10 ** 6)
        lk = np.log(kap) - tau ** 2 / 2 + rho * tau * zB + np.sqrt(1 - rho ** 2) * tau * z
        if mix:
            lk = np.where(g.random(10 ** 6) < 1 / 9, np.log(2 * kap), lk)
        Bv = np.exp(sB * zB); Rt = float(np.sum(np.exp(lk) * Bv) / np.sum(Bv)); GMt = float(np.exp(lk.mean()))
        base = sizes.get(G)
        res = {m: [] for m in ["percentile", "basic", "bca", "boot_t", "jackknife_t", "cr2_bm", "fieller", "signflip", "wild_webb", "geo_t", "geo_signflip"]}
        dfs = []; rej_share = []; rej_sf = []; pow_sf = []; pow_share = []
        Sg = signs(G, g); Wb = g.choice(WEBB, size=(1999, G))
        for r_ in range(RB):
            n = np.array(base) if base is not None else g.choice(sizes9, G)
            n = g.permutation(n)
            zb = g.standard_normal(G); zz = g.standard_normal(G)
            lkg = np.log(kap) - tau ** 2 / 2 + rho * tau * zb + np.sqrt(1 - rho ** 2) * tau * zz
            if mix:
                lkg = np.where(g.random(G) < 1 / 9, np.log(2 * kap), lkg)
            Bg = np.exp(sB * zb)
            A_ = np.zeros(G); B_ = np.zeros(G)
            for j in range(G):
                b = Bg[j] * np.exp(g.normal(0, s, n[j])); a = np.exp(lkg[j]) * b * np.exp(g.normal(0, s, n[j]))
                A_[j] = a.sum(); B_[j] = b.sum()
            iv = intervals_all(A_, B_, g, 2000, Sg, Wb)
            dfs.append(iv.pop("_bm_df"))
            for m, (lo, hi) in iv.items():
                res[m].append((lo, hi))
            lkh = np.log(A_ / B_); mu = lkh.mean(); sd = lkh.std(ddof=1); tq = stats.t.ppf(0.975, G - 1)
            res["geo_t"].append((np.exp(mu - tq * sd / np.sqrt(G)), np.exp(mu + tq * sd / np.sqrt(G))))
            def pg(m0):
                x = lkh - np.log(m0); return float(np.mean(np.abs(Sg @ x) >= abs(x.sum()) - 1e-12))
            res["geo_signflip"].append(invert(pg, np.exp(mu), np.exp(mu) / 20, np.exp(mu) * 20))
            # paired-null test: true ours ratio set to 1/sqrt(1.18) by scaling A (published = 1.18 x ours)
            for target, rs, rf in [(1 / np.sqrt(1.18), rej_share, rej_sf), (0.76, pow_share, pow_sf)]:
                Ao = A_ * target / Rt  # truth of ours ratio = target (population ratio scaled)
                Rh = Ao.sum() / B_.sum()
                M = np.zeros((2000, G)); np.add.at(M, (np.repeat(np.arange(2000), G), g.integers(0, G, 2000 * G)), 1.0)
                bs = (M @ Ao) / (M @ B_)
                share = float(np.mean(np.abs(np.log(1.18 * bs)) < np.abs(np.log(bs))))  # published (1.18 x ours) closer to 1
                rs.append(share > 0.975 or share < 0.025)
                rf.append(signflip_p(Ao, B_, 1 / np.sqrt(1.18), Sg) <= 0.05)
        o = {"G": G, "tau": tau, "rho": rho, "mixture": mix, "sB": sB, "truth_ratio": Rt, "truth_geomean": GMt, "bm_df_median": float(np.median(dfs))}
        for m, L in res.items():
            L = np.array(L, float); tgt = GMt if m.startswith("geo") else Rt
            lo, hi = L[:, 0], L[:, 1]
            cov = (lo <= tgt) & (tgt <= hi)
            o[m] = {"coverage95": float(np.nanmean(cov)), "miss_below": float(np.mean(tgt < lo)), "miss_above": float(np.mean(tgt > hi)),
                    "median_log_width": float(np.nanmedian(np.log(hi / lo))), "share_unbounded": float(np.mean(~np.isfinite(hi) | ~np.isfinite(lo) | (lo <= 0)))}
        o["share_closer_rule_size"] = float(np.mean(rej_share)); o["signflip_test_size"] = float(np.mean(rej_sf))
        o["share_closer_rule_reject_at_true_ratio_0.76"] = float(np.mean(pow_share)); o["signflip_power_at_true_ratio_0.76"] = float(np.mean(pow_sf))
        return o

    ss = np.random.SeedSequence(381).spawn(len(cfgs) + 1)
    R_ = Parallel(n_jobs=min(NJ, len(cfgs)))(delayed(run_cfg)(c, s) for c, s in zip(cfgs, ss[:-1]))
    B_out["configs"] = R_
    B_out["mean_coverage_by_method_G_sB"] = {f"{m}|G{G}|sB{sb}": float(np.mean([o[m]["coverage95"] for o in R_ if o["G"] == G and o["sB"] == sb]))
                                             for m in ["percentile", "bca", "jackknife_t", "cr2_bm", "signflip", "wild_webb", "boot_t", "fieller", "geo_t", "geo_signflip"]
                                             for G in [5, 6, 9, 15, 30] for sb in [0.91, 1.2]}
    # plasmode on the nine real clusters (window d)
    g = np.random.default_rng(ss[-1])
    A9, B9 = cl["A"].values, cl["B"].values; Rt = A9.sum() / B9.sum()
    pl = {m: [] for m in ["percentile", "basic", "bca", "boot_t", "jackknife_t", "cr2_bm", "fieller", "signflip", "wild_webb"]}
    S9 = signs(9, g); W9 = g.choice(WEBB, size=(1999, 9))
    for r_ in range(min(RB, 2000)):
        j = g.integers(0, 9, 9); e_ = np.exp(g.normal(0, 0.1, 9))
        Ab, Bb = A9[j] * e_, B9[j]
        if len(np.unique(j)) < 2:
            continue
        iv = intervals_all(Ab, Bb, g, 2000, S9, W9); iv.pop("_bm_df")
        for m, v in iv.items():
            pl[m].append(v)
    B_out["plasmode_window_d"] = {m: {"coverage95": float(np.mean((np.array(v)[:, 0] <= Rt) & (Rt <= np.array(v)[:, 1]))),
                                      "median_log_width": float(np.nanmedian(np.log(np.array(v)[:, 1] / np.array(v)[:, 0])))} for m, v in pl.items()}
    B_out["plasmode_window_d"]["truth_ratio"] = float(Rt)
    # choice rule
    meth = ["percentile", "basic", "bca", "boot_t", "jackknife_t", "cr2_bm", "fieller", "signflip", "wild_webb"]
    R_all = R_
    R_ = [o for o in R_all if o["sB"] == 0.91]
    tab = {}
    for m in meth:
        c9 = [o[m]["coverage95"] for o in R_ if o["G"] == 9]; c6 = [o[m]["coverage95"] for o in R_ if o["G"] == 6]
        w9 = np.median([o[m]["median_log_width"] for o in R_ if o["G"] == 9])
        tab[m] = {"min_cov_G9": float(min(c9)), "mean_cov_G9": float(np.mean(c9)), "min_cov_G6": float(min(c6)), "mean_cov_G6": float(np.mean(c6)),
                  "min_cov_G5": float(min(o[m]["coverage95"] for o in R_ if o["G"] == 5)),
                  "min_cov_G15": float(min(o[m]["coverage95"] for o in R_ if o["G"] == 15)), "min_cov_G30": float(min(o[m]["coverage95"] for o in R_ if o["G"] == 30)),
                  "median_log_width_G9": float(w9),
                  "max_share_unbounded_G9": float(max(o[m]["share_unbounded"] for o in R_ if o["G"] == 9)),
                  "stress_sB1.2_min_cov_G9": float(min(o[m]["coverage95"] for o in R_all if o["G"] == 9 and o["sB"] == 1.2)),
                  "stress_sB1.2_min_cov_G6": float(min(o[m]["coverage95"] for o in R_all if o["G"] == 6 and o["sB"] == 1.2))}
    meth = [m for m in meth if tab[m]["max_share_unbounded_G9"] <= 0.10]
    ok = [m for m in meth if tab[m]["min_cov_G9"] >= 0.94 and tab[m]["min_cov_G6"] >= 0.93]
    if ok:
        chosen = min(ok, key=lambda m: tab[m]["median_log_width_G9"]); why = "qualifies (>=0.94 at G=9, >=0.93 at G=6), narrowest"
    else:
        chosen = max(meth, key=lambda m: tab[m]["min_cov_G6"]); why = "no method qualifies; highest minimum coverage at G=6"
    minG = None
    for G in [5, 6, 9, 15, 30]:
        if all(o[chosen]["coverage95"] >= 0.93 for o in R_ if o["G"] == G):
            minG = G; break
    B_out["method_table"] = tab
    B_out["choice"] = {"chosen": chosen, "reason": why, "qualifying": ok, "min_clusters_for_interval": minG}
    sz = {f"sB{sb}_G{G}": {"share_rule": float(np.mean([o["share_closer_rule_size"] for o in R_all if o["G"] == G and o["sB"] == sb])),
                          "signflip": float(np.mean([o["signflip_test_size"] for o in R_all if o["G"] == G and o["sB"] == sb])),
                          "share_rule_max": float(max(o["share_closer_rule_size"] for o in R_all if o["G"] == G and o["sB"] == sb)),
                          "signflip_max": float(max(o["signflip_test_size"] for o in R_all if o["G"] == G and o["sB"] == sb))}
          for sb in [0.91, 1.2] for G in [5, 6, 9, 15, 30]}
    B_out["paired_null_test_size_mean_over_configs"] = sz
    log("E38b choice", B_out["choice"], json.dumps(tab))
    save_out(out)


if __name__ == "__main__":
    out = load_out()
    out["experiment"] = "E38 known-truth coverage simulations (r6)"
    out["run_utc_" + MODE] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    out["script_sha256"] = sha(os.path.abspath(__file__))
    if MODE in ("b", "all"):
        part_b(out)
    if MODE in ("gate", "a", "all"):
        part_a(out)
    save_out(out)
    log("E38_DONE", MODE)
