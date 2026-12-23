"""Cutting tested against tracking noise (design_types.md §4 + Revision 1 R3). No preset rate.

    .venv/bin/python -m p1.cutnoise noise              # tracking-noise estimate (still + moving frames)
    .venv/bin/python -m p1.cutnoise synth              # null q95(n), held-out null, smooth paths, known cuts
    .venv/bin/python -m p1.cutnoise real               # real development plays: rate, min-length share,
                                                       #   recurrence under re-noising, 20 drawn plays
Binary segmentation: the best single cut of a piece (piecewise-linear trend SSE on the standardised features,
minimum 2 steps a side) is kept if its gain exceeds q95(n), the 95th percentile of the best-cut gain on no-cut null
paths of n steps; then both sides are tested again.
-> out/reports/cuts/
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit

from . import data, features as F, fs5
from .common import load_config, out_dir
from .preprocess import prep, prep_params

DT, MINLEN = 0.1, 2
BINS = np.array([0.0, 0.5, 2.0, 4.0, 6.0, np.inf])
BIN_NAMES = ["<0.5", "0.5-2", "2-4", "4-6", ">=6"]
KS = (3, 4, 5)
N_NULL, N_NULL_HOLD, N_SMOOTH, N_KNOWN = 4000, 2000, 1000, 1000
N_REAL_PER_PLAYER, N_STAB, N_REP, TOL = 60, 2000, 20, 0.5


# ================================================================ noise
def diff_coefs(k):
    c = np.array([1.0])
    for _ in range(k):
        c = np.r_[c, 0] - np.r_[0, c]
    return c


def ar1_var_factor(k, rho):
    c = diff_coefs(k); i = np.arange(len(c))
    return float(c @ (rho ** np.abs(i[:, None] - i[None])) @ c)


def mad_var(v):
    v = v[np.isfinite(v)]
    return (1.4826 * np.median(np.abs(v - np.median(v)))) ** 2 if len(v) > 20 else np.nan


def estimate_noise(trs):
    """Per speed bin: robust var of Δ^k x, Δ^k y (k = 3, 4, 5) -> (σ, ρ) of AR(1) noise by least squares on log var.
    Still spans: residual about a centred 9-frame linear fit, leverage-corrected (white-noise σ)."""
    D = {k: [] for k in KS}; S = []; still_res = []
    for t in trs:
        x, y, s = t["x"], t["y"], t["s"]
        for k in KS:
            dx = np.convolve(x, diff_coefs(k)[::-1], "valid"); dy = np.convolve(y, diff_coefs(k)[::-1], "valid")
            sc = s[k // 2: k // 2 + len(dx)]
            D[k].append(np.c_[dx, dy, sc])
        still = s < 0.5
        r = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
        for a, b in zip(r[::2], r[1::2]):
            if b - a >= 10:
                for c0 in range(a + 4, b - 4):
                    for v in (x, y):
                        seg = v[c0 - 4: c0 + 5]; tt = np.arange(-4, 5)
                        fit = seg.mean() + (tt @ seg) / (tt @ tt) * tt
                        still_res.append(seg[4] - fit[4])
    rows = []
    for bi, name in enumerate(BIN_NAMES):
        vk = {}
        for k in KS:
            A = np.concatenate(D[k]); m = (A[:, 2] >= BINS[bi]) & (A[:, 2] < BINS[bi + 1])
            vk[k] = (mad_var(A[m, 0]) + mad_var(A[m, 1])) / 2 if m.sum() > 50 else np.nan
        best = None
        for rho in np.linspace(-0.5, 0.95, 146):
            f = np.array([ar1_var_factor(k, rho) for k in KS]); v = np.array([vk[k] for k in KS])
            if not np.isfinite(v).all():
                continue
            ls2 = np.mean(np.log(v) - np.log(f))
            err = np.sum((np.log(v) - np.log(f) - ls2) ** 2)
            if best is None or err < best[0]:
                best = (err, rho, np.sqrt(np.exp(ls2)))
        white = {f"sigma_white_k{k}": np.sqrt(vk[k] / ar1_var_factor(k, 0.0)) for k in KS}
        rows.append({"speed_bin": name, "n_frames": int(sum(((d[:, 2] >= BINS[bi]) & (d[:, 2] < BINS[bi + 1])).sum()
                                                            for d in D[3])),
                     **white, "sigma_ar1": best[2] if best else np.nan, "rho_ar1": best[1] if best else np.nan,
                     "fit_err": best[0] if best else np.nan})
    still_sigma = float(np.sqrt(np.mean(np.square(still_res)) / (1 - 1 / 9))) if still_res else np.nan
    return pd.DataFrame(rows), still_sigma, len(still_res) // 2


def still_residuals(trs, min_len=20):
    res = []
    for t in trs:
        still = t["s"] < 0.5
        r = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
        for a, b in zip(r[::2], r[1::2]):
            if b - a >= min_len:
                for v in (t["x"][a:b], t["y"][a:b]):
                    tt = np.arange(b - a); res.append(v - np.polyval(np.polyfit(tt, v, 1), tt))
    return res


def fit_ar2(res):
    """Yule-Walker AR(2) on pooled still-span residuals -> phi1, phi2, marginal sd, autocorrelations."""
    g = lambda L: np.sum([np.sum(r[:len(r) - L] * r[L:]) for r in res]) / np.sum([len(r) - L for r in res])
    g0, g1, g2 = g(0), g(1), g(2)
    r1, r2 = g1 / g0, g2 / g0
    phi = np.linalg.solve([[1, r1], [r1, 1]], [r1, r2])
    return float(phi[0]), float(phi[1]), float(np.sqrt(g0)), [float(g(L) / g0) for L in range(1, 8)]


def noise_model(cfg):
    z = json.loads((out_dir(cfg, "reports", "cuts") / "noise.json").read_text())
    return {"phi1": z["phi1"], "phi2": z["phi2"], "sd": z["sd"]}


def ar_noise(n, nm, mult, rng, burn=60):
    """AR(2) noise with marginal SD nm['sd'] * mult (innovation SD from the AR(2) variance formula)."""
    p1, p2 = nm["phi1"], nm["phi2"]
    g0 = (1 - p2) / ((1 + p2) * ((1 - p2) ** 2 - p1 ** 2))         # marginal variance per unit innovation variance
    z = rng.normal(size=n + burn) / np.sqrt(g0); e = np.zeros(n + burn)
    for i in range(2, n + burn):
        e[i] = p1 * e[i - 1] + p2 * e[i - 2] + z[i]
    return e[burn:] * nm["sd"] * mult


def add_tracking_noise(x, y, nm, mult, rng):
    q = lambda v: np.round(v * 100) / 100
    return q(x + ar_noise(len(x), nm, mult, rng)), q(y + ar_noise(len(y), nm, mult, rng))


# ================================================================ segmentation
@njit(cache=True)
def _prefix(Z, a, n):
    d = Z.shape[1]
    Sx = np.zeros(n + 1); Sxx = np.zeros(n + 1)
    Sy = np.zeros((n + 1, d)); Sxy = np.zeros((n + 1, d)); Syy = np.zeros((n + 1, d))
    for i in range(n):
        Sx[i + 1] = Sx[i] + i; Sxx[i + 1] = Sxx[i] + i * i
        for k in range(d):
            y = Z[a + i, k]
            Sy[i + 1, k] = Sy[i, k] + y; Sxy[i + 1, k] = Sxy[i, k] + i * y; Syy[i + 1, k] = Syy[i, k] + y * y
    return Sx, Sxx, Sy, Sxy, Syy


@njit(cache=True)
def _cost(P, i, j):
    Sx, Sxx, Sy, Sxy, Syy = P
    m = j - i
    sx = Sx[j] - Sx[i]; vx = (Sxx[j] - Sxx[i]) - sx * sx / m
    c = 0.0
    for k in range(Sy.shape[1]):
        sy = Sy[j, k] - Sy[i, k]
        r = (Syy[j, k] - Syy[i, k]) - sy * sy / m
        if vx > 1e-12:
            cv = (Sxy[j, k] - Sxy[i, k]) - sx * sy / m
            r -= cv * cv / vx
        c += r
    return c


@njit(cache=True)
def _best(P, i, j, minlen):
    full = _cost(P, i, j); best = -1.0; bk = -1
    for k in range(i + minlen, j - minlen + 1):
        g = full - _cost(P, i, k) - _cost(P, k, j)
        if g > best:
            best = g; bk = k
    return best, bk


@njit(cache=True)
def best_gain(Z, a, n, minlen):
    if n < 2 * minlen:
        return -1.0
    P = _prefix(Z, a, n)
    return _best(P, 0, n, minlen)[0]


@njit(cache=True)
def binseg(Z, a, n, thr, minlen, starts):
    """Mark segment starts in starts[a:a+n]; thr[m] = threshold for a piece of m steps."""
    for i in range(n):
        starts[a + i] = False
    starts[a] = True
    if n < 2 * minlen:
        return 1
    P = _prefix(Z, a, n)
    stack_i = [0]; stack_j = [n]; cnt = 1
    while len(stack_i):
        i = stack_i.pop(); j = stack_j.pop()
        if j - i < 2 * minlen:
            continue
        g, k = _best(P, i, j, minlen)
        m = j - i
        t = thr[m] if m < len(thr) else thr[len(thr) - 1]
        if k > 0 and g > t:
            starts[a + k] = True; cnt += 1
            stack_i.append(i); stack_j.append(k); stack_i.append(k); stack_j.append(j)
    return cnt


def fit_q95(n, gain):
    """95th percentile of the null best-cut gain at n steps: binned 95th percentiles (20 bins in log n),
    interpolated linearly in log n, held constant beyond the first and last bins (no extrapolation)."""
    ln = np.log(n); edges = np.quantile(ln, np.linspace(0, 1, 21))
    xs, qs = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ln >= a) & (ln <= b)
        if m.sum() >= 50:
            xs.append(ln[m].mean()); qs.append(np.quantile(gain[m], 0.95))
    coef = None
    grid = np.arange(0, 400)
    vals = np.interp(np.log(np.maximum(grid, 1)), xs, qs)      # constant beyond the first / last bin
    return vals, coef, pd.DataFrame({"log_n": xs, "q95": qs})


# ================================================================ features
class Feat:
    def __init__(self, cfg, cols):
        self.cfg, self.cols, self.P = cfg, cols, prep_params(cfg)
        self.dims, _ = fs5.dim_map(cols)
        self.mu = self.sd = None

    def steps(self, x, y):
        """-> E (steps x dims, raw), piece, progress, speed per step; None if no steps."""
        pr = prep(x, y, start="first", p=self.P); s = pr.steps
        if len(s) < 2:
            return None
        f = F.compute(s, games=False, step=self.P.get("step_yd", 0.5), L=self.P.get("L", 1.0))
        f[fs5.RAND] = 0.0
        return {"E": fs5.expand(f, self.cols), "piece": s.piece.to_numpy(), "P": fs5.traj_progress(s),
                "speed": s.speed.to_numpy(float), "x": s.x.to_numpy(float), "y": s.y.to_numpy(float)}

    def set_scale(self, Es):
        E = np.concatenate(Es); mu = np.nanmean(E, 0); sd = np.nanstd(E, 0)
        for c in self.cols:
            if fs5.circ(c):
                i, j = self.dims[c]; sd[i] = sd[j] = np.sqrt(sd[i] ** 2 + sd[j] ** 2)
        sd[sd == 0] = 1
        self.mu, self.sd = mu, sd

    def Z(self, E):
        return np.ascontiguousarray(np.nan_to_num((E - self.mu) / self.sd), dtype=np.float64)


def segment_play(Z, piece, thr):
    starts = np.zeros(len(Z), bool)
    a, b = fs5.pieces_of(piece)
    for i, j in zip(a, b):
        binseg(Z, i, j - i, thr, MINLEN, starts)
    return starts


def cut_progress(st, P, piece):
    """Progress (yd) of every cut (segment start that is not a piece start)."""
    a, _ = fs5.pieces_of(piece)
    k = np.setdiff1d(np.flatnonzero(st), a)
    return P[k]


# ================================================================ made-up paths
def integrate(v, om):
    psi = np.cumsum(om) * DT
    x = np.cumsum(v * np.cos(psi)) * DT; y = np.cumsum(v * np.sin(psi)) * DT
    return x, y


def null_path(rng, prm, n_steps):
    """Speed and turn rate each change linearly in time (no cut in the DP's own model)."""
    for _ in range(50):
        v0 = rng.choice(prm["v"]); a = rng.choice(prm["a"]); w0 = rng.choice(prm["w"]); b = rng.choice(prm["b"])
        T = max(n_steps * 0.5 / max(v0, 1.0), 1.0) * 1.3
        t = np.arange(0, T, DT)
        v = v0 + a * t; om = w0 + b * t
        if v.min() >= 0.8 and v.max() <= 10.5 and np.abs(om).max() <= np.quantile(np.abs(prm["w"]), 0.99):
            return v, om
        a *= 0.3; b *= 0.3
    return np.full(len(t), max(v0, 1.0)), np.zeros(len(t))


def smooth_path(rng, kind, T):
    t = np.arange(0, T, DT); u = t / T
    if kind == "sigmoid_speed":
        v = rng.uniform(2, 4) + rng.uniform(2, 4) / (1 + np.exp(-(u - 0.5) * rng.uniform(4, 8)))
        om = np.full(len(t), rng.normal(0, 0.15))
    elif kind == "sine_turn":
        v = np.full(len(t), rng.uniform(3, 7)); om = rng.uniform(0.3, 0.8) * np.sin(2 * np.pi * u * rng.uniform(0.5, 1.5))
    elif kind == "quadratic_turn":
        v = np.full(len(t), rng.uniform(3, 7)); om = rng.uniform(-1, 1) * (u - 0.5) ** 2 * 4
    else:                                                     # long gentle curve with a slow speed drift
        v = rng.uniform(4, 7) + rng.uniform(-1, 1) * np.sin(np.pi * u); om = np.full(len(t), rng.uniform(0.05, 0.2))
    return v, om


def known_path(rng, prm):
    """2-6 pieces; at every join the turn rate jumps, the acceleration jumps, or both (speed stays continuous;
    acceleration is limited so speed stays in 1-9.5 yd/s without clipping)."""
    k = rng.integers(2, 7); v_cur = rng.uniform(2, 7); w_cur = float(rng.choice(prm["w"])); a_cur = 0.0
    vs, oms, joins, jumps = [], [], [], []
    for i in range(k):
        T = rng.uniform(0.8, 2.5); t = np.arange(0, T, DT)
        kind = rng.choice(["turn", "acc", "both"]) if i > 0 else "none"
        w_new, a_new = w_cur, a_cur
        if kind in ("turn", "both"):
            while abs(w_new - w_cur) < 0.1:
                w_new = rng.uniform(-2.5, 2.5)
        if kind in ("acc", "both") or i == 0:
            lo, hi = (1.0 - v_cur) / T, (9.5 - v_cur) / T
            for _ in range(100):
                a_new = rng.uniform(max(-4, lo), min(4, hi))
                if i == 0 or abs(a_new - a_cur) >= 0.3:
                    break
        a_new = float(np.clip(a_new, (1.0 - v_cur) / T, (9.5 - v_cur) / T))
        if i > 0:
            jumps.append({"d_turn": abs(w_new - w_cur), "d_acc": abs(a_new - a_cur), "kind": kind})
        v = v_cur + a_new * t; om = np.full(len(t), w_new)
        vs.append(v); oms.append(om); joins.append(sum(len(z) for z in vs))
        v_cur, w_cur, a_cur = v[-1] + a_new * DT, w_new, a_new
    return np.concatenate(vs), np.concatenate(oms), np.array(joins[:-1]), jumps


# ---------------------------------------------------------------- workers (made-up)
_G = {}


def _init(cfg, cols, mu, sd, nm, mult, prm, thr):
    f = Feat(cfg, cols); f.mu, f.sd = mu, sd
    _G.update(f=f, nm=nm, mult=mult, prm=prm, thr=thr)


def _noisy(v, om, rng):
    x, y = integrate(v, om)
    return add_tracking_noise(x, y, _G["nm"], _G["mult"], rng)


def _longest_piece(r):
    a, b = fs5.pieces_of(r["piece"]); i = np.argmax(b - a)
    return a[i], b[i]


def w_null(seed):
    rng = np.random.default_rng(seed); n_target = int(np.exp(rng.uniform(np.log(4), np.log(120))))
    v, om = null_path(rng, _G["prm"], n_target)
    x, y = _noisy(v, om, rng); r = _G["f"].steps(x, y)
    if r is None:
        return None
    Z = _G["f"].Z(r["E"]); a, b = _longest_piece(r)
    out = {"n": b - a, "gain": best_gain(Z, a, b - a, MINLEN)}
    if _G["thr"] is not None:
        st = segment_play(Z[a:b], r["piece"][a:b], _G["thr"]); out["cuts"] = int(st.sum() - 1)
        out["yd"] = float(r["P"][b - 1] - r["P"][a])
    return out


def w_smooth(arg):
    seed, kind = arg
    rng = np.random.default_rng(seed); v, om = smooth_path(rng, kind, rng.uniform(3, 8))
    x, y = _noisy(v, om, rng); r = _G["f"].steps(x, y)
    if r is None:
        return None
    Z = _G["f"].Z(r["E"]); st = segment_play(Z, r["piece"], _G["thr"])
    yd = float(sum(r["P"][b - 1] - r["P"][a] for a, b in zip(*fs5.pieces_of(r["piece"]))))
    return {"kind": kind, "cuts": int(len(cut_progress(st, r["P"], r["piece"]))), "yd": yd}


def w_known(seed):
    rng = np.random.default_rng(seed); v, om, joins, jumps = known_path(rng, _G["prm"])
    x, y = _noisy(v, om, rng); r = _G["f"].steps(x, y)
    if r is None:
        return None
    xc, yc = integrate(v, om)
    Z = _G["f"].Z(r["E"]); st = segment_play(Z, r["piece"], _G["thr"])
    found = cut_progress(st, r["P"], r["piece"])
    # true cut progress: nearest step to the join position (clean path)
    sx, sy = r["x"], r["y"]
    truth = np.array([r["P"][np.argmin((sx - xc[j]) ** 2 + (sy - yc[j]) ** 2)] for j in joins])
    return {"truth": truth.tolist(), "found": found.tolist(), "jumps": jumps}


# ================================================================ real plays
def real_units(cfg, per_player, seed=0):
    u = data.game_units(cfg)
    assert (u.split != "test").all()
    rng = np.random.default_rng(seed); keep = []
    for pid, g in u.groupby("nfl_id"):
        ids = np.sort(g.unit_id.to_numpy()); keep += list(ids[rng.permutation(len(ids))[:per_player]])
    return u[u.unit_id.isin(keep)].reset_index(drop=True)


def w_real(tr):
    r = _G["f"].steps(tr["x"], tr["y"])
    if r is None:
        return None
    reps = []
    if tr.get("_rep", 0):
        rng = np.random.default_rng(int(tr["id"]) + 77)
        for _ in range(tr["_rep"]):
            rr = _G["f"].steps(*add_tracking_noise(tr["x"], tr["y"], _G["nm"], _G["mult"], rng))
            reps.append(rr)
    return {"id": tr["id"], "g": tr["pos_group"], "nfl_id": tr["nfl_id"], "r": r, "reps": reps}


def stretch_params(results):
    """Start speed, acceleration, turn rate, turn-rate slope of real 2-yd stretches (local linear fits in time)."""
    V, A, W, B = [], [], [], []
    for res in results:
        r = res["r"]; a, b = fs5.pieces_of(r["piece"])
        for i, j in zip(a, b):
            for k in range(i, j - 4, 4):
                sl = slice(k, k + 5)
                t = np.arange(5, dtype=float); sp = r["speed"][sl]
                if len(sp) < 5:
                    continue
                psi = np.unwrap(np.arctan2(np.diff(r["y"][sl]), np.diff(r["x"][sl])))
                dt = 0.5 / max(sp.mean(), 0.5)
                V.append(sp[0]); A.append(np.polyfit(t, sp, 1)[0] / dt)
                if len(psi) >= 3:
                    om = np.diff(psi) / dt
                    W.append(om[0]); B.append(np.polyfit(np.arange(len(om)), om, 1)[0] / dt)
    q = lambda z, lo, hi: np.clip(np.array(z), np.quantile(z, lo), np.quantile(z, hi))
    return {"v": q(V, 0.01, 0.99), "a": q(A, 0.05, 0.95), "w": q(W, 0.01, 0.99), "b": q(B, 0.05, 0.95)}


# ================================================================ drivers
def feature_set(cfg):
    """S1: the set carried most often by Part 2's picked version (else the most-carried A-D set over all versions);
    ties to the higher mean held-out score."""
    od = out_dir(cfg, "reports", "winlen")
    C = pd.read_csv(od / "chosen.csv"); R = pd.read_csv(od / "errors.csv")
    rep = (od / "report.md").read_text()
    pick = next((v for v in R.version if f"**Pick: {v}**" in rep), None)
    c = C[C.carried] if pick is None else C[C.carried & (C.arm == pick)]
    g = c.groupby("set").agg(n=("fold", "size"), held=("held_score", "mean")).sort_values(["n", "held"],
                                                                                         ascending=False)
    return g.index[0].split(), pick, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["noise", "synth", "real"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--mult", type=float, default=1.0)
    a = ap.parse_args()
    cfg = load_config(); od0 = out_dir(cfg, "reports", "cuts")
    od = od0 if a.what == "noise" else od0 / f"noise_x{a.mult:g}"
    od.mkdir(parents=True, exist_ok=True)
    logf = open(od / "progress.log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    if a.what == "noise":
        units = real_units(cfg, 30, seed=1)
        trs = data.game_trajectories(units, cfg, pre_snap=True)
        assert not any(t["split"] == "test" for t in trs)
        tab, still_sigma, n_still = estimate_noise(trs)
        log("moving-frame differences (rounding-dominated, see LOG):\n" + tab.round(4).to_markdown(index=False))
        res = still_residuals(trs)
        p1, p2, sd, acf = fit_ar2(res)
        log(f"still spans >= 20 frames: {len(res) // 2}; detrended SD {sd:.4f} yd; acf lag 1-7 "
            f"{np.round(acf, 2).tolist()}; AR(2) phi = ({p1:.3f}, {p2:.3f})")
        z = {"phi1": p1, "phi2": p2, "sd": sd, "acf": acf, "still_spans": len(res) // 2,
             "still_sigma_white_9frame": still_sigma, "diff_table": tab.to_dict("records"), "plays": len(trs)}
        (od / "noise.json").write_text(json.dumps(z, indent=1))
        return

    cols, pick, setinfo = feature_set(cfg)
    cols = [c for c in cols if c != fs5.RAND]
    log(f"feature set (S1): {cols} (Part 2 pick: {pick})")
    nm = noise_model(cfg); mult = a.mult
    f = Feat(cfg, cols)
    # scale + stretch parameters from real development plays (same sample for synth and real)
    units = real_units(cfg, N_REAL_PER_PLAYER)
    trs = data.game_trajectories(units, cfg)
    assert not any(t["split"] == "test" for t in trs)
    log(f"real development plays: {len(trs)} from {units.nfl_id.nunique()} players")
    rng = np.random.default_rng(0)
    stab_ids = set(rng.choice([t["id"] for t in trs], min(N_STAB, len(trs)), replace=False).tolist())
    for t in trs:
        t["_rep"] = N_REP if (a.what == "real" and t["id"] in stab_ids) else 0
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(cfg, cols, None, None, nm, mult, None, None)) as pool:
        res = []
        for i, r in enumerate(pool.imap(w_real, trs if a.what == "real" else trs[::5], chunksize=8)):
            if r is not None:
                res.append(r)
            if (i + 1) % 2000 == 0:
                log(f"  featurised {i + 1} plays, {time.time() - t0:.0f}s")
    f.set_scale([r["r"]["E"] for r in res])
    prm = stretch_params(res[:3000])
    scale = od / "scale.npz"
    if a.what == "synth":
        np.savez(scale, mu=f.mu, sd=f.sd, **{k: v for k, v in prm.items()})
        with Pool(a.workers, initializer=_init, initargs=(cfg, cols, f.mu, f.sd, nm, mult, prm, None)) as pool:
            nl = [r for r in pool.imap(w_null, range(N_NULL), chunksize=16) if r is not None]
        nn = np.array([r["n"] for r in nl]); gg = np.array([r["gain"] for r in nl])
        thr, _, qt = fit_q95(nn, gg)
        np.save(od / "q95.npy", thr)
        log(f"null paths {len(nl)}; q95(n) at n = 5, 10, 20, 40, 80: {[round(thr[k], 2) for k in (5, 10, 20, 40, 80)]}")
        with Pool(a.workers, initializer=_init, initargs=(cfg, cols, f.mu, f.sd, nm, mult, prm, thr)) as pool:
            hold = [r for r in pool.imap(w_null, range(10**6, 10**6 + N_NULL_HOLD), chunksize=16) if r is not None]
            kinds = ["sigmoid_speed", "sine_turn", "quadratic_turn", "gentle_curve"]
            sm = [r for r in pool.imap(w_smooth, [(2 * 10**6 + i, kinds[i % 4]) for i in range(N_SMOOTH)], chunksize=16)
                  if r is not None]
            kn = [r for r in pool.imap(w_known, range(3 * 10**6, 3 * 10**6 + N_KNOWN), chunksize=16) if r is not None]
        write_synth(od, log, qt, thr, hold, sm, kn)
        return
    # ---- real
    thr = np.load(od / "q95.npy"); z = np.load(scale); f.mu, f.sd = z["mu"], z["sd"]
    rows, stab, store = [], [], {}
    for r in res:
        Z = f.Z(r["r"]["E"]); st = segment_play(Z, r["r"]["piece"], thr)
        a_, b_ = fs5.pieces_of(r["r"]["piece"])
        seglen = np.diff(np.r_[np.flatnonzero(st), len(st)])
        yd = float(sum(r["r"]["P"][j - 1] - r["r"]["P"][i] for i, j in zip(a_, b_)))
        cuts = cut_progress(st, r["r"]["P"], r["r"]["piece"])
        rows.append({"id": r["id"], "g": r["g"], "yd": yd, "cuts": len(cuts), "segments": int(st.sum()),
                     "min_len_segments": int((seglen == MINLEN).sum()), "steps": len(st)})
        store[r["id"]] = (r, st)
        if r["reps"]:
            rc = []
            for rr in r["reps"]:
                if rr is None:
                    rc.append(np.zeros(0)); continue
                s2 = segment_play(f.Z(rr["E"]), rr["piece"], thr); rc.append(cut_progress(s2, rr["P"], rr["piece"]))
            for c in cuts:
                stab.append({"id": r["id"], "g": r["g"], "pos": c,
                             "recur": float(np.mean([np.any(np.abs(x - c) <= TOL) for x in rc]))})
            stab.append({"id": r["id"], "g": r["g"], "pos": np.nan, "recur": np.nan,
                         "rep_cuts_per_10yd": float(np.mean([len(x) for x in rc]) / max(yd, 1e-9) * 10)})
    write_real(od, log, pd.DataFrame(rows), pd.DataFrame(stab), store, cols, nm, mult)


def write_synth(od, log, qt, thr, hold, sm, kn):
    H = pd.DataFrame(hold); S = pd.DataFrame(sm)
    TP = {0.5: 0, 1.0: 0}; FN = {0.5: 0, 1.0: 0}; FP = {0.5: 0, 1.0: 0}; jr = []
    for r in kn:
        tr, fo = np.array(r["truth"]), np.array(r["found"])
        for tol in TP:
            hit_t = np.array([np.any(np.abs(fo - t) <= tol) for t in tr]) if len(tr) else np.zeros(0, bool)
            hit_f = np.array([np.any(np.abs(tr - x) <= tol) for x in fo]) if len(fo) else np.zeros(0, bool)
            TP[tol] += hit_t.sum(); FN[tol] += (~hit_t).sum(); FP[tol] += (~hit_f).sum()
            if tol == 1.0:
                for h, j in zip(hit_t, r["jumps"]):
                    jr.append({**j, "hit": bool(h)})
    J = pd.DataFrame(jr)
    J["turn_jump"] = pd.cut(J.d_turn, [-0.01, 0.05, 0.5, 1.0, 2.0, 5.0])
    J["acc_jump"] = pd.cut(J.d_acc, [-0.01, 0.05, 1.0, 2.0, 4.0, 8.0])
    L = ["# Cutting tested against tracking noise: made-up paths", "",
         "## Null penalty q95(n) (95th percentile of the best-cut gain on no-cut null paths)", "",
         qt.round(3).to_markdown(index=False), "",
         f"Smoothed q95 at n = 5, 10, 20, 40, 80 steps: {[round(float(thr[k]), 2) for k in (5, 10, 20, 40, 80)]}",
         "", "## Held-out no-cut null paths (independent of the fit)", "",
         f"- paths with any cut: {(H.cuts > 0).mean():.3f} (expected about 0.05 for the first test; deeper tests "
         f"add a little)", f"- cuts per 10 yd: {10 * H.cuts.sum() / H.yd.sum():.3f}", "",
         "## Smooth paths with gradual (non-linear) changes and no true cuts", "",
         S.groupby("kind").apply(lambda g: pd.Series({"paths": len(g), "share_with_cuts": (g.cuts > 0).mean(),
                                                      "cuts_per_10yd": 10 * g.cuts.sum() / g.yd.sum()}),
                                 include_groups=False).round(3).to_markdown(), "",
         "## Made-up plays with known cuts", ""]
    for tol in TP:
        rec = TP[tol] / max(TP[tol] + FN[tol], 1); prec_hits = sum(
            np.sum([np.any(np.abs(np.array(r["truth"]) - x) <= tol) for x in r["found"]]) for r in kn)
        nf = sum(len(r["found"]) for r in kn)
        L.append(f"- within ±{tol} yd: recall {rec:.3f}, precision {prec_hits / max(nf, 1):.3f} "
                 f"({TP[tol] + FN[tol]} true cuts, {nf} found)")
    L += ["", "Recall (±1 yd) by size of the turn-rate jump (rad/s) and acceleration jump (yd/s²):", "",
          J.pivot_table(index="turn_jump", columns="acc_jump", values="hit", aggfunc="mean", observed=False)
          .round(2).to_markdown(), "", "Recall (±1 yd) by kind of change at the join:", "",
          J.groupby("kind").hit.agg(["count", "mean"]).round(3).to_markdown(), ""]
    (od / "synth.md").write_text("\n".join(L) + "\n"); log("\n".join(L))


def write_real(od, log, R, S, store, cols, nm, mult):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rate = R.groupby("g").apply(lambda g: pd.Series({"plays": len(g), "yd": g.yd.sum(),
                                                     "cuts_per_10yd": 10 * g.cuts.sum() / g.yd.sum(),
                                                     "share_min_len": g.min_len_segments.sum() / g.segments.sum(),
                                                     "mean_seg_yd": g.yd.sum() / g.segments.sum()}),
                                include_groups=False)
    tot = {"plays": len(R), "cuts_per_10yd": 10 * R.cuts.sum() / R.yd.sum(),
           "share_min_len": R.min_len_segments.sum() / R.segments.sum(), "mean_seg_yd": R.yd.sum() / R.segments.sum()}
    cs = S[S.pos.notna()]
    rec = cs.recur.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    rep_rate = S.rep_cuts_per_10yd.dropna()
    stab_ids = set(S.id)
    orig_rate = 10 * R[R.id.isin(stab_ids)].cuts.sum() / R[R.id.isin(stab_ids)].yd.sum()
    L = ["# Cutting real development plays (noise-tested cuts; no preset rate)", "",
         f"Features: {cols}. Noise: AR(2) fitted to still-span wander, phi = ({nm['phi1']:.3f}, {nm['phi2']:.3f}), "
         f"SD {nm['sd']:.4f} yd x {mult:g}, positions rounded to 0.01 yd.", "",
         f"## Cuts per 10 yd: **{tot['cuts_per_10yd']:.2f}** over {tot['plays']} plays; share of segments at the "
         f"minimum length (2 steps = 1 yd): **{tot['share_min_len']:.3f}**; mean segment {tot['mean_seg_yd']:.2f} yd",
         "", rate.round(3).to_markdown(), "",
         f"## How often cuts come back when noise is re-added ({len(stab_ids)} plays x {N_REP} replicates; a cut "
         f"comes back if a replicate has a cut within ±{TOL} yd)", "",
         rec.round(3).to_frame("recurrence").to_markdown(), "",
         f"- share of cuts recurring in ≥ 80% of replicates: {(cs.recur >= 0.8).mean():.3f}; ≥ 50%: "
         f"{(cs.recur >= 0.5).mean():.3f}; < 20%: {(cs.recur < 0.2).mean():.3f}",
         f"- cuts per 10 yd on these plays: original {orig_rate:.2f}, re-noised replicates {rep_rate.mean():.2f} "
         f"(re-noising adds noise on top of the recorded noise)", "",
         "Recurrence by group:", "", cs.groupby("g").recur.agg(["count", "mean", "median"]).round(3).to_markdown(),
         "", "## 20 random plays with their cuts: plays.png", ""]
    rng = np.random.default_rng(42); ids = rng.choice(R.id.to_numpy(), 20, replace=False)
    fig, axs = plt.subplots(4, 5, figsize=(22, 18))
    for ax, i in zip(axs.ravel(), ids):
        r, st = store[i]; rr = r["r"]
        seg = np.cumsum(st) - 1
        for k in np.unique(seg):
            m = seg == k
            ax.plot(rr["x"][m], rr["y"][m], "-", lw=2.2, color=["#1f6fb4", "#e07b39"][k % 2])
        a_, _ = fs5.pieces_of(rr["piece"])
        ck = np.setdiff1d(np.flatnonzero(st), a_)
        ax.plot(rr["x"][ck], rr["y"][ck], "o", ms=7, mfc="white", mec="k", zorder=5)
        ax.plot(rr["x"][0], rr["y"][0], "k^", ms=8)
        yd = float(R.loc[R.id == i, "yd"].iloc[0])
        ax.set_title(f"{r['g']} play {i}: {len(ck)} cuts / {yd:.0f} yd", fontsize=10)
        ax.set_aspect("equal", "datalim"); ax.tick_params(labelsize=7)
    fig.suptitle("Random development plays: segments alternate blue / orange, cuts = white circles, start = triangle",
                 fontsize=13)
    fig.tight_layout(); fig.savefig(od / "plays.png", dpi=80); plt.close(fig)
    R.to_csv(od / "real_plays.csv", index=False); S.to_csv(od / "real_recurrence.csv", index=False)
    (od / "real.md").write_text("\n".join(L) + "\n"); log("\n".join(L))


if __name__ == "__main__":
    main()
