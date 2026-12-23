"""Fixed-length movement rows (fixed-length types v1.0; settings and interpretations in LOG.md, 2026-12-22).

Building only. The tables, the analysis and the report are made by p1/fixedlen_an.py.

K = what he did, J = the 4 / 8 / 12 / 16 frames that led into it. Two versions of K:
  frames : 4 frame-to-frame moves, windows 0-4, 4-8, ... from the snap.
  dist   : 4 steps of 0.5 yd of progress, restarting after each still span.
Time is measured in frames from the snap (drills: from the first moving frame) and called u. Move i = frame i -> i + 1.
Every post-snap move is in exactly one K, one Still row or the leftovers.

Mirroring a path negates the columns in `signed(cols)` and changes nothing else.
"""
from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from . import cutnoise
from .features import FLOOR_V, wrap
from .preprocess import DEFAULTS, prep, prep_params, smooth, to_progress

M = 4                                   # moves (or steps) per K
JS = (4, 8, 12, 16)
JMAX = max(JS)
DP_FLOOR, PATH_FLOOR = 0.05, 0.75       # yd
J_ANGLE_FLOOR, J_VMAX_FLOOR = 1.15, 1.2  # yd, yd/s
BIG_TURN = np.deg2rad(50.0)             # per frame
MOSTLY_FILLED = 2                       # filled frames in a K (user 2026-12-22; was filled moves)
V_BIN, V_BIN_MIN = 0.5, 50              # yd/s, frames per bin
EPS = 1e-6

TURN = [f"turn{i}" for i in range(1, M + 1)]
DSPD = [f"dspd{i}" for i in range(1, M + 1)]
EFFORT = ["eff_cos", "eff_sin"]
SHAPE = ["shp_net", "shp_total", "shp_dev", "shp_drift"]
FACING = ["fac_cos", "fac_sin", "fac_lead"]
K_COLS = TURN + DSPD + EFFORT + SHAPE + FACING
KX, KY = [f"kx{i}" for i in range(M + 1)], [f"ky{i}" for i in range(M + 1)]   # K's points, start = 0, heading = +x
EFF_SPEEDS = (0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)              # yd/s, threshold grid
JT = [f"jt{i:02d}" for i in range(1, JMAX + 1)]     # 1 = the move just before K, counting backward
JV = [f"jv{i:02d}" for i in range(1, JMAX + 1)]
J_SUM = ["spread", "brake", "drive", "straight", "net", "angcos", "angsin", "head"]
_SIGNED = set(TURN) | {"eff_sin", "shp_net", "fac_sin", "fac_lead", "net_turn"} | set(JT) | set(KY) \
    | {f"j{n}_{c}" for n in JS for c in ("net", "angsin")}


def signed(cols):
    return np.array([c in _SIGNED for c in cols])


@dataclass
class Ctx:
    """Constants fitted on the sample. eff: version -> rows of (speed, |net turn|, |net dlogv|) noise
    thresholds, interpolated at the K's average speed."""
    eff: dict = field(default_factory=lambda: {v: np.zeros((1, 3)) for v in ("frames", "dist")})
    acc95: np.ndarray = None            # 95th percentile of total acceleration per V_BIN speed bin


# ================================================================ one trajectory -> frames
@dataclass
class Track:
    f: pd.DataFrame        # prep().frames, all kept frames
    s0: int                # row of the snap (drills: 0)
    n: int                 # last post-snap frame number (= number of post-snap moves)
    filled: np.ndarray     # per frame
    mv_filled: np.ndarray  # per move, over all kept frames
    mv_big: np.ndarray
    turn: np.ndarray
    dlv: np.ndarray
    ds: np.ndarray
    dp: np.ndarray
    acc: np.ndarray        # per frame, total acceleration
    power: np.ndarray
    jerk: np.ndarray       # per move
    p: dict


def track(tr, p=None):
    """Smooth and prepare one trajectory with its pre-snap frames. None if under 1 post-snap move."""
    p = dict(DEFAULTS, **(p or {}))
    game = tr["kind"] == "game"
    if game:
        assert "k" in tr, "game trajectories need the frame number k"
    fr = prep(tr["x"], tr["y"], start="first" if game else "move", p=p, o=tr.get("o")).frames
    if not len(fr):
        return None
    i0 = len(tr["x"]) - len(fr)
    s0 = int(np.flatnonzero(np.asarray(tr["k"]) == 0)[0]) if game else 0
    n = len(fr) - 1 - s0
    if n < 1:
        return None
    fr = fr.copy()
    fr["psi"] = np.nan_to_num(fr.psi.to_numpy())             # never moving: no direction, no turn
    _, _, vx, vy, ax, ay = (np.asarray(a)[i0:] for a in smooth(tr["x"], tr["y"], p=p))
    mv = fr.moving.to_numpy(); idx = np.flatnonzero(mv)
    i = np.arange(len(fr))
    filled = ~mv & (i > idx[0]) & (i < idx[-1]) if len(idx) else np.zeros(len(fr), bool)
    turn = np.diff(fr.psi.to_numpy())
    ds = np.hypot(np.diff(fr.x), np.diff(fr.y))
    return Track(f=fr, s0=s0, n=n, filled=filled, mv_filled=filled[:-1] | filled[1:], mv_big=np.abs(turn) > BIG_TURN,
                 turn=turn, dlv=np.diff(np.log(np.maximum(fr.speed.to_numpy(), FLOOR_V))), ds=ds,
                 dp=np.sqrt(ds ** 2 + (p["L"] * turn) ** 2), acc=np.hypot(ax, ay), power=vx * ax + vy * ay,
                 jerk=np.hypot(np.diff(ax), np.diff(ay)) / p["dt"], p=p)


# ================================================================ cutting into Ks
def _pts_frames(T, a):
    f = T.f.iloc[T.s0 + a: T.s0 + a + M + 1]
    q = {c: f[c].to_numpy(float) for c in ("x", "y", "speed", "psi")}
    if "o" in f:
        q["o"] = f.o.to_numpy(float)
    q["u"] = np.arange(a, a + M + 1, dtype=float)
    q["dp"] = np.maximum(T.dp[T.s0 + a: T.s0 + a + M], DP_FLOOR)
    return q


def cut_frames(T, shift=0):
    """-> rows [(kind, u0, u1, points or None, n still frames)], leftovers [(u0, u1, 'start' | 'stop' | 'end')].
    shift: start the windows this many moves (dist: steps, in every moving piece) later; the skipped part is 'start'."""
    still = T.f.still.to_numpy()[T.s0:]
    rows, a = [], shift
    while a + M <= T.n:
        ns = int(still[a + 1: a + M + 1].sum())
        rows.append(("still", a, a + M, None, ns) if ns == M else ("K", a, a + M, _pts_frames(T, a), ns))
        a += M
    left = [(0, min(shift, T.n), "start")] if shift else []
    return rows, left + ([(a, T.n, "end")] if a < T.n else [])


def cut_dist(T, shift=0):
    still = T.f.still.to_numpy()[T.s0:]
    touch = still[:-1] | still[1:]                           # moves that touch a still span
    e = np.flatnonzero(np.r_[True, touch[1:] != touch[:-1], True])
    rows, left = [], []
    for a, b in zip(e[:-1], e[1:]):                          # moves a .. b - 1 = frames a .. b
        a, b = int(a), int(b)
        if touch[a]:
            # one row per still span: spans one moving frame apart touch each other, so split them there
            cut = [a] + [i for i in range(a + 1, b) if not still[i]] + [b]
            rows += [("still", c, d, None, int(still[c: d + 1].sum())) for c, d in zip(cut[:-1], cut[1:])]
            continue
        st = to_progress(T.f.iloc[T.s0 + a: T.s0 + b + 1], 0, T.p)
        nk = max(len(st) - 1 - shift, 0) // M
        if nk:
            c = {k: st[k].to_numpy(float) for k in ("x", "y", "speed", "psi", "o", "t") if k in st}
            c["u"] = a + (c.pop("t") - T.f.t.iloc[T.s0 + a]) / T.p["dt"]
            c = {k: z[shift:] for k, z in c.items()}
            if shift:
                left.append((float(a), float(c["u"][0]), "start"))
        end = float(a)
        for k in range(nk):
            q = {n: v[k * M: k * M + M + 1] for n, v in c.items()}
            q["dp"] = np.full(M, T.p["step_yd"])
            rows.append(("K", float(q["u"][0]), float(q["u"][-1]), q, 0)); end = float(q["u"][-1])
        if b - end > EPS:
            left.append((end, float(b), "end" if b == T.n else "stop"))
    return rows, left


# ================================================================ features
def k_core(q, eff, n_filled):
    """K columns from its M + 1 points. eff: Ctx.eff of the version; n_filled: filled frames in K."""
    turn = np.diff(q["psi"]); dlv = np.diff(np.log(np.maximum(q["speed"], FLOOR_V)))
    x, y, dp = q["x"], q["y"], q["dp"]
    ds = np.hypot(np.diff(x), np.diff(y)); path = ds.sum(); prog = dp.sum()
    net, dl = turn.sum(), dlv.sum()
    r = dict(zip(TURN, turn / dp)); r.update(zip(DSPD, dlv / dp))
    el = (q["u"][-1] - q["u"][0]) * DEFAULTS["dt"]; va = path / el
    small = abs(net) <= np.interp(va, eff[:, 0], eff[:, 1]) and abs(dl) <= np.interp(va, eff[:, 0], eff[:, 2])
    r["eff_small"] = bool(small)
    ang = np.arctan2(net, dl)
    r["eff_cos"], r["eff_sin"] = (0.0, 0.0) if small or n_filled >= MOSTLY_FILLED else (np.cos(ang), np.sin(ang))
    cx, cy = x[-1] - x[0], y[-1] - y[0]; cl = np.hypot(cx, cy)
    dev = np.max(np.abs((x - x[0]) * cy - (y - y[0]) * cx)) / cl if cl >= 0.1 else \
        np.max(np.hypot(x - (x[0] + x[-1]) / 2, y - (y[0] + y[-1]) / 2))
    drift = np.hypot(cx - q["speed"][0] * np.cos(q["psi"][0]) * el, cy - q["speed"][0] * np.sin(q["psi"][0]) * el)
    pf = max(path, PATH_FLOOR)
    r.update(shp_net=net / prog, shp_total=np.abs(turn).sum() / prog, shp_dev=dev / pf, shp_drift=drift / pf)
    if "o" in q:
        d = q["o"] - q["psi"]
        fa = np.arctan2(np.sin(d).mean(), np.cos(d).mean())
        r.update(fac_cos=np.cos(fa), fac_sin=np.sin(fa), fac_lead=((q["o"][-1] - q["o"][0]) - net) / prog)
    else:
        r.update(fac_cos=np.nan, fac_sin=np.nan, fac_lead=np.nan)
    r.update(net_turn=net, total_turn=np.abs(turn).sum(), net_dlogv=dl, path=path, path_floored=path < PATH_FLOOR)
    return r


def filled_frames(T, u0, u1):
    """Number of filled frames from u0 to u1, ends included."""
    return int(T.filled[T.s0 + int(np.ceil(u0 - EPS)): T.s0 + int(np.floor(u1 + EPS)) + 1].sum())


def local_points(q):
    """K's points with its start at 0 and its entering heading along +x (for drawing)."""
    x, y = q["x"] - q["x"][0], q["y"] - q["y"][0]; c, s = np.cos(q["psi"][0]), np.sin(q["psi"][0])
    return x * c + y * s, -x * s + y * c


def _span(u0, u1):
    """Move numbers overlapped by [u0, u1]."""
    return np.arange(int(np.floor(u0 + EPS)), int(np.ceil(u1 - EPS)))


def _time_avg(v, s0, u0, u1):
    """Time average and peak of a per-frame series (linear between frames) over [u0, u1]."""
    inner = np.arange(int(np.floor(u0)) + 1, int(np.ceil(u1)))
    u = np.r_[u0, inner, u1]
    w = np.interp(u, np.arange(len(v)) - s0, v)
    return float(np.sum((w[1:] + w[:-1]) / 2 * np.diff(u)) / (u1 - u0)), float(w.max())


def possible(speed, acc95):
    b = np.minimum((np.asarray(speed) / V_BIN).astype(int), len(acc95) - 1)
    return acc95[b]


def beside(T, u0, u1, path, q, share):
    v0, v1 = q["speed"][0], q["speed"][-1]
    sec = (u1 - u0) * T.p["dt"]
    acc, pk = _time_avg(T.acc, T.s0, u0, u1)
    r = {"speed_avg": path / sec, "speed_in": v0, "speed_out": v1,
         "speed_ratio": max(v1, FLOOR_V) / max(v0, FLOOR_V), "sec": sec, "acc_avg": acc, "acc_peak": pk,
         "power_avg": _time_avg(T.power, T.s0, u0, u1)[0], "jerk_peak": float(T.jerk[T.s0 + _span(u0, u1)].max())}
    r["share_avg"], r["share_peak"] = (np.nan, np.nan) if share is None else _time_avg(share, T.s0, u0, u1)
    fi = np.arange(int(np.floor(u0 + EPS)), int(np.floor(u1 + EPS)) + 1)
    r["acc_flag"] = bool(T.f.acc_flag.to_numpy()[T.s0 + fi].any())
    return r


def j_feats(T, u0, v_in):
    """J ends at the last frame at or before u0. Missing moves (before the first saved frame) are NaN."""
    e = T.s0 + int(np.floor(u0 + EPS))                       # row of J's last frame
    r = {}
    jt = np.full(JMAX, np.nan); jv = np.full(JMAX, np.nan)
    m = min(JMAX, e)
    mv = e - 1 - np.arange(m)                                # most recent first
    d = np.maximum(T.dp[mv], DP_FLOOR)
    jt[:m] = T.turn[mv] / d; jv[:m] = T.dlv[mv] / d
    r.update(zip(JT, jt)); r.update(zip(JV, jv))
    X, Y = T.f.x.to_numpy(), T.f.y.to_numpy(); psi, spd = T.f.psi.to_numpy(), T.f.speed.to_numpy()
    for n in JS:
        h = min(n, e); a = e - h
        c = dict.fromkeys(J_SUM, np.nan)
        if h:
            dl = T.dlv[a:e]; path = T.ds[a:e].sum()
            dx, dy = X[e] - X[a], Y[e] - Y[a]; disp = np.hypot(dx, dy)
            c.update(spread=dl.std(), brake=np.minimum(dl, 0).sum(), drive=np.maximum(dl, 0).sum(),
                     net=psi[e] - psi[a], head=v_in / max(spd[a:e + 1].max(), J_VMAX_FLOOR))
            if path >= PATH_FLOOR:
                c["straight"] = disp / path
            if disp >= J_ANGLE_FLOOR:
                g = wrap(np.arctan2(dy, dx) - psi[e]); c.update(angcos=np.cos(g), angsin=np.sin(g))
        r.update({f"j{n}_{k}": v for k, v in c.items()})
        r[f"j{n}_presnap"] = int(np.sum(np.arange(a, e) < T.s0))
        r[f"j{n}_missing"] = n - h
        r[f"j{n}_filled"] = int(T.mv_filled[a:e].sum())
    return r


# ================================================================ build
def meta_of(tr, T):
    v0 = float(T.f.speed.iloc[T.s0])
    return {"kind": tr["kind"], "id": tr["id"], "nfl_id": tr["nfl_id"], "pos_group": tr["pos_group"],
            "fold": tr["split"], "route": tr.get("route_ran"), "drill": tr.get("drill_name"),
            "speed_snap": v0, "moving_at_snap": v0 >= T.p["v_move"]}


def build(tr, version, ctx=None, p=None, T=None):
    """-> rows (list of dicts), leftovers [(u0, u1)]. Rows are in time order; Still rows have no K or J columns."""
    ctx = ctx or Ctx()
    T = T or track(tr, p)
    if T is None:
        return [], []
    cuts, left = (cut_frames if version == "frames" else cut_dist)(T)
    A = np.r_[0.0, np.cumsum(np.abs(T.turn[T.s0:]))]; at = lambda u: float(np.interp(u, np.arange(len(A)), A))
    share = None if ctx.acc95 is None else T.acc / possible(T.f.speed.to_numpy(), ctx.acc95)
    meta = meta_of(tr, T); out = []; kn = 0; psi = T.f.psi.to_numpy()
    for i, (kind, u0, u1, q, ns) in enumerate(cuts):
        r = {**meta, "row": i, "still": kind == "still", "k_num": -1, "u0": float(u0), "u1": float(u1),
             "since_snap": u0 * T.p["dt"], "still_frames": ns, "abs_turn": at(u1) - at(u0)}
        if kind == "still":
            r.update(mostly_filled=False, old_filled=False, eff_small=False, path_floored=False, acc_flag=False)      # keep the columns yes / no
            r["sec"] = (u1 - u0) * T.p["dt"]; r["net_turn"] = float(psi[T.s0 + int(u1)] - psi[T.s0 + int(u0)])
            out.append(r); continue
        r["k_num"] = kn; kn += 1
        per = [T.s0 + _span(a, b) for a, b in zip(q["u"][:-1], q["u"][1:])]   # frame moves under each move / step
        r["n_filled"] = int(sum(T.mv_filled[m].any() for m in per))
        r["n_big"] = int(sum(T.mv_big[m].any() for m in per))
        r["n_filled_frames"] = filled_frames(T, u0, u1)
        r["mostly_filled"] = r["n_filled_frames"] >= MOSTLY_FILLED      # left out of scaling, PCA and matching
        r["old_filled"] = r["n_filled"] >= 2                            # the rule before 2026-12-22, for the report
        r["u_mid"] = float(q["u"][M // 2])
        kx, ky = local_points(q); r.update(zip(KX, kx)); r.update(zip(KY, ky))
        c = k_core(q, ctx.eff[version], r["n_filled_frames"])
        r.update(c); r.update(beside(T, u0, u1, c["path"], q, share)); r.update(j_feats(T, u0, q["speed"][0]))
        out.append(r)
    return out, [(a, b, why, at(b) - at(a)) for a, b, why in left]


def k_only(T, version, ctx, shift=0):
    """Only the K columns, for replays and shifted windows: (n, K_COLS), midpoints u, left-out flags."""
    F, u, bad = [], [], []
    for kind, u0, u1, q, _ in (cut_frames if version == "frames" else cut_dist)(T, shift)[0]:
        if kind == "K":
            nf = filled_frames(T, u0, u1); c = k_core(q, ctx.eff[version], nf)
            F.append([c[k] for k in K_COLS]); u.append(q["u"][M // 2]); bad.append(nf >= MOSTLY_FILLED)
    return np.array(F, float).reshape(-1, len(K_COLS)), np.array(u, float), np.array(bad, bool)


def warp(tr, factor):
    """preprocess.time_warp (cubic through the raw positions, `factor` x the duration) with the new frames lined up so
    that the snap stays on a frame."""
    k = np.asarray(tr["k"]); j = np.arange(int(np.ceil(k[0] * factor - EPS)), int(np.floor(k[-1] * factor + EPS)) + 1)
    w = dict(tr, x=CubicSpline(k, tr["x"])(j / factor), y=CubicSpline(k, tr["y"])(j / factor), k=j)
    if "o" in tr:
        w["o"] = np.rad2deg(np.interp(j / factor, k, np.unwrap(np.deg2rad(tr["o"]))))
    return w


# ================================================================ constants fitted on the sample
def acc_table(speed, acc):
    """95th percentile of total acceleration per speed bin; thin bins take the nearest usable bin."""
    b = (speed / V_BIN).astype(int); n = b.max() + 1
    cnt = np.bincount(b, minlength=n)
    ok = np.flatnonzero(cnt >= V_BIN_MIN)
    assert len(ok), "no speed bin has enough frames"
    q = {i: np.quantile(acc[b == i], 0.95) for i in ok}
    return np.array([q[ok[np.argmin(np.abs(ok - i))]] for i in range(n)]), cnt


def _eff_one(a):
    """95th percentile of |net turn| and |net dlogv| per K on straight runs at speed v with 1x tracking noise."""
    v, nm, p, n_runs, n_frames, seed = a
    rng = np.random.default_rng(seed); t = np.arange(n_frames) * DEFAULTS["dt"]
    acc = {"frames": [], "dist": []}
    for i in range(n_runs):
        h = rng.uniform(0, 2 * np.pi)
        x, y = cutnoise.add_tracking_noise(v * t * np.cos(h), v * t * np.sin(h), nm, 1.0, rng)
        T = track({"kind": "game", "id": i, "nfl_id": 0, "pos_group": "", "split": "", "x": x, "y": y,
                   "k": np.arange(n_frames)}, p)
        for ver, cut in (("frames", cut_frames), ("dist", cut_dist)):
            for kind, _, _, q, _ in cut(T)[0]:
                if kind == "K":
                    lv = np.log(np.maximum(q["speed"], FLOOR_V))
                    acc[ver].append((abs(q["psi"][-1] - q["psi"][0]), abs(lv[-1] - lv[0])))
    return {k: np.r_[v, np.quantile(np.array(z), 0.95, axis=0)] for k, z in acc.items()}


def effort_thresholds(nm, p=None, speeds=EFF_SPEEDS, n_runs=1000, n_frames=60, seed=0, pool=None):
    """-> {version: rows of (speed, |net turn|, |net dlogv|)}"""
    args = [(float(v), nm, p, n_runs, n_frames, seed + i) for i, v in enumerate(speeds)]
    res = list((pool.imap if pool else map)(_eff_one, args))
    return {k: np.array([r[k] for r in res]) for k in ("frames", "dist")}


# ================================================================ workers
_G = {}


def _init(ctx, p):
    _G.update(ctx=ctx, p=p)


def w_frames(tr):
    T = track(tr, _G["p"])
    return None if T is None else np.c_[T.f.speed.to_numpy()[T.s0:], T.acc[T.s0:]]


def assert_dev(trs):
    assert not any(t["split"] == "test" for t in trs), "test player loaded"


def fit_ctx(trs, cfg, workers):
    p = prep_params(cfg)
    with Pool(workers, initializer=_init, initargs=(None, p)) as pool:
        A = np.concatenate([a for a in pool.imap(w_frames, trs, chunksize=16) if a is not None])
        eff = effort_thresholds(cutnoise.noise_model(cfg), p, pool=pool)
    acc95, cnt = acc_table(A[:, 0], A[:, 1])
    return Ctx(eff=eff, acc95=acc95), cnt
