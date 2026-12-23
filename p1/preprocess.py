"""Spec §4: raw 10 Hz x / y -> equal-progress steps with clock time. Games and drills use the same code path.

One trajectory in, one `Prepped` out:
  frames: per tracked frame t, x, y (smoothed), speed, psi (travel direction, rad, unwrapped, masked + interpolated at
          low speed), moving / still flags, acceleration flag.
  steps:  per progress step (step_yd of progress), within moving pieces only: piece, j, p, t (clock), x, y, speed, psi,
          dpsi (turn over the step, rad), dp, w (real frames per step, capped at 1), acc_flag.
  still:  reserved Still spans (t_start, t_end) that split the trajectory into pieces.

Angles: psi = atan2(vy, vx) in field x / y (counter-clockwise positive), so a positive turn is a left turn.
Progress: dp = sqrt(ds^2 + (L dpsi)^2) (§4.6), ds = distance along the smoothed path.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, make_smoothing_spline
from scipy.signal import savgol_filter

DEFAULTS = dict(dt=0.1, smoothing="S1", sg_window=5, sg_order=2, spline_lam=None,
                v_move=0.5, still_min_frames=5, acc_flag=12.0, L=1.0, step_yd=0.5)


def prep_params(cfg):
    """Preprocessing settings from config.yaml `preprocess` (keys DEFAULTS knows)."""
    return {k: v for k, v in (cfg.get("preprocess") or {}).items() if k in DEFAULTS}


@dataclass
class Prepped:
    frames: pd.DataFrame
    steps: pd.DataFrame
    still: list


# ---------------------------------------------------------------- smoothing (§4.3)
def smooth(x, y, s_vendor=None, dir_vendor=None, p=DEFAULTS):
    """Returns xs, ys, vx, vy, ax, ay at the frame times for option R1 / R2 (raw positions) / S1 / S2 (smoothed
    positions) / S0 (vendor s and dir; reference only, it ignores x / y changes so it cannot be tempo- or noise-tested)."""
    x = np.asarray(x, float); y = np.asarray(y, float); n = len(x); dt = p["dt"]
    t = np.arange(n) * dt
    m = p["smoothing"]
    if m == "S0":
        # vendor speed / direction (degrees clockwise from +y), raw positions
        h = np.deg2rad(np.asarray(dir_vendor, float))
        s = np.asarray(s_vendor, float)
        vx, vy = s * np.sin(h), s * np.cos(h)
        ax, ay = np.gradient(vx, dt), np.gradient(vy, dt)
        return x, y, vx, vy, ax, ay
    if m == "R1":
        # raw positions, central differences (one-sided at the ends)
        vx, vy = np.gradient(x, dt), np.gradient(y, dt)
        return x, y, vx, vy, np.gradient(vx, dt), np.gradient(vy, dt)
    if m == "R2":
        # raw positions, derivatives of the interpolating (not-a-knot) cubic spline
        if n < 4:
            vx, vy = np.gradient(x, dt), np.gradient(y, dt)
            return x, y, vx, vy, np.gradient(vx, dt), np.gradient(vy, dt)
        cx, cy = CubicSpline(t, x), CubicSpline(t, y)
        return x, y, cx(t, 1), cy(t, 1), cx(t, 2), cy(t, 2)
    if m == "S1":
        w = min(p["sg_window"], n if n % 2 else n - 1)
        if w <= p["sg_order"]:
            vx, vy = np.gradient(x, dt), np.gradient(y, dt)
            return x, y, vx, vy, np.gradient(vx, dt), np.gradient(vy, dt)
        f = lambda v, d: savgol_filter(v, w, p["sg_order"], deriv=d, delta=dt, mode="interp")
        return f(x, 0), f(y, 0), f(x, 1), f(y, 1), f(x, 2), f(y, 2)
    if m == "S2":
        sx = make_smoothing_spline(t, x, lam=p["spline_lam"])
        sy = make_smoothing_spline(t, y, lam=p["spline_lam"])
        return sx(t), sy(t), sx(t, 1), sy(t, 1), sx(t, 2), sy(t, 2)
    raise ValueError(m)


# ---------------------------------------------------------------- direction at low speed (§4.5)
def masked_direction(vx, vy, moving):
    """Travel direction (rad, unwrapped). Frames with speed below the mask are filled by linear interpolation of the
    unwrapped angle between valid neighbours (= shorter arc); ends are held. No cap on the rate of change."""
    psi = np.arctan2(vy, vx)
    ok = np.flatnonzero(moving)
    out = np.full(len(psi), np.nan)
    if len(ok) == 0:
        return out
    u = np.unwrap(psi[ok])
    out[:] = np.interp(np.arange(len(psi)), ok, u)
    return out


def still_spans(speed, p=DEFAULTS):
    """Runs of speed < v_move lasting >= still_min_frames frames: [(i0, i1)] inclusive frame indices."""
    low = np.asarray(speed) < p["v_move"]
    spans, i, n = [], 0, len(low)
    while i < n:
        if low[i]:
            j = i
            while j + 1 < n and low[j + 1]:
                j += 1
            if j - i + 1 >= p["still_min_frames"]:
                spans.append((i, j))
            i = j + 1
        else:
            i += 1
    return spans


# ---------------------------------------------------------------- one trajectory
def prep(x, y, s_vendor=None, dir_vendor=None, start="first", p=None, o=None):
    """start: 'first' = keep from frame 0 (games: caller passes snap..end); 'move' = drills, start at the first frame
    with speed > v_move (§4.4). o: vendor orientation (deg clockwise from +y, games only); carried to frames / steps
    as `o` in the same convention as psi (rad, counter-clockwise from +x, unwrapped). Never used for type input here."""
    p = dict(DEFAULTS, **(p or {}))
    dt = p["dt"]
    x = np.asarray(x, float); y = np.asarray(y, float)
    xs, ys, vx, vy, ax, ay = smooth(x, y, s_vendor, dir_vendor, p)
    speed = np.hypot(vx, vy)
    i0 = 0
    if start == "move":
        mv = np.flatnonzero(speed > p["v_move"])
        i0 = int(mv[0]) if len(mv) else len(speed)
    sl = slice(i0, None)
    xs, ys, vx, vy, ax, ay, speed = (a[sl] for a in (xs, ys, vx, vy, ax, ay, speed))
    om = None if o is None else np.unwrap(np.deg2rad(90.0 - np.asarray(o, float)))[sl]
    n = len(xs)
    t = (np.arange(n) + i0) * dt
    if n < 2:
        return Prepped(pd.DataFrame(), _empty_steps(), [])
    moving = speed >= p["v_move"]
    psi = masked_direction(vx, vy, moving)
    acc = np.hypot(ax, ay)
    still = still_spans(speed, p)
    is_still = np.zeros(n, bool)
    for a, b in still:
        is_still[a:b + 1] = True
    frames = pd.DataFrame({"t": t, "x": xs, "y": ys, "speed": speed, "psi": psi, "moving": moving,
                           "still": is_still, "acc_flag": acc > p["acc_flag"]})
    if om is not None:
        frames["o"] = om
    # pieces: maximal runs of non-still frames, >= 2 frames
    pieces, i = [], 0
    while i < n:
        if is_still[i]:
            i += 1; continue
        j = i
        while j + 1 < n and not is_still[j + 1]:
            j += 1
        if j > i:
            pieces.append((i, j))
        i = j + 1
    steps = [to_progress(frames.iloc[a:b + 1], k, p) for k, (a, b) in enumerate(pieces)]
    steps = pd.concat([s for s in steps if len(s)], ignore_index=True) if any(len(s) for s in steps) else _empty_steps()
    return Prepped(frames, steps, [(t[a], t[b]) for a, b in still])


def _empty_steps():
    return pd.DataFrame(columns=["piece", "j", "p", "t", "x", "y", "speed", "psi", "dpsi", "dp", "w", "acc_flag"])


# ---------------------------------------------------------------- progress (§4.6, §4.7)
def to_progress(f, piece, p=DEFAULTS):
    """Resample one moving piece onto a uniform progress grid. Positions and direction are evaluated on a continuous
    curve (cubic through the smoothed frames; psi linear), so step points fall between frames."""
    t = f.t.to_numpy(); x = f.x.to_numpy(); y = f.y.to_numpy()
    psi = np.nan_to_num(f.psi.to_numpy()); spd = f.speed.to_numpy()
    ds = np.hypot(np.diff(x), np.diff(y))
    dpsi = np.diff(psi)
    dp = np.sqrt(ds ** 2 + (p["L"] * dpsi) ** 2)
    P = np.r_[0.0, np.cumsum(dp)]
    if P[-1] < p["step_yd"]:
        return _empty_steps()
    P = P + np.arange(len(P)) * 1e-9                     # strictly increasing for the inverse
    grid = np.arange(0.0, P[-1] + 1e-12, p["step_yd"])
    ts = np.interp(grid, P, t)
    cx, cy = CubicSpline(t, x), CubicSpline(t, y)
    out = pd.DataFrame({"piece": piece, "j": np.arange(len(grid)), "p": grid, "t": ts, "x": cx(ts), "y": cy(ts),
                        "speed": np.interp(ts, t, spd), "psi": np.interp(ts, t, psi)})
    out["dpsi"] = np.r_[np.diff(out.psi.to_numpy()), np.nan]
    out["dp"] = p["step_yd"]
    dur = np.r_[np.diff(ts), np.nan]
    out["w"] = np.minimum(dur / p["dt"], 1.0)              # real frames per step, capped at 1
    if "o" in f:
        out["o"] = np.interp(ts, t, f.o.to_numpy())
    af = f.acc_flag.to_numpy()
    fi = np.clip(np.searchsorted(t, ts, side="right") - 1, 0, len(t) - 1)
    out["acc_flag"] = af[fi]
    return out


# ---------------------------------------------------------------- tempo and noise transforms (FS1, FS2, test 2)
def time_warp(x, y, factor, dt=0.1):
    """Replay a raw trajectory `factor` times slower (factor > 1) or faster (< 1), resampled to the same frame rate with
    a cubic through the raw positions. factor 1.2 = 20% slower."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    t = np.arange(len(x)) * dt
    tn = np.arange(0.0, t[-1] * factor + 1e-9, dt)
    return CubicSpline(t * factor, x)(tn), CubicSpline(t * factor, y)(tn)


def add_noise(x, y, sd=0.03, quantum=1 / 30, rng=None):
    """Tracking noise: Gaussian jitter (yd) then rounding to the vendor's 1/30 yd grid."""
    rng = rng or np.random.default_rng(0)
    q = lambda v: np.round(v / quantum) * quantum if quantum else v
    return q(x + rng.normal(0, sd, len(x))), q(y + rng.normal(0, sd, len(y)))
