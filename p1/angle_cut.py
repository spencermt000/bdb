"""Angle layer v1.0, part 1: the curves and three ways of cutting them (LOG.md, 2026-12-23). A cut is a frame number since the snap (or since the rep's first frame)."""
import numpy as np
from numba import njit

from .angle import STILL, short_way, turn_rate
from .pathcut import Settings, still_runs
from .preprocess import smooth
from .speedcut import MIN_LEN
from .speedfix import cut as cut_swing, found
from .speedhold import random_cuts

TOP, TIE = 360.0, 1e-6
WAYS = ("1. one turn per piece", "2. straight and turning apart", "3. turning one way")
LEVELS = (1, 2)
UNIT = ("deg/s", "deg/s", "degrees")


def fill_blank(d):
    """Blank directions filled evenly between the frames on either side, shortest way; held where one side has none."""
    d = np.asarray(d, float); ok = np.flatnonzero(np.isfinite(d))
    if not len(ok) or len(ok) == len(d):
        return d.copy()
    return np.where(np.isfinite(d), d, np.interp(np.arange(len(d)), ok, np.r_[0, np.cumsum(sided(d[ok]))] + d[ok[0]]) % 360)


def sided(d):
    """Signed steps from one direction to the next, shortest way. A step of exactly half a turn takes the side of the turn before it, else of the next one."""
    s = short_way(np.diff(d)); half = abs(s) > 180 - TIE
    for i in np.flatnonzero(half):
        z = np.r_[s[:i][::-1], s[i + 1:][~half[i + 1:]]]; z = z[abs(z) > TIE]; s[i] = -180.0 if len(z) and z[0] < 0 else 180.0
    return s


def curves(k, x, y):
    """One play or rep, frames since the snap (k >= 0): dict of direction, rate (topped out), rate_raw, turned (running direction, signed), speed, x, y, and the marks held, filled, still (later stretches)."""
    k = np.asarray(k); xs, ys, vx, vy = smooth(x, y)[:4]; q = k >= 0; v = np.hypot(vx, vy); d = np.degrees(np.arctan2(vx, vy)) % 360; d = np.where(v < STILL, np.nan, np.where(d >= 360, 0.0, d)); n = int(q.sum()); held, still = np.zeros(n, bool), np.zeros(n, bool); runs = still_runs(xs[q], ys[q], Settings())
    for a, b in runs: (held if a == 0 else still)[a:b + 1] = True
    blank = ~np.isfinite(d); m = int(held.sum()); p = d[q]
    if m:                                                   # standing still at the snap: hold the first good direction after it, and nothing before the snap is used
        good = np.flatnonzero(np.isfinite(p[m:])); p = p.copy(); p[:m] = p[m + good[0]] if len(good) else np.nan; p = fill_blank(p); r = np.abs(turn_rate(p)); r[:m] = 0
    else:
        f = fill_blank(d); r = np.abs(turn_rate(f))[q]; p = f[q]
    return {"direction": p, "rate": np.minimum(r, TOP), "rate_raw": r, "turned": np.r_[0, np.cumsum(sided(p))] if np.isfinite(p).all() else np.full(n, np.nan), "speed": v[q], "x": xs[q], "y": ys[q], "held": held, "filled": blank[q] & ~held, "still": still}


def later_stops(c):
    """Standing-still stretches after the snap: first and last frame, direction before and after (blank if the play ends there)."""
    e = np.flatnonzero(np.diff(np.r_[0, c["still"].astype(int), 0])); d = c["direction"]; return [(a, b - 1, d[a - 1] if a else np.nan, d[b] if b < len(d) else np.nan) for a, b in zip(e[::2], e[1::2])]


@njit(cache=True)
def cut_low(r, line):
    """Way 1: low points of r with a rise of `line` on both sides. Two under MIN_LEN apart: the lower one stays."""
    c = found(r, line); e = np.concatenate((np.array([0]), c, np.array([len(r) - 1]))); low = np.array([i for i in range(1, len(e) - 1) if r[e[i]] < r[e[i + 1]] - 1e-9 or (i + 1 == len(e) - 1 and r[e[i]] < r[e[i - 1]] - 1e-9)], dtype=np.int64); c = e[low]
    c = c[(c >= MIN_LEN) & (len(r) - 1 - c >= MIN_LEN)]
    while len(c) > 1:
        g = np.diff(c); j = np.argmin(g)
        if g[j] >= MIN_LEN:
            break
        k = j if r[c[j]] > r[c[j + 1]] else j + 1; c = np.concatenate((c[:k], c[k + 1:]))
    return c


@njit(cache=True)
def cut_line(r, line):
    """Way 2: the first frame at or over the line, and the first one under it again. A piece under MIN_LEN frames goes, the one that strays least from the line first."""
    up = r >= line; c = np.flatnonzero(up[1:] != up[:-1]) + 1; c = c[(c >= MIN_LEN) & (len(r) - 1 - c >= MIN_LEN)]
    while len(c) > 1:
        j, best = -1, np.inf
        for i in range(len(c) - 1):
            if c[i + 1] - c[i] < MIN_LEN:
                d = np.abs(r[c[i]:c[i + 1]] - line).max()
                if d < best:
                    j, best = i, d
        if j < 0:
            break
        c = np.concatenate((c[:j], c[j + 2:]))
    return c


def cut(c, way, line):
    """Cuts of one play (dict from `curves`) for way 0, 1 or 2."""
    if way == 2:
        return cut_swing(c["turned"], float(line)) if np.isfinite(c["turned"]).all() else np.zeros(0, np.int64)
    r = c["rate"]; return (cut_low, cut_line)[way](r, float(line)) if np.isfinite(r).all() else np.zeros(0, np.int64)


@njit(cache=True)
def near_by_chance(n, frames, other, tol, draws, seed):
    """Share of n cuts placed at random that are within tol frames of any of `other`."""
    np.random.seed(seed); m = 0
    for _ in range(draws):
        for a in random_cuts(n, frames):
            m += np.abs(other - a).min() <= tol
    return m / (draws * n)


def near(a, other, tol=2):
    return np.abs(np.asarray(a, float)[:, None] - np.asarray(other, float)[None]).min(1) <= tol if len(other) else np.zeros(len(a), bool)
