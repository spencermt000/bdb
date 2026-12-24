"""Angle layer: does the angle wobble at low speed? The parts that measure it (LOG.md, 2026-12-23). Degrees. Nothing is cut, typed or fixed."""
import numpy as np

from . import cutnoise
from .angle import STILL, short_way
from .angle_cut import sided
from .preprocess import DEFAULTS, smooth

EDGES = np.r_[np.arange(0, 2, .25), np.arange(2, 10.01, .5), np.inf]
FAST, NEED, WITHIN = 2.0, 3, 10
CUTS = (30, 90)
GROUPS = ("under 30°", "30 to 90°", "over 90°")


def steps(d):
    """Signed change into every frame (blank at the first)."""
    return np.r_[np.nan, sided(np.asarray(d, float))]


def usable(held, filled):
    """Steps that touch neither the snap hold nor a frame with no direction."""
    bad = held | filled; return np.r_[False, ~bad[1:] & ~bad[:-1]]


def average(d):
    """Average direction on the circle."""
    a = np.radians(d); return np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360


def runs(m):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(m).astype(int), 0])); return list(zip(e[::2], e[1::2] - 1))


def beside(speed, a, b, whole=False):
    """Nearest NEED frames in a row over FAST within WITHIN frames before a and after b: first and last frame, or None. whole = the full run inside that second."""
    v = np.asarray(speed) > FAST; lo, hi = max(a - WITHIN, 0), min(b + WITHIN, len(v) - 1)
    p = [(lo + i, lo + j) for i, j in runs(v[lo:a]) if j - i + 1 >= NEED]; q = [(b + 1 + i, b + 1 + j) for i, j in runs(v[b + 1:hi + 1]) if j - i + 1 >= NEED]
    before = None if not p else p[-1] if whole else (p[-1][1] - NEED + 1, p[-1][1]); after = None if not q else q[0] if whole else (q[0][0], q[0][0] + NEED - 1); return before, after


def slow(speed, held, line):
    """Every run of frames under the line, without the snap hold."""
    return runs((np.asarray(speed) < line) & ~np.asarray(held))


def lasting(d, before, after):
    return abs(float(short_way(average(d[after[0]:after[1] + 1]) - average(d[before[0]:before[1] + 1]))))


def measure(d, st, a, b, before, after):
    """Lasting change, total turning inside (steps into a to out of b), total and signed change from the middle of before to the middle of after."""
    p, q = (before[0] + before[1]) // 2, (after[0] + after[1]) // 2; z = st[p + 1:q + 1]; return lasting(d, before, after), np.abs(st[a:b + 2]).sum(), np.abs(z).sum(), z.sum()


def group(x):
    """0, 1, 2: under 30, 30 to 90, over 90."""
    return np.digitize(np.asarray(x, float), CUTS)


def heading(x, y, **p):
    vx, vy = smooth(x, y, p=dict(DEFAULTS, **p))[2:4]; v = np.hypot(vx, vy); return np.where(v < STILL, np.nan, np.degrees(np.arctan2(vx, vy)) % 360), v


def straight(speed, way, n, nm, mult, rng):
    """A made-up straight run at one speed: size of change into every frame and measured speed, 3 frames cut at each end."""
    s = speed * .1 * np.arange(n); a = np.radians(way); x, y = 50 + s * np.sin(a), 25 + s * np.cos(a)
    if mult: x, y = cutnoise.add_tracking_noise(x, y, nm, mult, rng)
    d, v = heading(x, y); return np.abs(short_way(np.diff(d)))[3:-3], v[1:][3:-3]


def one_turn(speed, corner, turn, way=0.0):
    """Positions with these speeds: straight, one turn of `turn` degrees at frame `corner`, straight."""
    v = np.asarray(speed, float); ds = np.r_[0, (v[1:] + v[:-1]) / 2 * .1]; a = np.radians(way + np.where(np.arange(len(v)) > corner, turn, 0.0)); return 50 + np.cumsum(ds * np.sin(a)), 25 + np.cumsum(ds * np.cos(a))


def raw_way(x, y, back, ahead):
    """Direction of the raw step from `back` frames before to `ahead` frames after. Blank if he didn't move or there is no such frame."""
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x); out = np.full(n, np.nan); i = np.arange(back, n - ahead); dx, dy = x[i + ahead] - x[i - back], y[i + ahead] - y[i - back]; m = np.hypot(dx, dy) > 1e-4; out[i[m]] = np.degrees(np.arctan2(dx[m], dy[m])) % 360; return out


def not_moving(x, y, reach=2):
    """Raw x and y the same for `reach` frames on either side."""
    n = len(x); same = np.r_[False, (np.abs(np.diff(x)) < 1e-4) & (np.abs(np.diff(y)) < 1e-4)]; c = np.cumsum(np.r_[0, same]); out = np.zeros(n, bool); i = np.arange(reach, n - reach); out[i] = c[i + reach + 1] - c[i - reach + 1] == 2 * reach; return out
