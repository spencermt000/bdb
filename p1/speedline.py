"""Speed layer: how big are the rises and falls in speed that tracking wobble makes by itself? Flattening a play, rebuilding it, and counting fake cuts (LOG.md, 2026-12-22)."""
import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline

from . import cutnoise, pathcut as P, speedcut as C
from .speed import speed_accel

TODAY, LARGE = 0.0935, (0.20, 0.40)
GRID = 1 / 30                                                                   # yd, the sprints' position grid
YARDS = np.r_[np.arange(1, 31) * .02, .6 + np.arange(1, 69) * .05]              # lines in yd/s
SHARES = np.r_[np.arange(1, 31) * .2, 6 + np.arange(1, 69) * .5]                # lines in % of his max
HALF_WIN = 2                                                                    # frames S1 sees on each side


@njit(cache=True)
def rising(v):
    """The closest curve (least squares) that never falls."""
    m, n, k = np.empty(len(v)), np.empty(len(v), np.int64), 0
    for a in v:
        m[k], n[k] = a, 1; k += 1
        while k > 1 and m[k - 2] >= m[k - 1]:
            m[k - 2] = (m[k - 2] * n[k - 2] + m[k - 1] * n[k - 1]) / (n[k - 2] + n[k - 1]); n[k - 2] += n[k - 1]; k -= 1
    out, i = np.empty(len(v)), 0
    for j in range(k):
        out[i:i + n[j]] = m[j]; i += n[j]
    return out


def flatten(s, large):
    """Speed that only rises or only falls between its large turns (way 3 with `large` x his max). The large turns and both ends keep their speed. -> curve, large turns"""
    cuts = C.crosses_zero(s, large); e = np.r_[0, cuts, len(s) - 1]; out = np.asarray(s, float).copy()
    for a, b in zip(e[:-1], e[1:]):
        k = 1.0 if s[b] >= s[a] else -1.0; out[a:b + 1] = k * rising(np.clip(k * s[a:b + 1], k * s[a], k * s[b]))
    return out, cuts


def rebuild(x, y, s, new, fine=20):
    """x and y after moving along the same path at the speed `new` instead of `s` (both per frame). Past the end of the path he goes on straight."""
    n = len(x); t = np.arange(n, dtype=float); g = np.linspace(0, n - 1, (n - 1) * fine + 1); run = lambda v: np.r_[0, np.cumsum((lambda z: (z[1:] + z[:-1]) / 2)(np.interp(g, t, v)))] / fine
    old = run(np.maximum(s, 1e-6)); want = run(new)[::fine]; at = np.interp(want, old, g); out = []
    for v in (x, y):
        c = CubicSpline(t, v); out.append(c(at) + np.maximum(want - old[-1], 0) / max(s[-1], 1e-6) * c(n - 1.0, 1))
    return out


@njit(cache=True)
def real_moves(s, known, cuts):
    """For each rise or fall between cuts: its size, and is it real? Real = the known speed moves the same way by at least half as much."""
    n = len(cuts) + 1; size, real, a = np.empty(n), np.empty(n, np.bool_), 0
    for i in range(n):
        b = cuts[i] if i < n - 1 else len(s) - 1; d = s[b] - s[a]; size[i] = d; real[i] = d != 0 and (known[b] - known[a]) * (1 if d > 0 else -1) >= abs(d) / 2; a = b
    return size, real


@njit(cache=True)
def fake_cuts(s, known, cuts):
    """Cuts found minus the changes of direction left when the fake rises and falls are taken out."""
    size, real = real_moves(s, known, cuts); way = m = 0
    for i in range(len(size)):
        if real[i]:
            k = 1 if size[i] > 0 else -1
            m += way != 0 and k != way; way = k
    return len(cuts) - m


@njit(cache=True)
def count(s, known, lines):
    """Cuts and fake cuts at each line (yd/s)."""
    top, n, f = s.max(), np.zeros(len(lines), np.int64), np.zeros(len(lines), np.int64)
    for i in range(len(lines)):
        c = C.crosses_zero(s, lines[i] / top) if top > 0 else np.zeros(0, np.int64)
        if len(c) == 0:
            break
        n[i], f[i] = len(c), fake_cuts(s, known, c)
    return n, f


@njit(cache=True)
def biggest(s):
    """Biggest fall and biggest rise inside a stretch."""
    hi, lo, fall, rise = s[0], s[0], 0.0, 0.0
    for v in s:
        hi, lo = max(hi, v), min(lo, v); fall, rise = max(fall, hi - v), max(rise, v - lo)
    return fall, rise


def turns_moves(s, known):
    """Every rise and fall with no line at all: first frame, last frame, size, real?"""
    c = C.turns(s)[0]; size, real = real_moves(s, known, c); e = np.r_[0, c, len(s) - 1]; return e[:-1], e[1:], size, real


def still_part(x, y, k):
    """Frames before the snap whose whole smoothing window is standing still (path layer's rule, raw frames up to the snap), or None if under 5."""
    q = np.flatnonzero(k <= 0); r = P.still_runs(x[q], y[q])
    if not r:
        return None
    a, b = max(r, key=lambda z: z[1] - z[0]); a, b = a + HALF_WIN, b - HALF_WIN; return (a, b + 1) if b - a + 1 >= 5 else None


def sprint_parts(x, y, s):
    """(first, past the last) frame of the climb (3 yd/s to 20 yd) and of the part near top speed (from 20 yd to 2 frames before the end); None if under 5 frames."""
    d = np.hypot(x - x[0], y - y[0]); a, b = np.flatnonzero(s >= 3), np.flatnonzero(d >= 20)
    if not len(a) or not len(b):
        return None, None
    ok = lambda u, v: (int(u), int(v)) if v - u >= 5 else None; return ok(a[0], b[0] + 1), ok(b[0], len(s) - HALF_WIN)


def noisy(x, y, nm, mult, seed, grid=None):
    """Tracking noise as in the project's model; grid = the sprints' coarser position grid, at a random offset."""
    rng = np.random.default_rng(seed)
    if grid is None:
        return cutnoise.add_tracking_noise(x, y, nm, mult, rng)
    e = [cutnoise.ar_noise(len(x), nm, mult, rng) for _ in (0, 1)]; o = rng.uniform(0, grid, 2); return [np.round((v + n + a) / grid) * grid for v, n, a in zip((x, y), e, o)]


def per_play(share, seconds, play=5.6):
    """Share of stretches with a fake cut -> share of plays this long, as if stretches were independent."""
    return 1 - (1 - np.minimum(share, 1 - 1e-12)) ** (play / seconds)


def line_at(share, lines, target):
    """The lowest line from which the share (made to only fall as the line rises) is at most the target. inf = never within these lines."""
    s = np.maximum.accumulate(np.asarray(share, float)[::-1])[::-1]; i = int(np.argmax(s <= target))
    if s[i] > target:
        return np.inf
    if i == 0:
        return float(lines[0])
    return float(lines[i - 1] + (s[i - 1] - target) / (s[i - 1] - s[i]) * (lines[i] - lines[i - 1]))
