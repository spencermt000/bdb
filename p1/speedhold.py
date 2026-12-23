"""Speed layer: do the cuts of way 3 hold up when a play is changed? Changing a play, cutting it again, and matching cuts (LOG.md, 2026-12-22)."""
import numpy as np
from numba import njit

from . import cutnoise, speedcut as C
from .speed import speed_accel

Y, N = 0.0935, 21
NOISE = {"noise 0.5x": 0.5, "noise 1x": 1.0}
FIRST = {"first 5 frames removed": 5, "first 10 frames removed": 10}
LAST = {"last 5 frames removed": lambda n: 5, "last 10 frames removed": lambda n: 10, "last third removed": lambda n: round(n / 3)}
CHANGES = (*NOISE, *FIRST, *LAST)
TOLS = (1, 2, 3)


def changed(k, x, y, nm, seed):
    """{change: (first frame left, speed of the frames left)}, frames counted from the snap. None if under 2 frames are left. k < 0 = pre-snap."""
    k, x, y = np.asarray(k), np.asarray(x, float), np.asarray(y, float); q = k >= 0; n = int(q.sum()); out = {}
    for c, m in NOISE.items():
        out[c] = 0, speed_accel(*cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng(seed)))[0][q]
    s = speed_accel(x, y)[0][q]
    for c, r in FIRST.items():
        out[c] = (r, s[r:]) if n - r >= 2 else None
    for c, f in LAST.items():
        r = f(n); out[c] = (0, speed_accel(x[:len(x) - r], y[:len(y) - r])[0][q[:len(q) - r]]) if n - r >= 2 else None
    return out


def cut3(s, top=None):
    """Way 3 with Y as a share of `top` (his max on the full play), or of the max of s itself."""
    return C.crosses_zero(s, Y if top is None or s.max() <= 0 else Y * top / s.max())


@njit(cache=True)
def match(a, b, tol):
    """For each of a, the index of its partner in b (-1 = none). One to one, as many pairs as possible, then the smallest total distance."""
    n, m = len(a), len(b); best = np.zeros((n + 1, m + 1)); big = 1e6
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            v = max(best[i + 1, j], best[i, j + 1]); d = abs(a[i] - b[j])
            best[i, j] = max(v, best[i + 1, j + 1] + big - d) if d <= tol else v
    out = np.full(n, -1, np.int64); i = j = 0
    while i < n and j < m:
        d = abs(a[i] - b[j])
        if d <= tol and best[i, j] == best[i + 1, j + 1] + big - d:
            out[i] = j; i += 1; j += 1
        elif best[i, j] == best[i + 1, j]:
            i += 1
        else:
            j += 1
    return out


@njit(cache=True)
def random_cuts(n, frames):
    """n cuts at random on a curve of `frames` frames, at least MIN_LEN from each other and from both ends; every placement equally likely."""
    free = frames - 2 - C.MIN_LEN * (n + 1) + n; pool = np.arange(free + 1)
    for i in range(n):
        j = np.random.randint(i, free + 1); t = pool[i]; pool[i] = pool[j]; pool[j] = t
    p = np.sort(pool[:n]); return p - np.arange(n) + C.MIN_LEN * np.arange(1, n + 1)


@njit(cache=True)
def by_chance(a, n, frames, first, draws, seed):
    """For each cut of a, how often it comes back within 1, 2 and 3 frames when n random cuts are placed instead."""
    np.random.seed(seed); out = np.zeros((len(a), 3))
    if n:
        for _ in range(draws):
            r = random_cuts(n, frames) + first
            for t in range(3):
                out[:, t] += match(a, r, t + 1) >= 0
    return out / draws


def nearest(a, b):
    return np.abs(a[:, None] - b[None]).min(1).astype(float) if len(b) else np.full(len(a), np.inf)
