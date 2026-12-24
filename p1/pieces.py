"""Angle layer: every fitted line is its own piece (LOG.md, 2026-12-23). Frames count from the first frame after the snap hold; r = signed running total in degrees. No speed anywhere."""
import numpy as np
from numba import njit

from .turncut import cpop, shape

COSTS = (10., 20., 30., 50., 100., 150., 200., 300., 500., 1000., 2000., 3000.)
START, TOL = 10, 2                                          # frames


def pieces(r, cost):
    """-> cuts (first frame, cuts, last frame), the line's value there, and per piece: signed slope of the line (deg/s), signed amount turned, frames, variance around the line."""
    r = np.asarray(r, float); k, v = cpop(r, float(cost))
    if len(k) < 2: z = np.zeros(0); return k, v, z, z, z, z
    n = np.diff(k); fit = np.interp(np.arange(len(r)), k, v); e = np.r_[0, np.cumsum((r - fit) ** 2)]; return k, v, np.diff(v) / n * 10, r[k[1:]] - r[k[:-1]], n, (e[k[1:] + 1] - e[k[:-1]]) / (n + 1)


@njit(cache=True)
def pair(a, b, tol):
    """One to one, closest first, at most tol apart. -> for every a its b, or -1."""
    to, used = np.full(len(a), -1), np.zeros(len(b), np.bool_)
    while True:
        best, p, q = tol + 1e-9, -1, -1
        for i in range(len(a)):
            if to[i] >= 0: continue
            for j in range(len(b)):
                if not used[j] and abs(a[i] - b[j]) < best: best, p, q = abs(a[i] - b[j]), i, j
        if p < 0: return to
        to[p] = q; used[q] = True


def overlap(a, b, k):
    """Frames shared by stretches a to b (rows) and the pieces between the cuts k (columns)."""
    return np.maximum(0, np.minimum(np.asarray(b)[:, None], k[None, 1:]) - np.maximum(np.asarray(a)[:, None], k[None, :-1]))


def most(a, b, s, e):
    """For every stretch a to b: which of the stretches s to e covers the most of it (-1 = none), and the share covered."""
    o = np.maximum(0, np.minimum(np.asarray(b)[:, None], np.asarray(e)[None]) - np.maximum(np.asarray(a)[:, None], np.asarray(s)[None])); j = o.argmax(1); w = o[np.arange(len(j)), j]; return np.where(w > 0, j, -1), w / (np.asarray(b) - a)


def true_cuts(plan, turns):
    """Real cuts of a made-up play: frame, slope before and after (deg/s, signed), kind (0 start, 1 end, 2 corner inside a bend then snap), its turn. Places where the slope doesn't change are left out."""
    s, L, kind, _, d = plan; out = []
    for j, (a, b) in enumerate(turns):
        w = shape(kind[j], L[j]) * s[j] * 10; first, last = w[0], w[-1]
        if kind[j] == 0 or kind[j] == 1: first = last = s[j] / L[j] * 10
        out.append((a, d[j], first, 0, j)); out.append((b, last, d[j + 1], 1, j))
        if kind[j] == 2: out.append((b - 2, first, last, 2, j))
    out = np.array([o for o in out if abs(o[1] - o[2]) > 1e-6], float).reshape(-1, 5); return out[np.argsort(out[:, 0], kind="stable")]


def random_places(rng, lo, hi, n, draws):
    """n different cuts strictly between frames lo and hi, `draws` times."""
    return np.argsort(rng.random((draws, max(hi - lo - 1, 0))), axis=1)[:, :n] + lo + 1


def ridge(y, w, codes, sizes, lam=5.):
    """Weighted fit of y on several labels added up, pulled a little to the average. codes: labels per row. -> function(codes) -> prediction. lam: in pieces."""
    off = np.r_[0, np.cumsum(sizes)]; p = off[-1]; w = w / w.mean(); m = (w @ y) / w.sum(); X = np.stack(codes, 1) + off[:-1]; A = np.zeros((p, p)); b = np.zeros(p)
    for i in range(X.shape[1]):
        b += np.bincount(X[:, i], w * (y - m), p)
        for j in range(X.shape[1]): A += np.bincount(X[:, i] * p + X[:, j], w, p * p).reshape(p, p)
    c = np.linalg.solve(A + lam * np.eye(p), b); return lambda q: m + c[np.stack(q, 1) + off[:-1]].sum(1)
