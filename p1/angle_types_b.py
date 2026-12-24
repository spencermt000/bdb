"""Angle layer v1.0, part 2b: types from three numbers (A) or from the angle curve alone (B). LOG.md, 2026-12-23. Part 2's splitting, for columns of three kinds:
CIRCLE = an angle with its side, SIDE = a signed amount, PLAIN = no side. A mirrored piece has the first two negated. Groups of columns must each be within the limit (root mean square inside a group)."""
import zlib

import numpy as np
from numba import njit

from . import pathcut_types as T, speedtypes as Q
from .angle_types import N, wrap

PLAIN, SIDE, CIRCLE = 0, 1, 2
FLOOR, TOP, FRAME = 15.0, 360.0, 0.1
A_LIMITS, B_LIMITS = ((20.0, 20.0, 1.35), (30.0, 30.0, 1.5), (40.0, 40.0, 1.75)), (20.0, 30.0, 40.0)


class Space:
    """What the columns are and their limits (on a log scale for the rate of A). scale: each column divided by its limit."""

    def __init__(self, kind, group, unit):
        self.kind, self.group, self.unit = np.asarray(kind, np.int64), np.asarray(group), np.asarray(unit, float); self.half = np.where(self.kind == CIRCLE, 180 / self.unit, np.inf); self.sign = np.where(self.kind == PLAIN, 1.0, -1.0)

    def scale(self, Y):
        Y = np.asarray(Y, float); return np.ascontiguousarray(np.where(self.kind == CIRCLE, wrap(np.where(self.kind == CIRCLE, Y, 0)), Y) / self.unit)

    def real(self, Z):
        return np.asarray(Z) * self.unit

    def gaps(self, Z, C, flip):
        """Gap of matching scaled rows, one column per group, in limits."""
        d = np.where(np.asarray(flip)[:, None], self.sign, 1.0) * Z - C; c = self.kind == CIRCLE; d[:, c] = (d[:, c] + self.half[c]) % (2 * self.half[c]) - self.half[c]; return np.stack([np.sqrt((d[:, self.group == g] ** 2).mean(1)) for g in np.unique(self.group)], 1)


def space_a(limits):
    return Space((CIRCLE, SIDE, PLAIN), (0, 1, 2), (limits[0], limits[1], np.log(limits[2])))


def space_b(limit):
    return Space([CIRCLE] * N, [0] * N, [limit] * N)


def log_rate(r):
    return np.log(np.clip(r, FLOOR, TOP))


def three(signed, turned, rate, i0, i1):
    """A's numbers: angle at the start, amount turned (both with side), log of the highest rate (15 to 360)."""
    turned = np.asarray(turned, float); hi = np.array([np.max(rate[a:b + 1]) for a, b in zip(i0, i1)]); return np.c_[wrap(np.asarray(signed, float)[i0]), turned[i1] - turned[i0], log_rate(hi)]


@njit(cache=True)
def _short(d, half):
    return d - 2 * half if d > half else d + 2 * half if d < -half else d


@njit(cache=True)
def assign(Z, C, kind, half):
    """Closest and second closest center -> type, mirrored, squared gap, second type, its squared gap."""
    m, p = Z.shape; lab, lab2 = np.zeros(m, np.int64), np.full(m, -1); flip = np.zeros(m, np.bool_); d, d2 = np.full(m, np.inf), np.full(m, np.inf)
    for i in range(m):
        for k in range(len(C)):
            u = v = 0.0
            for j in range(p):
                x, y = Z[i, j] - C[k, j], (Z[i, j] if kind[j] == 0 else -Z[i, j]) - C[k, j]
                if kind[j] == 2: x, y = _short(x, half[j]), _short(y, half[j])
                u += x * x; v += y * y
                if u > d2[i] and v > d2[i]: break
            e = min(u, v)
            if e < d[i]:
                d2[i], lab2[i] = d[i], lab[i] if k else -1; d[i], lab[i], flip[i] = e, k, v < u
            elif e < d2[i]:
                d2[i], lab2[i] = e, k
    return lab, flip, d, lab2, d2


@njit(cache=True)
def _lloyd(Z, C, w, kind, half, iters):
    m, p = Z.shape; K = len(C); C = C.copy(); old, was = np.full(m, -1), np.zeros(m, np.bool_)
    for _ in range(iters):
        lab, flip, d, _a, _b = assign(Z, C, kind, half); S = np.zeros((K, p)); W = np.zeros(K)
        for i in range(m):
            k = lab[i]; W[k] += w[i]
            for j in range(p):
                x = (-Z[i, j] if flip[i] and kind[j] else Z[i, j]) - C[k, j]; S[k, j] += w[i] * (_short(x, half[j]) if kind[j] == 2 else x)
        moved = 0.0
        for k in range(K):
            if W[k] > 0:
                for j in range(p):
                    t = S[k, j] / W[k]; moved = max(moved, abs(t)); C[k, j] = _short(C[k, j] + t, half[j]) if kind[j] == 2 else C[k, j] + t
            else:
                C[k] = Z[np.argmax(w * d)]; moved = np.inf
        if moved < 1e-7 and (lab == old).all() and (flip == was).all(): break
        old, was = lab, flip
    lab, flip, d, _a, _b = assign(Z, C, kind, half); return C, lab, flip, d


def kmeans(Z, K, w, sp, n_init=T.N_INIT, iters=100, seed=0):
    """Same starts as part 2."""
    best = None
    for q in range(n_init):
        rng = np.random.default_rng(seed + q); C = [Z[rng.choice(len(Z), p=w / w.sum())]]
        for _ in range(1, K):
            p = w * assign(Z, np.array(C), sp.kind, sp.half)[2]; C.append(Z[rng.choice(len(Z), p=p / p.sum())] if p.sum() > 0 else Z[rng.integers(len(Z))])
        C, lab, flip, d = _lloyd(Z, np.array(C), w, sp.kind, sp.half, iters); s = float((w * d).sum())
        if best is None or s < best[3]: best = C, lab, flip, s
    return best[:3]


class Slicer(Q.Slicer):
    """Splits groups of scaled pieces in two while over 5% of a group is over a limit."""

    def __init__(self, Z, w, sp, seed=0):
        self.X, self.w, self.sp, self.seed = np.ascontiguousarray(Z, float), np.asarray(w, float) / np.sum(w), sp, seed; self.nodes, self.kid, self.far = {}, {}, {}
        self._put("r", np.arange(len(Z)), kmeans(self.X, 1, self.w, sp, seed=seed)[0][0])

    def _put(self, path, idx, c):
        _, f, d, _, _ = assign(self.X[idx], c[None], self.sp.kind, self.sp.half); g = self.sp.gaps(self.X[idx], c[None], f); self.nodes[path] = (idx, c, g.max(1)); self.far[path] = float((self.w[idx] * d).sum())

    def split(self, path):
        if path not in self.kid:
            idx = self.nodes[path][0]; self.kid[path] = None
            if len(idx) > 1:
                C, lab, _ = kmeans(self.X[idx], 2, self.w[idx], self.sp, seed=(self.seed * 1000003 + zlib.crc32(path.encode())) % 2 ** 31)
                if 0 < lab.sum() < len(lab):
                    for k in (0, 1): self._put(path + str(k), idx[lab == k], C[k])
                    self.kid[path] = (path + "0", path + "1")
        return self.kid[path]


def make(S, limit):
    """Averages of the types (scaled), largest first by weight once every piece has its closest type. Shown with the angle mostly on the plus side."""
    C = S.types(limit); W = np.bincount(assign(S.X, C, S.sp.kind, S.sp.half)[0], S.w, len(C)); C = C[np.argsort(-W, kind="stable")]; f = C[:, S.sp.kind == CIRCLE].sum(1) < 0; C[f] *= S.sp.sign; return np.ascontiguousarray(C)


# ---------------------------------------------------------------- A: the curve from the three numbers
def _part(t, t0, w):
    """Share of a raised-cosine hump of width w around t0 that has passed at time t."""
    z = np.clip((t - t0) / w, -.5, .5); return z + .5 + np.sin(2 * np.pi * z) / (2 * np.pi)


def rebuild(start, turn, rate, when, frames, n=N):
    """Angle at n evenly spaced moments (not wrapped): one hump in the rate at `when` (0 to 1), as high as `rate`, as wide as the amount turned needs. If the rate is too low for that (it is topped out), the hump is as flat as it gets and made to end right."""
    start, turn, rate, when, dur = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (start, turn, rate, when, np.asarray(frames, float) * FRAME)); t0, need = when * dur, np.abs(turn); lo, hi = np.full_like(dur, 1e-6), dur * 1000
    area = lambda w: rate * w / 2 * (_part(dur, t0, w) - _part(0, t0, w))
    for _ in range(60): mid = np.sqrt(lo * hi); big = area(mid) > need; hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
    w = np.sqrt(lo * hi); a = _part(0, t0, w); part = (_part(dur * np.linspace(0, 1, n), t0, w) - a) / np.maximum(_part(dur, t0, w) - a, 1e-12); return start + turn * part


def even(start, turn, n=N):
    return np.asarray(start, float)[:, None] + np.asarray(turn, float)[:, None] * np.linspace(0, 1, n)
