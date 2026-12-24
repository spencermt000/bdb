"""Angle layer v1.0, part 2: types from angle and rate together (LOG.md, 2026-12-23). The speed types' splitting, with an angle that lives on a circle and pieces that may be mirrored.

A piece = 40 numbers: 20 points of signed angle (-180 to 180, 0 = the way his side goes) and 20 of topped-out rate. Scaled = each half divided by its limit; `half` = half a circle on that scale."""
import zlib

import numpy as np
from numba import njit

from . import pathcut_types as T, speedtypes as Q

N = Q.N_PT
PAIRS = ((15.0, 20.0), (20.0, 30.0), (30.0, 45.0))
TREES = {0: ((0, 1.0),), 1: ((1, 1.0), (2, 1.5))}            # scale (index in PAIRS) -> pairs it serves, and their limit on that scale
wrap = lambda d: (np.asarray(d, float) + 180) % 360 - 180


def numbers(signed, turned, rate, i0, i1):
    """The 40 numbers of each piece. signed: angle with its side per frame. turned: running direction, so the angle goes the way he turned between two frames."""
    a = np.asarray(signed, float)[i0][:, None] + Q.stretch(turned, i0, i1) - np.asarray(turned, float)[i0][:, None]; return np.c_[wrap(a), Q.stretch(rate, i0, i1)]


def scale(Z, pair):
    return Z / np.repeat(pair, N)


def mirror(Z):
    return np.concatenate([wrap(-Z[..., :N]), Z[..., N:]], -1)


def gaps(Z, C, flip=False):
    """Typical (root mean square) gap of matching rows, angle and rate apart, and the plain averages. flip: rows of Z to mirror first."""
    s = np.where(flip, -1.0, 1.0); a = np.abs(wrap(s[..., None] * Z[..., :N] - C[..., :N])); r = np.abs(Z[..., N:] - C[..., N:]); return np.sqrt((a ** 2).mean(-1)), np.sqrt((r ** 2).mean(-1)), a.mean(-1), r.mean(-1)


@njit(cache=True)
def _short(d, half):
    return d - 2 * half if d > half else d + 2 * half if d < -half else d


@njit(cache=True)
def _two(z, c, half, n, stop):
    """Summed squared gap as is and mirrored (gives up once both pass `stop`)."""
    a = 0.0
    for j in range(n, 2 * n):
        a += (z[j] - c[j]) ** 2
    u = v = a
    for j in range(n):
        if u > stop and v > stop:
            break
        u += _short(z[j] - c[j], half) ** 2; v += _short(-z[j] - c[j], half) ** 2
    return u, v


@njit(cache=True)
def assign(Z, C, half):
    """Closest and second closest center -> type, mirrored, squared gap, second type, its squared gap."""
    m = len(Z); n = Z.shape[1] // 2; lab, lab2 = np.zeros(m, np.int64), np.full(m, -1); flip = np.zeros(m, np.bool_); d, d2 = np.full(m, np.inf), np.full(m, np.inf)
    for i in range(m):
        for k in range(len(C)):
            u, v = _two(Z[i], C[k], half, n, d2[i]); e = min(u, v)
            if e < d[i]:
                d2[i], lab2[i] = d[i], lab[i] if k else -1; d[i], lab[i], flip[i] = e, k, v < u
            elif e < d2[i]:
                d2[i], lab2[i] = e, k
    return lab, flip, d, lab2, d2


@njit(cache=True)
def _lloyd(Z, C, w, half, iters):
    """k-means on the circle: a center moves by the average short-way gap of its pieces, which never makes the total gap bigger."""
    m, p = Z.shape; n = p // 2; K = len(C); C = C.copy(); old, was = np.full(m, -1), np.zeros(m, np.bool_)
    for _ in range(iters):
        lab, flip, d, _a, _b = assign(Z, C, half); S = np.zeros((K, p)); W = np.zeros(K)
        for i in range(m):
            k = lab[i]; W[k] += w[i]; s = -1.0 if flip[i] else 1.0
            for j in range(p):
                S[k, j] += w[i] * (_short(s * Z[i, j] - C[k, j], half) if j < n else Z[i, j] - C[k, j])
        moved = 0.0
        for k in range(K):
            if W[k] > 0:
                for j in range(p):
                    t = S[k, j] / W[k]; moved = max(moved, abs(t)); C[k, j] = _short(C[k, j] + t, half) if j < n else C[k, j] + t
            else:
                C[k] = Z[np.argmax(w * d)]; moved = np.inf
        if moved < 1e-7 and (lab == old).all() and (flip == was).all():
            break
        old, was = lab, flip
    lab, flip, d, _a, _b = assign(Z, C, half); return C, lab, flip, d


def kmeans(Z, K, w, half, n_init=T.N_INIT, iters=100, seed=0):
    """Best of n_init starts (spread-out random starts, as in the path and speed layers) -> centers, type, mirrored."""
    best = None
    for q in range(n_init):
        rng = np.random.default_rng(seed + q); C = [Z[rng.choice(len(Z), p=w / w.sum())]]
        for _ in range(1, K):
            p = w * assign(Z, np.array(C), half)[2]; C.append(Z[rng.choice(len(Z), p=p / p.sum())] if p.sum() > 0 else Z[rng.integers(len(Z))])
        C, lab, flip, d = _lloyd(Z, np.array(C), w, half, iters); s = float((w * d).sum())
        if best is None or s < best[3]:
            best = C, lab, flip, s
    return best[:3]


class Slicer(Q.Slicer):
    """Splits groups of scaled pieces in two while over 5% of a group is outside either limit."""

    def __init__(self, Z, w, half, seed=0):
        self.X, self.w, self.seed, self.half = np.ascontiguousarray(Z, float), np.asarray(w, float) / np.sum(w), seed, float(half); self.nodes, self.kid, self.far = {}, {}, {}
        self._put("r", np.arange(len(Z)), kmeans(self.X, 1, self.w, self.half, seed=seed)[0][0])

    def _put(self, path, idx, c):
        Z = self.X[idx]; f = assign(Z, c[None], self.half)[1]; d = np.where(f, -1.0, 1.0)[:, None] * Z[:, :N] - c[:N]; d = (d + self.half) % (2 * self.half) - self.half
        h = np.stack([(d ** 2).mean(1), ((Z[:, N:] - c[N:]) ** 2).mean(1)], 1); self.nodes[path] = (idx, c, np.sqrt(h.max(1))); self.far[path] = float((self.w[idx] * h.sum(1)).sum())

    def split(self, path):
        if path not in self.kid:
            idx = self.nodes[path][0]; self.kid[path] = None
            if len(idx) > 1:
                C, lab, _ = kmeans(self.X[idx], 2, self.w[idx], self.half, seed=(self.seed * 1000003 + zlib.crc32(path.encode())) % 2 ** 31)
                if 0 < lab.sum() < len(lab):
                    for k in (0, 1):
                        self._put(path + str(k), idx[lab == k], C[k])
                    self.kid[path] = (path + "0", path + "1")
        return self.kid[path]


def make(S, limit):
    """Average curves of the types (scaled), largest first by weight once every piece has its closest type. Drawn with the angle mostly on the plus side."""
    C = S.types(limit); W = np.bincount(assign(S.X, C, S.half)[0], S.w, len(C)); C = C[np.argsort(-W, kind="stable")]; f = C[:, :N].sum(1) < 0; C[f, :N] *= -1; return np.ascontiguousarray(C)


def between(A, pair):
    """Average curves in real units -> gap between every two types, angle and rate apart (the closer of as is and mirrored, both together)."""
    a, r = [np.zeros((len(A), len(A))) for _ in range(2)]
    for i, z in enumerate(A):
        x, m = gaps(z[None], A), gaps(mirror(z[None]), A); f = m[0] < x[0]; a[i], r[i] = np.where(f, m[0], x[0]), x[1]
    return a, r


def left(lab, Y, w, shuffles=5, seed=0):
    """Share of the variation of Y left inside the types, in %, that share with the labels shuffled, and the typical spread before and inside, in Y's units."""
    Y = np.asarray(Y, float).reshape(len(lab), -1); w = np.asarray(w, float) / np.sum(w); lab = np.unique(lab, return_inverse=True)[1]; rng = np.random.default_rng(seed); s = np.sqrt((w[:, None] * (Y - w @ Y) ** 2).sum(0).mean()); e = 1 - Q.explained(lab, Y, w)
    return 100 * e, 100 * np.mean([1 - Q.explained(rng.permutation(lab), Y, w) for _ in range(shuffles)]), s, s * np.sqrt(e)
