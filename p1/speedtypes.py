"""Speed layer: types from speed and acceleration together (LOG.md, 2026-12-22). Path step 4's splitting, with two gaps that must both be within their limits, and no flipping.

A segment = 40 numbers: 20 points of speed (% of his max) and 20 of acceleration (yd/s^2), evenly spaced in time. Scaled = each half divided by its limit in PAIRS[0]. The second pair has the same balance,
so on this scale the pairs are the limits 1 and 1.5."""
import zlib

import numpy as np

from . import pathcut_types as T, typesplit as TS

N_PT = 20
PAIRS = ((10.0, 1.0), (15.0, 1.5))
LIMITS = tuple(a / PAIRS[0][0] for a, _ in PAIRS)
SCALE = np.repeat(PAIRS[0], N_PT)
HALF = {"both": (True, True), "speed": (True, False), "acceleration": (False, True)}


def stretch(v, i0, i1, n=N_PT):
    """v at n evenly spaced moments from frame i0 to frame i1 (arrays: one row per segment), straight lines between frames."""
    i0, i1 = np.atleast_1d(i0), np.atleast_1d(i1); at = i0[:, None] + (i1 - i0)[:, None] * np.linspace(0, 1, n); a = np.minimum(np.floor(at + 1e-9).astype(int), i1[:, None] - 1); f = at - a
    return v[a] * (1 - f) + v[a + 1] * f


def numbers(speed, acc, i0, i1, top):
    """The 40 numbers of each segment. top: his max on each segment's play."""
    return np.c_[100 * stretch(speed, i0, i1) / np.asarray(top, float)[:, None], stretch(acc, i0, i1)]


def gaps(Z, C):
    """Typical (root mean square) difference between matching rows, speed and acceleration apart. Same units as Z and C."""
    d = (Z - C) ** 2; return np.sqrt(d[..., :N_PT].mean(-1)), np.sqrt(d[..., N_PT:].mean(-1))


def fits(gs, ga, limit):
    """Scaled gaps -> is the segment within both limits?"""
    return (gs <= limit) & (ga <= limit)


def use(Z, half):
    return Z[:, np.repeat(HALF[half], N_PT)]


class Slicer(T.Slicer):
    """path's Slicer on scaled numbers. A row counts as outside if any of its halves is over the limit."""

    def __init__(self, Z, w, seed=0):
        self.X, self.w, self.seed = np.ascontiguousarray(Z, float), np.asarray(w, float) / np.sum(w), seed; self.no = np.zeros(Z.shape[1], bool); self.nodes, self.kid = {}, {}
        self._put("r", np.arange(len(Z)), T.mirror_kmeans(self.X, self.no, 1, w=self.w, n_init=1, seed=seed)[0][0])

    def _put(self, path, idx, c):
        d = (self.X[idx] - c) ** 2; h = d.reshape(len(idx), -1, N_PT).mean(2); self.nodes[path] = (idx, c, np.sqrt(h.max(1))); self.far = getattr(self, "far", {}); self.far[path] = float((self.w[idx] * h.sum(1)).sum())

    def split(self, path):
        if path not in self.kid:
            idx = self.nodes[path][0]; self.kid[path] = None
            if len(idx) > 1:
                C, lab, _, _ = T.mirror_kmeans(self.X[idx], self.no, 2, w=self.w[idx], n_init=T.N_INIT, seed=(self.seed * 1000003 + zlib.crc32(path.encode())) % 2 ** 31)
                if 0 < lab.sum() < len(lab):
                    for k in (0, 1):
                        self._put(path + str(k), idx[lab == k], C[k])
                    self.kid[path] = (path + "0", path + "1")
        return self.kid[path]

    def _key(self, path, limit):
        o, s = self.outside(path, limit); return (0, -o, path) if s > T.SHARE else (1, -self.far[path], path)


def nearest(Z, C, chunk=4000):
    """Nearest type by the combined gap -> type, combined gap, combined gap to the second nearest (inf with one type)."""
    m = len(Z); lab, g1, g2 = np.zeros(m, int), np.zeros(m), np.full(m, np.inf); cc = (C ** 2).sum(1)
    for s in range(0, m, chunk):
        q = Z[s:s + chunk]; D = np.maximum((q ** 2).sum(1)[:, None] + cc - 2 * q @ C.T, 0); r = np.arange(len(q)); i = D.argmin(1); lab[s:s + chunk] = i; g1[s:s + chunk] = np.sqrt(D[r, i] / N_PT)
        if len(C) > 1:
            D[r, i] = np.inf; g2[s:s + chunk] = np.sqrt(D.min(1) / N_PT)
    return lab, g1, g2


def make(S, w, limit, number, half):
    """Types of a Slicer: the averages on the half in use, and on all 40 numbers (the other half = the average of the type's own segments), largest first. S.full = the 40 numbers of its rows."""
    C = S.types(limit, number); lab = nearest(S.X, C)[0]; W = np.bincount(lab, w, len(C)); A = np.stack([np.bincount(lab, w * c, len(C)) for c in S.full.T], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        A = A / W[:, None]
    A[:, np.repeat(HALF[half], N_PT)] = C; o = np.argsort(-W, kind="stable"); return C[o], A[o]


def one_tree(Z, w, player, group, A, table, seed):
    """The splitting test (typesplit.Tree) without left and right, with path's compiled k-means."""
    keep = TS.mirror_kmeans, TS.assign; TS.mirror_kmeans, TS.assign = T.mirror_kmeans, T.assign; no = np.zeros(Z.shape[1], bool)
    try:
        t = TS.Tree(Z, no, w, player, group, A, table, seed=seed).fit(); return t, TS.descend(t, Z, no)
    finally:
        TS.mirror_kmeans, TS.assign = keep


class _Bits:
    """typesplit._jac on packed bits: the same overlap, much faster on big sets. Keeps each array so its id stays its own."""

    def __init__(self, n):
        self.n, self.of = n, {}

    def bits(self, a):
        if id(a) not in self.of:
            b = np.zeros(self.n, bool); b[a] = True; b = np.packbits(b); b = np.r_[b, np.zeros(-len(b) % 8, np.uint8)].view(np.uint64); self.of[id(a)] = a, b
        return self.of[id(a)][1]

    def __call__(self, a, b):
        if len(a) == 0 and len(b) == 0:
            return 1.0
        i = int(np.bitwise_count(self.bits(a) & self.bits(b)).sum()); return i / (len(a) + len(b) - i)


def final_tree(splits, n):
    """typesplit's consensus and hold-up of all trees -> group of every segment, hold-up rows."""
    keep = TS._jac; TS._jac = _Bits(n)
    try:
        return TS.consensus(splits, n)[0], TS.holdup(splits) if any(splits) else []
    finally:
        TS._jac = keep


def explained(lab, y, w):
    """Share of the variation of y (one or more columns) that lies between the types."""
    y = np.asarray(y, float).reshape(len(lab), -1); w = w / w.sum(); m = w @ y; W = np.bincount(lab, w); M = np.stack([np.bincount(lab, w * c) for c in y.T], 1)
    q = W > 0; return float((W[q, None] * (M[q] / W[q, None] - m) ** 2).sum() / (w[:, None] * (y - m) ** 2).sum())
