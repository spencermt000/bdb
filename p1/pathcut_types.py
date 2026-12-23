"""Path strategy step 4 (CLAUDE.md): types from same-size shapes. Splitting, slicing by closeness, and scoring pieces.

Shapes: rows of (x points, y points), start at 0, divided by path length. Mirroring negates y. Gap = root mean square
distance between matching points, as is or mirrored, whichever is closer (as in p1/pathcut_step3.py).
"""
import heapq
import zlib

import numpy as np
from numba import njit
from sklearn.metrics import adjusted_rand_score

from . import typesplit as TS

SHARE, N_INIT = 0.05, 10


# ---------------------------------------------------------------- mirrored k-means, compiled
@njit(cache=True)
def _assign(Z, C, nu):
    n, p = Z.shape; K = len(C); lab = np.zeros(n, np.int64); flip = np.zeros(n, np.bool_); d = np.full(n, np.inf)
    for i in range(n):
        for k in range(K):
            a = 0.0
            for j in range(nu):
                a += (Z[i, j] - C[k, j]) ** 2
            u = v = a
            for j in range(nu, p):
                u += (Z[i, j] - C[k, j]) ** 2; v += (Z[i, j] + C[k, j]) ** 2
            e = min(u, v)
            if e < d[i]:
                d[i] = e; lab[i] = k; flip[i] = v < u
    return lab, flip, d


@njit(cache=True)
def _lloyd(Z, C, w, nu, iters):
    n, p = Z.shape; K = len(C); C = C.copy(); lab = np.full(n, -1)
    for _ in range(iters):
        new, flip, d = _assign(Z, C, nu); S = np.zeros((K, p)); W = np.zeros(K); cnt = np.zeros(K, np.int64)
        for i in range(n):
            k = new[i]; W[k] += w[i]; cnt[k] += 1; s = -1.0 if flip[i] else 1.0
            for j in range(p):
                S[k, j] += w[i] * (Z[i, j] if j < nu else s * Z[i, j])
        far = np.argmax(w * d)
        for k in range(K):
            if cnt[k]:
                C[k] = S[k] / W[k]
            else:
                C[k] = Z[far]
                if flip[far]:
                    C[k, nu:] *= -1
        same = True
        for i in range(n):
            if new[i] != lab[i]:
                same = False; break
        lab = new
        if same:
            break
    new, flip, d = _assign(Z, C, nu)
    return C, new, flip, d


def _order(sgn):
    o = np.r_[np.flatnonzero(~sgn), np.flatnonzero(sgn)]; return o, np.argsort(o), int((~sgn).sum())


def assign(Z, C, sgn):
    """= scoring.assign."""
    o, _, nu = _order(sgn); return _assign(np.ascontiguousarray(Z[:, o], float), np.ascontiguousarray(C[:, o], float), nu)


def mirror_kmeans(Z, sgn, K, w=None, n_init=20, iters=100, seed=0):
    """= scoring.mirror_kmeans (same starts, same steps, same result)."""
    n = len(Z); w = np.ones(n) if w is None else np.asarray(w, float); o, back, nu = _order(sgn); Y = np.ascontiguousarray(Z[:, o], float); best = None
    for init in range(n_init):
        rng = np.random.default_rng(seed + init); C = [Y[rng.choice(n, p=w / w.sum())]]
        for _ in range(1, K):
            p = w * _assign(Y, np.array(C), nu)[2]; C.append(Y[rng.choice(n, p=p / p.sum())] if p.sum() > 0 else Y[rng.integers(n)])
        C, lab, flip, d = _lloyd(Y, np.array(C), w, nu, iters); inertia = float((w * d).sum())
        if best is None or inertia < best[3]:
            best = (C[:, back], lab, flip, inertia)
    return best


def y_mask(X):
    return np.arange(X.shape[1]) >= X.shape[1] // 2


# ---------------------------------------------------------------- part 1: the splitting test
def one_tree(X, w, player, group, A, table, seed):
    """typesplit.Tree, with the compiled k-means."""
    keep = TS.mirror_kmeans, TS.assign; TS.mirror_kmeans, TS.assign = mirror_kmeans, assign
    try:
        t = TS.Tree(X, y_mask(X), w, player, group, A, table, seed=seed).fit(); return t, TS.descend(t, X, y_mask(X))
    finally:
        TS.mirror_kmeans, TS.assign = keep


# ---------------------------------------------------------------- part 2: slices by closeness
class Slicer:
    """Splits groups in two. A group's split does not depend on the limit, only the order and the stop do."""

    def __init__(self, X, w, seed=0):
        self.X, self.w, self.seed, self.n = np.ascontiguousarray(X, float), np.asarray(w, float) / np.sum(w), seed, X.shape[1] // 2
        C, _, _, _ = mirror_kmeans(self.X, y_mask(X), 1, w=self.w, n_init=N_INIT, seed=seed); self.nodes = {}; self.kid = {}
        self._put("r", np.arange(len(X)), C[0])

    def _put(self, path, idx, c):
        self.nodes[path] = (idx, c, np.sqrt(_assign(self.X[idx], c[None], self.n)[2] / self.n))

    def outside(self, path, limit):
        """Weight farther than the limit from the average shape, and that weight as a share of the group."""
        idx, _, g = self.nodes[path]; w = self.w[idx]; o = w[g > limit].sum(); return o, o / w.sum()

    def split(self, path):
        """-> the two halves' paths, or None if the group cannot be split."""
        if path not in self.kid:
            idx = self.nodes[path][0]; self.kid[path] = None
            if len(idx) > 1:
                C, lab, _, _ = mirror_kmeans(self.X[idx], y_mask(self.X), 2, w=self.w[idx], n_init=N_INIT, seed=(self.seed * 1000003 + zlib.crc32(path.encode())) % 2 ** 31)
                if 0 < lab.sum() < len(lab):
                    for k in (0, 1):
                        self._put(path + str(k), idx[lab == k], C[k])
                    self.kid[path] = (path + "0", path + "1")
        return self.kid[path]

    def _key(self, path, limit):
        """Groups that break the 5% rule first, most weight outside the limit first; then by summed squared gap."""
        o, s = self.outside(path, limit); idx, _, g = self.nodes[path]
        return (0, -o, path) if s > SHARE else (1, -(self.w[idx] * g ** 2).sum(), path)

    def grow(self, limit, number=None):
        """Leaves of the tree: split until no group breaks the rule. number: stop at (or go on to) this many types."""
        heap = [self._key("r", limit)]; done = []
        while heap:
            if (heap[0][0] == 1) if number is None else (len(heap) + len(done) >= number):
                break
            p = heapq.heappop(heap)[2]; k = self.split(p)
            if k is None:
                done.append(p); continue
            for c in k:
                heapq.heappush(heap, self._key(c, limit))
        return done + [h[2] for h in heap]

    def types(self, limit, number=None):
        """Average shapes, largest group first."""
        L = self.grow(limit, number); W = np.array([self.w[self.nodes[p][0]].sum() for p in L]); return np.array([self.nodes[L[i]][1] for i in np.argsort(-W, kind="stable")])


def nearest(X, C, chunk=4000):
    """Nearest type of every shape -> type, mirrored, gap, gap to the second nearest (inf with one type)."""
    n = X.shape[1] // 2; m = len(X); lab = np.zeros(m, int); flip = np.zeros(m, bool); g1 = np.zeros(m); g2 = np.full(m, np.inf); cc = (C ** 2).sum(1); r = np.arange(chunk)
    for s in range(0, m, chunk):
        Z = X[s:s + chunk]; q = r[:len(Z)]; y = Z[:, n:] @ C[:, n:].T; D = np.maximum((Z ** 2).sum(1)[:, None] + cc - 2 * (Z[:, :n] @ C[:, :n].T + np.abs(y)), 0)
        i = D.argmin(1); lab[s:s + chunk] = i; flip[s:s + chunk] = y[q, i] < 0; g1[s:s + chunk] = np.sqrt(D[q, i] / n)
        if len(C) > 1:
            D[q, i] = np.inf; g2[s:s + chunk] = np.sqrt(D.min(1) / n)
    return lab, flip, g1, g2


# ---------------------------------------------------------------- scoring pieces
def together(a, b):
    """Two sortings of the same segments -> ARI, % of pairs together in one that are together in the other (average of
    both directions), and that % by chance."""
    n = len(a); f = lambda c: float((c * (c - 1.0)).sum()); _, ca = np.unique(a, return_counts=True); _, cb = np.unique(b, return_counts=True)
    _, cc = np.unique(np.asarray(a, np.int64) * (int(np.max(b)) + 1) + b, return_counts=True); j, x, y, t = f(cc), f(ca), f(cb), n * (n - 1.0)
    r = lambda u, v: u / v if v else np.nan
    return adjusted_rand_score(a, b), 100 * np.mean([r(j, x), r(j, y)]), 100 * np.mean([x / t, y / t])


def same_route(lab, play, ok, route):
    """lab, play (index into route) per segment; ok[p, q]: play q may be compared with play p. -> per segment the share of
    other plays with this type on the same route (NaN if there are none), and that share among all other plays."""
    M = np.zeros((len(route), int(lab.max()) + 1), np.float32); M[play, lab] = 1; same = (route[:, None] == route) & ok
    n = (ok.astype(np.float32) @ M)[play, lab]; s = (same.astype(np.float32) @ M)[play, lab]
    return np.divide(s, n, out=np.full(len(lab), np.nan), where=n > 0), (same.sum(1) / np.maximum(ok.sum(1), 1))[play]
