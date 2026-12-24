"""Angle layer: types from the pieces (LOG.md, 2026-12-23). Two numbers per piece: amount turned (degrees) and slope (deg/s), without side. A = splitting, B = a plain grid."""
import numpy as np

from . import pathcut_types as T, speedshared as H

AMOUNTS, FACTORS, FLAT = (10., 15., 20.), (1.25, 1.5, 2.), 10.
PAIRS = tuple((a, f) for a in AMOUNTS for f in FACTORS)
KINDS = {"A": "splitting", "B": "grid"}
VERSIONS = tuple((k, a, f) for k in KINDS for a, f in PAIRS)
name = lambda v: f"{v[0]}, {v[1]:g}°, x{v[2]:g}"


# ---------------------------------------------------------------- limits
def step(s, factor):
    """Slope on a scale where 1 step = the limit: 10 deg/s for gentle slopes, the factor for steep ones."""
    s = np.asarray(s, float); g = np.log(factor); turn = FLAT / g; return np.where(s <= turn, s / FLAT, turn / FLAT + np.log(np.maximum(s, turn) / turn) / g)


def unstep(u, factor):
    u = np.asarray(u, float); g = np.log(factor); turn = FLAT / g; return np.where(u <= turn / FLAT, u * FLAT, turn * np.exp((u - turn / FLAT) * g))


def near(s, c, factor):
    """Is slope s within the factor of c, or within 10 deg/s?"""
    e = 1e-9; return (np.abs(s - c) <= FLAT + e) | ((s <= c * factor * (1 + e)) & (s * factor * (1 + e) >= c))


def fits(V, C, amount, factor):
    """V, C: matching rows of (amount, slope)."""
    return (np.abs(V[..., 0] - C[..., 0]) <= amount + 1e-9) & near(V[..., 1], C[..., 1], factor)


def scaled(V, amount, factor):
    return np.c_[V[:, 0] / amount, step(V[:, 1], factor)]


# ---------------------------------------------------------------- A. splitting
class Slicer(T.Slicer):
    """The project's splitting rule on the two scaled numbers. Outside = the exact rule."""

    def __init__(self, V, w, amount, factor, seed=0):
        self.V, self.lim = np.asarray(V, float), (amount, factor); self.X = np.ascontiguousarray(scaled(self.V, amount, factor)); self.w = np.asarray(w, float) / np.sum(w); self.seed = seed; self.nodes, self.kid = {}, {}; self.no = np.zeros(2, bool); self._put("r", np.arange(len(V)), self.w @ self.X)

    def _put(self, path, idx, c):
        self.nodes[path] = (idx, c, np.where(fits(self.V[idx], self.back(c), *self.lim), 0., 1.))

    def back(self, c):
        return np.array([c[0] * self.lim[0], float(unstep(c[1], self.lim[1]))])

    def split(self, path):
        if path not in self.kid:
            idx = self.nodes[path][0]; self.kid[path] = None
            if len(idx) > 1:
                C, lab, _, _ = T.mirror_kmeans(self.X[idx], self.no, 2, w=self.w[idx], n_init=T.N_INIT, seed=(self.seed * 1000003 + T.zlib.crc32(path.encode())) % 2 ** 31)
                if 0 < lab.sum() < len(lab):
                    for k in (0, 1): self._put(path + str(k), idx[lab == k], C[k])
                    self.kid[path] = (path + "0", path + "1")
        return self.kid[path]


# ---------------------------------------------------------------- B. grid
def edges(top, amount, factor):
    """Borders and middles of the squares, from 0 to past top (amount, slope)."""
    n = int(top[0] // (2 * amount)) + 1; ea = 2 * amount * np.arange(n + 1); e, mid = [0.], []
    while e[-1] <= top[1]: c = max(e[-1] + FLAT, e[-1] * factor); mid.append(c); e.append(max(c + FLAT, c * factor))
    return ea, ea[:-1] + amount, np.array(e), np.array(mid)


def squares(V, amount, factor):
    """-> the middle (amount, slope) of every row's square."""
    ea, ma, es, ms = edges(V.max(0), amount, factor); return np.c_[ma[np.searchsorted(ea, V[:, 0], "right") - 1], ms[np.searchsorted(es, V[:, 1], "right") - 1]]


# ---------------------------------------------------------------- both
def make(v, V, g, side, seed=0, number=None):
    """v: (kind, amount, factor). V: rows of (amount, slope). -> types (amount, slope), most common first. Positions equal inside each side, sides half each. number: A stops at (or goes on to) this many."""
    kind, a, f = v; w = H.weights(g, side)
    if kind == "A": S = Slicer(V, w, a, f, seed); C = np.array([S.back(S.nodes[p][1]) for p in S.grow(1 / 2, number)])
    else: C = np.unique(squares(V, a, f), axis=0)
    W = np.bincount(give(v, V, C)[0], w, len(C)); return C[np.argsort(-W, kind="stable")]


def give(v, V, C, chunk=20000):
    """-> type of every row (0 = first), does it fit (exact rule), gap to its type, gap to the closest other type. B: its own square if that is a type, else the nearest."""
    kind, a, f = v; X, Y = scaled(V, a, f), scaled(C, a, f); n = len(V); lab, g1, g2 = np.zeros(n, int), np.zeros(n), np.full(n, np.inf); own = np.full(n, -1)
    if kind == "B" and n: to = {tuple(np.round(c, 6)): i for i, c in enumerate(C)}; own = np.array([to.get(tuple(c), -1) for c in np.round(squares(V, a, f), 6)])
    for s in range(0, n, chunk):
        D = ((X[s:s + chunk, None] - Y[None]) ** 2).sum(2); r = np.arange(len(D)); i = np.where(own[s:s + chunk] >= 0, own[s:s + chunk], D.argmin(1)); lab[s:s + chunk] = i; g1[s:s + chunk] = np.sqrt(D[r, i])
        if len(C) > 1: D[r, i] = np.inf; g2[s:s + chunk] = np.sqrt(D.min(1))
    return lab, fits(V, C[lab], a, f), g1, g2


def holding(share, part=.9):
    """How many of the largest types hold this part of the weight."""
    s = np.sort(share)[::-1]; return int(np.searchsorted(np.cumsum(s) / s.sum(), part - 1e-12) + 1)
