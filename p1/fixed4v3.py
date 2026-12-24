"""Layer 4, round 3: net speed change as a sixth feature, and measures of direction and shape (LOG.md, 2026-12-23). The parts without files."""
import numpy as np

from . import fixed4 as F, fixed4v2 as V

NET = "net speed change"
ALL = (*F.NAMES, NET)                                       # columns of the scaled numbers here: round 1's 11, then the new one
UNITS = (*F.UNITS, "yd/s")
CLEAR, LINES, SHAPES = .4, (.1, .2), ("neither", "steady", "rise and fall", "dip")


def columns(v):
    return [j for j, n in enumerate(ALL) if n in V.CORE or (v == "E" and n == NET)]


def weights(v):
    """Same weight for every feature in E or C (C, C like E), 0 for the others."""
    w = np.zeros(len(ALL)); w[columns(v)] = 1 / len(columns(v)); return w


# ---------------------------------------------------------------- the new feature
def net(P):
    """Last minus first speed of each piece (pieces x 5 x 4)."""
    return P[:, 4, 2] - P[:, 0, 2]


def signed_log(v, floor):
    return np.sign(v) * np.log1p(np.abs(v) / floor)


def fit_net(v, w, floor):
    u = signed_log(v, floor); lo, hi = F.quantile(u, w, F.CAPS); u = np.clip(u, lo, hi); w = w / w.sum(); return {"floor": float(floor), "low": float(lo), "high": float(hi), "sd": float(np.sqrt(w @ (u - w @ u) ** 2))}


def scaled(R, v, sc, sn):
    """Round 1's 11 scaled features and the net speed change, whose 0 stays 0."""
    return np.c_[F.scaled(R, sc), np.clip(signed_log(v, sn["floor"]), sn["low"], sn["high"]) / sn["sd"]]


# ---------------------------------------------------------------- direction and shape: measures only
def turning_back(S):
    """How far the 5 speeds go above both ends, and under both ends."""
    a, b = S[:, 0], S[:, 4]; return S.max(1) - np.maximum(a, b), np.minimum(a, b) - S.min(1)


def shape(S, line=LINES[0]):
    """0 neither, 1 steady change, 2 rise and fall, 3 dip (the larger one, if both)."""
    up, dn = turning_back(S); big = np.maximum(up, dn); return np.where(big >= line - 1e-12, np.where(up >= dn, 2, 3), np.where(np.abs(S[:, 4] - S[:, 0]) >= CLEAR - 1e-12, 1, 0))


def rarer(lab, a, b, w):
    """Of the pieces in a or b (two marks): % with the rarer one in its type, and % when types are ignored."""
    x, y = np.bincount(lab, w * a), np.bincount(lab, w * b); t = x.sum() + y.sum(); return (100 * np.minimum(x, y).sum() / t, 100 * min(x.sum(), y.sum()) / t) if t > 0 else (np.nan, np.nan)


def mixing(lab, a, b, w):
    """% of all pieces in types that mix: the rarer mark holds at least half of its share over all marked pieces."""
    x, y = np.bincount(lab, w * a), np.bincount(lab, w * b); t = x + y; r = min(x.sum(), y.sum()) / t.sum(); m = (t > 0) & (np.minimum(x, y) >= r / 2 * t); return 100 * np.bincount(lab, w)[m].sum() / w.sum()


def shuffled(kind, rng):
    """Row numbers in random order, only swapped inside the same kind (position in games or combine). These share one weight, so the weighted shares stay the same."""
    o = np.argsort(kind, kind="stable"); r = np.empty(len(o), int); r[o] = np.lexsort((rng.random(len(o)), kind)); return r


def outside(Z, A, f, limit):
    """Pieces outside the limit: rows, gap, and each feature's part of the squared gap (adds up to 1); and the gap if that feature fit perfectly."""
    lab, g = F.nearest(F.stretched(Z, f), A)[:2]; i = np.flatnonzero(g > limit); d = (F.stretched(Z[i], f) - A[lab[i]]) ** 2; s = d.sum(1, keepdims=True); return i, g, d / s, np.sqrt(np.maximum(s - d, 0))
