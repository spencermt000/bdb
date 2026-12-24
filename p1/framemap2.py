"""Frame map, round 2: cut-off pieces are kept (LOG.md, 2026-12-23). Count up = type and frames so far. Fill in = type, position, length, with an estimated length for a cut-off piece."""
import numpy as np

from . import framemap as F, together as G

LEAST, SHORTEST = 20, 6
VERSIONS = {"count": "Count up", "fill": "Fill in", "old": "Old B9"}
AS = {"count": "B6", "fill": "B9", "old": "B9"}             # which kind of Space each version is


def so_far(P, S):
    """Frames so far in the piece, from relative position and log length (the frames themselves). nan when held."""
    return np.rint(P * np.exp(S))


def finished(T, P, S, O, keep):
    """Every finished piece once: per layer (type, frames, row of its last frame). keep: rows that may count."""
    out = []
    for j in range(3): i = np.flatnonzero(keep & ~O[:, j] & (T[:, j] > 0) & (T[:, j] != (F.HELD if j == 2 else -1)) & (P[:, j] > 1 - 1e-4)); out.append((T[i, j].astype(int), np.rint(np.exp(S[i, j])).astype(int), i))
    return out


class Lengths:
    """How long pieces of a type last, from finished ones."""

    def __init__(self, types, frames, D, least=LEAST):
        self.D, self.least, self.memo, self.by = D, least, {}, [np.sort(np.asarray(frames)[np.asarray(types) == t + 1]) for t in range(len(D))]; self.all = np.sort(np.asarray(frames)); self.near = np.argsort(D + np.where(np.eye(len(D)) > 0, -1, 0), 1, kind="stable")

    def of(self, t, e):
        """Type t (from 1), e frames so far -> middle length, 10%, 90%, pieces used, types used, how far the farthest type is."""
        k = (int(t), int(e))
        if k not in self.memo:
            got, n, u = [], 0, 0
            for q in self.near[k[0] - 1]:
                b = self.by[q]; b = b[np.searchsorted(b, k[1]):]; u += 1
                if len(b): got.append(b); n += len(b); far = float(self.D[k[0] - 1, q])
                if n >= self.least: break
            self.memo[k] = (*(float(v) for v in np.quantile(np.concatenate(got), (.5, .1, .9))), n, u, far) if n else (float(k[1]),) * 3 + (0, 0, np.nan)
        return self.memo[k]


def fill(T, P, S, O, tables):
    """-> position and log length with cut-off pieces filled in, and (rows of the last frames, layer, estimate) of every piece filled."""
    P2, S2, C = P.copy(), S.copy(), so_far(P, S); L = []
    for j in range(3):
        i = np.flatnonzero(O[:, j] & (T[:, j] > 0) & ~np.isnan(S[:, j]))
        if not len(i): L.append(np.zeros((0, 6))); continue
        e = np.rint(np.exp(S[i, j])).astype(int); k, back = np.unique(np.c_[T[i, j], e], axis=0, return_inverse=True); est = np.array([tables[j].of(*q) for q in k])[back.ravel()]; P2[i, j] = C[i, j] / est[:, 0]; S2[i, j] = np.log(est[:, 0]); L.append(np.c_[i, est[:, :5]])
    return P2, S2, L


def values2(T, P, S, O, tables):
    """The three versions of the same frames: name -> (T, P, S). For count up, P holds the log of the frames so far."""
    P2, S2, L = fill(T, P, S, O, tables)
    with np.errstate(divide="ignore", invalid="ignore"): c = np.log(so_far(P, S))
    return {"count": (T, c.astype(np.float32), S), "fill": (T, P2.astype(np.float32), S2.astype(np.float32)), "old": (T, P, S)}, L


def apart(a, b, n):
    """Distance between two shifts around a stretch of n frames."""
    d = np.abs(a - b) % n; return np.minimum(d, n - d)


def far_shifts(n, rng):
    """Shifts of path, speed, angle (path stays): every two at least a quarter of the stretch apart."""
    if n < 4: return 0, 0, 0
    q = int(np.ceil(n / 4)); a = int(rng.integers(q, n - q + 1)); ok = np.arange(n); ok = ok[(apart(ok, 0, n) >= q) & (apart(ok, a, n) >= q)]
    if not len(ok): ok = np.arange(n); d = np.minimum(apart(ok, 0, n), apart(ok, a, n)); ok = ok[d == d.max()]
    return 0, a, int(rng.choice(ok))


def close(j, D, both=None):
    """Which types count as close: path gap at most 4%, speed within both limits (both: the two gaps), angle touching."""
    return D <= 4 + 1e-9 if j == 0 else ((both[0] <= 12.5 + 1e-9) & (both[1] <= 1.25 + 1e-9) if j == 1 else D <= 1 + 1e-9)


def survival(e, L, cut):
    """Kaplan-Meier: middle length of pieces that lasted at least e frames. L: frames, cut: True = cut off after L frames. inf: over half are still going at the longest."""
    L, cut = np.asarray(L), np.asarray(cut); m = L >= e; L, cut = L[m], cut[m]; s = 1.
    for v in np.unique(L[~cut]):
        s *= 1 - ((L == v) & ~cut).sum() / (L >= v).sum()
        if s <= .5: return float(v)
    return np.inf


def too_short(edges, share, luck, line=.5):
    """First edge from which every group reaches the line and beats luck. None if the last one doesn't."""
    ok = (np.asarray(share) >= line) & (np.asarray(share) > np.asarray(luck)); k = len(ok)
    while k and ok[k - 1]: k -= 1
    return None if k == len(ok) else int(edges[k])
