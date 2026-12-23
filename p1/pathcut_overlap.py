"""Comparing sortings of the same segments: pairs of segments, matched comparisons, shares of a group that stay together, cores, and
shuffles that keep a player's segments together. (CLAUDE.md, LOG.md 2026-12-22, "overlap")"""
import numpy as np
from numba import njit

BOTH, FIRST, SECOND, NEITHER = 0, 1, 2, 3
GAP_CELL, LEN_CELL = 0.0025, 1.1


# ---------------------------------------------------------------- pairs
@njit(cache=True)
def pairs(yd, player, play, ratio):
    """All pairs i < j (by length) with the longer at most ratio times the shorter, from different players and different plays."""
    o = np.argsort(yd); n = len(o); c = 0
    for fill in (False, True):
        if fill:
            I, J = np.empty(c, np.int64), np.empty(c, np.int64)
        c = 0
        for a in range(n):
            for b in range(a + 1, n):
                i, j = o[a], o[b]
                if yd[j] > ratio * yd[i] + 1e-9:
                    break
                if player[i] != player[j] and play[i] != play[j]:
                    if fill:
                        I[c], J[c] = i, j
                    c += 1
    return I, J


@njit(cache=True)
def pair_gap(Z, I, J):
    """Gap between the shapes of each pair, best rotation and flip (complex rows)."""
    m, n = len(I), Z.shape[1]; q = np.empty(len(Z)); out = np.empty(m)
    for i in range(len(Z)):
        q[i] = (Z[i].real ** 2 + Z[i].imag ** 2).sum()
    for k in range(m):
        i, j = I[k], J[k]; a = b = c = d = 0.0
        for t in range(n):
            u, v = Z[i, t], Z[j, t]; rr, ii, ri, ir = u.real * v.real, u.imag * v.imag, u.real * v.imag, u.imag * v.real
            a += rr + ii; b += ir - ri; c += rr - ii; d += ir + ri
        out[k] = np.sqrt(max(q[i] + q[j] - 2 * np.sqrt(max(a * a + b * b, c * c + d * d)), 0.0) / n)
    return out


def groups(a, b, I, J):
    """Is each pair together in both sortings, only in the first, only in the second, or in neither?"""
    x, y = a[I] == a[J], b[I] == b[J]; return np.where(x, np.where(y, BOTH, FIRST), np.where(y, SECOND, NEITHER))


def cells(gap, yd):
    """Matching cell of a pair: gap in steps of 0.25 points, average length in steps of 10%."""
    return np.floor(gap / GAP_CELL + 1e-9).astype(np.int64) * 1000 + np.floor(np.log(yd) / np.log(LEN_CELL) + 1e-9).astype(np.int64) + 100


def has_match(cell, grp, a, b):
    """Is the pair in a cell where both groups a and b have pairs? Also the cells numbered from 0."""
    u, k = np.unique(cell, return_inverse=True); k = k.ravel(); return ((np.bincount(k[grp == a], minlength=len(u)) > 0) & (np.bincount(k[grp == b], minlength=len(u)) > 0))[k], k


def per_segment(I, J, grp, n):
    """Pair weights that make every segment count the same inside each group: 1/(its pairs there), added for the two segments."""
    c = np.bincount(np.r_[I, J] * 4 + np.r_[grp, grp], minlength=4 * n); return 1.0 / c[I * 4 + grp] + 1.0 / c[J * 4 + grp]


@njit(cache=True)
def tally(y, grp, w, p, q, cell, n_cell, a, b, cnt):
    """Sums for the average of every column of y in the four groups, for every draw of players (cnt: draws x players).
    n_cell 0: plain averages. Else: averages inside cells, put together with cell weights Wa Wb / (Wa + Wb), over cells where
    groups a and b both have pairs. -> draws x 4 x columns x (sum, weight)."""
    m, c = y.shape; D = len(cnt); out = np.zeros((D, 4, c, 2)); K = max(n_cell, 1); S = np.empty((K, 4, c)); W = np.empty((K, 4))
    for d in range(D):
        S[:] = 0; W[:] = 0; r = cnt[d]
        for k in range(m):
            v = w[k] * r[p[k]] * r[q[k]]
            if v > 0:
                e = cell[k] if n_cell else 0; g = grp[k]; W[e, g] += v
                for t in range(c):
                    S[e, g, t] += v * y[k, t]
        for e in range(K):
            if n_cell:
                if W[e, a] <= 0 or W[e, b] <= 0:
                    continue
                h = W[e, a] * W[e, b] / (W[e, a] + W[e, b])
            for g in range(4):
                if W[e, g] > 0:
                    z = h / W[e, g] if n_cell else 1.0
                    for t in range(c):
                        out[d, g, t, 0] += z * S[e, g, t]; out[d, g, t, 1] += z * W[e, g]
    return out


def plain(y, grp, w, p, q, cnt):
    """tally without cells, on sums per two players instead of single pairs (same result, faster)."""
    n = cnt.shape[1]; k = (p * n + q) * 4 + grp; u, i = np.unique(k, return_inverse=True); i = i.ravel(); W = np.bincount(i, w); Y = np.column_stack([np.bincount(i, w * c) / W for c in y.T]); return tally(Y, u % 4, W, u // 4 // n, u // 4 % n, np.zeros(len(u), int), 0, BOTH, NEITHER, cnt)


# ---------------------------------------------------------------- one segment's group in two sortings
def kept(a, b, w):
    """Per segment: the share (weights w, itself left out) of its group in sorting a that is still with it in sorting b, and that
    share by chance (its type's share of everything in b). NaN for a segment alone in its type."""
    n = int(b.max()) + 1; T = np.bincount(a * n + b, w, minlength=(int(a.max()) + 1) * n).reshape(-1, n); A, B = T.sum(1), T.sum(0); alone = np.bincount(a)[a] == 1
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(alone, np.nan, np.maximum(T[a, b] - w, 0) / (A[a] - w))
    return k, (B[b] - w) / (w.sum() - w)


@njit(cache=True)
def matched_diff(y, hi, cell, n_cell, player, cnt):
    """Average y of the rows with hi minus the others inside cells (weights Wa Wb / (Wa + Wb)), for every draw; and the rows used."""
    D = len(cnt); out = np.empty(D); used = 0
    for d in range(D):
        S = np.zeros((n_cell, 2)); W = np.zeros((n_cell, 2))
        for k in range(len(y)):
            v = cnt[d, player[k]]; h = 1 if hi[k] else 0; S[cell[k], h] += v * y[k]; W[cell[k], h] += v
        s = t = 0.0
        for c in range(n_cell):
            if W[c, 0] > 0 and W[c, 1] > 0:
                h = W[c, 0] * W[c, 1] / (W[c, 0] + W[c, 1]); s += h * (S[c, 1] / W[c, 1] - S[c, 0] / W[c, 0]); t += h
                if d == 0:
                    used += int(W[c, 0] + W[c, 1])
        out[d] = s / t if t > 0 else np.nan
    return out, used


# ---------------------------------------------------------------- cores
def cores(labels, player, min_players=10):
    """labels: sortings x segments. Core = segments sharing a type in every sorting. -> core of each segment (largest first), its
    size, its players, and whether it has at least min_players."""
    k = np.unique(np.asarray(labels).T, axis=0, return_inverse=True)[1].ravel(); n = np.bincount(k); o = np.argsort(-n, kind="stable"); new = np.empty(len(n), int); new[o] = np.arange(len(n)); k = new[k]
    pl = np.bincount(np.unique(np.c_[k, player], axis=0)[:, 0]); return k, n[o], pl, pl >= min_players


def shuffle_in(lab, group, rng):
    """The same labels in random order inside each group."""
    out = lab.copy()
    for g in np.unique(group):
        i = np.flatnonzero(group == g); out[i] = lab[rng.permutation(i)]
    return out


# ---------------------------------------------------------------- pieces of a type
@njit(cache=True)
def _lay(size, first, target, seed):
    """Per stratum s: blocks first[s] to first[s + 1] in random order, laid along pieces of the target sizes (random order too)."""
    np.random.seed(seed); out = np.empty(len(size), np.int64); K = target.shape[1]
    for s in range(len(first) - 1):
        o = np.random.permutation(first[s + 1] - first[s]) + first[s]; t = np.random.permutation(K); at = 0.0; k = 0; end = target[s, t[0]]
        for b in o:
            mid = at + size[b] / 2; at += size[b]
            while mid >= end and k < K - 1:
                k += 1; end += target[s, t[k]]
            out[b] = t[k]
    return out


class Shuffle:
    """Random pieces of about the same sizes inside each stratum; a block (rows that must stay together) is never cut up."""

    def __init__(self, piece, block, stratum):
        u, self.of = np.unique(np.c_[stratum, block], axis=0, return_inverse=True); self.of = self.of.ravel(); _, s = np.unique(u[:, 0], return_inverse=True); _, r = np.unique(stratum, return_inverse=True); K = int(piece.max()) + 1
        self.size = np.bincount(self.of).astype(float); self.first = np.r_[0, np.cumsum(np.bincount(s.ravel()))]; self.target = np.bincount(r.ravel() * K + piece, minlength=(int(r.max()) + 1) * K).reshape(-1, K).astype(float)

    def __call__(self, rng):
        return _lay(self.size, self.first, self.target, int(rng.integers(2 ** 31)))[self.of]


def explained(piece, y=None, code=None, sq=None):
    """Share of the variation between segments that knowing the piece explains (0 to 1). y: numbers; code: categories; sq: squared gaps."""
    n = len(piece); K = int(piece.max()) + 1; c = np.bincount(piece, minlength=K).astype(float); u = c > 0
    if y is not None:
        t = ((y - y.mean()) ** 2).sum(); m = np.bincount(piece, y, minlength=K)[u] / c[u]; return float((c[u] * (m - y.mean()) ** 2).sum() / t) if t > 0 else np.nan
    if code is not None:
        T = np.bincount(piece * (int(code.max()) + 1) + code, minlength=K * (int(code.max()) + 1)).reshape(K, -1).astype(float); t = n - (T.sum(0) ** 2).sum() / n; return float(1 - (n - ((T ** 2).sum(1)[u] / c[u]).sum()) / t) if t > 1e-9 else np.nan
    E = np.zeros((n, K)); E[np.arange(n), piece] = 1; t = sq.sum() / n; return float(1 - ((E * (sq @ E)).sum(0)[u] / c[u]).sum() / t) if t > 0 else np.nan


def enough(piece, player, stratum, least):
    """Rows left when every piece has at least `least` players and every stratum at least two pieces. Repeats until nothing changes."""
    keep = np.ones(len(piece), bool)
    while keep.any():
        i = np.flatnonzero(keep); pl = np.unique(np.c_[piece[i], player[i]], axis=0)[:, 0]; good = np.bincount(pl, minlength=piece.max() + 1) >= least; ps = np.unique(np.c_[stratum[i], piece[i]][good[piece[i]]], axis=0)
        s, c = np.unique(ps[:, 0], return_counts=True) if len(ps) else (np.array([], int), np.array([], int)); new = keep & good[piece] & np.isin(stratum, s[c > 1])
        if (new == keep).all():
            break
        keep = new
    return keep
