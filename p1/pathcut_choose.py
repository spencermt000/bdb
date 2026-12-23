"""Comparing whole paths by the types of their segments: player groups, matching segments, path scores, and the two checks.
(CLAUDE.md, LOG.md 2026-12-22, "choose")"""
import numpy as np
from numba import njit, prange

GROUPS = 10


# ---------------------------------------------------------------- players and versions
def player_groups(pos, rng, k=GROUPS):
    """One row per player -> group 0 to k - 1, every position spread evenly."""
    out = np.empty(len(pos), int); at = 0
    for p in sorted(set(pos)):
        i = rng.permutation(np.flatnonzero(pos == p)); out[i] = (np.arange(len(i)) + at) % k; at += len(i)
    return out


def versions(k=GROUPS):
    """Groups left out in every version: () first, then one, then two. And the version for two players' groups (k = no group)."""
    v = [(), *((a,) for a in range(k)), *((a, b) for a in range(k) for b in range(a + 1, k))]; at = {x: i for i, x in enumerate(v)}
    return v, np.array([[at[tuple(sorted({a, b} - {k}))] for b in range(k + 1)] for a in range(k + 1)])


# ---------------------------------------------------------------- pairs of segments and paths
@njit(cache=True)
def _gap(Z, q, i, j):
    a = b = c = d = 0.0
    for t in range(Z.shape[1]):
        u, v = Z[i, t], Z[j, t]; rr, ii, ri, ir = u.real * v.real, u.imag * v.imag, u.real * v.imag, u.imag * v.real; a += rr + ii; b += ir - ri; c += rr - ii; d += ir + ri
    return np.sqrt(max(q[i] + q[j] - 2 * np.sqrt(max(a * a + b * b, c * c + d * d)), 0.0) / Z.shape[1])


@njit(cache=True)
def _power(Z):
    q = np.empty(len(Z))
    for i in range(len(Z)):
        q[i] = (Z[i].real ** 2 + Z[i].imag ** 2).sum()
    return q


@njit(cache=True)
def _closest(M, na, nb, ja, jb):
    for x in range(na):
        ja[x] = 0
        for y in range(nb):
            if M[x, y] < M[x, ja[x]]:
                ja[x] = y
    for y in range(nb):
        jb[y] = 0
        for x in range(na):
            if M[x, y] < M[jb[y], y]:
                jb[y] = x


@njit(parallel=True, cache=True)
def path_scores(off, Z, yd, group, ver, lab, dist, ok):
    """Every two paths with ok: each segment with its most similar one in the other path (shape gap), both directions.
    lab: sets x versions x segments; dist: sets x versions x types x types. -> paths x paths x (per set: share with a different type,
    distance between types, first type different, first type distance; then shape gap, lengths and number). Lower = closer."""
    n = len(off) - 1; S = len(lab); out = np.full((4 * S + 2, n, n), np.nan, np.float32); q = _power(Z); top = 0
    for a in range(n):
        top = max(top, off[a + 1] - off[a])
    for a in prange(n):
        M = np.empty((top, top)); H = np.empty((top, top)); ja = np.empty(top, np.int64); jb = np.empty(top, np.int64); v = np.empty(4 * S + 2)
        for b in range(a):
            if not ok[a, b]:
                continue
            na, nb = off[a + 1] - off[a], off[b + 1] - off[b]; w = ver[group[a], group[b]]; v[:] = 0
            for x in range(na):
                for y in range(nb):
                    M[x, y] = _gap(Z, q, off[a] + x, off[b] + y); H[x, y] = abs(np.log(yd[off[a] + x] / yd[off[b] + y]))
            _closest(M, na, nb, ja, jb)
            for k in range(na + nb):
                x, y = (k, ja[k]) if k < na else (jb[k - na], k - na); i, j = off[a] + x, off[b] + y; v[4 * S] += M[x, y]
                for s in range(S):
                    t, u = lab[s, w, i], lab[s, w, j]; v[4 * s] += t != u; v[4 * s + 1] += dist[s, w, t, u]
            _closest(H, na, nb, ja, jb)
            for k in range(na + nb):
                v[4 * S + 1] += H[k, ja[k]] if k < na else H[jb[k - na], k - na]
            for s in range(S):
                t, u = lab[s, w, off[a]], lab[s, w, off[b]]; v[4 * s] /= na + nb; v[4 * s + 1] /= na + nb; v[4 * s + 2] = t != u; v[4 * s + 3] = dist[s, w, t, u]
            v[4 * S] /= na + nb; v[4 * S + 1] = v[4 * S + 1] / (na + nb) + abs(np.log(na / nb))
            for k in range(len(v)):
                out[k, a, b] = out[k, b, a] = np.round(v[k], 6)
    return out


@njit(cache=True)
def match_rows(I, J, off, Z, yd, group, ver, lab, dist):
    """All matches of the path pairs I, J -> pair, from path (0 or 1), segment and matched segment (place in their paths), shape gap,
    length difference (yd), and per set: same type, distance between types."""
    q = _power(Z); c = 0
    for k in range(len(I)):
        c += off[I[k] + 1] - off[I[k]] + off[J[k] + 1] - off[J[k]]
    A = np.empty((c, 4), np.int32); F = np.empty((c, 2 + 2 * len(lab)), np.float32); c = 0
    for k in range(len(I)):
        for side in range(2):
            a, b = (I[k], J[k]) if side == 0 else (J[k], I[k]); w = ver[group[a], group[b]]
            for x in range(off[a], off[a + 1]):
                best = np.inf; y = off[b]
                for z in range(off[b], off[b + 1]):
                    g = _gap(Z, q, x, z)
                    if g < best:
                        best = g; y = z
                A[c, 0], A[c, 1], A[c, 2], A[c, 3] = k, side, x - off[a], y - off[b]; F[c, 0] = best; F[c, 1] = abs(yd[x] - yd[y])
                for s in range(len(lab)):
                    F[c, 2 + 2 * s] = lab[s, w, x] == lab[s, w, y]; F[c, 3 + 2 * s] = dist[s, w, lab[s, w, x], lab[s, w, y]]
                c += 1
    return A, F


# ---------------------------------------------------------------- order
@njit(cache=True)
def _next(s):
    s = (s + np.uint64(0x9E3779B97F4A7C15)); z = s; z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); return s, z ^ (z >> np.uint64(31))


@njit(cache=True)
def other_order(n, seed):
    """A random order of 0 to n - 1 that is never the real one (n of 2 or more)."""
    s = np.uint64(seed); o = np.arange(n); real = True
    while real:
        for k in range(n - 1, 0, -1):
            s, z = _next(s); r = int(z % np.uint64(k + 1)); o[k], o[r] = o[r], o[k]
        for k in range(n):
            if o[k] != k:
                real = False; break
    return o


@njit(parallel=True, cache=True)
def ordered_scores(off, Z, yd, group, ver, lab, dist, ok, how, seed):
    """Paths with the same number of segments, first with first and so on. how 0: real order; 1: one path of the pair shuffled; 2: shuffled
    but its last segment kept in place. -> paths x paths x (per set: share with a different type, distance; shape gap; lengths)."""
    n = len(off) - 1; S = len(lab); out = np.full((2 * S + 2, n, n), np.nan, np.float32); q = _power(Z)
    for a in prange(n):
        v = np.empty(2 * S + 2)
        for b in range(a):
            m = off[a + 1] - off[a]
            if not ok[a, b] or m != off[b + 1] - off[b] or m < (3 if how == 2 else 2):
                continue
            w = ver[group[a], group[b]]; v[:] = 0; o = np.arange(m)
            if how:
                o[:m - (how == 2)] = other_order(m - (how == 2), (a * 4000037 + b) * 1009 + seed)
            for x in range(m):
                i, j = off[a] + x, off[b] + o[x]; v[2 * S] += _gap(Z, q, i, j); v[2 * S + 1] += abs(np.log(yd[i] / yd[j]))
                for s in range(S):
                    t, u = lab[s, w, i], lab[s, w, j]; v[2 * s] += t != u; v[2 * s + 1] += dist[s, w, t, u]
            for k in range(len(v)):
                out[k, a, b] = out[k, b, a] = np.round(v[k] / m, 6)
    return out


# ---------------------------------------------------------------- the two checks
@njit(parallel=True, cache=True)
def checks(S, label, ok, player, cnt, top=10, least=50, least_same=5):
    """S: paths x paths, lower = closer. cnt: players x draws. Per path and draw: how often a same-label partner is closer than a
    different-label one (ties half); share of the `top` closest with the same label (ties shared out); that share by chance. NaN if not possible."""
    n, D = len(S), cnt.shape[1]; A = np.full((3, n, D), np.nan, np.float32)
    for i in prange(n):
        c = 0; k = 0
        for j in range(n):
            if ok[i, j]:
                c += 1; k += label[i] == label[j]
        if k == 0 or k == c:
            continue
        idx = np.empty(c, np.int64); val = np.empty(c, np.float32); c = 0
        for j in range(n):
            if ok[i, j]:
                idx[c] = j; val[c] = S[i, j]; c += 1
        o = np.argsort(val); T1, T0 = np.zeros(D), np.zeros(D)
        for j in idx:
            if label[j] == label[i]:
                T1 += cnt[player[j]]
            else:
                T0 += cnt[player[j]]
        two = c >= least and k >= least_same; auc = np.zeros(D); far = T0.copy(); rem = np.full(D, float(top)); hit = np.zeros(D); e = 0; g1, g0 = np.zeros(D), np.zeros(D); live = two
        while e < c:
            g1[:] = 0; g0[:] = 0; x = val[o[e]]
            while e < c and val[o[e]] == x:
                j = idx[o[e]]; w = cnt[player[j]]
                if label[j] == label[i]:
                    for d in range(D):
                        g1[d] += w[d]
                else:
                    for d in range(D):
                        g0[d] += w[d]
                e += 1
            for d in range(D):
                far[d] -= g0[d]; auc[d] += g1[d] * (far[d] + .5 * g0[d])
            if live:
                live = False
                for d in range(D):
                    w_ = g1[d] + g0[d]
                    if rem[d] > 0:
                        if w_ > 0:
                            t = min(rem[d], w_); hit[d] += t * g1[d] / w_; rem[d] -= t
                        live = live or rem[d] > 0
        for d in range(D):
            if T1[d] > 0 and T0[d] > 0:
                A[0, i, d] = auc[d] / (T1[d] * T0[d])
            if two and rem[d] < top and T1[d] + T0[d] > 0:
                A[1, i, d] = hit[d] / (top - rem[d]); A[2, i, d] = T1[d] / (T1[d] + T0[d])
    return A


def average(A, w):
    """A: paths x draws, w: weights of the same shape -> average over the paths that have a value, per draw."""
    m = np.isfinite(A); s = (w * m).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.where(m, A, 0) * w).sum(0) / s


def one_vote(S, label, player, cnt, repeat):
    """Average score per draw with one vote per (player, label) that has a repeat. repeat(i, j) pairs: repeat[i, j] True; the others are the same
    paths against other players with the same label (every other player's paths averaged first). -> (sum and votes for the repeats, sum and votes
    for the others) per draw, votes, pairs."""
    A = np.zeros(cnt.shape[1]); B = A.copy(); W = A.copy(); WB = A.copy(); votes = pairs = 0
    for p, l in sorted({(p, l) for p, l in zip(player, label)}):
        i = np.flatnonzero((player == p) & (label == l)); r = repeat[np.ix_(i, i)]
        if not r.any():
            continue
        votes += 1; pairs += int(np.triu(r | r.T, 1).sum()); a = i[r.any(1)]; w = cnt[p]; A += w * np.nanmean(S[np.ix_(i, i)][r]); W += w; q = np.flatnonzero((label == l) & (player != p)); u = np.unique(player[q]); m = [(x, S[np.ix_(a, q[player[q] == x])]) for x in u]; m = [(x, np.nanmean(y)) for x, y in m if np.isfinite(y).any()]
        if m:
            c = cnt[[x for x, _ in m]]; s = c.sum(0); g = s > 0; B[g] += (w * (c * np.array([y for _, y in m])[:, None]).sum(0))[g] / s[g]; WB[g] += w[g]
    return np.array([A, W, B, WB]), votes, pairs
