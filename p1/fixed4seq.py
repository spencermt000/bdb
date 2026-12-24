"""Layer 4, analysis 2: gaps between whole plays, piece by piece, and how often the same label is closer (LOG.md, 2026-12-23). No files here.

A set of plays = offsets, number of pieces, one code per piece (0 = still or no type), and maybe numbers per piece."""
import numpy as np
from numba import njit, prange


# ---------------------------------------------------------------- gaps between codes
def with_still(D, p, largest=False):
    """Gaps between types -> the same with group 0 in front. Its gap to every type: the average gap between two random pieces of different types.

    p: share of each type. largest: the largest gap between two types instead."""
    D = np.asarray(D, float); w = np.outer(p, p); np.fill_diagonal(w, 0); c = D.max() if largest else (w * D).sum() / w.sum(); G = np.full((len(D) + 1,) * 2, c); G[1:, 1:] = D; G[0, 0] = 0; return G, float(c)


def equal_groups(v, w, k):
    """k groups with the same weight each -> borders (k - 1) and the average of every group."""
    o = np.argsort(v, kind="stable"); c = np.cumsum(w[o]) / w.sum(); b = v[o][np.searchsorted(c, np.arange(1, k) / k + 1e-9, "right")]; g = np.digitize(v, b); return b, np.bincount(g, w * v, k) / np.bincount(g, w, k)


# ---------------------------------------------------------------- gap between two plays
@njit(cache=True)
def _next(s):
    s = s + np.uint64(0x9E3779B97F4A7C15); z = s; z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); return s, z ^ (z >> np.uint64(31))


@njit(cache=True)
def _order(n, seed):
    """Random order of 0 to n - 1 (the real one can come up)."""
    s = np.uint64(seed); o = np.arange(n)
    for k in range(n - 1, 0, -1):
        s, z = _next(s); r = int(z % np.uint64(k + 1)); t = o[k]; o[k] = o[r]; o[r] = t
    return o


@njit(cache=True)
def _cost(i, j, ca, cb, G, Xa, Xb):
    a, b = ca[i], cb[j]
    if Xa.shape[1] == 0 or a == 0 or b == 0:
        return G[a, b]
    s = 0.0
    for k in range(Xa.shape[1]):
        s += (Xa[i, k] - Xb[j, k]) ** 2
    return np.sqrt(s)


@njit(cache=True)
def _slip(M, n):
    """Average gap when piece k may meet k - 1, k or k + 1. Straight steps count twice, so the weights always add up to 2n."""
    T = np.full((n, n), np.inf)
    for x in range(n):
        for y in range(max(0, x - 1), min(n, x + 2)):
            if x == 0 and y == 0:
                T[0, 0] = 2 * M[0, 0]; continue
            v = np.inf
            if x and y: v = T[x - 1, y - 1] + 2 * M[x, y]
            if x: v = min(v, T[x - 1, y] + M[x, y])
            if y: v = min(v, T[x, y - 1] + M[x, y])
            T[x, y] = v
    return T[n - 1, n - 1] / (2 * n)


@njit(cache=True)
def _cheapest(M, n):
    """Average gap of the cheapest way to pair all pieces, order ignored (Hungarian method)."""
    u, v = np.zeros(n + 1), np.zeros(n + 1); p, way = np.zeros(n + 1, np.int64), np.zeros(n + 1, np.int64)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; low = np.full(n + 1, np.inf); used = np.zeros(n + 1, np.bool_)
        while True:
            used[j0] = True; i0 = p[j0]; d = np.inf; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    c = M[i0 - 1, j - 1] - u[i0] - v[j]
                    if c < low[j]: low[j] = c; way[j] = j0
                    if low[j] < d: d = low[j]; j1 = j
            for j in range(n + 1):
                if used[j]: u[p[j]] += d; v[j] -= d
                else: low[j] -= d
            j0 = j1
            if p[j0] == 0: break
        while j0:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
    s = 0.0
    for j in range(1, n + 1): s += M[p[j] - 1, j - 1]
    return s / n


STRICT, SLIP, CHEAPEST, SHARES = range(4)


@njit(parallel=True, cache=True)
def gaps(oa, na, ca, Xa, ob, nb, cb, Xb, G, ok, how, seed=0, first=0, last=10 ** 6):
    """Plays x plays: gap over the pieces first to last (not included) that both have. seed > 0: the second play's pieces in random order. Blank where not ok."""
    N = len(oa); D = np.full((N, N), np.nan, np.float32)
    for i in prange(N):
        for j in range(N):
            if not ok[i, j]: continue
            n = min(na[i], nb[j], last) - first
            if n < 1: continue
            p, q = oa[i] + first, ob[j] + first; o = _order(n, seed * 1000003 + i * 4000037 + j) if seed else np.arange(n)
            if how == STRICT:
                s = 0.0
                for k in range(n): s += _cost(p + k, q + o[k], ca, cb, G, Xa, Xb)
                D[i, j] = np.round(s / n, 6)
            elif how == SHARES:
                c = np.zeros(len(G))
                for k in range(n): c[ca[p + k]] += 1; c[cb[q + k]] -= 1
                D[i, j] = np.round(np.abs(c).sum() / (2 * n), 6)
            else:
                M = np.empty((n, n))
                for x in range(n):
                    for y in range(n): M[x, y] = _cost(p + x, q + o[y], ca, cb, G, Xa, Xb) if how == CHEAPEST or abs(x - y) < 2 else np.inf
                D[i, j] = np.round(_slip(M, n) if how == SLIP else _cheapest(M, n), 6)
    return D


def together(*D):
    """Equal parts of several distances: each divided by its average over the compared pairs."""
    return sum(d / np.nanmean(d, dtype=float) for d in D).astype(np.float32)


# ---------------------------------------------------------------- the test
def similar(n, share=.8):
    """The shorter one has at least this share of the longer one."""
    n = np.asarray(n, float); return np.minimum.outer(n, n) >= share * np.maximum.outer(n, n) - 1e-9


def scored(ok, label, player, least=20, players=5):
    """Plays with enough partners, and same-label partners from enough players."""
    out = np.zeros(len(ok), bool)
    for i in range(len(ok)):
        q = ok[i]; s = q & (label == label[i]); out[i] = q.sum() >= least and s.sum() < q.sum() and len(np.unique(player[s])) >= players
    return out


@njit(parallel=True, cache=True)
def checks(S, label, ok, use, player, cnt, top=10):
    """S: plays x plays, lower = closer. ok: which pairs count (never the same player). cnt: players x draws, how often each player is drawn.

    Per play and draw: how often a same-label partner is closer than a different-label one from a third player (ties half, every partner player the same);
    share of the `top` closest plays with the same label (ties shared out); that share by chance."""
    n, D, P = len(S), cnt.shape[1], len(cnt); A = np.full((3, n, D), np.nan, np.float32)
    for i in prange(n):
        if not use[i]: continue
        c = 0; k1, k0 = np.zeros(P), np.zeros(P)
        for j in range(n):
            if ok[i, j]:
                c += 1
                if label[j] == label[i]: k1[player[j]] += 1
                else: k0[player[j]] += 1
        idx = np.empty(c, np.int64); val = np.empty(c, np.float32); c = 0
        for j in range(n):
            if ok[i, j]: idx[c] = j; val[c] = S[i, j]; c += 1
        T1, T0, T2, H1, H0 = np.zeros(D), np.zeros(D), np.zeros(D), np.zeros(D), np.zeros(D); own = np.zeros(D)
        for p in range(P):
            if k1[p] or k0[p]:
                for d in range(D):
                    v = cnt[p, d]; H1[d] += v * k1[p]; H0[d] += v * k0[p]; T1[d] += v * (k1[p] > 0); T0[d] += v * (k0[p] > 0); T2[d] += v * v * (k1[p] > 0 and k0[p] > 0)
        for x in range(c):
            p = player[idx[x]]
            if label[idx[x]] == label[i] and k0[p]:
                s = 0.0
                for y in range(c):
                    if player[idx[y]] == p and label[idx[y]] != label[i]: s += 1.0 if val[x] < val[y] else .5 if val[x] == val[y] else 0.0
                s /= k1[p] * k0[p]
                for d in range(D): own[d] += cnt[p, d] ** 2 * s
        o = np.argsort(val); far = T0.copy(); auc = np.zeros(D); rem = np.full(D, float(top)); hit = np.zeros(D); e = 0; g1, g0, a1, a0 = np.zeros(D), np.zeros(D), np.zeros(D), np.zeros(D); live = True
        while e < c:
            g1[:] = 0; g0[:] = 0; a1[:] = 0; a0[:] = 0; v = val[o[e]]
            while e < c and val[o[e]] == v:
                j = idx[o[e]]; p = player[j]
                if label[j] == label[i]:
                    w = 1 / k1[p]
                    for d in range(D): g1[d] += cnt[p, d] * w; a1[d] += cnt[p, d]
                else:
                    w = 1 / k0[p]
                    for d in range(D): g0[d] += cnt[p, d] * w; a0[d] += cnt[p, d]
                e += 1
            for d in range(D): far[d] -= g0[d]; auc[d] += g1[d] * (far[d] + .5 * g0[d])
            if live:
                live = False
                for d in range(D):
                    if rem[d] > 0:
                        w = a1[d] + a0[d]
                        if w > 0: t = min(rem[d], w); hit[d] += t * a1[d] / w; rem[d] -= t
                        live = live or rem[d] > 0
        for d in range(D):
            t = T1[d] * T0[d] - T2[d]
            if t > .5: A[0, i, d] = (auc[d] - own[d]) / t
            if rem[d] < top: A[1, i, d] = hit[d] / (top - rem[d]); A[2, i, d] = H1[d] / (H1[d] + H0[d])
    return A


def per_player(A, player, cnt):
    """A: plays x draws. Average inside each player, then over players as often as they are drawn -> one number per draw."""
    m = np.isfinite(A); P = len(cnt); s, k = np.zeros((P, A.shape[1])), np.zeros((P, A.shape[1])); np.add.at(s, player, np.where(m, A, 0)); np.add.at(k, player, m); has = k > 0
    with np.errstate(invalid="ignore", divide="ignore"): return (cnt * np.where(has, s / np.maximum(k, 1), 0)).sum(0) / (cnt * has).sum(0)


def closest_labels(S, label, ok, use, names, top=10):
    """Per scored play: share of each label among its `top` closest (ties shared out), and among all its partners."""
    n, K = len(S), len(names); A, B = np.full((n, K), np.nan), np.full((n, K), np.nan)
    for i in np.flatnonzero(use):
        j = np.flatnonzero(ok[i]); v = S[i, j]; t = np.partition(v, top - 1)[top - 1]; w = np.where(v < t, 1., 0.); e = v == t; w[e] = (top - w.sum()) / e.sum(); A[i] = np.bincount(label[j], w, K) / top; B[i] = np.bincount(label[j], minlength=K) / len(j)
    return A, B
