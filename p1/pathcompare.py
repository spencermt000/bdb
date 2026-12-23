"""Side analysis (CLAUDE.md): two whole paths compared point by point. Lists of gaps, best-matching stretch, pairs, PCA.

A path is a run of rows in a flat (n, 2) array F. Point 0 is the start; a list begins at point 1. A pair is (ia, ib, n): the
rows of both starts and how many points are compared. A = shorter path, B = longer path, B is the one turned and flipped.
"""
import numpy as np
from numba import njit, prange

STEP = 0.1          # yd between points


def even(P, h):
    """Points spaced h apart -> points exactly STEP apart (what is left at the end, under STEP, is dropped)."""
    s = np.arange(len(P)) * h; g = np.arange(int(np.floor(s[-1] / STEP + 1e-6)) + 1) * STEP
    return np.c_[np.interp(g, s, P[:, 0]), np.interp(g, s, P[:, 1])]


@njit(cache=True)
def _fit(F, ia, ib, n, nf):
    """B's turn (cos, sin) and flip (-1 or 1) with the smallest average squared gap over points 1..nf; of the two flips the
    one with the smaller average gap over 1..n. -> c, s, flip, average gap."""
    best = np.inf; o = (1.0, 0.0, 1.0)
    for f in (1.0, -1.0):
        zr = zi = 0.0
        for k in range(1, nf + 1):
            ax, ay, bx, by = F[ia + k, 0] - F[ia, 0], F[ia + k, 1] - F[ia, 1], F[ib + k, 0] - F[ib, 0], f * (F[ib + k, 1] - F[ib, 1])
            zr += ax * bx + ay * by; zi += ay * bx - ax * by
        r = np.hypot(zr, zi); c, s = (zr / r, zi / r) if r > 1e-12 else (1.0, 0.0); g = 0.0
        for k in range(1, n + 1):
            bx, by = F[ib + k, 0] - F[ib, 0], f * (F[ib + k, 1] - F[ib, 1])
            g += np.hypot(c * bx - s * by - F[ia + k, 0] + F[ia, 0], s * bx + c * by - F[ia + k, 1] + F[ia, 1])
        if g < best - 1e-9:
            best = g; o = (c, s, f)
    return o[0], o[1], o[2], best / n


@njit(cache=True, parallel=True)
def fit(F, ia, ib, n, nf):
    """-> (m, 4): c, s, flip, average gap."""
    out = np.zeros((len(ia), 4))
    for q in prange(len(ia)):
        out[q] = np.array(_fit(F, ia[q], ib[q], n[q], nf[q]))
    return out


@njit(cache=True, parallel=True)
def slide(F, ia, ib, n, m, step):
    """Best-matching stretch: A (n points) along B (m points), every `step` points -> start point on B, average gap, tries."""
    at = np.zeros(len(ia), np.int64); g = np.zeros(len(ia)); t = np.zeros(len(ia), np.int64)
    for q in prange(len(ia)):
        best = np.inf
        for o in range(0, m[q] - n[q] + 1, step):
            x = _fit(F, ia[q], ib[q] + o, n[q], n[q])[3]; t[q] += 1
            if x < best - 1e-9:
                best = x; at[q] = o
        g[q] = best
    return at, g, t


@njit(cache=True, parallel=True)
def lists(F, ia, ib, n, T, ptr, closed):
    """-> flat gap, forward, sideways (B minus A) of every pair; pair q fills ptr[q]:ptr[q + 1]. Forward = A's start-to-end
    line (its farthest point if it ends within `closed` of the start). Sideways > 0 = the side A strays to most."""
    G = np.zeros(ptr[-1]); X = np.zeros(ptr[-1]); Y = np.zeros(ptr[-1])
    for q in prange(len(ia)):
        a, b, c, s, f = ia[q], ib[q], T[q, 0], T[q, 1], T[q, 2]; ex, ey = F[a + n[q], 0] - F[a, 0], F[a + n[q], 1] - F[a, 1]
        if np.hypot(ex, ey) < closed:
            far = -1.0
            for k in range(1, n[q] + 1):
                d = np.hypot(F[a + k, 0] - F[a, 0], F[a + k, 1] - F[a, 1])
                if d > far:
                    far = d; ex, ey = F[a + k, 0] - F[a, 0], F[a + k, 1] - F[a, 1]
        r = max(np.hypot(ex, ey), 1e-12); ex /= r; ey /= r; top = 0.0
        for k in range(1, n[q] + 1):
            d = ex * (F[a + k, 1] - F[a, 1]) - ey * (F[a + k, 0] - F[a, 0])
            if abs(d) > abs(top) + 1e-9:
                top = d
        side = -1.0 if top < 0 else 1.0
        for k in range(1, n[q] + 1):
            bx, by = F[b + k, 0] - F[b, 0], f * (F[b + k, 1] - F[b, 1]); i = ptr[q] + k - 1
            dx, dy = c * bx - s * by - F[a + k, 0] + F[a, 0], s * bx + c * by - F[a + k, 1] + F[a, 1]
            G[i] = np.hypot(dx, dy); X[i] = ex * dx + ey * dy; Y[i] = side * (ex * dy - ey * dx)
    return G, X, Y


def pointer(n):
    return np.r_[0, np.cumsum(n)].astype(np.int64)


def change(G, ptr):
    """How much the gap changes from one point to the next (the gap at the start is 0)."""
    d = np.diff(G, prepend=0.0); d[ptr[:-1]] = G[ptr[:-1]]; return d


def table(G, ptr, width):
    """One row per pair, NaN after its end."""
    n = np.minimum(np.diff(ptr), width); M = np.full((len(n), width), np.nan, np.float32); r = np.repeat(np.arange(len(n)), n); c = np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
    M[r, c] = G[ptr[r] + c]; return M


@njit(cache=True)
def separates(G, ptr, limit):
    """Yard where the gap first passes the limit; NaN if never."""
    out = np.full(len(ptr) - 1, np.nan)
    for q in range(len(out)):
        for i in range(ptr[q], ptr[q + 1]):
            if G[i] > limit:
                out[q] = (i - ptr[q] + 1) * STEP; break
    return out


# ---------------------------------------------------------------- pairs
def random_pairs(idx, player, game, m, rng, ok=None):
    """Up to m different pairs of plays from idx: different players, different game plays, and ok(a, b) if given."""
    got = np.zeros((0, 2), int); most = len(idx) * (len(idx) - 1) // 2
    if len(idx) < 2:
        return got
    if most <= 4 * m + 1000:
        a, b = np.triu_indices(len(idx), 1); a, b = idx[a], idx[b]; q = (player[a] != player[b]) & (game[a] != game[b])
        q &= True if ok is None else ok(a, b); z = np.c_[a, b][q]; return z[rng.permutation(len(z))[:m]]
    for _ in range(200):
        z = np.sort(rng.choice(idx, (2 * m, 2)), 1); a, b = z.T; q = (player[a] != player[b]) & (game[a] != game[b])
        q &= True if ok is None else ok(a, b); got = np.concatenate([got, z[q]]); _, i = np.unique(got, axis=0, return_index=True); got = got[np.sort(i)]
        if len(got) >= m:
            break
    return got[:m]


def similar_pairs(pairs, idx, length, player, game, route, rng, within=0.10, tries=64):
    """For each pair one random different-route pair with the shorter and the longer length both within 10%; -1 if none exists."""
    o = idx[np.argsort(length[idx], kind="stable")]; L = length[o]; out = np.full((len(pairs), 2), -1)
    good = lambda a, b: (length[a] <= length[b]) & (route[a] != route[b]) & (player[a] != player[b]) & (game[a] != game[b])
    for q, p in enumerate(pairs):
        s, l = np.sort(length[p]); r = [(np.searchsorted(L, v * (1 - within) - 1e-9), np.searchsorted(L, v * (1 + within) + 1e-9)) for v in (s, l)]
        a, b = (o[rng.integers(x, y, tries)] for x, y in r); g = np.flatnonzero(good(a, b))
        if len(g):
            out[q] = a[g[0]], b[g[0]]; continue
        a, b = (v.ravel() for v in np.meshgrid(o[r[0][0]:r[0][1]], o[r[1][0]:r[1][1]])); g = np.flatnonzero(good(a, b))
        if len(g):
            k = rng.choice(g); out[q] = a[k], b[k]
    return out


# ---------------------------------------------------------------- PCA, ranks
def pca(M, w, k=5):
    """-> average list, share of variance of the first k, their curves (one spread each)."""
    w = w / w.sum(); mu = w @ M; Z = M - mu; e, V = np.linalg.eigh((Z * w[:, None]).T @ Z); e, V = np.maximum(e[::-1], 0), V[:, ::-1]
    V = V * np.where(V.sum(0) < 0, -1, 1); return mu, e[:k] / e.sum(), (V[:, :k] * np.sqrt(e[:k])).T


def rank_within(v, pos, length, bins=10):
    """Rank from 0 to 1 of v among pairs of the same position and a similar shorter length (equal-size bins)."""
    out = np.zeros(len(v)); r01 = lambda x: (np.argsort(np.argsort(x, kind="stable"), kind="stable") + 0.5) / len(x)
    for g in np.unique(pos):
        i = np.flatnonzero(pos == g); b = np.minimum((r01(length[i]) * bins).astype(int), bins - 1)
        for k in np.unique(b):
            j = i[b == k]; out[j] = r01(v[j])
    return out
