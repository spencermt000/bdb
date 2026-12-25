"""Layer 4, combine to games: the parts without files (LOG.md, 2026-12-23). A side = (S, N, has): sums and counts per player, part (drill) and number, and which parts he has."""
import numpy as np


# ---------------------------------------------------------------- minus what is usual
def minus_usual(V, player, keys, least):
    """V: rows x numbers. keys: one group code per row, from narrow to wide. least: other players needed at each level. -> V minus the average of the OTHER players' rows in the first group with enough of them, and that level (-1 and blank = none)."""
    V = np.asarray(V, float); V = V[:, None] if V.ndim == 1 else V; out, level = np.full(V.shape, np.nan), np.full(len(V), -1); pl = np.unique(player, return_inverse=True)[1]; todo = np.ones(len(V), bool)
    for l, (k, need) in enumerate(zip(keys, least)):
        g = np.unique(k, return_inverse=True)[1]; G = g.max() + 1; u, own = np.unique(g.astype(np.int64) * (pl.max() + 1) + pl, return_inverse=True); ug = u // (pl.max() + 1); others = np.bincount(ug, minlength=G)[g] - 1; n, m = np.bincount(g, minlength=G)[g], np.bincount(own)[own]; ok = todo & (others >= need)
        if not ok.any(): continue
        for j in range(V.shape[1]): v = V[:, j]; s = np.bincount(g, v, G)[g] - np.bincount(own, v)[own]; out[ok, j] = v[ok] - s[ok] / (n - m)[ok]
        level[ok] = l; todo &= ~ok
    return out, level


def code(*c):
    """Several columns -> one group code per row."""
    out = np.zeros(len(c[0]), np.int64)
    for v in c: u = np.unique(np.asarray(v), return_inverse=True)[1]; out = out * (u.max() + 1 if len(u) else 1) + u
    return out


# ---------------------------------------------------------------- sums per player and part
def table(R, who, part, n, d, which=None, K=1, equal=False):
    """R: rows x numbers (blank rows don't count). which: the row's type (0 to K-1), then every type gets its own numbers. equal: every part counts the same. -> S, N (players x parts x numbers)."""
    ok = np.isfinite(R).all(1) & (who >= 0); R, at = R[ok], who[ok].astype(np.int64) * d + part[ok]; w = np.zeros(len(at), np.int64) if which is None else which[ok]; q = R.shape[1]; i = at * K + w; N = np.bincount(i, minlength=n * d * K).astype(float); S = np.stack([np.bincount(i, R[:, j], n * d * K) for j in range(q)], -1); N = np.repeat(N[:, None], q, 1)
    if equal: S, N = np.where(N > 0, S / np.maximum(N, 1), 0), (N > 0) * 1.
    return S.reshape(n, d, K * q), N.reshape(n, d, K * q)


def mean(S, N, least):
    """Over all parts. -> averages (blank under `least` rows), counts."""
    s, m = S.sum(1), N.sum(1); return np.where(m >= least, s / np.maximum(m, 1), np.nan), m


def steady(R, who, play, n, which=None, K=1, least=1):
    """Share of the spread between players that isn't luck from play to play, per number (0 to 1). Plays are whole: pieces of one play stay together."""
    ok = np.isfinite(R).all(1) & (who >= 0); u, p = np.unique(np.c_[who[ok], play[ok]], axis=0, return_inverse=True); S, N = table(R[ok], p.ravel(), np.zeros(ok.sum(), int), len(u), 1, None if which is None else which[ok], K); S, N, w = S[:, 0], N[:, 0], u[:, 0]; add = lambda Z: np.stack([np.bincount(w, c, n) for c in Z.T], 1); s, m = add(S), add(N); M = np.where(m > 0, s / np.maximum(m, 1), 0); c = add((N > 0) * 1.); V = add((S - M[w] * N) ** 2) * c / np.maximum(c - 1, 1) / np.maximum(m, 1) ** 2; good = (m >= least) & (c > 1); k = good.sum(0); A = lambda Z: np.where(good, Z, 0).sum(0) / np.maximum(k, 1); var = A((M - A(M)) ** 2) * k / np.maximum(k - 1, 1); return np.where((k > 2) & (var > 1e-12), np.clip(1 - A(V) / np.where(var > 1e-12, var, 1), 0, 1), 0)


# ---------------------------------------------------------------- the score
def spread(M):
    k = np.isfinite(M).sum(0); m = np.where(np.isfinite(M), M, 0).sum(0) / np.maximum(k, 1); v = np.where(np.isfinite(M), (M - m) ** 2, 0).sum(0) / np.maximum(k - 1, 1); return np.where((k > 2) & (v > 1e-18), np.sqrt(v), np.nan)


def shared(S, N, has, least, one):
    """[i, j] = i's average over the parts i and j both have (one = there is only one part: the same for every j), blank under `least` rows."""
    if one: M = mean(S, N, least)[0]; return np.broadcast_to(M[:, None], (len(M), len(M), M.shape[1]))
    s, m = np.einsum("jd,idq->ijq", has.astype(float), S), np.einsum("jd,idq->ijq", has.astype(float), N); return np.where(m >= least, s / np.maximum(m, 1), np.nan)


def ready(A, B, w, least):
    """A, B: (S, N, has) of one block of numbers. -> their shared averages on one scale with the weights built in, and the weights."""
    out = []
    for S, N, has in (A, B): sd = spread(mean(S, N, least)[0]); out.append(shared(S, N, has, least, S.shape[1] == 1) / sd)
    use = (w > 0) & np.isfinite(out[0]).any((0, 1)) & np.isfinite(out[1]).any((0, 1)); return out[0][:, :, use] * np.sqrt(w[use]), out[1][:, :, use] * np.sqrt(w[use]), w[use]


def compared(hasA, hasB, least):
    """Pairs with enough shared parts on both sides (a side with one part always has enough)."""
    ok = ~np.eye(len(hasA), dtype=bool)
    for h in (hasA, hasB):
        if h.shape[1] > 1: ok &= h.astype(int) @ h.T.astype(int) >= least
    return ok


def score(blocks, ok, perm=None):
    """blocks: from ready(). perm: whose B profile everybody gets (None = his own). -> [i, j]: is i's A closer to his own B than to j's; does the right pairing beat the swapped one; compared at all; number of numbers used."""
    n = len(ok); p = np.arange(n) if perm is None else np.asarray(perm); far, both, many, twice, used = (np.zeros((n, n)) for _ in range(5))
    for a, b, w in blocks:
        b = b[np.ix_(p, p)] if perm is not None else b; bt = b.transpose(1, 0, 2); at = a.transpose(1, 0, 2); q = np.isfinite(a) & np.isfinite(b) & np.isfinite(bt); W = (q * w).sum(-1); d = np.where(q, (a - b) ** 2 - (a - bt) ** 2, 0).sum(-1); far += np.where(W > 0, d / np.maximum(W, 1e-12), 0); many += W > 0; used += q.sum(-1); z = q & np.isfinite(at); W = (z * w).sum(-1); both += np.where(W > 0, np.where(z, (a - at) * (b - bt), 0).sum(-1) / np.maximum(W, 1e-12), 0); twice += W > 0
    g = ok & (many > 0); return (far < 0) + .5 * (far == 0), (both > 0) + .5 * (both == 0), g, ok & (twice > 0), used


def pairwise(M, ok, W):
    """Share of right pairs (%), for every redraw of the players (W: draws x players, how often each is drawn)."""
    a = W @ np.where(ok, M, 0); b = W @ ok.astype(float); return 100 * (a * W).sum(1) / np.maximum((b * W).sum(1), 1e-9)


def closest(M, ok):
    """Per player: does his own beat everybody he is compared with, and how often luck would do that (blank = nobody to compare)."""
    k = ok.sum(1); return np.where(k > 0, ((M > .5) | ~ok).all(1) * 1., np.nan), np.where(k > 0, 1 / (k + 1), np.nan)


def redraws(n, draws, seed):
    return np.r_[np.ones((1, n)), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), draws).astype(float)]


def deal(runs, rng):
    """runs: how many players ran each drill. -> half 0 or 1 per drill: ordered by size, taken two by two, one to each half."""
    o = np.argsort(-np.asarray(runs), kind="stable"); h = np.zeros(len(o), int)
    for i in range(0, len(o), 2): a = rng.integers(2); h[o[i:i + 2]] = [a, 1 - a][:len(o[i:i + 2])]
    return h
