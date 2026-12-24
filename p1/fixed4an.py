"""Layer 4, analysis 1: shares of types, comparisons, pairs and what follows what (LOG.md, 2026-12-23). No files here.

Group 0 = still, 1 to 18 = the types of set E at 0.75. Every player counts the same inside his position.
"""
import numpy as np

K, DRAWS = 19, 1000
MIN_PLAYERS, MIN_PIECES, STRATUM, MIN_SEEN = 10, 100, 50, 10    # MIN_SEEN: pieces of the type, seen or expected
TIMES = ("under 0.8", "0.8 to 1.6", "1.6 to 2.4", "2.4 to 3.2", "3.2 or later")
PHASES = ("ends by the throw", "crosses the throw", "after the throw", "no throw")


def phase(a, b, throw):
    """0 ends by the throw, 1 crosses it, 2 starts at it or later, 3 no throw. Frames since the snap."""
    return np.select([~np.isfinite(throw), b <= throw + 1e-9, a >= throw - 1e-9], [3, 0, 2], 1)


def time_group(first):
    """8 frames per group, from the first frame of the piece."""
    return np.minimum(np.asarray(first) // 8, 4)


# ---------------------------------------------------------------- redrawing players
def redraws(group, draws=DRAWS, seed=0):
    """draws x players: how often each player is drawn. Drawn inside his position; the first row is everybody once."""
    rng = np.random.default_rng(seed); C = np.zeros((draws + 1, len(group))); C[0] = 1
    for g in np.unique(group):
        i = np.flatnonzero(group == g); C[1:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=draws)
    return C


def counts(player, cell, stratum, typ, shape):
    """players x cells x strata x types."""
    return np.bincount(np.ravel_multi_index((player, cell, stratum, typ), shape), minlength=np.prod(shape)).reshape(shape).astype(float)


def averages(N, C):
    """draws x cells x strata x types: the average player's shares. Players without pieces in a cell don't count there."""
    n = N.sum(-1); S = np.divide(N, n[..., None], out=np.zeros_like(N), where=n[..., None] > 0); top = np.tensordot(C, S, 1); low = np.tensordot(C, (n > 0).astype(float), 1)
    with np.errstate(invalid="ignore", divide="ignore"): return top / low[..., None]


def compare(N, C, pair=False):
    """Each cell minus the average of the other cells, inside each stratum, with the cell's own mix of strata.

    -> dict: d (draws x cells x types), share (cells x types), players, pieces, covered (share of the cell's mix that could be compared)."""
    n = N.sum(-1); has = (n > 0).sum(0); ok = (has >= MIN_PLAYERS) & (n.sum(0) >= STRATUM) if N.shape[2] > 1 else has > 0; m = averages(N, C); m = np.where(ok[None, :, :, None], m, np.nan); own = np.divide(n, n.sum(2, keepdims=True), out=np.zeros_like(n), where=n.sum(2, keepdims=True) > 0); w = own.sum(0) / np.maximum((n.sum(2) > 0).sum(0), 1)[:, None]
    good = np.isfinite(m); tot, cnt = np.nansum(m, 1, keepdims=True), good.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"): d = m - (tot - np.where(good, m, 0)) / (cnt - good)
    d[np.broadcast_to(cnt - good, d.shape) == 0] = np.nan; use = np.isfinite(d); W = np.where(use, w[None, :, :, None], 0); s = W.sum(2)
    with np.errstate(invalid="ignore", divide="ignore"): D = np.where(use, d * W, 0).sum(2) / s
    share = averages(N.sum(2, keepdims=True), C[:1])[0, :, 0]; return {"d": np.where(s > 0, D, np.nan), "share": share, "players": (n.sum(2) > 0).sum(0), "pieces": n.sum((0, 2)), "covered": s[0, :, 0]}


def ranges(d):
    """Value, 95% range and SE from draws in the first direction (row 0 = the data)."""
    import warnings
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); lo, hi = np.nanquantile(d[1:], [.025, .975], axis=0); return d[0], lo, hi, np.nanstd(d[1:], 0)


def solid(value, lo, hi, thin, chance=0.):
    """starts x ...: same side of chance in all four, and every range leaves it out."""
    up, dn = (lo > chance).all(0), (hi < chance).all(0); return (up | dn) & ~np.asarray(thin).any(0) & np.isfinite(value).all(0)


# ---------------------------------------------------------------- pairs of pieces of one type
def same_label(N, C):
    """N: players x labels x strata x types. All pairs of pieces from different players, every player counting the same.

    -> per draw: % with the same label given the same type, and by chance (type ignored, same mix of strata); and both per type."""
    W = N / np.maximum(N.sum((1, 2, 3), keepdims=True), 1); C2 = C ** 2; both = lambda A: np.tensordot(C, A, 1) ** 2 - np.tensordot(C2, A ** 2, 1); num, den = both(W).sum(1), both(W.sum(1)); n0, d0 = both(W.sum(3)).sum(1), both(W.sum((1, 3)))
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(d0 > 0, n0 / d0, 0); return 100 * num.sum((1, 2)) / den.sum((1, 2)), 100 * (den.sum(2) * rate).sum(1) / den.sum((1, 2)), 100 * num.sum(1) / den.sum(1), 100 * (den * rate[..., None]).sum(1) / den.sum(1)


# ---------------------------------------------------------------- what follows what
def follows(typ, group, skip=0):
    """One play: how often each type comes `skip` + 1 pieces after each type, and how often it would in random order.

    Pieces only change places inside their group (speed group; all the same = the whole play). Exact, nothing is drawn."""
    O, X = np.zeros((K, K)), np.zeros((K, K)); g = skip + 1; n = len(typ)
    if n <= g: return O, X
    np.add.at(O, (typ[:-g], typ[g:]), 1); u, k = np.unique(group, return_inverse=True); T = np.zeros((len(u), K)); np.add.at(T, (k, typ), 1); m = T.sum(1); J = np.zeros((len(u), len(u))); np.add.at(J, (k[:-g], k[g:]), 1)
    for a, b in zip(*np.nonzero(J)): X += J[a, b] * ((np.outer(T[a], T[a]) - np.diag(T[a])) / (m[a] * (m[a] - 1)) if a == b else np.outer(T[a], T[b]) / (m[a] * m[b]))
    return O, X


def ratio(O, X, C, position):
    """Players x 19 x 19 each -> per draw, times chance. Players count the same inside a position, positions the same."""
    n = O.sum((1, 2)); keep = n > 0; f = np.zeros(len(n)); f[keep] = 1 / n[keep]; top = low = 0
    for p in np.unique(position[keep]):
        q = keep & (position == p); c = C[:, q] / C[:, q].sum(1, keepdims=True); top = top + np.tensordot(c, O[q] * f[q, None, None], 1); low = low + np.tensordot(c, X[q] * f[q, None, None], 1)
    k = len(np.unique(position[keep]))
    with np.errstate(invalid="ignore", divide="ignore"): return np.where(low > 1e-12, top / low, np.nan), 100 * top / k, 100 * low / k


def distance(a, b):
    """Between lists of shares: half the summed differences. 0 = the same, 1 = nothing shared."""
    return np.abs(a - b).sum(-1) / 2
