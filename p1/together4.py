"""All four layers together: the parts without files (LOG.md, 2026-12-23)."""
import numpy as np

M = 4                                                       # moves per layer 4 piece
SLOWING, SPEEDING, TURNING = -.4, .4, 22.                   # middle net speed change and net turn of a type


# ---------------------------------------------------------------- the lineup
def at_frames(b, ty, n):
    """Borders (first frame of each piece, then the last one) and types -> per frame: type (0 = no piece yet), ended by the play, how far into the piece."""
    b, ty, f = np.asarray(b), np.asarray(ty), np.arange(n)
    if not len(ty): return np.zeros(n, int), np.zeros(n, bool), np.zeros(n)
    i = np.searchsorted(b[:-1], f, "right") - 1; q = i >= 0; j = np.maximum(i, 0); return np.where(q, ty[j], 0), q & (j == len(ty) - 1), np.where(q, np.clip((f - b[j]) / np.maximum(b[j + 1] - b[j], 1), 0, 1), 0.)


def border_of(c):
    """Cut frame -> number of the layer 4 border it belongs to (border j is at frame 4j and owns 4j - 2 to 4j + 1)."""
    return (np.asarray(c, int) + 2) // M


# ---------------------------------------------------------------- how much is known
def lookup(src, tgt, w, new, K, S, a=20.):
    """Chances of each of K targets for every new source, from how often they went together (S sources; rare ones lean on the overall shares)."""
    m = np.bincount(tgt, w, K); m = (m + 1e-3 * w.sum() / K); m /= m.sum(); n = np.bincount(src * K + tgt, w, S * K).reshape(S, K); return ((n + a * m) / (n.sum(1, keepdims=True) + a))[new], m


def per_player(v, player, P):
    """Average of each column inside each player. Players without rows are blank."""
    v = np.asarray(v, float); v = v[:, None] if v.ndim == 1 else v; n = np.bincount(player, minlength=P).astype(float); return np.where(n[:, None] > 0, np.stack([np.bincount(player, c, P) for c in v.T], 1) / np.maximum(n, 1)[:, None], np.nan)


def over_positions(A, pos, D):
    """A: players x columns, blank where missing. D: draws x players (how often each is drawn). -> draws x columns: players the same inside positions, positions the same."""
    ok = np.isfinite(A); Z = np.where(ok, A, 0); out = []
    for p in np.unique(pos):
        m = pos == p; d = D[:, m]
        with np.errstate(invalid="ignore", divide="ignore"): out.append(d @ Z[m] / (d @ ok[m]))
    return np.nanmean(out, 0)


def redraws(pos, draws=1000, seed=0):
    """First row = everyone once, then whole players redrawn inside positions."""
    rng = np.random.default_rng(seed); D = np.zeros((draws + 1, len(pos))); D[0] = 1
    for p in np.unique(pos): i = np.flatnonzero(pos == p); D[1:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), draws)
    return D


# ---------------------------------------------------------------- turns
def during(a, b, m):
    """Layer 4 pieces (of m) with at least half of their moves in frames a to b, or else the one around the middle."""
    i = np.arange(m); q = np.flatnonzero(np.minimum(b, M * i + M) - np.maximum(a, M * i) >= M / 2)
    if len(q): return q
    j = int((a + b) / 2 // M); return np.array([j]) if j < m else np.zeros(0, int)


def beats(t, slowing, speeding, turning):
    """t: types of a play. -> per piece: a turning type, with a slowing type in the 2 before or itself, and a speeding-up type in the 2 after or itself."""
    s, f, u = slowing[t], speeding[t], turning[t]; z = lambda v, k: np.r_[np.zeros(k, bool), v[:-k]] if len(v) > k else np.zeros(len(v), bool); y = lambda v, k: np.r_[v[k:], np.zeros(k, bool)] if len(v) > k else np.zeros(len(v), bool); return u & (s | z(s, 1) | z(s, 2)) & (f | y(f, 1) | y(f, 2))


def events(q):
    """Neighboring pieces that are marked count as one. -> rows (first, last)."""
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(q, int), 0])); return np.c_[e[::2], e[1::2] - 1]


def holding(n, share=.5):
    """How many of the largest hold this share."""
    v = np.sort(np.asarray(n))[::-1]; return int(np.searchsorted(np.cumsum(v) / v.sum(), share - 1e-12) + 1)
