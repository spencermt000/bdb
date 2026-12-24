"""Layer 4: fixed pieces of 4 moves (5 frames), 11 numbers each, and types from them (LOG.md, 2026-12-23). No files are read or written here.

One row per piece, 5 frames wide. Turns are signed, plus = clockwise. Left and right give the same 11 numbers.
"""
import numpy as np

from . import cutnoise, speedtypes as Q
from .angle import STILL, short_way
from .angle_cut import sided
from .preprocess import smooth

M, SLOW, FS = 4, 0.5, 10.0                                  # moves per piece, yd/s, frames per second
THRESHOLD, TOP_HZ, PAD = 0.05, 5.0, 4                       # SPARC
LIMITS, CAPS = (0.5, 0.75, 1.0), (0.001, 0.999)
NAMES = ("turn variation", "turn range", "net turn", "bulge", "straight / actual", "speed range", "speed variation", "acceleration range", "sideways acceleration", "jerk", "SPARC")
UNITS = ("deg", "deg", "deg", "share", "share", "yd/s", "share", "yd/s²", "yd/s²", "yd/s³", "")
RATIO, SPARC = 4, 10                                        # columns with their own treatment
SPEEDS = ("under 2", "2 to 4", "4 to 6", "over 6")


# ---------------------------------------------------------------- frames and pieces
def frames(k, x, y):
    """Smoothed x, y, speed, direction (degrees) from the snap on: frames x 4. Earlier frames only help the smoothing."""
    xs, ys, vx, vy = smooth(x, y)[:4]; q = np.asarray(k) >= 0; s = np.hypot(vx, vy); d = np.where(s < STILL, np.nan, np.degrees(np.arctan2(vx, vy)) % 360)
    return np.c_[xs, ys, s, d][q] if not q.any() else np.c_[xs[q], ys[q], s[q], hold(d[q])]


def hold(d):
    """Blank directions take the last good one, at the start the next good one (0 if there is none at all)."""
    ok = np.flatnonzero(np.isfinite(d))
    if not len(ok):
        return np.zeros(len(d))
    return d[ok[np.maximum(np.searchsorted(ok, np.arange(len(d)), side="right") - 1, 0)]]


def starts(n, shift=0):
    """First frame of every piece in a play of n frames, and the moves left over at the end."""
    m = max(n - 1 - shift, 0); return shift + M * np.arange(m // M), m % M


def cut(F, shift=0):
    """-> pieces x 5 frames x 4 (x, y, speed, direction)."""
    i = starts(len(F), shift)[0]; return F[i[:, None] + np.arange(M + 1)]


# ---------------------------------------------------------------- the numbers
def turns(d):
    """Signed change of direction, shortest way. Exactly half a turn takes the side of its neighbor in the piece."""
    t = short_way(np.diff(d, axis=1))
    for i in np.flatnonzero((np.abs(t) > 180 - 1e-6).any(1)):
        t[i] = sided(d[i])
    return t


def sparc(S):
    """Spectral arc length of each row of speeds (Balasubramanian 2015). Blank if he never moves."""
    S = np.atleast_2d(np.asarray(S, float)); nfft = 2 ** (int(np.ceil(np.log2(S.shape[1]))) + PAD); f = np.arange(nfft) * FS / nfft; A = np.abs(np.fft.fft(S, nfft, axis=1)); top = A.max(1, keepdims=True); q = f <= TOP_HZ + 1e-9; f = f[q]
    with np.errstate(invalid="ignore", divide="ignore"):
        A = (A / top)[:, q]
        k = A >= THRESHOLD; a, b = k.argmax(1), k.shape[1] - 1 - k[:, ::-1].argmax(1); i = np.arange(A.shape[1] - 1); use = (i >= a[:, None]) & (i < b[:, None]); step = np.hypot(np.diff(f) / (f[b] - f[a])[:, None], np.diff(A, axis=1)); return np.where(S.max(1) >= STILL, -np.where(use, step, 0).sum(1), np.nan)


def values(P):
    """Inside each piece: 4 turns, 4 forward and 4 sideways accelerations."""
    s = P[:, :, 2]; t = turns(P[:, :, 3]); return t, np.diff(s, axis=1) * FS, (s[:, 1:] + s[:, :-1]) / 2 * np.radians(t) * FS


def features(P):
    """pieces x 5 x 4 -> pieces x 11, in the order of NAMES. No distance: bulge 0 and straight / actual 1."""
    if not len(P):
        return np.zeros((0, len(NAMES)))
    x, y, s = P[:, :, 0], P[:, :, 1], P[:, :, 2]; t, a, b = values(P); far = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)).sum(1); px, py = x - x[:, :1], y - y[:, :1]; ex, ey = px[:, -1:], py[:, -1:]; L = np.hypot(ex, ey)[:, 0]; ok = far > 1e-9; f = np.where(ok, far, 1)
    u = np.clip((px * ex + py * ey) / np.where(L > 1e-12, L ** 2, 1)[:, None], 0, 1); out = np.hypot(px - u * ex, py - u * ey).max(1); m = s.mean(1); jerk = (np.diff(a, axis=1) ** 2 + np.diff(b, axis=1) ** 2) * FS ** 2
    return np.c_[t.std(1), np.ptp(t, axis=1), np.abs(t.sum(1)), np.where(ok, out / f, 0), np.where(ok, np.minimum(L / f, 1), 1), np.ptp(s, axis=1), np.where(m >= STILL, s.std(1) / np.maximum(m, STILL), 0), np.ptp(a, axis=1), np.abs(b).max(1), np.sqrt(jerk.mean(1)), sparc(s)]


def beside(P):
    """Saved beside a piece, never an input: average speed, distance, signed net turn, net speed change, slow frames."""
    s = P[:, :, 2]; return {"average_speed": s.mean(1), "distance": np.hypot(np.diff(P[:, :, 0], axis=1), np.diff(P[:, :, 1], axis=1)).sum(1), "signed_net_turn": turns(P[:, :, 3]).sum(1) if len(P) else np.zeros(0), "net_speed_change": s[:, -1] - s[:, 0], "slow_frames": (s < SLOW).sum(1)}


def sparc_wide(F):
    """SPARC on 12 moves: 4 before, the piece, 4 after. Blank where they don't all exist."""
    i = starts(len(F))[0]; out = np.full(len(i), np.nan); q = (i >= M) & (i + 2 * M < len(F))
    if q.any():
        out[q] = sparc(F[:, 2][(i[q] - M)[:, None] + np.arange(3 * M + 1)])
    return out


# ---------------------------------------------------------------- scaling
def quantile(v, w, q):
    o = np.argsort(v, kind="stable"); c = np.cumsum(w[o]); return v[o][np.minimum(np.searchsorted(c / c[-1], q), len(v) - 1)]


def steady(speeds, nm, mult=.5, seed=20261225, extra=5):
    """Made-up straight runs at these speeds with tracking noise -> one piece each, from the middle."""
    rng = np.random.default_rng(seed); n = M + 1 + 2 * extra; out = []
    for v in speeds:
        a = rng.uniform(0, 2 * np.pi); d = v / FS * np.arange(n); x, y = cutnoise.add_tracking_noise(50 + d * np.sin(a), 25 + d * np.cos(a), nm, mult, rng); out.append(frames(np.arange(n), x, y)[extra:extra + M + 1])
    return np.array(out)


def small(R):
    """Every number so that 0 = nothing happens (1 - ratio for straight / actual)."""
    R = np.array(R, float); R[:, RATIO] = 1 - R[:, RATIO]; return R


def logged(R, floor):
    """log(value + floor), SPARC as it is."""
    V = small(R); q = np.arange(V.shape[1]) != SPARC; V[:, q] = np.log(np.maximum(V[:, q], 0) + np.asarray(floor)[q]); return V


def fit_scale(R, w, floor):
    V = logged(R, floor); c = np.array([quantile(v, w, CAPS) for v in V.T]); V = np.clip(V, c[:, 0], c[:, 1]); w = w / w.sum(); m = w @ V; return {"floor": np.asarray(floor, float), "low": c[:, 0], "high": c[:, 1], "mean": m, "sd": np.sqrt(w @ (V - m) ** 2)}


def scaled(R, sc):
    return (np.clip(logged(R, sc["floor"]), sc["low"], sc["high"]) - sc["mean"]) / sc["sd"]


def correlation(Z, w):
    w = w / w.sum(); D = Z - w @ Z; C = (D * w[:, None]).T @ D; s = np.sqrt(np.diag(C)); return C / np.outer(s, s)


def ranks(Z):
    from scipy.stats import rankdata
    return rankdata(Z, axis=0)


def feature_weights(r):
    """Weights of versions A and B. Each adds up to 1, so their gaps are on the same scale."""
    b = 1 / (r ** 2).sum(1); return {"A": np.full(len(r), 1 / len(r)), "B": b / b.sum()}


# ---------------------------------------------------------------- types
def stretched(Z, fw):
    """On these numbers the plain straight-line distance is the weighted RMS gap."""
    return Z * np.sqrt(fw)


class Slicer(Q.Slicer):
    """The splitting rule of path and speed, on stretched numbers. Outside = farther than the limit from the group's average."""

    def _put(self, path, idx, c):
        d = ((self.X[idx] - c) ** 2).sum(1); self.nodes[path] = (idx, c, np.sqrt(d)); self.far = getattr(self, "far", {}); self.far[path] = float(self.w[idx] @ d)


def nearest(X, C, chunk=4000):
    """-> closest type (from 0), its gap, second closest type (-1 with one type), its gap."""
    n = len(X); i1, i2, g1, g2 = np.zeros(n, int), np.full(n, -1), np.zeros(n), np.full(n, np.inf); cc = (C ** 2).sum(1)
    for a in range(0, n, chunk):
        q = X[a:a + chunk]; D = np.maximum((q ** 2).sum(1)[:, None] + cc - 2 * q @ C.T, 0); r = np.arange(len(q)); j = D.argmin(1); i1[a:a + chunk], g1[a:a + chunk] = j, D[r, j]
        if len(C) > 1:
            D[r, j] = np.inf; j = D.argmin(1); i2[a:a + chunk], g2[a:a + chunk] = j, D[r, j]
    return i1, np.sqrt(g1), i2, np.sqrt(g2)


def make(X, w, seed=0):
    """Average (stretched) numbers of the types at each limit, most weight first. One tree: a split does not depend on the limit."""
    S = Slicer(X, w, seed); out = {}
    for l in LIMITS:
        C = S.types(l); out[l] = C[np.argsort(-np.bincount(nearest(X, C)[0], w, len(C)), kind="stable")]
    return out


def between(C):
    """Gap between the averages of every two types."""
    return np.sqrt(np.maximum(((C[:, None] - C[None]) ** 2).sum(-1), 0))


# ---------------------------------------------------------------- keeping a type
def kept(a, b, w, D, limit):
    """Share (%) that keeps its type from a to b, and the same or a close one, each with luck (the type of a random piece)."""
    if not len(a):
        return dict.fromkeys(("same", "same_luck", "close", "close_luck"), np.nan)
    w = w / w.sum(); near = D <= limit; near[np.diag_indices(len(D))] = True; p, q = np.bincount(a, w, len(D)), np.bincount(b, w, len(D)); return {"same": 100 * w[a == b].sum(), "same_luck": 100 * p @ q, "close": 100 * w[near[a, b]].sum(), "close_luck": 100 * p @ near @ q}


def speed_group(v):
    return np.digitize(v, (2, 4, 6))


def holding(w, share=.9):
    """How many of the largest types hold this share of the pieces."""
    v = np.sort(w)[::-1]; return int(np.searchsorted(np.cumsum(v) / v.sum(), share - 1e-12) + 1)
