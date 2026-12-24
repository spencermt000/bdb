"""Angle layer: is B just path? The parts that compare labels on the same stretches (LOG.md, 2026-12-23). Angles in degrees with their side; mirroring negates every angle."""
import numpy as np
from numba import njit

from .angle_types import wrap

STEP, LEAST, FOLDS = 30, 5, 5


# ---------------------------------------------------------------- reading curves at any moment
def at(v, off, play, t):
    """v (one value per frame, all plays in a row) at moments t (rows: stretches, frames since the snap), straight lines between frames."""
    n = np.diff(off)[play][:, None]; t = np.clip(t, 0, n - 1); a = np.minimum(np.floor(t + 1e-9).astype(int), n - 2); f = t - a; i = off[play][:, None] + a; return v[i] * (1 - f) + v[i + 1] * f


def grid(t0, t1, n):
    return np.asarray(t0, float)[:, None] + (np.asarray(t1, float) - t0)[:, None] * np.linspace(0, 1, n)


@njit(cache=True)
def moments(yd, off, play, y0, y1, t0, t1, n):
    """First moment each of n evenly spaced yard marks between y0 and y1 is reached, kept inside t0 to t1."""
    out = np.zeros((len(play), n))
    for q in range(len(play)):
        s = yd[off[play[q]]:off[play[q] + 1]]; j = 0
        for k in range(n):
            v = y0[q] + (y1[q] - y0[q]) * k / (n - 1)
            while j < len(s) - 1 and s[j] < v - 1e-6: j += 1
            t = float(j)
            if j > 0 and s[j] > s[j - 1]: t = j - 1 + min(max((v - s[j - 1]) / (s[j] - s[j - 1]), 0), 1)
            out[q, k] = min(max(t, t0[q]), t1[q])
        out[q, 0], out[q, n - 1] = t0[q], t1[q]
    return out


def overall(P, off, play, i0, i1, closed=.5):
    """Direction (0 = +y, 90 = +x) from the first to the last path point; to the farthest one if he ends within `closed` yd of the start. -> direction, closed."""
    a, b = P[off[play] + i0], P[off[play] + i1]; d = b - a; near = np.hypot(*d.T) < closed
    for q in np.flatnonzero(near): z = P[off[play[q]] + i0[q]:off[play[q]] + i1[q] + 1] - a[q]; d[q] = z[np.hypot(*z.T).argmax()]
    return np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 360, near


# ---------------------------------------------------------------- labels
def steps(direction, bend=None):
    """30 degree steps. Without bend: 0 to 180, no side (6). With bend (True = the path type fits mirrored): side against the bend (12)."""
    d = wrap(direction)
    if bend is None: return np.minimum(np.abs(d) // STEP, 180 // STEP - 1).astype(int)
    d = np.where(bend, -d, d); return (np.floor(d / STEP).astype(int) + 180 // STEP) % (360 // STEP)


def join(*labels):
    return np.unique(np.stack(labels, 1), axis=0, return_inverse=True)[1].ravel()


def folds(player, g, seed, n=FOLDS):
    """Fold of every stretch: whole players, spread evenly inside each position."""
    rng = np.random.default_rng(seed); up, first = np.unique(player, return_index=True); f = np.zeros(len(up), int); ug = np.asarray(g)[first]
    for p in np.unique(ug): i = rng.permutation(np.flatnonzero(ug == p)); f[i] = (np.arange(len(i)) + rng.integers(n)) % n
    return f[np.searchsorted(up, player)]


# ---------------------------------------------------------------- averages of angles, mirrored if closer
@njit(cache=True)
def _wrap(d):
    return d - 360 if d > 180 else d + 360 if d < -180 else d


@njit(cache=True)
def _gap2(z, c):
    u = v = 0.0
    for j in range(len(z)): u += _wrap(z[j] - c[j]) ** 2; v += _wrap(-z[j] - c[j]) ** 2
    return u / len(z), v / len(z)


@njit(cache=True)
def averages(Z, lab, K, w, starts=3, iters=60):
    """Average of every label on the circle (pieces mirrored if closer), best of a few starts -> averages, summed weighted squared gap."""
    p = Z.shape[1]; C = np.zeros((K, p)); cost = np.zeros(K); o = np.argsort(lab, kind="mergesort"); e = np.searchsorted(lab[o], np.arange(K + 1))
    for k in range(K):
        m = o[e[k]:e[k + 1]]; best = np.inf
        if len(m) == 0: continue
        for s in range(min(starts, len(m))):
            c = Z[m[s * (len(m) - 1) // max(min(starts, len(m)) - 1, 1)]].copy(); W = 0.0
            for i in m: W += w[i]
            for _ in range(iters):
                S = np.zeros(p)
                for i in m:
                    u, v = _gap2(Z[i], c); g = -1.0 if v < u else 1.0
                    for j in range(p): S[j] += w[i] * _wrap(g * Z[i, j] - c[j])
                big = 0.0
                for j in range(p): t = S[j] / W; big = max(big, abs(t)); c[j] = _wrap(c[j] + t)
                if big < 1e-6: break
            t = 0.0
            for i in m: t += w[i] * min(*_gap2(Z[i], c))
            if t < best: best = t; C[k] = c
        cost[k] = best
    return C, cost


@njit(cache=True)
def gap2(Z, C):
    """Mean squared gap of matching rows, the closer of as is and mirrored."""
    return np.array([min(*_gap2(Z[i], C[i])) for i in range(len(Z))])


# ---------------------------------------------------------------- how much is left inside labels
def left_curves(Z, lab, w):
    """Share of the variation left inside the labels, %."""
    return 100 * averages(Z, lab, lab.max() + 1, w)[1].sum() / averages(Z, np.zeros(len(Z), int), 1, w)[1].sum()


def left_number(y, lab, w):
    w = w / w.sum(); W = np.bincount(lab, w); m = np.bincount(lab, w * y) / np.where(W > 0, W, 1); return 100 * (w @ (y - m[lab]) ** 2) / (w @ (y - w @ y) ** 2)


def predict(chain, fold, w, fit, least=LEAST):
    """Out-of-fold use of labels. chain: label codes from fine to simple (the last one is all zeros). fit(train rows, codes, K) -> function(test rows, their codes) giving one value per row.
    Returns that value, and which label of the chain was used."""
    out, used = np.full(len(fold), np.nan), np.full(len(fold), -1)
    for f in np.unique(fold):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f); todo = np.ones(len(te), bool)
        for q, lab in enumerate(chain):
            K = lab.max() + 1; n = np.bincount(lab[tr], minlength=K); hit = todo & ((n[lab[te]] >= least) | (q == len(chain) - 1))
            if hit.any(): i = te[hit]; out[i] = fit(tr, lab[tr], K)(i, lab[i]); used[i] = q
            todo &= ~hit
    return out, used


def fit_curves(Z, w):
    def fit(tr, lab, K): C = averages(Z[tr], lab, K, w[tr])[0]; return lambda i, l: gap2(Z[i], C[l])
    return fit


def fit_number(y, w):
    def fit(tr, lab, K): W = np.bincount(lab, w[tr], K); m = np.bincount(lab, w[tr] * y[tr], K) / np.where(W > 0, W, 1); return lambda i, l: (y[i] - m[l]) ** 2
    return fit


def fit_class(y, w):
    """1 if the most common class of the label (by weight) is right."""
    J = y.max() + 1
    def fit(tr, lab, K): t = np.bincount(lab * J + y[tr], w[tr], K * J).reshape(K, J).argmax(1); return lambda i, l: (t[l] == y[i]).astype(float)
    return fit


# ---------------------------------------------------------------- overlap of two labels
def _pairs(code, player):
    """Pairs with the same code, from different players."""
    f = lambda c: float((c * (c - 1.0) / 2).sum()); return f(np.unique(code, return_counts=True)[1]) - f(np.unique(code * (player.max() + 1) + player, return_counts=True)[1])


def share_pairs(a, b, player):
    """Of pairs (different players) with the same a, the share that also share b; and the reverse."""
    j = _pairs(a.astype(np.int64) * (b.max() + 1) + b, player); return 100 * j / _pairs(a.astype(np.int64), player), 100 * j / _pairs(b.astype(np.int64), player)


def _entropy(code, w):
    p = np.bincount(np.unique(code, return_inverse=True)[1], w); p = p[p > 0] / p.sum(); return -(p * np.log(p)).sum()


def shared(a, b, w):
    """Information the labels share, and each label's own uncertainty."""
    ha, hb = _entropy(a, w), _entropy(b, w); return ha + hb - _entropy(a.astype(np.int64) * (b.max() + 1) + b, w), ha, hb


# ---------------------------------------------------------------- shapes
def path_gap(X, Y, turn=False):
    """Typical gap of matching same-size shapes (x then y, share of the length), mirrored if closer. turn: with the best possible turn about the start."""
    n = X.shape[1] // 2; a, b = X[:, :n] + 1j * X[:, n:], Y[:, :n] + 1j * Y[:, n:]
    if turn: s = (np.abs(a) ** 2).mean(1) + (np.abs(b) ** 2).mean(1); return np.sqrt(np.maximum(np.minimum(*[s - 2 * np.abs((a * np.conj(c)).mean(1)) for c in (b, np.conj(b))]), 0))
    return np.sqrt(np.minimum(*[(np.abs(a - c) ** 2).mean(1) for c in (b, np.conj(b))]))


def swap(dir_i, clock_i, dir_j, turn_j, n=20):
    """Angle curves of j with i's direction, with i's timing, and with both. clock: share of its yards covered at n even moments. turn_j: j's turning (angle minus direction) at evenly spaced yards, not wrapped. All on the path type's side."""
    m = turn_j.shape[1] - 1; u = np.clip(clock_i, 0, 1) * m; a = np.minimum(u.astype(int), m - 1); r = np.arange(len(u))[:, None]; t = turn_j[r, a] * (1 - (u - a)) + turn_j[r, a + 1] * (u - a); return wrap(dir_j[:, None] + t), wrap(dir_i[:, None] + t)
