"""Angle layer: do the pieces add anything useful? (LOG.md, 2026-12-23). One play -> its path segments, speed segments and angle pieces; the same summary for every layer; the models and scores."""
import json

import numpy as np
import pandas as pd

from . import angle_path as A, pathcut as C, pathcut_step3 as S3, pathcut_types as T, pieces as P, speedfix as X, speedtypes as Q
from .angle_cut import curves
from .angle_types import wrap
from .pathcut_step5_plays import times
from .preprocess import smooth
from .speed import speed_accel
from .turncut_run import signal

COST, FIRST, RARE, SLOW = 200., 3, 20, .5
VERSIONS = ("all pieces", "without start pieces", "without pieces under 0.5 yd/s")
ANGLE = ("slope", "amount turned", "length", "variance", "angle at start", "angle at end")
ST = C.Settings()


# ---------------------------------------------------------------- one play
def layers(k, x, y, v, turn=None):
    """k: frames since the snap (under 0 = before it). v: the path cut setting. turn: is his own way the other way (None: no own way).
    -> path rows (yards, bend, seconds, direction) and shapes, speed rows (change, seconds) and 40 numbers, angle rows (slope, amount, length, variance, angle at start, at end, start, slow)."""
    tr = {"k": np.asarray(k), "x": np.asarray(x, float), "y": np.asarray(y, float)}; q = tr["k"] >= 0; n = int(q.sum()); p = C.path(tr, ST); pa, sh = np.zeros((0, 4)), np.zeros((0, 40))
    if p is not None and len(p["P"]) > 1:
        e = np.r_[0, C.cut(p["P"], p["h"], "C yards", v, ST), len(p["P"]) - 1].astype(int); a, b = e[:-1], e[1:]; f, s, _ = C.frame_yards(tr, ST); xs, ys = smooth(tr["x"], tr["y"])[:2]; end = times(f, s, C.still_runs(xs[q], ys[q], ST), a * p["h"], b * p["h"])[1]; end[-1] = n - 1; yd = (b - a) * p["h"]
        sh, line, _ = S3.shapes(p["P"], np.array([0, len(p["P"])]), np.zeros(len(a), int), a, b, 20, ST.closed_yd); sh = sh / yd[:, None]; d = A.overall(p["P"], np.array([0, len(p["P"])]), np.zeros(len(a), int), a, b, ST.closed_yd)[0]; pa = np.c_[yd, 1 - line / yd, np.diff(np.r_[0, end]) / 10, np.full(len(a), np.nan) if turn is None else np.abs(wrap(d - 90 + turn))]
    s, acc = (z[q] for z in speed_accel(tr["x"], tr["y"])); e = np.r_[0, X.cut(s), n - 1]; sp, num = np.zeros((0, 2)), np.zeros((0, 40))
    if n > 1: sp = np.c_[s[e[1:]] - s[e[:-1]], np.diff(e) / 10]; num = Q.numbers(s, acc, e[:-1], e[1:], np.full(len(e) - 1, s.max())) / np.repeat((12.5, 1.25), 20)
    c = curves(tr["k"], tr["x"], tr["y"]); h, r = signal(c); kn, _, sl, am, ln, var = P.pieces(r, COST); m = len(sl); g = np.full(n, np.nan) if turn is None else np.abs(wrap(c["direction"] - 90 + turn)); low = [c["speed"][h + a:h + b + 1].min() < SLOW for a, b in zip(kn[:-1], kn[1:])][:m]
    return pa, sh, sp, num, np.c_[np.abs(sl), np.abs(am), ln / 10, var, g[h + kn[:-1]], g[h + kn[1:]], kn[:-1] <= P.START, low] if m else np.zeros((0, 8))


class Layers:
    """The three layers of a list of plays, with types. id: the play every row belongs to."""

    def __init__(self, out, shapes, averages):
        f = lambda j: np.concatenate([o[j] for o in out]); g = lambda j: np.repeat(np.arange(len(out)), [len(o[j]) for o in out]); self.n = len(out); self.pi, self.si, self.ai = g(0), g(2), g(4); self.path, self.speed, self.angle = f(0), f(2), f(4)
        self.pt, self.st = T.nearest(f(1), shapes)[0], Q.nearest(f(3), averages)[0]


# ---------------------------------------------------------------- the summary, the same for every layer
def place(i, n):
    """Order of every row inside its play (rows sorted by play)."""
    s = np.r_[0, np.cumsum(np.bincount(i, minlength=n))]; return np.arange(len(i)) - s[i]


def counts(i, n):
    m = np.bincount(i, minlength=n); return np.c_[np.log(m + 1.), *[m > k for k in range(FIRST)]].astype(float)


def numbers(V, i, n):
    """V: rows x values, i: their play. -> per value: middle, highest, 1st, 2nd, 3rd (nan = not there)."""
    out = np.full((n, V.shape[1], 2 + FIRST), np.nan); o = place(i, n)
    if len(V): g = pd.DataFrame(V).groupby(i); u = np.unique(i); out[u, :, 0] = g.median().to_numpy(); out[u, :, 1] = g.max().to_numpy()
    for k in range(FIRST): m = o == k; out[i[m], :, 2 + k] = V[m]
    return out


def labels(l, i, n):
    """How often each type occurs in a play, and which one is 1st, 2nd, 3rd. Types in under RARE plays are one group."""
    plays = pd.DataFrame({"l": l, "i": i}).drop_duplicates().l.value_counts(); keep = np.sort(plays.index[plays >= RARE]); z = np.searchsorted(keep, l); z = np.where(np.isin(l, keep), z, len(keep)); K = len(keep) + 1; o = place(i, n); out = np.zeros((n, K * (1 + FIRST))); np.add.at(out, (i, z), 1.)
    for k in range(FIRST): m = o == k; out[i[m], K * (1 + k) + z[m]] = 1
    return out - out.mean(0)


def scaled(M):
    """Same spread for every column; missing = the average."""
    M = M.reshape(len(M), -1); ok = np.isfinite(M); n = np.maximum(ok.sum(0), 1); Z = np.where(ok, M, 0); m = Z.sum(0) / n; s = np.sqrt(np.where(ok, (Z - m) ** 2, 0).sum(0) / n); return np.where(ok, (Z - m) / np.where(s > 1e-9, s, 1), 0)


def blocks(L, version=0, angles=True):
    """Named blocks of columns. types: path and speed types; plain: their numbers; angle: name -> columns."""
    lg = np.log; types = np.c_[scaled(counts(L.pi, L.n)), labels(L.pt, L.pi, L.n), scaled(counts(L.si, L.n)), labels(L.st, L.si, L.n)]
    plain = np.c_[scaled(numbers(np.c_[lg(L.path[:, 0]), L.path[:, 1], lg(L.path[:, 2] + .1)], L.pi, L.n)), scaled(numbers(np.c_[L.speed[:, 0], lg(L.speed[:, 1] + .1)], L.si, L.n))]
    return types, plain, angle_blocks(L, version, angles)


def angle_blocks(L, version=0, angles=True):
    A = L.angle; ok = np.ones(len(A), bool) if version == 0 else A[:, 5 + version] == 0; A, i = A[ok], L.ai[ok]; V = np.c_[np.log(A[:, 0] + 15), np.log(A[:, 1] + 15), np.log(A[:, 2]), np.log(np.sqrt(A[:, 3]) + 1), A[:, 4], A[:, 5]]; N = numbers(V, i, L.n); return {"number of pieces": scaled(counts(i, L.n))} | {k: scaled(N[:, j]) for j, k in enumerate(ANGLE) if angles or j < 4}


def swap(group, rng):
    """Every row gets another row of its group."""
    out = np.arange(len(group))
    for g in np.unique(group):
        i = rng.permutation(np.flatnonzero(group == g)); out[i] = np.roll(i, 1)
    return out


# ---------------------------------------------------------------- profiles
def halves(game, player, rng):
    """Deals every player's games at random into two halves with even numbers of plays. -> 0 or 1 per play."""
    out = np.zeros(len(game), int)
    for p in np.unique(player):
        i = np.flatnonzero(player == p); n = [0, 0]
        for g in rng.permutation(np.unique(game[i])): m = i[game[i] == g]; h = int(n[1] < n[0]) if n[0] != n[1] else int(rng.integers(2)); out[m] = h; n[h] += len(m)
    return out


def profile(X_, who, n):
    """Average, play-to-play variance and number of plays per player (who: 0..n-1, -1 = not used)."""
    ok = who >= 0; w = who[ok]; X_ = X_[ok]; c = np.bincount(w, minlength=n).astype(float); M = np.zeros((n, X_.shape[1])); S = np.zeros_like(M); np.add.at(M, w, X_); M /= np.maximum(c, 1)[:, None]; np.add.at(S, w, (X_ - M[w]) ** 2); return M, S.sum(0) / max((c - 1).clip(0).sum(), 1), c


def steady(M, var, c):
    """Share of the spread between players that isn't play-to-play luck, per number (0 to 1)."""
    s = M.var(0, ddof=1); return np.where(s > 1e-9, np.clip(1 - var * np.mean(1 / c) / np.where(s > 1e-9, s, 1), 0, 1), 0)


def closest(A, B, w):
    """A, B: the two halves (players x numbers, same order). -> per player: top match right (both ways), share of other players his own half beats."""
    s = np.sqrt((A.var(0, ddof=1) + B.var(0, ddof=1)) / 2); ok = (s > 1e-9) & (w > 0); a, b = ((M - M.mean(0))[:, ok] / s[ok] * np.sqrt(w[ok]) for M in (A, B)); D = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T; d = np.diag(D); n = len(D); top, beat = np.zeros(n), np.zeros(n)
    for E in (D, D.T): E = E + np.diag(np.full(n, np.inf)); top += (d < E.min(1)) / 2; beat += ((E > d[:, None]).sum(1) - 1) / (n - 1) / 2     # the infinite one is himself
    return top, beat


def pairs(Cd, has, G, w, least=3):
    """Combine against games. Cd: players x drills x numbers (minus the drill's average), has: did he run it, G: game profiles (scaled). -> matrices: is i's combine profile closer to his own game profile than to j's; does the right pairing beat the swapped one; compared at all."""
    n = len(G); own, both, ok = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n), bool); s = np.sqrt(np.stack([Cd[i][has[i]].mean(0) for i in range(n)]).var(0, ddof=1)); use = (s > 1e-9) & (w > 0); Cd = Cd[:, :, use] / s[use]; G = G[:, use]; w = w[use]
    for i in range(n):
        for j in range(n):
            m = has[i] & has[j]
            if i == j or m.sum() < least: continue
            ci = Cd[i][m].mean(0); a, b = (w * (ci - G[i]) ** 2).sum(), (w * (ci - G[j]) ** 2).sum(); own[i, j] = (a < b) + .5 * (a == b); ok[i, j] = True
            if j > i: z = (w * (ci - Cd[j][m].mean(0)) * (G[i] - G[j])).sum(); both[i, j] = both[j, i] = (z > 0) + .5 * (z == 0)
    return own, both, ok


# ---------------------------------------------------------------- ranges and verdicts
def redraw(group, draws, rng):
    """How often every player is drawn, inside his group. -> draws x players."""
    out = np.zeros((draws, len(group)))
    for g in np.unique(group): i = np.flatnonzero(group == g); out[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), draws)
    return out


def verdict(a, b, least):
    """a, b: 95% ranges of 3 minus 2 and 3 minus 4."""
    if a[0] > 0 and b[0] > 0: return "helps"
    if a[1] < 0 or b[1] < 0: return "doesn't help (worse)"
    return "doesn't help" if a[1] < least or b[1] < least else "can't tell"
