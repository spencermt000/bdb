"""All three layers on the same frames (LOG.md, 2026-12-23). Nothing is cut or typed in a new way: every piece comes from the settled functions.

Frame = frames since the snap (combine: since the rep's first frame), 10 per second."""
import json
from functools import lru_cache

import numpy as np
from numba import njit

from . import pathcut as C, pathcut_step3 as S3, pathcut_types as T, pieces as P, speedfix as X, speedtypes as Q, turnv1 as G
from .angle_cut import curves
from .common import load_config
from .speed import speed_accel
from .turncut_run import signal

ST, METHOD, SAME, DROP, FLAT, TURN = C.Settings(), "C yards", 2, .4, .1, 30.
LAYERS = ("path", "speed", "angle")
GROUPS = ("slowed before", "slowed during", "never slowed", "can't tell")
BEFORE, DURING, NEVER, UNCLEAR = range(4)


# ---------------------------------------------------------------- the settled types
@lru_cache
def settled():
    """The path cut setting, the 181 path shapes and the 156 speed curves (scaled by their limits)."""
    d = load_config()["paths"]["out"] / "reports"; v = json.loads((d / "path/step2/settings.json").read_text())["C yards, few"]
    a, b = np.load(d / "path/step4/average_shapes.npz")["C yards|few|4%"], np.load(d / "speed/types_shared/average_curves.npz")["plain_rule"]; assert (len(a), len(b)) == (181, 156); return v, a, b / np.repeat((12.5, 1.25), 20)


# ---------------------------------------------------------------- one play
def reach(yards, at):
    """First whole frame at which he has traveled `at` yards. yards: yards traveled at each frame, flat while he stands still."""
    return np.minimum(np.searchsorted(yards, np.asarray(at, float) - 1e-6), len(yards) - 1)


def path_layer(k, x, y, v):
    """Points of the path, borders as point numbers and yards, the frame of each border, yards at every frame."""
    tr = {"k": np.asarray(k), "x": np.asarray(x, float), "y": np.asarray(y, float)}; p = C.path(tr, ST); s = C.frame_yards(tr, ST)[1]
    if p is None: return {"P": np.zeros((0, 2)), "h": 0., "e": np.zeros(0, int), "at": np.zeros(0), "frame": np.zeros(0, int), "yards": s}
    e = np.r_[0, C.cut(p["P"], p["h"], METHOD, v, ST), len(p["P"]) - 1].astype(int); f = reach(s, e * p["h"]); f[0], f[-1] = 0, len(s) - 1; return {"P": p["P"], "h": p["h"], "e": e, "at": e * p["h"], "frame": f, "yards": s}


def path_types(L):
    """Type (from 1) and whether it is mirrored, for every path piece."""
    e = L["e"]; m = len(e) - 1
    if m < 1: return np.zeros(0, int), np.zeros(0, bool)
    sh = S3.shapes(L["P"], np.array([0, len(L["P"])]), np.zeros(m, int), e[:-1], e[1:], 20, ST.closed_yd)[0]; t, flip = T.nearest(sh / (np.diff(e) * L["h"])[:, None], settled()[1])[:2]; return t + 1, flip


def speed_layer(k, x, y):
    """Speed and acceleration at every frame, and the borders (first frame, cuts, last frame)."""
    q = np.asarray(k) >= 0; s, a = (z[q].copy() for z in speed_accel(x, y)); return s, a, np.r_[0, X.cut(s), len(s) - 1].astype(int)


def speed_types(s, a, e):
    return Q.nearest(Q.numbers(s, a, e[:-1], e[1:], np.full(len(e) - 1, s.max())) / np.repeat((12.5, 1.25), 20), settled()[2])[0] + 1


def angle_layer(k, x, y):
    """The curves, the first frame after the snap hold, the borders and the fitted line at each border."""
    c = curves(np.asarray(k), np.asarray(x, float), np.asarray(y, float)); h, r = signal(c); kn, v = P.pieces(r, G.COST)[:2]; return c, h, (kn + h if len(kn) > 1 else np.zeros(0, int)), (v if len(kn) > 1 else np.zeros(0)), r


def cuts_of(path, speed, angle):
    """Cuts inside the play for each layer, from the borders."""
    return tuple(np.asarray(e[1:-1], np.int64) for e in (path, speed, angle))


# ---------------------------------------------------------------- #1: cuts that fall together
@njit(cache=True)
def moments(frame, layer, same=SAME):
    """Cuts within `same` frames of the first one of a moment count as that moment. frame: sorted. -> layers in each moment, as a sum of 1 (path), 2 (speed), 4 (angle)."""
    out = np.zeros(len(frame), np.int64); m, start = -1, -10 ** 9
    for f, l in zip(frame, layer):
        if f - start > same: m += 1; start = f
        out[m] |= 1 << l
    return out[:m + 1]


def tally(cuts, same=SAME):
    """-> how many moments of each kind (index = sum of 1 path, 2 speed, 4 angle)."""
    f = np.concatenate(cuts); l = np.repeat(np.arange(3), [len(c) for c in cuts]); o = np.argsort(f, kind="stable"); return np.bincount(moments(f[o], l[o], same), minlength=8)


@njit(cache=True)
def _chance(nc, lo, hi, draws, same, seed):
    np.random.seed(seed); T_ = np.zeros(8); tot = nc.sum()
    for _ in range(draws):
        f, l, u = np.empty(tot, np.int64), np.empty(tot, np.int64), 0
        for j in range(3):
            p = np.random.permutation(hi - lo[j] + 1)[:nc[j]] + lo[j]
            for v in p: f[u] = v; l[u] = j; u += 1
        o = np.argsort(f)
        for v in moments(f[o], l[o], same): T_[v] += 1
    return T_ / draws


@njit(cache=True)
def _shifted(f0, l0, lo, hi, draws, same, seed):
    np.random.seed(seed); T_ = np.zeros(8); w = hi - lo + 1
    for _ in range(draws):
        s = np.array([np.random.randint(w[0]), np.random.randint(w[1]), np.random.randint(w[2])]); f = lo[l0] + (f0 - lo[l0] + s[l0]) % w[l0]; o = np.argsort(f)
        for v in moments(f[o], l0[o], same): T_[v] += 1
    return T_ / draws


def chance(cuts, hold, n, seed, draws=200, same=SAME):
    """Average tally with the same cuts at random frames after the hold (a layer with a cut inside the hold uses the whole play), and with each layer's cuts moved around together."""
    nc = np.array([len(c) for c in cuts])
    if not nc.sum(): return np.zeros(8), np.zeros(8)
    hi = max(n - 2, max(c.max() for c in cuts if len(c))); lo = np.array([1 if len(c) and c.min() <= hold else hold + 1 for c in cuts]); f = np.concatenate(cuts); return _chance(nc, lo, hi, draws, same, seed), _shifted(f, np.repeat(np.arange(3), nc), lo, hi, draws, same, seed)


# ---------------------------------------------------------------- #2: slowdowns and turns
def slowdowns(s, e):
    """s: speed; e: speed borders. -> rows (starts slowing, lowest, speeds up again; -1 = never), in frames. The rule is in LOG.md."""
    out = []; m = len(e) - 1
    for j, (a, b) in enumerate(zip(e[:-1], e[1:])):
        z = s[a:b + 1]; h, l = a, b
        if m == 1:
            top = np.maximum.accumulate(z); low = np.minimum.accumulate(z); d = top - z
            if d.max() <= (z - low).max(): continue
            l = a + int(d.argmax()); h = a + int(np.argmax(z[:l - a + 1]))
        elif j == 0:
            if z.max() - s[b] <= s[b] - z.min(): continue
            h = a + int(z.argmax())
        elif j == m - 1:
            if s[a] - z.min() <= z.max() - s[a]: continue
            l = a + int(z.argmin())
        if s[h] - s[l] < DROP - 1e-9: continue
        up = np.flatnonzero(s[l:] >= s[l] + DROP - 1e-9); r = l + int(np.flatnonzero(s[l:l + up[0]] <= s[l] + FLAT + 1e-9)[-1]) if len(up) else -1; out.append((h, l, r))
    return np.array(out, np.int64).reshape(-1, 3)


@njit(cache=True)
def sort_turn(s, D, a, b, last=False):
    """One turn from frame a to b against the slowdowns D of its play. -> group, row of D (-1 = none), how many usable. last: take the last usable one instead of the slowest."""
    best, at, unclear, n = np.inf, -1, -1, 0
    for i in range(len(D)):
        h, l = D[i, 0], D[i, 1]
        if l < a - SAME or h > b + SAME: continue
        end = min(l, b + SAME); fell = s[h] - s[h:end + 1].min() if end >= h else 0.
        if (h > a + SAME and h >= b - SAME) or fell < DROP - 1e-9 or (h == 0 and a <= SAME): unclear = i; continue
        low = s[max(h, a - SAME, 0):end + 1].min(); n += 1
        if last or low < best - 1e-12: best, at = low, i
    if at >= 0: return (BEFORE if D[at, 0] < a - SAME else DURING), at, n
    return (UNCLEAR if unclear >= 0 else NEVER), unclear, 0


@njit(cache=True)
def places(s, D, a, b, hold, start, slow, close=-1.):
    """The same turn at every place in the play where it would get the same marks (finished, start, slow): how many places fall in each group.
    close (yd/s): only places that don't overlap the real turn and where he goes in at nearly the same speed."""
    out = np.zeros(4); w = b - a
    for i in range(hold, len(s) - 1 - w):
        if (i - hold <= P.START) != start or (s[i:i + w + 1].min() < G.SLOW) != slow: continue
        if close >= 0 and (abs(i - a) < max(w, 1) or abs(s[i] - s[a]) > close): continue
        out[sort_turn(s, D, i, i + w)[0]] += 1
    return out


def even_turn(speed, amount, frames, side=1, around=15):
    """Made-up play: constant speed (yd/s), straight, then an even turn (degrees, frames), then straight. -> k, x, y, first and last frame of the turn."""
    d = np.r_[np.zeros(around), np.repeat(amount / frames, frames), np.zeros(around)]; h = np.radians(np.cumsum(d) - d / 2) * side; x, y = (np.r_[0, np.cumsum(speed / 10 * f(h))] for f in (np.sin, np.cos)); return np.arange(len(x)), x, y, around, around + frames


# ---------------------------------------------------------------- how late path cuts come
@njit(cache=True)
def corner(Q, i, j):
    """Point between i and j where two straight lines recover the most path."""
    best, at = -1., i
    for k in range(i + 1, j):
        g = np.hypot(Q[k, 0] - Q[i, 0], Q[k, 1] - Q[i, 1]) + np.hypot(Q[j, 0] - Q[k, 0], Q[j, 1] - Q[k, 1])
        if g > best + 1e-12: best, at = g, k
    return at
