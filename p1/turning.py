"""Angle layer: how much he turns (LOG.md, 2026-12-23). Directions in degrees, one flat array for many plays, `off` = where each play starts.

Total = sum of the step sizes. Net = size of the sum of the signed steps, so left and right cancel and a full loop is 360.
"""
import numpy as np
from numba import njit

from .angle import short_way, signed_angle

VERSIONS = {"every frame": 0.0, "0.5 yd/s or faster": 0.5, "1 yd/s or faster": 1.0}
WINDOWS = {"0.3 s": 3, "0.5 s": 5, "1.0 s": 10}
TIE = 1e-6                                                  # degrees: a step this close to half a turn has no side


def used(d, speed, least):
    """Which frames a version uses: fast enough, and with a direction."""
    return np.isfinite(d) & (np.asarray(speed) >= least)


@njit(cache=True)
def _step(a, b):
    return 180.0 - (180.0 - (b - a)) % 360.0


@njit(cache=True)
def running(d, use, off):
    """-> total, signed sum, direction, each held where a frame isn't used; first used frame of each play (-1 = under 2 used frames, all blank)."""
    n = len(d); V, U, D = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan); first = np.full(len(off) - 1, -1)
    for p in range(len(off) - 1):
        j = np.flatnonzero(use[off[p]:off[p + 1]]) + off[p]
        if len(j) < 2:
            continue
        s = np.array([_step(d[j[i]], d[j[i + 1]]) for i in range(len(j) - 1)]); first[p] = j[0]; v = u = 0.0; c = d[j[0]]; i = 0
        for k in range(j[0], off[p + 1]):
            if i < len(s) and k == j[i + 1]:
                x = s[i]
                if abs(x) > 180 - TIE:                      # no side: as he has turned so far, else as he turns next
                    way = u
                    if abs(u) < TIE:
                        way = 0.0
                        for z in s[i + 1:]:
                            if TIE < abs(z) <= 180 - TIE:
                                way = z; break
                    x = -abs(x) if way < 0 else abs(x)
                v += abs(x); u += x; c = d[k]; i += 1
            V[k], U[k], D[k] = v, u, c
    return V, U, D, first


def fold(a):
    return np.abs(short_way(a))


def run_values(V, U, D, first, off):
    """Running total, net and start-to-now difference at every frame."""
    d0 = np.where(first >= 0, D[np.maximum(first, 0)], np.nan); return V, np.abs(U), fold(D - np.repeat(d0, np.diff(off)))


def trailing(V, U, D, first, off, w):
    """The same three over the last w steps back in time. Blank until w frames have passed since the first used frame."""
    n = len(V); i = np.arange(n); ok = np.repeat(np.where(first >= 0, first, n + w + 1), np.diff(off)) + w <= i; b = np.maximum(i - w, 0); f = lambda x: np.where(ok, x, np.nan)
    return f(V - V[b]), f(np.abs(U - U[b])), f(fold(D - D[b]))


def whole(V, U, D, first, off):
    """One total, net and start-to-now difference per play."""
    e = off[1:] - 1; return tuple(v[e] for v in run_values(V, U, D, first, off))


def inside(d, use, a, b):
    """Pieces from frame a to frame b (flat, both in): average angle (circle average, then folded), how much the directions agree (0 to 1), total, net. Nothing outside a piece is used."""
    a, b = np.asarray(a), np.asarray(b); size = b - a + 1; off = np.r_[0, np.cumsum(size)]; i = np.repeat(a - off[:-1], size) + np.arange(off[-1]); q, u = d[i], use[i]
    t, n, _ = whole(*running(q, u, off), off); r = np.radians(np.where(u, q, 0.0)); s = lambda v: np.add.reduceat(np.where(u, v, 0.0), off[:-1]); x, y, m = s(np.cos(r)), s(np.sin(r)), s(np.ones(len(q)))
    with np.errstate(invalid="ignore", divide="ignore"):
        agree = np.hypot(x, y) / m
    return np.where(m > 0, np.abs(signed_angle(np.degrees(np.arctan2(y, x)))), np.nan), agree, t, n


def left_inside(v, typ, g, rng=None):
    """% of the spread of v left inside the types, positions counted equally: with squares from the average, and with plain distances from the middle value.
    rng: shuffle the type numbers inside each position first."""
    ok = np.isfinite(v); v, typ, g = v[ok], np.unique(typ[ok], return_inverse=True)[1], np.unique(g[ok], return_inverse=True)[1]
    if rng is not None:
        o = np.argsort(g, kind="stable"); r = np.lexsort((rng.random(len(g)), g)); t = typ.copy(); t[o] = typ[r]; typ = t
    w = 1 / np.bincount(g)[g]; k = typ.max() + 1; m = np.bincount(typ, w * v, k) / np.bincount(typ, w, k); sq = (w * (v - m[typ]) ** 2).sum() / (w * (v - (w * v).sum() / w.sum()) ** 2).sum()
    def middle(lab):
        o = np.lexsort((v, lab)); c = np.cumsum(w[o]); e = np.flatnonzero(np.r_[lab[o][1:] != lab[o][:-1], True]); lo = np.r_[0, c[e][:-1]]; return v[o][np.minimum(np.searchsorted(c, (lo + c[e]) / 2), e)]
    return 100 * sq, 100 * (w * np.abs(v - middle(typ)[typ])).sum() / (w * np.abs(v - middle(np.zeros(len(v), int))[0])).sum()
