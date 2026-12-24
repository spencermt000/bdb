"""Angle layer: how sudden his turns are (LOG.md, 2026-12-23). Unsigned rate of turn per frame, in four versions, as is and with standing still filled in.

Flat arrays hold many plays, `off` = where each play starts. A = deg/s, B = topped out, C = % of his own highest, D = rank among game frames at about the same speed.
"""
import numpy as np

from .angle import STILL, short_way, turn_rate
from .pathcut import Settings, still_runs
from .preprocess import smooth

TOPS = (180, 360, 720)
FAST = 1.0                                                  # yd/s: C's second way takes the highest over these frames
C_WAYS = ("C, every frame", "C, 1 yd/s or faster", "C, topped at 360")
OWN, ALL = "D, own position", "D, all positions"
VERSIONS = ("A", *(f"B, top {t}" for t in TOPS), *C_WAYS, OWN, ALL)
BAND, LEAST = 0.25, 1000                                    # yd/s, frames
FLAT = 1e-6                                                 # deg/s: under this a play never turns
TIE = 1e-6                                                  # degrees


def fill(d, still):
    """Direction on standing-still frames, filled evenly between the good frame before and after, shortest way. Held if one side has none, unchanged if neither has."""
    d, still = np.asarray(d, float).copy(), np.asarray(still, bool); good = np.flatnonzero(~still & np.isfinite(d)); e = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
    if not len(good):
        return d
    step = short_way(np.diff(d[good]))
    for a, b in zip(e[::2], e[1::2]):                       # still from a to b - 1
        k = np.searchsorted(good, a); i = np.arange(a, b)
        if k == 0 or k == len(good):
            d[a:b] = d[good[0 if k == 0 else -1]]; continue
        p, q = good[k - 1], good[k]; s = step[k - 1]
        if abs(s) > 180 - TIE:                              # no side: as he was last turning, else as he turns next
            z = np.r_[step[:k - 1][::-1], step[k:]]; z = z[(abs(z) > TIE) & (abs(z) < 180 - TIE)]; s = -abs(s) if len(z) and z[0] < 0 else abs(s)
        d[a:b] = (d[p] + s * (i - p) / (q - p)) % 360
    return d


def frames(k, x, y):
    """One play or rep -> speed, standing still, direction and unsigned rate as is and filled, for frames since the snap. Frames before it (k < 0) only help the first ones."""
    k = np.asarray(k); xs, ys, vx, vy = smooth(x, y)[:4]; v = np.hypot(vx, vy); d = np.degrees(np.arctan2(vx, vy)) % 360; d = np.where(v < STILL, np.nan, np.where(d >= 360, 0.0, d)); q = k >= 0
    still = np.zeros(q.sum(), bool)
    for a, b in still_runs(xs[q], ys[q], Settings()): still[a:b + 1] = True
    r = np.abs(turn_rate(d))[q]
    if not still.any():
        return v[q], still, d[q], r, d[q], r
    f = d.copy(); f[q] = fill(d[q], still)
    if still[0]: f = f[q]                                   # held from the snap on, so what came before it is not used
    return v[q], still, d[q], r, f[-q.sum():], np.abs(turn_rate(f))[-q.sum():]


def highest(r, off):
    """Highest per play, blank if a play has no value."""
    m = np.maximum.reduceat(np.where(np.isfinite(r), r, -np.inf), off[:-1]); return np.where(np.isfinite(m), m, np.nan)


def average(r, off):
    ok = np.isfinite(r); n = np.add.reduceat(ok.astype(float), off[:-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.add.reduceat(np.where(ok, r, 0.0), off[:-1]) / n


def own_highest(r, speed, off):
    """C's three highest values per play, in deg/s."""
    return highest(r, off), highest(np.where(speed >= FAST, r, np.nan), off), highest(np.minimum(r, 360), off)


def share(r, top, off):
    """% of the play's highest. Blank if the play never turns."""
    t = np.where(top > FLAT, top, np.nan); return 100 * r / np.repeat(t, np.diff(off))


class Normal:
    """What is normal at each speed: the frames of the reference by speed band. rank() gives 0 to 100, equal values share the middle."""

    def __init__(self, speed, rate, weight=None, least=LEAST):
        ok = np.isfinite(rate); s, r = np.asarray(speed)[ok], np.asarray(rate)[ok]; w = np.ones(len(s)) if weight is None else np.asarray(weight)[ok]
        n = np.bincount((s / BAND).astype(int)); e, c = [0], 0
        for i, m in enumerate(n):
            c += m
            if c >= least: e.append(i + 1); c = 0
        if c and len(e) > 1: e[-1] = len(n)                 # what is left over joins the last band
        if len(e) == 1: e.append(len(n))
        self.edges = np.array(e) * BAND; self.top = s.max(); b = self.band(s); o = np.lexsort((r, b)); b, r, w = b[o], r[o], w[o]; cut = np.searchsorted(b, np.arange(len(e)))
        self.r = [r[i:j] for i, j in zip(cut, cut[1:])]; self.c = [np.r_[0, np.cumsum(w[i:j])] for i, j in zip(cut, cut[1:])]

    def band(self, speed):
        return np.clip(np.searchsorted(self.edges, speed, side="right") - 1, 0, len(self.edges) - 2)

    def rank(self, speed, rate):
        rate = np.asarray(rate, float); out = np.full(len(rate), np.nan); b = np.where(np.isfinite(rate), self.band(speed), -1)
        for i, (r, c) in enumerate(zip(self.r, self.c)):
            q = np.flatnonzero(b == i); out[q] = 50 * (c[np.searchsorted(r, rate[q], "left")] + c[np.searchsorted(r, rate[q], "right")]) / c[-1]
        return out


def versions(rate, speed, off, every, own=None, g=None):
    """{version: value per frame}, and C's three highest in deg/s. every, own: Normal for all positions, {position: Normal}. g: position per frame."""
    top = own_highest(rate, speed, off); out = {"A": rate} | {f"B, top {t}": np.minimum(rate, t) for t in TOPS} | {n: share(np.minimum(rate, 360) if i == 2 else rate, t, off) for i, (n, t) in enumerate(zip(C_WAYS, top))}
    if own is not None:
        out[OWN] = np.full(len(rate), np.nan)
        for p, z in own.items(): q = g == p; out[OWN][q] = z.rank(speed[q], rate[q])
    out[ALL] = every.rank(speed, rate); return out, top


def made_up(seconds, speed, start=0.0, turn=90.0, before=1.0, after=1.0, dt=0.1):
    """x, y every dt: straight, then an even turn over `seconds` starting `start` of a frame after a frame, then straight. Also the true direction."""
    n = int(round((before + seconds + after) / dt)) + 1; t = np.arange(n) * dt; f = np.arange(0, n * 100) * dt / 100; t0 = before + start * dt
    d = lambda u: turn * np.clip((u - t0) / seconds, 0, 1); m = np.radians(d(f + dt / 200)); g = speed * dt / 100; x, y = np.r_[0, np.cumsum(np.sin(m) * g)], np.r_[0, np.cumsum(np.cos(m) * g)]
    return x[::100][:n], y[::100][:n], d(t)
