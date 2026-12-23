"""Speed layer: way 3 with one line in yd/s for every player, and gaps between types (LOG.md, 2026-12-22)."""
import numpy as np

from . import speedcut as C, speedtypes as Q

LINE = 0.4                                                  # yd/s (user's decision; replaces 9.35% of his max)
PAIR = (12.5, 1.25)
LIMIT = PAIR[0] / Q.PAIRS[0][0]
JUMP, SIDE, REACH = 3.0, 53.17, 2


def cut(s, line=LINE):
    """Way 3: the turns of speed, without rises and falls under `line` yd/s."""
    return C.crosses_zero(s, line / s.max()) if s.max() > 0 else np.zeros(0, np.int64)


def type_gaps(A):
    """A: average curves (speed in % of max, then yd/s^2). -> speed gap, acceleration gap, both together, for every two types."""
    gs, ga = Q.gaps(A[:, None], A[None]); return gs, ga, np.hypot(gs / PAIR[0], ga / PAIR[1])


def two_nearest(Z, C_, chunk=4000):
    """Closest and second closest type by the combined gap, and both gaps (Z and C_ in scaled numbers; gaps in units of the limits)."""
    n = len(Z); i1, i2, g1, g2 = np.zeros(n, int), np.full(n, -1), np.zeros(n), np.full(n, np.inf); cc = (C_ ** 2).sum(1)
    for a in range(0, n, chunk):
        q = Z[a:a + chunk]; D = np.maximum((q ** 2).sum(1)[:, None] + cc - 2 * q @ C_.T, 0); r = np.arange(len(q)); k = D.argmin(1); i1[a:a + chunk], g1[a:a + chunk] = k, D[r, k]
        if len(C_) > 1:
            D[r, k] = np.inf; k = D.argmin(1); i2[a:a + chunk], g2[a:a + chunk] = k, D[r, k]
    return i1, i2, np.sqrt(g1 / Q.N_PT) / LIMIT, np.sqrt(g2 / Q.N_PT) / LIMIT


def jumps(x, y, vendor):
    """Frames whose raw step from the frame before doesn't fit the vendor's own speed (a check only)."""
    step = np.r_[np.nan, np.hypot(np.diff(x), np.diff(y))]; return np.nan_to_num(np.abs(step * 10 - vendor), nan=0) > JUMP


def touches(flag, i0, i1, reach=REACH):
    """Does any flagged frame lie in [i0, i1] or within `reach` frames of it?"""
    c = np.r_[0, np.cumsum(flag)]; n = len(flag); return c[np.minimum(np.asarray(i1) + reach + 1, n)] > c[np.maximum(np.asarray(i0) - reach, 0)]
