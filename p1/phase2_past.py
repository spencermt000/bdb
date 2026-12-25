"""Phase 2: the past-only numbers of every frame, fast (LOG.md, 2026-12-23). `past` in phase2_tables is the reference: it runs the layers' own functions on the play cut at each frame. This gives the same numbers.

Cutting a play at frame f changes the smoothing only at f - 1 and f (5-frame window), so everything before is worked out once."""
import numpy as np
from numba import njit
from scipy.signal import savgol_coeffs

from .angle import STILL
from .angle_cut import fill_blank, sided
from .together import ST

W, DT = 5, .1
MID = [savgol_coeffs(W, 2, deriv=d, delta=DT, use="dot") for d in (0, 1)]
EDGE = [[savgol_coeffs(W, 2, deriv=d, delta=DT, pos=p, use="dot") for p in range(W)] for d in (0, 1)]


@njit(cache=True)
def stands(x, y, still_frames, still_yd):
    """pathcut.still_runs and the yards of pathcut.frame_yards. -> frames standing still at the start, yards traveled at the last frame."""
    n = len(x); i = 0; held = 0; yd = 0.; px = py = 0.; any_ = False
    while i < n:
        j = i
        while j + 1 < n and np.hypot(x[j + 1] - x[i], y[j + 1] - y[i]) <= still_yd: j += 1
        if j - i + 1 >= still_frames:
            qx, qy, nx = x[i:j + 1].mean(), y[i:j + 1].mean(), j + 1
            if i == 0: held = j + 1
        else: qx, qy, nx = x[i], y[i], i + 1
        if any_: yd += np.hypot(qx - px, qy - py)
        px, py, any_, i = qx, qy, True, nx
    return held, yd


def fast(k, x, y, zero=None, slow=None):
    """Frames x 7, in the order of phase2_tables.PAST. slow: the reference, used where fewer than 5 frames exist."""
    k, x, y = np.asarray(k), np.asarray(x, float), np.asarray(y, float); z = int((k < 0).sum()); n = len(k); out = np.full((n - z, 7), np.nan)
    if n < W: return slow(k, x, y)
    V = np.lib.stride_tricks.sliding_window_view(np.stack([x, y]), W, axis=1); full = [np.concatenate([np.stack([V[:, 0] @ EDGE[d][p] for p in (0, 1)], 1), V @ MID[d], np.zeros((2, 2))], 1) for d in (0, 1)]; last = [np.stack([V @ EDGE[d][p] for p in (3, 4)], 2) for d in (0, 1)]
    way = lambda u, v, s: np.where(s < STILL, np.nan, (lambda q: np.where(q >= 360, 0., q))(np.degrees(np.arctan2(u, v)) % 360)); s0 = np.hypot(*full[1]); d0 = way(*full[1], s0); s1 = np.hypot(*last[1]); d1 = way(*last[1], s1); best = np.maximum.accumulate(np.where(np.arange(n) >= z, s0, -1.))
    if z < W - 1:
        m = min(W - 1 - z, n - z); out[:m] = slow(k[:z + m], x[:z + m], y[:z + m])
    for f in range(max(W - 1 - z, 0), n - z):
        g = z + f; w = g - W + 1; s = s1[w, 1]; top = max(best[g - 2] if g >= 2 else -1., s1[w, 0] if g - 1 >= z else -1., s); xs = np.empty(f + 1); ys = np.empty(f + 1); xs[:], ys[:] = full[0][0, z:g + 1], full[0][1, z:g + 1]; b = min(2, f + 1); xs[-b:], ys[-b:] = last[0][0, w, 2 - b:], last[0][1, w, 2 - b:]
        h, yd = stands(xs, ys, ST.still_frames, ST.still_yd); d = d0[:g + 1].copy(); d[-2:] = d1[w]
        if h:
            p = d[z:]; good = np.flatnonzero(np.isfinite(p[h:])); p[:h] = p[h + good[0]] if len(good) else np.nan; p = fill_blank(p)
        else: p = fill_blank(d)[z:]
        net = 0.
        if h < len(p) and np.isfinite(p).all() and len(p) > 1: t = np.r_[0, np.cumsum(sided(p))]; net = abs(t[-1] - t[h])
        out[f] = s, top, 100 * s / top if top > STILL else 0., (s - s1[w, 0]) / DT, yd, net, np.nan if zero is None else abs((p[-1] - zero + 180) % 360 - 180)
    return out
