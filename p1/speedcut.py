"""Speed layer: three ways of cutting a play, from its speed alone (LOG.md, 2026-12-22). A cut is a frame number inside the play.

Every way keeps all segments, the last one too, at least MIN_LEN frames long. x and y are shares (0 to 1) of his max, the highest speed of the play."""
import numpy as np
from numba import njit

MIN_LEN = 3
WAYS = ("Set frames", "Set change in speed", "Acceleration crosses 0")


@njit(cache=True)
def set_frames(s, n):
    return np.arange(n, len(s) - MIN_LEN, n).astype(np.int64)


@njit(cache=True)
def set_change(s, x):
    out, m, a, step = np.empty(len(s), np.int64), 0, 0, x * s.max() - 1e-9
    for i in range(1, len(s) - MIN_LEN):
        if i - a >= MIN_LEN and abs(s[i] - s[a]) >= step and step > 0:
            out[m] = a = i; m += 1
    return out[:m].copy()


@njit(cache=True)
def turns(s):
    """Frames where speed stops rising (+1) or stops falling (-1). If speed stays level there, the first level frame."""
    at, kind, m, way, last = np.empty(len(s), np.int64), np.empty(len(s), np.int64), 0, 0, 0
    for i in range(1, len(s)):
        d = s[i] - s[i - 1]
        if abs(d) <= 1e-9:
            continue
        w = 1 if d > 0 else -1
        if way and w != way:
            at[m], kind[m] = last, way; m += 1
        way, last = w, i
    return at[:m].copy(), kind[:m].copy()


def most_turns(at, n):
    """The most of these turns that can be kept with every segment, the first and last too, at least MIN_LEN frames long."""
    m = last = 0
    for q in at:
        if q - last >= MIN_LEN and n - 1 - q >= MIN_LEN:
            m += 1; last = q
    return m


@njit(cache=True)
def crosses_zero(s, y):
    """The turns of speed, without the weak ones: smallest change first, a turn next to an end alone, two neighbors together."""
    at, kind = turns(s); n = len(at); p = np.empty(n + 2, np.int64); k = np.zeros(n + 2, np.int64); p[0] = 0; p[n + 1] = len(s) - 1; p[1:n + 1] = at; k[1:n + 1] = kind; n += 2; need = y * s.max() - 1e-9
    while n > 2:
        j, best = -1, np.inf
        for i in range(n - 1):
            d = (s[p[i]] - s[p[i + 1]]) * k[i] if k[i] else (s[p[i + 1]] - s[p[i]]) * k[i + 1]      # how far speed moves, minus if the wrong way
            if (d < need or d <= 1e-9 or p[i + 1] - p[i] < MIN_LEN) and d < best:
                j, best = i, d
        if j < 0:
            break
        a, b = max(j, 1), min(j + 1, n - 2)                                                         # the ends always stay
        m = b - a + 1; p[a:n - m] = p[b + 1:n].copy(); k[a:n - m] = k[b + 1:n].copy(); n -= m
    return p[1:n - 1].copy()


@njit(cache=True)
def cut(s, way, v):
    if way == 0:
        return set_frames(s, int(v))
    return set_change(s, v) if way == 1 else crosses_zero(s, v)


@njit(cache=True)
def cut_all(s, off, way, v):
    """Cuts of every play in one list, and how many each play has. off: first row of each play, plus the end."""
    out, t, n = np.empty(len(s), np.int64), 0, np.zeros(len(off) - 1, np.int64)
    for i in range(len(off) - 1):
        c = cut(s[off[i]:off[i + 1]], way, v); n[i] = len(c)
        out[t:t + len(c)] = c; t += len(c)
    return out[:t].copy(), n


def tune(rate, target, lo=0.0, hi=1.0, tol=1e-4):
    """The share whose rate is closest to the target; rate falls as the share grows. Returns lo if even that gives too few cuts."""
    if rate(lo) <= target:
        return lo
    while hi - lo > tol / 4:
        m = (lo + hi) / 2; lo, hi = (m, hi) if rate(m) > target else (lo, m)
    return min((round(lo, 4), round(hi, 4)), key=lambda v: abs(rate(v) - target))


@njit(cache=True)
def matched(a, b, near=3):
    """Number of one-to-one matches between two sorted lists of cuts, within `near` frames."""
    i = j = m = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= near:
            m += 1; i += 1; j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return m
