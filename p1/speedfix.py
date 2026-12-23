"""Speed layer: way 3 without its side effect (LOG.md, 2026-12-22). A cut is a frame number inside the play."""
import numpy as np
from numba import njit

from .speedcut import MIN_LEN
from .speedfull import LINE


@njit(cache=True)
def found(s, line=LINE):
    """Going forward: a high becomes a cut once speed is `line` below it, a low once speed is `line` above it. The first move of `line` only sets the direction."""
    out, m, way, hi, lo, need = np.empty(len(s), np.int64), 0, 0, 0, 0, line - 1e-9
    for i in range(1, len(s)):
        if s[i] > s[hi] + 1e-9:
            hi = i
        if s[i] < s[lo] - 1e-9:
            lo = i
        if way >= 0 and s[hi] - s[i] >= need:
            if way:
                out[m] = hi; m += 1
            way, lo = -1, i
        elif way <= 0 and s[i] - s[lo] >= need:
            if way:
                out[m] = lo; m += 1
            way, hi = 1, i
    return out[:m].copy()


@njit(cache=True)
def apart(s, c):
    """The 3-frame minimum, on frames only: a cut too close to the snap or the end goes alone, then two cuts too close together both go, smallest change first."""
    c = c[(c >= MIN_LEN) & (len(s) - 1 - c >= MIN_LEN)]
    while len(c) > 1:
        j, best = -1, np.inf
        for i in range(len(c) - 1):
            d = abs(s[c[i + 1]] - s[c[i]])
            if c[i + 1] - c[i] < MIN_LEN and d < best:
                j, best = i, d
        if j < 0:
            break
        c = np.concatenate((c[:j], c[j + 2:]))
    return c


@njit(cache=True)
def cut(s, line=LINE):
    return apart(s, found(s, line))


def sides(s, c):
    """For each cut, the biggest change from it before the neighboring cut, the snap or the end: (before, after)."""
    e = np.r_[0, c, len(s) - 1]; return np.array([[max(abs(s[e[i - 1]:e[i] + 1] - s[e[i]])), max(abs(s[e[i]:e[i + 1] + 1] - s[e[i]]))] for i in range(1, len(e) - 1)]).reshape(-1, 2)


def turning_points(s, line=LINE):
    """The same turns found another way, with no going forward: a frame is a turn if, on both sides, speed gets `line` away from it before it passes it."""
    out = []
    for i in range(1, len(s) - 1):
        for k in (1, -1):
            d, hit = k * (s[i] - s), []
            for q in (d[:i][::-1], d[i + 1:]):
                far, past = np.flatnonzero(q >= line - 1e-9), np.flatnonzero(q < -1e-9); hit.append(len(far) > 0 and (not len(past) or far[0] < past[0]))
            if all(hit) and not (len(out) and out[-1][1] == k and (abs(s[out[-1][0]:i + 1] - s[i]) < line - 1e-9).all()):  # one frame per level turn
                out.append((i, k))
    return np.array([i for i, _ in out], int)


@njit(cache=True)
def real_moves(s, known, cuts, whole):
    """As in the line test. whole=False: the first and last segment count by their biggest move from the cut, not by the change to the snap or the end."""
    e = np.concatenate((np.array([0]), cuts, np.array([len(s) - 1]))); n = len(cuts) + 1; size, real = np.empty(n), np.empty(n, np.bool_)
    if not whole and len(cuts):
        a, b = cuts[0], cuts[-1]; e[0] = np.argmax(np.abs(s[:a + 1] - s[a])); e[-1] = b + np.argmax(np.abs(s[b:] - s[b]))
    for i in range(n):
        d = s[e[i + 1]] - s[e[i]]; size[i] = d; real[i] = d != 0 and (known[e[i + 1]] - known[e[i]]) * (1 if d > 0 else -1) >= abs(d) / 2
    return size, real


@njit(cache=True)
def count(s, known, lines, whole=True):
    """Fake cuts at each line: cuts found minus the changes of direction left when the fake rises and falls are taken out."""
    out = np.zeros(len(lines), np.int64)
    for j in range(len(lines)):
        c = cut(s, lines[j]); size, real = real_moves(s, known, c, whole); way = m = 0
        for i in range(len(size)):
            if real[i]:
                k = 1 if size[i] > 0 else -1
                m += way != 0 and k != way; way = k
        out[j] = len(c) - m
    return out
