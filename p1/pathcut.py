"""Path strategy (CLAUDE.md, Mixed Layers): one path per play by yards traveled, and cutting methods A to E.

Every method returns cut positions as point indices along the path (yards = index x spacing). Only distance is used;
frames are used once, to find standing still. Settings marked provisional are not approved by the user (LOG.md).
"""
from dataclasses import dataclass

import numpy as np
from numba import njit

from .preprocess import DEFAULTS, smooth

METHODS = ("A", "B", "C ratio", "C yards", "D ratio", "D yards", "E")
FORWARD = METHODS[:4]                       # go from start to end, so their last segment is unfinished
LEVELS = {"few": 0.75, "medium": 1.5, "many": 3.0}     # cuts per 10 yd


@dataclass(frozen=True)
class Settings:
    still_frames: int = 5                   # provisional
    still_yd: float = 0.25                  # provisional
    spacing: float = 0.1                    # yd between path points
    min_seg: float = 1.0                    # yd
    closed_yd: float = 0.5                  # provisional: "ends where it started"


# ---------------------------------------------------------------- the path
def still_runs(x, y, st=Settings()):
    """Runs of >= still_frames frames that stay within still_yd of the run's first frame: [(i0, i1)] inclusive."""
    out, i, n = [], 0, len(x)
    while i < n:
        j = i
        while j + 1 < n and np.hypot(x[j + 1] - x[i], y[j + 1] - y[i]) <= st.still_yd:
            j += 1
        if j - i + 1 >= st.still_frames:
            out.append((i, j)); i = j + 1
        else:
            i += 1
    return out


def collapse(x, y, st=Settings()):
    """Each standing-still run becomes one point (its mean); every other frame is unchanged."""
    px, py, i = [], [], 0
    for a, b in still_runs(x, y, st):
        px += list(x[i:a]) + [x[a:b + 1].mean()]; py += list(y[i:a]) + [y[a:b + 1].mean()]; i = b + 1
    return np.r_[px, x[i:]], np.r_[py, y[i:]]


def even_points(x, y, st=Settings()):
    """-> (n, 2) points evenly spaced by yards traveled, and the spacing. None if he never moves."""
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    if s[-1] < st.spacing:
        return None
    n = max(int(round(s[-1] / st.spacing)), 1)
    g = np.linspace(0, s[-1], n + 1)
    keep = np.r_[True, np.diff(s) > 0]
    return np.c_[np.interp(g, s[keep], x[keep]), np.interp(g, s[keep], y[keep])], s[-1] / n


def path(tr, st=Settings(), p=DEFAULTS):
    """Game trajectory with pre-snap frames -> dict(P, h, raw_yd, still_frames) or None."""
    k = np.asarray(tr["k"]); xs, ys = smooth(tr["x"], tr["y"], p=p)[:2]
    x, y = xs[k >= 0], ys[k >= 0]
    if len(x) < 2:
        return None
    r = even_points(*collapse(x, y, st), st)
    if r is None:
        return None
    return {"P": r[0], "h": r[1], "raw_yd": float(np.hypot(np.diff(x), np.diff(y)).sum()),
            "still_frames": sum(b - a + 1 for a, b in still_runs(x, y, st)), "frames": len(x)}


def frame_yards(tr, st=Settings(), p=DEFAULTS):
    """Post-snap frame numbers, the yards traveled at each (constant while standing still), and the path's corner points
    (yards, x, y) before even spacing. Used to find the same place on two versions of one play, never for cutting."""
    k = np.asarray(tr["k"]); xs, ys = smooth(tr["x"], tr["y"], p=p)[:2]; q = k >= 0; x, y = xs[q], ys[q]
    first = np.ones(len(x), bool)
    for a, b in still_runs(x, y, st):
        first[a + 1:b + 1] = False
    px, py = collapse(x, y, st); s = np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
    return k[q], s[np.cumsum(first) - 1], (s, px, py)


def crop(knots, a, b, st=Settings()):
    """The part of a path between yards a and b, evenly spaced again. None if nothing is left."""
    s, x, y = knots; keep = np.r_[True, np.diff(s) > 0]; s, x, y = s[keep], x[keep], y[keep]
    if b - a < st.spacing:
        return None
    g = np.r_[a, s[(s > a) & (s < b)], b]
    return even_points(np.interp(g, s, x), np.interp(g, s, y), st)


def turn_deg(line, next_line, both_line):
    """How sharply two neighboring segments meet, from their three straight-line distances: 0 = carries straight on,
    180 = comes straight back. NaN if a segment ends where it started."""
    a, b, c = (np.asarray(v, float) for v in (line, next_line, both_line))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (c * c - a * a - b * b) / (2 * a * b)
    return np.where((a > 1e-6) & (b > 1e-6), np.degrees(np.arccos(np.clip(q, -1, 1))), np.nan)


# ---------------------------------------------------------------- the methods
@njit(cache=True)
def _d(P, i, j):
    return np.hypot(P[j, 0] - P[i, 0], P[j, 1] - P[i, 1])


@njit(cache=True)
def _to_stretch(P, k, i, j):
    """Distance from point k to the straight stretch between points i and j (not the endless line)."""
    ax, ay = P[i, 0], P[i, 1]; bx, by = P[j, 0] - ax, P[j, 1] - ay
    px, py = P[k, 0] - ax, P[k, 1] - ay; L2 = bx * bx + by * by
    t = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, (px * bx + py * by) / L2))
    return np.hypot(px - t * bx, py - t * by)


@njit(cache=True)
def _forward(P, h, kind, v, m):
    n = len(P); out = np.zeros(n, np.int64); c = 0; i = 0
    for j in range(1, n - 1):
        if j - i < m:
            continue
        L = (j - i) * h; d = _d(P, i, j)
        if kind == 0:
            hit = L >= v - 1e-9
        elif kind == 1:
            hit = d >= v - 1e-9
        elif kind == 2:
            hit = L > v * d + 1e-9
        else:
            hit = L - d > v + 1e-9
        if hit:
            out[c] = j; c += 1; i = j
    return out[:c]


@njit(cache=True)
def _whole(P, h, kind, v, m):
    n = len(P); mark = np.zeros(n, np.bool_)
    stack = [(0, n - 1)]
    while len(stack):
        i, j = stack.pop()
        if j - i < 2 * m:
            continue
        best = -1.0; at = -1
        for k in range(i + m, j - m + 1):
            g = _to_stretch(P, k, i, j) if kind == 6 else _d(P, i, k) + _d(P, k, j)
            if g > best + 1e-12:
                best = g; at = k
        L = (j - i) * h; d = _d(P, i, j)
        if kind == 4:
            hit = L > v * d + 1e-9
        elif kind == 5:
            hit = L - d > v + 1e-9
        else:
            hit = best > v + 1e-9
        if hit:
            mark[at] = True; stack.append((i, at)); stack.append((at, j))
    return np.flatnonzero(mark)


def cut(P, h, method, v, st=Settings()):
    """Cut positions as point indices, strictly inside the path."""
    kind = METHODS.index(method); m = _min_points(h, st)
    return (_forward if kind < 4 else _whole)(P, h, kind, float(v), m)


# ---------------------------------------------------------------- tuning
RANGE = {"A": (1.0, 60.0), "B": (0.5, 60.0), "C ratio": (1.0, 20.0), "C yards": (0.0, 40.0),
         "D ratio": (1.0, 20.0), "D yards": (0.0, 40.0), "E": (0.0, 40.0)}


@njit(cache=True)
def _count(F, off, hs, ms, kind, v):
    c = 0
    for q in range(len(hs)):
        P = F[off[q]:off[q + 1]]
        c += len(_forward(P, hs[q], kind, v, ms[q]) if kind < 4 else _whole(P, hs[q], kind, v, ms[q]))
    return c


def _min_points(h, st):
    return max(int(np.ceil(st.min_seg / h - 1e-6)), 1)


def rater(paths, method, st=Settings()):
    """-> function: setting -> cuts per 10 yd over all paths together."""
    F = np.concatenate([p["P"] for p in paths]); n = np.array([len(p["P"]) for p in paths]); hs = np.array([p["h"] for p in paths])
    off = np.r_[0, np.cumsum(n)]; ms = np.array([_min_points(h, st) for h in hs]); yd = ((n - 1) * hs).sum()
    return lambda v: 10 * _count(F, off, hs, ms, METHODS.index(method), float(v)) / yd


def rate(paths, method, v, st=Settings()):
    return rater(paths, method, st)(v)


def tune(paths, method, target, st=Settings(), tol=0.01, steps=50):
    """Setting that gives `target` cuts per 10 yd over all paths together. A larger setting gives fewer cuts."""
    f = rater(paths, method, st); lo, hi = RANGE[method]; off = 1.0 if "ratio" in method else 0.0   # ratios are searched as excess over 1
    lo, hi = np.log(max(lo - off, 1e-6)), np.log(hi - off)
    for _ in range(steps):
        mid = (lo + hi) / 2; v = off + np.exp(mid); r = f(v)
        if abs(r / target - 1) <= tol / 4:
            break
        lo, hi = (mid, hi) if r > target else (lo, mid)
    if abs(r / target - 1) > tol:
        raise ValueError(f"{method}: closest rate to {target} is {r:.3f}")
    return float(v), float(r)


# ---------------------------------------------------------------- segments
@njit(cache=True)
def stray(Q):
    """Farthest point from the straight stretch between start and end."""
    b = 0.0
    for k in range(len(Q)):
        b = max(b, _to_stretch(Q, k, 0, len(Q) - 1))
    return b


def segments(P, h, cuts, method, st=Settings()):
    """One dict per segment. next_line and both_line with `line` are the three corner distances (NaN for the last)."""
    b = np.r_[0, cuts, len(P) - 1].astype(int); out = []
    for q, (i, j) in enumerate(zip(b[:-1], b[1:])):
        last = q == len(b) - 2; line = _d(P, i, j)
        out.append({"seg": q, "i0": i, "i1": j, "yd0": i * h, "yd1": j * h, "yd": (j - i) * h, "line": line,
                    "stray": stray(P[i:j + 1]), "closed": line < st.closed_yd, "unfinished": last and method in FORWARD,
                    "next_line": np.nan if last else _d(P, j, b[q + 2]),
                    "both_line": np.nan if last else _d(P, i, b[q + 2])})
    return out


def turned(Q, extra=None, st=Settings()):
    """Segment moved to start at 0 and turned so its end (closed: its farthest point) is to the right."""
    R = Q - Q[0]; e = R[-1]
    if np.hypot(*e) < st.closed_yd:
        e = R[np.argmax(np.hypot(R[:, 0], R[:, 1]))]
    c, s = e / max(np.hypot(*e), 1e-12); M = np.array([[c, -s], [s, c]])
    return R @ M if extra is None else (R @ M, (extra - Q[0]) @ M)
