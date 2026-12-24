"""Angle layer: splitting a play into turns and holds (LOG.md, 2026-12-23). Frames count from the first frame after the snap hold.

A turn is a pair of frames (first, last). r = signed running total of the change of angle in degrees, 0 at the first frame. No method sees speed.
"""
import numpy as np
from numba import njit

COSTS, LINES1 = (10., 30., 100., 300., 1000., 3000.), (10., 15., 20., 30., 45., 60., 90.)
HIGH, LOW = (15., 20., 30., 45., 60., 90., 120., 180.), (5., 10., 15., 20., 30., 45.)
WINDOWS, SPREAD = (3, 5, 7, 9, 11, 15), (2., 3., 5., 8., 12., 18., 25., 35., -1.)          # -1 = the play's own average
METHODS = ("1. slope changes", "2. rate peaks", "3. variance spikes", "4. no turns")
SETTINGS = [(0, a, b) for a in COSTS for b in LINES1] + [(1, a, b) for a in HIGH for b in LOW if b <= a] + [(2, float(a), b) for a in WINDOWS for b in SPREAD] + [(3, 0., 0.)]
PAPER = {1: (1, 15., 5.), 2: (2, 5., -1.)}


# ---------------------------------------------------------------- 1. slope changes
@njit(cache=True)
def _seg(S0, S1, S2, s, l):
    """Cost of points s+1..l on a line from value p at s to q at l: A qq + B pq + C q + D + E p + F pp."""
    m = l - s; y0 = S0[l + 1] - S0[s + 1]; y1 = S1[l + 1] - S1[s + 1] - s * y0; y2 = S2[l + 1] - S2[s + 1]
    su, suu = (m + 1) / 2, (m + 1) * (2 * m + 1) / (6 * m); return suu, 2 * (su - suu), -2 * y1 / m, y2, -2 * (y0 - y1 / m), m - 2 * su + suu


@njit(cache=True)
def cpop(y, cost):
    """Connected straight lines through y (one value per frame) with the smallest squared misfit + cost per cut. Exact, by the CPOP recursion.
    -> frames of the first point, the cuts and the last point, and the line's values there."""
    n = len(y)
    if n < 2: return np.zeros(1, np.int64), y[:1].copy()
    i = np.arange(n); S0, S1, S2 = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    for k in range(n): S0[k + 1] = S0[k] + y[k]; S1[k + 1] = S1[k] + k * y[k]; S2[k + 1] = S2[k] + y[k] ** 2
    cap = 64 * n + 64; a, b, c = np.zeros(cap), np.zeros(cap), np.zeros(cap); at, prev = np.zeros(cap, np.int64), np.zeros(cap, np.int64); alive = np.zeros(cap, np.bool_)
    a[0], b[0], c[0], at[0], prev[0], alive[0] = 1., -2 * y[0], y[0] ** 2, 0, -1, True; m = 1
    for l in range(1, n):
        qa, qb, qc = np.zeros(m), np.zeros(m), np.zeros(m); who = np.zeros(m, np.int64); k = 0; best = np.inf; last = -1
        for j in range(m):
            if not alive[j]: continue
            if at[j] != last: last = at[j]; A, B, C, D, E, F = _seg(S0, S1, S2, last, l)
            P = a[j] + F; e = b[j] + E; qa[k] = A - B * B / (4 * P); qb[k] = C - e * B / (2 * P); qc[k] = c[j] + D - e * e / (4 * P) + (cost if last > 0 else 0.); who[k] = j; low = qc[k] - qb[k] ** 2 / (4 * qa[k]); best = min(best, low); k += 1
        for j in range(k):                                  # can never win again, whatever comes
            if qc[j] - qb[j] ** 2 / (4 * qa[j]) > best + 2 * cost + 1e-6: alive[who[j]] = False
        cur = 0                                             # the lowest curve from left to right
        for j in range(1, k):
            if qa[j] < qa[cur] - 1e-12 or (abs(qa[j] - qa[cur]) <= 1e-12 and (qb[j] > qb[cur] or (qb[j] == qb[cur] and qc[j] < qc[cur]))): cur = j
        x = -np.inf; keep = np.zeros(k, np.bool_)
        while True:
            keep[cur] = True; nx, to = np.inf, -1
            for j in range(k):
                if j == cur: continue
                da, db, dc = qa[j] - qa[cur], qb[j] - qb[cur], qc[j] - qc[cur]
                if abs(da) < 1e-12:
                    if db >= 0: continue
                    z = -dc / db
                else:
                    disc = db * db - 4 * da * dc
                    if disc <= 0: continue
                    z = (-db - np.sqrt(disc)) / (2 * da)    # where j goes under the current one
                if z > x + 1e-9 and z < nx: nx, to = z, j
            if to < 0: break
            x, cur = nx, to
        for j in range(k):
            if keep[j] and m < cap: a[m], b[m], c[m], at[m], prev[m], alive[m] = qa[j], qb[j], qc[j], l, who[j], True; m += 1
        if m >= cap - k: raise ValueError("too many curves")
        if l == n - 1:
            j = -1; low = np.inf
            for q in range(m):
                if at[q] == l and c[q] - b[q] ** 2 / (4 * a[q]) < low: low = c[q] - b[q] ** 2 / (4 * a[q]); j = q
    cuts, vals = [n - 1], [-b[j] / (2 * a[j])]
    while prev[j] >= 0:
        p = prev[j]; A, B, C, D, E, F = _seg(S0, S1, S2, at[p], at[j]); vals.append(-(b[p] + E + B * vals[-1]) / (2 * (a[p] + F))); cuts.append(at[p]); j = p
    return np.array(cuts[::-1]), np.array(vals[::-1])


@njit(cache=True)
def steep(cuts, vals, line):
    """Lines steeper than `line` deg/s are turns; neighbors going the same way are one."""
    out = []; side = 0
    for k in range(len(cuts) - 1):
        s = (vals[k + 1] - vals[k]) / (cuts[k + 1] - cuts[k]) * 10; z = 0 if abs(s) <= line else 1 if s > 0 else -1
        if z != 0 and z == side: out[-1] = (out[-1][0], cuts[k + 1])
        elif z != 0: out.append((cuts[k], cuts[k + 1]))
        side = z
    return _arr(out)


@njit(cache=True)
def _arr(out):
    z = np.zeros((len(out), 2), np.int64)
    for k in range(len(out)): z[k, 0], z[k, 1] = out[k]
    return z


# ---------------------------------------------------------------- 2. rate peaks
@njit(cache=True)
def peaks(r, high, low):
    """Steps in a row, same side, at or over `low` deg/s, with one over `high`."""
    out = []; n = len(r); i = 1
    while i < n:
        v = (r[i] - r[i - 1]) * 10
        if abs(v) < low: i += 1; continue
        j, top = i, abs(v)
        while j + 1 < n and (r[j + 1] - r[j]) * v > 0 and abs(r[j + 1] - r[j]) * 10 >= low: j += 1; top = max(top, abs(r[j] - r[j - 1]) * 10)
        if top > high: out.append((i - 1, j))
        i = j + 1
    return _arr(out)


# ---------------------------------------------------------------- 3. variance spikes
@njit(cache=True)
def spread(r, window):
    """Squared circular standard deviation (degrees squared) of the angle in a window around every frame, cut short at the ends."""
    n = len(r); h = window // 2; out = np.zeros(n)
    for i in range(n):
        s = c = 0.; a, b = max(0, i - h), min(n, i + h + 1)
        for j in range(a, b): t = np.radians(r[j] - r[i]); s += np.sin(t); c += np.cos(t)
        R = np.sqrt(s * s + c * c) / (b - a); out[i] = -2 * np.log(min(max(R, 1e-9), 1.)) * (180 / np.pi) ** 2
    return out


@njit(cache=True)
def spikes(r, s, line, least=0.):
    """Frames in a row where the spread is over the line (degrees; under 0 = the play's average). least = smallest size kept."""
    n = len(s); L = s.mean() if line < 0 else line ** 2; out = []; i = 0
    while i < n:
        if s[i] <= L + 1e-9: i += 1; continue
        j = i
        while j + 1 < n and s[j + 1] > L + 1e-9: j += 1
        a, b = (i, j) if j > i else (max(i - 1, 0), min(i + 1, n - 1))
        if abs(r[b] - r[a]) >= least and b > a: out.append((a, b))
        i = j + 1
    return _arr(out)


def find(r, setting):
    m, a, b = setting; r = np.asarray(r, float)
    if m == 3 or len(r) < 2: return np.zeros((0, 2), np.int64)
    return steep(*cpop(r, a), b) if m == 0 else peaks(r, a, b) if m == 1 else spikes(r, spread(r, int(a)), b)


def find_all(r):
    """Every setting in SETTINGS, each part worked out once."""
    r = np.asarray(r, float)
    if len(r) < 2: return [np.zeros((0, 2), np.int64)] * len(SETTINGS)
    C = {a: cpop(r, a) for a in COSTS}; S = {float(w): spread(r, w) for w in WINDOWS}; return [steep(*C[a], b) if m == 0 else peaks(r, a, b) if m == 1 else spikes(r, S[a], b) if m == 2 else np.zeros((0, 2), np.int64) for m, a, b in SETTINGS]


def sizes(r, t):
    return r[t[:, 1]] - r[t[:, 0]] if len(t) else np.zeros(0)


# ---------------------------------------------------------------- scoring
@njit(cache=True)
def match(T, ts, D, ds):
    """T, D: real and given turns, ts, ds: their sizes with side. One to one, closest overlap first.
    -> for every real turn: the matched one (-1), is it split, is it joined, there but the other way around; for every given turn: its real one (-1), is it invented."""
    n, m = len(T), len(D); to, fr = np.full(n, -1), np.full(m, -1); split, joined, other = np.zeros(n, np.bool_), np.zeros(n, np.bool_), np.zeros(n, np.bool_); inv = np.zeros(m, np.bool_); near = np.zeros((n, m)); ov = np.zeros((n, m)); fits = np.zeros((n, m), np.bool_)
    for i in range(n):
        L = T[i, 1] - T[i, 0]
        for j in range(m):
            ov[i, j] = max(0, min(T[i, 1], D[j, 1]) - max(T[i, 0], D[j, 0])); M = D[j, 1] - D[j, 0]; near[i, j] = ov[i, j] / (L + M - ov[i, j])
            fits[i, j] = ov[i, j] > 0 and abs(T[i, 0] + T[i, 1] - D[j, 0] - D[j, 1]) / 2 <= max(3, L / 2) and M <= 3 * L + 5
    while True:
        best, p, q = 0., -1, -1
        for i in range(n):
            for j in range(m):
                if to[i] < 0 and fr[j] < 0 and fits[i, j] and ts[i] * ds[j] > 0 and near[i, j] > best: best, p, q = near[i, j], i, j
        if p < 0: break
        to[p], fr[q] = q, p
    for i in range(n):
        k = 0
        for j in range(m):
            if ts[i] * ds[j] > 0 and 2 * ov[i, j] >= D[j, 1] - D[j, 0]: k += 1
            if to[i] < 0 and fr[j] < 0 and fits[i, j] and ts[i] * ds[j] < 0: other[i] = True
        split[i] = k > 1
    for j in range(m):
        k = 0
        for i in range(n): k += 2 * ov[i, j] >= T[i, 1] - T[i, 0]
        if k > 1:
            for i in range(n):
                if 2 * ov[i, j] >= T[i, 1] - T[i, 0]: joined[i] = True
        inv[j] = fr[j] < 0 and 2 * ov[:, j].sum() < D[j, 1] - D[j, 0]
    return to, split, joined, other, fr, inv


# ---------------------------------------------------------------- made-up plays
SIZES, LENGTHS, HOLDS, DRIFT = (15, 30, 45, 90, 135, 180), (2, 3, 5, 10, 20, 30), (3, 20), (0, 5, 10)
SHAPES = ("even", "humped", "bend then snap")


def shape(kind, n):
    """Share of the turn made in each of its n steps."""
    if kind == 0: w = np.ones(n)
    elif kind == 1: w = np.sin(np.pi * (np.arange(n) + .5) / n) ** 2
    else: w = np.r_[np.full(n - 2, .4 / (n - 2)), .3, .3]
    return w / w.sum()


def plan(rng, turns):
    """Turns (size with side, length, shape), holds between them and the drift of every hold (deg/s with side), in frames."""
    s = rng.choice(SIZES, turns) * rng.choice([-1, 1], turns); L = rng.choice(LENGTHS, turns); k = np.array([rng.integers(3 if l >= 10 else 2) for l in L], int); h = rng.integers(HOLDS[0], HOLDS[1] + 1, max(turns - 1, 0)); d = rng.choice(DRIFT, turns + 1) * rng.choice([-1, 1], turns + 1); return s, L, k, h, d


def needs(p):
    return int(p[1].sum() + p[3].sum() + 2 * HOLDS[0])


def lay(rng, p, speed, first, over_slow):
    """Direction at every frame of a play with this speed curve, and the turns' first and last frames. Nothing turns before first + 0.3 s."""
    s, L, k, h, d = p; n = len(speed); start = np.cumsum(np.r_[0, (L[:-1] + h)]) if len(L) else np.zeros(0, int); lo, hi = first + HOLDS[0], n - 1 - HOLDS[0] - (needs(p) - 2 * HOLDS[0]); at = int(rng.integers(lo, hi + 1)) if len(L) else lo
    if over_slow and len(L): j = rng.integers(len(L)); slow = lo + int(np.argmin(speed[lo:n - HOLDS[0]])); at = int(np.clip(slow - start[j] - L[j] // 2, lo, hi))
    T = np.c_[start + at, start + at + L].astype(np.int64) if len(L) else np.zeros((0, 2), np.int64); step = np.zeros(n); hold = np.zeros(n, int)
    for a in T[:, 0]: hold[a + 1:] += 1
    step[1:] = d[hold[1:]] / 10
    for (a, b), z, c in zip(T, s, k): step[a + 1:b + 1] = z * shape(c, b - a)
    step[:first + 1] = 0; return np.cumsum(step), T


def positions(speed, turned, way, before=5):
    """x, y at every frame with these speeds and directions, with `before` frames of steady running first. -> frame numbers (from -before), x, y."""
    v, d = np.r_[np.full(before, speed[0]), speed], np.radians(way + np.r_[np.zeros(before), turned]); ds = (v[1:] + v[:-1]) / 2 * .1; m = (d[1:] + d[:-1]) / 2; return np.arange(-before, len(speed)), 50 + np.r_[0, np.cumsum(ds * np.sin(m))], 25 + np.r_[0, np.cumsum(ds * np.cos(m))]
