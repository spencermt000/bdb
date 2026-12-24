"""Layer 4: the 11 features a second, independent way (LOG.md, 2026-12-23). From raw x and y, plain Python, and nothing shared with fixed4.py except the order of the names."""
import cmath
import math

import numpy as np
import pandas as pd

from .fixed4 import NAMES


def at(v, i):
    """Least-squares parabola through the 5 raw points nearest to frame i -> value and speed there."""
    a = min(max(i - 2, 0), len(v) - 5); t = np.arange(a, a + 5) - i; c = np.linalg.lstsq(np.stack([np.ones(5), t, t ** 2], 1).astype(float), v[a:a + 5], rcond=None)[0]; return c[0], c[1] * 10


def recalc(x, y, i, first):
    """The piece that starts at raw frame i. first: raw frame of the snap or the rep's start."""
    P = [(at(x, f), at(y, f)) for f in range(i, i + 5)]; X, Y = [p[0][0] for p in P], [p[1][0] for p in P]; V = [(p[0][1], p[1][1]) for p in P]; S = [math.hypot(*v) for v in V]
    for j in range(5):                                      # exactly still: the last good direction, looking back in the play, else ahead
        if S[j] < 1e-6:
            for f in [*range(i + j - 1, first - 1, -1), *range(i + j + 1, len(x))]:
                v = (at(x, f)[1], at(y, f)[1])
                if math.hypot(*v) >= 1e-6:
                    V[j] = v; break
    turn = [-math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])) for a, b in zip(V, V[1:])]
    for j in range(4):                                      # exactly half a turn has no side of its own: that of the turn before it, else of the next one
        if abs(turn[j]) > 180 - 1e-6:
            z = [q for q in turn[:j][::-1] + [q for q in turn[j + 1:] if abs(q) <= 180 - 1e-6] if abs(q) > 1e-6]; turn[j] = -180.0 if z and z[0] < 0 else 180.0
    sd = lambda q: math.sqrt(sum((z - sum(q) / len(q)) ** 2 for z in q) / len(q))
    go = [(b - a) / .1 for a, b in zip(S, S[1:])]; side = [(a + b) / 2 * math.radians(t) / .1 for a, b, t in zip(S, S[1:], turn)]; far = sum(math.dist((X[j], Y[j]), (X[j + 1], Y[j + 1])) for j in range(4)); L = math.dist((X[0], Y[0]), (X[4], Y[4])); off = []
    for a, b in zip(X, Y):                                  # Heron's formula for the height, or the nearer end when the foot falls outside
        p, q = math.dist((a, b), (X[0], Y[0])), math.dist((a, b), (X[4], Y[4]))
        if L < 1e-12 or p * p >= q * q + L * L or q * q >= p * p + L * L: off.append(min(p, q))
        else: off.append(abs((X[4] - X[0]) * (b - Y[0]) - (Y[4] - Y[0]) * (a - X[0])) / L)
    A = [abs(sum(s * cmath.exp(-2j * math.pi * k * n / 128) for n, s in enumerate(S))) for k in range(65)]; A = [a / max(A) for a in A]; k = [j for j, a in enumerate(A) if a >= .05]; arc = sum(math.hypot(1 / (k[-1] - k[0]), A[j + 1] - A[j]) for j in range(k[0], k[-1]))
    jerk = [((go[j + 1] - go[j]) / .1) ** 2 + ((side[j + 1] - side[j]) / .1) ** 2 for j in range(3)]
    return [sd(turn), max(turn) - min(turn), abs(sum(turn)), max(off) / far, L / far, max(S) - min(S), sd(S) / (sum(S) / 5), max(go) - min(go), max(map(abs, side)), math.sqrt(sum(jerk) / 3), -arc]


def check(tr, P, n=200, seed=20261226):
    """n random pieces that aren't still: a quarter first pieces, a quarter last pieces, the rest from anywhere. -> one row per piece and feature"""
    rng = np.random.default_rng(seed); ok = ~P.is_still.to_numpy(); A = np.flatnonzero(ok & (P.piece == 1).to_numpy()); B = np.flatnonzero(ok & P.last_piece.to_numpy()); i = np.concatenate([rng.choice(A, n // 4, replace=False), rng.choice(B, n // 4, replace=False)]); i = np.concatenate([i, rng.choice(np.setdiff1d(np.flatnonzero(ok), i), n - len(np.unique(i)), replace=False)]); i = np.unique(i); of = {(t["data"], t["id"]): t for t in tr}; out = []
    for p in P.iloc[i].itertuples():
        t = of[p.data, p.id]; z = int(np.flatnonzero(np.asarray(t["k"]) == 0)[0]); again = recalc(np.asarray(t["x"], float), np.asarray(t["y"], float), z + p.first_frame, z)
        for name, a, b in zip(NAMES, P.loc[p.Index, list(NAMES)], again): out.append({"data": p.data, "id": p.id, "piece": p.piece, "feature": name, "saved": a, "again": b, "difference": abs(a - b)})
    return pd.DataFrame(out)
