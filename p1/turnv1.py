"""Angle layer v1.0 (LOG.md, 2026-12-23): how a player turns. Slope changes in the running total (cost 200) make the pieces, the squares of a plain grid (15 degrees, x1.5) make the 48 types.

    from p1.turnv1 import cut_and_type
    cut_and_type(k, x, y, left=True, defense=False)     a game play     -> one row per piece
    cut_and_type(k, x, y)                               a combine rep

row = amount turned, column = slope, both from 0."""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import pieces as P, speedshared as H, turntypes as K
from .angle_cut import curves
from .angle_types import wrap
from .common import load_config, out_dir
from .turncut_run import signal

AMOUNT, FACTOR, COST, SLOW = 15., 1.5, 200., .5
DIRECTIONS = tuple(f"{w}_direction_at_{e}_{c}" for w, c in (("games", "from_his_own_way"), ("combine", "from_his_first_direction")) for e in ("start", "end"))
SHIFTS = {"as it is": (0, 0), "amount moved half a square": (1, 0), "slope moved half a square": (0, 1), "both moved half a square": (1, 1)}


def lines(top, shift=(0, 0)):
    """-> borders and middles of the rows, borders and middles of the columns, past top (amount, slope). Moved by half a square, middles and borders trade places."""
    ea, ma, es, ms = K.edges(np.asarray(top, float), AMOUNT, FACTOR)
    if shift[0]: ea, ma = np.r_[0, ma, ma[-1] + 2 * AMOUNT], ea
    if shift[1]: ea2, _, e2, m2 = K.edges(np.array([top[0], es[-1]]), AMOUNT, FACTOR); es, ms = np.r_[0, m2], e2[:-1]
    return ea, ma, es, ms


def square(V, shift=(0, 0)):
    """V: rows of (amount, slope). -> row, column."""
    V = np.asarray(V, float).reshape(-1, 2)
    if not len(V): return np.zeros((0, 2), int)
    ea, _, es, _ = lines(V.max(0), shift); return np.c_[np.searchsorted(ea, V[:, 0], "right") - 1, np.searchsorted(es, V[:, 1], "right") - 1]


def middle(q, shift=(0, 0)):
    """Rows and columns -> the middle of each square (amount, slope)."""
    q = np.asarray(q).reshape(-1, 2); col = [0.]
    while len(lines((2 * AMOUNT * (q[:, 0].max() + 1), col[-1]), shift)[3]) <= q[:, 1].max(): col[-1] = max(col[-1] * 1.5, 20.)
    _, ma, _, ms = lines((2 * AMOUNT * (q[:, 0].max() + 1), col[-1]), shift); return np.c_[ma[q[:, 0]], ms[q[:, 1]]]


def make(V, g, side, shift=(0, 0)):
    """Types = squares with a piece, the most common first (positions equal inside each side, sides half each). -> rows and columns."""
    q, i = np.unique(square(V, shift), axis=0, return_inverse=True); W = np.bincount(i.ravel(), H.weights(g, side), len(q)); M = middle(q, shift); o = np.lexsort((M[:, 1], M[:, 0])); return q[o[np.argsort(-W[o], kind="stable")]]


def give(V, types, shift=(0, 0)):
    """-> index of every row's type (its own square, or the nearest type if that square isn't one), and whether it fits (exact rule)."""
    V = np.asarray(V, float).reshape(-1, 2); q = square(V, shift); C = middle(types, shift); at = {tuple(t): i for i, t in enumerate(types)}; lab = np.array([at.get(tuple(t), -1) for t in q], int); m = lab < 0
    if m.any(): X, Y = K.scaled(V[m], AMOUNT, FACTOR), K.scaled(C, AMOUNT, FACTOR); lab[m] = ((X[:, None] - Y[None]) ** 2).sum(2).argmin(1)
    return lab, K.fits(V, C[lab], AMOUNT, FACTOR)


def apart(a, b):
    """Squares between two (row, column): 0 = the same, 1 = touching (corners count)."""
    return np.abs(np.asarray(a) - np.asarray(b)).max(-1)


# ---------------------------------------------------------------- v1.0
@lru_cache
def types():
    """The 48 saved types: row and column of type 1, type 2, ..."""
    z = np.load(out_dir(load_config(), "reports", "angle", "v1_final") / "types.npz"); q = z["row_column"]; q.setflags(write=False); return q


def distance(a, b, t=None):
    """How far apart two types are (type numbers, from 1): squares (1 = touching, corners count), rows (30 degrees of turning each) and columns (steps of slope)."""
    t = types() if t is None else t; d = np.abs(t[np.asarray(a) - 1] - t[np.asarray(b) - 1]); return d.max(-1), d[..., 0], d[..., 1]


def cut_and_type(k, x, y, left=None, defense=None, t=None):
    """One play, one player. k: frames since the snap, 10 per second (under 0 = before the snap; a combine rep starts at 0). x, y: tracked position in yards, not smoothed.
    Games: left = the play goes left on the field, defense = he is on defense; together they give his own way. Combine: leave both out, direction is then from his first direction.
    -> one row per piece. No pieces if he never moves."""
    assert (left is None) == (defense is None), "give both left and defense, or neither"
    c = curves(np.asarray(k), np.asarray(x, float), np.asarray(y, float)); h, r = signal(c); kn, _, sl, am, ln, var = P.pieces(r, COST); m = len(sl); a, b = h + kn[:-1][:m], h + kn[1:][:m]; d = np.asarray(c["direction"], float); game = left is not None
    g = np.abs(wrap(d - 90 + 180. * (bool(left) != bool(defense)))) if game else np.abs(wrap(d - d[min(h, len(d) - 1)])); V = np.abs(np.c_[am, sl]); t = types() if t is None else t; lab, fit = give(V, t) if m else (np.zeros(0, int), np.zeros(0, bool)); no = np.full(m, np.nan)
    return pd.DataFrame({"piece": np.arange(1, m + 1), "pieces": np.full(m, m), "first_frame": a, "last_frame": b, "type": lab + 1, "row": t[lab, 0], "column": t[lab, 1], "in_its_own_square": (square(V) == t[lab]).all(1), "amount_turned": V[:, 0], "slope": V[:, 1], "side": np.where(sl >= 0, "+", "-"), "length_s": ln / 10, "variance": var,
                         DIRECTIONS[0]: g[a] if game else no, DIRECTIONS[1]: g[b] if game else no, DIRECTIONS[2]: no if game else g[a], DIRECTIONS[3]: no if game else g[b],
                         "is_start_piece": kn[:-1][:m] <= P.START, "is_slow_piece": np.array([c["speed"][i:j + 1].min() < SLOW for i, j in zip(a, b)], bool), "cut_off_by_the_end": np.arange(m) == m - 1})
