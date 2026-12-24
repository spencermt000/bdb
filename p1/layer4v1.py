"""Layer 4 v1.0 (LOG.md, 2026-12-23): fixed pieces of 4 moves (0.4 s), 18 types from 6 features, and the direction of each piece.

    from p1.layer4v1 import cut_and_type
    cut_and_type(k, x, y, left=True, defense=False)     a game play     -> one row per piece
    cut_and_type(k, x, y)                               a combine rep

Type 0 = still (all 5 frames under 0.5 yd/s). A type with direction is written type.group, like 3.1.
Not here, because x and y don't say it: player, position, LB, and the tracking-jump mark (it needs the vendor's speed). They are added when saving."""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import fixed4 as F, fixed4dir as D, fixed4v3 as E
from .common import load_config, out_dir

LIMIT = .75
FEATURES = tuple(n for n, w in zip(E.ALL, E.weights("E")) if w)
SIDES = {True: ("games", "from_his_own_way"), False: ("combine", "from_his_first_direction")}
COLUMNS = {g: (f"{a}_direction_{b}", f"{a}_direction_group", f"{a}_type_with_direction") for g, (a, b) in SIDES.items()}
UNSURE = ("first_direction_to_farthest_point", "first_direction_uncertain")


@lru_cache
def types():
    """The saved types: averages, scaling and gaps."""
    z = np.load(out_dir(load_config(), "reports", "layers", "fixed4_v1_final") / "types.npz"); return {k: z[k] for k in z.files}


def distance(a, b, t=None):
    """Gap between types (numbers from 1, 0 = still). Still against any type = one fixed number, still against still = 0."""
    t = types() if t is None else t; return t["gaps_with_still"][np.asarray(a), np.asarray(b)]


def give(R, net, t):
    """11 features and net speed change -> type (from 1), gap, second closest type, its gap."""
    Z = E.scaled(R, net, {k: t[k] for k in ("floor", "low", "high", "mean", "sd")}, dict(zip(("floor", "low", "high", "sd"), t["net_speed_change_scaling"]))); a, g, b, h = F.nearest(F.stretched(Z, t["weights"]), t["averages"]); return a + 1, g, b + 1, h


def cut_and_type(k, x, y, left=None, defense=None, t=None):
    """One play, one player. k: frames since the snap, 10 per second (under 0 = before the snap; a combine rep starts at 0). x, y: tracked position in yards, not smoothed.
    Games: left = the play goes left on the field, defense = he is on defense; together they give his own way. Combine: leave both out, direction is then from his first direction (the line over his first 2 yards).
    -> one row per piece. Leftover moves at the end have no piece."""
    assert (left is None) == (defense is None), "give both left and defense, or neither"
    t = types() if t is None else t; k, x, y = np.asarray(k), np.asarray(x, float), np.asarray(y, float); game = left is not None; f = F.frames(k, x, y); first, over = F.starts(len(f)); m = len(first); P = F.cut(f); R, b = F.features(P), F.beside(P); still = b["slow_frames"] == F.M + 1
    a, g, a2, g2 = give(R, b["net_speed_change"], t) if m else (np.zeros(0, int), np.zeros(0), np.zeros(0, int), np.zeros(0)); no = np.full(m, np.nan); mark, (up, dn) = E.shape(P[:, :, 2]), E.turning_back(P[:, :, 2])
    if game: zero, short, unsure = D.own_way(left, defense), None, None
    else: zero, short, one, _ = D.first_way(k, x, y, True) if len(f) else (np.nan, False, np.nan, np.nan); unsure = bool(one > 22.5)
    w = np.where(still, np.nan, D.angle(P, zero)); q = D.group(w); a = np.where(still, 0, a); out = {"piece": np.arange(1, m + 1), "pieces": np.full(m, m), "leftover_moves": np.full(m, over), "first_frame": first, "last_frame": first + F.M, "seconds": first / F.FS, "type": a}
    for s, c in COLUMNS.items(): out |= dict(zip(c, (w, q, D.name(a, q)) if s == game else (no, np.zeros(m, int), np.full(m, ""))))
    out |= {n.replace(" ", "_"): v for n, v in zip(E.ALL, np.c_[R, b["net_speed_change"]].T) if n in FEATURES} | {"signed_net_turn": b["signed_net_turn"], "average_speed": b["average_speed"], "distance_yd": b["distance"], "gap_to_type": np.where(still, np.nan, g), "fits": ~still & (g <= LIMIT), "second_type": np.where(still, 0, a2), "gap_to_second_type": np.where(still, np.nan, g2)}
    return pd.DataFrame(out | {"slow_frames": b["slow_frames"], "is_still": still, "is_slow_piece": (b["slow_frames"] > 0) & ~still, "is_rise_and_fall": mark == 2, "is_dip": mark == 3, "turning_back_size": np.maximum(up, dn), UNSURE[0]: np.full(m, bool(short)), UNSURE[1]: np.full(m, bool(unsure)), "is_last_piece": np.arange(m) == m - 1})
