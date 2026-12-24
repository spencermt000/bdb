"""Layer 4: the direction of a piece (LOG.md, 2026-12-23). No files here.

Direction = the straight line from a piece's first to its last frame, 0 to 180 degrees, left and right the same.
Games: from his own way. Combine: from his first direction, the line over his first 2 yards. The two are never mixed."""
import numpy as np

from .angle import short_way
from .angle_cut import curves
from .fixed4 import frames

EDGES = np.array([22.5, 67.5, 112.5, 157.5])
STEP, GROUPS = 45., 5
NAMES = ("0 to 22.5", "22.5 to 67.5", "67.5 to 112.5", "112.5 to 157.5", "157.5 to 180")


def own_way(left, defense):
    """Games: the field direction that counts as 0 for this player (degrees, 0 = up the page, clockwise)."""
    return 270. if bool(left) != bool(defense) else 90.


FIRST, HALF = 2., .5                                          # yards


def along(P, yards):
    """Points of the path P (frames x 2) after so many yards traveled, between frames if needed. Blank past the end."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; return np.array([[np.interp(v, d, P[:, c]) if v <= d[-1] + 1e-9 else np.nan for c in (0, 1)] for v in np.atleast_1d(yards)])


def line(p, q):
    """Field direction from p to q (degrees, 0 = up the page, clockwise)."""
    v = np.asarray(q, float) - p; return float(np.degrees(np.arctan2(v[0], v[1])) % 360) if np.hypot(*v) > 1e-9 else np.nan


def first_way(k, x, y, more=False):
    """Combine: his first direction = the line over his first 2 yards traveled, after the angle layer's standing-still hold. Under 2 yards: to his farthest point.

    more: also whether it was the farthest point, the angle to the line over his first yard, and the largest angle between two of the four half-yard stretches (blank under 2 yards)."""
    k, x, y = np.asarray(k), np.asarray(x, float), np.asarray(y, float); h = int(curves(k, x, y)["held"].sum()); P = frames(k, x, y)[:, :2]; P = P[min(h, len(P) - 1):]; Q = along(P, np.arange(0, FIRST + 1e-9, HALF)); short = not np.isfinite(Q[-1]).all(); z = line(P[0], P[np.hypot(*(P - P[0]).T).argmax()] if short else Q[-1])
    if not more: return z
    if short: return z, True, np.nan, np.nan
    w = np.array([line(a, b) for a, b in zip(Q[:-1], Q[1:])]); w = w[np.isfinite(w)]; return z, False, float(np.abs(short_way(line(P[0], Q[2]) - z))), float(np.abs(short_way(w[:, None] - w)).max())


def way(P):
    """Pieces x 5 x 4 -> field direction of the straight line from the first to the last frame. Blank if it has no length."""
    dx, dy = P[:, -1, 0] - P[:, 0, 0], P[:, -1, 1] - P[:, 0, 1]; return np.where(np.hypot(dx, dy) > 1e-9, np.degrees(np.arctan2(dx, dy)) % 360, np.nan)


def angle(P, zero):
    """0 to 180 degrees from `zero` (one number, or one per piece)."""
    return np.abs(short_way(way(P) - zero))


def group(a):
    """Angle -> group 1 to 5, 0 = none. A border belongs to the group above it."""
    a = np.asarray(a, float); return np.where(np.isfinite(a), np.digitize(np.nan_to_num(a), EDGES) + 1, 0)


def gap_table():
    """Degrees between the middles of the groups: 45 per step."""
    g = np.arange(GROUPS); return STEP * np.abs(g[:, None] - g[None])


def name(t, g):
    """Type and group -> '3.1', '3' without a direction, 'still' for type 0."""
    return np.where(t == 0, "still", np.where(g == 0, np.char.mod("%d", t), np.char.add(np.char.mod("%d.", t), np.char.mod("%d", g))))
