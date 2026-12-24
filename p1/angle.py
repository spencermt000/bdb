"""Angle layer: direction, angle and rate of turn per frame, from x and y only (vendor dir and o are never used).

Degrees, vendor convention: 0 = toward +y, clockwise, 90 = toward +x. After `own_way` everyone's own way is 90 (the version in use). `standardize` is the first version.
"""
import numpy as np

from .preprocess import DEFAULTS, smooth

DT = DEFAULTS["dt"]
LENGTH, WIDTH = 120.0, 53.3
DEFENSE = ("DB", "EDGE", "DL", "LB")
STILL = 1e-6                                                # yd/s: exactly still, up to float error. The smallest real step gives about 0.01


def standardize(x, y, left, defense, direction=None):
    """First version (explore/), replaced by `own_way`. Turn plays going left by half a turn, then mirror defense over the long axis. Returns x, y (and direction, if given)."""
    x, y = np.asarray(x, float), np.asarray(y, float); d = None if direction is None else np.asarray(direction, float)
    if left:
        x, y = LENGTH - x, WIDTH - y; d = None if d is None else d + 180
    if defense:
        y = WIDTH - y; d = None if d is None else 180 - d
    return (x, y) if d is None else (x, y, d % 360)


def own_way(x, y, left, defense, direction=None):
    """Turn each player so his side's own way is 90: offense left to right, defense toward the offense's backfield.
    Only half turns, never a mirror, so clockwise stays clockwise on the field."""
    x, y = np.asarray(x, float), np.asarray(y, float); d = None if direction is None else np.asarray(direction, float)
    if bool(left) != bool(defense):                         # left and defense: two half turns, so nothing changes
        x, y = LENGTH - x, WIDTH - y; d = None if d is None else d + 180
    return (x, y) if d is None else (x, y, d % 360)


def short_way(d):
    """A difference of directions, the shortest way around the circle: -180 to 180 (exactly half a turn is +180)."""
    return 180 - (180 - np.asarray(d, float)) % 360


def direction(x, y, smoothing="S1"):
    """Direction of the velocity, 0 to 360. Blank (nan) where he is exactly still. smoothing: 'S1', or 'R1' for raw x and y."""
    vx, vy = smooth(x, y, p=dict(DEFAULTS, smoothing=smoothing))[2:4]
    d = np.degrees(np.arctan2(vx, vy)) % 360
    return np.where(np.hypot(vx, vy) < STILL, np.nan, np.where(d >= 360, 0.0, d))


def signed_angle(d):
    """0 = his own way (first version: the offense's way), plus = clockwise from it. -180 to 180."""
    return short_way(np.asarray(d, float) - 90)


def angle(d):
    """Left and right folded together: 0 = his own way, 180 = straight back."""
    return np.abs(signed_angle(d))


def turn_rate(d, dt=DT):
    """Signed deg/s, plus = clockwise: the frame after minus the frame before, one-sided at the two ends. Blank if either is blank."""
    d = np.asarray(d, float); r = np.full(len(d), np.nan)
    if len(d) > 1:
        r[1:-1] = short_way(d[2:] - d[:-2]) / (2 * dt)
        r[0], r[-1] = short_way(d[1] - d[0]) / dt, short_way(d[-1] - d[-2]) / dt
    return r


def vectors(k, x, y, smoothing="S1"):
    """Frames since the snap, direction, signed rate of turn. Pre-snap frames (k < 0) help the first ones and are dropped."""
    k = np.asarray(k); d = direction(x, y, smoothing); r = turn_rate(d); q = k >= 0
    return k[q], d[q], r[q]
