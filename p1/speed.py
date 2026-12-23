"""Speed layer: one vector [speed, acceleration] per frame, from x and y only (vendor s, a and dis are never used)."""
import numpy as np

from .preprocess import DEFAULTS, smooth

DT = DEFAULTS["dt"]


def rate(v, dt=DT):
    """Change per second: the frame after minus the frame before, one-sided at the two ends."""
    return np.gradient(np.asarray(v, float), dt)


def speed_accel(x, y, smoothing="S1"):
    """Speed (yd/s) and its signed change per second (yd/s^2) at every frame. smoothing: 'S1', or 'R1' for raw x and y."""
    vx, vy = smooth(x, y, p=dict(DEFAULTS, smoothing=smoothing))[2:4]
    s = np.hypot(vx, vy)
    return s, rate(s)


def vectors(k, x, y, smoothing="S1"):
    """Frames since the snap (0 = the snap frame), speed, acceleration. Pre-snap frames (k < 0) help the first ones and are dropped."""
    k = np.asarray(k); s, a = speed_accel(x, y, smoothing); q = k >= 0
    return k[q], s[q], a[q]
