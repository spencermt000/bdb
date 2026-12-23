"""Speed and acceleration on made-up paths with known answers."""
import numpy as np

from p1.speed import speed_accel, vectors

T = np.arange(-10, 41) * 0.1; K = np.arange(-10, 41)


def test_constant_speed():
    s, a = speed_accel(3 * T, 4 * T)
    assert np.allclose(s, 5) and np.allclose(a, 0, atol=1e-9)


def test_steadily_rising_and_falling_speed():
    t = np.arange(40) * 0.1; d = 1 * t + 0.5 * 2 * t ** 2                       # 1 yd/s at the start, +2 yd/s^2
    s, a = speed_accel(0.6 * d, 0.8 * d)
    assert np.allclose(s, 1 + 2 * t) and np.allclose(a, 2)
    s, a = speed_accel(0.6 * d[::-1], 0.8 * d[::-1])
    assert np.allclose(s, (1 + 2 * t)[::-1]) and np.allclose(a, -2)


def test_standing_still():
    s, a = speed_accel(np.full(30, 7.0), np.full(30, 2.0))
    assert np.allclose(s, 0, atol=1e-9) and np.allclose(a, 0, atol=1e-9)


def test_circle_at_constant_speed():
    for r, v in ((5, 5), (2, 4), (10, 8)):
        s, a = speed_accel(r * np.cos(v * T / r), r * np.sin(v * T / r))
        assert np.allclose(s[2:-2], s[2]) and abs(s[2] - v) < 0.03 * v            # smoothing reads a tight circle a little slow
        assert np.allclose(a[3:-3], 0, atol=1e-9)                                # the ends are one-sided, so they are left out


def test_pre_snap_frames_help_but_are_not_returned():
    d = np.where(T < 0, 0.0, 1.5 * T ** 2)
    k, s, a = vectors(K, d, 0 * d)
    assert k[0] == 0 and len(k) == len(s) == len(a) == 41
    full = speed_accel(d, 0 * d)
    assert np.array_equal(s, full[0][10:]) and np.array_equal(a, full[1][10:])
    assert not np.isclose(a[0], speed_accel(d[10:], 0 * d[10:])[1][0])


def test_raw_version():
    s, a = speed_accel(3 * T, 4 * T, "R1")
    assert np.allclose(s, 5) and np.allclose(a, 0, atol=1e-9)
