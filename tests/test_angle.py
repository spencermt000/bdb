"""Direction, angle and rate of turn on made-up paths with known answers."""
import numpy as np

from p1.angle import angle, direction, own_way, short_way, signed_angle, standardize, turn_rate, vectors
from p1.angle_explore_v2 import slows_and_goes

T = np.arange(-10, 41) * 0.1; K = np.arange(-10, 41)
WAYS = {0: (0, 1), 90: (1, 0), 180: (0, -1), 270: (-1, 0), 45: (1, 1), 225: (-1, -1)}


def test_direction_uses_the_vendor_convention():
    for want, (a, b) in WAYS.items():
        for s in ("S1", "R1"):
            assert np.allclose(short_way(direction(50 + a * T, 20 + b * T, s) - want), 0, atol=1e-6)


def test_folding():
    assert np.allclose(angle([90, 0, 180, 270, 45, 135]), [0, 90, 90, 180, 45, 45])
    assert np.allclose(signed_angle([90, 0, 180, 270, 45, 135, 271]), [0, -90, 90, 180, -45, 45, -179])


def test_shortest_way():
    assert np.allclose(short_way([2, -358, 358, 180, -180, 190, 0, 720]), [2, 2, -2, 180, 180, -170, 0, 0])


def test_rate_across_north():
    assert np.allclose(turn_rate([359, 0, 1]), [10, 10, 10])
    assert np.allclose(turn_rate([1, 0, 359]), [-10, -10, -10])


def test_rate_at_the_end_and_blanks():
    assert np.allclose(turn_rate([10, 20, 40, 45]), [100, 150, 125, 50])
    assert np.array_equal(np.isnan(turn_rate([10, np.nan, 40, 45, 50])), [True, False, True, False, False])


def test_circle_turns_at_a_steady_rate():
    for way in (1, -1):                                                         # clockwise is plus
        w = np.radians(60) * way; d = direction(5 * np.sin(w * T), 5 * np.cos(w * T)); r = turn_rate(d)
        assert np.allclose(r[3:-3], 60 * way, atol=1e-6)


def test_standing_still_is_blank():
    x = np.full(30, 7.0); assert np.isnan(direction(x, x)).all() and np.isnan(turn_rate(direction(x, x))).all()


def test_standardize_moves_positions_and_directions_the_same_way():
    for a, b in WAYS.values():
        x, y = 50 + a * T, 20 + b * T; d0 = direction(x, y)
        for left in (False, True):
            for defense in (False, True):
                xs, ys, d = standardize(x, y, left, defense, d0)
                assert np.allclose(short_way(direction(xs, ys) - d), 0, atol=1e-6)


def test_the_offense_way_is_90_for_everyone():
    for left in (False, True):
        for defense in (False, True):
            x, y = standardize(60 + (-3 if left else 3) * T, 20 + 0 * T, left, defense)
            assert np.allclose(direction(x, y), 90)


def test_flip_and_mirror_are_exact():
    x, y = standardize([10.0], [3.0], True, False); assert np.allclose([x[0], y[0]], [110, 50.3])
    x, y = standardize([10.0], [3.0], False, True); assert np.allclose([x[0], y[0]], [10, 50.3])
    x, y = standardize([10.0], [3.0], True, True); assert np.allclose([x[0], y[0]], [110, 3])
    assert np.allclose([standardize([0], [0], l, m, [30])[2][0] for l, m in ((1, 0), (0, 1), (1, 1))], [210, 150, 330])


def test_pre_snap_frames_help_but_are_not_returned():
    x, y = 3 * T, np.where(T < 0, 0.0, 2 * T ** 2); k, d, r = vectors(K, x, y); full = direction(x, y)
    assert k[0] == 0 and len(k) == len(d) == len(r) == 41
    assert np.array_equal(d, full[10:]) and np.array_equal(r, turn_rate(full)[10:])
    assert not np.isclose(r[0], turn_rate(direction(x[10:], y[10:]))[0])


def test_plotting_past_north():
    from p1.angle_explore import past_north
    k, d = past_north([0, 1, 2], [350, 10, 20])
    assert np.allclose(k, [0, .5, .5, .5, 1, 2]) and np.allclose(d, [350, 360, np.nan, 0, 10, 20], equal_nan=True)
    k, d = past_north([0, 1], [10, 340]); assert np.allclose(k[1], 1 / 3) and np.allclose(d, [10, 0, np.nan, 360, 340], equal_nan=True)


def test_own_way_is_0_and_clockwise_stays_clockwise():
    for left in (False, True):
        for defense in (False, True):
            way = (-1 if left else 1) * (-1 if defense else 1)                  # +1: his side goes toward +x on the field
            x, y = own_way(60 + 3 * way * T, 20 + 0 * T, left, defense); assert np.allclose(angle(direction(x, y)), 0, atol=1e-6)
            w = np.radians(60); fx, fy = 50 + 5 * np.sin(w * T), 20 + 5 * np.cos(w * T); d0 = direction(fx, fy)
            x, y, d = own_way(fx, fy, left, defense, d0); assert np.allclose(short_way(direction(x, y) - d), 0, atol=1e-6)
            assert np.allclose(turn_rate(d)[3:-3], 60, atol=1e-6)               # clockwise on the field is plus for everyone


def test_own_way_against_the_first_version():
    d0 = np.array([10., 100, 200, 300]); z = np.zeros(4)
    for left in (False, True):
        old, new = standardize(z, z, left, True, d0)[2], own_way(z, z, left, True, d0)[2]
        assert np.allclose(angle(new), 180 - angle(old)) and np.allclose(turn_rate(new), -turn_rate(old))
        assert all(np.allclose(a, b) for a, b in zip(standardize(z, z, left, False, d0), own_way(z, z, left, False, d0)))


def test_slows_and_goes():
    assert slows_and_goes([0, 1.5, .5, 2.5]) and slows_and_goes([3, .9, 1.5, 2.1])
    assert not slows_and_goes([0, .5, 3]) and not slows_and_goes([3, .5, 2]) and not slows_and_goes([3, 1, 3])
