import numpy as np
import pytest

from p1 import wobble as W
from p1.angle import short_way

NM = {"phi1": 1.01, "phi2": -.208, "sd": .035}


def test_steps_take_the_short_way_and_ignore_mirroring():
    d = np.array([350., 10, 5, 185.1]); assert np.allclose(W.steps(d)[1:], [20, -5, -179.9]) and np.isnan(W.steps(d)[0]) and np.allclose(np.abs(W.steps(-d % 360))[1:], np.abs(W.steps(d))[1:])


def test_steps_touching_the_hold_or_a_blank_are_out():
    held, filled = np.array([1, 1, 0, 0, 0, 0], bool), np.array([0, 0, 0, 0, 1, 0], bool); assert W.usable(held, filled).tolist() == [False, False, False, True, False, False]


def test_average_goes_over_north():
    assert abs(short_way(W.average([350, 10, 0]))) < 1e-9


def test_slow_runs_skip_the_hold():
    assert W.slow([0, 0, .5, 3, .2, .9, 1.0], np.array([1, 1, 0, 0, 0, 0, 0], bool), 1.0) == [(2, 2), (4, 5)]


def test_nearest_three_fast_frames_within_a_second():
    v = np.r_[3, 3, 3, 3, 1.5, .5, .5, 2.5, 1.5, 3, 3, 3, 3]; assert W.beside(v, 5, 6) == ((1, 3), (9, 11)) and W.beside(v, 5, 6, True) == ((0, 3), (9, 12))
    far = np.r_[3, 3, 3, np.full(8, 1.5), .5, 3, 3, 3]; assert W.beside(far, 11, 11) == (None, (12, 14))             # only two of the three are within 10 frames
    assert W.beside(np.r_[3, 3, 3, np.full(7, 1.5), .5, 3, 3], 10, 10) == ((0, 2), None)


def test_one_turn_is_on_the_line_and_a_swing_is_far_above():
    d = np.r_[0, 0, 0, 20, 60, 90, 90, 90.]; assert W.measure(d, W.steps(d), 3, 4, (0, 2), (5, 7)) == pytest.approx((90, 90, 90, 90))
    d = np.r_[0, 0, 0, 100, 200, 100, 0, 0, 0.]; m = W.measure(d, W.steps(d), 3, 5, (0, 2), (6, 8)); assert m == pytest.approx((0, 400, 400, 0)) and W.group(m[1] - m[0]) == 2
    d = np.r_[0, 0, 0, 120, 240, 0, 0, 0.]; assert W.measure(d, W.steps(d), 3, 4, (0, 2), (5, 7)) == pytest.approx((0, 360, 360, 360))


def test_turn_made_outside_the_slow_frames_is_not_inside():
    d = np.r_[0, 0, 0, 45, 90, 90, 90, 90, 90.]; m = W.measure(d, W.steps(d), 5, 5, (0, 2), (6, 8)); assert m[0] == 90 and m[1] == 0 and m[2] == 90


def test_groups():
    assert W.group([-5, 29.9, 30, 89, 90, 400]).tolist() == [0, 0, 1, 1, 2, 2]


def test_straight_runs_wobble_only_with_noise_and_more_when_slow():
    r = np.random.default_rng(0); assert W.straight(5, 30, 40, NM, 0, r)[0].max() < 1e-6; z = {v: np.concatenate([W.straight(v, 30, 40, NM, 1, r)[0] for _ in range(20)]) for v in (.3, 5)}; assert np.median(z[.3]) > 5 * np.median(z[5])


def test_made_up_turn_has_the_right_size_and_no_extra():
    v = np.r_[np.linspace(5, .3, 12), np.linspace(.3, 5, 12)]; x, y = W.one_turn(v, 11, 120.); d, s = W.heading(x, y); (a, b), = W.slow(s, np.zeros(24, bool), 1.0); m = W.measure(d, W.steps(d), a, b, *W.beside(s, a, b)); assert m[0] == pytest.approx(120, abs=1e-6) and m[2] == pytest.approx(120, abs=1e-6) and m[1] <= 120 + 1e-6


def test_raw_ways_and_not_moving():
    x, y = np.array([0., 1, 1, 1, 1, 1, 1]), np.array([0., 0, 1, 1, 1, 1, 1]); assert np.allclose(W.raw_way(x, y, 1, 0)[1:3], [90, 0]) and np.isnan(W.raw_way(x, y, 1, 0)[3]) and W.raw_way(x, y, 1, 1)[1] == 45 and W.not_moving(x, y).tolist() == [False] * 4 + [True, False, False]


def test_speed_steps():
    assert np.allclose(W.EDGES[:10], [0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5]) and W.EDGES[-2] == 10
