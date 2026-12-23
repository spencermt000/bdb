"""The three ways of cutting on made-up speed curves with known answers."""
import numpy as np

from p1 import speedcut as C

RAMP = np.arange(41) * 0.2                                                    # 0 to 8 yd/s in 40 frames
HILL = np.r_[np.arange(21) * 0.4, 8 - np.arange(1, 21) * 0.4]                 # up to 8 at frame 20, back to 0 at 40
L = lambda v: np.asarray(v).tolist()


def test_constant_speed():
    s = np.full(41, 5.0)
    assert L(C.set_frames(s, 10)) == [10, 20, 30] and L(C.set_change(s, .2)) == [] and L(C.crosses_zero(s, 0.0)) == []


def test_steadily_rising_speed():
    assert L(C.set_frames(RAMP, 10)) == [10, 20, 30]
    assert L(C.set_change(RAMP, .25)) == [10, 20, 30]                         # 25% of 8 = 2 yd/s = 10 frames; the 4th would be the end
    assert L(C.crosses_zero(RAMP, 0.0)) == [] and L(C.set_change(RAMP[::-1].copy(), .25)) == [10, 20, 30]


def test_one_rise_and_fall():
    assert L(C.crosses_zero(HILL, .5)) == [20] and L(C.crosses_zero(HILL, 1.0)) == [20]
    assert L(C.set_change(HILL, .5)) == [10, 20, 30]


def test_small_wobble_is_ignored():
    s = RAMP.copy(); s[20:25] = [4.0, 3.9, 3.8, 3.7, 3.9]; s[25:] = np.linspace(4.1, 8, 16)      # a dip of 0.3 yd/s = 3.75% of his max
    assert L(C.crosses_zero(s, .05)) == [] and L(C.crosses_zero(s, .03)) == [20, 23]
    h = HILL.copy(); h[29:34] = [4.4, 4.0, 4.1, 4.2, 4.3]; h[34:] = np.linspace(4.0, 0, 7)       # on the way down: the top stays
    assert L(C.crosses_zero(h, .05)) == [20] and L(C.crosses_zero(h, .03)) == [20, 30, 33]


def test_wobbles_next_to_the_snap_and_the_end():
    s = np.r_[1.0, 1.1, 1.2, 1.3, 1.1, .9, np.linspace(1.2, 8, 20), 7.9, 7.8, 7.7]
    assert L(C.crosses_zero(s, .1)) == [] and L(C.crosses_zero(s, .03)) == [25]


def test_level_top_is_cut_where_speed_stops_rising():
    assert L(C.crosses_zero(np.r_[np.arange(11.), [10.] * 5, np.arange(9., -1, -1)], .5)) == [10]


def test_short_and_still_plays():
    for s in (np.zeros(30), np.ones(2), np.array([1., 2, 1, 2]), np.ones(1)):
        assert L(C.set_change(s, .1)) == [] and L(C.crosses_zero(s, 0.0)) == []
    assert L(C.set_frames(np.ones(4), 3)) == []


def test_rules_hold_on_random_curves():
    rng = np.random.default_rng(0)
    for _ in range(400):
        s = np.abs(np.convolve(rng.normal(size=70).cumsum(), np.ones(5) / 5, "valid")); y = rng.uniform(0, .4); e = len(s) - 1
        for c in (C.set_frames(s, 7), C.set_change(s, y), C.crosses_zero(s, y)):
            assert np.diff(np.r_[0, c, e]).min() >= C.MIN_LEN
        c = C.crosses_zero(s, y); v = s[np.r_[0, c, e]]
        assert len(c) == 0 or np.abs(np.diff(v)).min() >= y * s.max() - 1e-6
        assert (np.diff(np.sign(np.diff(v))) != 0).all() if len(c) else True    # up and down take turns
        a = 0
        for q in C.set_change(s, y):
            assert abs(s[q] - s[a]) >= y * s.max() - 1e-6 and (np.abs(s[a + 3:q] - s[a]) < y * s.max()).all(); a = q


def test_cut_all_tune_and_matched():
    s = np.r_[HILL, RAMP]; c, n = C.cut_all(s, np.array([0, 41, 82]), 2, .5)
    assert L(c) == [20] and L(n) == [1, 0]
    assert abs(C.tune(lambda v: 10 - 10 * v, 4) - .6) < 1e-3 and C.tune(lambda v: 3 - v, 4) == 0
    assert C.matched(np.array([5, 20, 30]), np.array([8, 24, 31])) == 2
    assert C.most_turns([2, 3, 5, 6, 9, 38], 41) == 3


def test_tuning_way_2_never_starts_at_zero():
    s = np.r_[HILL, RAMP]; rate = lambda v: float(C.cut_all(s, np.array([0, 41, 82]), 1, v)[1].sum())
    assert abs(C.tune(rate, 4, lo=.01) - .45) < 1e-3 and rate(0.0) == 0      # the number of cuts drops from 5 to 4 at 45%
