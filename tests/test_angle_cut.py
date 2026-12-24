import numpy as np
import pytest

from p1.angle_cut import cut, cut_line, cut_low, curves, fill_blank, later_stops, near, near_by_chance, sided
from p1.sudden import made_up
from p1.turning_run import pct  # noqa: F401  the package imports


def path(turns, v=5.0, dt=.1):
    """turns: (seconds, degrees) one after another, at a steady speed."""
    d = np.concatenate([np.full(int(round(s * 100)), a / s / 100) for s, a in turns]); h = np.radians(np.cumsum(d)); x, y = np.r_[0, np.cumsum(np.sin(h) * v / 100)], np.r_[0, np.cumsum(np.cos(h) * v / 100)]; return x[::10], y[::10]


def go(x, y, k=None):
    return curves(np.arange(len(x)) if k is None else k, np.asarray(x, float), np.asarray(y, float))


def test_straight_has_no_cuts():
    c = go(*path([(4, 0)])); assert c["rate"].max() < 1e-4 and all(len(cut(c, w, l)) == 0 for w, l in ((0, 5), (1, 20), (2, 1)))


def test_two_turns_the_same_way():
    c = go(*path([(1, 0), (.6, 60), (1, 0), (.6, 60), (1, 0)])); a, b, d = cut(c, 0, 30), cut(c, 1, 50), cut(c, 2, 10)
    assert len(a) == 1 and 16 <= a[0] <= 26 and len(b) == 4 and len(d) == 0
    assert np.abs(b - np.array([10, 16, 26, 32])).max() <= 2


def test_turning_back_the_other_way():
    c = go(*path([(1, 0), (1, 80), (1, -80), (1, 0)])); d = cut(c, 2, 10); assert len(d) == 1 and abs(d[0] - 20) <= 1; assert len(cut(c, 2, 100)) == 0; assert len(cut(c, 0, 30)) == 1


@pytest.mark.parametrize("seed", range(8))
def test_mirror_and_quarter_turn(seed):
    r = np.random.default_rng(seed); h = np.radians(np.cumsum(r.normal(0, 25, 70))); v = np.abs(np.cumsum(r.normal(0, .8, 70))) + .2; x, y = np.cumsum(v * np.sin(h)) * .1, np.cumsum(v * np.cos(h)) * .1; c = go(x, y)
    for q in (go(-x, y), go(x, -y), go(y, x), go(-y, x)):
        np.testing.assert_allclose(c["rate"], q["rate"], atol=1e-5)
        for w, l in ((0, 20), (1, 60), (2, 5)): np.testing.assert_array_equal(cut(c, w, l), cut(q, w, l))


def test_exact_half_turn_mirrors():
    y = np.r_[np.arange(12) * .4, 4.4 - np.arange(1, 12) * .4]; x = np.r_[np.linspace(0, 0, 6), np.linspace(0, .3, 6), .3 * np.ones(11)]
    for w, l in ((0, 20), (1, 60), (2, 5)): np.testing.assert_array_equal(cut(go(x, y), w, l), cut(go(-x, y), w, l))
    np.testing.assert_allclose(sided(np.array([0., 350, 170, 160])), [-10, -180, -10]); np.testing.assert_allclose(sided(np.array([0., 180, 170])), [-180, -10]); np.testing.assert_allclose(sided(np.array([0., 180, 190])), [180, 10])


@pytest.mark.parametrize("seed", range(6))
def test_pieces_are_long_enough(seed):
    r = np.random.default_rng(seed); q = np.abs(np.cumsum(r.normal(0, 40, 80)))
    for f in (cut_low, cut_line):
        for l in (1., 10., 60.): e = np.r_[0, f(q, l), 79]; assert (np.diff(e) >= 3).all()


def test_way_1_needs_the_rise_on_both_sides():
    r = np.r_[np.linspace(0, 100, 10), np.linspace(90, 60, 6), np.linspace(70, 100, 6), np.linspace(90, 0, 10)]; assert cut_low(r, 30.).tolist() == [15] and cut_low(r, 45.).tolist() == []
    r = np.r_[np.linspace(0, 100, 10), np.linspace(90, 0, 10)]; assert len(cut_low(r, 5.)) == 0


def test_way_2_frames():
    r = np.r_[np.zeros(10), np.full(8, 100.), np.zeros(10), np.full(2, 100.), np.zeros(10)]; assert cut_line(r, 50.).tolist() == [10, 18]


def test_snap_wobble():
    w = np.random.default_rng(0).normal(0, .02, (2, 12)); x = np.r_[w[0], np.arange(1, 25) * .4]; y = np.r_[w[1], np.zeros(24)]; k = np.arange(36) - 3; c = go(x, y, k); m = c["held"].sum()
    assert m >= 5 and (c["rate"][:m] == 0).all() and np.ptp(c["direction"][:m + 1]) == 0 and not c["still"].any() and len(c["rate"]) == 33


def test_later_stop_is_only_marked():
    w = np.random.default_rng(1).normal(0, .02, (2, 10)); y = np.r_[np.arange(15) * .4, 5.6 + w[0], np.full(15, 5.6)]; x = np.r_[np.zeros(15), w[1], np.arange(1, 16) * .4]; c = go(x, y); assert not c["held"].any() and c["still"].sum() >= 8
    a, b, d0, d1 = later_stops(c)[0]; assert c["rate_raw"][a:b + 1].max() > 100 and abs(d0) < 20 and abs(d1 - 90) < 20
    from p1.sudden import frames
    np.testing.assert_allclose(c["rate_raw"], frames(np.arange(40), x, y)[3])


def test_blank_is_filled_and_rate_is_topped():
    np.testing.assert_allclose(fill_blank([350, np.nan, np.nan, 20]), [350, 0, 10, 20]); np.testing.assert_allclose(fill_blank([np.nan, 5, np.nan]), [5, 5, 5])
    x, y, _ = made_up(.1, 6, turn=170); c = go(x, y); assert c["rate"].max() <= 360 and c["rate_raw"].max() >= c["rate"].max()


def test_near():
    assert near([5, 10], [7.0, 20]).tolist() == [True, False] and near([5], []).tolist() == [False]; assert near_by_chance(1, 40, np.arange(40.), 2, 50, 0) == 1; assert .05 < near_by_chance(1, 100, np.array([50.]), 2, 5000, 0) < .06
