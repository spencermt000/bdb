import numpy as np
import pytest

from p1 import angle_path as A
from p1.angle_types import wrap


def test_reading_between_frames():
    v = np.array([0., 10, 20, 5, 7]); off = np.array([0, 3, 5]); assert np.allclose(A.at(v, off, np.array([0, 1]), np.array([[.5, 2.], [0, .5]])), [[5, 20], [5, 6]])


def test_moments_skip_standing_still_and_keep_the_ends():
    yd = np.array([0., 1, 1, 1, 2, 3]); m = A.moments(yd, np.array([0, 6]), np.array([0]), np.array([0.]), np.array([3.]), np.array([0.]), np.array([5.]), 7)[0]; assert np.allclose(m, [0, .5, 1, 3.5, 4, 4.5, 5])


def test_overall_direction_and_the_farthest_point_rule():
    P = np.array([[0., 0], [0, 5], [0, .1], [0, 0], [3, 0], [6, 0]]); d, near = A.overall(P, np.array([0, 3, 6]), np.array([0, 1]), np.array([0, 0]), np.array([2, 2])); assert np.allclose(d, [0, 90]) and list(near) == [True, False]


def test_direction_steps_are_the_same_for_mirrored_stretches():
    d = np.random.default_rng(0).uniform(-180, 180, 500); b = np.random.default_rng(1).random(500) > .5; assert (A.steps(d) == A.steps(-d)).all() and (A.steps(d, b) == A.steps(-d, ~b)).all() and set(A.steps(d)) == set(range(6)) and set(A.steps(d, b)) == set(range(12)) and A.steps(np.array([180., -180, 29.9, 30])).tolist() == [5, 5, 0, 1]


def test_folds_keep_players_whole_and_positions_even():
    pl = np.repeat(np.arange(40), 5); g = np.where(pl < 20, "a", "b"); f = A.folds(pl, g, 0); assert all(len(set(f[pl == p])) == 1 for p in range(40)) and (np.bincount(f[g == "a"]) == 20).all()


def test_average_ignores_side_and_wraps():
    Z = np.array([[170., 10], [-174, -14], [-170, -10]]); C, cost = A.averages(Z, np.zeros(3, int), 1, np.ones(3)); assert np.allclose(np.abs(C[0]), [171.333333, 11.333333]) and cost[0] == pytest.approx(3 * np.mean([32 / 9, 32 / 9]), rel=1e-6)
    Z = np.array([[178.], [-178.]]); assert np.allclose(np.abs(A.averages(Z, np.zeros(2, int), 1, np.ones(2))[0]), 178)


def test_mirrored_stretches_give_the_same_prediction():
    r = np.random.default_rng(0); n = 300; Z = wrap(r.uniform(0, 180, (n, 1)) + r.normal(0, 20, (n, 5))); lab = r.integers(0, 12, n); pl = r.integers(0, 40, n); f, w = A.folds(pl, np.zeros(n), 0), np.ones(n); flip = r.random(n) > .5; z0 = np.zeros(n, int)
    a = A.predict([lab, z0], f, w, A.fit_curves(Z, w))[0]; C = A.averages(Z[f != 0], lab[f != 0], 12, w[f != 0])[0]; t = f == 0; assert np.allclose(A.gap2(Z[t], C[lab[t]]), A.gap2(-Z[t], C[lab[t]])) and np.isfinite(a).all()
    a1 = A.left_curves(Z, lab, w); a2 = A.left_curves(np.where(flip[:, None], -Z, Z), lab, w); assert a1 == pytest.approx(a2, rel=.02)


def test_falls_back_when_there_are_too_few_and_never_uses_own_fold():
    n = 60; f = np.arange(n) % 5; lab = np.r_[np.zeros(55, int), np.ones(5, int)]; y = np.r_[np.zeros(55), np.full(5, 100.)]; w = np.ones(n); e, used = A.predict([lab, np.zeros(n, int)], f, w, A.fit_number(y, w)); assert (used[:55] == 0).all() and (used[55:] == 1).all() and np.allclose(e[:55], 0) and (e[55:] > 0).all()
    y = np.arange(n) * 1.0; e, _ = A.predict([np.zeros(n, int)], f, w, A.fit_number(y, w)); assert e[7] == pytest.approx((7 - y[f != 2].mean()) ** 2)


def test_most_common_class():
    y = np.array([0, 0, 1, 1, 1, 0] * 10); lab = np.array([0, 0, 1, 1, 1, 0] * 10); w = np.ones(60); assert A.predict([lab, np.zeros(60, int)], np.arange(60) % 5, w, A.fit_class(y, w))[0].mean() == 1


def test_share_of_pairs_counts_only_different_players():
    a, b, pl = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2]); assert A.share_pairs(a, b, pl) == (50.0, 50.0)


def test_shared_information():
    a = np.repeat([0, 1], 50); b = np.tile([0, 1], 50); w = np.ones(100); assert A.shared(a, a, w)[0] == pytest.approx(np.log(2)) and A.shared(a, b, w)[0] == pytest.approx(0, abs=1e-12)


def test_left_inside_labels():
    y = np.r_[np.zeros(50), np.ones(50)]; lab = np.repeat([0, 1], 50); assert A.left_number(y, lab, np.ones(100)) == pytest.approx(0) and A.left_number(y, np.tile([0, 1], 50), np.ones(100)) == pytest.approx(100)
    Z = np.repeat(np.r_[np.full(50, 20.), np.full(50, 90.)][:, None], 4, 1); assert A.left_curves(Z, lab, np.ones(100)) == pytest.approx(0, abs=1e-6)


def test_path_gap_with_and_without_the_best_turn():
    t = np.linspace(0, 1, 20); X = np.r_[t, t ** 2][None]; c, s = np.cos(.3), np.sin(.3); Y = np.r_[c * t - s * t ** 2, s * t + c * t ** 2][None]; M = np.r_[t, -t ** 2][None]; assert A.path_gap(X, Y, True)[0] < 1e-7 and A.path_gap(X, Y)[0] > .05 and A.path_gap(X, M)[0] < 1e-9


def test_giving_a_stretch_the_others_direction_and_timing():
    m = np.linspace(0, 1, 101); turn = np.where(m < .5, -30., 30.)[None]; clock = (np.linspace(0, 1, 20) ** 3)[None]; own, both = A.swap(np.array([100.]), clock, np.array([10.]), turn); assert np.allclose(both - own, 90) and (own[0] == 40).sum() == (np.linspace(0, 1, 20) ** 3 >= .5).sum()
