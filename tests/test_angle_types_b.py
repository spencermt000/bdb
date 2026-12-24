import numpy as np
import pytest

from p1 import angle_types as P2, angle_types_b as B

SA, SB = B.space_a(B.A_LIMITS[0]), B.space_b(20.0)


def rand(n, seed):
    r = np.random.default_rng(seed); return np.c_[r.uniform(-180, 180, n), r.uniform(-200, 200, n), B.log_rate(r.uniform(0, 500, n))]


def flipped(Y, sp):
    return Y * sp.sign


def test_three_numbers_keep_the_side_and_the_whole_turn():
    Y = B.three(np.array([170., 0, 0, -10]), np.array([0., 90, 250, 350]), np.array([5., 100, 700, 20]), np.array([0]), np.array([3])); assert np.allclose(Y[0], [170, 350, np.log(360)])
    assert B.three(np.zeros(3), np.zeros(3), np.array([1., 2, 3]), np.array([0]), np.array([2]))[0, 2] == pytest.approx(np.log(15))


def test_limits_are_a_circle_an_amount_and_a_ratio():
    g = lambda a, b: SA.gaps(SA.scale(np.array([a])), SA.scale(np.array([b])), np.array([False]))[0]; l = B.log_rate
    assert np.allclose(g([175, 0, l(100)], [-175, 0, l(135)]), [.5, 0, 1]) and np.allclose(g([0, 350, l(3)], [0, -10, l(15)]), [0, 18, 0])
    assert np.allclose(g([0, 0, l(20)], [0, 0, l(27)]), g([0, 0, l(200)], [0, 0, l(270)]))


@pytest.mark.parametrize("sp,make", [(SA, rand), (SB, lambda n, s: np.random.default_rng(s).uniform(-180, 180, (n, B.N)))])
def test_mirrored_pieces_get_the_same_type_and_the_closest_one(sp, make):
    Y, C = sp.scale(make(70, 0)), sp.scale(make(9, 1)); a, b = B.assign(Y, C, sp.kind, sp.half), B.assign(sp.scale(flipped(sp.real(Y), sp)), C, sp.kind, sp.half); assert (a[0] == b[0]).all() and (a[3] == b[3]).all() and np.allclose(a[2], b[2]) and (a[1] != b[1]).all()
    D = np.stack([np.minimum(*[(sp.gaps(Y, np.repeat(c[None], 70, 0), np.full(70, f)) ** 2 * (B.N if sp is SB else 1)).sum(1) for f in (False, True)]) for c in C], 1); o = np.argsort(D, 1); assert (a[0] == o[:, 0]).all() and (a[3] == o[:, 1]).all() and np.allclose(a[2], D.min(1))


def test_curve_types_match_part_2s_gap():
    r = np.random.default_rng(3); Y = r.uniform(-180, 180, (20, B.N)); C = r.uniform(-180, 180, (20, B.N)); f = r.random(20) > .5; z = np.zeros_like(Y); assert np.allclose(SB.gaps(SB.scale(Y), SB.scale(C), f)[:, 0] * 20, P2.gaps(np.c_[Y, z], np.c_[C, z], f)[0])


def test_average_on_the_circle_and_of_ratios():
    Y = np.array([[178., 50, np.log(50)], [-172., 50, np.log(200)]]); C = SA.real(B.kmeans(SA.scale(Y), 1, np.ones(2), SA)[0])[0]; assert abs(abs(C[0]) - 177) < 1e-4 and abs(C[1]) == pytest.approx(50) and np.exp(C[2]) == pytest.approx(100)


def test_a_mirrored_group_is_one_type_and_every_limit_splits():
    r = np.random.default_rng(0); base = lambda s, t, h: np.c_[r.normal(s, 2, 30), r.normal(t, 2, 30), np.log(h) + r.normal(0, .02, 30)]; n = lambda Y: len(B.make(B.Slicer(SA.scale(Y), np.ones(len(Y)), SA), 1.0)); a = base(40, 60, 90)
    assert n(np.r_[a, base(40, 60, 90) * SA.sign]) == 1 and n(np.r_[a, base(120, 60, 90)]) == 2 and n(np.r_[a, base(40, -60, 90)]) == 2 and n(np.r_[a, base(40, 60, 300)]) == 2


def test_no_group_breaks_the_five_percent_rule_and_wider_limits_give_fewer():
    S = B.Slicer(SA.scale(rand(300, 5)), np.ones(300), SA); assert all(S.outside(p, 1.0)[1] <= .05 for p in S.grow(1.0)) and len(S.grow(2.0)) < len(S.grow(1.0))


def test_largest_type_comes_first():
    Y = np.r_[np.tile([[10., 0, 3]], (5, 1)), np.tile([[100., 0, 3]], (20, 1))] + np.random.default_rng(0).normal(0, .01, (25, 3)); C = SA.real(B.make(B.Slicer(SA.scale(Y), np.ones(25), SA), 1.0)); assert abs(C[0, 0]) == pytest.approx(100, abs=1)


def test_rebuilt_turn_starts_ends_and_peaks_where_it_should():
    Z = B.rebuild([30], [90], [180], [.5], [20], 2001)[0]; r = np.diff(Z) / (2.0 / 2000); assert Z[0] == pytest.approx(30) and Z[-1] == pytest.approx(120) and r.max() == pytest.approx(180, rel=.001) and abs(r.argmax() - 1000) < 5
    Z = B.rebuild([0], [-40], [100], [1.0], [20], 2001)[0]; r = np.diff(Z) / (2.0 / 2000); assert Z[-1] == pytest.approx(-40) and r.min() == pytest.approx(-100, rel=.01) and r.argmin() > 1990


def test_rebuild_edge_cases():
    assert np.allclose(B.rebuild([10], [0], [15], [.3], [10]), 10) and np.allclose(B.rebuild([0], [100], [50], [.5], [20]), B.even([0], [100]), atol=.5)
    Z = B.rebuild([0], [300], [360], [.5], [5]); assert Z[0, 0] == 0 and Z[0, -1] == pytest.approx(300) and np.isfinite(Z).all()
