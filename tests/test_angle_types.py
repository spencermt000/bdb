import numpy as np
import pytest

from p1 import angle_types as A

N = A.N


def flat(angle, rate):
    return np.r_[np.full(N, float(angle)), np.full(N, float(rate))]


def noisy(n, base, seed, sd=2.0):
    rng = np.random.default_rng(seed); Z = np.repeat(base[None], n, 0) + rng.normal(0, sd, (n, 2 * N)); Z[:, :N] = A.wrap(Z[:, :N]); Z[:, N:] = np.abs(Z[:, N:]); return Z


def test_numbers_go_the_way_he_turned_through_straight_back():
    signed = np.array([170.0, -170.0]); turned = np.array([0.0, 20.0]); Z = A.numbers(signed, turned, np.array([10.0, 30.0]), np.array([0]), np.array([1]))
    assert np.allclose(np.abs(Z[0, :N]).min(), 170) and np.allclose(Z[0, N:], np.linspace(10, 30, N))
    Z = A.numbers(signed, np.array([0.0, -340.0]), np.zeros(2), np.array([0]), np.array([1])); assert np.abs(Z[0, :N]).min() < 10


def test_running_to_one_side_and_back_across_is_not_flat():
    Z = A.numbers(np.array([90.0, 0.0, -90.0]), np.array([0.0, -90.0, -180.0]), np.full(3, 90.0), np.array([0]), np.array([2])); assert np.allclose(Z[0, :N], np.linspace(90, -90, N))
    assert A.gaps(Z, flat(90, 90)[None])[0][0] > 90


def test_gap_takes_the_short_way_around():
    a, r, pa, pr = A.gaps(flat(175, 5)[None], flat(-175, 8)[None]); assert a[0] == pytest.approx(10) and r[0] == pytest.approx(3) and pa[0] == pytest.approx(10) and pr[0] == pytest.approx(3)


def test_assign_equals_the_long_way_of_doing_it():
    rng = np.random.default_rng(0); Z, C = [np.c_[rng.uniform(-180, 180, (n, N)), rng.uniform(0, 360, (n, N))] for n in (60, 7)]; p = A.PAIRS[1]; lab, flip, d, l2, d2 = A.assign(A.scale(Z, p), A.scale(C, p), 180 / p[0])
    D = np.array([[[np.sum((g[0] / p[0]) ** 2 + (g[1] / p[1]) ** 2) * N for g in (A.gaps(z, c), A.gaps(A.mirror(z), c))] for c in C] for z in Z]); E = D.min(2); o = np.argsort(E, 1)
    assert (lab == o[:, 0]).all() and (l2 == o[:, 1]).all() and np.allclose(d, np.sort(E, 1)[:, 0]) and np.allclose(d2, np.sort(E, 1)[:, 1]) and (flip == (D[np.arange(60), lab, 1] < D[np.arange(60), lab, 0])).all()


def test_mirrored_pieces_always_get_the_same_type():
    rng = np.random.default_rng(1); Z = np.c_[rng.uniform(-180, 180, (80, N)), rng.uniform(0, 360, (80, N))]; C = np.c_[rng.uniform(-180, 180, (9, N)), rng.uniform(0, 360, (9, N))]; f = lambda z: A.assign(A.scale(z, A.PAIRS[0]), A.scale(C, A.PAIRS[0]), 12.0)
    assert (f(Z)[0] == f(A.mirror(Z))[0]).all() and np.allclose(f(Z)[2], f(A.mirror(Z))[2])


def test_average_is_taken_on_the_circle():
    p = A.PAIRS[0]; Z = np.stack([flat(170, 10), flat(-160, 30)]); C = A.kmeans(A.scale(Z, p), 1, np.ones(2), 180 / p[0])[0] * np.repeat(p, N); assert np.allclose(np.abs(A.wrap(C[0, :N] * np.sign(C[0, 0]))), 175) or np.allclose(np.abs(C[0, :N]), 165)
    # as is they are 30 apart (average 185); mirrored, 170 and 160 are 10 apart (average 165)
    assert np.allclose(np.abs(C[0, :N]), 165) and np.allclose(C[0, N:], 20)


def test_average_with_weights_and_close_pieces():
    p = A.PAIRS[0]; Z = np.stack([flat(178, 0), flat(-178, 0) + np.r_[np.linspace(0, -30, N), np.zeros(N)], flat(178, 0)]); Z[:, :N] = A.wrap(Z[:, :N]); C, lab, flip = A.kmeans(A.scale(Z, p), 1, np.ones(3), 12.0); a, r, _, _ = A.gaps(Z, C[lab] * np.repeat(p, N), flip); assert a.max() < 25


def test_two_groups_and_their_mirrors_give_two_types():
    p = A.PAIRS[0]; a, b = noisy(40, flat(40, 20), 0), noisy(40, flat(120, 90), 1); Z = np.r_[a[:20], A.mirror(a[20:]), b[:20], A.mirror(b[20:])]; S = A.Slicer(A.scale(Z, p), np.ones(80), 12.0); C = A.make(S, 1.0); lab = A.assign(A.scale(Z, p), C, 12.0)[0]
    assert len(C) == 2 and len(set(lab[:40])) == 1 and len(set(lab[40:])) == 1 and lab[0] != lab[40] and (C[:, :N].sum(1) > 0).all()


def test_a_group_around_straight_back_is_not_split():
    p = A.PAIRS[0]; Z = noisy(60, flat(180, 10), 3, 4.0); assert (Z[:, :N] > 0).any() and (Z[:, :N] < 0).any(); assert len(A.make(A.Slicer(A.scale(Z, p), np.ones(60), 12.0), 1.0)) == 1


def test_both_limits_must_hold():
    p = A.PAIRS[0]; w = np.ones(40)
    assert len(A.make(A.Slicer(A.scale(np.r_[noisy(20, flat(30, 20), 0), noisy(20, flat(30, 120), 1)], p), w, 12.0), 1.0)) == 2
    assert len(A.make(A.Slicer(A.scale(np.r_[noisy(20, flat(10, 20), 0), noisy(20, flat(90, 20), 1)], p), w, 12.0), 1.0)) == 2


def test_no_group_breaks_the_five_percent_rule():
    rng = np.random.default_rng(5); Z = np.c_[rng.uniform(-180, 180, (150, 1)) + np.linspace(0, 1, N) * rng.uniform(-90, 90, (150, 1)), np.repeat(rng.uniform(0, 200, (150, 1)), N, 1)]; Z[:, :N] = A.wrap(Z[:, :N]); p = A.PAIRS[1]; S = A.Slicer(A.scale(Z, p), np.ones(150), 9.0)
    for l in (1.0, 1.5): assert all(S.outside(q, l)[1] <= .05 for q in S.grow(l))
    assert len(S.grow(1.5)) < len(S.grow(1.0))


def test_group_gaps_match_the_real_unit_gaps():
    Z = noisy(30, flat(-175, 30), 7, 8.0); p = A.PAIRS[2]; S = A.Slicer(A.scale(Z, p), np.ones(30), 180 / p[0]); _, c, g = S.nodes["r"]; f = A.assign(S.X, c[None], S.half)[1]; a, r, _, _ = A.gaps(Z, c * np.repeat(p, N), f); assert np.allclose(g, np.maximum(a / p[0], r / p[1]))


def test_gap_between_types_ignores_side():
    C = np.stack([flat(40, 10), flat(-40, 10), flat(100, 40)]); a, r = A.between(C, A.PAIRS[0]); assert a[0, 1] == pytest.approx(0) and a[0, 2] == pytest.approx(60) and r[0, 2] == pytest.approx(30) and np.allclose(a, a.T)


def test_spread_left_inside_types():
    lab = np.repeat([0, 1], 50); y = lab * 10.0; e, sh, s, i = A.left(lab, y, np.ones(100)); assert e == pytest.approx(0, abs=1e-9) and sh > 90 and s == pytest.approx(5) and i == pytest.approx(0, abs=1e-6)
