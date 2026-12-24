import itertools

import numpy as np
import pytest

from p1 import fixed4an as A


def test_phase_and_time():
    assert A.phase(np.array([0, 4, 8, 12, 0]), np.array([4, 8, 12, 16, 4]), np.array([8, 8, 8, 8, np.nan])).tolist() == [0, 0, 2, 2, 3]; assert A.phase(np.array([6]), np.array([10]), np.array([8.])).tolist() == [1]; assert A.time_group([0, 7, 8, 31, 32, 99]).tolist() == [0, 0, 1, 3, 4, 4]


def test_redraws_stay_in_position():
    g = np.array(["a"] * 5 + ["b"] * 3); C = A.redraws(g, 50); assert (C[0] == 1).all() and (C[:, :5].sum(1) == 5).all() and (C[:, 5:].sum(1) == 3).all() and C.shape == (51, 8)


def test_players_count_the_same():
    N = np.zeros((2, 1, 1, A.K)); N[0, 0, 0, 1] = 1000; N[1, 0, 0, 2] = 1; assert A.averages(N, np.ones((1, 2)))[0, 0, 0, [1, 2]].tolist() == [.5, .5]


def test_compare_by_hand_and_same_speed():
    n = 40; cell = np.repeat([0, 1], 20); N = np.zeros((n, 2, 2, A.K))                    # cell 0 is mostly fast, cell 1 mostly slow; the type depends on speed alone
    for i in range(n): f = 40 if cell[i] == 0 else 10; N[i, cell[i], 0, 1] = f; N[i, cell[i], 1, 2] = 50 - f
    C = np.ones((1, n)); raw = A.compare(N.sum(2, keepdims=True), C); assert raw["d"][0, 0, 1] == pytest.approx(.6) and raw["d"][0, 1, 1] == pytest.approx(-.6) and raw["share"][0, 1] == pytest.approx(.8); same = A.compare(N, C); assert np.nanmax(np.abs(same["d"])) == pytest.approx(0) and same["covered"] == pytest.approx([1, 1])
    assert raw["players"].tolist() == [20, 20] and raw["pieces"].tolist() == [1000, 1000]


def test_strata_without_a_partner_are_left_out():
    N = np.zeros((30, 2, 2, A.K)); N[:15, 0, 0, 1] = 5; N[:15, 0, 1, 2] = 5; N[15:, 1, 0, 3] = 10; o = A.compare(N, np.ones((1, 30))); assert o["covered"].tolist() == [.5, 1] and o["d"][0, 0, 1] == 1 and o["d"][0, 0, 2] == 0


def test_solid():
    v = np.ones((4, 3)); lo = np.array([[.5, .5, .5]] * 3 + [[.5, -.1, .5]]); hi = v * 2; thin = np.zeros((4, 3), bool); thin[2, 2] = True; assert A.solid(v, lo, hi, thin).tolist() == [True, False, False]


def test_same_label_against_counting():
    rng = np.random.default_rng(0); p, r, s, t = rng.integers(5, size=60), rng.integers(3, size=60), rng.integers(2, size=60), rng.integers(1, 4, size=60); N = A.counts(p, r, s, t, (5, 3, 2, A.K)); w = 1 / np.bincount(p, minlength=5)[p]; num = den = 0; base = np.zeros((2, 2)); mix = np.zeros(2)
    for i, j in itertools.permutations(range(60), 2):
        if p[i] == p[j] or s[i] != s[j]: continue
        z = w[i] * w[j]; base[s[i]] += z * (r[i] == r[j]), z
        if t[i] == t[j]: num += z * (r[i] == r[j]); den += z; mix[s[i]] += z
    a, b, _, _ = A.same_label(N, np.ones((1, 5))); assert a[0] == pytest.approx(100 * num / den) and b[0] == pytest.approx(100 * (mix * base[:, 0] / base[:, 1]).sum() / den)


@pytest.mark.parametrize("skip", [0, 1])
@pytest.mark.parametrize("group", [[0] * 6, [0, 0, 1, 1, 0, 1]])
def test_follows_against_every_order(skip, group):
    typ, group = np.array([1, 1, 2, 3, 2, 1]), np.array(group); O, X = A.follows(typ, group, skip); tot = np.zeros((A.K, A.K)); n = 0
    for o in itertools.permutations(range(6)):
        if (group[list(o)] == group).all(): np.add.at(tot, (typ[list(o)][:-1 - skip], typ[list(o)][1 + skip:]), 1); n += 1
    assert X == pytest.approx(tot / n) and O.sum() == 5 - skip and X.sum() == pytest.approx(5 - skip) and O[1, 1] == (1 if skip == 0 else 0)


def test_ratio_players_and_positions_equal():
    O, X = np.zeros((3, A.K, A.K)), np.zeros((3, A.K, A.K)); O[0, 1, 1], X[0, 1, 1], X[0, 1, 2] = 100, 50, 50; O[1, 1, 2] = X[1, 1, 2] = 1; O[2, 1, 1] = X[2, 1, 1] = 5; r, o, e = A.ratio(O, X, np.ones((1, 3)), np.array(["a", "a", "b"])); assert o[0, 1, 1] == pytest.approx(75) and e[0, 1, 1] == pytest.approx(62.5) and r[0, 1, 1] == pytest.approx(1.2)


def test_distance():
    assert A.distance(np.array([1., 0]), np.array([0., 1])) == 1 and A.distance(np.array([.5, .5]), np.array([.5, .5])) == 0
