import numpy as np
import pytest

from p1 import fixed4 as F, fixed4v2 as V


def test_features_and_weights():
    assert [F.NAMES[j] for j in V.columns("C")] == ["net turn", "bulge", "speed range", "speed variation", "sideways acceleration"]; assert len(V.columns("D")) == 7 and set(V.columns("D")) - set(V.columns("C")) == {0, 7} == set(V.SUDDEN); assert len(V.columns("A")) == 11
    for v, n in (("C", 5), ("D", 7), ("A", 11)): w = V.weights(v); assert w.sum() == pytest.approx(1) and (w > 0).sum() == n and w.max() == pytest.approx(1 / n)


def test_gap_only_sees_the_features_in_the_set():
    a, b = np.zeros((1, 11)), np.zeros((1, 11)); b[0, [0, 1, 4, 7, 9, 10]] = 50; g = lambda v: np.sqrt(((F.stretched(a, V.weights(v)) - F.stretched(b, V.weights(v))) ** 2).sum()); assert g("C") == 0 and g("D") > 10
    b[:] = 0; b[0, V.columns("C")] = [1, 2, 3, 4, 5]; assert g("C") == pytest.approx(np.sqrt(55 / 5)) and g("D") == pytest.approx(np.sqrt(55 / 7))


def test_make_matches_round_one_and_stops_at_a_number():
    rng = np.random.default_rng(0); X = rng.normal(size=(2500, 11)) / np.sqrt(11); w = rng.uniform(.5, 2, 2500); a = F.make(X, w, 3); b = V.make(X, w, 3, {**{l: (l, None) for l in F.LIMITS}, "few": (.75, 7), "many": (1., 90)})
    for l in F.LIMITS: assert np.array_equal(a[l], b[l])
    assert len(b["few"]) == 7 and len(b["many"]) == 90


def test_left_out_features_change_nothing():
    rng = np.random.default_rng(1); Z = rng.normal(size=(1500, 11)); Y = Z.copy(); Y[:, [1, 4, 9, 10]] = 99; w = np.ones(1500); f = V.weights("D"); a, b = (V.make(F.stretched(q, f), w, 0, {0: (.75, None)})[0] for q in (Z, Y)); assert np.array_equal(a, b)


def test_years():
    drill = np.repeat(["x", "y", "z"], [60, 60, 25]); pos = np.full(145, "WR"); late = np.r_[np.tile([False, True], 30), np.tile([False, True], 30), np.zeros(25, bool)]; C = V.cells(drill, pos, late); assert len(C) == 2                          # z has no 2025
    t = np.zeros(145, int); assert V.apart(t, C, 3) == 0; t[late] = 1; assert V.apart(t, C, 3) == 100; t[:] = 0; t[:60][late[:60]] = 1; assert V.apart(t, C, 3) == 50


def test_matching_gives_2025s_values_and_keeps_the_order():
    rng = np.random.default_rng(2); late = np.arange(400) % 2 == 1; Z = rng.normal(size=(400, 3)); Z[~late, 1] += 5; C = V.cells(np.full(400, "x"), np.full(400, "y"), late); Y = V.matched(Z, C, [1]); assert np.array_equal(Y[late], Z[late]) and np.array_equal(Y[:, [0, 2]], Z[:, [0, 2]]); assert np.sort(Y[~late, 1]) == pytest.approx(np.sort(Z[late, 1]), abs=.35); assert np.array_equal(np.argsort(Y[~late, 1]), np.argsort(Z[~late, 1]))


def test_spread_inside():
    lab = np.repeat([0, 1], 500); rng = np.random.default_rng(3); Z = np.c_[lab * 100. + rng.normal(size=1000), rng.normal(size=1000)]; s, e = V.inside(Z, lab, np.ones(1000), 2); assert s[0] < .05 and s[1] == pytest.approx(1, abs=.01) and e.shape == (2, 2)
    assert V.averages(Z, lab, np.ones(1000), 3)[1] == pytest.approx(Z[500:].mean(0)) and (V.averages(Z, lab, np.ones(1000), 3)[2] == 0).all()


def test_pairs():
    rng = np.random.default_rng(4); P = rng.normal(size=(300, 2)); pl = rng.integers(0, 40, 300); a, b = V.most_apart(P, pl); D = V.rms(P[:, None], P[None]); D[pl[:, None] == pl[None]] = -1; assert V.rms(P[a], P[b]) == pytest.approx(D.max())
    lab = rng.integers(0, 6, 300); a, b = V.random_pairs(lab, pl, 2000, rng); assert (lab[a] == lab[b]).all() and (pl[a] != pl[b]).all() and len(a) > 1500
    D = np.array([[0, 3, 1], [3, 0, 2], [1, 2, 0.]]); assert V.closest_pairs(D, 2) == [(0, 2), (1, 2)]
