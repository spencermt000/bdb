import numpy as np
import pytest

from p1 import fixed4 as F, fixed4v2 as V, fixed4v3 as E


def test_sets():
    assert [E.ALL[j] for j in E.columns("E")] == ["net turn", "bulge", "speed range", "speed variation", "sideways acceleration", E.NET]; assert E.columns("C like E") == E.columns("C") == V.columns("C")
    for v, n in (("E", 6), ("C", 5), ("C like E", 5)): w = E.weights(v); assert w.sum() == pytest.approx(1) and (w > 0).sum() == n and w.max() == pytest.approx(1 / n)


def test_net_change_keeps_zero_and_sign():
    P = np.zeros((2, 5, 4)); P[0, :, 2] = [2, 3, 4, 5, 6]; P[1, :, 2] = [6, 5, 4, 3, 2]; assert E.net(P).tolist() == [4, -4]
    v = np.r_[np.linspace(-1, 3, 4001), 0.]; w = np.ones(len(v)); sn = E.fit_net(v, w, .05); z = E.scaled(np.ones((len(v), 11)), v, {k: np.ones(11) for k in ("floor", "low", "high", "mean", "sd")}, sn)[:, 11]
    assert z[-1] == 0 and (np.sign(z) == np.sign(v)).all() and (np.diff(z[:-1]) >= 0).all(); assert z.std() == pytest.approx(1) and z.mean() > .3          # the average is not taken off
    assert E.signed_log(np.array([.05, -.05]), .05) == pytest.approx([np.log(2), -np.log(2)])


def test_shapes_by_hand():
    S = np.array([[5, 5.2, 5.4, 5.6, 5.8], [5, 4.8, 4.6, 4.4, 4.2], [5, 5.3, 5.6, 5.3, 5], [3, 2, 1, 2, 3], [5, 5.05, 5, 5.02, 5], [5, 5.05, 4.8, 4.5, 4.4], [5, 5.15, 4.8, 4.5, 4.4], [5, 4.8, 5.1, 5.3, 5.2]]); assert E.shape(S).tolist() == [1, 1, 2, 3, 0, 1, 2, 3]; assert E.shape(S, .2).tolist() == [1, 1, 2, 3, 0, 1, 1, 3]
    up, dn = E.turning_back(S); assert up[2] == pytest.approx(.6) and dn[3] == pytest.approx(2) and (up[:2] == 0).all()


def test_rarer_and_mixing():
    lab = np.array([0] * 10 + [1] * 10); a = np.r_[np.ones(10), np.zeros(10)].astype(bool); w = np.ones(20); assert E.rarer(lab, a, ~a, w) == (0, 50); assert E.mixing(lab, a, ~a, w) == 0
    a = np.tile([True, False], 10); assert E.rarer(lab, a, ~a, w) == (50, 50) and E.mixing(lab, a, ~a, w) == 100
    a = np.r_[np.ones(8), np.zeros(2), np.zeros(10)].astype(bool); assert E.rarer(lab, a, ~a, w) == pytest.approx((10, 40)); assert E.mixing(lab, a, ~a, w) == 50                    # 20% is half of 40%


def test_outside():
    f = E.weights("E"); A = np.zeros((1, 12)); Z = np.zeros((3, 12)); Z[1, 11] = 3; Z[2, [2, 11]] = [4, 3]; i, g, part, without = E.outside(Z, A, f, .75); assert i.tolist() == [1, 2] and g == pytest.approx([0, 3 / np.sqrt(6), 5 / np.sqrt(6)]); assert part[0, 11] == 1 and part[1, 2] == pytest.approx(16 / 25) and part.sum(1) == pytest.approx([1, 1]); assert without[0, 11] == 0 and without[1, 2] == pytest.approx(3 / np.sqrt(6))


def test_e_splits_what_c_cannot():
    rng = np.random.default_rng(0); n = 2000; Z = rng.normal(size=(n, 12)) * .1; up = rng.random(n) < .5; Z[:, 11] = np.where(up, 1, -1) * 1.5; w = np.ones(n)
    for v, mixed in (("E", 0), ("C", 100)): f = E.weights(v); X = F.stretched(Z, f); C = V.make(X, w, 0, {0: (.5, None)})[0]; lab = F.nearest(X, C)[0]; assert E.mixing(lab, up, ~up, w) == mixed


def test_shuffled_keeps_the_weighted_shares():
    rng = np.random.default_rng(0); kind = rng.choice(["a", "b", "c"], 500); w = np.where(kind == "a", 5., np.where(kind == "b", 1., 2.)); y = rng.random(500) < np.where(kind == "a", .5, .1); r = E.shuffled(kind, rng); assert sorted(r) == list(range(500)) and (kind[r] == kind).all() and (r != np.arange(500)).any(); assert w @ y[r] == pytest.approx(w @ y)
