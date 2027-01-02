import numpy as np
import pandas as pd
import pytest

from p1 import state_setup as S, v3final as V

Z = [np.array([0, 0, 1, 1, 1]), np.array([2, 1, 1])]


def test_stays_by_hand():
    s = S.stays(Z); assert s.values.tolist() == [[0, 0, 0, 2, True, False, 5], [0, 1, 2, 3, False, True, 3], [1, 2, 0, 1, True, False, 3], [1, 1, 1, 2, False, True, 2]]


def test_two_plays_never_share_a_stay(): assert len(S.stays([np.ones(3, int), np.ones(4, int)])) == 2


def test_closest_gap_is_the_saved_type():
    rng = np.random.default_rng(0); X = rng.normal(size=(50, 4)); X[3, 3] = np.nan
    for s in ("speed sliding", "angle sliding"): C = V.types(s)["averages"]; g = S.gaps(X, C); a, d, *_ = V.closest(X, C); assert (g.argmin(1) + 1 == a).all() and np.allclose(g.min(1), d)


def test_inputs_of_a_play():
    k = np.arange(-5, 40); x = 20 + .6 * k; y = 25 + np.where(k > 15, .5 * (k - 15), 0.); m = S.measure(k, x, y); w = V.windows_and_types(k, x, y); assert all(len(m[c]) == 36 for c in ("D", "C", "gaps", "labels", "see")); assert (m["labels"][:, 0] == w["speed sliding"].type).all() and (m["labels"][:, 1] == w["angle sliding"].type).all() and np.isclose(m["D"][0, 0], 6)


def test_left_and_right_are_the_same():
    k = np.arange(40); x = 20 + .6 * k; y = 25 + np.where(k > 15, .5 * (k - 15), 0.); a, b = S.measure(k, x, y), S.measure(k, x, -y); assert all(np.allclose(a[c], b[c]) for c in ("D", "C", "gaps", "labels"))


def made(draw, n=400, T=60, seed=0):
    rng = np.random.default_rng(seed); O = []
    for _ in range(n):
        z, k = [], 0
        while len(z) < T + 30: z += [k] * draw(rng); k = 1 - k
        O.append(np.array(z[30:30 + T]))
    return O


def test_coin_has_no_length_of_its_own():
    r = [S.own_length(S.stays(made(lambda g: int(g.geometric(1 / 9)), seed=i)), seed=i) for i in range(5)]; t = pd.concat(r); assert abs(t.spread.mean() - 1) < .05 and t.beyond.astype(bool).sum() <= 1


def test_real_length_is_seen():
    t = S.own_length(S.stays(made(lambda g: max(2, int(round(g.normal(9, 1.8))))))); assert t.beyond.astype(bool).all() and (t.spread < .5).all()


def test_goes_on_counts_cut_off_stays_up_to_the_cut():
    v, r = S.goes_on(np.array([2, 2, 3, 4]), np.array([True, False, True, False]), 4); assert r.tolist() == [4, 4, 2, 1] and np.allclose(v, [1, .75, .375, .375])


def test_rebuild_and_borders():
    see = [np.array([[0., 1], [0, 1], [2, 5], [2, 5], [2, 5]]), np.array([[1., 0], [2, 5], [2, 5]])]; assert S.rebuild(Z, see, Z, see) == pytest.approx([100, 100]); assert S.borders_back(Z, Z)[0] == 100 and S.same(Z, Z) == 1 and S.keeps(Z, Z) == 100


def test_order_is_seen_and_random_order_is_not():
    rng = np.random.default_rng(0); a = [np.tile([0, 1, 2], 8) for _ in range(50)]; x, y = S.follows(S.stays(a)); assert x > 99 and y == pytest.approx(100 * (1 - np.log(2) / np.log(3)), abs=1)          # a state never follows itself, so 1 of 3 is already out
    b = []
    for _ in range(300):
        z = [0]
        while len(z) < 30: z.append(int(rng.choice([k for k in range(4) if k != z[-1]])))
        b.append(np.array(z))
    x, y = S.follows(S.stays(b)); assert abs(x - y) < 2


def test_matching():
    T = [np.array([0, 0, 1, 1, 1, 1])]; F = [np.array([2, 2, 0, 0, 0, 1])]; one, many = S.matched(F, T, 3); assert one.tolist() == [1, -1, 0] and many.tolist() == [1, 1, 0] and S.right(F, T, many) == 100 and S.right(F, T, one) == pytest.approx(500 / 6)
