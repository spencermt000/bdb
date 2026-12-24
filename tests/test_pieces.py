import numpy as np

from p1 import pieces as P, turncut as T

R = np.r_[np.zeros(20), np.arange(1, 11) * 9., np.full(20, 90.)]      # 0, then 90 deg/s for 1 s, then flat


def test_three_lines_three_pieces():
    k, v, s, a, n, var = P.pieces(R, 100.); assert k.tolist() == [0, 19, 29, 49]; np.testing.assert_allclose(s, [0, 90, 0], atol=1e-6); np.testing.assert_allclose(a, [0, 90, 0], atol=1e-6); assert n.tolist() == [19, 10, 20]; np.testing.assert_allclose(var, 0, atol=1e-6)


def test_neighbors_the_same_way_stay_two_pieces():
    r = np.r_[np.arange(0, 21) * 3., 60 + np.arange(1, 11) * 20.]; k, _, s, *_ = P.pieces(r, 100.); assert k.tolist() == [0, 20, 30]; np.testing.assert_allclose(s, [30, 200], atol=1e-6)


def test_mirrored():
    r = np.cumsum(np.random.default_rng(0).normal(0, 6, 80)); r -= r[0]; a, b = P.pieces(r, 100.), P.pieces(-r, 100.); assert np.array_equal(a[0], b[0]); np.testing.assert_allclose(a[2], -b[2], atol=1e-8); np.testing.assert_allclose(a[5], b[5], atol=1e-8)


def test_variance_by_hand():
    r = np.cumsum(np.random.default_rng(1).normal(0, 4, 40)); k, v, s, a, n, var = P.pieces(r, 200.)
    for j in range(len(s)): i = np.arange(k[j], k[j + 1] + 1); np.testing.assert_allclose(var[j], np.mean((r[i] - np.interp(i, k, v)) ** 2))


def test_too_short(): assert all(len(z) == 0 for z in P.pieces(np.zeros(1), 100.)[2:])


def test_pair_is_one_to_one_and_closest_first():
    assert P.pair(np.array([10., 12.]), np.array([12.]), 2).tolist() == [-1, 0]; assert P.pair(np.array([10.]), np.array([12.]), 2).tolist() == [0]; assert P.pair(np.array([10.]), np.array([13.]), 2).tolist() == [-1]


def test_most():
    j, w = P.most(np.array([0., 10.]), np.array([10., 20.]), np.array([0., 4.]), np.array([4., 12.])); assert j.tolist() == [1, 1]; np.testing.assert_allclose(w, [.6, .2])


def test_true_cuts():
    p = (np.array([90, -60]), np.array([10, 20]), np.array([0, 2]), np.array([5]), np.array([0, 5, 0])); t = np.array([[10, 20], [25, 45]]); c = P.true_cuts(p, t)
    assert c[:, 0].tolist() == [10, 20, 25, 43, 45]; assert c[:, 3].tolist() == [0, 1, 0, 2, 1]; np.testing.assert_allclose(c[0, 1:3], [0, 90]); np.testing.assert_allclose(c[3, 1:3], [-60 * .4 / 18 * 10, -180]); np.testing.assert_allclose(c[1, 1:3], [90, 5])


def test_no_cut_where_the_slope_stays():
    assert P.true_cuts((np.array([15]), np.array([30]), np.array([0]), np.zeros(0, int), np.array([5, 0])), np.array([[5, 35]]))[:, 0].tolist() == [35]


def test_true_cuts_come_back_without_noise():
    rng = np.random.default_rng(3); p = (np.array([90, -135]), np.array([5, 10]), np.array([0, 0]), np.array([12]), np.zeros(3)); d, t = T.lay(rng, p, np.full(70, 5.), 0, False); assert P.pieces(d, 30.)[0][1:-1].tolist() == P.true_cuts(p, t)[:, 0].tolist()


def test_random_places():
    z = P.random_places(np.random.default_rng(0), 3, 9, 4, 50); assert z.shape == (50, 4) and z.min() >= 4 and z.max() <= 8 and all(len(set(a)) == 4 for a in z)


def test_ridge_adds_two_labels():
    rng = np.random.default_rng(0); a, b = rng.integers(0, 4, 4000), rng.integers(0, 3, 4000); y = a * 2. - b; f = P.ridge(y, np.ones(4000), [a, b], [4, 3], 1e-6); np.testing.assert_allclose(f([a, b]), y, atol=1e-4)
