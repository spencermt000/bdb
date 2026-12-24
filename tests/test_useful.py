import numpy as np

from p1 import useful as U


def test_place_and_counts():
    i = np.array([0, 0, 2, 2, 2, 2]); assert U.place(i, 3).tolist() == [0, 1, 0, 1, 2, 3]; assert U.counts(i, 3)[:, 1:].tolist() == [[1, 1, 0], [0, 0, 0], [1, 1, 1]]


def test_numbers():
    N = U.numbers(np.array([[1.], [5.], [3.], [7.]]), np.array([0, 0, 0, 2]), 3); np.testing.assert_allclose(N[0, 0], [3, 5, 1, 5, 3]); assert np.isnan(N[1]).all(); np.testing.assert_allclose(N[2, 0], [7, 7, 7, np.nan, np.nan])


def test_labels_and_rare_types():
    l = np.r_[np.zeros(30, int), np.full(30, 4), 9]; i = np.r_[np.repeat(np.arange(30), 1), np.arange(30), 30]; o = np.argsort(i, kind="stable"); X = U.labels(l[o], i[o], 31); assert X.shape == (31, 12); np.testing.assert_allclose(X.mean(0), 0, atol=1e-12); assert X[0, 0] > 0 > X[30, 0] and X[30, 2] > 0 and X[0, 3] > 0 and X[0, 7] > 0


def test_scaled_puts_missing_at_the_average():
    Z = U.scaled(np.array([[1., 2], [3, np.nan], [5, 2]])); np.testing.assert_allclose(Z[:, 0].mean(), 0); assert Z[1, 1] == 0 and (Z[:, 1] == 0).all()


def test_swap_stays_in_the_group():
    g = np.repeat([0, 1, 2], 20); j = U.swap(g, np.random.default_rng(0)); assert (g[j] == g).all() and (j != np.arange(60)).all() and len(set(j)) == 60


def test_halves_by_game():
    rng = np.random.default_rng(0); player = np.repeat(np.arange(4), 60); game = np.tile(np.repeat(np.arange(12), 5), 4); h = U.halves(game, player, rng)
    for p in range(4):
        assert (h[player == p] == 0).sum() == 30
        for g in range(12): assert len(set(h[(player == p) & (game == g)])) == 1


def fake(rng, signal, n=30, plays=30, p=8):
    m = rng.normal(0, signal, (n, p)); return [m + rng.normal(0, 1, (plays, n, p)).mean(0) for _ in range(2)]


def test_closest():
    rng = np.random.default_rng(1); a, b = U.closest(*fake(rng, 2.), np.ones(8)); assert a.mean() > .95 and b.mean() > .99; z = [U.closest(*fake(rng, 0.), np.ones(8)) for _ in range(40)]; assert abs(np.mean([q[0].mean() for q in z]) - 1 / 30) < .015; assert abs(np.mean([q[1].mean() for q in z]) - .5) < .03


def test_steady():
    rng = np.random.default_rng(2); who = np.repeat(np.arange(50), 20); X = rng.normal(0, 1, (1000, 2)); X[:, 0] += np.repeat(rng.normal(0, 3, 50), 20); s = U.steady(*U.profile(X, who, 50)); assert s[0] > .95 and s[1] < .5


def test_pairs():
    rng = np.random.default_rng(3); G = rng.normal(0, 1, (25, 6)); has = rng.random((25, 8)) < .8; same = G[:, None] + rng.normal(0, .3, (25, 8, 6)); own, both, ok = U.pairs(same, has, G, np.ones(6)); assert own[ok].mean() > .9 and both[ok].mean() > .95; z = [U.pairs(rng.normal(0, 1, (25, 8, 6)), has, G, np.ones(6)) for _ in range(20)]; assert abs(np.mean([a[k].mean() for a, _, k in z]) - .5) < .06; assert abs(np.mean([b[k].mean() for _, b, k in z]) - .5) < .06


def test_verdicts():
    assert U.verdict((.1, 2), (.2, 1), 1) == "helps"; assert U.verdict((-.5, .5), (-1, 3), 1) == "doesn't help"; assert U.verdict((-.5, 2), (.1, 3), 1) == "can't tell"; assert U.verdict((-3, -1), (0, 1), 1) == "doesn't help (worse)"


def test_mirrored_play_gives_the_same_layers():
    t = np.arange(-5, 50); x, y = 30 + np.cumsum(np.cos(t / 9) * .5), 20 + np.cumsum(np.sin(t / 14) * .6); a, b = U.layers(t, x, y, .44, 0.), U.layers(t, x, 53.3 - y, .44, 0.)
    for j in (0, 2, 4): np.testing.assert_allclose(a[j], b[j], atol=1e-6)


def test_redraw():
    g = np.repeat([0, 1], [5, 9]); R = U.redraw(g, 50, np.random.default_rng(0)); assert (R[:, :5].sum(1) == 5).all() and (R[:, 5:].sum(1) == 9).all()


def test_direction_of_a_path_segment():
    t = np.arange(0, 40); a = np.radians(30); p = U.layers(t, 30 + .5 * t * np.cos(a), 20 + .5 * t * np.sin(a), .44, 0.)[0]; assert len(p) == 1; np.testing.assert_allclose(p[0, 3], 30, atol=.01); np.testing.assert_allclose(U.layers(t, 30 + .5 * t * np.cos(a), 20 + .5 * t * np.sin(a), .44, 180.)[0][0, 3], 150, atol=.01); assert np.isnan(U.layers(t, 30 + .5 * t, 20 + 0. * t, .44)[0][0, 3])
