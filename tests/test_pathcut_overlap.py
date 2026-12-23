"""Pair counting, matching, kept shares, cores and shuffles on small examples with known answers."""
import numpy as np

from p1 import pathcut_overlap as O, pathcut_rotate as R, pathcut_step5 as S5


def brute(yd, pl, play, r):
    return {(i, j) for i in range(len(yd)) for j in range(i) if pl[i] != pl[j] and play[i] != play[j] and max(yd[i], yd[j]) <= r * min(yd[i], yd[j]) + 1e-9}


def test_pairs_are_exactly_the_allowed_ones():
    rng = np.random.default_rng(0); yd = np.r_[1.0, 1.1, 1.2, rng.uniform(1, 4, 60)]; pl = rng.integers(0, 6, 63); play = rng.integers(0, 15, 63); I, J = O.pairs(yd, pl, play, 1.1)
    assert {(max(i, j), min(i, j)) for i, j in zip(I, J)} == brute(yd, pl, play, 1.1) and len(I) == len(brute(yd, pl, play, 1.1)); assert len(O.pairs(np.array([1.0, 1.1]), np.array([0, 1]), np.array([0, 1]), 1.1)[0]) == 1
    assert len(O.pairs(np.array([1.0, 1.0]), np.array([0, 0]), np.array([0, 1]), 1.1)[0]) == 0 and len(O.pairs(np.array([1.0, 1.0]), np.array([0, 1]), np.array([5, 5]), 1.1)[0]) == 0


def test_pair_gap_is_the_best_rotation_gap():
    rng = np.random.default_rng(1); X = np.cumsum(rng.normal(size=(8, 40)), 1) / 20; X[:, [0, 20]] = 0; I, J = np.triu_indices(8, 1); assert np.allclose(O.pair_gap(R.cx(X), I, J), S5.gaps(X, X, True)[I, J], atol=1e-7)


def test_four_groups_counted_by_hand():
    a, b = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1]); I, J = np.triu_indices(4, 1); assert O.groups(a, b, I, J).tolist() == [O.BOTH, O.FIRST, O.NEITHER, O.FIRST, O.NEITHER, O.SECOND]


def test_segment_weights_give_every_segment_the_same_say():
    I, J = np.array([0, 0, 0, 4]), np.array([1, 2, 3, 5]); g = np.zeros(4, int); y = np.array([1.0, 0, 0, 1]); w = O.per_segment(I, J, g, 6); per = [1 / 3, 1, 0, 0, 1, 1]; assert np.isclose((w * y).sum() / w.sum(), np.mean(per))


def test_plain_and_matched_averages_and_repeated_players():
    y = np.array([[1.0], [0], [1], [1], [0], [5]]); g = np.array([1, 1, 2, 1, 2, 2]); c = np.array([0, 0, 0, 1, 1, 2]); p, q = np.zeros(6, int), np.ones(6, int); one = np.ones((1, 2)); w = np.ones(6)
    f = lambda o, k: o[0, k, 0, 0] / o[0, k, 0, 1]; r = O.tally(y, g, w, p, q, c, 0, 1, 2, one); assert np.isclose(f(r, 1), 2 / 3) and np.isclose(f(r, 2), 2)
    ok, k = O.has_match(c, g, 1, 2); assert ok.tolist() == [True] * 5 + [False]; r = O.tally(y[ok], g[ok], w[ok], p[ok], q[ok], k[ok], 3, 1, 2, one); h = np.array([2 / 3, 1 / 2]); assert np.isclose(f(r, 1), (h * [.5, 1]).sum() / h.sum()) and np.isclose(f(r, 2), (h * [1, 0]).sum() / h.sum())
    r = O.tally(y[:2], g[:2], w[:2], np.array([0, 1]), np.array([1, 2]), c[:2], 0, 1, 2, np.array([[2.0, 1, 0], [1, 1, 3]])); assert r[0, 1, 0].tolist() == [2, 2] and r[1, 1, 0].tolist() == [1, 4]


def test_matching_removes_a_difference_that_is_only_shape_and_length():
    rng = np.random.default_rng(2); n = 60000; gap, yd = rng.uniform(0, .05, n), rng.uniform(1, 10, n); g = np.where(rng.random(n) < .2 + 12 * gap, 1, 2); y = (rng.random(n) < .9 - 12 * gap).astype(float)[:, None]; z = np.zeros(n, int); one = np.ones((1, 2)); w = np.ones(n)
    d = lambda o: o[0, 1, 0, 0] / o[0, 1, 0, 1] - o[0, 2, 0, 0] / o[0, 2, 0, 1]; ok, k = O.has_match(O.cells(gap, yd), g, 1, 2); assert d(O.tally(y, g, w, z, z + 1, z, 0, 1, 2, one)) < -.05 and abs(d(O.tally(y[ok], g[ok], w[ok], z[ok], z[ok] + 1, k[ok], k.max() + 1, 1, 2, one))) < .015


def test_kept_share_by_hand():
    a, b = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1]); w = np.ones(4); k, c = O.kept(a, b, w); assert np.allclose(k[:3], [.5, .5, 0]) and np.isnan(k[3]) and np.allclose(c, 1 / 3); assert np.allclose(O.kept(a, a, w)[0][:3], 1)
    assert np.isclose(O.kept(a, b, np.array([1.0, 3, 1, 1]))[0][0], .75)


def test_cores_are_shared_by_every_sorting_and_need_enough_players():
    L = np.array([[0] * 6 + [1] * 2, [0] * 4 + [1] * 4, [0] * 8]); p = np.array([0, 1, 2, 2, 0, 0, 0, 1]); k, n, pl, ok = O.cores(L, p, 3); assert n.tolist() == [4, 2, 2] and k.tolist() == [0, 0, 0, 0, 1, 1, 2, 2] and pl.tolist() == [3, 1, 2] and ok.tolist() == [True, False, False]
    rng = np.random.default_rng(0); s = O.shuffle_in(L[0], np.array([0] * 4 + [1] * 4), rng); assert s[:4].tolist() == [0] * 4 and sorted(s[4:]) == [0, 0, 1, 1]


def test_shuffled_pieces_keep_blocks_whole_stay_in_their_stratum_and_keep_sizes():
    rng = np.random.default_rng(3); st = np.repeat([0, 1], 300); block = np.arange(600) // 3; piece = np.where(st == 0, 0, np.arange(600) // 3 % 3); f = O.Shuffle(piece, block, st); S = np.array([f(rng) for _ in range(20)])
    assert all((s.reshape(-1, 3) == s[::3, None]).all() and (s[:300] == 0).all() and np.abs(np.bincount(s[300:], minlength=3) - 100).max() <= 3 for s in S) and len(np.unique(S, axis=0)) > 1


def test_explained_share_agrees_between_kinds_and_is_small_for_random_pieces():
    rng = np.random.default_rng(4); p = np.repeat([0, 1], 50); y = p + rng.normal(size=100); assert np.isclose(O.explained(p, y=y), O.explained(p, sq=(y[:, None] - y) ** 2)); c = rng.integers(0, 4, 100); assert np.isclose(O.explained(p, code=c), O.explained(p, sq=(c[:, None] != c).astype(float)))
    assert np.isclose(O.explained(p, code=p), 1) and O.explained(p, y=rng.permutation(y)) < .1


def test_small_pieces_are_left_out_until_nothing_changes():
    piece = np.array([0] * 5 + [1] * 5 + [2] * 2); player = np.r_[np.arange(5), np.arange(5), 0, 1]; st = np.zeros(12, int); assert O.enough(piece, player, st, 3).tolist() == [True] * 10 + [False] * 2; assert not O.enough(piece, player, piece, 3).any()


def test_matched_difference_ignores_the_held_factor():
    rng = np.random.default_rng(5); n = 40000; c = rng.integers(0, 5, n); hi = rng.random(n) < (c + 1) / 7; y = c + .3 * hi; d, used = O.matched_diff(y.astype(float), hi, c, 5, np.zeros(n, int), np.ones((1, 1))); assert np.isclose(d[0], .3) and used == n


def test_adding_up_per_two_players_gives_the_same_averages():
    rng = np.random.default_rng(6); n = 500; y, g, w, p, q = rng.normal(size=(n, 3)), rng.integers(0, 4, n), rng.random(n), rng.integers(0, 5, n), rng.integers(5, 9, n); cnt = rng.integers(0, 3, (7, 9)).astype(float); assert np.allclose(O.plain(y, g, w, p, q, cnt), O.tally(y, g, w, p, q, np.zeros(n, int), 0, 0, 3, cnt))
