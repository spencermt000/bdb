"""Player groups, matching, path scores, shuffling and the two checks on small examples with known answers."""
import numpy as np

from p1 import pathcut_choose as C, pathcut_overlap as O, pathcut_rotate as R, pathcut_step5 as S5

N = 20
t = np.linspace(0, 1, N)
SH = np.array([t + 0j, t + 1.5j * t * (1 - t), np.where(t < .5, t, 1 - t) + .1j * t, np.where(t < .5, t, .5 + 1j * (t - .5))])
DIST = S5.gaps(R.flat(SH), R.flat(SH), True)
ONE = np.zeros((C.GROUPS + 1,) * 2, int)


def paths(*types):
    off = np.r_[0, np.cumsum([len(x) for x in types])]; lab = np.concatenate(types).astype(int); return off, SH[lab], np.arange(1.0, len(lab) + 1), np.zeros(len(types), int), ONE, lab[None, None], DIST[None, None]


def off_diag(n):
    return ~np.eye(n, dtype=bool)


def test_groups_spread_positions_and_players_evenly():
    pos = np.array(["WR"] * 67 + ["TE"] * 28 + ["DB"] * 91); g = C.player_groups(pos, np.random.default_rng(0)); assert np.ptp(np.bincount(g)) <= 1
    for p in set(pos):
        assert np.ptp(np.bincount(g[pos == p], minlength=10)) <= 1


def test_a_pair_never_uses_a_version_its_players_helped_make():
    v, at = C.versions(); assert len(v) == 56 and v[0] == () and sum(len(x) == 1 for x in v) == 10 and sum(len(x) == 2 for x in v) == 45
    for a in range(11):
        for b in range(11):
            assert set(v[at[a, b]]) == {a, b} - {10}


def test_every_segment_goes_to_its_most_similar_one_in_both_directions():
    a = paths([0, 1], [1, 0, 0]); s = C.path_scores(*a, off_diag(2)); assert np.allclose(s[:2, 0, 1], 0) and s[2, 0, 1] == 1 and np.isclose(s[3, 0, 1], DIST[0, 1], atol=1e-5) and np.isclose(s[4, 0, 1], 0, atol=1e-5)      # order plays no part; the first types differ
    b = paths([0, 1], [0]); s = C.path_scores(*b, off_diag(2)); assert np.isclose(s[0, 0, 1], 1 / 3, atol=1e-5) and np.isclose(s[1, 0, 1], DIST[0, 1] / 3, atol=1e-5) and np.allclose(s[:, 0, 1], s[:, 1, 0]) and np.isnan(s[0, 0, 0])
    A, F = C.match_rows(np.array([0]), np.array([1]), *b); assert A.tolist() == [[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]] and F[:, 2].tolist() == [1, 0, 1] and np.isclose(F[1, 1], 1)


def test_length_and_number_score_by_hand():
    off, Z, _, g, v, l, d = paths([0, 1], [0]); yd = np.array([2.0, 8.0, 4.0]); s = C.path_scores(off, Z, yd, g, v, l, d, off_diag(2)); assert np.isclose(s[5, 0, 1], np.mean([np.log(2), np.log(2), np.log(2)]) + np.log(2), atol=1e-5)


def test_each_pair_uses_its_own_version():
    off, Z, yd, _, _, l, d = paths([0], [0], [0]); lab = np.stack([l[0, 0], np.array([0, 1, 2])])[None]; ver = np.array([[0, 1], [1, 0]]); s = C.path_scores(off, Z, yd, np.array([0, 0, 1]), ver, lab, np.stack([d[0, 0]] * 2)[None], off_diag(3)); assert s[0, 0, 1] == 0 and s[0, 0, 2] == 1


def test_shuffled_orders_are_never_the_real_one_and_cover_the_rest():
    got = {n: {tuple(C.other_order(n, s)) for s in range(400)} for n in (2, 3, 4)}; assert got[2] == {(1, 0)} and len(got[3]) == 5 and len(got[4]) == 23 and all(tuple(range(n)) not in got[n] and all(sorted(o) == list(range(n)) for o in got[n]) for n in got)


def test_ordered_scores_real_shuffled_and_last_kept():
    a = paths([0, 1, 2], [0, 1, 2], [0, 1]); f = lambda how, s=1: C.ordered_scores(*a, off_diag(3), how, s); r = f(0); assert np.isclose(r[0, 0, 1], 0) and np.isnan(r[0, 0, 2]); assert all(f(1, s)[0, 0, 1] > 0 for s in range(20)); assert np.isclose(f(2)[0, 0, 1], 2 / 3, atol=1e-5)
    b = paths([0, 1], [0, 1]); assert np.isnan(C.ordered_scores(*b, off_diag(2), 2, 1)[0, 0, 1]) and C.ordered_scores(*b, off_diag(2), 1, 1)[0, 0, 1] == 1


def brute(S, lab, ok, pl, c, i, top):
    j = [k for k in range(len(S)) if ok[i, k] for _ in range(int(c[pl[k]]))]; a = [S[i, k] for k in j if lab[k] == lab[i]]; b = [S[i, k] for k in j if lab[k] != lab[i]]; auc = np.mean([(x < y) + .5 * (x == y) for x in a for y in b]); v = sorted(S[i, k] for k in j); cut = v[top - 1]; inside = [k for k in j if S[i, k] < cut]; tie = [k for k in j if S[i, k] == cut]; m = lambda q: sum(lab[k] == lab[i] for k in q)
    return auc, (m(inside) + (top - len(inside)) * m(tie) / len(tie)) / top, len(a) / len(j)


def test_both_checks_agree_with_counting_by_hand_also_with_repeated_players_and_ties():
    rng = np.random.default_rng(0); n = 60; pl = rng.integers(0, 12, n); lab = rng.integers(0, 3, n); S = np.round(rng.random((n, n)), 1).astype(np.float32); S = np.minimum(S, S.T); ok = pl[:, None] != pl; cnt = rng.integers(0, 3, (12, 4)).astype(float); cnt[:, 0] = 1; A = C.checks(S, lab, ok, pl, cnt, 5, 20, 3)
    for i in range(0, n, 7):
        for d in range(4):
            assert np.allclose(A[:, i, d], brute(S, lab, ok, pl, cnt[:, d], i, 5), atol=1e-5)
    assert np.isnan(C.checks(S, lab, ok, pl, cnt, 5, 70, 3)[1]).all()


def test_perfect_and_useless_scores():
    lab = np.arange(80) % 2; pl = np.arange(80); one = np.ones((80, 1)); f = lambda S: C.average(C.checks(S.astype(np.float32), lab, off_diag(80), pl, one)[0], np.ones((80, 1)))[0]; assert f((lab[:, None] != lab).astype(float)) == 1 and f(np.zeros((80, 80))) == .5


def test_repeats_give_every_player_one_vote():
    pl = np.array([0, 0, 0, 1, 1, 2]); lab = np.zeros(6, int); S = np.full((6, 6), 4.0); S[:3, :3] = 1; S[3:5, 3:5] = 3; rep = (pl[:, None] == pl) & off_diag(6); x, v, n = C.one_vote(S, lab, pl, np.ones((3, 1)), rep); assert x[0] / x[1] == 2 and x[2] / x[3] == 4 and (v, n) == (2, 4)


def test_closest_breaks_ties_at_random_and_never_picks_missing_pairs():
    from p1.pathcut_choose_run import closest
    X = np.tile([np.nan, 0, 0, 0, 0, 5.0], (200, 1)); got = closest(X, np.random.default_rng(0)); assert set(got.ravel()) == {1, 2, 3, 4} and closest(np.array([[3.0, 1, 2, np.nan]]), np.random.default_rng(0)).tolist() == [[1, 2, 0]]


def test_scoring_with_one_version_uses_that_version():
    from p1.pathcut_choose_run import by_version
    n = 80; lab = np.repeat(np.arange(n) % 2, 2); L = np.array([[lab, 0 * lab], [0 * lab, lab]]); d = {"off": np.arange(0, 2 * n + 1, 2), "pl": np.arange(n), "play": np.arange(n), "cnt": np.ones((n, 1)), "Z": SH[lab], "yd": np.ones(2 * n), "lab": L, "label": np.arange(n) % 2}
    x = by_version(d, np.broadcast_to(DIST, (2, 2, 4, 4)).copy(), 1); assert np.allclose(x[0, :, 0, 0], 100) and np.allclose(x[1, :, 0, 0], 50) and np.allclose(x[0, :, 1, 0], 50) and np.allclose(x[1, :, 1, 0], 100)
