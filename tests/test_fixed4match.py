import numpy as np

from p1 import fixed4match as G


def side(M):
    """One part per player, one row each."""
    M = np.asarray(M, float); return M[:, None], np.isfinite(M)[:, None] * 1., np.ones((len(M), 1), bool)


def test_minus_usual_leaves_him_out_and_falls_back():
    v = np.array([1., 3, 5, 10, 20]); p = np.array([0, 0, 1, 2, 3]); narrow = np.array([0, 0, 0, 1, 1]); wide = np.zeros(5, int); r, l = G.minus_usual(v, p, (narrow, wide), (1, 1)); assert r[:, 0].tolist() == [-4, -2, 3, -10, 10] and (l == 0).all()
    r, l = G.minus_usual(v, p, (narrow, wide), (2, 3)); assert (l == 1).all() and np.isclose(r[0, 0], 1 - 35 / 3) and np.isclose(r[2, 0], 5 - 34 / 4)
    r, l = G.minus_usual(v, p, (narrow,), (2,)); assert (l == -1).all() and np.isnan(r).all()


def test_changing_his_own_rows_never_changes_what_is_usual_for_him():
    rng = np.random.default_rng(0); v, p, k = rng.normal(size=60), rng.integers(6, size=60), rng.integers(3, size=60); a = v - G.minus_usual(v, p, (k,), (1,))[0][:, 0]; w = v + 100 * (p == 2); b = w - G.minus_usual(w, p, (k,), (1,))[0][:, 0]; assert np.allclose(a[p == 2], b[p == 2])


def test_table_types_and_equal_parts():
    R = np.array([[1.], [3], [10], [7]]); who, part, ty = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0]); S, N = G.table(R, who, part, 2, 2); assert np.isclose(G.mean(S, N, 1)[0][0, 0], 14 / 3)
    S, N = G.table(R, who, part, 2, 2, equal=True); assert np.isclose(G.mean(S, N, 1)[0][0, 0], 6)
    S, N = G.table(R, who, part, 2, 2, ty, 2); m = G.mean(S, N, 1)[0]; assert m[0].tolist() == [1, 6.5] and m[1, 0] == 7 and np.isnan(m[1, 1]) and np.isnan(G.mean(S, N, 2)[0][0, 0])


def test_steady():
    rng = np.random.default_rng(1); who = np.repeat(np.arange(200), 40); play = np.tile(np.repeat(np.arange(10), 4), 200); luck = rng.normal(size=(200, 10))[who, play]; assert G.steady(luck[:, None], who, play, 200)[0] < .25          # pieces of one play are not separate proof
    s = G.steady((luck + rng.normal(size=200)[who])[:, None], who, play, 200)[0]; assert abs(s - 1 / 1.1) < .05


def test_only_shared_drills_count():
    S = np.array([[[1.], [5], [100]], [[2.], [6], [0]]]); N = np.array([[[1.], [1], [1]], [[1.], [1], [0]]]); has = N[:, :, 0] > 0; m = G.shared(S, N, has, 1, False); assert m[0, 1, 0] == 3 and m[1, 0, 0] == 4 and np.isclose(m[0, 0, 0], 106 / 3)
    assert G.compared(has, np.ones((2, 1), bool), 2)[0, 1] and not G.compared(has, np.ones((2, 1), bool), 3).any()


def test_perfect_shuffled_and_planted():
    rng = np.random.default_rng(2); t = rng.normal(size=(60, 8)); w = np.ones(8); ok = G.compared(np.ones((60, 1), bool), np.ones((60, 1), bool), 3); W = np.ones((1, 60)); s = lambda A, B, perm=None: G.pairwise(*(lambda o: (o[0], o[2]))(G.score([G.ready(side(A), side(B), w, 1)], ok, perm)), W)[0]
    assert s(t, t) == 100 and G.closest(*(lambda o: (o[0], o[2]))(G.score([G.ready(side(t), side(t), w, 1)], ok)))[0].mean() == 1
    weak = s(t + 2 * rng.normal(size=t.shape), t + 2 * rng.normal(size=t.shape)); assert 55 < weak < 75
    z = [s(t, t, rng.permutation(60)) for _ in range(200)]; assert abs(np.mean(z) - 50) < 1


def test_same_as_the_earlier_score():
    """One part per drill, everything there: equal to useful.pairs, which was used in the earlier test."""
    from p1 import useful as U
    rng = np.random.default_rng(3); C, has, g = rng.normal(size=(12, 6, 5)), rng.random((12, 6)) < .7, rng.normal(size=(12, 5)); g = (g - g.mean(0)) / g.std(0, ddof=1); w = rng.random(5); C[~has] = 0; own, both, ok = U.pairs(C, has, g, w); N = np.repeat(has[:, :, None], 5, 2) * 1.; o = G.score([G.ready((C, N, has), side(g), w, 1)], G.compared(has, np.ones((12, 1), bool), 3)); assert (o[2] == ok).all() and ok.any() and (o[0][ok] == own[ok]).all() and (o[1][ok] == both[ok]).all()


def test_blank_types_are_skipped():
    t = np.array([[1., 0], [0, np.nan], [3, 2], [2, 5]]); o = G.score([G.ready(side(t), side(t), np.ones(2), 1)], ~np.eye(4, dtype=bool)); assert o[4][0, 1] == 1 and o[4][0, 2] == 2 and o[2][0, 1]


def test_redraw_and_deal():
    W = G.redraws(10, 50, 0); assert (W.sum(1) == 10).all() and (W[0] == 1).all(); M = np.random.default_rng(0).random((10, 10)); ok = ~np.eye(10, dtype=bool); assert np.isclose(G.pairwise(M, ok, W)[0], 100 * M[ok].mean())
    h = G.deal([9, 8, 7, 6, 5], np.random.default_rng(0)); assert h[0] != h[1] and h[2] != h[3]
