"""Frame map, round 2: estimates of cut-off pieces, sliding, survival."""
import numpy as np

from p1 import framemap as F, framemap2 as M

D3 = np.array([[0, 1, 5], [1, 0, 3], [5, 3, 0.]])


def test_lengths_same_type_then_the_closest():
    q = M.Lengths([1] * 30 + [2] * 30 + [3] * 30, [*range(1, 31), *range(11, 41), *range(101, 131)], D3, 10); assert q.of(1, 5)[:1] == (17.5,) and q.of(1, 5)[3:5] == (26, 1)
    m, lo, hi, n, u, far = q.of(1, 28); assert n == 3 + 13 and u == 2 and far == 1 and lo >= 28; assert q.of(1, 39)[4] == 3 and q.of(1, 999)[:4] == (999, 999, 999, 0)


def play():
    T = np.array([[1, 1, 49]] * 2 + [[1, 1, 1]] * 4 + [[2, 1, 1]] * 4, np.int16); out = [F.spread([0, 6], 10, [1, 2]), F.spread([0], 10, [1]), F.spread([2], 10, [1])]; P = np.stack([o[1] for o in out], 1).astype(np.float32); S = np.log(np.stack([o[2] for o in out], 1)).astype(np.float32); O = np.stack([o[3] for o in out], 1); P[:2, 2] = S[:2, 2] = np.nan; O[:2, 2] = False; return T, P, S, O


def test_fill_and_count():
    T, P, S, O = play(); tb = [M.Lengths([1, 2] * 20, [6, 12] * 20, D3[:2, :2]), M.Lengths([1] * 20, [20] * 20, D3[:1, :1]), M.Lengths([1] * 20, [16] * 20, D3[:1, :1])]; V, L = M.values2(T, P, S, O, tb); c, f = V["count"], V["fill"]
    np.testing.assert_allclose(np.exp(c[1][:, 0]), [1, 2, 3, 4, 5, 6, 1, 2, 3, 4], rtol=1e-5); np.testing.assert_allclose(f[1][6:, 0], np.arange(1, 5) / 12, rtol=1e-5); np.testing.assert_allclose(f[1][:6, 0], P[:6, 0]); np.testing.assert_allclose(f[1][:, 1], np.arange(1, 11) / 20, rtol=1e-5); np.testing.assert_allclose(np.exp(f[2][2:, 2]), 16, rtol=1e-5); assert np.isnan(f[1][:2, 2]).all() and np.isnan(c[1][:2, 2]).all() and np.array_equal(V["old"][1], P, equal_nan=True) and len(L[0]) == 4
    t, n, i = M.finished(T, P, S, O, np.ones(10, bool))[0]; assert t.tolist() == [1] and n.tolist() == [6] and i.tolist() == [5]


def test_far_shifts():
    rng = np.random.default_rng(0)
    for n in range(4, 90):
        for _ in range(20): z, a, b = M.far_shifts(n, rng); d = [M.apart(z, a, n), M.apart(z, b, n), M.apart(a, b, n)]; assert z == 0 and min(d) >= n / 4 - 1 and 0 <= a < n and 0 <= b < n
    assert M.far_shifts(2, rng) == (0, 0, 0)


def test_survival():
    assert M.survival(1, [1, 2, 3, 4], [False] * 4) == 2 and M.survival(3, [1, 2, 3, 4, 5], [False] * 5) == 4 and M.survival(1, [2, 2, 2, 9], [True, True, True, False]) == 9 and M.survival(1, [2, 3], [True, True]) == np.inf


def test_too_short_and_close():
    assert M.too_short([1, 3, 6, 11], [.2, .6, .4, .7], [0] * 4) == 11 and M.too_short([1, 3], [.6, .6], [.1, .1]) == 1 and M.too_short([1, 3], [.6, .4], [0, 0]) is None and M.too_short([1, 3], [.6, .8], [.7, .7]) == 3
    assert M.close(1, None, (np.array([12.5, 13]), np.array([1.25, 0]))).tolist() == [True, False] and M.close(2, np.array([0, 1, 2])).tolist() == [True, True, False]


def test_balance():
    from p1.framemap2_fit import balance
    a, b = np.array(["x"] * 6 + ["y"] * 2 + ["z"]), np.array(["x"] * 2 + ["y"] * 4 + ["q"]); u, v = balance(a, b); assert u.tolist() == [1] * 8 + [0] and v.tolist() == [3, 3, .5, .5, .5, .5, 0]


def test_match_makes_the_test_look_like_the_real_ones():
    from p1.framemap2_cut import NAMES, bins, match
    assert bins(np.array([1, 2, 3, 10, 11, 31, 99])).tolist() == [0, 0, 1, 2, 3, 6, 6] and len(NAMES) == 7
    ts, tb, tt = np.array(["g"] * 20), np.r_[np.zeros(10, int), np.ones(10, int)], np.r_[np.ones(5, int), np.full(5, 2), np.ones(10, int)]; w = match((np.array(["g"] * 4), np.array([0, 0, 0, 1]), np.array([1, 1, 2, 7]), np.ones(4)), (ts, tb, tt)); np.testing.assert_allclose([w[:5].sum(), w[5:10].sum(), w[10:].sum()], [.5, .25, .25])


def test_viewer_page():
    from p1 import framemap2_view as W
    p = W.page(); assert p.count("/*DATA*/") == 1 and "function cutOff" in p and "https://" not in p and p.count("stroke-dasharray':i==piece(l).length-1") == 1
