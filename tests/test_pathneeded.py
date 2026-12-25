"""Can the path layer be dropped? Small examples worked out by hand."""
import numpy as np

from p1 import pathneeded as W


def play(x, y, d): return np.c_[np.asarray(x, float), np.asarray(y, float), np.ones(len(x)), np.asarray(d, float)]


def test_lookback():
    # 3 yd up, then 4 yd to the right: 5 straight, 7 traveled, 90 degrees; the second play stands beside it and must not leak in
    a = play([0, 0, 0, 0, 1, 2, 3, 4], [0, 1, 2, 3, 3, 3, 3, 3], [0, 0, 0, 0, 90, 90, 90, 90]); b = play([50] * 6, np.arange(6) * 2., [350, 350, 10, 10, 350, 350]); f = np.r_[a, b]; off = np.array([0, 8])
    far, r, t, e = W.lookback(f, off, np.array([0, 0, 0, 1, 1]), np.array([7, 7, 3, 5, 2]), 10); np.testing.assert_allclose(far, [7, 7, 3, 10, 4]); np.testing.assert_allclose(r, [5 / 7, 5 / 7, 1, 1, 1]); np.testing.assert_allclose(t, [90, 90, 0, 0, 20], atol=1e-9); assert e.all()
    far, r, t, e = W.lookback(f, off, np.array([0, 0]), np.array([7, 4]), 4); np.testing.assert_allclose(far, [4, 4]); np.testing.assert_allclose(t, [90, 90]); np.testing.assert_allclose(r, [1, np.sqrt(10) / 4]); assert not e.any()


def test_left_and_right_are_the_same_and_there_and_back_cancels():
    d = [0, 30, 60, 60, 60]; x = [0, 1, 2, 3, 4]; o = np.zeros(1, int); l = np.array([4]); a, b = W.lookback(play(x, x, d), o, o, l, 4), W.lookback(play(x, x, [-v % 360 for v in d]), o, o, l, 4); assert a[2][0] == b[2][0] == 60 and W.lookback(play(x, x, [0, 45, 0, 315, 0]), o, o, l, 4)[2][0] == 0


def test_scale_and_groups():
    rng = np.random.default_rng(0); r, t = 1 - rng.uniform(0, .5, 4000), rng.uniform(0, 180, 4000); w = np.ones(4000); sc = W.fit(r, t, w, np.array([.01, 2.])); X = W.scaled(r, t, sc); np.testing.assert_allclose(X.mean(0), 0, atol=1e-9); np.testing.assert_allclose(X.std(0), np.sqrt(.5), rtol=1e-9)
    b, G, sh = W.groups(X, w); assert G.shape == (16, 16) and np.allclose(G, G.T) and G[0, 0] == 0 and abs(sh.sum() - 1) < 1e-12; g = W.in_group(X, b); assert g.min() == 1 and g.max() == 16 and np.bincount((g - 1) // 4).max() <= 1001


def test_weights_of_the_rows():
    n = np.nan; one = lambda v: np.array([[n, v, 2 - v], [v, n, 1.], [2 - v, 1., n]], np.float32); p = {"S": one(1.), "A": one(.5) * 7, "L": one(1.5), "P": one(.2) * 100, "B": one(1.8)}
    np.testing.assert_allclose(W.mix(p, "1")[0, 1], 3, rtol=1e-6); np.testing.assert_allclose(W.mix(p, "2")[0, 1], 3.2, rtol=1e-6); np.testing.assert_allclose(W.mix(p, "2 half")[0, 1], 3.1, rtol=1e-6); np.testing.assert_allclose(W.mix(p, "5")[0, 1], 4.3, rtol=1e-6)


def line(**z):
    R = {}
    for k in (("routes", False), ("routes", True), ("drills", False), ("drills", True), ("position", False), ("position", True)):
        for h in ("2 - 1", "2 half - 1", "3 - 2", "3 - 2 half", "3 - 1"): R[(*k, h)] = (0, -.5, .5)
    return R


def test_the_line():
    ok = lambda R: [bool(v[1]) for v in W.judge(R)]; R = line(); assert ok(R) == [True, True, False]
    R["drills", True, "2 half - 1"] = (.6, .1, 1.0); R["routes", False, "3 - 1"] = (1, .1, 2); assert ok(R) == [False, True, True]
    R["position", False, "3 - 2"] = (0, -1.2, 1); R["drills", False, "3 - 1"] = (-1, -2, -.1); assert ok(R) == [False, False, False]
    R = line(); R["position", True, "2 - 1"] = (5, 4, 6); assert ok(R)[0]                         # position with direction doesn't decide
