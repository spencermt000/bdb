"""Types from the angle pieces: limits, splitting, grid."""
import numpy as np
import pytest

from p1 import turntypes as K


def cloud(n=4000, seed=0):
    rng = np.random.default_rng(seed); return np.c_[rng.gamma(1.5, 28, n), np.exp(rng.normal(3.5, 1.4, n))], rng.choice(["WR", "DB", "OL"], n), rng.integers(0, 2, n)


@pytest.mark.parametrize("f", K.FACTORS)
def test_step_and_back(f):
    s = np.r_[0, np.logspace(-1, 3.3, 200)]; u = K.step(s, f); assert (np.diff(u) > 0).all(); np.testing.assert_allclose(K.unstep(u, f), s, atol=1e-9); np.testing.assert_allclose(K.step(500 * f, f) - K.step(500, f), 1); np.testing.assert_allclose(K.step(12, f) - K.step(2, f), 1)


def test_limits():
    assert K.near(14., 5., 1.25) and not K.near(16., 5., 1.25)                      # 10 deg/s is wider
    assert K.near(125., 100., 1.25) and K.near(80., 100., 1.25) and not K.near(126., 100., 1.25) and not K.near(79., 100., 1.25)
    assert K.near(0., 10., 2.) and not K.near(0., 11., 2.)
    V, C = np.array([[30., 100.], [41., 100.], [30., 130.]]), np.array([[30., 100.]] * 3); assert K.fits(V, C, 10, 1.25).tolist() == [True, False, False]


@pytest.mark.parametrize("a,f", K.PAIRS)
def test_grid_always_fits(a, f):
    V, g, s = cloud(); M = K.squares(V, a, f); assert K.fits(V, M, a, f).all(); C = K.make(("B", a, f), V, g, s); lab, ok, _, _ = K.give(("B", a, f), V, C); assert ok.all(); np.testing.assert_allclose(C[lab], M); assert len(np.unique(lab)) == len(C)
    ea, ma, es, ms = K.edges(V.max(0), a, f); assert (K.near(es[:-1], ms, f) & K.near(es[1:], ms, f)).all() and ea[-1] > V[:, 0].max() and es[-1] > V[:, 1].max()


def test_splitting_stops_at_five_percent():
    V, g, s = cloud(); w = K.H.weights(g, s); S = K.Slicer(V, w, 15., 1.5); L = S.grow(.5); idx = np.concatenate([S.nodes[p][0] for p in L]); assert sorted(idx) == list(range(len(V)))
    for p in L: i, c, _ = S.nodes[p]; assert w[i][~K.fits(V[i], S.back(c), 15., 1.5)].sum() / w[i].sum() <= .05 + 1e-12; np.testing.assert_allclose(c, np.average(S.X[i], weights=w[i], axis=0))
    par = {p[:-1] for p in L}; assert all(S.outside(p, .5)[1] > .05 for p in par)


def test_types_are_repeatable_and_sorted():
    V, g, s = cloud()
    for v in (("A", 15., 1.5), ("B", 15., 1.5)):
        C = K.make(v, V, g, s); assert np.array_equal(C, K.make(v, V, g, s)); lab, ok, g1, g2 = K.give(v, V, C); W = np.bincount(lab, K.H.weights(g, s), len(C)); assert (np.diff(W) <= 1e-12).all(); assert ok.mean() > .9
        if v[0] == "A": assert (g1 <= g2).all()


def test_one_group_when_all_fit():
    V = np.c_[np.linspace(28, 32, 50), np.linspace(28, 32, 50)]; assert len(K.make(("A", 10., 1.25), V, np.full(50, "WR"), np.zeros(50, int))) == 1


def test_empty_square_gets_nearest():
    v = ("B", 10., 1.5); C = K.make(v, np.array([[5., 5.], [30., 5.]]), np.array(["WR", "WR"]), np.zeros(2, int)); lab, ok, _, _ = K.give(v, np.array([[90., 5.], [6., 4.]]), C); assert C[lab][:, 0].tolist() == [30., 10.] and ok.tolist() == [False, True]


def test_holding():
    assert K.holding(np.array([50, 30, 10, 5, 5])) == 3 and K.holding(np.array([1.])) == 1


def test_splitting_to_a_set_number():
    V, g, s = cloud(); assert len(K.make(("A", 15., 1.5), V, g, s, number=7)) == 7
    n = len(K.make(("A", 15., 1.5), V, g, s)); assert len(K.make(("A", 15., 1.5), V, g, s, number=n + 5)) == n + 5
