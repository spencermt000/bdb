"""One line in yd/s for everyone, gaps between types, the two closest types, and jumps in position."""
import numpy as np

from p1 import speedfull as W, speedtypes as Q


def test_same_line_for_slow_and_fast_players():
    f = lambda top, dip: np.interp(np.arange(41), [0, 14, 20, 30, 40], [0, top - 1, top - 1 - dip, top, top - .1])
    for top in (3., 6., 10.):
        assert W.cut(f(top, .45)).tolist() == [14, 20] and len(W.cut(f(top, .35))) == 0
    assert len(W.cut(np.zeros(20))) == 0 and len(W.cut(np.linspace(0, .3, 20))) == 0


def test_line_scales_to_yards_not_share():
    s = np.interp(np.arange(41), [0, 14, 20, 30, 40], [0, 5, 4.4, 8, 7.5]); assert W.cut(s).tolist() == [14, 20, 30] and W.cut(s, .55).tolist() == [14, 20] and W.cut(s, .7).tolist() == []


def test_type_gaps_by_hand():
    A = np.zeros((3, 40)); A[1, :20] = 12.5; A[2, 20:] = 2.5; gs, ga, g = W.type_gaps(A)
    assert np.allclose(gs[0], [0, 12.5, 0]) and np.allclose(ga[0], [0, 0, 2.5]) and np.allclose(g[0], [0, 1, 2]) and np.isclose(g[1, 2], np.sqrt(5)) and np.allclose(g, g.T)


def test_two_nearest_match_the_pilots_rule_and_the_gaps():
    rng = np.random.default_rng(0); Z, C = rng.normal(size=(300, 40)), rng.normal(size=(9, 40)); i, j, a, b = W.two_nearest(Z, C, 70); lab, g1, g2 = Q.nearest(Z, C)
    assert np.array_equal(i, lab) and np.allclose(a * W.LIMIT, g1) and np.allclose(b * W.LIMIT, g2) and (i != j).all()
    raw = lambda q: q * Q.SCALE; gs, ga = Q.gaps(raw(Z), raw(C)[j]); assert np.allclose(np.hypot(gs / 12.5, ga / 1.25), b)
    i, j, a, b = W.two_nearest(Z, C[:1]); assert (i == 0).all() and (j == -1).all() and np.isinf(b).all()


def test_jumps_and_touches():
    x = np.arange(30) * .5; x[12:] += 1.0; f = W.jumps(x, 0 * x, np.full(30, 5.)); assert np.flatnonzero(f).tolist() == [12]
    assert W.touches(f, [0, 0, 14, 15], [9, 10, 20, 20]).tolist() == [False, True, True, False]
