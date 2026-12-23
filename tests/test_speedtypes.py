"""Stretching, the two gaps, the both-must-fit rule, splitting and sorting on made-up segments."""
import numpy as np

from p1 import dip as DIP, speedtypes as Q, typesplit as TS

U = np.linspace(0, 1, 20)


def segs(level, bend, sd=0.0, rng=None):
    """Scaled numbers: a level speed and an acceleration bump."""
    Z = np.c_[np.outer(level, np.ones(20)), np.outer(bend, np.sin(np.pi * U))]; return Z + (rng.normal(0, sd, Z.shape) if sd else 0)


def test_stretch():
    v = np.r_[9, 0, 1, 2, 3, 9.0]
    assert np.allclose(Q.stretch(v, 1, 4), [np.linspace(0, 3, 20)]) and np.allclose(Q.stretch(v, 1, 4, 7), [[0, .5, 1, 1.5, 2, 2.5, 3]])
    w = np.array([0, 4, 0, 0, 2.0]); r = Q.stretch(w, [0, 1], [4, 4], 5); assert np.allclose(r[0], w) and np.allclose(r[1], [4, 1, 0, .5, 2])
    x = np.random.default_rng(0).normal(size=80); g = Q.stretch(x, [3, 20], [41, 79]); assert np.allclose(g[0], np.interp(np.linspace(3, 41, 20), np.arange(80), x)) and np.allclose(g[1], np.interp(np.linspace(20, 79, 20), np.arange(80), x))


def test_numbers_use_his_max_for_speed_only():
    s, a = np.linspace(2, 6, 11), np.linspace(-1, 1, 11); z = Q.numbers(s, a, [0], [10], [8.0])[0]
    assert np.allclose(z[:20], np.linspace(25, 75, 20)) and np.allclose(z[20:], np.linspace(-1, 1, 20))


def test_two_gaps_by_hand():
    a, b = np.zeros(40), np.zeros(40); b[:20] = 6; b[20:30] = 2                # speed 6 off everywhere, acceleration 2 off at half the points
    gs, ga = Q.gaps(a, b); assert np.isclose(gs, 6) and np.isclose(ga, np.sqrt(2))
    z, c = np.random.default_rng(1).normal(size=(2, 5, 40)); gs, ga = Q.gaps(z, c); lab, g1, _ = Q.nearest(z, c)
    assert np.allclose(g1 ** 2, [np.square(z[i] - c).sum(1).min() / 20 for i in range(5)]) and np.allclose(np.hypot(gs, ga)[lab == np.arange(5)], g1[lab == np.arange(5)])


def test_both_must_fit():
    assert Q.fits(np.array([.9, .9, 1.1, 1.0]), np.array([.9, 1.1, .2, 1.0]), 1.0).tolist() == [True, False, False, True]
    assert Q.LIMITS == (1.0, 1.5) and np.allclose(Q.SCALE[[0, 19, 20, 39]], [10, 10, 1, 1])
    n = 200; w = np.ones(n); e = np.tile([-1, 1], n // 2)                      # half on each side of the average
    ok = segs(.9 * e, .9 * e); far = segs(.2 * e, 2.5 * e)                     # the second is off in acceleration only
    count = lambda Z, l=1.0: len(Q.Slicer(Z, w).types(l))
    assert count(ok) == 1 and count(far) == 2 and count(Q.use(far, "speed")) == 1 and count(Q.use(far, "acceleration")) == 2 and count(far, 2.0) == 1


def test_five_percent_rule_and_number():
    w = np.ones(200); a = np.zeros(200); a[:8] = 3; assert len(Q.Slicer(segs(a, 0 * a), w).types(1.0)) == 1       # 4% outside
    a[:14] = 3; assert len(Q.Slicer(segs(a, 0 * a), w).types(1.0)) == 2                                            # 7% outside
    rng = np.random.default_rng(0); Z = segs(rng.uniform(-4, 4, 900), rng.uniform(-3, 3, 900), .1, rng); S = Q.Slicer(Z, np.ones(900)); L = S.grow(1.0)
    assert all(S.outside(p, 1.0)[1] <= .05 for p in L) and sorted(np.concatenate([S.nodes[p][0] for p in L])) == list(range(900))
    assert len(L) > len(S.grow(1.5)) > 1 and len(S.types(1.0, 5)) == 5 and len(S.types(1.0, 60)) == 60


def test_no_flipping():
    e = np.tile([-1., 1.], 100); Z = segs(np.zeros(200), 3 * e); C = Q.Slicer(Z, np.ones(200)).types(1.0); lab, g, _ = Q.nearest(Z, C)
    assert len(C) == 2 and np.allclose(g, 0, atol=1e-6) and (lab[::2] == lab[0]).all() and (lab[1::2] != lab[0]).all()


def test_other_half_is_the_average_of_the_types_own_segments():
    lev = np.repeat([0., 5.], 50); Z = segs(lev, np.tile([0., 2.], 50)); S = Q.Slicer(Q.use(Z, "speed"), np.ones(100)); S.full = Z; C, A = Q.make(S, np.ones(100), 1.0, None, "speed")
    assert C.shape == (2, 20) and np.allclose(A[:, 20:], np.sin(np.pi * U)) and np.allclose(sorted(A[:, 0]), [0, 5])


def test_splitting_test_finds_clear_groups_and_not_a_smooth_cloud():
    rng = np.random.default_rng(0); n = 2400; p = rng.integers(0, 90, n); g = np.array(["a", "b", "c"])[p % 3]; w = TS.group_weights(g); tab = DIP.null_table(); A = TS.halves(p, g, rng)
    two = segs(np.tile([0., 6.], n // 2), np.zeros(n), .5, rng); one = segs(rng.normal(0, 2, n), rng.normal(0, 1, n), .5, rng)
    assert sum(m["kept"] for m in Q.one_tree(two, w, p, g, A, tab, 0)[0].nodes) == 1 and not any(m["kept"] for m in Q.one_tree(one, w, p, g, A, tab, 0)[0].nodes)


def test_explained():
    lab = np.array([0, 0, 1, 1]); w = np.ones(4)
    assert np.isclose(Q.explained(lab, [1, 1, 3, 3], w), 1) and np.isclose(Q.explained(lab, [1, 3, 1, 3], w), 0) and np.isclose(Q.explained(lab, np.eye(2)[[0, 0, 1, 1]], w), 1)


def test_final_tree_is_the_same_as_the_original():
    rng = np.random.default_rng(1); n = 1500; p = rng.integers(0, 60, n); g = np.array(["a", "b", "c"])[p % 3]; w = TS.group_weights(g); tab = DIP.null_table(); Z = segs(np.tile([0., 5., 5.], n // 3), np.tile([0., 0., 5.], n // 3), .8, rng); S = []
    for h in range(5):
        A = TS.halves(p, g, rng)
        for d, m in enumerate((A, ~A)):
            t, memb = Q.one_tree(Z, w, p, g, m, tab, 2 * h + d); S.append(TS.splits_of(t, memb))
    lab, hold = Q.final_tree(S, n); assert np.array_equal(lab, TS.consensus(S, n)[0]) and hold == TS.holdup(S) and len(np.unique(lab)) == 3
