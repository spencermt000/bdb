"""The middle limit pair and where segments go."""
import numpy as np

from p1 import speedtypes as Q, speedtypes_mid as M


def test_middle_pair():
    assert M.LIMITS == (1.0, 1.25, 1.5) and np.allclose([a / b for a, b in M.PAIRS], 10) and Q.LIMITS == (1.0, 1.5)
    assert Q.fits(np.array([1.2, 1.2, 1.3]), np.array([1.25, 1.3, 0]), M.LIMITS[M.MID]).tolist() == [True, False, False]


def test_flow_by_hand():
    f = M.flow(np.array([0, 0, 0, 0, 1]), np.array([2, 2, 1, 1, 1]), np.array([1., 1, 1, 3, 4]))
    assert f[["a", "b", "n"]].values.tolist() == [[0, 1, 2], [0, 2, 2], [1, 1, 1]]
    assert np.allclose(f.share, [200 / 3, 100 / 3, 100]) and np.allclose(f.share_of_b, [50, 100, 50])


def test_middle_groups_come_from_splitting_the_wide_groups():
    rng = np.random.default_rng(0); n = 1200; u = np.linspace(0, 1, 20); Z = np.c_[np.outer(rng.uniform(-10, 10, n), np.ones(20)), np.outer(rng.uniform(-8, 8, n), np.sin(np.pi * u))]; S = Q.Slicer(Z, np.ones(n)); a, b, c = (S.grow(l) for l in M.LIMITS)
    assert len(a) > len(b) > len(c) and all(any(x.startswith(y) for y in c) for x in b) and all(any(x.startswith(y) for y in b) for x in a)
