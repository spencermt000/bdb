"""v3.0 analyses 4: small examples worked out by hand."""
import numpy as np
import pytest

from p1 import types3_what as X


def test_stronger():
    G = X.stronger([0, 2, 3, 12, 20], 0); assert G[1].tolist() == [False, False, True, True, True] and G[3].tolist() == [False, False, False, False, True] and not G[0].any() and not G[:, 0].any()
    assert X.stronger([0, 2, 3, 12, 20], 10)[1].tolist() == [False, False, False, True, True] and not X.stronger([0, 0, 0], 0).any()


T = np.array([1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1]); OFF = np.array([0, 8, 12]); G = X.stronger([0, 2, 30], 10)


def test_near_windows():
    w = np.ones(12, int); assert X.near_windows(T, w, OFF, G).tolist() == [False] * 3 + [True] * 3 + [False] * 6            # up to 3 frames before, never in another play
    w[6:8] = -1; assert not X.near_windows(T, w, OFF, G).any()                                                            # the other way doesn't count


def test_near_runs():
    a, n, ty, p = np.array([0, 6, 8]), np.array([6, 2, 4]), np.array([1, 2, 1]), np.array([0, 0, 1]); w = np.ones(12, int); f = lambda: X.near_runs(a, n, ty, p, T, w, OFF, G).tolist(); assert f() == [True, False, False]; w[:6] = -1; assert f() == [False] * 3


def test_luck():
    w = np.ones(12, int); f = lambda: X.near_luck(T, w, OFF, np.array([[1], [0]]), np.array([1, 1]), G, 1); v = f(); assert v[:4].tolist() == [0] * 4 and np.isnan(v[4:8]).all() and v[8:].tolist() == [0, 0, 0, 1]      # play 2's window 3 sees play 1's frame 6
    w[6:8] = -1; assert np.nansum(f()) == 0                                                                                # the other way doesn't count for luck either


def test_follow():
    A, B = X.follow(np.array([1, 2, 1, 2, 3]), np.array([0, 3, 5]), 4, 400, 0); assert A[1, 2] == 1 and A[2, 1] == 1 and A[2, 3] == 1 and A.sum() == 3
    assert B[1, 1] == 0 and B[2, 3] == pytest.approx(.5, abs=.1) and B[1, 2] == pytest.approx(2 / 3, abs=.1)      # 1, 1, 2 in random order: 1 then 2 in two of three


def test_positions():
    rng = np.random.default_rng(0); pos = np.repeat(X.POS, 10); v = np.where(pos == "WR", .6, .1)[:, None] + rng.random((60, 1)) * .01; r, s, m = X.positions_apart(v, np.arange(60), pos, rng); assert s[0, 0] and r[0, 0] == pytest.approx(.605 / (1.1 / 6 + .005), abs=.05) and m.shape == (6, 1)


def test_map(): P, e, c = X.on_a_map(np.array([[0, 3, 4.], [3, 0, 5], [4, 5, 0]])); assert e < 1e-2 and c > .99
