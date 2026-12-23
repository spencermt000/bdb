"""Step 5 measurements on made-up shapes and paths."""
import numpy as np
import pytest

from p1 import pathcut as C, pathcut_step3 as S3, pathcut_step5 as S5

U = np.linspace(0, 1, 20)


def shapes(n, seed=0):
    r = np.random.default_rng(seed); return np.c_[np.outer(r.uniform(.6, 1, n), U), np.outer(r.normal(0, .2, n), np.sin(np.pi * U)) + np.outer(r.normal(0, .1, n), np.sin(2 * np.pi * U))]


def turn(X, deg, flip=False):
    a = np.radians(deg); x, y = X[..., :20], X[..., 20:] * (-1 if flip else 1); return np.concatenate([np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y], -1)


def test_current_gap_is_step_3s_and_best_turn_is_never_larger():
    A, B = shapes(30), shapes(20, 1); g, b = S5.gaps(A, B), S5.gaps(A, B, True); assert np.allclose(g, S3.gap(A[:, None], B[None])) and (b <= g + 1e-9).all() and np.allclose(b, S5.gaps(B, A, True).T)
    brute = min(S3.gap(turn(A[3], d), B[4]) for d in np.arange(0, 360, .1)); assert b[3, 4] == pytest.approx(brute, abs=1e-5)


@pytest.mark.parametrize("flip", [False, True])
def test_best_turn_finds_the_same_shape_turned(flip):
    A = shapes(5); assert np.abs(np.diag(S5.gaps(A, turn(A, 77, flip), True))).max() < 1e-6 and np.diag(S5.gaps(A, turn(A, 77, flip))).min() > .1


def test_the_turning_rule_can_split_two_almost_equal_segments():
    def hook(end):                                                  # out 1 yd and back to `end` yd from the start, a little to the side
        P = np.r_[np.c_[np.linspace(0, .8, 40), np.zeros(40)], np.c_[np.linspace(.8, 0, 40)[1:] * 0 + .8 - np.linspace(0, .4, 39), np.linspace(0, end, 39)]]; Q, h = C.even_points(*P.T); z = np.zeros(1, int); return S3.shapes(Q, z, z, z, np.array([len(Q) - 1]), 20, .5)[0] / ((len(Q) - 1) * h)
    a, b = hook(.29), hook(.31); assert S5.gaps(a, b)[0, 0] > 3 * S5.gaps(a, b, True)[0, 0]


def test_matches_and_compare():
    yd = np.array([1.0, 2.0, 1.04, 1.2, 1.02, 2.05]); bend = np.array([.5, .2, .52, .5, .1, .5]); t, b = np.array([0, 1]), np.array([2, 3, 4, 5]); L, LB = S5.matches(yd, bend, t, b, False), S5.matches(yd, bend, t, b, True)
    assert L.tolist() == [[1, 0, 1, 0], [0, 0, 0, 1]] and LB.tolist() == [[1, 0, 0, 0], [0, 0, 0, 0]]
    v = np.array([10., 20, 4, 99, 6, 8]); one = np.ones((1, 6), int); a, m, d = S5.compare(v, t, b, L, np.arange(6), one); assert (a, m, d[0]) == (15, 6.5, 8.5); a, m, _ = S5.compare(v, t, b, LB, np.arange(6), one); assert (a, m) == (10, 4)


def test_thirds_see_a_shape_that_changes_with_length_and_only_that():
    r = np.random.default_rng(0); yd = r.uniform(1, 10, 300); X = np.c_[np.outer(np.ones(300), U), np.outer(yd / 50, np.sin(np.pi * U))]; a, m, q = S5.thirds(X, yd, r); assert a > 3 * q
    a, m, q = S5.thirds(X, r.permutation(yd), r); assert a < 2 * q


def test_pairs_come_from_different_players():
    r = np.random.default_rng(0); p = r.integers(0, 5, 100); a, b = S5.two_players(np.arange(50), np.arange(50, 100), p, 80, r); assert len(a) == 80 and (p[a] != p[b]).all() and a.max() < 50 <= b.min()


def test_one_play_standing_still_raw_distance_and_step_4s_noise():
    from p1 import cutnoise
    from p1.common import load_config
    nm = cutnoise.noise_model(load_config()); S5._init(nm); go = np.arange(30) * .3; x = np.r_[np.zeros(15), go, np.full(12, go[-1]), go[-1] + go[1:]]; y = .02 * x ** 2; k = np.arange(len(x)) - 5; tr = {"id": 7, "x": x, "y": y, "k": k}
    s = C.frame_yards(tr)[1]; end = s[-1]; stop = s[np.searchsorted(k, 45)]; y0, y1 = np.array([1.0, stop - 1, stop + .6]), np.array([stop - .6, stop + 1, end])
    N, near, top, mid = S5.w_play((tr, y0, y1, 3)); assert near.tolist() == [False, True, False] and (top < .15).all() and (mid <= top).all() and N.shape == (3, 3, 40)
    old = S3.w_noise((tr, y0, y1, np.nan))[0]; assert np.allclose(N[0], old[:, :-1] / old[:, -1:]) and not np.allclose(N[1], N[0])
    j = x.copy(); j[30] += 1.0; assert S5.w_play((dict(tr, x=j), y0, y1, 1))[2][0] > .3
