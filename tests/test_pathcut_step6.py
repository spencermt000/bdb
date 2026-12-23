"""Step 6 pieces on made-up paths and segments where the answer is known."""
import numpy as np
import pandas as pd
import pytest

from p1 import pathcut_step5 as S5, pathcut_step6 as S6


def test_a_rep_is_cut_like_a_game_path_and_a_straight_rep_is_not_cut():
    s = np.arange(0, 41) * .5; tr = {"x": s, "y": 0 * s, "k": np.arange(len(s))}; P, h, b = S6.w_cut((tr, .4387)); assert b.tolist() == [0, len(P) - 1]
    x = np.r_[s[:21], np.full(20, 10.0)]; y = np.r_[np.zeros(21), np.arange(1, 21) * .5]; P, h, b = S6.w_cut((dict(tr, x=x, y=y), .4387)); assert len(b) >= 3 and 10 < b[1] * h < 13      # cuts after the corner
    assert S6.w_cut((dict(tr, x=0 * s, y=0 * s), .4387)) is None


def test_start_still_and_moving_frames():
    x = np.r_[np.zeros(10), np.arange(1, 21) * .5]; tr = {"x": x, "y": 0 * x, "k": np.arange(30)}; f = S6.w_facts((tr, np.array([0.0]), np.array([9.5]))); assert f[0, 3] == 1 and 8 <= f[0, 1] <= 10 and 17 <= f[0, 0] <= 21
    x = np.arange(30) * .5; assert S6.w_facts((dict(tr, x=x), np.array([0.0]), np.array([9.5])))[0, 3] == 0


def shape(a):
    t = np.linspace(0, 1, S6.N_PT); return np.r_[t, a * t * (1 - t)]


def test_halves_leave_out_types_the_player_helped_make():
    X = np.array([shape(0), shape(0)]); good, bad = np.array([shape(0)]), np.array([shape(2)]); r = S6.fit_halves(X, np.array([1, 9]), [(good, np.array([1, 2]), np.array([3])), (bad, np.array([3]), np.array([20]))])
    assert r["sets"].tolist() == [1, 2] and r["in"].tolist() == [0, .5] and r["tiny5"].tolist() == [0, .5]


def test_best_turn_is_never_worse_and_mirrors_count_as_the_same():
    X = np.random.default_rng(0).normal(size=(50, 2 * S6.N_PT)) / 20; t, g, tb, gb = S6.fit_types(X, X[:7]); assert (gb <= g + 1e-9).all() and t[:7].tolist() == list(range(7)) and np.allclose(g[:7], 0, atol=1e-6)
    m = X[:1].copy(); m[:, S6.N_PT:] *= -1; assert S6.fit_types(m, X[:7])[1][0] < 1e-6


def frame(yd, g, bend=0.0):
    return pd.DataFrame({"yd": np.asarray(yd, float), "g": g, "bend": bend})


def test_match_and_matched_by_hand():
    a = frame([10, 2, 50], ["A", "B", "A"]); b = frame([10.4, 9.6, 10.6, 2.0, 10], ["A", "A", "A", "B", "B"], [0, .2, 0, 0, 0]); W = S6.match(a, b); assert W.toarray().tolist() == [[1, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0] * 5] and S6.match(a, b, True).toarray()[0].tolist() == [1, 0, 0, 0, 0]
    cnt = np.array([[1, 1], [2, 0]]); E = S6.matched(W, {"v": np.array([1.0, 0, 9, 5, 9])}, np.array([0, 1, 0, 0, 0]), cnt)["v"]; assert E[0].tolist() == [.5, 1] and E[1].tolist() == [5, 5] and np.isnan(E[2]).all()
    x, y, d, k = S6.against(np.array([1.0, 4, 7]), E, np.array([0, 1, 1]), cnt); assert (x, y, k) == (2.5, 2.75, 2) and np.allclose(d, [-.25, 0])
    assert S6.mean_ci(np.array([1.0, 3, 5]), np.array([0, 0, 1]), cnt).tolist() == [3, 2]


def test_pair_scores_by_hand():
    D = np.array([[0, .1, .3], [.1, 0, .2], [.3, .2, 0]]); typ = np.array([0, 1, 2, 0, 1, 1]); yd = np.array([5, 5, 5, 5, 9, 5.0]); off = np.array([0, 2, 5, 6, 6]); S = S6.pair_scores(off, typ, yd, D, np.array([0, 1, 1, 2]), 0.0)   # reps: [0 1], [2 0 1], [1], []
    assert S[0, 1, 0] == 0 and np.isclose(S[0, 1, 1], 100 * (.3 + .1) / 2) and np.isclose(S[0, 1, 2], 80) and np.isclose(S[0, 1, 3], 100 * .2 / 5)       # an extra first segment shifts the order, not the closest match
    assert np.isnan(S[1, 2]).all() and np.isnan(S[0, 3]).all() and np.array_equal(S, S.transpose(1, 0, 2), equal_nan=True)
    Q = S6.pair_scores(off, typ, yd, D, np.array([0, 1, 1, 2]), 1.1); assert np.isclose(Q[0, 1, 3], 100 * (0 + .1 + .2 + 0) / 4)        # the 9-yd one has no partner and is skipped


def test_pair_mean_counts_pairs_once_and_follows_the_weights():
    S = np.array([[np.nan, 1, 5], [1, np.nan, 3], [5, 3, np.nan]]); i = np.arange(3); m, n = S6.pair_mean(S, i, i, np.array([[1.0, 1, 1], [2, 1, 0]])); assert n == 3 and m.tolist() == [3, 1]


def test_same_drill_beats_other_drills_only_when_drills_differ():
    rng = np.random.default_rng(1); D = 1 - np.eye(6); pl = np.arange(80); off = np.arange(81) * 2; d = np.repeat([0, 1], 40); w = np.ones((1, 80)); yd = np.full(160, 5.0); f = lambda t: [S6.pair_mean(S6.pair_scores(off, t, yd, D, pl, 0.0)[..., 0], a, b, w)[0][0] for a, b in ((d == 0, d == 0), (d == 0, d == 1))]
    f2 = lambda t: [S6.pair_mean(S6.pair_scores(off, t, yd, D, pl, 0.0)[..., 0], np.flatnonzero(a), np.flatnonzero(b), w)[0][0] for a, b in ((d == 0, d == 0), (d == 0, d == 1))]
    a, b = f2(np.repeat(d, 2) * 3 + rng.integers(0, 3, 160)); assert a > 25 and b == 0; a, b = f2(rng.integers(0, 6, 160)); assert abs(a - b) < 5
