import numpy as np

from p1 import speedfull as W, speedshared as B, speedtypes as Q


def rows(n, at, seed, spread=.02):
    return at + np.random.default_rng(seed).normal(0, spread, (n, 40))


def test_weights():
    g = np.array(["WR"] * 3 + ["DB"] + ["WR"] + ["DL"] * 4); side = np.array([0] * 4 + [1] * 5); w = B.weights(g, side)
    assert np.isclose(w[:4].sum(), .5) and np.isclose(w[4:].sum(), .5) and np.isclose(w[:3].sum(), w[3]) and np.isclose(w[4], w[5:].sum()) and np.isclose(B.weights(g[:4], side[:4]).sum(), 1)


def group(players):
    """Games: 200 segments that all fit. Combine: 40 equal ones, of which 3 (7.5%) are far off."""
    Z = np.r_[rows(200, 0, 0), rows(37, 0, 1), rows(3, 4, 2)]; side = np.r_[np.zeros(200, int), np.ones(40, int)]; pl = np.r_[np.arange(200) % 50, 100 + np.arange(40) % players]; return Z, np.array(["WR"] * 240), side, pl


def test_a_side_counts_with_ten_players():
    Z, g, side, pl = group(12); w = B.weights(g, side); S = B.Shared(Z, w, side, pl); a, b, c = S.shares("r", W.LIMIT)
    assert a < .05 and b == 0 and np.isclose(c, 3 / 40) and S._key("r", W.LIMIT)[0] == 0 and len(S.grow(W.LIMIT)) == 2 and len(Q.Slicer(Z, w).grow(W.LIMIT)) == 1


def test_a_small_side_does_not():
    Z, g, side, pl = group(9); S = B.Shared(Z, B.weights(g, side), side, pl); assert np.isnan(S.shares("r", W.LIMIT)[2]) and len(S.grow(W.LIMIT)) == 1


def test_a_small_side_still_counts_in_the_whole():
    Z = np.r_[rows(200, 0, 0), rows(20, 0, 1), rows(5, 4, 2)]; side = np.r_[np.zeros(200, int), np.ones(25, int)]; pl = np.r_[np.arange(200) % 50, 100 + np.arange(25) % 5]; S = B.Shared(Z, B.weights(np.array(["WR"] * 225), side), side, pl); a, b, c = S.shares("r", W.LIMIT)
    assert np.isclose(a, .1) and b == 0 and np.isnan(c) and len(S.grow(W.LIMIT)) == 2


def test_games_only_is_the_old_rule():
    rng = np.random.default_rng(3); Z = rng.normal(0, 1, (400, 40)).cumsum(1) / 4; g = np.array(["WR", "DB"])[rng.integers(0, 2, 400)]; side = np.zeros(400, int); pl = rng.integers(0, 40, 400)
    assert np.array_equal(B.make("shared", Z, g, side, pl, 1), B.make("plain rule", Z, g, side, pl, 1)) and np.array_equal(B.make("the 121", Z, g, side, pl, 1), B.make("plain rule", Z, g, side, pl, 1))


def test_halves_keep_a_player_together():
    import pandas as pd
    seg = pd.DataFrame({"nfl": np.r_[np.arange(40), np.arange(20, 60)], "side": np.repeat([0, 1], 40), "g": "WR"}); h = B.halves(seg); assert len(h) == 5 and all(len(np.unique(x)) == len(x) == 30 for x in h)
