"""Phase 2, C8, C9, D11 and D13, on cases worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from p1 import pathcut as C, phase2_agree as A, together as G

ST = C.Settings()


def walk(*pts, step=.5):
    """Constant speed along straight lines -> k, x, y at 10 frames per second."""
    p = np.array(pts, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; s = np.arange(0, d[-1] + 1e-9, step); return np.arange(len(s)), np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])


def layer(*pts, step=.5):
    return G.path_layer(*walk(*pts, step=step), G.settled()[0])


@pytest.mark.parametrize("corner, end", [((0, 8), (6, 8)), ((0, 10), (0, 3)), ((0, 9), (6, 15))])      # right angle, out and back, 45 degrees
def test_a_late_cut_goes_back_to_the_corner(corner, end):
    L = layer((0, 0), corner, end); f, y = A.corners(L); assert len(f) >= 1 and L["at"][1] >= y[0]                      # C yards never cuts before the corner
    assert abs(y[0] - corner[1]) <= .35 and abs(f[0] - corner[1] / .5) <= 1 and f[0] <= L["frame"][1]


def test_two_corners_keep_their_order_and_a_straight_line_has_none():
    L = layer((0, 0), (0, 8), (8, 8), (8, 16)); f, y = A.corners(L); assert len(f) == 2 and np.all(np.abs(y - [8, 16]) <= .5) and f[0] < f[1]
    f, y = A.corners(layer((0, 0), (0, 20))); assert len(f) == len(y) == 0


def test_corner_with_a_stop_on_the_way():
    k, x, y = walk((0, 0), (0, 8), (6, 8)); x, y = (np.r_[z[:9], np.repeat(z[8], 10), z[9:]] for z in (x, y)); L = G.path_layer(np.arange(len(x)), x, y, G.settled()[0]); f, at = A.corners(L); assert abs(at[0] - 8) <= .35 and abs(f[0] - 26) <= 1


def test_moments_and_agreement():
    c = (np.array([10, 30]), np.array([11, 40]), np.array([12, 41])); m = A.moments(c, 1); assert m.tolist() == [[10.5, 3], [12, 4], [30, 1], [40.5, 6]]
    m = A.moments(c, 2); assert m[0].tolist() == [11, 7] and A.agreed(c, 60, 2).tolist() == [11, 41] and A.agreed(c, 60, 2, 3).tolist() == [11] and A.agreed(c, 60, 1).tolist() == [11, 41]
    for w in (1, 2): assert np.array_equal(np.bincount(m[:, 1].astype(int), minlength=8) if w == 2 else np.bincount(A.moments(c, 1)[:, 1].astype(int), minlength=8), G.tally(c, w))
    assert A.moments((np.array([5, 6]), np.array([], int), np.array([], int)), 2).tolist() == [[5.5, 1]]                    # one layer twice isn't agreement


def test_slid_keeps_the_layers_apart():
    c = tuple(np.array([20]) for _ in range(3)); s = A.slid(c, 0, 60, 2, 1, 400); assert s[0] == 0 and s[2] == 3                 # a quarter of 58 frames is far more than 2
    c = (np.arange(3, 58, 6),) * 3; assert 0 < A.slid(c, 0, 60, 2, 1, 200)[0] <= 15      # 30 cuts make at most 15 pairs


def test_pieces_inside_a_move():
    f, l = np.array([0, 10, 30]), np.array([10, 30, 50]); assert A.inside(0, 12, f, l).tolist() == [0] and A.inside(12, 50, f, l).tolist() == [1, 2] and A.inside(15, 19, f, l).tolist() == [1]


def test_averages_count_players_and_positions_equally():
    T = pd.DataFrame({"player": [1, 1, 1, 2, 3], "position": ["A", "A", "A", "A", "B"], "v": [0, 0, 3, 5, 10.]}); r = A.averages(T, ["v"], 50); assert r["all"][0, 0] == pytest.approx(((1 + 5) / 2 + 10) / 2) and r["A"][0, 0] == pytest.approx(3) and r["B"][:, 0].tolist() == [10.] * 51


# ---------------------------------------------------------------- C8
def test_halves_are_even_and_keep_games_whole():
    from p1 import phase2_inside as I
    who, game = np.repeat([0, 1], [40, 30]), np.r_[np.repeat(np.arange(8), 5), np.repeat(np.arange(6), 5)]; h = I.deal(who, game, np.random.default_rng(1))
    for p, k in ((0, 4), (1, 3)):
        g = [set(h[(who == p) & (game == j)]) for j in np.unique(game[who == p])]; assert all(len(x) == 1 for x in g) and sum(x == {1} for x in g) == k


@pytest.mark.parametrize("between, day", [(1., 0.), (0., 0.), (.5, 1.)])
def test_between_player_share_finds_the_made_up_one(between, day):
    from p1 import phase2_inside as I
    r = np.random.default_rng(3); n, g, m = 400, 8, 6; who, unit = np.repeat(np.arange(n), g * m), np.tile(np.repeat(np.arange(g), m), n); v = np.sqrt(between) * r.normal(size=n)[who] + np.sqrt(day) * r.normal(size=n * g)[who * g + unit] + r.normal(size=len(who)); s = I.shares(v[:, None], who, unit, np.ones((1, n)), r)[0, 0]
    assert s == pytest.approx(between / (between + day * g / (g - 1 / m) * 1 + 1), abs=.05)                       # what only one game has in common isn't the player


def test_minus_group():
    from p1 import phase2_inside as I
    v = I.minus_group(np.array([[1.], [3.], [10.]]), np.array([1, 2, 3]), np.array(["a", "a", "b"]), 2); assert v[:2, 0].tolist() == [-1, 1] and np.isnan(v[2, 0])


def test_top_types_and_shuffled_inside_the_play():
    from p1 import phase2_inside as I
    b = I.by_play(np.array([1, 1, 2, 0]), np.array([0, 0, 0, 1]), 2, 3); assert b[0].tolist() == pytest.approx([0, 2 / 3, 1 / 3]) and b[1].tolist() == [1, 0, 0]
    r = np.tile([.1, .6, .3], (3, 1)); o = I.top5(("games", "x", "path", 1), "speed", "WR", r, np.full((3, 3), 1 / 3), 20, 50); assert [z["other type"] for z in o] == [1, 2, 0] and o[0]["minus, low"] == pytest.approx(100 * (.6 - 1 / 3))


# ---------------------------------------------------------------- D11
def test_shuffles_stay_in_the_play_and_in_their_group():
    from p1 import phase2_follow as W
    start = np.array([0, 5, 9]); g = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1]); seen = set()
    for s in range(300):
        o = W.shuffled(start, g, 0, s); assert sorted(o[:5]) == list(range(5)) and np.array_equal(g[o], g); seen.add(tuple(o[:5]))
    assert len(seen) == 12                                                                # 3! rising x 2! falling
    z = np.zeros(9, int); assert all(W.shuffled(start, z, 1, s)[0] == 0 and W.shuffled(start, z, 1, s)[5] == 5 for s in range(20)) and len({W.shuffled(start, z, 0, s)[0] for s in range(50)}) == 5


def test_pairs_and_borders():
    from p1 import phase2_follow as W
    start = np.array([0, 3, 5]); assert W.pairs(np.arange(5), start).tolist() == [0, 1, 3]; assert W.borders(start, np.array([4, 6, 5, 9, 9]), np.array([0, 2])).tolist() == [4, 10, 15, 11, 20] and W.moment(np.array([9, 10, 19, 20])).tolist() == [0, 1, 1, 2]


def test_a_built_in_order_is_found():
    from p1 import phase2_follow as W
    n = 240; t = np.tile([1, 2, 3], n); start = np.arange(0, 3 * n + 1, 3); who = np.repeat(np.arange(24), 30); O, S, g = W.job((("games", "path", "WR", "finished"), t, start, np.zeros(3 * n, np.int64), np.full(3 * n, 8), np.zeros(n, np.int64), who, np.abs(np.subtract.outer(np.arange(4.), np.arange(4.))), 4))
    o = [z for z in O if z["moment"] == "all" and z["more or less"] == "more"]; assert {(z["from"], z["to"]) for z in o} == {(1, 2), (2, 3)} and all(z["ratio"] == pytest.approx(3, abs=.25) for z in o)     # each neighbor pair: 1 in 3 orders... of 6, 2 have it
    assert S[0]["pairs in all"] == 480 and S[0]["would pass by luck"] < 1 and g[1][:, 0].tolist() == [1.] * 24


def test_count_splits_the_agreement_by_layers():
    f, l = np.array([5, 6, 20, 21, 40, 41, 42, 60]), np.array([0, 1, 1, 2, 0, 1, 2, 2]); assert A.count(f, l, 2).tolist() == [3, 1, 4, 1, 0, 1]      # 2 of 3, all 3, moments, path + speed, path + angle, speed + angle
