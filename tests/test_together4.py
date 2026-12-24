import numpy as np

from p1 import together4 as G


def test_at_frames():
    t, last, far = G.at_frames([2, 6, 10], [7, 9], 11); assert t.tolist() == [0, 0, 7, 7, 7, 7, 9, 9, 9, 9, 9] and last.tolist() == [False] * 6 + [True] * 5 and far[4] == .5 and far[10] == 1
    assert G.at_frames([], [], 3)[0].tolist() == [0, 0, 0]


def test_border_owns_four_frames():
    assert G.border_of([2, 5, 6, 9, 10]).tolist() == [1, 1, 2, 2, 3]


def test_lookup():
    """Source 1 always goes with target 2: nearly sure. A source never seen gives the overall shares."""
    s, t = np.r_[np.ones(5000, int), np.zeros(5000, int)], np.r_[np.full(5000, 2), np.arange(5000) % 2]; p, m = G.lookup(s, t, np.ones(10000), np.array([1, 0, 3]), 3, 4); assert p[0, 2] > .99 and abs(p[1, 0] - .5) < .01 and np.allclose(p[2], m) and np.allclose(p.sum(1), 1)


def test_players_and_positions_count_equally():
    v = np.array([1., 1, 1, 0, 0]); pl = np.array([0, 0, 0, 1, 2]); A = G.per_player(v, pl, 4); assert A[:3, 0].tolist() == [1, 0, 0] and np.isnan(A[3, 0])
    D = G.redraws(np.array([0, 0, 1, 1]), 50, 1); assert np.isclose(G.over_positions(A, np.array([0, 0, 1, 1]), D)[0, 0], .25) and (D[:, :2].sum(1) == 2).all()


def test_during():
    assert G.during(4, 12, 5).tolist() == [1, 2] and G.during(5, 6, 5).tolist() == [1] and G.during(6, 10, 5).tolist() == [1, 2] and G.during(19, 21, 5).tolist() == []


def test_beats():
    slow, fast, turn = (np.isin(np.arange(4), k) for k in (1, 2, 3))                 # 1 slows, 2 speeds up, 3 turns
    assert G.beats(np.array([0, 1, 3, 2]), slow, fast, turn).tolist() == [False, False, True, False]
    assert G.beats(np.array([1, 0, 3, 0, 2]), slow, fast, turn)[2] and not G.beats(np.array([1, 0, 0, 3, 2]), slow, fast, turn).any()
    assert not G.beats(np.array([2, 3, 1]), slow, fast, turn).any() and G.beats(np.array([3]), slow, fast, turn).tolist() == [False]
    assert G.events([0, 1, 1, 0, 1]).tolist() == [[1, 2], [4, 4]]


def test_holding():
    assert G.holding([5, 3, 1, 1]) == 1 and G.holding([4, 3, 3]) == 2
