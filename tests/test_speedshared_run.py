import numpy as np
import pandas as pd

from p1 import speedshared_run as B


def test_holding():
    assert B.holding(np.array([50., 40., 5., 5.])) == 2 and B.holding(np.array([1., 1, 1, 1])) == 4


def test_burst():
    seg = pd.DataFrame({"start_speed": [0., 5, 0, 0], "end_speed": [5., 0, 5, 5]}); Z = np.zeros((4, 40)); Z[:, 20:] = [[4], [4], [4], [1]]; A = np.zeros((4, 40)); A[:, 20:] = 2
    assert B.burst(np.array([2., 2, 1, 2]), seg, Z, A).tolist() == [True, False, False, False]


def test_outside_counts_sides_with_ten_players():
    lab = np.zeros(40, int); side = np.repeat([0, 1], 20); bad = np.zeros(40, bool); bad[20:23] = True; w = np.full(40, 1 / 40)
    assert B.outside(lab, bad, w, side, np.arange(40), 1) == [1, 0, 1] and B.outside(lab, bad, w, side, np.r_[np.arange(20), np.repeat([50, 51], 10)], 1) == [1, 0, 0]


def test_table_shares_use_the_weights():
    seg = pd.DataFrame({"side": [0, 0, 1], "nfl": [1, 2, 1], "start": ["", "", "real"], "segment": [0, 1, 0], "frames": [5, 7, 9], "drill": ["", "", "D"]}); A = np.zeros((2, 40)); t = B.table(seg, np.array([0, 0, 0]), np.array([.1, .1, .6]), 2, np.array([True, False, True]), (np.array([0, 0]), *[np.zeros(2)] * 3, np.ones(2, bool)), A)
    assert np.isclose(t.from_games_pct[0], 25) and t.mostly_from[0] == "combine" and t.players[0] == 2 and t.game_segments[0] == 2 and t.top_drill[0] == "D" and np.isclose(t.bursts_from_combine_pct[0], 100 * 6 / 7) and t.slow_start_first_segments[0] == 1 and t.game_segments[1] == 0
