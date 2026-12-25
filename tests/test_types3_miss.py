"""v3.0 analyses 2: small examples worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from p1 import types3_miss as X, types3_make as K


def test_find():
    v = np.array([0, 40, 50, 45, 0, 35, 0, 0, 0, 20, 31, 31, 0.]); p = np.r_[np.zeros(6), np.ones(7)].astype(int); ok = np.ones(13, bool)
    assert X.find(v, p, ok, 30).tolist() == [2, 10]                 # 35 is 3 frames after 50. Of two equal ones the first
    ok[2] = False; assert X.find(v, p, ok, 30).tolist() == [3, 10]; v[5] = 46; assert X.find(v, p, ok, 30).tolist() == [5, 10]


def test_fixed_windows():
    first = np.r_[np.arange(9), np.arange(6)]; play = np.r_[np.zeros(9), np.ones(6)].astype(int); C, s = X.fixed_of(np.array([0, 5, 7, 8, 14]), first, play)
    assert C.tolist() == [[0, -1], [4, 8], [4, 8], [8, -1], [13, -1]] and s.tolist() == [[4, 0], [3, 1], [1, 3], [4, 0], [3, 0]]


def test_left_only_counts_the_same_way():
    v = np.array([30., 0, 60, 0, 50]); way = np.array([1, 0, 1, 0, -1]); i = np.array([2]); C, s = X.fixed_of(i, np.arange(5), np.zeros(5, int)); z, b = X.left(i, C, s, v, way); assert z.tolist() == [[.5, 0]] and b.tolist() == [0]
    way[0] = -1; z, b = X.left(i, C, s, v, way); assert z.tolist() == [[0, 0]] and b.tolist() == [0]


def test_lost_and_close():
    near = X.close_types(np.array([[0., 0, 0, 0], [.4, .4, .4, .4], [2, 2, 2, 2]]), .5); assert near[1, 2] and not near[1, 3] and not near[0, 1] and near[0, 0]
    t = np.array([2, 1, 3, 0, 1]); i = np.array([1, 2, 4]); C = np.array([[0, 2], [3, 4], [4, -1]]); assert X.lost(t, i, C, np.array([0, 0, 0]), near).tolist() == [[True, False, True, False], [True, True, True, True], [False] * 4]


def test_score():
    W = pd.DataFrame({"data": ["games"] * 4 + ["combine"] * 2, "player": [1, 1, 2, 3, 1, 3], "position": ["WR", "WR", "WR", "OL", "WR", "OL"]}); z = X.Score(W, 50)(np.array([[0], [100], [100], [0], [100], [0.]]), np.arange(6)); assert z["games"][0, 0] == pytest.approx(37.5) and z["combine"][0, 0] == 50 and z["both"][0, 0] == pytest.approx(43.75)


def test_track():
    k, x, y = X.track("sharp turn", 90, 5); assert k[0] == -5 and np.hypot(np.diff(x), np.diff(y)) == pytest.approx(.5, abs=.02) and np.diff(x)[:20] == pytest.approx(0) and np.diff(y)[-10:] == pytest.approx(0, abs=1e-9)
    k, x, y = X.track("hard brake", 2., 5); assert np.diff(y)[[0, -1]] == pytest.approx([.5, .3])
