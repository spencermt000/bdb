import numpy as np
import pandas as pd

from p1 import speedcombine_grid as G


def test_grid():
    x, y = np.linspace(0, 5, 40), np.zeros(40); a, b = G.on_grid(x, y, 1)
    assert np.allclose(a * 30, np.round(a * 30)) and np.abs((a - x) - (a - x).mean()).max() <= 1 / 30 and np.ptp(b) == 0


def test_added_moved_removed():
    a, h = np.array([10, 20, 30]), np.array([True, False, True]); f = lambda b, hb: G.compare(a, np.array(b, int), h, np.array(hb, bool))
    assert f([10, 21, 30], [1, 0, 1]) == (0, 0, 0)
    assert f([10, 24, 30], [1, 0, 1]) == (1, 1, 1)               # moved by 4
    assert f([10, 20, 30, 40, 50], [1, 0, 1, 0, 1]) == (2, 0, 0)  # two truly new
    assert f([10, 24, 30], [1, 1, 1]) == (1, 1, 0)               # another kind of turn is not the same cut
    assert G.compare(np.zeros(0, int), np.array([5]), np.zeros(0, bool), np.array([True])) == (1, 0, 0)


def test_high_and_years():
    s = np.r_[np.linspace(0, 3, 10), np.linspace(2.8, 1, 9), np.linspace(1.2, 2, 5)]; assert G.high(s, np.array([9, 18])).tolist() == [True, False]
    r = pd.DataFrame({"drill": "a", "pos_group": "WR", "years": ["2023-24"] * 10 + ["2025"] * 10, "cuts": [1] * 10 + [2] * 10, "nfl_id": range(20)}); t, d, _ = G.by_year(r); assert len(t) == 1 and d == 1
