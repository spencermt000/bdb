import numpy as np
import pandas as pd

from p1 import speedcombine_checks as K


def test_constant():
    x = np.r_[np.arange(7) * .5, 3.2, 4.0]; y = np.zeros(9)
    assert K.constant(x, y) == [(0, 6, .5)] and K.constant(x[:5], y[:5]) == [] and K.constant(np.ones(8), np.ones(8)) == [(0, 7, 0.0)]
    assert K.constant(x, np.arange(9) ** 2.) == []


def test_two_ways_of_rounding():
    x, y = np.arange(200) * .91 + .3, np.zeros(200); a, b = K.by_position(x, y, 1)[0], K.by_step(x, y)[0]
    assert np.abs((a - x) - (a - x).mean()).max() < 1 / 30 and np.abs(np.diff(b) - np.diff(b)[0]).max() < 1e-9
    assert len(K.constant(b, y)) == 1 and abs((b[-1] - b[0]) - (x[-1] - x[0])) > .5


def test_cells():
    n = 40; r = pd.DataFrame({"drill": "a", "pos_group": "WR", "years": ["2023-24"] * 20 + ["2025"] * 20, "nfl_id": range(n), "v": [1.] * 20 + [3.] * 20}); names, d = K.cells(r, ["v"])
    assert len(names) == 1 and d["v"][:5] == (1, 3, 2, 2, 2)
