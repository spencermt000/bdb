from types import SimpleNamespace as N

import numpy as np
import pandas as pd

from p1 import speedplain as B


def test_over():
    assert B.over(13, 1.0) == "speed by 0.5%" and B.over(5, 1.5) == "acceleration by 0.25 yd/s²" and B.over(13, 1.5) == "speed by 0.5%, acceleration by 0.25 yd/s²" and B.over(12.5, 1.25) == "none"


def test_afterward():
    x = lambda **k: N(**{"used": False, "g": "WR", "left_out": False, "kind": "last", **k}); assert [B.afterward(q) for q in (x(used=True), x(g="LB"), x(left_out=True, kind="finished"), x(), x(kind="no cuts"))] == ["", "LB", "slow start, left out", "last segment", "no cuts"]


def test_shuttle_picks_are_different_players():
    t = B.shuttle_picks(pd.DataFrame({"nfl": np.repeat(np.arange(20), 2)})); assert len(t) == 12 and t.nfl.is_unique


def test_end_share():
    z = np.zeros((2, 40)); z[0, 39] = 2; z[1, 20:] = 1; assert np.allclose(B.end_share(z, np.zeros((2, 40))), [1, .25])
