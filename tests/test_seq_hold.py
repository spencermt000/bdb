"""Trial sequences, M1: half-views, by hand."""
import numpy as np
import pandas as pd

from p1 import seq_hold as H, seq_setup as Q, types3_runs as X, v3final as V
from p1.feat3_setup import COL


def test_half_views():
    t = np.array([1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 1, 1, 1, 1, 1]); turn = np.array([0, 5, 25, 60.])[t]; A = pd.DataFrame({COL["20"]: turn, V.SIDE: "left"}); off = np.array([0, 15]); R = Q.Reading("angle sliding", t, off, 1); S = X.Sums(np.array([1]), np.array(["WR"]), np.array([True]))
    h, alone, size, G = H.half_views("angle sliding", R, S, np.diff(off), A); assert h.tolist() == [False, True, False, False] and alone.tolist() == [False, False, True, False] and size.tolist() == [0, 5, 25, 60] and np.flatnonzero(G[2]).tolist() == [3]
    A[V.SIDE] = np.where(t == 3, "right", "left"); assert not H.half_views("angle sliding", R, S, np.diff(off), A)[0].any()      # the other way doesn't count
