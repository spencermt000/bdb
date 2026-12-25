"""v3.0 features, the final set: small examples worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from p1 import feat3_final as X, feat3_setup as S3


def test_the_lists():
    assert X.LAYERS == {"speed": ("1", "7", "9", "36"), "angle": ("20", "34", "36", "53")} and len(X.FINAL) == 7 and len(set(X.FINAL)) == 7 and {len(X.OLD[k]) for k in X.OLD} == {5, 9}


def test_side(): assert X.side(np.array([3., -.1, 0])).tolist() == ["right", "left", "none"]


def scale(): return {k: {"how": h, "floor": f, "low": -9., "high": 9., "mean": m, "sd": 2.} for k, h, f, m in (("1", "plain", 0, 1.), ("7", "plain", 0, 1.), ("9", "sign x log", .5, 7.), ("36", "log", 1., 1.), ("20", "log", 1., 0.), ("34", "log", 1., 0.), ("53", "plain", 0, 0.))}


def test_prepared():
    V = np.array([[5., 300, -1, np.e - 1, 0, 0, np.nan]]); P = X.prepared(V, scale())[0]; assert P[:4] == pytest.approx([2, 4, -np.log(3) / 2, 0]) and np.isnan(P[6]) and P[4] == 0                  # 9: 0 stays 0, so its mean isn't taken off; 7 is cut off at 9


def test_new_play():
    k = np.arange(-3, 40); D = X.new_play(k, np.maximum(k, 0) * .5, np.zeros(len(k)), scale()); assert len(D) == 36 and D.first_frame.tolist() == list(range(36)) and D["shift"].tolist()[:5] == [0, 1, 2, 3, 0]
    assert D[S3.COL["1"]].iloc[20] == pytest.approx(5, abs=.01) and D[S3.COL["7"]].iloc[20] == pytest.approx(100, abs=.5) and D[S3.COL["53"]].iloc[20] == pytest.approx(1, abs=1e-3) and D[S3.COL["58"]].iloc[20] == pytest.approx(2.0) and D[S3.COL["1"] + X.PREPARED].iloc[20] == pytest.approx(2, abs=.01)
    assert [c for c in D if c.endswith(X.PREPARED)] == [S3.COL[q] + X.PREPARED for q in X.FINAL]


def test_sliding_against_back_to_back():
    r = [{"kind": k, "check": "main", "test": "routes", "row": q, "what": "closer", "draws": np.array([.5, .4, .6]) + d + .1 * (q == "speed list")} for k, d in (("back to back", 0), ("sliding", .02)) for q in ("speed list", "speed list, step 4")]; V, O = X.finish(r)
    assert len(V) == 4 and O[O.a != O.b]["diff"].tolist() == pytest.approx([10, 10]) and O[O.kind.str.startswith("sliding against")]["diff"].tolist() == pytest.approx([2, 2])
