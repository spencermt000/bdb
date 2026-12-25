"""v3.0 analyses 5: small examples worked out by hand."""
import numpy as np
import pytest

from p1 import types3_squeeze as X


def test_root(): assert X.root(np.array([-4., 0, 9])).tolist() == [-2, 0, 3]


def test_prepared():
    plain = {"how": "plain", "floor": 0, "low": -10, "high": 5, "mean": 1, "sd": 2}; log = {**plain, "how": "log", "floor": 1, "mean": 0, "sd": 1}; V = np.array([[16., 16], [np.nan, 1]])
    assert X.prepared(V, {"20": plain, "36": plain}, "square root", ("20", "36"))[0].tolist() == [1.5, 2]        # root(16) = 4, 36 is never squeezed and stops at 5
    out = X.prepared(V, {"20": log, "36": plain}, "larger floor", ("20", "36")); assert out[0, 0] == pytest.approx(np.log(17), abs=1e-6) and np.isnan(out[1, 0])


def test_bands():
    assert X.bands("angle", np.array([29.9, 30, 60, 90])).tolist() == [[False] * 3, [True, False, False], [False, True, False], [False, False, True]]
    assert X.bands("speed", np.array([-1.5, 1.6, 1])).tolist() == [[True, False], [False, True], [False, False]]


def test_mild(): assert X.mild("speed", np.array([-2., 2, 0]), 1.5).tolist() == [[False, True], [True, False], [True, True]] and X.mild("angle", np.array([20.]), 15.).tolist() == [[False] * 3]


def test_share_in(): assert X.share_in(np.array([0, 0, 1]), np.array([[True], [False], [True]]), np.array([3., 1, 2]), 2).ravel().tolist() == [.75, 1]


def test_scales():
    S = X.scales(); assert S["as now"] == X.X3.scaling() and all(S[v][k] == S["as now"][k] for v in X.VERSIONS for k in X.X3.FINAL if k not in X.FLOOR)
    f = lambda v, a, b: abs(np.diff(X.prepared(np.array([[a], [b]]), S[v], v, ("20",)).ravel())[0]); assert [round(f(v, 45., 90.), 2) for v in X.VERSIONS] == [.58, .93, 1.17, 1.71]


def test_same_number():
    rng = np.random.default_rng(0); T = X.F.Slicer(rng.normal(size=(3000, 4)), np.ones(3000), 0); n = len(T.types(.9)); assert np.allclose(T.types(.9, n), T.types(.9)) and len(T.types(.9, n + 3)) == n + 3
