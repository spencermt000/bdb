"""v3.0 types: small examples worked out by hand, and the function."""
import numpy as np
import pytest

from p1 import v3final as V, v3final_save as S

K = np.arange(-5, 42)


def run(turn=0., stop=False):
    s = np.where(K > 0, np.minimum(K * .8, 6.), 0.) * (not stop); h = np.radians(90 + np.cumsum(np.where(K > 15, turn, 0))); return np.cumsum(s * np.sin(h)) / 10 + 30, np.cumsum(s * np.cos(h)) / 10 + 20


def test_closest():
    C = np.array([[0., 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 2]]); a, g, b, h = V.closest([[1, 1, 1, .8], [0, 0, 0, np.nan]], C)
    assert a.tolist() == [2, 1] and g[0] == pytest.approx(.1) and g[1] == 0 and b[1] == 3 and h[1] == 0          # with the last one blank, types 1 and 3 are the same


def test_windows():
    O = V.windows_and_types(K, *run()); f = np.arange(38); assert list(O) == list(V.SETS) and O["speed sliding"].first_frame.tolist() == f.tolist() and O["angle fixed"].first_frame.tolist() == f[::4].tolist()
    for s, d in O.items(): m = len(V.types(s)["averages"]); assert d.type.between(0, m).all() and (d.type.eq(0) == d.is_still).all() and (d.fits == (d.gap_to_type <= .75)).all() and (d.gap_to_second_type.dropna() >= d.gap_to_type.dropna()).all()


def test_left_and_right_are_the_same():
    x, y = run(6.); a, b = V.windows_and_types(K, x, y), V.windows_and_types(K, x, 40 - y)
    for s in V.SETS: assert a[s].type.equals(b[s].type)
    turn = a["angle sliding"].first_frame.between(20, 30); assert set(a["angle sliding"][V.SIDE][turn]) == {"right"} and set(b["angle sliding"][V.SIDE][turn]) == {"left"}


def test_still_and_short():
    x, y = run(stop=True)
    for d in V.windows_and_types(K, x, y).values(): assert (d.type == 0).all() and d.gap_to_type.isna().all() and not d.fits.any() and d.is_53_blank.all() and d.is_under_2_yds.all()
    for d in V.windows_and_types(K[:8], x[:8], y[:8]).values(): assert len(d) == 0


def test_blank_7():
    x = 30 + np.where(K >= 20, .06, 0) + np.where(K >= 21, .06, 0); d = V.windows_and_types(K, x, np.full(len(K), 20.))["speed sliding"]; go = d[~d.is_still]
    assert len(go) == 0 or (go.type > 0).all()
    W = V.measured(K, *run()); W["7 % of his top speed in that play"] = np.float32("nan"); q = V.typed(W, "speed sliding", V.preparation(), V.types("speed sliding")["averages"]); assert (q.type[~q.is_still] > 0).all() and q.gap_to_type[~q.is_still].notna().all()


def test_not_the_switch(monkeypatch):
    x, y = run(6.); a = V.windows_and_types(K, x, y); monkeypatch.setenv("V3_PREP", "new"); b = V.windows_and_types(K, x, y); assert all(a[s].equals(b[s]) for s in V.SETS)


def test_distance():
    assert V.distance("angle fixed", 3, 3) == 0 and V.distance("angle fixed", 3, 5) == V.distance("angle fixed", 5, 3) > 0; assert {s: len(V.types(s)["gaps"]) for s in V.SETS} == {"speed fixed": 13, "speed sliding": 11, "angle fixed": 18, "angle sliding": 17}
    with pytest.raises(AssertionError): V.distance("angle fixed", 0, 3)


def test_careful():
    assert S.careful("speed", 10, 90, 50) == "" and S.careful("angle", 90, 90, 4.9) == "" and "swap" in S.careful("angle", 90, 60, 5) and "changes type" in S.careful("angle", 74, 5, 20) and "swap" not in S.careful("angle", 74, 5, 20)
