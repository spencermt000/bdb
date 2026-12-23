"""Path strategy: the path and methods A to E on simple paths with known answers."""
import numpy as np
import pytest

from p1 import pathcut as C

LOOSE = {"A": 4.0, "B": 4.0, "C ratio": 1.1, "C yards": 0.5, "D ratio": 1.1, "D yards": 0.5, "E": 0.5}
SHAPE = [m for m in C.METHODS if m not in ("A", "B")]


def line(*pts):
    p = np.array(pts, float)
    return C.even_points(p[:, 0], p[:, 1])


def yards(P, h, m, v=None):
    return C.cut(P, h, m, LOOSE[m] if v is None else v) * h


def test_even_points():
    P, h = line((0, 0), (3, 0), (3, 4.03))
    assert np.allclose(P[0], 0) and np.allclose(P[-1], (3, 4.03))
    assert abs(h * (len(P) - 1) - 7.03) < 1e-9 and abs(h - 0.1) < 0.002


@pytest.mark.parametrize("m", SHAPE)
def test_straight_line_has_no_cuts(m):
    assert len(yards(*line((0, 0), (20, 7)), m)) == 0


@pytest.mark.parametrize("m", ["A", "B"])
def test_straight_line_fixed(m):
    assert np.allclose(yards(*line((0, 0), (18, 0)), m), [4, 8, 12, 16])
    assert np.allclose(yards(*line((0, 0), (16, 0)), m), [4, 8, 12])     # no cut on the end point


@pytest.mark.parametrize("m", ["D ratio", "D yards", "E"])
def test_corner_is_cut_at_the_corner(m):
    assert np.allclose(yards(*line((0, 0), (8, 0), (8, 6)), m), [8], atol=0.1)


def test_c_yards_cuts_late_by_the_known_amount():
    P, h = line((0, 0), (8, 0), (8, 6)); c = yards(P, h, "C yards")[0] - 8
    want = (0.5 ** 2 / 2 - 8 * 0.5) / (0.5 - 8)                          # 8 + b - sqrt(64 + b^2) = 0.5
    assert want <= c + 1e-6 <= want + 0.11


@pytest.mark.parametrize("m", ["D ratio", "D yards", "E"])
@pytest.mark.parametrize("back", [0, 5])
def test_out_and_back(m, back):
    P, h = line((0, 0), (10, 0), (back, 0))
    assert np.allclose(yards(P, h, m), [10], atol=0.1)


@pytest.mark.parametrize("m", C.METHODS)
def test_turning_and_moving_the_path_changes_nothing(m):
    t = np.linspace(0, 12, 200); P, h = C.even_points(t, 2 * np.sin(t)); a = 0.7
    Q = P @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) + 5
    assert np.array_equal(C.cut(P, h, m, LOOSE[m]), C.cut(Q, h, m, LOOSE[m]))


@pytest.mark.parametrize("m", C.METHODS)
def test_minimum_segment(m):
    rng = np.random.default_rng(0); q = np.cumsum(rng.normal(0, 0.4, (200, 2)), 0); P, h = C.even_points(q[:, 0], q[:, 1])
    b = np.r_[0, C.cut(P, h, m, C.RANGE[m][0]), len(P) - 1]; d = np.diff(b) * h
    assert len(b) > 10 and (d[:-1] >= 1 - 1e-6).all()
    assert m in C.FORWARD or d[-1] >= 1 - 1e-6


@pytest.mark.parametrize("m", ["D ratio", "D yards", "E"])
def test_larger_setting_keeps_a_subset(m):
    t = np.linspace(0, 20, 300); P, h = C.even_points(t, 3 * np.sin(t) + np.sin(2.7 * t))
    v = LOOSE[m]; a = set(C.cut(P, h, m, v)); b = set(C.cut(P, h, m, 1 + (v - 1) * 2 if "ratio" in m else v * 2))
    assert b <= a and len(a) > 1


def test_standing_still_adds_no_yards_and_no_cut():
    rng = np.random.default_rng(1); go = np.arange(0, 5.01, 0.5)
    stop = 5 + rng.uniform(-0.05, 0.05, 40); x = np.r_[go, stop, go[1:] + 5]; y = np.r_[go * 0, rng.uniform(-0.05, 0.05, 40), go[1:] * 0]
    assert np.hypot(np.diff(x), np.diff(y)).sum() > 11
    P, h = C.even_points(*C.collapse(x, y))
    assert abs(h * (len(P) - 1) - 10) < 0.1
    assert all(len(yards(P, h, m)) == 0 for m in SHAPE)


def test_moving_frames_are_left_alone():
    x = np.arange(30) * 0.3
    assert C.still_runs(x, x * 0) == [] and np.array_equal(C.collapse(x, x * 0)[0], x)


def test_never_moving():
    assert C.even_points(*C.collapse(np.zeros(20), np.zeros(20))) is None


def test_segments_and_corner_distances():
    P, h = line((0, 0), (8, 0), (8, 6)); s = C.segments(P, h, C.cut(P, h, "E", 0.5), "E")
    assert np.allclose([s[0]["line"], s[0]["next_line"], s[0]["both_line"]], [8, 6, 10], atol=0.1)
    assert np.isnan(s[1]["next_line"]) and not s[1]["unfinished"] and s[0]["stray"] < 0.1
    assert C.segments(P, h, C.cut(P, h, "A", 4), "A")[-1]["unfinished"]


def test_turned():
    P, _ = line((1, 1), (1, 5)); assert np.allclose(C.turned(P)[-1], (4, 0))
    P, _ = line((0, 0), (0, 5), (0, 0)); assert np.allclose(C.turned(P)[len(P) // 2], (5, 0), atol=0.1)


@pytest.mark.parametrize("m", C.METHODS)
def test_tune(m):
    rng = np.random.default_rng(2); ps = []
    for _ in range(150):
        q = np.cumsum(np.c_[np.ones(60) * 0.4, np.cumsum(rng.normal(0, 0.08, 60))], 0); P, h = C.even_points(q[:, 0], q[:, 1]); ps.append({"P": P, "h": h})
    v, r = C.tune(ps, m, 1.5, tol=0.02)
    assert abs(r - 1.5) <= 0.03 and abs(C.rate(ps, m, v) - r) < 1e-12
