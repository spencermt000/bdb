"""Spec §4.8 checks on synthetic trajectories (run: .venv/bin/python -m pytest tests)."""
import numpy as np
import pytest

from p1.preprocess import prep, still_spans, time_warp

DT = 0.1


def line(speed=6.0, n=40, heading=0.3):
    t = np.arange(n) * DT
    return speed * t * np.cos(heading) + 10, speed * t * np.sin(heading) + 20


def circle(r=5.0, speed=5.0, n=60):
    th = speed / r * np.arange(n) * DT
    return r * np.cos(th), r * np.sin(th)


def reversal(speed=5.0, n_each=15):
    """Decelerate to zero along +x, then accelerate back along -x (shuttle-like plant, no pause)."""
    a = speed / (n_each * DT)
    t = np.arange(n_each + 1) * DT
    out = speed * t - 0.5 * a * t ** 2
    xs = np.r_[out, out[-1] - 0.5 * a * t[1:] ** 2]
    return xs, np.zeros_like(xs)


def rot(x, y, th, mirror=False):
    y = -y if mirror else y
    return x * np.cos(th) - y * np.sin(th), x * np.sin(th) + y * np.cos(th)


@pytest.mark.parametrize("sm", ["R1", "R2", "S1", "S2"])
def test_straight_line(sm):
    s = prep(*line(), p={"smoothing": sm}).steps
    assert len(s) > 10
    assert np.allclose(s.speed.iloc[3:-3], 6.0, atol=0.05)
    assert np.nanmax(np.abs(s.dpsi)) < 1e-3
    # 0.5 yd steps at 6 yd/s: 0.083 s per step -> weight 0.83
    assert np.allclose(s.w.iloc[3:-3], 0.5 / 6.0 / DT, atol=0.02)


def test_circle_turn_share():
    r = 5.0
    s = prep(*circle(r=r), p={"smoothing": "S2"}).steps
    mid = s.iloc[4:-4]
    # per step: ds = r dpsi, dp^2 = ds^2 + (L dpsi)^2 -> dpsi = dp / sqrt(r^2 + L^2)
    assert np.allclose(mid.dpsi, 0.5 / np.sqrt(r ** 2 + 1.0), rtol=0.05)


def test_reversal_gets_progress():
    x, y = reversal()
    pr = prep(x, y, p={"smoothing": "S1"})
    s = pr.steps
    turn = np.nansum(s.dpsi)
    assert abs(abs(turn) - np.pi) < 0.2
    path = np.hypot(np.diff(pr.frames.x), np.diff(pr.frames.y)).sum()
    # total progress >= path + most of pi * L (turn happens at low speed, interpolated across the lull)
    assert s.p.iloc[-1] > path + 0.8 * np.pi


@pytest.mark.parametrize("mirror", [False, True])
def test_rotation_mirror_invariance(mirror):
    x, y = circle()
    a = prep(x, y).steps
    b = prep(*rot(x, y, 1.1, mirror)).steps
    assert len(a) == len(b)
    assert np.allclose(a.speed, b.speed, atol=1e-6)
    sign = -1 if mirror else 1
    assert np.allclose(a.dpsi.iloc[:-1], sign * b.dpsi.iloc[:-1], atol=1e-6)


def test_still_spans_and_short_lull():
    sp = np.r_[np.full(10, 3.0), np.full(3, 0.2), np.full(10, 3.0), np.full(6, 0.1), np.full(5, 3.0)]
    assert still_spans(sp) == [(23, 28)]           # 3-frame lull belongs to the movement; 6-frame one is Still


def test_drill_start_and_time_warp():
    x, y = line(n=50)
    x = np.r_[np.full(8, x[0]), x]; y = np.r_[np.full(8, y[0]), y]
    pr = prep(x, y, start="move")
    assert pr.frames.t.iloc[0] >= 0.7
    xs, ys = time_warp(*line(n=50), 1.2)
    s = prep(xs, ys).steps
    assert np.allclose(s.speed.iloc[3:-3], 6.0 / 1.2, atol=0.05)
