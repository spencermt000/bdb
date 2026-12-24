"""Total and net turning on made-up paths with known answers."""
import numpy as np
import pytest

from p1.angle import direction
from p1.preprocess import smooth
from p1.turning import VERSIONS, inside, left_inside, run_values, running, trailing, used, whole


def go(*legs, v=5.0):
    """Path from (heading in degrees, frames) legs at v yd/s; heading 0 = +y, clockwise. A leg may be (heading, frames, speed)."""
    h = np.concatenate([np.full(l[1], l[0], float) for l in legs]); s = np.concatenate([np.full(l[1], l[2] if len(l) > 2 else v) for l in legs]); return walk(h, s)


def walk(h, s):
    r = np.radians(h); return np.r_[0, np.cumsum(s * .1 * np.sin(r))], np.r_[0, np.cumsum(s * .1 * np.cos(r))]


def numbers(x, y, least):
    d = direction(x, y); vx, vy = smooth(x, y)[2:4]; off = np.array([0, len(d)]); return [float(q[0]) for q in whole(*running(d, used(d, np.hypot(vx, vy), least), off), off)]


ease = lambda a, b, n: a + (b - a) * (1 - np.cos(np.linspace(0, np.pi, n))) / 2
STOP = np.r_[np.full(10, 5.0), np.linspace(5, 0, 12), np.zeros(8), np.linspace(0, 5, 12), np.full(10, 5.0)]
PATHS = {"straight": (go((30, 40)), (0, 0, 0)), "one 90 turn": (go((0, 25), (90, 25)), (90, 90, 90)), "50 and 50 back": (go((0, 25), (50, 25), (0, 25)), (100, 0, 0)),
         "out and back through a stop": (walk(np.r_[np.full(26, 90.0), np.full(26, 270.0)], STOP), (180, 180, 180)), "slow turn": (walk(np.r_[np.full(10, 0.), ease(0, 90, 30), np.full(10, 90.)], np.full(50, 4.)), (90, 90, 90))}


@pytest.mark.parametrize("name", PATHS)
@pytest.mark.parametrize("least", VERSIONS.values())
def test_known_paths_and_their_mirror(name, least):
    (x, y), want = PATHS[name]
    for p in ((x, y), (-x, y), (x, -y), (y, x)):
        assert np.allclose(numbers(*p, least), want, atol=1e-4)


def test_full_circle():
    d = np.arange(0, 361, 10.) % 360; off = np.array([0, len(d)]); assert np.allclose([q[0] for q in whole(*running(d, np.ones(len(d), bool), off), off)], [360, 360, 0])
    t = np.arange(-6, 67) * 2 * np.pi / 60; d = direction(5 * np.sin(t), 5 * np.cos(t))[6:-6]; off = np.array([0, len(d)])   # 61 frames, smoothed, ends left out
    assert np.allclose([q[0] for q in whole(*running(d, np.ones(len(d), bool), off), off)], [360, 360, 0], atol=1e-4)


def test_slow_stretch_is_one_step():
    d = np.array([10., 20, 90, 300, 40, 50]); s = np.array([3., 3, .2, .3, 3, 3]); off = np.array([0, 6]); V, U, D, f = running(d, used(d, s, .5), off)
    assert np.allclose(V, [0, 10, 10, 10, 30, 40]) and np.allclose(D, [10, 20, 20, 20, 40, 50])
    d[2] = np.nan; V = running(d, used(d, s, 0), off)[0]; assert np.allclose(V, [0, 10, 10, 90, 190, 200])         # a blank frame is bridged too: 20 -> 300 is 80


def test_starts_at_the_first_used_frame_and_no_usable_value():
    d = np.array([200., 100, 10, 20, 30, 7, 8, 9]); s = np.array([.1, .2, 2, 2, 2, .1, 2, .1]); off = np.array([0, 5, 8]); V, U, D, f = running(d, used(d, s, 1), off)
    assert np.isnan(V[:2]).all() and np.allclose(V[2:5], [0, 10, 20]) and np.isnan(V[5:]).all() and f.tolist() == [2, -1]
    t = trailing(V, U, D, f, off, 2)[0]; assert np.isnan(t[:4]).all() and t[4] == 20 and np.isnan(t[5:]).all()


def test_trailing_is_the_change_over_the_window():
    d = np.array([0., 50, 0, 50, 0, 50]); off = np.array([0, 6]); r = running(d, np.ones(6, bool), off); t, n, g = trailing(*r, off, 3)
    assert np.isnan(t[:3]).all() and np.allclose(t[3:], 150) and np.allclose(n[3:], 50) and np.allclose(g[3:], 50)


def test_half_turn_has_no_side():
    for d in ([0, 50, 230, 260], [0, 180, 230], [90, 270], [0, 180, 0, 20], [10, 40, 220, 40]):
        r = []
        for q in (np.array(d, float), -np.array(d, float) % 360):
            off = np.array([0, len(q)]); r.append([v for v in run_values(*running(q, np.ones(len(q), bool), off), off)])
        assert np.allclose(r[0], r[1])


def test_loops_count_in_net_but_not_from_start_to_now():
    d = np.arange(0, 721, 20.) % 360; off = np.array([0, len(d)]); assert np.allclose([q[0] for q in whole(*running(d, np.ones(len(d), bool), off), off)], [720, 720, 0])


def test_inside_uses_nothing_outside_the_piece():
    d = np.array([0., 90, 80, 100, 300, 350, 10]); use = np.ones(7, bool); a, r, t, n = inside(d, use, [1, 4], [3, 6])
    assert np.allclose(a[0], 0, atol=1e-9)                                      # 90, 80 and 100 average to 90 = his own way
    assert np.allclose(t, [30, 70]) and np.allclose(n, [10, 70]); a, r, t, n = inside(d, np.array([1, 1, 0, 0, 1, 0, 0], bool), [1, 2], [3, 3]); assert np.allclose(a[0], 0) and np.isnan(a[1]) and np.isnan(t).all()


def test_average_angle_goes_around_the_circle():
    a, r, _, _ = inside(np.array([350., 10, 80, 100, 270, 90]), np.ones(6, bool), [0, 2, 4], [1, 3, 5]); assert np.allclose(a[:2], [90, 0], atol=1e-9) and r[2] < 1e-9


def test_spread_left_inside():
    g = np.repeat(["a", "b"], 200); t = np.tile(np.repeat([1, 2], 100), 2); v = np.where(t == 1, 0., 10.); assert np.allclose(left_inside(v, t, g), 0)
    rng = np.random.default_rng(0); v = rng.normal(size=400); s, m = left_inside(v, t, g); assert 97 < s <= 100 and 95 < m <= 100.5
    s, m = left_inside(np.where(t == 1, 0., 10.), t, g, np.random.default_rng(1)); assert s > 95
