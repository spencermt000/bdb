"""Flattening, rebuilding, and counting fake cuts, on made-up speeds where the answer is known."""
import numpy as np

from p1 import speedcut as C, speedline as Q
from p1.speed import speed_accel

NM = {"phi1": 1.0096, "phi2": -.2079, "sd": .035}


def test_rising_by_hand():
    assert np.allclose(Q.rising(np.array([1., 3, 2, 4])), [1, 2.5, 2.5, 4]) and np.allclose(Q.rising(np.array([3., 2, 1])), 2) and np.allclose(Q.rising(np.arange(5.)), np.arange(5))


def test_flatten_keeps_large_turns_and_removes_small_ones():
    s = np.interp(np.arange(61), [0, 12, 16, 30, 45, 50, 60], [0, 5, 4.2, 10, 2, 2.6, 1.5]); f, c = Q.flatten(s, .2)
    assert c.tolist() == [30] and np.isclose(f[0], 0) and np.isclose(f[30], 10) and np.isclose(f[-1], 1.5)
    assert (np.diff(f[:31]) >= -1e-9).all() and (np.diff(f[30:]) <= 1e-9).all() and C.crosses_zero(f, 1e-6).tolist() == [30]
    assert np.allclose(f[:8], s[:8])                                                      # untouched where it only rose
    g, d = Q.flatten(s, .05); assert len(d) == 5 and np.allclose(g, s)                     # all five turns are over 5% of 10 yd/s: kept


def test_flatten_random_curves_only_turn_at_the_large_turns():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = np.abs(np.cumsum(rng.normal(0, .5, 70))) + .1
        for large in Q.LARGE:
            f, c = Q.flatten(s, large); e = np.r_[0, c, 69]; assert np.allclose(f[e], s[e]) and f.min() >= s.min() - 1e-9 and f.max() <= s.max() + 1e-9
            for a, b in zip(e[:-1], e[1:]):
                d = np.diff(f[a:b + 1]) * np.sign(s[b] - s[a]); assert (d >= -1e-9).all()


def test_rebuild_same_speed_gives_the_same_play_and_new_speed_stays_on_the_path():
    a = np.linspace(0, 1.5, 50) ** 1.3; x, y = 12 * np.sin(a), 12 * (1 - np.cos(a)); s = np.hypot(np.gradient(x, .1, edge_order=2), np.gradient(y, .1, edge_order=2)); X, Y = Q.rebuild(x, y, s, s); assert np.allclose(X, x, atol=1e-6) and np.allclose(Y, y, atol=1e-6)
    new = np.linspace(s[0], .7 * s.max(), 50); X, Y = Q.rebuild(x, y, s, new); assert np.abs(np.hypot(X, Y - 12) - 12).max() < .02
    assert np.abs(speed_accel(X, Y)[0] - new)[3:-3].max() < .1


def test_rebuild_goes_on_straight_past_the_end():
    x = np.arange(20) * .5; X, Y = Q.rebuild(x, 0 * x, np.full(20, 5.), np.full(20, 10.)); assert np.allclose(X, np.arange(20) * 1.0) and np.allclose(Y, 0)


def test_fake_cuts():
    f = lambda s, k: Q.fake_cuts(np.asarray(s, float), np.asarray(k, float), C.crosses_zero(np.asarray(s, float), .01))
    up = np.arange(13.); dip = np.array([0, 1, 2, 3, 4, 3.6, 3.3, 3, 4, 5, 6, 7, 8.]); assert len(C.crosses_zero(dip, .01)) == 2 and f(dip, up) == 2 and f(up, up) == 0
    peak = np.r_[np.arange(7.), np.arange(5., -1, -1)]; assert f(peak, peak) == 0 and f(peak, up) == 1 and f(peak, 0 * up) == 1       # one real turn, or one fake one
    late = np.r_[np.arange(9.), 6.8, 5.5, 4, 2]; assert f(late, peak) == 0                                                              # the same turn two frames later is not fake
    both = np.r_[dip, 7., 6, 5, 4, 3]; assert f(both, np.r_[up, 11., 10, 9, 8, 7]) == 2                                                 # a dip on the way up to a real top


def test_count_by_line_and_moves():
    s = np.array([0, 1, 2, 3, 4, 3.6, 3.3, 3, 4, 5, 6, 7, 8.]); n, f = Q.count(s, np.arange(13.), np.array([.5, .99, 1.01, 3.])); assert n.tolist() == [2, 2, 0, 0] and f.tolist() == [2, 2, 0, 0]
    a, b, d, real = Q.turns_moves(s, np.arange(13.)); assert a.tolist() == [0, 4, 7] and b.tolist() == [4, 7, 12] and np.allclose(d, [4, -1, 5]) and real.tolist() == [True, False, True]
    assert np.allclose(Q.biggest(s), [1, 8])


def test_still_and_sprint_parts():
    k = np.arange(-10, 20); x = np.where(k > 0, .5 * k, 0.); assert Q.still_part(x, 0 * x, k) == (2, 9)                                   # 11 still frames up to the snap, 2 off each end
    assert Q.still_part(np.arange(30.), 0 * x, k) is None and Q.still_part(x, 0 * x, k + 6) is None
    s = np.minimum(np.arange(60) * .5, 10); d = np.r_[0, np.cumsum(s)[:-1]] * .1; (a, b), (c, e) = Q.sprint_parts(d, 0 * d, s); assert s[a] >= 3 > s[a - 1] and d[b - 1] >= 20 > d[b - 2] and c == b - 1 and e == 58


def test_line_and_share():
    L = np.array([1., 2, 3, 4]); assert np.isclose(Q.line_at([.8, .4, .2, 0], L, .1), 3.5) and Q.line_at([.8, .4, .2, .15], L, .1) == np.inf and Q.line_at([.05, 0, 0, 0], L, .1) == 1
    assert np.isclose(Q.line_at([.8, .05, .2, 0], L, .1), 3.5) and np.isclose(Q.per_play(.2, 2.8), .36)                                    # a low share that comes back up doesn't count


def test_more_noise_gives_more_fake_cuts():
    s = np.full(60, 6.); x = np.arange(60) * .6; out = []
    for m in (0, .5, 1):
        out.append(np.mean([Q.count(speed_accel(*Q.noisy(x, 0 * x, NM, m, i))[0], s, np.array([.15]))[1][0] for i in range(60)]))
    assert out[0] == 0 and out[2] > out[1] > 0
