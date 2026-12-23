"""Side analysis on made-up paths with known differences."""
import numpy as np
import pytest

from p1 import pathcompare as P

I = lambda *v: np.array(v, np.int64)


def walk(*legs):
    """legs: (yards, angle in degrees) -> points every 0.1 yd."""
    d = np.concatenate([np.tile([np.cos(np.radians(a)), np.sin(np.radians(a))], (round(y * 10), 1)) for y, a in legs]) * 0.1; return np.r_[np.zeros((1, 2)), np.cumsum(d, 0)]


def move(Q, deg, flip=False, at=(5.0, -3.0)):
    Q = Q * [1, -1 if flip else 1]; t = np.radians(deg); return Q @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + at


def compare(A, B, nf=None, closed=0.5):
    n = min(len(A), len(B)) - 1; F = np.r_[A, B]; a, b, m = I(0), I(len(A)), I(n); T = P.fit(F, a, b, m, I(min(nf or n, n))); return (T[0], *P.lists(F, a, b, m, T, P.pointer(m), closed))


BEND = walk((6, 0), (5, 70), (4, 20))


@pytest.mark.parametrize("deg,flip", [(0, False), (130, False), (-75, True)])
def test_the_same_path_turned_moved_and_flipped_has_no_gap(deg, flip):
    for nf in (None, 100, 50, 30):
        assert compare(BEND, move(BEND, deg, flip), nf)[1].max() < 1e-6


def test_users_example_the_list_turned_on_the_first_yards_is_zero_up_to_yard_10():
    A, B = walk((20, 0)), move(walk((10, 0), (10, 90)), 33)
    for nf in (50, 30):
        G = compare(A, B, nf)[1]; assert np.abs(G[:100]).max() < 1e-6 and np.allclose(G[100:], np.sqrt(2) * np.arange(1, 101) * 0.1)
        assert np.isclose(P.separates(G, I(0, 200), 1.0)[0], 10.8)
    T, G, *_ = compare(A, B); assert G[49] == pytest.approx(2.1, abs=0.1) and G[99] == pytest.approx(4.2, abs=0.1) and G[199] == pytest.approx(8.4, abs=0.1)


def test_the_turn_has_the_smallest_average_squared_gap():
    B = move(walk((3, 0), (9, -50), (3, 40)), 20); T, G, *_ = compare(BEND, B); f = T[2] < 0
    best = min(np.mean(np.sum((move(B - B[0], d, f, (0, 0))[1:] - BEND[1:]) ** 2, 1)) for d in np.arange(0, 360, 0.05)); assert np.mean(G ** 2) == pytest.approx(best, rel=1e-4) and np.mean(G ** 2) <= best + 1e-9


def test_forward_and_sideways_signs_and_change():
    A = walk((4, 0), (4, 60)); B = A * 1.0; B[1:] += [0.3, 0.4]; F = np.r_[A, B]; n = I(80); T = np.array([[1.0, 0, 1, 0]]); ptr = P.pointer(n); G, X, Y = P.lists(F, I(0), I(81), n, T, ptr, 0.5)
    e = A[-1] / np.hypot(*A[-1]); assert np.allclose(G, 0.5) and np.allclose(X, e @ [0.3, 0.4]); side = -1        # A strays to the right of its own line
    assert np.allclose(Y, side * (e[0] * 0.4 - e[1] * 0.3)); d = P.change(G, ptr); assert d[0] == pytest.approx(0.5) and np.allclose(d[1:], 0)
    m = F * [1, -1]; G2, X2, Y2 = P.lists(m, I(0), I(81), n, T, ptr, 0.5); assert np.allclose(X, X2) and np.allclose(Y, Y2)      # mirroring the whole pair changes nothing


def test_a_path_that_comes_back_uses_its_farthest_point():
    A = walk((5, 0), (5, 180)); B = A.copy(); B[1:] += [0.2, 0]; F = np.r_[A, B]; _, X, Y = P.lists(F, I(0), I(101), I(100), np.array([[1.0, 0, 1, 0]]), I(0, 100), 0.5); assert np.allclose(X, 0.2) and np.allclose(Y, 0)


def test_best_stretch_is_found_and_never_worse_than_the_start():
    long = walk((7, 0), (3, 80), (6, 10), (5, -60)); short = move(long[40:140], 111, True); F = np.r_[short, long]; at, g, t = P.slide(F, I(0), I(len(short)), I(99), I(len(long) - 1), 5)
    assert at[0] == 40 and g[0] < 1e-6 and t[0] == len(range(0, 210 - 99 + 1, 5))
    s = walk((5, 0), (4, 45)); F = np.r_[s, long]; assert P.slide(F, I(0), I(len(s)), I(90), I(210), 5)[1][0] <= P.fit(F, I(0), I(len(s)), I(90), I(90))[0, 3] + 1e-12


def test_even_points_are_exactly_a_tenth_apart():
    Q = np.c_[np.arange(0, 60) * 0.107, np.zeros(60)]; E = P.even(Q, 0.107); assert np.allclose(np.diff(E[:, 0]), 0.1) and Q[-1, 0] - E[-1, 0] < 0.1


def test_frames_see_speed_and_yards_do_not():
    slow, fast = np.c_[np.arange(0, 41) * 0.2, np.zeros(41)], np.c_[np.arange(0, 41) * 0.5, np.zeros(41)]; G = compare(slow, fast)[1]; assert np.allclose(G, 0.3 * np.arange(1, 41)); assert compare(P.even(slow, 0.2), P.even(fast, 0.5))[1].max() < 1e-9


def test_table_and_separates_across_pairs():
    G = np.array([0.1, 0.2, 3, 0.5, 0.6]); p = P.pointer([3, 2]); M = P.table(G, p, 4); assert np.allclose(M[0, :3], [0.1, 0.2, 3]) and np.isnan(M[0, 3]) and np.allclose(M[1, :2], [0.5, 0.6]) and np.isnan(M[1, 2:]).all()
    s = P.separates(G, p, 1.0); assert s[0] == pytest.approx(0.3) and np.isnan(s[1])


def test_pairs():
    rng = np.random.default_rng(0); n = 400; pl, ga, ro = rng.integers(0, 30, n), rng.integers(0, 200, n), rng.integers(0, 4, n); L = rng.uniform(5, 40, n); idx = np.arange(n)
    for m in (300, 60000):
        z = P.random_pairs(idx, pl, ga, m, rng); assert len(z) and len(np.unique(np.sort(z, 1), axis=0)) == len(z) and (pl[z[:, 0]] != pl[z[:, 1]]).all() and (ga[z[:, 0]] != ga[z[:, 1]]).all()
    z = P.random_pairs(idx, pl, ga, 300, rng, lambda a, b: ro[a] == ro[b]); L[z[0]] = 500, 900; s = P.similar_pairs(z, idx, L, pl, ga, ro, rng)
    assert (s[0] == -1).all(); k = s[:, 0] >= 0; assert k.mean() > 0.8; a, b = np.sort(L[z[k]], 1), np.sort(L[s[k]], 1)
    assert (np.abs(b / a - 1) <= 0.1 + 1e-6).all() and (ro[s[k][:, 0]] != ro[s[k][:, 1]]).all() and (pl[s[k][:, 0]] != pl[s[k][:, 1]]).all() and (ga[s[k][:, 0]] != ga[s[k][:, 1]]).all()


def test_pca_finds_two_known_ways_and_ranks_stay_inside_their_bin():
    rng = np.random.default_rng(0); u = np.linspace(0, 1, 50); M = np.outer(rng.normal(0, 3, 4000), np.ones(50)) + np.outer(rng.normal(0, 1, 4000), u - 0.5); mu, v, C = P.pca(M, np.ones(4000)); assert v[:2].sum() > 0.9999 and np.allclose(C[0], C[0][0], atol=0.15)
    pos = np.repeat(["a", "b"], 500); L = rng.random(1000); r = P.rank_within(rng.random(1000) + 10 * (pos == "b") + 5 * L, pos, L); assert abs(r[pos == "a"].mean() - r[pos == "b"].mean()) < 1e-9 and ((r <= 0.1).sum() == 100)
