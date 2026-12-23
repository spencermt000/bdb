"""Matching cuts, random cuts, and each change to a play."""
import itertools

import numpy as np

from p1 import speedcut as C, speedhold as H
from p1.speed import speed_accel

NM = {"phi1": 0.9, "phi2": -0.1, "sd": 0.03}
A = lambda *v: np.array(v, dtype=np.int64)
K = np.arange(-10, 61); T = K * 0.1; X, Y_ = 20 + 4 * T + 1.5 * np.sin(1.5 * T), 10 + np.cos(T); S = speed_accel(X, Y_)[0][10:]


def test_match_uses_each_cut_once_and_prefers_the_closest():
    assert H.match(A(10, 20, 30), A(11, 20, 35), 2).tolist() == [0, 1, -1]
    assert H.match(A(10, 13), A(12), 2).tolist() == [-1, 0] and H.match(A(10, 13), A(12, 15), 2).tolist() == [0, 1]
    assert H.match(A(10), A(8, 11), 2).tolist() == [1] and H.match(A(10), A(13), 2).tolist() == [-1] and H.match(A(10), A(13), 3).tolist() == [0]
    assert H.match(A(), A(3), 2).tolist() == [] and H.match(A(3), A(), 2).tolist() == [-1]


def test_match_against_every_possible_matching():
    rng = np.random.default_rng(0)
    for _ in range(300):
        a, b = (np.sort(rng.choice(16, rng.integers(0, 5), replace=False)) for _ in range(2)); best = (0, 0)
        for r in range(1, min(len(a), len(b)) + 1):
            for p in itertools.combinations(range(len(a)), r):
                for q in itertools.permutations(range(len(b)), r):
                    d = np.abs(a[list(p)] - b[list(q)]); best = max(best, (r, -d.sum())) if (d <= 2).all() else best
        m = H.match(a, b, 2); g = m >= 0
        assert (g.sum(), -np.abs(a[g] - b[m[g]]).sum()) == best and len(set(m[g])) == g.sum()


def test_random_cuts_keep_the_minimum_and_are_even():
    seen = {}
    for _ in range(6000):
        r = H.random_cuts(2, 13); assert np.diff(np.r_[0, r, 12]).min() >= C.MIN_LEN; seen[tuple(r)] = seen.get(tuple(r), 0) + 1
    assert len(seen) == 10 and min(seen.values()) > 450                       # 3 spare frames over 3 gaps = 10 placements
    assert H.random_cuts(2, 10).tolist() == [3, 6]
    assert H.by_chance(A(3, 9), 2, 10, 0, 5, 0).tolist() == [[1, 1, 1], [0, 0, 1]] and H.by_chance(A(5), 0, 30, 0, 5, 0).tolist() == [[0, 0, 0]]


def test_noise():
    c = H.changed(K, X, Y_, NM, 1); z = H.changed(K, X, Y_, dict(NM, sd=0.0), 1); d = [np.abs(c[n][1] - S).mean() for n in H.NOISE]
    assert all(c[n][0] == 0 and len(c[n][1]) == 61 for n in H.NOISE) and 0 < d[0] < d[1] and 1.5 < d[1] / d[0] < 2.5
    assert np.abs(z["noise 1x"][1] - S).max() < 0.1                            # only the rounding to 0.01 yd is left
    assert np.array_equal(c["noise 1x"][1], H.changed(K, X, Y_, NM, 1)["noise 1x"][1]) and not np.array_equal(c["noise 1x"][1], H.changed(K, X, Y_, NM, 2)["noise 1x"][1])


def test_first_frames_removed_leaves_speed_alone():
    c = H.changed(K, X, Y_, NM, 1)
    for n, r in H.FIRST.items():
        assert c[n][0] == r and np.array_equal(c[n][1], S[r:])


def test_last_frames_removed_recomputes_the_new_end():
    c = H.changed(K, X, Y_, NM, 1)
    for n, r in zip(H.LAST, (5, 10, 20)):
        s = c[n][1]; assert c[n][0] == 0 and len(s) == 61 - r and np.allclose(s[:-2], S[:61 - r - 2]) and not np.allclose(s[-2:], S[61 - r - 2:61 - r])
        assert np.array_equal(s, speed_accel(X[:71 - r], Y_[:71 - r])[0][10:])


def test_too_short_plays():
    c = H.changed(K[:17], X[:17], Y_[:17], NM, 1)                              # 7 frames after the snap
    assert c["first 5 frames removed"][0] == 5 and c["first 10 frames removed"] is None and c["last 10 frames removed"] is None and len(c["last third removed"][1]) == 5


def test_max_from_the_full_play():
    s = np.r_[np.linspace(0, 4, 11), np.linspace(3.9, 3.4, 5), np.linspace(3.5, 4, 5)]             # a drop of 0.6 = 15% of 4, but 6% of 10
    assert H.cut3(s).tolist() == [10, 15] and H.cut3(s, 10.0).tolist() == [] and H.cut3(s, 4.0).tolist() == [10, 15]
    assert H.cut3(np.zeros(20), 5.0).tolist() == []
