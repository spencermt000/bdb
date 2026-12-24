"""Layer 4, analysis 2: hand-worked answers."""
import itertools

import numpy as np

from p1 import fixed4seq as Q

NO = np.zeros((99, 0))
G = np.array([[0., 5, 5, 5], [5, 0, 1, 3], [5, 1, 0, 2], [5, 3, 2, 0]])


def two(a, b, how, G=G, **k):
    c = np.array(a + b); o, n = np.array([0, len(a)]), np.array([len(a), len(b)]); return float(Q.gaps(o, n, c, NO, o, n, c, NO, G, ~np.eye(2, dtype=bool), how, **k)[0, 1])


def test_strict_uses_only_shared_time():
    assert np.isclose(two([1, 2, 3], [1, 3], Q.STRICT), 1.0)                      # gaps 0 and 2
    assert np.isclose(two([1, 0], [0, 0], Q.STRICT), 2.5)                         # still: 5 and 0


def test_window():
    assert np.isclose(two([1, 2, 3, 3], [3, 2, 1, 3], Q.STRICT, first=2), 1.5) and np.isclose(two([1, 2, 3, 3], [3, 2, 1, 3], Q.STRICT, last=1), 3)


def test_slip_forgives_one_place():
    a, b = [1, 1, 3, 3, 3], [1, 3, 3, 3, 3]; assert two(a, b, Q.STRICT) > 0 and two(a, b, Q.SLIP) == 0
    assert two([1, 1, 1, 3, 3], [1, 3, 3, 3, 3], Q.SLIP) > 0                      # two places are too many
    assert np.isclose(two([1, 1, 1], [3, 3, 3], Q.SLIP), 3)                       # nothing to gain: the plain average


def test_slip_against_all_ways():
    rng = np.random.default_rng(0)
    def best(M, x, y):
        n = len(M)
        if abs(x - y) > 1 or x < 0 or y < 0: return np.inf
        if x == y == 0: return 2 * M[0, 0]
        return min(best(M, x - 1, y - 1) + 2 * M[x, y], best(M, x - 1, y) + M[x, y], best(M, x, y - 1) + M[x, y])
    for n in (1, 2, 4, 6): M = rng.random((n, n)); assert np.isclose(Q._slip(M, n), best(M, n - 1, n - 1) / (2 * n))


def test_cheapest_against_all_ways():
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 5, 6): M = rng.random((n, n)); assert np.isclose(Q._cheapest(M, n), min(sum(M[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n))) / n)
    assert two([1, 2, 3], [3, 1, 2], Q.CHEAPEST) == 0


def test_shares():
    assert two([1, 2, 3], [3, 1, 2], Q.SHARES) == 0 and np.isclose(two([1, 1], [1, 2], Q.SHARES), .5)


def test_features_and_still():
    c = np.array([1, 0, 2, 2]); X = np.array([[0., 0], [9, 9], [3, 4], [7, 7]]); o, n = np.array([0, 2]), np.array([2, 2]); assert np.isclose(Q.gaps(o, n, c, X, o, n, c, X, G, ~np.eye(2, dtype=bool), Q.STRICT)[0, 1], 5)


def test_shuffle_average():
    v = [two([1, 2, 3], [1, 2, 3], Q.STRICT, seed=s) for s in range(1, 3001)]; assert abs(np.mean(v) - 12 / 9) < .04 and min(v) == 0


def test_still_gap():
    D = np.array([[0., 1, 3], [1, 0, 2], [3, 2, 0]]); g, c = Q.with_still(D, np.array([.5, .25, .25])); assert np.isclose(c, (.125 * 1 + .125 * 3 + .0625 * 2) / .3125) and g[0, 0] == 0 and (g[0, 1:] == c).all() and np.array_equal(g[1:, 1:], D); assert Q.with_still(D, np.ones(3), True)[1] == 3


def test_equal_groups():
    v = np.arange(12.); b, m = Q.equal_groups(v, np.ones(12), 3); assert np.array_equal(np.bincount(np.digitize(v, b)), [4, 4, 4]) and np.allclose(m, [1.5, 5.5, 9.5])


def test_similar():
    assert Q.similar([10, 8, 7]).tolist() == [[True, True, False], [True, True, True], [False, True, True]]


def test_checks_against_plain_loops():
    rng = np.random.default_rng(2); n, P = 40, 14; player = rng.integers(0, P, n); label = rng.integers(0, 3, n); S = rng.integers(0, 12, (n, n)).astype(np.float32); ok = (player[:, None] != player) & (rng.random((n, n)) < .8); cnt = np.c_[np.ones(P), rng.integers(0, 3, (P, 3))].astype(float); A = Q.checks(S, label, ok, np.ones(n, bool), player, cnt)
    for i in range(n):
        for d in range(4):
            num = den = 0.
            for p in range(P):
                for q in range(P):
                    if p == q: continue
                    a = [S[i, j] for j in range(n) if ok[i, j] and player[j] == p and label[j] == label[i]]; b = [S[i, j] for j in range(n) if ok[i, j] and player[j] == q and label[j] != label[i]]
                    if a and b: w = cnt[p, d] * cnt[q, d]; den += w; num += w * np.mean([[1. if x < y else .5 if x == y else 0. for y in b] for x in a])
            assert (np.isnan(A[0, i, d]) and den == 0) or np.isclose(A[0, i, d], num / den, atol=1e-6)
    L, B = Q.closest_labels(S, label, ok, np.ones(n, bool), range(3)); r = np.arange(n); assert np.allclose(L[r, label], A[1, :, 0], atol=1e-6) and np.allclose(B[r, label], A[2, :, 0], atol=1e-6)


def test_perfect_and_no_information():
    player = np.arange(30); label = player % 3; ok = ~np.eye(30, dtype=bool); S = (label[:, None] != label).astype(np.float32); c = np.ones((30, 1)); A = Q.checks(S, label, ok, np.ones(30, bool), player, c); assert np.allclose(A[0], 1) and np.allclose(Q.checks(S * 0, label, ok, np.ones(30, bool), player, c)[0], .5)
    assert np.allclose(A[1], .9) and np.allclose(A[2], 9 / 29)


def test_players_count_the_same():
    A = np.array([[1.], [1], [1], [0]]); assert np.allclose(Q.per_player(A, np.array([0, 0, 0, 1]), np.ones((2, 1))), .5) and np.allclose(Q.per_player(A, np.array([0, 0, 0, 1]), np.array([[1.], [3]])), .25)


def test_together():
    a, b = np.array([[np.nan, 2, 4.]]), np.array([[np.nan, 10, 30.]]); assert np.allclose(Q.together(a, b)[0, 1:], [2 / 3 + .5, 4 / 3 + 1.5])
