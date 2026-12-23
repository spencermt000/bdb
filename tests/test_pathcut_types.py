"""Path strategy step 4 on made-up shapes: clear groups, one smooth cloud, left/right copies, and the scoring pieces."""
import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from p1 import dip as DIP, pathcut_types as T, scoring as SC, typesplit as TS
from p1.pathcut_step3 import gap

U = np.linspace(0, 1, 20)


def shape(b, c=0.0):
    """Start and end on one line; b = one bend, c = a bend each way."""
    return np.concatenate([np.outer(np.ones(np.size(b)), U), np.outer(b, np.sin(np.pi * U)) + np.outer(np.broadcast_to(c, np.shape(b)), np.sin(2 * np.pi * U))], 1)


def players(n, rng, k=120):
    p = rng.integers(0, k, n); return p, np.array(["a", "b", "c"])[p % 3]


def noisy(X, rng, sd=0.002):
    X = X + rng.normal(0, sd, X.shape); f = rng.random(len(X)) < 0.5; X[f, 20:] *= -1; return X, f


def clear(n=3000, seed=0):
    rng = np.random.default_rng(seed); t = rng.integers(0, 3, n); X, f = noisy(shape(np.array([0.05, 0.25, 0.0])[t], np.array([0, 0, 0.15])[t]), rng); return X, t, f, *players(n, rng)


def cloud(n=3000, seed=0):
    rng = np.random.default_rng(seed); X, f = noisy(shape(rng.normal(0, 0.08, n), rng.normal(0, 0.03, n)), rng); return X, f, *players(n, rng)


def part1(X, p, g, halvings=4):
    tab = DIP.null_table(); w = TS.group_weights(g); rng = np.random.default_rng(0); S = []
    for h in range(halvings):
        A = TS.halves(p, g, rng)
        for d, m in enumerate((A, ~A)):
            t, memb = T.one_tree(X, w, p, g, m, tab, 2 * h + d); S.append(TS.splits_of(t, memb))
    return TS.consensus(S, len(X))[0], S


@pytest.mark.parametrize("K", [1, 2, 5])
def test_compiled_kmeans_is_the_same(K):
    rng = np.random.default_rng(K); Z = rng.normal(size=(400, 9)) + 2 * rng.integers(0, 3, (400, 1)); s = np.array([1, 0, 0, 1, 1, 0, 0, 1, 0], bool); w = rng.uniform(0.5, 2, 400)
    a, b = SC.mirror_kmeans(Z, s, K, w, 4, seed=3), T.mirror_kmeans(Z, s, K, w, 4, seed=3)
    assert np.allclose(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and abs(a[3] - b[3]) < 1e-6
    for u, v in zip(SC.assign(Z, a[0], s), T.assign(Z, a[0], s)):
        assert np.allclose(u, v)


def test_clear_groups():
    X, t, f, p, g = clear(); lab, S = part1(X, p, g); assert len(np.unique(lab)) == 3 and adjusted_rand_score(lab, t) > 0.99
    C = T.Slicer(X, np.ones(len(X))).types(0.02); assert len(C) == 3 and adjusted_rand_score(T.nearest(X, C)[0], t) == 1


def test_smooth_cloud_is_one_group_and_is_sliced_finer_with_a_smaller_limit():
    X, _, p, g = cloud(); lab, S = part1(X, p, g); assert len(np.unique(lab)) == 1 and not any(S)
    s = T.Slicer(X, np.ones(len(X))); n = [len(s.types(l)) for l in (0.04, 0.02, 0.01)]; assert 1 < n[0] < n[1] < n[2]


def test_left_and_right_are_one_type_and_the_side_is_saved():
    rng = np.random.default_rng(0); X, f = noisy(shape(np.full(2000, 0.12), 0.05), rng); p, g = players(2000, rng); lab, _ = part1(X, p, g); assert len(np.unique(lab)) == 1
    C = T.Slicer(X, np.ones(2000)).types(0.01); a, m, d, e = T.nearest(X, C); assert len(C) == 1 and np.isinf(e).all() and ((m == f).all() or (m == ~f).all())


def test_every_group_obeys_the_rule_and_only_broken_groups_were_split():
    X, *_ = cloud(1500); w = np.random.default_rng(1).uniform(0.2, 3, 1500); s = T.Slicer(X, w)
    for l in (0.04, 0.02):
        L = s.grow(l); assert len(L) > 1 and all(s.outside(p, l)[1] <= T.SHARE for p in L); par = {p[:k] for p in L for k in range(1, len(p))}; assert all(s.outside(p, l)[1] > T.SHARE for p in par)
        idx = np.concatenate([s.nodes[p][0] for p in L]); assert np.array_equal(np.sort(idx), np.arange(1500))
    i, c, g = s.nodes["r0"]; assert np.allclose(g, gap(X[i], c))


def test_the_broken_group_with_most_weight_outside_is_split_next():
    X, *_ = cloud(1500); w = np.random.default_rng(1).uniform(0.2, 3, 1500); s = T.Slicer(X, w)
    for k in range(1, 12):
        a, b = set(s.grow(0.02, k)), set(s.grow(0.02, k + 1)); gone, = a - b; o = {p: s.outside(p, 0.02) for p in a}; assert o[gone][0] == max(x for x, sh in o.values() if sh > T.SHARE)


def test_fixed_number_of_types_below_and_above_the_rule():
    X, *_ = cloud(1500); s = T.Slicer(X, np.ones(1500)); k = len(s.types(0.02))
    for n in (1, k // 2, k, 2 * k):
        assert len(s.types(0.02, n)) == n
    assert np.allclose(np.sort(s.types(0.02, k), 0), np.sort(s.types(0.02), 0)); assert len(T.Slicer(X[:7], np.ones(7)).types(0.02, 50)) == 7


def test_nearest_equals_brute_force():
    X, *_ = cloud(300); C = X[:9] * 1.1; a, m, d, e = T.nearest(X, C, chunk=70); D = gap(X[:, None], C[None]); assert np.array_equal(a, D.argmin(1)) and np.allclose(np.sort(D, 1)[:, :2], np.c_[d, e], atol=1e-7)


def test_together():
    a = np.array([0, 0, 0, 1, 1, 1]); assert np.allclose(T.together(a, 1 - a), [1, 100, 40]); r = np.random.default_rng(0).integers(0, 5, (2, 20000)); x, y, z = T.together(*r); assert abs(x) < 0.01 and abs(y - 20) < 0.5 and abs(z - 20) < 0.5
    assert np.allclose(T.together(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0]))[1:], [100 * (1 + 1 / 3) / 2, 100 * (1 / 3 + 1) / 2])


def test_same_route_by_hand():
    route = np.array([0, 0, 1, 1]); ok = ~np.eye(4, dtype=bool); lab, play = np.array([0, 0, 0, 1, 0]), np.array([0, 1, 2, 3, 0])
    s, c = T.same_route(lab, play, ok, route); assert np.allclose(s[[0, 1, 2, 4]], [0.5, 0.5, 0, 0.5]) and np.isnan(s[3]) and np.allclose(c, 1 / 3)
