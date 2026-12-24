from itertools import combinations

import numpy as np
import pytest

from p1 import turncut as T
from p1.angle_cut import curves


def brute(y, cost):
    n = len(y); best = (np.inf, None)
    for k in range(n - 1):
        for c in combinations(range(1, n - 1), k):
            kn = np.r_[0, c, n - 1]; B = np.stack([np.interp(np.arange(n), kn, np.eye(len(kn))[j]) for j in range(len(kn))], 1); v = np.linalg.lstsq(B, y, rcond=None)[0]; z = ((y - B @ v) ** 2).sum() + cost * k
            if z < best[0] - 1e-9: best = z, kn
    return best


def total(y, cuts, vals, cost): return ((y - np.interp(np.arange(len(y)), cuts, vals)) ** 2).sum() + cost * (len(cuts) - 2)


@pytest.mark.parametrize("seed", range(25))
def test_cpop_is_the_exact_best(seed):
    r = np.random.default_rng(seed); y = np.cumsum(r.normal(0, 3, 9)) + r.normal(0, 1, 9); cost = [.5, 3, 20][seed % 3]; assert total(y, *T.cpop(y, cost), cost) == pytest.approx(brute(y, cost)[0], abs=1e-6)


def test_cpop_finds_known_bends():
    y = np.interp(np.arange(60), [0, 20, 30, 59], [0, 0, 90, 90]); c, v = T.cpop(y, 10.); assert c.tolist() == [0, 20, 30, 59] and np.allclose(v, [0, 0, 90, 90], atol=1e-5) and T.steep(c, v, 30.).tolist() == [[20, 30]]


def test_same_way_lines_are_one_turn_and_other_way_two():
    c = np.array([0, 10, 20, 30, 40]); assert T.steep(c, np.array([0., 0, 30, 130, 130]), 20.).tolist() == [[10, 30]] and T.steep(c, np.array([0., 0, 50, 0, 0]), 20.).tolist() == [[10, 20], [20, 30]]


def test_rate_peaks():
    r = np.cumsum([0, .1, 1, 5, 9, 5, 1, .1, 0, 1, 2, 1, 0]); assert T.peaks(r, 60., 10.).tolist() == [[1, 6]] and T.peaks(r, 15., 10.).tolist() == [[1, 6], [8, 11]] and T.peaks(np.array([0., 9, 0, 9]), 60., 10.).tolist() == [[0, 1], [1, 2], [2, 3]]


def test_variance_spikes():
    r = np.r_[np.zeros(20), 90 * np.ones(20)]; s = T.spread(r, 5); assert s[10] == pytest.approx(0, abs=1e-6) and T.spikes(r, s, 10.).tolist() == [[18, 21]] and T.spikes(r, s, -1.).tolist() == [[18, 21]] and len(T.spikes(r, s, 10., 100.)) == 0 and len(T.spikes(np.zeros(30), T.spread(np.zeros(30), 5), -1.)) == 0


def test_mirrored_plays_get_the_same_turns():
    for seed in range(20):
        g = np.random.default_rng(seed); r = np.cumsum(g.normal(0, 4, 70) + 12 * (g.random(70) > .9)); assert all(np.array_equal(a, b) for a, b in zip(T.find_all(r - r[0]), T.find_all(r[0] - r)))


def test_find_is_find_all():
    r = np.cumsum(np.random.default_rng(1).normal(0, 4, 50)); assert all(np.array_equal(T.find(r, s), z) for s, z in zip(T.SETTINGS, T.find_all(r))) and len(T.find(r, (3, 0., 0.))) == 0


def m(t, ts, d, ds): return [z.tolist() for z in T.match(np.array(t).reshape(-1, 2), np.array(ts, float), np.array(d).reshape(-1, 2), np.array(ds, float))]


def test_matching():
    assert m([[10, 15]], [90], [[9, 17]], [80]) == [[0], [False], [False], [False], [0], [False]]
    assert m([[10, 15]], [90], [[9, 17]], [-80])[0:4] == [[-1], [False], [False], [True]]
    assert m([[10, 15]], [90], [[30, 35]], [80])[4:] == [[-1], [True]]
    z = m([[10, 30]], [90], [[10, 18], [20, 30]], [40, 50]); assert z[1] == [True] and z[5] == [False, False] and z[0] != [-1]
    z = m([[10, 15], [18, 23]], [90, 45], [[9, 24]], [135]); assert z[2] == [True, True] and sum(x >= 0 for x in z[0]) <= 1
    assert m([], [], [[3, 5]], [9])[5] == [True] and m([[3, 5]], [9], [], [])[0] == [-1]


def test_a_very_long_turn_does_not_find_a_short_one():
    assert m([[30, 32]], [90], [[0, 62]], [90])[0] == [-1]


def test_made_up_turns_have_the_planned_size_and_come_back_from_x_and_y():
    r = np.random.default_rng(3); v = np.full(130, 5.)
    for _ in range(20):
        p = T.plan(r, 3)
        if T.needs(p) > 120: continue
        d, t = T.lay(r, p, v, 4, False); assert np.allclose(d[t[:, 1]] - d[t[:, 0]], p[0]) and t[0, 0] >= 7 and (np.diff(t.ravel())[1::2] >= 3).all() and t[-1, 1] <= 126
        k, x, y = T.positions(v, d, 40.); c = curves(k, x, y); e = c["turned"] - c["turned"][0]; assert np.abs(e[-3] - d[-3]) < 3


def test_shapes_add_up_and_slow_placing():
    assert all(T.shape(k, 10).sum() == pytest.approx(1) for k in range(3)) and T.shape(2, 10)[-2:].sum() == pytest.approx(.6)
    r = np.random.default_rng(0); v = np.r_[np.linspace(5, .2, 40), np.linspace(.2, 5, 40)]; p = (np.array([90]), np.array([5]), np.array([0]), np.zeros(0, int), np.array([0, 5])); t = T.lay(r, p, v, 0, True)[1]; assert t[0, 0] <= 39 <= t[0, 1]
