"""Path strategy step 3: shapes, gaps, matches, the shuffled baseline, totals and the route check."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from p1 import cutnoise, pathcut as C, pathcut_step3 as S
from tests.test_pathcut_step2 import play

Z = np.zeros(1, int)


def shape(*pts, n=S.N_PT):
    p = np.array(pts, float); P, h = C.even_points(p[:, 0], p[:, 1]); X, line, st = S.shapes(P, Z, Z, Z, np.array([len(P) - 1]), n, 0.5)
    return X[0], line[0], st[0], h * (len(P) - 1)


def cloud(n=300, seed=0):
    rng = np.random.default_rng(seed); return rng.normal(size=(n, 2 * S.N_PT)).cumsum(1), rng.integers(0, 12, n), rng.integers(0, 80, n)


def test_shape_is_free_of_place_and_direction():
    a, line, st, L = shape((0, 0), (6, 0), (6, 3)); t = 0.8; M = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    b, *_ = shape(*(np.array([(0, 0), (6, 0), (6, 3)]) @ M + 7)); n = S.N_PT
    assert np.allclose(a, b) and np.allclose([a[0], a[n], a[2 * n - 1]], 0, atol=1e-9) and abs(a[n - 1] - np.sqrt(45)) < 1e-9 and abs(line - np.sqrt(45)) < 1e-9 and abs(st - 18 / np.sqrt(45)) < 0.05


def test_mirror_and_size():
    a, _, _, la = shape((0, 0), (6, 0), (6, 3)); b, *_ = shape((0, 0), (6, 0), (6, -3)); c, _, _, lc = shape((0, 0), (12, 0), (12, 6))
    assert S.gap(a, b) < 1e-9 and S.gap(a, c) > 1 and S.gap(a / la, c / lc) < 1e-3
    assert abs(S.gap(np.r_[np.zeros(20), np.zeros(20)], np.r_[np.full(20, 3.0), np.full(20, 4.0)]) - 5) < 1e-12


def test_closed_segment_is_turned_by_its_farthest_point():
    a, line, *_ = shape((0, 0), (0, 5), (0, 0)); assert line < 0.5 and abs(a[:S.N_PT].max() - 5) < 0.3 and np.allclose(a[S.N_PT:], 0, atol=1e-6)


def test_closest_equals_brute_force_and_skips_own_player_and_play():
    X, p, g = cloud(); q = np.arange(0, 300, 7); i, d = S.closest(X, q, p, g)
    for r, a in enumerate(q):
        e = S.gap(X[a], X); e[(p == p[a]) | (g == g[a])] = np.inf; o = np.argsort(e)[:S.K]; assert np.array_equal(o, i[r]) and np.allclose(e[o], d[r])


def test_similar_candidates():
    rng = np.random.default_rng(0); n = 3000; yd, st, p, g = rng.uniform(1, 20, n), rng.uniform(0, 2, n), rng.integers(0, 50, n), rng.integers(0, 900, n); q = np.arange(100); s = S.similar(q, yd, st, p, g, 20, 1); ok = s[:, 0] >= 0
    assert 0 < ok.sum() < 101
    for a, r in zip(q[ok], s[ok]):
        assert len(set(r)) == 20 and (p[r] != p[a]).all() and (g[r] != g[a]).all() and (np.maximum(yd[r] / yd[a], yd[a] / yd[r]) <= 1.2 + 1e-9).all()
        assert ((np.abs(st[r] - st[a]) <= 0.05 + 1e-9) | (np.maximum(st[r] / st[a], st[a] / st[r]) <= 1.2 + 1e-9)).all()


def test_shuffle_keeps_lengths():
    rng = np.random.default_rng(0); T = []
    for k in range(400):
        b = np.r_[0, np.cumsum(rng.integers(10, 90, rng.integers(1, 7)))]; T.append(pd.DataFrame({"play": k, "i0": b[:-1], "i1": b[1:]}))
    T = pd.concat(T, ignore_index=True); f = lambda t: (t.i1 - t.i0).groupby(t.play).apply(sorted).tolist()
    for differ in (False, True):
        R = S.shuffle(T, np.random.default_rng(1), differ); same_first = (R.i0 == T.i0).groupby(T.play).all(); many = T.groupby("play").size() > 1
        assert f(R) == f(T) and (R.groupby("play").i0.first() == 0).all() and (R.groupby("play").i1.last() == T.groupby("play").i1.last()).all()
        assert (R.i0.to_numpy()[1:] == R.i1.to_numpy()[:-1])[R.play.to_numpy()[1:] == R.play.to_numpy()[:-1]].all()
        assert same_first[many].mean() < 0.03 if differ else same_first[many].mean() > 0.1


def test_totals_weigh_positions_equally():
    g = np.array(["WR"] * 90 + ["TE", "DB", "EDGE", "DL", "OL", "LB"] * 2); p = np.arange(len(g)); B = S.Boot(p, g, n=50)
    R = pd.DataFrame({"player": p, "v": np.where(g == "WR", 6.0, np.where(g == "LB", 1000.0, 0.0)), "o": 2.0}); m = B.mean(R, "v")
    assert m["all"][0] == 1 and m["LB"][0] == 1000 and np.allclose(m["all"], 1) and B.ratio(R, "v", "o")["all"][0] == 50


def test_mix_matching():
    rng = np.random.default_rng(0); f = lambda n, a: pd.DataFrame({"g": rng.choice(["WR", "OL"], n), "yd": rng.uniform(1, a, n), "stray": rng.uniform(0, 1, n), "sim close real yards": 1.0})
    R, B = f(4000, 10), f(4000, 20); a, b, _ = S.match_mix(R, B); assert abs(np.average(R.yd, weights=a) - np.average(B.yd, weights=b)) < 1.2 < abs(R.yd.mean() - B.yd.mean())


def test_noise_yardstick_is_zero_without_noise(monkeypatch):
    monkeypatch.setattr(cutnoise, "add_tracking_noise", lambda x, y, nm, m, r: (x, y)); S._init(None); tr = play(3); P = C.path(tr); h = P["h"]; b = np.array([0, 40, 90, len(P["P"]) - 1])
    out, y = S.w_noise((tr, b[:-1] * h, b[1:] * h, 20.0)); X, _, _ = S.shapes(P["P"], Z, np.zeros(3, int), b[:-1], b[1:], S.N_PT, 0.5)
    assert S.gap(X, out[:, :-1]).max() < 0.02 and np.allclose(out[:, -1], np.diff(b) * h) and 0 < y < b[-1] * h


@pytest.mark.parametrize("joined", [False, True])
def test_routes_count_each_play_once_and_find_a_planted_route(joined):
    rng = np.random.default_rng(0); F, off, T, lab = [], [0], [], []
    for k in range(120):
        r = k % 3; lab.append(r); e = [(9, 5), (9, 0.01), (5, 5)][r]; P, h = C.even_points(np.array([0, 4, 6, 6 + e[0]]) * 1.0, np.array([0, 2 * (r == 0), 4 * (r == 2), e[1]]) + rng.normal(0, .05, 4)); F.append(P); off.append(off[-1] + len(P))
        n = len(P) - 1; b = [0, n // 3, 2 * n // 3, n]; T.append(pd.DataFrame({"play": k, "i0": b[:-1], "i1": b[1:], "last": [False, False, True]}))
    D = SimpleNamespace(F=np.concatenate(F), off=np.array(off), h=np.full(120, 0.1), player=np.arange(120) // 4, game=np.arange(120)); T = pd.concat(T, ignore_index=True); lab = np.array(lab)
    R, null = S.route_table(D, T, np.full(120, 99.0), "real yards", joined, lab); assert len(R) == (120 if joined else 240) and R.share.mean() > 0.9 and abs(R.chance.mean() - 1 / 3) < 0.02 and abs(null.mean()) < 0.03
    assert S.route_table(D, T, np.full(120, 0.0), "real yards", joined, lab) is None


def test_pca_keeps_mirrored_pairs():
    X, *_ = cloud(); Y, v = S.pca(X, np.full(300, 1 / 300)); assert Y.shape == (600, 3) and abs(v.sum() - 1) < 1e-9 and (np.diff(v) <= 1e-9).all()
