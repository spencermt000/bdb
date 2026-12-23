"""Path strategy step 2: finding the same place again, random cuts and scoring."""
import numpy as np
import pytest

from p1 import pathcut as C, pathcut_step2 as T

NM0 = {"phi1": 1.01, "phi2": -0.208, "sd": 0.0}
V = {"E": 0.47, "D yards": 0.138, "C yards": 0.076}


def play(seed=0, n=80, k0=10, stop=None):
    rng = np.random.default_rng(seed); t = np.arange(n) * 0.1
    v = 4 + 2 * np.sin(1.3 * t + rng.uniform(0, 6)); h = np.cumsum(rng.normal(0, 0.1, n)) + 1.5 * np.sin(1.1 * t)
    if stop:
        v[stop[0]:stop[1]] = 0
    return {"kind": "game", "id": seed, "nfl_id": 1, "pos_group": "WR", "split": "fold0", "x": np.cumsum(v * np.cos(h)) * 0.1, "y": np.cumsum(v * np.sin(h)) * 0.1, "k": np.arange(n) - k0}


def at(P, h, y):
    s = np.arange(len(P)) * h
    return np.c_[np.interp(y, s, P[:, 0]), np.interp(y, s, P[:, 1])]


@pytest.mark.parametrize("stop", [None, (30, 45)])
def test_frame_yards_agrees_with_path(stop):
    tr = play(stop=stop); p = C.path(tr); k, s, (q, _, _) = C.frame_yards(tr)
    e = C.even_points(*C.frame_yards(tr)[2][1:]); assert np.array_equal(e[0], p["P"]) and e[1] == p["h"]
    assert k[0] == 0 and len(k) == len(s) and abs(s[-1] - (len(p["P"]) - 1) * p["h"]) < 1e-9 and (np.diff(s) >= 0).all() and s[-1] == q[-1]
    if stop:
        assert (np.diff(s) == 0).sum() >= 10


@pytest.mark.parametrize("stop", [None, (30, 45)])
@pytest.mark.parametrize("seed", range(4))
def test_same_place(seed, stop):
    """A spot on the changed play and the place it maps to on the original are the same spot on the field."""
    tr = play(seed, stop=stop); p = C.path(tr); ch = T.changed(tr, C.frame_yards(tr), np.random.default_rng(seed), NM0)
    for c, (P, h, back, lo, hi) in ch.items():
        L = (len(P) - 1) * h; y = np.linspace(0, L, 60); d = np.hypot(*(at(P, h, y) - at(p["P"], p["h"], back(y))).T)
        assert d.max() < (0.3 if "20%" in c else 0.06), c
        assert abs(back(np.array([0.0]))[0] - lo) < 1e-6 and abs(back(np.array([L]))[0] - hi) < 1e-6


def test_no_change_finds_every_cut_exactly(monkeypatch):
    monkeypatch.setattr(T.cutnoise, "add_tracking_noise", lambda x, y, nm, mult, rng: (x, y))
    for seed in range(6):
        tr = play(seed, stop=(30, 45)); p = C.path(tr); P, h, back, lo, hi = T.changed(tr, C.frame_yards(tr), np.random.default_rng(0), NM0)["noise 1x"]
        for m, v in V.items():
            a, b = C.cut(p["P"], p["h"], m, v) * p["h"], back(C.cut(P, h, m, v) * h)
            assert len(a) == len(b) and np.allclose(a, b, atol=1e-9)


def test_removals():
    tr = play(1); fy = C.frame_yards(tr); L = fy[1][-1]
    for i in range(20):
        ch = T.changed(tr, fy, np.random.default_rng(i), NM0)
        assert 0 <= ch["first 0-2 yd removed"][3] <= 2 and ch["first 0-2 yd removed"][4] == L
        assert 0 <= L - ch["last 0-2 yd removed"][4] <= 2 and abs(ch["last third removed"][4] - 2 * L / 3) < 1e-9


def test_forward_method_ignores_the_end():
    for seed in range(8):
        tr = play(seed); p = C.path(tr); P, h, back, lo, hi = T.changed(tr, C.frame_yards(tr), np.random.default_rng(0), NM0)["last third removed"]
        a = C.cut(p["P"], p["h"], "C yards", 0.439) * p["h"]; b = back(C.cut(P, h, "C yards", 0.439) * h)
        assert (T.nearest(a[a < hi - 0.3], b) <= 0.3).all()


@pytest.mark.parametrize("m", T.METHODS)
def test_random_cuts(m):
    r = T.random_cuts(5, 12.0, m, np.random.default_rng(0), 500)
    assert r.shape == (500, 5) and (r[:, 0] >= 1).all() and (np.diff(r) >= 1 - 1e-9).all() and r.max() <= (12 if m == "C yards" else 11) + 1e-9
    assert T.random_cuts(0, 12.0, m, np.random.default_rng(0)).shape == (T.DRAWS, 0)


def test_score_by_hand():
    z = T.score(np.array([1.0, 4.0, 8.0]), np.array([4.4, 6.0]), np.array([[4.0, 8.2], [2.0, 5.0]]), 2.0, 10.0)
    assert z["keep"].tolist() == [False, True, True] and np.allclose(z["dist"], [0.4, 2.0])
    assert np.allclose(z["rand_hit"], [0.5, 0.5]) and np.allclose(z["rand_dist"], [0, 0.2]) and z["new"] == 1 and z["rand_new"] == 1.0
    e = T.score(np.array([3.0]), np.array([]), np.zeros((20, 0)), 0, 9)
    assert np.isinf(e["dist"][0]) and e["rand_hit"][0] == 0 and e["new"] == 0 and e["rand_new"] == 0
    assert len(T.score(np.array([]), np.array([2.0]), np.full((20, 1), 2.0), 0, 9)["dist"]) == 0


def test_turn():
    assert np.allclose(C.turn_deg([3, 3, 3, 1], [4, 4, 4, 10], [7, 5, 1, np.sqrt(101)]), [0, 90, 180, 90])
    assert np.isnan(C.turn_deg([0.0], [4.0], [4.0]))[0]


def test_smooth_rate():
    x = np.random.default_rng(0).uniform(0, 180, 40000); f, _ = T.smooth_rate(x, x / 180, [60, 90, 120])
    assert np.allclose(f, [60 / 180, 0.5, 120 / 180], atol=0.01)


def test_crop_too_short():
    s = np.array([0.0, 1.0]); assert C.crop((s, s, s * 0), 0.0, -0.5) is None
