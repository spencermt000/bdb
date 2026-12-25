"""Phase 2, D12, on cases worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from p1 import phase2_cost as D


def test_cost_of_a_slowdown():
    v = np.r_[np.full(10, 6.), 5, 4, 3, 4, 5, 6, np.full(20, 6.)]; n = len(v); t = np.repeat([1, 2, 3, 4, 5, 6, 7, 8, 9], 4)[:n]; dip = t == 3; turned = np.r_[np.zeros(11), np.full(n - 11, 200.)]; am = np.zeros(n); am[10] = 200; E = D.costs(v, turned, am, t, dip)
    assert np.isnan(E[4]).all() and np.isnan(E[n - 10]).all() and np.isfinite(E[5]).all() and np.isfinite(E[n - 11]).all()
    e = E[10]; assert e[0] == 3 and e[1] == 5 and e[2] == 0 and e[3] == 5 and e[4] == 100 and e[5] == 200 and e[6] == 160 and e[7] == 6      # frames 5 to 20: types 2 to 6; back at 5.4 or more at frame 15


def test_recover():
    v = np.full(40, 5.); assert D.recover(v, 10) == (0, 0)
    v[12:] = 2; assert D.recover(v, 10) == (20, 100) and np.isnan(D.recover(v, 25)[0]) == False
    w = np.full(28, 5.); w[12:] = 2; assert np.isnan(D.recover(w, 10)[0])                       # the play ends before 2 s
    v = np.linspace(2, 6, 40); assert D.recover(v, 10) == (0, 0) and D.costs(v, np.zeros(40), np.zeros(40), np.zeros(40, int), np.zeros(40, bool))[10, 0] < 0


def test_changes_keep_only_new_types_in_the_same_play():
    P = pd.DataFrame({"data": "games", "layer": "path", "id": [1, 1, 1, 1, 2], "first_frame": [0, 5, 9, 15, 0], "last_frame": [5, 9, 15, 20, 9], "type": [3, 3, 4, 5, 6], "cut_off": [False, False, False, True, True]}); C = D.changes(P); assert C[["from", "to", "frame", "cut_off"]].values.tolist() == [[3, 4, 9, False], [4, 5, 15, True]]


def test_usual_and_speed_going_in():
    V = np.array([[1.], [3], [np.nan], [10]]); u = D.usual(V, np.array(["a", "a", "a", "b"]), np.array([1, 2, 3, 4]), 2); assert u[:2, 0].tolist() == [-1, 1] and np.isnan(u[2:, 0]).all()
    r = np.random.default_rng(1); s = r.normal(size=300); g = np.repeat(["a", "b"], 150); v = np.where(g == "a", 2 * s, -s); v = D.usual(v[:, None], g, np.arange(300), 2); assert np.abs(D.without_speed(v, s, g)).max() < 1e-9


@pytest.mark.parametrize("own, want", [(1., .5), (0., 0.)])
def test_halves_find_a_steady_player(own, want):
    r = np.random.default_rng(2); n, g = 600, 8; who, unit = np.repeat(np.arange(n), g * 2), np.tile(np.repeat(np.arange(g), 2), n); z = own * r.normal(size=n)[who] + np.sqrt(8) * r.normal(size=len(who)); c, k = D.halves(z[:, None], who, unit, np.ones((1, n)), r); assert k == n and c[0, 0] == pytest.approx(want, abs=.08)      # 8 cuts per half: 1 / (1 + 8/8)


def test_shuffles_and_other_plays():
    r = np.random.default_rng(3); who, unit, pos = np.repeat([0, 1, 2, 3], 6), np.tile([0, 0, 1, 1, 2, 2], 4), np.repeat(["A", "A", "B", "B"], 6)
    for _ in range(20):
        w = D.shuffle_inside(who, unit, pos, r); assert set(w[:12]) <= {0, 1} and set(w[12:]) <= {2, 3} and all(w[i] == w[i + 1] for i in range(0, 24, 2))
    o = D.same_clock(np.array([0, 1]), np.array([10, 30]), np.array(["g", "g", "g", "h"]), np.array([1, 2, 2, 3]), np.array([50, 50, 25, 50]), r); assert set(o[0]) <= {1, 2} and set(o[1]) == {0}


def test_corr():
    r = np.random.default_rng(4); a, b = r.normal(size=(30, 2)), r.normal(size=(30, 2)); c = D.corr(a, b, np.ones((1, 30))); assert c[0].tolist() == pytest.approx([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in (0, 1)])
