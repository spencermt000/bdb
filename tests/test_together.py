"""All three layers on the same frames: cuts to frames, moments, slowdowns and the rule for turns."""
import numpy as np

from p1 import together as G, together_view as W
from p1.speedfix import cut


def test_reach_with_a_stop():
    s = np.array([0., 1, 2, 2, 2, 2, 2, 3, 4]); assert G.reach(s, [.5, 1, 2, 2.1, 3, 4]).tolist() == [1, 1, 2, 7, 7, 8]       # at the stop: when he arrives; past it: when he has left


def test_path_cut_never_inside_a_stop():
    x = np.r_[np.linspace(0, 5, 11), np.full(12, 5.), 5 + np.zeros(10)]; y = np.r_[np.zeros(23), np.linspace(.5, 5, 10)]; L = G.path_layer(np.arange(len(x)), x, y, .44); assert len(L["frame"]) == 3 and L["frame"][1] > 22 and np.all(np.diff(L["yards"]) >= 0); t, flip = G.path_types(L); assert len(t) == 2 and (t >= 1).all() and (t <= 181).all()


def test_moments():
    c = [np.array([10]), np.array([12, 30]), np.array([13, 31])]; t = G.tally(c); assert t[1 | 2] == 1 and t[4] == 1 and t[2 | 4] == 1 and t.sum() == 3        # 13 is 3 after 10: a new moment
    assert G.tally([np.array([5]), np.array([5]), np.array([7])])[7] == 1; assert G.tally([np.zeros(0, int)] * 3).sum() == 0


def test_chance():
    c = [np.array([10]), np.array([20]), np.array([30])]; a, b = G.chance(c, 0, 1000, 1, 4000); assert abs(a.sum() - 3) < .05 and abs(b.sum() - 3) < .05; assert a[3] + a[5] + a[6] < .05
    a, b = G.chance([np.array([1]), np.array([1]), np.array([1])], 0, 4, 1); np.testing.assert_allclose((a[7], b[7]), 1); assert G.chance([np.zeros(0, int)] * 3, 0, 9, 1)[0].sum() == 0


def play(*knots):
    f, v = zip(*knots); return np.interp(np.arange(f[-1] + 1), f, v)


def slow(s): return G.slowdowns(s, np.r_[0, cut(s), len(s) - 1])


def test_slowdowns():
    s = play((0, 0), (20, 6), (30, 2), (45, 7)); D = slow(s); assert D.tolist() == [[20, 30, 30]]
    assert slow(play((0, 6), (10, 2), (20, 6))).tolist() == [[0, 10, 10]]; assert slow(play((0, 0), (20, 6), (30, 2))).tolist() == [[20, 30, -1]]; assert slow(play((0, 0), (20, 6))).tolist() == []; assert slow(play((0, 5), (20, 1))).tolist() == [[0, 20, -1]]
    D = slow(play((0, 0), (10, 5), (20, 1), (30, 1.05), (40, 6))); assert D[0, :2].tolist() == [10, 20] and D[0, 2] == 30          # stays slow, then goes


def group(s, a, b, **k): return G.sort_turn(s, slow(s), a, b, **k)[0]


def test_groups():
    s = play((0, 0), (20, 6), (30, 2), (50, 7))
    assert group(s, 25, 32) == G.BEFORE and group(s, 31, 36) == G.BEFORE       # its lowest point is within 0.2 s of the start
    assert group(s, 33, 40) == G.NEVER                                         # speeding up for 0.3 s already
    assert group(s, 22, 30) == G.DURING and group(s, 23, 30) == G.BEFORE       # 0.2 s = the same time
    assert group(s, 10, 25) == G.DURING and group(s, 10, 21) == G.UNCLEAR and group(s, 5, 17) == G.NEVER
    assert group(play((0, 6), (10, 2), (20, 6)), 1, 8) == G.UNCLEAR and group(play((0, 6), (10, 2), (20, 6)), 4, 8) == G.BEFORE


def test_two_slowdowns():
    s = play((0, 0), (10, 6), (20, 1), (30, 5), (40, 3), (50, 6)); assert group(s, 15, 45) == G.BEFORE and group(s, 15, 45, last=True) == G.DURING; assert G.sort_turn(s, slow(s), 15, 45)[2] == 2


def test_places():
    s = play((0, 1), (20, 6), (30, 2), (50, 7)); D = slow(s); a = G.places(s, D, 25, 30, 0, False, False); b = np.zeros(4)
    for i in range(11, len(s) - 1 - 5): b[G.sort_turn(s, D, i, i + 5)[0]] += 1
    np.testing.assert_array_equal(a, b); assert G.places(s, D, 25, 30, 0, True, False).sum() == 11 and G.places(s, D, 25, 30, 0, False, True).sum() == 0; z = G.places(s, D, 25, 30, 0, False, False, .3); assert 0 < z.sum() < 8 and z[G.BEFORE] < z.sum()


def test_even_turn_and_corner():
    k, x, y, a, b = G.even_turn(5., 90., 10); np.testing.assert_allclose(np.hypot(np.diff(x), np.diff(y)), .5); assert abs(x[a]) < 1e-9 and abs(y[-1] - y[b]) < 1e-9 and x[-1] > x[b]
    P = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [3, 2.]]); assert G.corner(P, 0, 5) == 3


def test_a_record_and_the_page(tmp_path):
    x = np.r_[np.linspace(0, 8, 25), np.full(15, 8.)]; y = np.r_[np.zeros(25), np.linspace(.4, 8, 15)]; t = {"data": "combine", "id": 1, "player": 1, "position": "WR", "k": np.arange(40), "x": x, "y": y, "left": None, "defense": None, "drill": "MADE_UP", "route": ""}; D = W.record(t, "Made up", W.label(t))
    assert D["n"] == len(D["x"]) == len(D["speed"]) == len(D["yards"]) == len(D["total"]) == 40 and all(p["b"] <= 39 for l in ("path", "speed_", "angle") for p in D[l]) and D["speed_"][-1]["b"] == 39 and D["angle"][-1]["marks"][-1] == "cut off by the end"
    p = W.build([D], tmp_path / "v.html").read_text(); assert "/*DATA*/" not in p and "http" not in p.replace("http://www.w3.org/2000/svg", "")
