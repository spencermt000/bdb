"""v3.0 features: small windows worked out by hand."""
import numpy as np
import pytest

from p1 import feat3_setup as S


def go(speed, turn=(0, 0, 0, 0), way=0., kg=100., off=0.):
    """5 or more frames. Every step has the move's average speed and the direction of its later frame. way: clockwise from +y."""
    s = np.asarray(speed, float); d = way + np.r_[0, np.cumsum(turn)]; v = (s[1:] + s[:-1]) / 20; a = np.radians(d[1:]); x, y = np.r_[0, np.cumsum(v * np.sin(a))], np.r_[0, np.cumsum(v * np.cos(a))]; f = np.c_[x, y, s, d % 360]
    first, V, _ = S.measure(f, f[:, :2] + [off, 0], kg); return first, [dict(zip((n.split()[0] for n in S.NAMES), r)) for r in V]


def near(o, **k):
    for n, v in k.items(): assert o[n[1:]] == pytest.approx(v, abs=1e-9, nan_ok=True), n


def test_the_list():
    assert len(S.NAMES) == 47 == len(set(S.COL)) and S.COL["27"] == "27 bulge"
    numbers = {int(n.rstrip("ab")) for n in S.COL} - {58}; assert len(numbers) == 45 and numbers == {*range(1, 30), 32, *range(34, 45), 53, 59, 60, 66}


def test_steady_run():
    first, (o,) = go([5] * 5, off=.03); assert first.tolist() == [0]
    near(o, f1=5, f6=2, f7=100, f8=0, f9=0, f10=0, f11=0, f12=0, f16=0, f18=0, f20=0, f23=0, f25=0, f27=0, f28=2, f29=1, f36=0, f40=500, f41a=0, f53=1, f59=0, f60=0, f66=.03, f58=0)
    assert all(np.isnan(o[n]) for n in ("26", "32", "38", "39", "42", "43", "44"))


def test_speeding_up_and_braking():
    o = go([2, 3, 5, 6, 6])[1][0]; near(o, f2=2, f3=6, f4=6, f5=2, f9=4, f10=200, f11=4, f13=4, f14=20, f15=0, f16=0, f17=2, f18=np.sqrt((100 ** 2 + 100 ** 2 + 100 ** 2) / 3), f7=100 * 4.4 / 5, f41a=80, f41b=8000, f44=1, f42=np.nan, f38=0)
    o = go([6, 5, 2, 3, 6])[1][0]; near(o, f9=0, f13=8, f14=30, f15=30, f16=-3 - 0 + -1, f17=-4 - 4, f42=2, f44=3, f41a=45 * 3)          # powers -55, -105, 25, 135
    near(go([4, 5, 7, 5, 4])[1][0], f16=3); near(go([4, 3, 4, 6, 4])[1][0], f16=2)                                                    # above by 2, below by 1


def test_top_speed_is_from_that_play_and_held_for_3_frames():
    assert S.held(np.array([1, 9, 2, 3, 4, 3.])) == 3 and S.held(np.array([5, 5, 6, 7, 8.])) == 6
    _, O = go([1, 1, 1, 1, 1, 4, 4, 4], turn=[0] * 7); near(O[0], f7=25); near(O[3], f7=100 * 2.8 / 4)
    s = [.3, .3, .6, .3, .3]; o = go(s)[1][0]; near(o, f7=np.nan, f8=.8)                                                              # not still, but never 0.5 for 3 frames
    near(go([.5] * 5)[1][0], f7=100, f10=0)


def test_turns():
    o = go([5] * 5, (10, 20, 30, 20))[1][0]; near(o, f19=80, f20=80, f21=80, f22=30, f23=40, f24=20, f25=0, f26=1, f38=1, f39=0, f43=3, f34=5 * np.radians(20) * 10, f35=5 * np.radians(30) * 10)
    o = go([5, 5, 5, 5, 4], (10, -20, 1.9, 10))[1][0]; near(o, f19=1.9, f21=41.9, f25=2, f26=1.9 / 41.9, f39=1 / 41.9, f43=2, f24=11.9 - 10)
    near(go([5] * 5, (10, 1, -1, 10))[1][0], f25=0); near(go([5] * 5, (1, 1, 1, 1))[1][0], f26=np.nan, f39=np.nan, f43=np.nan); near(go([5] * 5, (10, -10, 10, -10), way=355)[1][0], f19=0, f25=3)


def test_path_and_start():
    f = np.array([[0, 0, 5, 0], [0, 1, 5, 0], [0, 2, 5, 45], [1, 2, 5, 90], [2, 2, 5, 90.]]); o = dict(zip((n.split()[0] for n in S.NAMES), S.measure(f, f[:, :2], 1)[1][0])); near(o, f6=4, f28=np.sqrt(8), f27=np.sqrt(2) / 4, f32=.5, f29=np.sqrt(8) / 4, f53=np.sqrt(8) / 4)
    y = np.r_[0, 1, 2, 3, 4, 3, 2, 1, 0]; f = np.c_[0 * y, y, 0 * y + 5, np.r_[[0] * 5, [180] * 4]].astype(float); first, V, _ = S.measure(f, f[:, :2], 1); o = dict(zip((n.split()[0] for n in S.NAMES), V[4])); assert first.tolist() == [0, 1, 2, 3, 4]; near(o, f53=-1, f59=4, f60=4, f58=.4)
    assert V[2, S.NAMES.index(S.COL["28"])] == 0 and V[2, S.NAMES.index(S.COL["29"])] == 0


def test_hardly_moving():
    o = go([.4, .4, .6, .4, .4])[1][0]; near(o, f8=.8, f6=.18, f23=np.nan, f27=np.nan, f29=np.nan, f32=np.nan, f53=np.nan, f10=np.nan)
    assert len(go([5] * 4, (0, 0, 0))[0]) == 0


def test_a_mirrored_play_is_the_same():
    r = np.random.default_rng(3); x, y = np.cumsum(r.normal(.3, .3, 60)), np.cumsum(r.normal(0, .4, 60)); k = np.arange(60) - 10; i, a, _ = S.play(k, x, y, 90); _, b, _ = S.play(k, -x, y, 90); j = S.NAMES.index(S.COL["19"]); b[:, j] *= -1; assert len(i) == 46; np.testing.assert_allclose(a, b, atol=1e-8)


def test_the_first_of_two_equal_ones_counts():
    assert S.first_largest(np.array([[1, 3, 3 + 1e-13, 0], [0, 0, 0, 0], [1, 2, 2.1, 0]])).tolist() == [1, 0, 2]
    near(go([5, 4, 3, 2, 2])[1][0], f42=1, f44=4); near(go([5] * 5, (3, -9, 9, 1))[1][0], f43=2)
