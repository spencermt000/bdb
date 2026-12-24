"""Layer 4: answers worked out by hand. A piece = 5 frames of x, y, speed, direction (0 = +y, clockwise)."""
import numpy as np
import pytest

from p1 import fixed4 as F

N = {n: i for i, n in enumerate(F.NAMES)}


def piece(speeds, turns, way=0.0):
    """Positions from the 4 moves: each move is the average speed x 0.1 s, in the direction at its start."""
    s = np.asarray(speeds, float); d = way + np.r_[0, np.cumsum(turns)]; step = (s[1:] + s[:-1]) / 2 / 10; a = np.radians(d[:-1])
    return np.c_[np.r_[0, np.cumsum(step * np.sin(a))], np.r_[0, np.cumsum(step * np.cos(a))], s, d % 360][None]


def num(P):
    r = F.features(P)[0]; return lambda n: r[N[n]]


def test_straight_and_steady():
    v = num(piece([5] * 5, [0] * 4, 37)); assert [v(n) for n in F.NAMES[:4]] == pytest.approx([0] * 4, abs=1e-7); assert v("straight / actual") == pytest.approx(1); assert [v(n) for n in F.NAMES[5:10]] == pytest.approx([0] * 5, abs=1e-6)


def test_steady_curve():
    v = num(piece([5] * 5, [20] * 4, 350)); assert v("turn variation") == pytest.approx(0, abs=1e-7) and v("turn range") == pytest.approx(0, abs=1e-7) and v("net turn") == pytest.approx(80)
    assert v("sideways acceleration") == pytest.approx(5 * np.radians(20) * 10); assert v("jerk") == pytest.approx(0, abs=1e-6)
    r = np.sin(np.radians(40)) / np.sin(np.radians(10)); assert v("straight / actual") == pytest.approx(r / 4)          # 4 equal chords, 20 degrees apart
    assert v("bulge") == pytest.approx((np.sin(np.radians(30)) + np.sin(np.radians(10))) / 4)                            # the middle point, 2 chords from the start


def test_one_corner():
    v = num(piece([5] * 5, [0, 60, 0, 0])); assert v("turn variation") == pytest.approx(np.sqrt(675)); assert v("turn range") == pytest.approx(60); assert v("net turn") == pytest.approx(60)
    assert v("straight / actual") == pytest.approx(np.sqrt(12) / 4); assert v("bulge") == pytest.approx(1 / 4)          # 2 up, 2 at 60 degrees: middle point 1 move away
    b = 5 * np.radians(60) * 10; assert v("sideways acceleration") == pytest.approx(b); assert v("jerk") == pytest.approx(np.sqrt(2 * (10 * b) ** 2 / 3))


def test_zigzag():
    v = num(piece([5] * 5, [90, -90, 90, -90])); assert v("turn variation") == pytest.approx(90); assert v("turn range") == pytest.approx(180); assert v("net turn") == pytest.approx(0, abs=1e-9); assert v("straight / actual") == pytest.approx(np.sqrt(8) / 4); assert v("bulge") == pytest.approx(np.sqrt(.5) / 4)


def test_out_and_straight_back():
    v = num(piece([5] * 5, [0, 180, 0, 0])); assert v("straight / actual") == pytest.approx(0, abs=1e-12); assert v("bulge") == pytest.approx(.5); assert v("net turn") == pytest.approx(180); assert v("turn range") == pytest.approx(180)


@pytest.mark.parametrize("s", ([2, 3, 4, 5, 6], [6, 5, 4, 3, 2]))
def test_speeding_up_and_slowing_down(s):
    v = num(piece(s, [0] * 4)); assert v("speed range") == pytest.approx(4); assert v("speed variation") == pytest.approx(np.sqrt(2) / 4); assert v("acceleration range") == pytest.approx(0, abs=1e-9); assert v("jerk") == pytest.approx(0, abs=1e-6); assert v("net turn") == 0
    assert F.values(piece(s, [0] * 4))[1][0] == pytest.approx([10 if s[0] == 2 else -10] * 4)


def test_jerk_puts_forward_and_sideways_together():
    P = piece([4, 4, 5, 5, 5], [0, 0, 30, 0]); a = np.array([0, 10, 0, 0]); b = np.array([0, 0, 5 * np.radians(30) * 10, 0]); assert num(P)("jerk") == pytest.approx(np.sqrt(np.mean(np.diff(a) ** 2 + np.diff(b) ** 2)) * 10)


def test_mirror_gives_the_same_numbers():
    rng = np.random.default_rng(0)
    for t in ([0, 60, 0, 0], [180, 0, 0, 0], [10, 180, -5, 3], [0, 180, 20, 0], *rng.uniform(-170, 170, (20, 4))):
        s = rng.uniform(1, 8, 5); assert F.features(piece(s, np.asarray(t))) == pytest.approx(F.features(piece(s, -np.asarray(t))), abs=1e-9)


def test_whole_path_mirrored():
    rng = np.random.default_rng(1); x, y = np.cumsum(rng.normal(.3, .2, (2, 40)), 1); a, b = (F.features(F.cut(F.frames(np.arange(40) - 6, q, y))) for q in (x, -x)); assert len(a) == 8 and a == pytest.approx(b, abs=1e-7)


@pytest.mark.parametrize("n", range(1, 14))
@pytest.mark.parametrize("shift", (0, 1, 2, 3))
def test_every_move_once(n, shift):
    i, left = F.starts(n, shift); got = [m for a in i for m in range(a, a + 4)]; rest = list(range(n - 1 - left, n - 1)); assert got + rest == list(range(min(shift, n - 1), n - 1)); assert 0 <= left < 4


def test_neighbors_share_a_frame():
    P = F.cut(np.arange(52.).reshape(13, 4)); assert len(P) == 3 and np.array_equal(P[0, -1], P[1, 0]) and np.array_equal(P[1, -1], P[2, 0])


def test_direction_is_held_when_still():
    n = np.nan; assert F.hold(np.array([n, 10, n, n, 30, n])).tolist() == [10, 10, 10, 10, 30, 30]; assert F.hold(np.array([n, n])).tolist() == [0, 0]


def test_never_moving_breaks_nothing():
    P = F.cut(F.frames(np.arange(9), np.full(9, 3.), np.full(9, 4.))); R = F.features(P); assert np.isfinite(R[:, :10]).all() and np.isnan(R[:, 10]).all(); assert (F.beside(P)["slow_frames"] == 5).all()


def slow_sparc(v, nfft):
    """The formula written out, one sum at a time."""
    A = [abs(sum(q * np.exp(-2j * np.pi * k * i / nfft) for i, q in enumerate(v))) for k in range(nfft // 2 + 1)]; A = [a / max(A) for a in A]; k = [i for i, a in enumerate(A) if a >= .05]; a, b = k[0], k[-1]
    return -sum(np.sqrt((1 / (b - a)) ** 2 + (A[i + 1] - A[i]) ** 2) for i in range(a, b))


def test_sparc():
    rng = np.random.default_rng(2)
    for v in ([5] * 5, [0, 3, 6, 3, 0], rng.uniform(0, 8, 5)):
        assert F.sparc(v)[0] == pytest.approx(slow_sparc(v, 128)); assert F.sparc(np.array(v) * 3)[0] == pytest.approx(F.sparc(v)[0])
    v = rng.uniform(1, 8, 13); assert F.sparc(v)[0] == pytest.approx(slow_sparc(v, 256))


def test_wide_sparc_only_where_it_exists():
    P = np.random.default_rng(3).uniform(1, 5, (18, 4)); w = F.sparc_wide(P); assert np.isfinite(w).tolist() == [False, True, True, False]; assert w[1] == pytest.approx(F.sparc(P[0:13, 2])[0])


def data(n=4000, seed=0):
    rng = np.random.default_rng(seed); R = np.abs(rng.normal(size=(n, 11))) * 3; R[:, 1] = 2.5 * R[:, 0]; R[:, 4] = 1 - np.minimum(R[:, 4], 9) / 10; R[:, 10] *= -1; return R, rng.uniform(.5, 1.5, n)


def test_scaling():
    R, w = data(); sc = F.fit_scale(R, w, np.full(11, .5)); Z = F.scaled(R, sc); w = w / w.sum(); assert w @ Z == pytest.approx(np.zeros(11), abs=1e-9); assert w @ Z ** 2 == pytest.approx(np.ones(11))
    Y = R.copy(); Y[:, :4] = 1e9; assert F.scaled(Y, sc)[0, 0] == pytest.approx(Z[:, 0].max())                         # capped
    a = R[:2].copy(); a[1] = a[0]; a[1, 4] -= .1; z = F.scaled(a, sc); assert z[1, 4] > z[0, 4]                           # less straight = higher


def test_weights_add_up_to_one():
    R, w = data(); r = F.correlation(F.scaled(R, F.fit_scale(R, w, np.full(11, .5))), w); W = F.feature_weights(r); assert W["A"].sum() == pytest.approx(1) and W["B"].sum() == pytest.approx(1); assert W["B"][0] < .75 * W["B"][5]
    same = F.stretched(np.ones((1, 11)), W["B"]); assert np.sqrt((same ** 2).sum()) == pytest.approx(1) == pytest.approx(np.sqrt((F.stretched(np.ones((1, 11)), W["A"]) ** 2).sum()))


def test_splitting_rule():
    rng = np.random.default_rng(4); X = rng.normal(size=(3000, 11)) * np.sqrt(1 / 11); w = rng.uniform(.5, 2, 3000); S = F.Slicer(X, w)
    for l in F.LIMITS:
        for p in S.grow(l):
            i, c, g = S.nodes[p]; assert c == pytest.approx(np.average(X[i], axis=0, weights=w[i])); assert g == pytest.approx(np.sqrt(((X[i] - c) ** 2).sum(1))); assert w[i][g > l].sum() <= .05 * w[i].sum() + 1e-9
    C = F.make(X, w); assert len(C[.5]) > len(C[.75]) >= len(C[1.]); a, g, b, h = F.nearest(X, C[.75]); D = np.sqrt(((X[:, None] - C[.75]) ** 2).sum(-1)); assert np.array_equal(a, D.argmin(1)) and g == pytest.approx(D.min(1), abs=1e-6) and h == pytest.approx(np.sort(D, 1)[:, 1], abs=1e-6)
    n = np.bincount(a, w); assert (np.diff(n) <= 1e-9).all()                                                              # largest first


def test_kept_and_luck():
    D = np.array([[0, .4, 3], [.4, 0, 3], [3, 3, 0]]); a, b = np.array([0, 0, 1, 2]), np.array([0, 1, 1, 0]); k = F.kept(a, b, np.ones(4), D, .5); assert k["same"] == 50 and k["close"] == 75
    ab = [(i, j) for i in a for j in b]; assert k["same_luck"] == pytest.approx(100 * np.mean([i == j for i, j in ab])); assert k["close_luck"] == pytest.approx(100 * np.mean([D[i, j] <= .5 for i, j in ab]))


def test_speed_groups():
    assert F.speed_group(np.array([0, 1.99, 2, 4, 5.9, 6, 9])).tolist() == [0, 0, 1, 2, 2, 3, 3]


def test_second_calculation_agrees():
    from p1.fixed4_check import recalc
    rng = np.random.default_rng(5); x, y = 30 + np.cumsum(rng.normal(.4, .3, 60)), 20 + np.cumsum(rng.normal(0, .3, 60)); k = np.arange(60) - 7; f = F.frames(k, x, y); R = F.features(F.cut(f)); i = F.starts(len(f))[0]
    for j in range(len(i)): assert R[j] == pytest.approx(recalc(x, y, 7 + i[j], 7), abs=1e-7)
    g = np.array([727, 727, 727, 727, 728, 730, 732, 735]) / 30; h = np.array([1326, 1326, 1326, 1326, 1327, 1328, 1329, 1330]) / 30          # a rep that turns by exactly half a turn on the grid
    assert F.features(F.cut(F.frames(np.arange(8), g, h)))[0] == pytest.approx(recalc(g, h, 0, 0), abs=1e-7)
