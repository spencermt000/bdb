"""Grid B at 15 degrees, x1.5: squares, moved squares, types."""
import numpy as np
import pytest

from p1 import turntypes as K, turnv1 as G
from .test_turntypes import cloud

V, g, s = cloud()


def test_same_as_grid_b():
    v = ("B", 15., 1.5); C = K.make(v, V, g, s); t = G.make(V, g, s); np.testing.assert_allclose(G.middle(t), C); lab, ok = G.give(V, t); assert ok.all() and np.array_equal(lab, K.give(v, V, C)[0])
    few = C[:9]; W = np.r_[V, [[250., 1800.]]]; a, b = G.give(W, t[:9]), K.give(v, W, few); assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_moved_lines():
    ea, ma, es, ms = G.lines((70., 100.)); np.testing.assert_allclose(es[:5], [0, 20, 45, 101.25, 227.8125][:len(es[:5])]); np.testing.assert_allclose(ms[:3], [10, 30, 67.5]); np.testing.assert_allclose(ea[:3], [0, 30, 60]); np.testing.assert_allclose(ma[:3], [15, 45, 75])
    ea, ma, es, ms = G.lines((70., 100.), (1, 1)); np.testing.assert_allclose(ea[:3], [0, 15, 45]); np.testing.assert_allclose(ma[:3], [0, 30, 60]); np.testing.assert_allclose(es[:4], [0, 10, 30, 67.5]); np.testing.assert_allclose(ms[:4], [0, 20, 45, 101.25])


@pytest.mark.parametrize("name", G.SHIFTS)
def test_every_piece_fits_its_square(name):
    h = G.SHIFTS[name]; W = np.r_[V, [[0., 0.], [15., 10.], [30., 20.], [29.999, 1900.]]]; q = G.square(W, h); assert (q >= 0).all() and K.fits(W, G.middle(q, h), 15., 1.5).all(); t = G.make(W[:len(V)], g, s, h); assert G.give(V, t, h)[1].all()


def test_square_doesnt_depend_on_the_others():
    for h in G.SHIFTS.values(): assert np.array_equal(G.square(V, h)[:50], np.concatenate([G.square(v[None], h) for v in V[:50]]))


def test_apart():
    assert G.apart([[0, 0], [0, 0], [2, 3]], [[0, 0], [1, 1], [2, 5]]).tolist() == [0, 1, 2]


def play(turns=(0, 90), n=25, speed=.7, up=0.):
    """Straight, then a turn of 5 frames, then straight. Starts 5 frames before the snap, along +x plus up."""
    d = np.r_[np.full(n, turns[0]), np.linspace(turns[0], turns[1], 7)[1:-1], np.full(n, turns[1])] + up; a = np.radians(d); return np.arange(len(d)) - 5, 40 + np.cumsum(speed * np.cos(a)), 25 + np.cumsum(speed * np.sin(a))


T48 = G.make(V, g, s); D = list(G.DIRECTIONS)


def test_cut_and_type():
    k, x, y = play(); Z = G.cut_and_type(k, x, y, False, False, T48); assert Z.piece.tolist() == list(range(1, len(Z) + 1)) and (Z.pieces == len(Z)).all(); assert Z.first_frame.iloc[0] == 0 and Z.last_frame.iloc[-1] == k[-1] and (Z.first_frame.to_numpy()[1:] == Z.last_frame.to_numpy()[:-1]).all()
    assert abs(Z.amount_turned.sum() - 90) < 3 and Z.amount_turned.max() > 45; assert Z.cut_off_by_the_end.tolist() == [False] * (len(Z) - 1) + [True]; assert Z.is_start_piece.iloc[0] and not Z.is_slow_piece.any()
    assert Z[D[0]].iloc[0] < 1 and abs(Z[D[1]].iloc[-1] - 90) < 1 and Z[D[2:]].isna().all().all()
    assert np.array_equal(Z.type - 1, G.give(Z[["amount_turned", "slope"]].to_numpy(), T48)[0]); assert (T48[Z.type - 1] == Z[["row", "column"]].to_numpy()).all()


def test_mirrored_and_turned_plays_get_the_same_types():
    k, x, y = play(); A = G.cut_and_type(k, x, y, False, False, T48); B = G.cut_and_type(k, x, 53.3 - y, False, False, T48); same = [c for c in A if c != "side"]; np.testing.assert_allclose(A[same].to_numpy(float), B[same].to_numpy(float), atol=1e-6); assert (A.side != B.side).all()
    C = G.cut_and_type(k, 120 - x, 53.3 - y, True, False, T48); np.testing.assert_allclose(A[same].to_numpy(float), C[same].to_numpy(float), atol=1e-6)      # the same play to the left
    E = G.cut_and_type(k, x, y, False, True, T48); np.testing.assert_allclose(E[D[0]], 180 - A[D[0]], atol=1e-6); assert E.type.tolist() == A.type.tolist()   # on defense: other direction, same types


def test_combine_direction_stays_apart():
    k, x, y = play(up=40.); q = k >= 0; Z = G.cut_and_type(k[q], x[q], y[q], t=T48); assert Z[D[:2]].isna().all().all() and Z[D[2]].iloc[0] < 1 and abs(Z[D[3]].iloc[-1] - 90) < 1
    with pytest.raises(AssertionError): G.cut_and_type(k, x, y, left=True, t=T48)


def test_never_moves():
    Z = G.cut_and_type(np.arange(30), np.full(30, 10.), np.full(30, 20.), t=T48); assert len(Z) == 0 and "type" in Z


def test_distance():
    t = np.array([[0, 0], [1, 1], [0, 3]]); a, r, c = G.distance([1, 1, 2], [2, 3, 3], t); assert a.tolist() == [1, 3, 2] and r.tolist() == [1, 0, 1] and c.tolist() == [1, 3, 2]
