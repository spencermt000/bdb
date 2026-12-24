import numpy as np
import pytest

from p1 import layer4v1 as V

K = np.arange(-5, 40)


def run(turn=0., speed=6., stop=False):
    """Stands before the snap, then runs right; turn = degrees per frame from frame 15 on."""
    s = np.where(K > 0, np.minimum(K * .8, speed), 0.) * (0 if stop else 1); d = 90 + np.cumsum(np.where(K > 15, turn, 0)); h = np.radians(d); return np.cumsum(s * np.sin(h)) / 10 + 30, np.cumsum(s * np.cos(h)) / 10 + 20


def test_pieces_and_columns():
    x, y = run(); A = V.cut_and_type(K, x, y, False, False); assert len(A) == 9 and A.leftover_moves.iloc[0] == 3 and (A.last_frame - A.first_frame == 4).all() and A.is_last_piece.sum() == 1
    assert A.type.between(0, 18).all() and A.games_direction_group.iloc[2:].eq(1).all() and A.combine_direction_from_his_first_direction.isna().all() and (A.combine_direction_group == 0).all() and (A.combine_type_with_direction == "").all()
    B = V.cut_and_type(K, x, y); assert B.games_direction_from_his_own_way.isna().all() and B.type.equals(A.type) and B.combine_direction_group.iloc[2:].eq(1).all()


def test_his_own_way():
    x, y = run()
    for left, defense, g in ((False, False, 1), (True, False, 5), (False, True, 5), (True, True, 1)): assert V.cut_and_type(K, x, y, left, defense).games_direction_group.iloc[4] == g
    with pytest.raises(AssertionError): V.cut_and_type(K, x, y, left=True)


def test_left_and_right_are_the_same():
    x, y = run(6.); a, b = V.cut_and_type(K, x, y), V.cut_and_type(K, x, 40 - y); assert a.type.equals(b.type) and np.allclose(a.gap_to_type, b.gap_to_type, equal_nan=True) and np.allclose(a.signed_net_turn, -b.signed_net_turn) and a.combine_type_with_direction.equals(b.combine_type_with_direction)


def test_still():
    x, y = run(stop=True); A = V.cut_and_type(K, x, y, True, True); assert A.is_still.all() and (A.type == 0).all() and (A.games_type_with_direction == "still").all() and A.gap_to_type.isna().all() and not A.is_slow_piece.any()


def test_too_short():
    x, y = run(); q = K < 3; assert len(V.cut_and_type(K[q], x[q], y[q], True, False)) == 0


def test_gaps():
    t = V.types(); assert len(t["averages"]) == 18 and V.distance(3, 3) == 0 and V.distance(0, 0) == 0 and V.distance(0, 5) == V.distance(9, 0) == t["still_gap"] and np.allclose(t["gaps_with_still"], t["gaps_with_still"].T) and len(V.FEATURES) == 6
