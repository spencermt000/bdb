"""T2: the merge rule worked out by hand on small tables, and the numbers behind it."""
import numpy as np
import pytest

from p1 import phase2_combinations as T
from p1.common import load_config


def line(n, limit=1):
    d = np.abs(np.arange(n)[:, None] - np.arange(n)); return d <= limit, (d / limit).astype(np.float32)


C4, G4 = zip(*[line(6)] * 4)


def test_merge_by_hand():
    """Close = at most 1 apart in all four. In order: (2,2,2,2) starts type 0. (3,2,1,2) is close to it. (4,2,2,2) is 2 away in the first layer: type 1. (3,3,3,3) is close to both: joins the more common one, type 0. (4,2,2,4): type 2."""
    X = np.array([[2, 2, 2, 2], [3, 2, 1, 2], [4, 2, 2, 2], [3, 3, 3, 3], [4, 2, 2, 4]]); lab, first = T.merge(X, *C4); assert lab.tolist() == [0, 0, 1, 0, 2] and first.tolist() == [0, 2, 4]


def test_close_to_a_member_is_not_enough():
    """0, 1, 2 in a row: 2 is close to 1, but 1 is only a member of 0's type, so 2 starts its own."""
    X = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]]); assert T.merge(X, *C4)[0].tolist() == [0, 0, 1]


def test_place():
    F = np.array([[0, 0, 0, 0], [2, 0, 0, 0]]); lab, ok, m, a, b = T.place(np.array([[1, 0, 0, 0], [5, 0, 0, 0], [0, 0, 0, 0]]), F, *C4, *G4); assert lab.tolist() == [0, 1, 0] and ok.tolist() == [True, False, True] and m.tolist() == [2, 0, 1]; np.testing.assert_allclose(a, [1, 3, 0]); np.testing.assert_allclose(b, [1, 5, 2])


def test_nearest_group_is_the_average_over_members():
    Y = np.array([[0, 0, 0, 0], [2, 0, 0, 0], [5, 0, 0, 0]]); l, a, b = T.nearest_group(np.array([[3, 0, 0, 0]]), Y, np.array([0, 0, 1]), 2, *G4); assert l[0] == 0 or a[0] == b[0]; assert (a[0], b[0]) == (2, 2); assert T.nearest_group(np.array([[4, 0, 0, 0]]), Y, np.array([0, 0, 1]), 2, *G4)[0][0] == 1


def test_code_and_back():
    X = np.array([[0, 0, 0, 0], [180, 155, 48, 18], [7, 100, 3, 11]]); assert (T.back(T.code(X)) == X).all() and len(set(T.code(X))) == 3


def test_half_of():
    assert T.half_of(np.array([10, 20, 30, 40]), np.array([1, 5, 3, 1])).tolist() == [20]; assert T.half_of(np.array([10, 20, 30]), np.array([2, 2, 2])).tolist() == [10, 20]


def test_sizes():
    s = T.sizes(np.array([0, 0, 0, 1, 2]), np.ones(5)); assert s["types used"] == 3 and s["types for 50% of frames"] == 1 and s["types for 90%"] == 3 and s["largest, %"] == pytest.approx(60)


def test_held_and_still_are_close_only_to_themselves():
    c, g = T.tables(load_config(), np.ones(48)); assert c[2][T.HELD].sum() == 1 and c[3][0].sum() == 1 and all(np.diag(x).all() for x in c) and all((x == x.T).all() for x in c); assert g[2][T.HELD, 0] > 0 and [len(x) for x in c] == T.SIZES.tolist()
