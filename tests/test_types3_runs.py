"""v3.0 analyses 3: small examples worked out by hand."""
import numpy as np
import pytest

from p1 import types3_runs as X

T = np.array([5, 5, 8, 5, 5, 3, 3, 3, 1, 2, 2, 2]); OFF = np.array([0, 8, 12])


def test_runs():
    a, n, ty, p = X.runs(T, OFF); assert a.tolist() == [0, 2, 3, 5, 8, 9] and n.tolist() == [2, 1, 2, 3, 1, 3] and ty.tolist() == [5, 8, 5, 3, 1, 2] and p.tolist() == [0, 0, 0, 0, 1, 1]
    a, n, *_ = X.runs(np.array([4, 4, 4, 4]), np.array([0, 2, 4])); assert a.tolist() == [0, 2]      # a new play is always a new run


def test_flicker_and_passing_through():
    _, n, ty, p = X.runs(T, OFF); f, q = X.short(n, ty, p); assert f.tolist() == [False, True] + [False] * 4 and q.tolist() == [False, False, True, False, False, False]
    f, q = X.short(np.array([4, 3, 4]), np.array([1, 2, 1]), np.zeros(3, int)); assert not f.any() and not q.any()


def test_joined():
    D = np.abs(np.subtract.outer(np.arange(10.), np.arange(10.))); j = lambda n, t, m: X.joined(np.array(n), np.array(t), D, m)
    assert j([2, 1, 2, 3], [5, 8, 5, 3], 1) == 2 and j([4, 1, 4], [2, 3, 9], 1) == 2 and j([4, 2, 4], [2, 3, 9], 1) == 3 and j([4, 2, 4], [2, 3, 9], 2) == 2 and j([1], [4], 2) == 1 and j([1, 1, 1], [1, 2, 3], 1) == 1      # 1 joins 2, then 3 is still 1 frame long and joins too


def test_borders():
    b, o = X.borders(T, OFF); assert b.tolist() == [3.5, 4.5, 6.5, 2.5] and o.tolist() == [0, 3, 4]      # the border between windows 1 and 2: middles at 3 and 4
    b, o = X.borders(np.array([1, 2, 2, 3]), np.array([0, 4]), 4); assert b.tolist() == [4, 12]


def test_later():
    t = np.array([1, 1, 2, 2, 1, 2, 2, 2]); off = np.array([0, 4, 8]); O = np.array([[1], [0]]); a, b, n = X.later(t, off, O, np.array([1, 1]), 2, 1)
    assert n.tolist() == [[3, 2], [3, 2]] and a.tolist() == [[2, 0], [2, 1]] and b.tolist() == [[1, 0], [3, 1]]      # one later, play 1's 1, 1, 2 against the other's 2, 2, 2, and play 2's 1, 2, 2 against 1, 2, 2


def test_back_and_cuts():
    X.seed(1); a, b = np.array([2.5, 10.5]), np.array([3.5, 20.5]); r = X.back(a, np.array([0, 2]), b, np.array([0, 2]), np.array([30]), 1, 50)[0]; assert r[[0, 1, 3, 4]].tolist() == [2, 1, 2, 1] and 0 < r[2] < 1
    r = X.where_cuts(a, np.array([0, 2]), np.array([4., 12., 25.]), np.array([0, 3]), np.array([30]), 1, 50)[0]; assert r[[0, 1, 3, 4]].tolist() == [2, 2, 3, 2] and r[2] < 2


def test_sums():
    S = X.Sums(np.array([1, 1, 2, 1, 2]), np.array(["WR", "WR", "OL", "WR", "OL"]), np.array([True, True, True, False, False])); d = S.draws(np.array([1, 3, 0, 1, 1]), np.array([2, 6, 5, 1, 1])); assert d["games"][0, 0] == pytest.approx(.25) and d["combine"][0, 0] == 1 and d["both"][0, 0] == pytest.approx(.625)
    assert S.weight() == pytest.approx([1 / 8, 1 / 8, 1 / 4, 1 / 4, 1 / 4])
