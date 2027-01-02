"""Trial sequences, the setup: small examples worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from p1 import seq_setup as Q

T = np.array([1, 1, 2, 3, 3, 3]); OFF = np.array([0, 3, 6])


def test_pairs():
    s, a = np.array([0, 1, 1, 13]), np.array([0, 1, 18, 18]); p = Q.pair(s, a); assert p.tolist() == [0, 1, 18, 234]
    u, v = Q.unpair(p); assert u.tolist() == s.tolist() and v.tolist() == a.tolist()
    with pytest.raises(AssertionError): Q.pair([0], [3])


def test_every_fourth():
    W = pd.DataFrame({"at": [0] * 9 + [1] * 2, "first_frame": [*range(9), 0, 1], "c": range(11)})
    t, o = Q.every_fourth(W, "c", 0, 2); assert t.tolist() == [0, 4, 8, 9] and o.tolist() == [0, 3, 4]
    t, o = Q.every_fourth(W, "c", 2, 2); assert t.tolist() == [2, 6] and o.tolist() == [0, 2, 2]


def test_own_time():
    R = Q.Reading("", np.array([5, 6, 7]), np.array([0, 2, 3]), 4); v, o = Q.per_frame(R.t, R, np.array([10, 5])); assert v.tolist() == [5] * 4 + [6] * 4 + [-1] * 2 + [7] * 4 + [-1] and o.tolist() == [0, 10, 15]
    R = Q.Reading("", np.array([5, 6]), np.array([0, 1, 2]), 4, 1); assert Q.per_frame(R.t, R, np.array([6, 6]))[0].tolist() == [-1, 5, 5, 5, 5, -1, -1, 6, 6, 6, 6, -1]


def test_borders():
    R = Q.Reading("", T, OFF, 4); b, o = Q.borders(np.array([1, 0, 1, 1, 0, 0], bool), R); assert b.tolist() == [8] and o.tolist() == [0, 1, 1]
    R = Q.Reading("", T, OFF, 1); b, _ = Q.borders(np.array([1, 0, 1, 1, 0, 0], bool), R); assert b.tolist() == [3.5]
    R = Q.Reading("", T, OFF, 4, 3); b, _ = Q.borders(np.array([1, 0, 1, 1, 0, 0], bool), R); assert b.tolist() == [11]


def test_back():
    Q.seed(1); r = Q.back(np.array([4., 12.]), np.array([0, 2]), np.array([6., 30.]), np.array([0, 2]), np.array([10]), 4, 2, 50)[0]; assert r[[0, 1, 3]].tolist() == [2, 1, 2] and 0 < r[2] < 2


def test_kept():
    other = np.array([1, 1, 2, 2, 2, -1, -1, 3]); k, ok = Q.kept(np.array([0, 4, 5]), np.array([4, 8, 7]), np.array([1, 2, 9]), other); assert k.tolist() == [True, True, False] and ok.tolist() == [True, True, False]


def test_still_in_it():
    t = np.array([1, 1, 2, 1, 1, 1]); O = np.array([[1], [0]]); C = Q.still_in_it(t, OFF, O, np.array([1, 1]), np.full(6, .5), 2, 1)
    assert C[0].tolist() == [[3, 2, 1], [3, 2, 1]] and C[1].tolist() == [[3, 1, 0], [3, 2, 1]]
    assert C[2].tolist() == [[2, 2, 1], [2, 1, 0]]           # play 1: item 1 from windows 0 and 1 on, against 1, 1, 1 (2 is never there). play 2: 1 against 1, 1, 2
    assert C[3][0].tolist() == [3, 1, .25] and not Q.still_in_it(t, OFF, O, np.array([1, 1]), np.full(6, .5), 2, 2).any()


def test_same_by_shuffle():
    assert Q.same_by_shuffle(T, OFF, 1) == pytest.approx([1 / 3, 1]) and Q.same_by_shuffle(T, OFF, 2) == pytest.approx([0, 1]) and Q.same_by_shuffle(T, OFF, 3) == pytest.approx([0, 0])


def test_shuffled():
    s = Q.shuffled(T, OFF, np.random.default_rng(0)); assert sorted(s[:3]) == [1, 1, 2] and s[3:].tolist() == [3, 3, 3]


def test_chance_to_go_on():
    R = Q.Reading("", T, OFF, 4); g = Q.chance_to_go_on(R, np.array([.5, .5]), np.array([True, False])); assert g.tolist() == [.5, .5, 0, 1, 1, 1]


def test_far_apart():
    R = Q.Reading("", np.array([1, 2, 2, 1, 1]), np.array([0, 5]), 4); c, s, l = Q.far_apart(R); assert c.tolist() == [2] and s.tolist() == [1] and l == pytest.approx([2 * 8 / 20])
