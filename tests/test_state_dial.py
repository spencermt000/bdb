import numpy as np
import pytest

from p1 import state_dial as L, state_made as M, state_setup as S

r = lambda *p: np.repeat([a for a, _ in p], [n for _, n in p])
T = [r((0, 3), (1, 6), (2, 4), (0, 5))]; OK = [np.array([1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], bool)]


def test_length_is_read_in_the_middle_of_the_settled_part():
    f = L.lengths_found([r((5, 7), (6, 5), (7, 6))], T, OK); assert f[["state", "whole", "settled", "found"]].values.tolist() == [[1, 6, 4, 5], [2, 4, 3, 5]]          # middles: frames 7 and 11. The first and last stay are cut off
    assert len(L.lengths_found(T, T, [np.zeros(18, bool)])) == 0 and (lambda f: (f.found == f.whole).all())(L.lengths_found(T, T, OK))


def test_too_long():
    assert L.too_long(T, T, OK) == (0, 0)
    assert np.allclose(L.too_long([r((0, 13), (1, 5))], T, OK), (50, 100 * 13 / 18))
    assert L.too_long([r((0, 5), (1, 13))], T, OK)[0] == 50 and L.too_long([r((0, 4), (1, 7), (2, 2), (3, 5))], T, OK)[0] == 0          # 1 of 3 settled frames isn't half


def test_near():
    assert L.near([r((0, 5), (1, 6))]).tolist() == [False] * 2 + [True] * 6 + [False] * 3 and not L.near([np.zeros(9, int)]).any()


def test_found_again():
    a = [r((0, 10), (1, 10), (2, 10))]; loose, strict = L.again(a, [r((3, 10), (1, 20))], 5); assert loose.tolist() == [True, True, True, False, False] and strict.tolist() == [True, True, True, False, False]
    loose, strict = L.again(a, [np.zeros(30, int)], 5); assert loose[:3].all() and not strict.any()          # one type that swallows everything


def test_keeping_rules():
    Z = [r((0, 50), (1, 49), (2, 1)), r((0, 100))] * 10; no = [z.copy() for z in Z]
    for z in no: z[50:70] = 0
    t = L.types(Z, [(Z, Z), (Z, Z), ([np.zeros(100, int)] * 20,) * 2], no, [0, 1], 4).set_index("type")
    assert t[L.RULE[0]].tolist() == [True, True, False, False] and t[L.RULE[1]].tolist() == [True, True, True, False] and t[L.RULE[2]].tolist() == [True, True, True, False] == t[L.RULE[3]].tolist() and t[L.RULE[4]].tolist() == [True, False, True, False] and np.isclose(t["keeps, %"][2], 100 * 29 / 49)


@pytest.mark.parametrize("kind", ["lengths", "coin"])
def test_settled_frames(kind):
    for i in range(20): ok, z = M.settled(kind, i, 60); s = M.by_states(np.random.default_rng([M.SEED, 2, M.KINDS.index(kind), i]), 60, kind == "coin")[0]; assert all(ok[j - 2] == (abs(s[j] - s[j - 1]) < 1e-9) for j in range(2, 58)) and len(z) == 56
