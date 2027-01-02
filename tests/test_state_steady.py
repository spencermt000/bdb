import numpy as np
import pandas as pd
import pytest

from p1 import state_setup as S, state_steady as Y

r = lambda *p: np.repeat([a for a, _ in p], [n for _, n in p])


def test_movements_are_as_planned():
    P = [Y.steady(np.random.default_rng(i), 3000) for i in range(25)]; s = pd.concat([S.stays([i]).assign(move=z[S.stays([i]).start]) for _, _, z, i in P]); s = s[~s["first"] & ~s["last"]]
    for k, g in s.groupby("move"): assert abs(g.length.mean() / Y.USUAL[k] - 1) < .05 and abs(g.length.std() / g.length.mean() - .2) < .06
    z = np.concatenate([p[2] for p in P]); assert (np.bincount(z) / len(z) >= .05).all() and all((p[2][np.flatnonzero(np.diff(p[3])) + 1] != p[2][np.flatnonzero(np.diff(p[3]))]).all() for p in P)


def test_movements_are_steady():
    for i in range(20):
        s, w, z, n = Y.steady(np.random.default_rng(i), 400); assert s.min() > Y.SLOWEST - 1e-9 and s.max() < Y.FASTEST + 1e-9; assert np.abs(np.diff(s)).max() < .8
        for k in np.unique(n)[1:-1]:
            q = n == k; d, t = np.diff(s[q]), np.abs(w[q]); m = z[q][0]; assert np.ptp(d) < 1e-9 and np.sign(round(d[0], 9)) == np.sign(Y.RATE[m])
            if m == 4: assert np.allclose(t[1:] / t[:-1], t[1] / t[0]) and t[1] > t[0]
            elif m == 5: assert (np.diff(t) < 0).all()
            else: assert np.ptp(t) < 1e-9


def test_same_play_twice():
    nm = {"phi1": .5, "phi2": .2, "sd": .03}; a, b = (Y.make(("steady", 3, 50, None, nm)) for _ in range(2)); assert np.array_equal(a["x"], b["x"]) and len(a["truth"]) == 46 == len(a["levels"]["1x"]["C"])


def test_parts_of_an_old_play():
    # state 1 (slow), then 4 (5 yd/s) with 4 changing frames, then 5 (5 yd/s) with 1 changing frame, then 7 (8 yd/s) that is cut off
    D = {"truth": [r((0, 5), (3, 10), (4, 6), (6, 7))], "settled": [np.r_[np.ones(5), np.zeros(4), np.ones(6), 0, np.ones(5), np.zeros(3), np.ones(4)].astype(bool)]}; y, p = Y.parts("lengths", D)
    assert p[["start", "length"]].values.tolist() == [[0, 5], [5, 4], [9, 6], [15, 6], [21, 3], [24, 4]] and p.change.tolist() == [False, True, False, False, True, False] and p.whole.tolist() == [False, True, True, True, True, False] and p.what[1] == 2 and p.way[1] == 1 and p.what[4] == 23 and (np.bincount(y[0]) == p.length).all()


def test_a_change_that_never_settles_counts_only_if_it_ends_in_the_play():
    D = {"truth": [r((0, 5), (3, 4), (0, 6))], "settled": [np.r_[np.ones(5), np.zeros(4), np.zeros(6)].astype(bool)]}; p = Y.parts("lengths", D)[1]; assert p.change.tolist() == [False, True, True] and p.whole.tolist() == [False, True, False] and p.way.tolist()[1:] == [1, -1]


def test_found_as_a_stay_of_its_own():
    p = pd.DataFrame({"play": [0, 0, 1], "start": [4, 10, 0], "length": [4, 6, 5]}); Z = [r((1, 4), (2, 5), (3, 11)), r((1, 5), (2, 5))]; f = Y.found(p, Z); assert f.found.tolist() == [True, True, True] and f.got.tolist() == [5, 11, 5] and f.type.tolist() == [2, 3, 1]
    Z = [r((1, 20)), r((1, 3), (2, 2), (1, 5))]; assert Y.found(p, Z).found.tolist() == [False, False, True] and Y.found(p[:1], [r((1, 5), (2, 1), (3, 1), (4, 13)), Z[1]]).found.tolist() == [False]


def test_luck_is_the_share_of_random_windows():
    p = pd.DataFrame({"play": [0], "start": [0], "length": [5]}); Z = [r((1, 5), (2, 5))]; old, Y.DRAWS = Y.DRAWS, 3000
    try: assert abs(Y.found(p, Z).luck[0] - 1) < 1e-9 and abs(Y.found(p, [np.r_[r((1, 5)), 2 + np.arange(5)]]).luck[0] - 3 / 6) < .04          # from frames 0, 1 and 2 the stay of 5 has half or more inside
    finally: Y.DRAWS = old


def test_alike():
    f = pd.DataFrame({"play": [0, 1, 2, 3, 3], "what": [1, 1, 2, 3, 3], "way": [1, 1, 1, -1, -1], "type": [7, 7, 7, 7, 8]}); a, b, c = Y.alike(f); assert a == 100 and b == 100 and c == 50          # the pair inside play 3 doesn't count
    rng = np.random.default_rng(0); f = pd.DataFrame({"play": rng.integers(8, size=60), "what": rng.integers(4, size=60), "type": rng.integers(5, size=60)}); f["way"] = np.array([1, 1, -1, 2])[f.what]; G = {0: [], 1: [], 2: []}
    for i in range(60):
        for j in range(60):
            if f.play[i] != f.play[j]: w = 0 if f.what[i] == f.what[j] else 1 if f.way[i] == f.way[j] else 2 if f.way[i] == -f.way[j] else None; w is not None and G[w].append(f.type[i] == f.type[j])
    assert np.allclose(Y.alike(f), [100 * np.mean(G[w]) for w in range(3)])


def test_votes():
    A = [r((0, 10), (1, 10), (2, 10))]; no = [np.zeros(30, int)]; loose, strict = Y.votes(A, [(A, A), (A, no), (no, no)], 4); assert loose.tolist() == [3, 3, 3, 0] and strict.tolist() == [1, 1, 1, 0]
