"""v3.0 analyses, setup and analysis 1: small examples worked out by hand."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from p1 import types3_make as K, types3_same as A


def table(n=400):
    r = np.random.default_rng(0); p = r.integers(0, 40, n); return pd.DataFrame({"data": np.where(r.random(n) < .5, "games", "combine"), "player": p, "position": np.array(["WR", "OL"])[p % 2], "shift": np.arange(n) % 4})


def test_sets():
    assert len(K.SETS) == 29 == len(set(K.SETS)); used = {s for v in A.PAIRS.values() for p in v for s in p}; assert used == set(K.SETS) and len(A.PAIRS["other start frame"]) == 6


def test_which_windows():
    W = table(); h = K.halves(W); q = {s: K.rows_of(s, W, h) for s in K.SETS}; s = W["shift"].to_numpy()
    assert (q["fixed"] == (s == 0)).all() and all((q[f"fixed, {i} later"] == (s == i)).all() for i in (1, 2, 3)) and q["sliding"].all() and q["sliding, a quarter"].sum() == 100
    assert not (q["sliding without fixed"] & q["fixed"]).any() and (q["sliding without fixed"] | q["fixed"]).all() and (q["fixed, again"] == q["fixed"]).all() and K.seed_of("fixed, again") != K.seed_of("fixed")


def test_no_player_in_both_halves():
    W = table(); h = K.halves(W); p = W.player.to_numpy()
    for r in range(1, 6):
        a, b = (K.rows_of(f"sliding, half {r}{x}", W, h) for x in "ab"); assert not set(p[a]) & set(p[b]) and (a ^ b).all() and (K.rows_of(f"fixed, half {r}a", W, h) == a & (W["shift"] == 0)).all()
        assert abs(len(set(p[a & (p % 2 == 0)])) - 10) <= 1


def test_blank_uses_the_other_three():
    C = np.array([[0., 0, 0, 0], [3, 3, 3, 0], [0, 0, 0, 9]]); t, g, u, h = K.give(np.array([[0, 0, 0, 1.], [3, 3, 0, np.nan]]), C)
    assert t.tolist() == [0, 1] and g == pytest.approx([.5, np.sqrt(3)]) and h == pytest.approx([np.sqrt((27 + 1) / 4), np.sqrt(6)]) and u[0] == 1


def test_make_leaves_out_blank_windows():
    r = np.random.default_rng(1); W = table(); Z = r.normal(size=(400, 4)) * .1; Z[:200] += 5; a = K.make(Z, W, np.ones(400, bool), 0); assert all(len(C) == 2 for C in a.values())
    Z2 = np.r_[Z, np.c_[np.full((5, 3), 99.), np.full(5, np.nan)]]; W2 = pd.concat([W, W[:5]], ignore_index=True); b = K.make(Z2, W2, np.ones(405, bool), 0); assert all(np.allclose(a[l], b[l]) for l in a)


def test_agreement():
    r = np.random.default_rng(2); a = r.integers(0, 6, 3000); b = np.where(r.random(3000) < .7, a, r.integers(0, 9, 3000)); p = r.integers(0, 10, 3000); D = np.stack([np.ones(10), np.r_[2, 0, np.ones(8)]]); v = A.agreement(a, b, p, D)
    i = np.concatenate([np.flatnonzero(p != 1), np.flatnonzero(p == 0)]); assert v == pytest.approx([adjusted_rand_score(a, b), adjusted_rand_score(a[i], b[i])], abs=1e-12); assert A.weighted(a, b, np.full(3000, .2)) == pytest.approx(v[0], abs=1e-12) and A.agreement(a, a, p, D) == pytest.approx([1, 1])


def test_partner():
    i, g = A.partner(np.array([[0., 0, 0, 0], [5, 5, 5, 5]]), np.array([[4., 4, 4, 4], [1, 0, 0, 0]])); assert i.tolist() == [1, 0] and g == pytest.approx([.5, 1])
