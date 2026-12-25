"""v3.0 features, step 3: small examples worked out by hand."""
import numpy as np
import pytest

from p1 import feat3_adds as A, feat3_related as R


def test_the_layers():
    n = lambda L: [c.split()[0] for c in L]; assert n(A.LAYERS["speed"]) == ["1", "7", "9", "10", "15", "17", "36", "41a"] and n(A.LAYERS["angle"]) == ["20", "24", "34", "36", "38", "53"] and len(A.BOTH) == 13 and set(A.BOTH) <= set(R.LIST)


def test_players_are_dealt_inside_positions():
    pl = np.repeat(np.arange(23), 4); pos = np.where(pl < 13, "WR", "DB"); f = A.deal(pl, pos, 1); assert all(len(set(f[pl == p])) == 1 for p in range(23))
    for p in ("WR", "DB"): c = np.bincount(f[pos == p][::4], minlength=5); assert c.max() - c.min() <= 1
    assert (A.deal(pl, pos, 1) == f).all() and (A.deal(pl, pos, 2) != f).any()


def test_the_same_number_from_every_cell():
    c = np.repeat(["a", "b", "c"], (500, 50, 5)); i = A.pick(c, 60, 0); assert np.unique(c[i], return_counts=True)[1].tolist() == [20, 20, 5] and len(set(i)) == 45


def test_share_and_its_sides():
    y, w = np.array([0, 1, 0, 2.]), np.ones(4); who = np.array([0, 1, 2, 3]); T = A.spread(y, w, who, 2).reshape(3, 2, 2)                          # players 0, 1; games then combine
    zero = np.zeros((2, 2)); assert A.share(zero, T, "both") == 1; m = np.array([[.25, .25], [1, 1.]]); assert A.share(m, T, "games") == pytest.approx(0) and A.share(m, T, "combine") == pytest.approx(0) and A.share(m, T, "both") == pytest.approx(1 - 2.5 / 2.75)
    d = A.redraws(np.array(["a", "a", "b"]), 50); assert (d[:, :2].sum(1) == 2).all() and (d[:, 2] == 1).all(); assert A.share(m, T, "both", np.ones((3, 2))).tolist() == pytest.approx([1 - 2.5 / 2.75] * 3)


def world(n=6000):
    r = np.random.default_rng(0); X = r.random((n, 3)); X[:, 2] = X[:, 0]; pl = r.integers(0, 40, n); X = np.c_[X, np.abs(X[:, 0] - .5), r.random(n)]; X[r.random(n) < .1, 1] = np.nan; f = pl % 5; Z = {"values": X, "ranks": X, "w": np.ones(n), "who": pl, "folds": np.stack([f, f]), "learn": np.stack([np.arange(n)] * 2), "players": 40}; A.D["t"] = Z; return Z


def test_guessing():
    Z = world()
    def score(target, inputs, model): m = sum(A.guess(("t", target, inputs, 0, f, model))[1] for f in range(5)); return A.share(m.reshape(2, -1)[:1], A.spread(Z["ranks"][:, target], Z["w"], Z["who"], 40).reshape(3, 2, -1)[:, :1], "both")
    assert score(2, (0,), "trees") > .999 and score(2, (0,), "line") == pytest.approx(1); assert score(3, (0,), "trees") > .99 and score(3, (0,), "line") < .02; assert score(4, (0, 1), "trees") < .02 and score(1, (0, 1), "line") == pytest.approx(1)


def test_taking_out(monkeypatch):
    names = R.NAMES[:5]; monkeypatch.setattr(A, "LAYERS", {"x": names}); T = [np.array([[1.], [0], [1]]).reshape(3, 1, 1) * np.ones((3, 2, 1)) for _ in names]
    class Fake:
        done = {}
        def need(self, jobs):
            for j in jobs: k, c, L, s, m = j; self.done[j] = np.full((2, 1), [.5, .1, .3, .9, .9][c] if s == 0 or c not in (1, 2) else [0, .3, .1][c])
    O = A.take_out(Fake(), "k", "x", T, lambda z: None); go = {s: [names.index(r["feature"]) for r in O if r["goes"] and r["order_of_seed"] == s] for s in (1, 2)}; assert go == {1: [1, 2], 2: [2, 1]} and {r["features_in"] for r in O} == {5, 4, 3}
