"""Scaling, PCA, matching and ranks of the fixed-length analysis."""
import numpy as np
import pandas as pd
import pytest

from p1 import fixedlen as X, fixedlen_an as A

BL = A.KSETS["K-all"]
COLS = A.cols_of(BL); SG = X.signed(COLS)


def raw(n=600, seed=0):
    rng = np.random.default_rng(seed); V = rng.normal(size=(n, len(COLS))) * np.linspace(0.5, 3, len(COLS)) + 0.7
    return V, rng.choice(A.GROUPS + ["LB"], n, p=[0.4, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05])


def flip(Z):
    return np.where(SG, -Z, Z)


def test_scaling():
    V, g = raw(); w = A.group_weights(g)
    assert (w[g == "LB"] == 0).all() and np.allclose([w[g == k].sum() for k in A.GROUPS], 1 / 6)
    sc = A.Scale(BL).fit(V, w); Z = sc(V)
    assert np.allclose(sc(flip(V)), flip(Z))                 # mirroring before or after scaling is the same
    both, ww = np.r_[Z, flip(Z)], np.r_[w, w] / 2
    assert np.allclose(ww @ both, 0, atol=1e-9)
    var = ww @ both ** 2; i = 0
    for b in BL:
        n = len(A.BLOCKS[b]); assert np.isclose(var[i:i + n].sum(), 1); i += n
    assert np.ptp(sc.sd[:4]) == 0 and np.ptp(sc.sd[4:8]) == 0 and np.ptp(sc.sd[8:]) > 0
    V2 = V.copy(); V2[g == "LB"] = 1e6
    assert np.allclose(A.Scale(BL).fit(V2, w).sd, sc.sd)      # LB never matters


def test_pca_equals_both_orientations():
    V, g = raw(); w = A.group_weights(g); sc = A.Scale(BL).fit(V, w); Z = sc(V)
    val, P = A.pca(A.moment(Z, SG, w)); both = np.r_[Z, flip(Z)]
    S = (both * (np.r_[w, w] / 2)[:, None]).T @ both
    assert np.allclose(val, np.linalg.eigvalsh(S)[::-1])
    assert np.allclose(A.captured(S, P), np.cumsum(val) / val.sum()) and np.isclose(A.captured(S, P)[-1], 1)
    assert A.dims(np.array([0.5, 0.8, 0.9, 1.0])) == [2, 3, 4]


def test_matching_brute_force():
    V, g = raw(300); Z = A.Scale(BL).fit(V, A.group_weights(g))(V); pl = np.arange(300) % 30
    b = np.minimum(((Z[:, None] - Z[None]) ** 2).sum(-1), ((Z[:, None] - flip(Z)[None]) ** 2).sum(-1))
    assert np.allclose(A.dist2(Z, Z, SG), b, atol=1e-9)
    assert np.allclose(A.dist2_pairs(Z[:150], Z[150:], SG), b[np.arange(150), np.arange(150, 300)])
    i, d = A.closest(Z[:40], Z, SG, pl[:40], pl, 5, chunk=7)
    b[pl[:, None] == pl[None]] = np.inf
    assert (i == np.argsort(b[:40], 1)[:, :5]).all() and (pl[i] != pl[:40, None]).all()


def test_ranks_chance_and_exact():
    V, g = raw(6000); Z = A.Scale(BL).fit(V, A.group_weights(g))(V); pl = np.arange(6000) % 60
    rng = np.random.default_rng(1); none = np.full_like(Z, np.nan)
    r = A.ranks(Z, pl, {"self": Z.copy(), "mirror": flip(Z), "random": Z[rng.permutation(6000)], "none": none}, SG)
    assert (r["self"] == 1).all() and (r["mirror"] == 1).all() and np.isnan(r["none"]).all()
    assert abs(np.median(r["random"]) - 500) < 30 and 0.005 < np.mean(r["random"] <= 10) < 0.017


def test_classes():
    rng = np.random.default_rng(0); n = 900; prog = rng.uniform(0.3, 3, n); s = rng.uniform(0.01, 1, n); d = rng.uniform(-1, 1, n)
    t = pd.DataFrame({"kind": "game", "pos_group": "WR", "still": False, "shp_total": s, "total_turn": s * prog, "net_dlogv": d * prog, "path": 1.0})
    c, (a, b) = A.classify(t)
    assert [np.sum(c == k) for k in A.CLASSES] == [300, 300, 300]
    assert (s[c == "turning"].min() > s[c != "turning"].max()) and np.abs(d[c == "straight"]).max() < np.abs(d[c == "braking or driving"]).min()


def test_partner_is_same_place():
    prog = np.linspace(0, 20, 41); F = np.arange(5)[:, None] * np.ones((1, len(X.K_COLS))); bad = np.array([0, 0, 0, 1, 0], bool)
    P, gap = A._partner(np.array([2.0, 10.0, 16.0]), prog, F, np.array([2, 10, 24, 36, 45]) * 0.8, bad, 0.8)
    assert P[0, 0] == 0 and np.isclose(gap[0], 1)
    assert P[1, 0] == 2 and np.isnan(P[2, 0]) and np.isclose(gap[1], 2)


def test_speed_loss_and_reliability():
    """A made-up cost of turning, an entering-speed effect and a player habit are all recovered."""
    rng = np.random.default_rng(0); n = 6000; pl = rng.integers(0, 100, n)
    base = rng.normal(0, 0.3, n); V = base[:, None] + rng.normal(0, 0.03, (n, 4)); vin = np.exp(rng.normal(1.3, 0.3, n)); hab = rng.normal(0, 0.1, 100)
    y = -np.abs(base) - 0.5 * (np.log(vin) - 1.3) + hab[pl] + rng.normal(0, 0.1, n)
    k = pd.DataFrame(V, columns=X.TURN).assign(net_dlogv=y, speed_in=vin, nfl_id=pl, fold=[f"fold{p % 5}" for p in pl], game_id=rng.integers(0, 12, n), pos_group="WR")
    out, (a, b), _ = A.speed_loss(k); full = 1 - 0.02 / y.var()
    assert 0.2 < a < b and b > full - 0.08
    r, ci, sb, m, _ = A.odd_even(y - out[:, 1], k, True)
    assert m == 100 and r > 0.8 and ci[0] > 0.6
    r0 = A.odd_even(rng.normal(size=n), k, True)
    assert r0[1][0] < 0 < r0[1][1]
