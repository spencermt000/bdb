"""Noise sizes, the candidate rule and the route-share measure."""
import numpy as np
import pandas as pd

from p1 import fixedlen_align as G, fixedlen_check as C
from tests.test_fixedlen import wiggly


def test_sizes_use_threshold_at_average_speed():
    eff = np.array([[1.0, 0.4, 0.2], [3.0, 0.2, 0.1]]); K = pd.DataFrame({"v_avg": [2.0, 5.0], "net_turn": [-0.6, 0.1], "net_dlogv": [0.075, -0.2]})
    t, s = C.sizes(K, eff); assert np.allclose(t, [2, 0.5]) and np.allclose(s, [0.5, 2])


def test_spread_rule():
    H = pd.DataFrame([[0.1, 0.5, 0.9], [0.15, 0.55, 0.9]]); N = H * 0 + 500
    assert C.spread_rule(H, N)[2].startswith("size") and C.spread_rule(H.T, N.T)[2].startswith("speed")
    N.iloc[0, 0] = 10; assert np.isclose(C.spread_rule(H, N)[0], (0.4 + 0.75) / 2)      # small cells ignored


def brute(Z, pool, dist, play, player, lab, k):
    out = []
    for q in range(len(Z)):
        c = []
        for p in np.unique(play):
            i = np.flatnonzero(play == p); j = i[np.argmin(np.abs(dist[i] - dist[q]))]
            if player[j] != player[q] and abs(dist[j] - dist[q]) < C.WITHIN:
                c.append(j)
        c = np.array(c, int); D = np.array([[min(((Z[q] - w) ** 2).sum(), ((Z[q] - np.where(G.SG, -w, w)) ** 2).sum()) for w in pool[j]] for j in c]).reshape(len(c), -1)
        out.append((len(c), (lab[c] == lab[q]).sum(), set(c[np.argsort(D[:, 0])[:k]]), set(c[np.argsort(D[:, 1:].min(1))[:k]])))
    return out


def test_cross_matches_brute_force():
    rng = np.random.default_rng(0); n = 240; play = np.sort(rng.integers(0, 40, n)); player = play % 9; lab = play % 4; dist = rng.uniform(0, 12, n)
    o = np.lexsort((dist, play)); play, player, lab, dist = play[o], player[o], lab[o], dist[o]; pool = rng.normal(size=(n, 5, 8)); Z = pool[:, 0]
    NN, cand, same = C.cross(Z, pool, dist, play, player, lab, kmax=5, chunk=17)
    for q, (c, s, a, b) in enumerate(brute(Z, pool, dist, play, player, lab, 5)):
        assert cand[q] == c and same[q] == s and set(NN[q, 0][NN[q, 0] >= 0]) == a and set(NN[q, 1][NN[q, 1] >= 0]) == b


def made_up(effect, seed=0):
    """60 players x 20 plays x 5 items; `effect` moves the K of each route."""
    rng = np.random.default_rng(seed); n = 6000; play = np.repeat(np.arange(1200), 5); r = rng.integers(0, 6, 1200)[play]; F = rng.normal(size=(n, 8)) + effect * rng.normal(size=(6, 8))[r]
    K = pd.DataFrame({"id": play, "nfl_id": play % 60, "pos_group": "WR", "ok": True, "v_in": 5.0, "u1": 1.0, "dist": np.tile(np.arange(5) * 2.0, 1200) + rng.uniform(0, 0.5, n)})
    U = pd.DataFrame({"unit_id": np.arange(1200), "route_ran": np.array(list("ABCDEF"))[r[::5]], "pass_fi": 30, "snap_fi": 10})
    T, NN, lab, use = C.cross_table(K, F, np.repeat(F[:, None], 4, 1), U); return C.summarise(T[use]), T, NN, use


def test_route_share_finds_an_effect_and_only_then():
    s, *_ = made_up(0.0); assert abs(s["chance"] - 1 / 6) < 0.02 and s["snap_gain"][1] < 0 < s["snap_gain"][2]
    s, T, NN, use = made_up(1.0); assert s["snap_gain"][1] > 0.1 and s["diff"] == (0, 0, 0)       # all tries equal: no difference
    z = C.null_check(T, NN, use); assert abs(z.mean()) < 0.01


def test_worker_item_columns():
    from p1 import fixedlen as X
    G._init(None, {"phi1": 1.0096, "phi2": -0.2079, "sd": 0.035}, (0.12, 0.05), ["slide"], C.CONDS); tr = wiggly(n=90, seed=2); r = G.w_play(tr)["m"]["slide"]
    k = pd.DataFrame([q for q in X.build(tr, "dist")[0] if not q["still"]]); assert set(r["part"]) == set(C.CONDS)
    assert np.allclose(r["v_in"], k.speed_in) and np.allclose(r["net_turn"], k.net_turn, atol=1e-6) and np.allclose(r["net_dlogv"], k.net_dlogv, atol=1e-6)
    assert np.allclose(r["v_avg"], k.speed_avg, rtol=0.03) and (np.diff(r["dist"]) > 0).all()
