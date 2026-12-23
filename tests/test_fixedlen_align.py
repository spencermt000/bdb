"""Window placement and the equal-tries ranking."""
import numpy as np
import pytest

from p1 import fixedlen as X, fixedlen_align as G, fixedlen_an as A
from tests.test_fixedlen import game, path_xy, wiggly

LEV = (0.12, 0.05)


@pytest.mark.parametrize("stop", [None, (30, 42)])
def test_snap_windows_equal_step5(stop):
    for seed in range(4):
        tr = wiggly(n=80, seed=seed, stop=stop); T = X.track(tr); k = [r for r in X.build(tr, "dist", T=T)[0] if not r["still"]]
        W = G.place(T, G.curves(T), "snap", LEV)
        assert len(k) == len(W["u0"]) and np.allclose(W["F"], [[r[c] for c in G.CORE] for r in k], atol=1e-6)
        assert np.allclose(W["u0"], [r["u0"] for r in k]) and np.allclose(W["um"], [r["u_mid"] for r in k])
        assert (W["ok"] == [not r["mostly_filled"] for r in k]).all()
        s = G.place(T, G.curves(T), "slide", LEV)
        assert all(np.abs(s["u0"] - u).min() < 1e-6 for u in W["u0"])


def track_at(sp, d0=0.0):
    return X.track(game(*path_xy(d0 + sp * np.arange(int((30 - d0) / sp / 0.1)) * 0.1)))


def test_events_sit_on_the_bends_and_move_with_them():
    """path_xy bends around arc length 8 and 18; a different speed and start must not move the events on the path."""
    got = {}
    for sp, d0 in ((4.0, 0.0), (6.0, 1.3)):
        T = track_at(sp, d0); c, = G.curves(T); arc = lambda p: d0 + sp * 0.1 * np.interp(p, c["P"], c["u"])
        got[sp] = arc(G.onsets(c, LEV)), arc(G.peaks(c, LEV)[1])
    for on, pk in got.values():
        assert len(pk) == 2 and np.allclose(pk, [8, 18], atol=0.4)
        assert len(on) == 2 and (on < pk).all() and (pk - on < 4).all()
    assert all(np.allclose(a, b, atol=0.25) for a, b in zip(got[4.0], got[6.0]))


def test_straight_run_has_no_events_and_edges():
    t = np.arange(40) * 0.1; T = X.track(game(5 * t, 0 * t)); c, = G.curves(T)
    assert not len(G.onsets(c, LEV)) and not len(G.peaks(c, LEV)[0])
    T = X.track(wiggly(n=80)); c = G.curves(T)[0]
    for m in G.METHODS:
        for o in (0.0, 1.37):
            s = G.starts(c, m, LEV, o); assert len(s) and s.min() >= o - 1e-9 and s.max() + G.LEN <= c["L"] + 1e-6
    assert G.crossings(np.arange(6.0), np.array([2, 0.8, 2, 0.1, 0.5, 1.5]), 1.0) == [0.0, 4.5]


def test_neighbours_take_and_amounts():
    j = G.neighbours(np.array([1.1, 5.0]), np.array([0.0, 1.0, 2.0]), 4)
    assert j[0].tolist() == [1, 2, 0, -1] and j[1].tolist() == [2, 1, 0, -1]
    W = {"F": np.ones((3, 8)) * np.arange(3)[:, None], "ok": np.array([True, False, True])}
    F = G.take(W, j); assert np.isnan(F[0, 0]).all() and (F[0, 1] == 2).all() and np.isnan(F[0, 3]).all()
    W = {"u0": np.array([0.0, 1.0, 5.0]), "u1": np.array([2.0, 3.0, 6.0]), "ok": np.array([True, True, True])}
    assert G.new_amounts(W, np.arange(11.0)[None].repeat(3, 0))[:, 0].tolist() == [2, 1, 1]


def test_equal_tries_ranking():
    rng = np.random.default_rng(0); n = 5000; pool = rng.normal(size=(n, 4, 8)); pl = np.arange(n) % 50; Q = pool[:, 0]
    rnd = pool[rng.permutation(n)]; two = rnd.copy(); two[:, 2:] = np.nan; none = np.full_like(pool, np.nan); mir = pool * np.where(G.SG, -1, 1)
    r = G.tries_rank(Q, pl, {"4 tries": rnd, "2 tries": two, "none": none, "self": mir}, pool, pl)
    for k in ("4 tries", "2 tries"):                         # a random partner stays at chance whatever its tries
        assert abs(np.median(r[k]) - 500) < 35 and 0.005 < np.mean(r[k] <= 10) < 0.017
    assert np.isinf(r["none"]).all() and (r["self"] == 1).all()


def test_worker_moves_start_and_excludes_removed_part():
    G._init(None, {"phi1": 1.0096, "phi2": -0.2079, "sd": 0.035}, LEV, G.METHODS)
    tr = wiggly(n=90, seed=2); r = G.w_play(tr)
    for m in G.METHODS:
        q = r["m"][m]; assert all(q["test"][c].all() == (not G.CONDS[c][2]) for c in ("faster", "faster, start not moved"))
        assert not q["test"]["slower"][0] and q["test"]["slower"][2:].all()
        assert (q["cover"] <= r["total"] + 1e-9).all()
    g = lambda m, c: np.abs(r["m"][m]["gap"][c][r["m"][m]["test"][c]])
    for c in ("faster", "slower"):                            # both: each replay must use its own time factor
        assert g("snap", f"{c}, start not moved")[:-1].max() < 0.3 and g("snap", c).mean() > 0.2
        assert g("slide", c)[:-1].max() < 0.3 and np.median(g("peak", c)) < 0.25 and np.median(g("onset", c)) < 0.25
    assert r["m"]["slide"]["cover"][0] >= r["m"]["snap"]["cover"][0]


def test_shared_movement():
    import pandas as pd
    q = pd.DataFrame({"id": [1, 1, 2], "u0": [0.0, 4, 0], "u1": [4.0, 8, 4]}); e = pd.DataFrame({"id": [1], "u0": [2.0], "u1": [5.0]})
    assert G.shared(q, e).tolist() == [True, False, False]
