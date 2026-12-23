"""Fixed-length rows (spec v1.0 §8 step 3)."""
import numpy as np
import pandas as pd
import pytest

from p1 import data, fixedlen as X
from p1.common import load_config

DT = 0.1
VERS = ("frames", "dist")


def game(x, y, k0=0, o=None):
    x = np.asarray(x, float)
    tr = {"kind": "game", "id": 1, "nfl_id": 1, "pos_group": "WR", "split": "fold0", "x": x,
          "y": np.asarray(y, float), "k": np.arange(len(x)) - k0}
    if o is not None:
        tr["o"] = np.asarray(o, float)
    return tr


def rows(tr, v, still=False):
    t = pd.DataFrame(X.build(tr, v)[0])
    return t if still else t[~t.still]


def path_xy(s):
    """A made-up path by arc length: straight, a left bend, a sharper right bend, straight."""
    g = np.linspace(0, 60, 60001)
    kap = 0.25 * np.exp(-((g - 8) / 2) ** 2) - 0.6 * np.exp(-((g - 18) / 1.2) ** 2)
    h = np.r_[0, np.cumsum((kap[1:] + kap[:-1]) / 2 * np.diff(g))]
    x = np.r_[0, np.cumsum(np.cos(h[:-1]) * np.diff(g))]; y = np.r_[0, np.cumsum(np.sin(h[:-1]) * np.diff(g))]
    return np.interp(s, g, x), np.interp(s, g, y)


def wiggly(n=60, k0=10, seed=0, stop=None):
    """Random smooth play; stop=(i0, i1): no movement in between."""
    rng = np.random.default_rng(seed); t = np.arange(n) * DT
    v = 4 + 2 * np.sin(1.3 * t + rng.uniform(0, 6)); h = np.cumsum(rng.normal(0, 0.12, n)) + 1.2 * np.sin(1.1 * t)
    if stop:
        v[stop[0]:stop[1]] = 0
    return game(np.cumsum(v * np.cos(h)) * DT, np.cumsum(v * np.sin(h)) * DT, k0, o=90 - np.rad2deg(h) + 20 * np.sin(t))


@pytest.mark.parametrize("v", VERS)
@pytest.mark.parametrize("r", [2.0, 5.0])
def test_circle(v, r):
    th = 5.0 / r * np.arange(60) * DT
    k = rows(game(r * np.cos(th), r * np.sin(th)), v).iloc[1:-1]
    assert len(k) > 5
    # S1 shrinks a tight circle slightly (0.5 rad per frame at r = 2)
    assert np.allclose(k[X.TURN].astype(float), 1 / np.sqrt(r ** 2 + 1), rtol=0.03 if r < 3 else 0.005)
    assert np.abs(k[X.DSPD].astype(float).to_numpy()).max() < 0.01


def test_same_path_two_speeds():
    out = []
    for sp in (4.0, 6.0):
        out.append(rows(game(*path_xy(sp * np.arange(int(26 / sp / DT)) * DT)), "dist"))
    n = min(map(len, out)) - 1
    assert n >= 10
    a, b = (o.iloc[:n][X.TURN + X.DSPD + X.SHAPE].to_numpy(float) for o in out)
    assert np.abs(a[:, :4]).max() > 0.3                      # the path does turn
    assert np.abs(a - b).max() < 0.08 and np.sqrt(np.mean((a - b) ** 2)) < 0.02


@pytest.mark.parametrize("v", VERS)
@pytest.mark.parametrize("stop", [None, (30, 42)])
def test_mirror(v, stop):
    tr = wiggly(stop=stop); m = dict(tr, y=-tr["y"], o=180 - tr["o"])
    a, b = rows(tr, v, True), rows(m, v, True)
    num = a.select_dtypes("number").columns
    A, B = a[num].to_numpy(float), b[num].to_numpy(float)
    sg = X.signed(num)
    assert set(X.TURN + ["eff_sin", "shp_net", "fac_sin", "fac_lead", "j8_net", "j8_angsin"]) <= set(num[sg])
    assert np.allclose(np.where(sg, -B, B), A, atol=1e-6, equal_nan=True)
    assert (a.select_dtypes("bool") == b.select_dtypes("bool")).all().all()


@pytest.mark.parametrize("v", VERS)
@pytest.mark.parametrize("stop", [None, (5, 18), (30, 42), (50, 60)])
def test_every_move_once(v, stop):
    for seed in range(5):
        tr = wiggly(seed=seed, stop=stop); T = X.track(tr)
        r, left = X.build(tr, v)
        iv = sorted([(q["u0"], q["u1"]) for q in r] + [z[:2] for z in left])
        assert iv[0][0] == 0 and iv[-1][1] == T.n == 49
        assert all(abs(p[1] - q[0]) < 1e-6 for p, q in zip(iv[:-1], iv[1:]))
        assert all(b > a for a, b in iv)
        if stop:
            assert any(q["still"] for q in r)


def test_one_moving_frame_between_two_still_spans():
    T = X.track(wiggly())
    s = np.zeros(len(T.f), bool); s[20:27] = s[28:35] = True
    T.f["still"] = s
    got, left = X.cut_dist(T)
    st = [(a, b) for k, a, b, _, _ in got if k == "still"]
    assert st == [(9, 17), (17, 25)]                         # frame numbers: row - 10


@pytest.mark.parametrize("v", VERS)
def test_j_before_k_and_nested(v):
    tr = wiggly(); T = X.track(tr); base = rows(tr, v)
    turn = T.turn / np.maximum(T.dp, X.DP_FLOOR)
    for _, r in base.iterrows():
        e = T.s0 + int(np.floor(r.u0 + 1e-6))
        assert e - T.s0 <= r.u0 + 1e-6                       # J's last frame is at or before the start of K
        have = min(16, e)
        assert np.allclose(r[X.JT[:have]].astype(float), turn[e - have:e][::-1])
        assert r[X.JT[have:]].isna().all() and r.j16_missing == 16 - have
        assert r.j16_presnap == min(have, max(0, T.s0 - (e - have)))
        # J = 4 summaries use only the first 4 raw columns' moves
        assert np.isclose(r.j4_net, T.turn[e - 4:e].sum()) and np.isclose(r.j4_brake, np.minimum(T.dlv[e - 4:e], 0).sum())
    # changing what happens well after the start of a K (beyond S1's 2 frames) leaves its J alone
    k = base[base.u0 >= 20].iloc[0]; cut = T.s0 + int(np.floor(k.u0)) + 3
    tr2 = dict(tr, x=tr["x"].copy()); tr2["x"][cut:] += np.linspace(0, 4, len(tr["x"]) - cut)
    j = X.j_feats(X.track(tr2), k.u0, k.speed_in)
    assert all(np.isclose(j[c], k[c], equal_nan=True) for c in X.JT + X.JV + ["j16_straight", "j16_angsin"])


@pytest.mark.parametrize("v", VERS)
def test_still_before_snap_gives_zero_j(v):
    rng = np.random.default_rng(0)
    run = np.r_[np.zeros(15), np.cumsum(np.minimum(np.arange(1, 31) * 0.05, 0.6))]
    k = rows(game(run + rng.normal(0, 0.002, 45), rng.normal(0, 0.002, 45), 10), v).iloc[0]
    last = 10 + int(np.floor(k.u0))
    jt = k[X.JT].to_numpy(float); jv = k[X.JV].to_numpy(float)
    m = last - 1 - np.arange(16)                             # move number of each J column
    pre = (m >= 0) & (m < 10)                                # pre-snap moves
    assert pre.sum() >= 8 and (jt[pre] == 0).all() and (jv[pre] == 0).all()
    assert k.moving_at_snap == False  # noqa: E712


def test_filled_marks():
    n = 12
    leg = np.arange(1, 21) * 0.5
    x = np.r_[leg, np.full(n, leg[-1]), np.full(20, leg[-1])]; y = np.r_[np.zeros(20), np.zeros(n), leg]
    T = X.track(game(x, y))
    assert T.filled.sum() >= n - 4 and abs(T.turn[T.mv_filled].sum()) > 0.5 * np.pi / 2
    x = np.r_[np.zeros(15), leg]
    T = X.track(game(x, np.zeros_like(x), 10))
    assert not T.filled.any() and not T.mv_filled.any()
    for v in VERS:
        assert (rows(game(x, np.zeros_like(x), 10), v).n_filled == 0).all()


def test_short_dip_is_filled_not_still():
    """A sharp reversal without a pause: filled moves inside a K, no Still row, Effort off with 2+ filled."""
    t = np.arange(1, 16) * DT; out = 5 * t - 0.5 * (5 / 1.5) * t ** 2
    x = np.r_[0, out, out[-1] - 0.5 * (5 / 1.5) * t ** 2]
    for v in VERS:
        r = rows(game(x, np.zeros_like(x)), v, True)
        assert not r.still.any() and r.n_filled.max() >= 1


@pytest.mark.parametrize("v", VERS)
@pytest.mark.parametrize("nf", [1, 2, 3])
def test_left_out_by_filled_frames(v, nf):
    """1 filled frame = 2 filled moves: kept, Effort on. 2+ filled frames: left out, Effort 0."""
    T = X.track(wiggly(seed=1)); T.filled[:] = False
    k = X.build(wiggly(seed=1), v, T=T)[0][1]
    f0 = T.s0 + int(np.ceil(k["u0"])) + 1; assert f0 - T.s0 + nf - 1 <= k["u1"]
    T.filled[f0:f0 + nf] = True; T.mv_filled = T.filled[:-1] | T.filled[1:]
    r = X.build(wiggly(seed=1), v, T=T)[0][1]
    assert r["n_filled_frames"] == nf and r["old_filled"]
    assert r["mostly_filled"] == (nf >= 2) and (np.hypot(r["eff_cos"], r["eff_sin"]) == 0) == (nf >= 2)


def test_effort_threshold_uses_average_speed():
    eff = np.array([[1.0, 0.5, 0.5], [3.0, 0.1, 0.1]])       # at 2 yd/s: 0.3
    def core(net):
        u = np.arange(5.0); q = {"x": 0.2 * u, "y": 0 * u, "speed": np.full(5, 2.0), "psi": net * u / 4, "u": u, "dp": np.full(4, 0.2)}
        return X.k_core(q, eff, 0)
    a, b = core(0.29), core(0.31)
    assert a["eff_small"] and a["eff_sin"] == 0 and not b["eff_small"] and b["eff_sin"] == 1
    nm = {"phi1": 1.0096, "phi2": -0.2079, "sd": 0.035}
    e = X.effort_thresholds(nm, speeds=(1.0, 3.0, 6.0), n_runs=60)
    for v in VERS:
        assert (np.diff(e[v][:, 1]) < 0).all() and (np.diff(e[v][:, 2]) < 0).all()


def test_leftover_labels_and_still_turning():
    n = 12; leg = np.arange(1, 24) * 0.5
    x = np.r_[leg, np.full(n, leg[-1]), np.full(23, leg[-1])]; y = np.r_[np.zeros(23), np.zeros(n), leg]
    r, left = X.build(game(x, y), "dist")
    why = [z[2] for z in left]
    assert why.count("stop") == 1 and why.count("end") == 1
    T = X.track(game(x, y)); st = [q for q in r if q["still"]]
    assert len(st) == 1 and abs(st[0]["net_turn"]) > 1.2
    assert np.isclose(sum(q["abs_turn"] for q in r) + sum(z[3] for z in left), np.abs(T.turn).sum())
    assert [z[2] for z in X.build(wiggly(), "frames")[1]] == ["end"]


@pytest.mark.parametrize("factor", [0.8, 1.2])
def test_warp(factor):
    from p1.preprocess import time_warp
    tr = wiggly(n=61); w = X.warp(tr, factor)
    x, y = time_warp(tr["x"], tr["y"], factor)
    assert np.allclose(w["x"], x) and np.allclose(w["y"], y) and w["k"][0] == -10 * factor   # -10 stays on the grid
    tr9 = {k: (z[1:] if isinstance(z, np.ndarray) else z) for k, z in tr.items()}
    w9 = X.warp(tr9, factor); s = np.flatnonzero(w9["k"] == 0)[0]
    assert np.isclose(w9["x"][s], tr["x"][10]) and (np.diff(w9["k"]) == 1).all()


@pytest.mark.parametrize("v", VERS)
def test_shift(v):
    T = X.track(wiggly()); cut = X.cut_frames if v == "frames" else X.cut_dist
    a = cut(T)[0][0][3]; b = cut(T, 2)[0][0][3]
    assert np.allclose(a["u"][2:], b["u"][:3])
    r, left = cut(T, 2); iv = sorted([q[1:3] for q in r] + [z[:2] for z in left])
    assert iv[0][0] == 0 and iv[-1][1] == T.n and all(abs(p[1] - q[0]) < 1e-6 for p, q in zip(iv[:-1], iv[1:]))


def test_floor_and_bounds():
    for seed in range(8):
        for v in VERS:
            k = rows(wiggly(seed=seed, stop=(30, 33)), v)
            assert np.abs(k[X.TURN].to_numpy(float)).max() <= 1 + 1e-9
            assert (k.path_floored == (k.path < 0.75)).all()


def test_real_loading_dev_only_and_k_is_additive():
    cfg = load_config(); u = data.game_units(cfg)
    assert (u.split != "test").all()
    test_ids = set(pd.read_parquet(cfg["paths"]["out"] / "data" / "splits.parquet").query("split == 'test'").nfl_id)
    u = u.sample(6, random_state=0); trs = data.game_trajectories(u, cfg, pre_snap=True)
    X.assert_dev(trs)
    assert not {t["nfl_id"] for t in trs} & test_ids
    for t in trs:
        assert (np.diff(t["k"]) == 1).all() and t["k"][0] in (-10, -9) and len(t["k"]) == len(t["x"])
        for v in VERS:
            r = rows(t, v)
            assert np.isfinite(r[X.K_COLS].to_numpy(float)).all()
            if v == "frames":
                assert (r[r.u0 == 0].j12_missing > 0).all() and (r[r.u0 == 4].j16_missing > 0).all()
                assert (r[r.u0 >= 8].j16_missing == 0).all()
    with pytest.raises(AssertionError):
        X.assert_dev([dict(trs[0], split="test")])
    reps = data.drill_reps(cfg).sample(4, random_state=0)
    for t in data.drill_trajectories(reps, cfg):
        assert t["nfl_id"] not in test_ids
        for v in VERS:
            r = rows(t, v)
            assert np.isfinite(r[X.TURN + X.DSPD + X.EFFORT + X.SHAPE].to_numpy(float)).all()
            assert r[X.FACING].isna().all().all() and (r[[f"j{n}_presnap" for n in X.JS]] == 0).all().all()
            assert r.iloc[0].u0 == 0 and r.iloc[0].j16_missing == 16
