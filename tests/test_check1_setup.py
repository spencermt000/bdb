"""Phase 1 check, the shared setup: small examples worked out by hand."""
import numpy as np
import pandas as pd

from p1 import check1_setup as S

NM = {"phi1": 1.0096, "phi2": -.2079, "sd": .035}


def test_cuts_come_back_one_to_one_closest_first():
    j, s = S.came_back([10, 20, 30], [21, 12, 33]); assert j.tolist() == [1, 0, -1]; np.testing.assert_allclose(s, [.2, .1, np.nan])
    j, s = S.came_back([10, 12], [12]); assert j.tolist() == [-1, 0] and s[1] == 0                        # one new cut can't answer for two
    assert S.came_back([30], [33], .3)[0].tolist() == [0] and S.came_back([10], [])[0].tolist() == [-1] and len(S.came_back([], [3])[0]) == 0


def plays(): return pd.DataFrame([("games", 1, "WR", "", 50), ("games", 2, "WR", "", 40), ("games", 2, "WR", "", 39), ("games", 3, "WR", "", 62), ("games", 3, "WR", "", 63), ("games", 1, "WR", "", 50), ("games", 4, "TE", "", 50), ("combine", 5, "WR", "a", 50), ("combine", 6, "WR", "a", 45), ("combine", 7, "WR", "b", 50), ("combine", 8, "DB", "a", 50)], columns=["data", "player", "position", "drill", "frames"])


def test_other_plays():
    D = plays(); w, n, few = S.others(D, 0); assert sorted(w[0]) == [1, 3] and n[0] == 2 and few[0]                       # 40 is 80% of 50, 39 isn't; 50 is 80% of 62.5; never his own
    assert w[6].tolist() == [] and w[7].tolist() == [8] and w[8].tolist() == [7]
    assert sorted(S.others(D, 0, "drill")[0][7]) == [8, 9] and sorted(S.others(D, 0, "position")[0][7]) == [8, 10] and sorted(S.others(D, 0, "position")[0][0]) == [1, 3, 6]


def test_only_plays_still_running_count():
    D = plays(); assert sorted(S.others(D, 3.9)[0][0]) == [1, 3] and S.others(D, 4.0)[0][0].tolist() == [3]               # 40 frames = frames 0 to 39
    w, n, few = S.others(D, 5.0); assert n[0] == 0 and few[0] and w[0].tolist() == []                                    # he has ended himself
    w, n, _ = S.others(D, [4.0, 0], rows=[0, 7]); assert w[0].tolist() == [3] and w[1].tolist() == [8] and n.tolist() == [1, 1]
    assert S.others(D, 4.0, who=False)[0] is None


def test_other_plays_equal_trying_every_pair():
    r = np.random.default_rng(1); D = pd.DataFrame({"data": r.choice(["games", "combine"], 300), "player": r.integers(0, 12, 300), "position": r.choice(["WR", "DB"], 300), "frames": r.integers(10, 80, 300)}); D["drill"] = np.where(D.data == "combine", r.choice(["a", "b"], 300), "")
    for tested in (None, "drill", "position"):
        for s in (0, 2.3):
            w, n, few = S.others(D, s, tested)
            for i, p in enumerate(D.itertuples()):
                k = [j for j, q in enumerate(D.itertuples()) if q.player != p.player and q.data == p.data and (tested == "position" or q.position == p.position) and (tested == "drill" or q.drill == p.drill) and min(p.frames, q.frames) >= .8 * max(p.frames, q.frames) - 1e-9 and min(p.frames, q.frames) > 10 * s]
                assert sorted(w[i]) == k and n[i] == len(k) and few[i] == (len(k) < 5)


def test_gain():
    assert S.gain(60, 20) == 50 and S.gain(20, 20) == 0 and S.gain(100, 5) == 100


def test_ranges():
    v, pl, pos = [0, 2, 10, 5, 99], [1, 1, 2, 3, 4], ["WR", "WR", "WR", "DB", "LB"]; z = S.ranges(v, pl, pos); assert z[0, 0] == ((1 + 10) / 2 + 5) / 2 and z[1, 0] == (1 + 5) / 2 and z[2, 0] == (10 + 5) / 2
    a = np.random.default_rng(0).random((5, 2)); q = S.ranges(np.c_[a, a[:, 0] - a[:, 1]], pl, pos, every=True); np.testing.assert_allclose(q[:, 0] - q[:, 1], q[:, 2])      # the same redraws for every column


def test_noise():
    x = np.arange(4000) / 100; a, b = S.noisy_copy(x, x, NM, .5, "games", 7), S.noisy_copy(x, x, NM, 1., "games", 7); assert np.abs((b[0] - x) - 2 * (a[0] - x)).max() < .0151 and not np.allclose(a[0], a[1])
    assert np.array_equal(a[0], S.noisy_copy(x, x, NM, .5, "games", 7)[0]) and not np.array_equal(a[0], S.noisy_copy(x, x, NM, .5, "combine", 7)[0]) and not np.array_equal(a[0], S.noisy_copy(x, x, NM, .5, "games", 8)[0]); assert abs(np.std(b[0] - x) / .035 - 1) < .15


def test_a_play_through_all_layers():
    x = np.r_[np.zeros(10), np.linspace(0, 15, 31)[1:], np.full(20, 15.)]; y = np.r_[np.zeros(40), np.linspace(0, 10, 21)[1:]]; k = np.arange(len(x)); t = {"data": "combine", "id": 1, "k": k, "x": x, "y": y, "left": None, "defense": None}; X, Z, i, old, F, bad = S.w_play((t, NM, np.arange(1., 18), True)); assert i["frames"] == 60 and not bad and len(Z) == 60
    for l, q in X.groupby("layer"): assert (q.first_frame.to_numpy()[1:] == q.last_frame.to_numpy()[:-1]).all() and (q.last_frame > q.first_frame).all(), l
    p = X[X.layer == "path"]; assert len(p) >= 2 and p.finished.tolist() == [True] * (len(p) - 1) + [False] and p.corner_frame.iloc[0] < p.last_frame.iloc[0] and abs(p.length.sum() - 25) < 1; assert X[X.layer.isin(["layer 4", "average speed", "direction"])].groupby("layer").size().tolist() == [14, 14, 14]; f = X[X.layer == "direction"].reset_index(drop=True); s = X[X.layer == "layer 4"].reset_index(drop=True); assert ((f.type == 0) == (s.type == 0)).all() and f.type[13] == 3
