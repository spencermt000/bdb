"""Phase 1 check, step 1: small examples worked out by hand."""
import numpy as np
import pandas as pd

from p1 import check1_made as M, check1_pieces as K, speedfix as X


def curve(*z): f, v = zip(*z); return np.interp(np.arange(f[-1] + 1), f, v)


def test_right_highs_and_lows():
    A, small = M.right_points(curve((0, 2), (10, 3.5), (15, 3.2), (25, 4.7))); assert len(A) == 0 and small.tolist() == [[10, 10], [15, 15]]      # up 1.5, down 0.3, up 1.5
    A, _ = M.right_points(curve((0, 6), (10, 4.5), (15, 4.8), (25, 3.3))); assert len(A) == 0
    A, _ = M.right_points(curve((0, 2), (10, 5), (20, 5), (26, 3))); np.testing.assert_allclose(A, [[10, 20, 2, 6]])                               # level at the top, smaller change = the fall
    A, _ = M.right_points(curve((0, 5), (5, 5.2), (15, 3), (20, 6))); np.testing.assert_allclose(A, [[15, 15, 2.2, 10]])                          # the first 0.2 is no change; the fall counts from the 5.2
    A, _ = M.right_points(curve((0, 2), (10, 5), (13, 4.8), (16, 5.1), (26, 2))); np.testing.assert_allclose(A[:, :2], [[16, 16]])                # two tops: the higher one
    assert len(M.right_points(np.full(40, 3.))[0]) == 0 and len(M.right_points(curve((0, 3), (10, 3.3), (20, 3)))[0]) == 0


def test_right_points_equal_the_rule_found_another_way():
    for i in range(400):
        v = M.speed_plan(np.random.default_rng([5, i]), i % 6); A, _ = M.right_points(v); t = X.turning_points(v, .4); assert len(t) == len(A) and all(a <= f <= b for f, (a, b, *_) in zip(t, A)); assert v.min() >= 1 - 1e-9 and v.max() <= 9.5 + 1e-9 and len(v) >= 30


def test_meet_and_luck():
    a = np.array; assert M.meet(a([10., 30.]), a([20., 30.]), a([15., 16., 33.])).tolist() == [0, -1] and M.meet(a([10.]), a([20.]), a([22.])).tolist() == [0] and M.meet(a([10.]), a([20.]), a([23.])).tolist() == [-1]
    assert M.meet(a([10., 13.]), a([10., 13.]), a([12.])).tolist() == [-1, 0] and M.luck(a([10.]), a([10.]), a([[10.], [30.]])).tolist() == [.5]


def test_versions_really_start_and_end_there():
    k = np.arange(-9, 40); x = np.arange(49.); V = K.versions(k, x, x, {"05": (x, x), "1": (x, x)}); q = V["first 5 frames removed"]; assert q[0][0] == 0 and len(q[0]) == 35 and q[1][0] == 14 and q[3:] == (5, 39); q = V["last third removed"]; assert q[0][0] == -9 and q[0][-1] == 26 and q[4] == 26
    k = np.arange(13); x = np.arange(13.); V = K.versions(k, x, x, {"05": (x, x), "1": (x, x)}); assert V["first 10 frames removed"] is None and V["first 5 frames removed"] is not None


def test_came():
    h, m, new = K.came(np.array([10, 20, 40]), np.array([13, 21, 50])); assert h.tolist() == [[False, False, True], [True, True, True], [False] * 3] and np.isnan(m[0]) and m[1] == 1 and new == 2
    assert K.came(np.zeros(0, int), np.array([4]))[2] == 1 and K.came(np.array([4]), np.zeros(0, int))[2] == 0


def test_an_unchanged_play_keeps_every_cut_and_random_cuts_keep_the_smallest_piece():
    t = np.arange(80); s = np.interp(t, [0, 15, 30, 45, 60, 79], [1, 7, 2, 6, 3, 7]); a = np.radians(np.interp(t, [0, 20, 30, 50, 58, 79], [0, 0, 90, 90, -30, -30])); x, y = np.cumsum(s / 10 * np.sin(a)), np.cumsum(s / 10 * np.cos(a)); c = K.cut(t, x, y); assert min(len(c[r]) for r in K.ROWS) >= 1
    for r in K.ROWS:
        h, m, new = K.came(c[r], K.cut(t, x, y)[r]); assert h.all() and not new and (m == 0).all(); R = K.random_like(c, r, np.random.default_rng(0)); assert R.shape == (20, len(c[r])) and R.min() >= 1 and R.max() <= (79 if "path" in r else 78) and len(K.sizes(c)[r]) == len(c[r])
        if r == "speed": assert np.diff(np.c_[np.zeros(20), R, np.full(20, 79)]).min() >= 3
        if r == "angle": assert np.diff(R).min() >= 1


def test_share_and_score():
    F, off = np.array([10., 31., 50.]), np.array([0, 2, 2, 3]); assert K.share(np.array([11., 30.]), F, off, np.array([0, 1]), 2.).tolist() == [.5, .5]
    q = pd.DataFrame({"play": [0, 0, 1, 2], "player": [1, 1, 2, 3], "position": ["WR", "WR", "WR", "DB"], "hit": [1, 0, 1, 1], "hit1": 0, "hit3": 1, "other": [.5, .5, 0, 0], "random": 0., "moved": [.1, np.nan, 0, 0], "others": [9, 9, 9, 2]}); z = K.score(({}, q, False)); assert z["cuts"] == 3 and z["came back"] == 75 and z["other plays"] == 25 and abs(z["gain over other plays"] - 100 * 50 / 75) < 1e-9; assert K.score(({}, q, True))["came back"] == (75 + 100) / 2


def test_right_answers_of_a_made_up_turn_are_found():
    from p1 import cutnoise as N, turncut as T
    v = np.full(70, 6.); d = np.interp(np.arange(70), [0, 30, 40, 69], [0, 0, 90, 90]); k, x, y = T.positions(v, d, 0); c = K.cut(k, *N.add_tracking_noise(x, y, {"phi1": 1., "phi2": -.2, "sd": .035}, 0., np.random.default_rng(0))); assert (M.meet(np.array([30., 40.]), np.array([30., 40.]), c["angle"].astype(float)) >= 0).all() and M.meet(np.array([30.]), np.array([40.]), c["path corner"].astype(float))[0] >= 0
