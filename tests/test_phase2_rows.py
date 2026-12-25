"""Phase 2, A4, A1 and A2: answers worked out by hand."""
import numpy as np
import pytest

from p1 import phase2_clock as K


def made(n_players=50, frames=20, plays=6):
    pl = np.repeat(np.arange(n_players), frames * plays); fr = np.tile(np.arange(frames), n_players * plays); return pl, fr, pl % 5


def test_clock_finds_a_column_that_is_only_time():
    pl, fr, fold = made(); z = np.zeros(len(pl), int)
    for v in (fr * 2., (fr % 4).astype(float)):                      # rising, and repeating every 4 frames
        p, plain, _ = K.predict(v, z, fr, fold, 1, 20); D = np.ones((3, 50)); a, b = K.explained(v, np.ones(len(v)), pl, fold, (p, plain), D); assert a[0] > 99 and abs(b[0]) < 1e-6


def test_clock_explains_nothing_of_noise_and_label_helps_where_it_should():
    pl, fr, fold = made(); rng = np.random.default_rng(0); z = np.zeros(len(pl), int); v = rng.normal(size=len(pl)); D = np.ones((3, 50)); p, plain, _ = K.predict(v, z, fr, fold, 1, 20); assert abs(K.explained(v, np.ones(len(v)), pl, fold, (p,), D)[0][0]) < 1.5
    lab = np.repeat(rng.integers(0, 2, 300), 20); v = np.where(lab == 1, fr, -fr).astype(float); p, _, more = K.predict(v, z, fr, fold, 1, 20, lab, 2); a, b = K.explained(v, np.ones(len(v)), pl, fold, (p, more), D); assert a[0] < 10 and b[0] > 95


def test_nothing_of_a_player_is_used_for_himself():
    """One player with huge values must not change his own prediction."""
    pl, fr, fold = made(); z = np.zeros(len(pl), int); v = np.zeros(len(pl)); v[pl == 7] = 1000.; p, _, _ = K.predict(v, z, fr, fold, 1, 20); assert p[pl == 7] == pytest.approx(0) and p[fold == 3].max() > 0


from p1 import phase2_near as N, phase2_own as O


def test_slid_layers_have_the_same_frames_each():
    play = np.repeat([0, 1, 2], [12, 5, 20]); ok = np.ones(37, bool); ok[30:] = False; i, at = O.slid(play, ok, np.random.default_rng(0)); assert set(play[i]) == {0, 2}   # 5 frames is too short
    for p in (0, 2):
        for j in range(4): assert sorted(at[play[i] == p, j]) == sorted(i[play[i] == p])
    a = at[play[i] == 0]; assert all((np.abs(a[:, x] - a[:, y]) >= 3).all() for x in range(4) for y in range(x))


def test_pick_takes_each_play_the_same():
    p = np.repeat([4, 9], [30, 3]); r = O.pick(p, np.ones(33, bool), np.random.default_rng(0)); assert (p[r] == 4).sum() == 5 and (p[r] == 9).sum() == 3 and len(set(r)) == 8


def test_trees_find_a_link_between_two_columns_that_look_the_same_alone():
    rng = np.random.default_rng(1); n = 4000; a = rng.normal(size=n); X = np.c_[a, a]; X[n // 2:, 1] = rng.permutation(X[n // 2:, 1]); y = (np.arange(n) < n // 2).astype(int); f = rng.integers(0, 5, n); p, _ = O.trees(X, y, np.ones(n), f, 2); assert (p.argmax(1) == y).mean() > .85
    p, _ = O.trees(X[:, :1], y, np.ones(n), f, 2); assert abs((p.argmax(1) == y).mean() - .5) < .05


def test_nearest_leaves_out_his_own_plays_and_teammates():
    X = np.arange(40, dtype=np.float32)[:, None]; player = np.arange(40) // 2; play = np.arange(40) // 4; every = {"everyone": np.ones(40, bool), "even": np.arange(40) % 2 == 0}; f = N.search(X, np.array([20, 0]), np.ones(40, bool), every, player, play, 1); e = f["everyone"][0]; assert set(e[:2]) == {19, 18} or e[0] == 19; assert not set(e) & {20, 21, 22, 23} and set(e[:4]) == {19, 18, 17, 24}
    ev = f["even"][0]; assert (ev[:18] % 2 == 0).all() and (ev[:18] >= 0).all() and (ev[18:] == -1).all() and list(f["even"][1][:3]) == [4, 6, 8]; assert np.all(np.diff(np.abs(e - 20)) >= 0)


def test_luck_keeps_time_position_and_other_players():
    import pandas as pd
    rng = np.random.default_rng(0); n = 3000; Z = pd.DataFrame({"frame": rng.integers(0, 40, n), "player": rng.integers(0, 60, n), "position": "WR"}); Z["position"] = np.where(Z.player % 2, "WR", "OL"); Z["play"] = rng.integers(0, 300, n); q = np.arange(50); r = N.lucky(q, np.ones(n, bool), Z, "same time and position", rng); assert (r >= 0).all(); a, b = Z.iloc[np.repeat(q, 20)].reset_index(), Z.iloc[r.ravel()].reset_index(); assert ((a.frame - b.frame).abs() <= 3).all() and (a.position == b.position).all() and (a.player != b.player).all() and (a.play != b.play).all()


def test_agree():
    assert N.agree("same", np.array(["a", "b"]), np.array([["a", "b"], ["b", ""]])) == pytest.approx([50, 100]); assert N.agree("number", np.array([1.]), np.array([[2., 4., np.nan]])) == pytest.approx([2])
