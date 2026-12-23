import numpy as np
import pandas as pd

from p1 import pathcut_step6 as S6, speedcombine as B


def test_segments():
    s = np.r_[np.linspace(0, 3, 10), np.linspace(2.7, 1, 9)]; t, Z = B.segments([(s, np.gradient(s, .1)), (s[:8], np.zeros(8))], [np.array([9]), np.zeros(0, int)])
    assert t.kind.tolist() == ["finished", "last", "no cuts"] and t.frames.tolist() == [9, 9, 7] and Z.shape == (3, 40) and abs(Z[0, 19] - 10) < 1e-9


def test_match():
    f = lambda **k: pd.DataFrame({"g": "WR", "kind": "last", **k}); a = f(frames=[10, 40], his_max=[5., 5.]); b = f(frames=[11, 12, 42, 40], his_max=[5.2, 5., 5., 6.])
    assert B.match(a, b).toarray().tolist() == [[1, 0, 0, 0], [0, 0, 1, 0]]


def make(n=24, seed=0):
    rng = np.random.default_rng(seed); k = rng.integers(0, 4, n); off = np.r_[0, np.cumsum(k)]; D = rng.random((5, 5)); D = D + D.T; np.fill_diagonal(D, 0); return off, rng.integers(0, 5, off[-1]), rng.integers(5, 12, off[-1]).astype(float), D


def test_pair_scores_are_step_6s():
    off, typ, fr, D = make(); pl = np.arange(len(off) - 1)
    for ratio in (0.0, 1.1):
        a, b = B.pair_scores(off, typ, fr, D, ratio), S6.pair_scores(off, typ, fr, D, pl, ratio); b[..., 1] /= 100; b[..., 3] /= 100; assert np.allclose(a, b, equal_nan=True)


def test_chance_has_the_same_years():
    """Reps from the same years look alike whatever the drill: no difference may be left."""
    late = np.r_[np.zeros(20, bool), np.ones(20, bool)]; dr = np.zeros(40, bool); dr[:9] = dr[20:22] = True; S = (late[:, None] == late[None]) * 100.0; np.fill_diagonal(S, np.nan); w = np.ones((3, 40)); y = B.drill_years(S, dr, late, w)
    assert all(np.allclose(y[m][0], y[m][1]) for m in (*B.MIX, "all pairs")) and y["one from each"][2][0] == 18 and y["both 2025"][2][0] == 1 and y["all pairs"][2][0] == 55


def test_same_player():
    pl = np.array([0, 0, 1, 1, 2, 2]); late = np.array([0, 0, 0, 0, 1, 1], bool); S = np.where(pl[:, None] == pl[None], 80.0, 30.0); a, b, n = B.same_player(S, pl, late, np.ones((2, 6)))
    assert a[0] == 80 and b[0] == 30 and n == 3                    # player 2 has nobody to compare with in 2025, so only the others count


def test_averages_use_the_same_drills():
    v = lambda x: np.full(5, x); R2 = pd.DataFrame([{"data": "a", "kind": "last", "length": "any", "measure": "m", "pairs from": "x", "used": u, "position": p, "same": v(s), "other": v(o)} for p, s, o, u in (("WR", 50., 10., True), ("WR", np.nan, 90., True), ("TE", 30., 10., True), ("TE", 0., 100., False), ("OL", np.nan, 5., True))]); a = B.averages(R2).iloc[0]
    assert (a.same, a.other, a.d, a.drills, a.positions) == (40, 10, 30, 2, 2)
