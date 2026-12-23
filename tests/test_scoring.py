import numpy as np
from math import comb

from p1 import scoring as S


def test_knn_excludes_same_player():
    # query 0 has an identical rep from the same player (label 1) and further reps from others (label 0)
    D = np.array([[0, 0.0, 1, 1, 1], [0, 0, 1, 1, 1], [1, 1, 0, 1, 1], [1, 1, 1, 0, 1], [1, 1, 1, 1, 0]], float)
    lab = np.array([1, 1, 0, 0, 0]); player = np.array([7, 7, 8, 9, 10])
    q = np.array([True, False, False, False, False]); r = np.ones(5, bool)
    assert S.knn(D, lab, player, q, r, 2, k=1)[0] == 0


def test_knn_majority_and_tie_to_nearest():
    lab = np.array([0, 1, 1, 0, 2]); player = np.arange(5)
    D = np.full((6, 6), 9.0)
    lab = np.r_[lab, 2]; player = np.r_[player, 99]
    # query 5: distances to refs 0..4 = 1, 2, 3, 4, 5  -> votes 0:2, 1:2, 2:1 -> tie 0 vs 1, nearest is class 0
    D[5, :5] = [1, 2, 3, 4, 5]
    q = np.zeros(6, bool); q[5] = True; r = np.zeros(6, bool); r[:5] = True
    assert S.knn(D, lab, player, q, r, 3, k=5)[5] == 0
    D[5, :5] = [2, 1, 3, 4, 5]                 # nearest is now class 1
    assert S.knn(D, lab, player, q, r, 3, k=5)[5] == 1
    D[5, :5] = [5, 1, 2, 4, 3]                 # class 1 has 2 of the 3 nearest, k = 3
    assert S.knn(D, lab, player, q, r, 3, k=3)[5] == 1


def test_knn_no_finite_neighbour_is_minus_one():
    D = np.full((2, 2), np.inf); lab = np.array([0, 1]); player = np.array([1, 2])
    assert S.knn(D, lab, player, np.array([True, False]), np.array([False, True]), 2)[0] == -1


def test_bal_acc_and_chance():
    cls_group = np.array(["A", "A", "B", "B", "B"])
    Sx = np.array([[9, 10], [1, 10], [5, 5], [0, 5], [0, 5]], float)
    ba, per = S.bal_acc(Sx, cls_group, ["A", "B"])
    assert np.allclose(per, [0.5, 1 / 3]) and np.isclose(ba, (0.5 + 1 / 3) / 2)
    groups = ["DB", "DL", "EDGE", "OL", "TE", "WR"]
    cg = sum(([g] * n for g, n in zip(groups, [11, 11, 11, 10, 11, 16])), [])
    assert round(S.chance(cg, groups), 3) == 0.088


def test_tempo_thirds_within_cell_and_left_out():
    speed = np.r_[np.arange(30.0), np.arange(30.0) + 100, np.arange(6.0)]
    cell = np.array(["a"] * 30 + ["b"] * 30 + ["c"] * 6, object)
    train = np.ones(len(speed), bool)
    third, out = S.tempo_thirds(speed, cell, train, min_cell=15)
    for c in "ab":
        t = third[cell == c]
        assert (t == 0).sum() == 10 and (t == 2).sum() == 10      # thirds within each cell, not pooled
    assert (third[cell == "c"] == -1).all() and out == [("c", 6)]


def test_equal_refs():
    rng = np.random.default_rng(0)
    third = np.array([0] * 7 + [2] * 3 + [0] * 2 + [2] * 5)
    cell = np.array(["a"] * 10 + ["b"] * 7, object)
    slow, fast = S.equal_refs(third, cell, np.ones(17, bool), rng)
    for c in "ab":
        assert slow[cell == c].sum() == fast[cell == c].sum() == {"a": 3, "b": 2}[c]
    assert not (slow & (third != 0)).any() and not (fast & (third != 2)).any()


def test_mirror_distance():
    x = np.array([[0.1, 0.5, -0.2, 0.3, 0.0, 0.4]])
    assert S.dist2(x, S.mirror(-x, True, False), False)[0, 0] == 0      # a curve and its mirror image
    assert S.dist2(x, S.mirror(x, False, False), False)[0, 0] == 0      # unsigned columns are not changed
    th = np.array([0.3, -1.0, 2.0, 0.5, 0.1])
    c = np.r_[np.cos(th), np.sin(th)][None]; cm = np.r_[np.cos(-th), np.sin(-th)][None]
    assert np.isclose(S.dist2(c, S.mirror(cm, True, True), True)[0, 0], 0)


def test_dist2_overlap():
    a = np.array([[1.0, 2, 3, np.nan, np.nan, np.nan]]); b = np.array([[1.0, 2, 5, 4, 4, 4]])
    assert np.isinf(S.dist2(a, b, False, min_ov=5)[0, 0])
    assert np.isclose(S.dist2(a, b, False, min_ov=3)[0, 0], 4 / 3)


def test_hit_prob():
    assert S.hit_prob(0, 50, 1000) == 1 and S.hit_prob(1, 50, 1000) == 0          # fewer distractors: rank 1 only
    N, r, n = 1200, 3, 1000
    assert np.isclose(S.hit_prob(r, N, n), comb(N - r, n) / comb(N, n))
    assert S.hit_prob(300, 1200, 1000) == 0


def test_mirror_kmeans_merges_mirror_images():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.05, (40, 3)) + [2, 0, 1]           # dim 0 is signed
    b = a.copy(); b[:, 0] *= -1                             # mirror images of the same shape
    c = rng.normal(0, 0.05, (40, 3)) + [0, 3, -2]
    V = np.r_[a, b, c]; sgn = np.array([True, False, False])
    Z, mu, sd = S.mirror_z(V, sgn)
    assert np.allclose(mu[0], 0)                            # mirroring negates the signed dimension in z-space
    C, lab, flip, _ = S.mirror_kmeans(Z, sgn, 2, n_init=3)
    assert len(set(lab[:80])) == 1 and lab[80] != lab[0]    # a and its mirror share one type
    assert flip[:40].sum() in (0, 40) and flip[40:80].sum() == 40 - flip[:40].sum()


def test_combine_keeps_inf_not_nan():
    from p1.fs5 import FS5
    M = np.array([[[0.0, np.inf], [1.0, 2.0]], [[0.0, np.inf], [3.0, 1.0]]])
    Mm = {1: np.array([[0.0, np.inf], [0.5, 2.0]])}
    D = FS5._combine(None, np.array([0.5, 0.5]), [0, 1], M, Mm)
    assert not np.isnan(D).any() and np.isinf(D[0, 1]) and np.isclose(D[1, 0], min(2.0, 0.75))


def test_dip_matches_reference_package():
    # values from the `diptest` package (0.12.0) on the same draws
    from p1.dip import dip
    rng = np.random.default_rng(0)
    xs = [rng.normal(size=50), np.r_[rng.normal(0, 1, 100), rng.normal(3, 1, 80)], rng.exponential(size=300),
          rng.integers(0, 5, 40).astype(float), rng.uniform(size=1000)]
    ref = [0.043338, 0.031094, 0.014858, 0.1125, 0.013282]
    assert np.allclose([dip(x) for x in xs], ref, atol=1e-6)
    assert np.isclose(dip(np.arange(100.0)), 1 / 200)


def test_n_eff_players_as_unit():
    from p1.dip import n_eff
    rng = np.random.default_rng(1)
    player = np.repeat(np.arange(50), 40)
    iid = rng.normal(size=2000)
    clustered = np.repeat(rng.normal(size=50), 40) + 1e-6 * rng.normal(size=2000)
    assert n_eff(iid, player, rng) > 1000
    assert n_eff(clustered, player, rng) < 80


def test_typesplit_finds_nothing_in_one_blob_and_splits_two():
    from p1 import dip as DIP, typesplit as TS
    rng = np.random.default_rng(2)
    sgn = np.zeros(4, bool); sgn[:2] = True
    player = np.repeat(np.arange(60), 50); group = player % 3; w = np.ones(len(player))
    one = rng.normal(size=(3000, 4))
    two = one + np.where(rng.random(3000) < 0.5, 4.0, -4.0)[:, None] * np.r_[0, 0, 1, 0]
    tab = DIP.null_table()
    t1 = TS.Tree(one, sgn, w, player, group, TS.halves(player, group, rng), tab).fit()
    t2 = TS.Tree(two, sgn, w, player, group, TS.halves(player, group, rng), tab).fit()
    assert not any(n["passed"] for n in t1.nodes)
    assert sum(n["kept"] for n in t2.nodes) == 1


def test_cut_tools():
    from math import comb
    from p1.cutnoise import ar1_var_factor, binseg, best_gain
    for k in (3, 4, 5):
        assert np.isclose(ar1_var_factor(k, 0.0), comb(2 * k, k))
    rng = np.random.default_rng(0)
    Z = rng.normal(0, 0.1, (60, 3)); Z[30:, 0] += 3.0
    st = np.zeros(60, bool); thr = np.full(100, 1.0)
    assert binseg(Z, 0, 60, thr, 2, st) == 2 and st[30]
    st2 = np.zeros(60, bool)
    assert binseg(rng.normal(0, 0.1, (60, 3)), 0, 60, np.full(100, 50.0), 2, st2) == 1
    assert best_gain(Z, 0, 60, 2) > 20
