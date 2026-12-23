import numpy as np

from p1 import speedfix as X, speedline as L
from p1.speedfull import cut as old_cut

path = lambda *p: np.concatenate([np.linspace(a, b, 8)[:-1] for a, b in zip(p[:-1], p[1:])] + [[p[-1]]])


def test_known_cuts():
    assert X.cut(path(0, 3, 1, 2)).tolist() == [7, 14] and len(X.cut(path(0, 5))) == 0
    assert len(X.cut(path(0, 3, 2.7, 4))) == 0 and X.cut(path(0, 3, 2.6, 4)).tolist() == [7, 14]


def test_first_small_change_is_no_cut_and_a_small_end_removes_nothing():
    assert len(X.cut(path(3, 3.1, 2))) == 0
    s = path(0, .9, .3, .6); assert X.cut(s).tolist() == [7] and len(old_cut(s)) == 0


def test_three_frames():
    s = np.r_[path(0, 2), .5, 2.5, path(2.5, 4, 1)]; f = X.found(s); c = X.cut(s)
    assert len(f) == 3 and len(c) == 1 and s[c[0]] == 4
    assert len(X.cut(np.r_[path(0, 2), 1, 1])) == 0


def test_random_curves_both_ways_and_against_the_other_definition():
    rng = np.random.default_rng(0)
    for _ in range(400):
        s = np.convolve(rng.normal(0, .5, 60).cumsum(), np.ones(4) / 4, "valid"); s = s - s.min(); f = X.found(s); n = len(s) - 1
        assert (n - X.found(s[::-1].copy())[::-1]).tolist() == f.tolist() == X.turning_points(s).tolist()
        assert (n - X.cut(s[::-1].copy())[::-1]).tolist() == X.cut(s).tolist() and (X.sides(s, f) >= .4 - 1e-9).all()
        assert (np.diff(np.r_[0, X.cut(s), n]) >= 3).all()


def test_fake_count():
    s = path(0, 5, 4.5, 6); line = np.array([.3, .6]); known = np.linspace(0, 6, len(s))
    assert X.count(s, known, line).tolist() == [2, 0] and X.count(s, s, line).tolist() == [0, 0]
    assert X.count(s, known, line, False).tolist() == [2, 0] and L.count(s, known, line)[1].tolist() == [2, 0]
