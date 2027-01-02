import numpy as np

from p1 import state_more as M, state_real as R


def test_jobs():
    J = M.jobs(); assert len(set(J)) == len(J) == 4 * (20 + 5 * 2 * 4) and len({M.name_of(a) for a in J}) == len(J); s = {a[1:]: M.seed(a) for a in J}; assert len(set(s.values())) == len(s)


def test_seeds_of_the_last_run():
    old = lambda what, r, p: int(np.random.default_rng([R.SEED, 3, r, p, what == "half"]).integers(2 ** 31)); f = next(iter(M.FITS)); assert M.seed((f, "start", 0, 0, 3)) == old("start", 3, 0) and M.seed((f, "half", 4, 1, 0)) == old("half", 4, 1)


def test_best_of():
    t = np.array([1., 5, 3, 4]); S = np.array([[1, .1, .2, .3], [.1, 1, .4, .9], [.2, .4, 1, .5], [.3, .9, .5, 1]])
    v = M.best_of(t, S, 2); assert set(np.round(v, 6)) <= {.4, .9} and .9 in v          # start 2 is always the best of its group
    assert np.isclose(M.best_of(t, S, 1, draws=20000).mean(), S[np.triu_indices(4, 1)].mean(), atol=.01)
    W = np.arange(6.).reshape(2, 3); assert (M.best_of(np.array([1., 2]), None, 2, np.array([9., 1, 2]), W) == W[1, 0]).sum() >= 1 and (M.best_of(np.array([1., 2, 0]), None, 3, np.array([9., 1, 2]), np.arange(9.).reshape(3, 3)) == 3).all()
