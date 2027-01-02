import itertools

import numpy as np
import pytest

from p1 import state_ssm as A

import ssm


def plays(n=12, T=40, D=2, seed=0):
    rng = np.random.default_rng(seed); O = []
    for _ in range(n): z = np.repeat(rng.integers(3, size=9), rng.integers(3, 9, 9))[:T]; O.append(rng.normal(size=(len(z), D)) * .4 + 2 * np.c_[z == 1, z == 2])
    return O


def untouched(K, D): return ssm.HSMM(K, D, observations="gaussian")


def test_plain_fit_is_the_package_fit():
    X = plays(); m, u = A.make(4, 2, False), ssm.HMM(4, 2, observations="gaussian"); u.transitions.log_Ps = m.transitions.log_Ps.copy(); A.start(m, X, (), 2); A.start(u, X, (), 2); m.observations.watch(X); s = m.fit(X, num_iters=15, initialize=False, verbose=0); t = u.fit(X, num_iters=15, initialize=False, verbose=0); assert np.allclose(s, t) and np.allclose(m.observations.o.mus, u.observations.mus) and np.allclose(m.transitions.transition_matrix, u.transitions.transition_matrix)


def test_one_matrix_gives_what_the_package_gives():
    X = plays(); np.random.seed(1); a = untouched(3, 2); np.random.seed(1); b = A.make(3, 2, True); b.transitions.rs, b.transitions.ps, b.transitions.Ps = a.transitions.rs.copy(), a.transitions.ps.copy(), a.transitions.Ps.copy(); b.transitions._transition_matrix = None; b.observations = a.observations
    for x in X:
        for u, v in zip(a.expected_states(x), b.expected_states(x)): assert np.allclose(np.sum(u, 0) if np.ndim(u) == 3 else u, np.sum(v, 0) if np.ndim(v) == 3 else v)
        assert (a.most_likely_states(x) == b.most_likely_states(x)).all()


def test_fit_is_the_package_fit():
    X = plays(); got = []
    for own in (False, True):
        np.random.seed(3); A.seed_numba(3); m = untouched(3, 2) if not own else None
        if own: m = A.make(3, 2, True); m.observations.watch(X)
        A.start(m, X, (), 3); np.random.seed(4); A.seed_numba(4); m.transitions.rs = np.array([4, 7, 2]); m.transitions.ps = np.full(3, .5); m.transitions.Ps = (1 - np.eye(3)) / 2; m.transitions._transition_matrix = None; s = m.fit(X, num_iters=6, initialize=False, verbose=0); got.append((s, getattr(m.observations, "o", m.observations).mus, m.transitions.rs, m.transitions.ps, m.transitions.Ps))
    for a, b in zip(*got): assert np.allclose(a, b)


@pytest.mark.parametrize("lengths", [False, True])
def test_chances_of_all_short_plays_add_up_to_1(lengths):
    m = A.make(3, 1, lengths); m.observations = ssm.observations.CategoricalObservations(3, 1, C=2); X = [np.array(v)[:, None] for v in itertools.product((0, 1), repeat=5)]; assert np.isclose(np.exp(A.score(m, X)).sum(), 1)
    if lengths: assert np.exp([m.log_likelihood(x) for x in X]).sum() > 1.5                    # the package's own score is too high


def test_plain_score_is_the_package_score():
    X = plays(); m, _ = A.fit(X, 3, False, rounds=3); assert np.isclose(A.score(m, X).sum(), m.log_likelihood(X))


def test_a_state_without_stays_keeps_its_curve():
    m = A.make(3, 2, True); t = m.transitions; t.rs, t.ps = np.array([3, 4, 5]), np.array([.2, .3, .4]); z = [np.array([0, 0, 1, 1, 1, 0]), np.array([1, 1, 0, 0])]; E = [(None, np.ones((1, 3, 3)), 0)]; t.m_step(E, None, None, None, None, z); assert t.rs[2] == 5 and t.ps[2] == .4 and (t.ps[:2] != [.2, .3]).all()
    with pytest.raises(ValueError): u = untouched(3, 2).transitions; u.m_step(E, None, None, None, None, z)


def test_numbers_and_labels_add_up():
    rng = np.random.default_rng(0); X = [np.c_[rng.normal(size=(20, 3)), rng.integers(4, size=20), rng.integers(2, size=20)] for _ in range(5)]; m = A.make(2, 5, True, (4, 2)); A.start(m, X, (4, 2), 0); o = m.observations.o; x = X[0]; no = np.zeros((20, 0)); ok = lambda d: np.ones(d.shape, bool); want = o.num.log_likelihoods(x[:, :3], no, ok(x[:, :3]), None) + sum(l.log_likelihoods(x[:, [3 + j]].astype(int), no, ok(x[:, [3 + j]]), None) for j, l in enumerate(o.lab)); assert np.allclose(o.log_likelihoods(x, no, None, None), want)
    m, s = A.fit(X, 2, True, (4, 2), rounds=4); assert np.isfinite(s).all() and np.isfinite(A.score(m, X)).all()


def test_same_seed_same_fit():
    X = plays(); a, b = (A.fit(X, 4, True, seed=5, rounds=5) for _ in range(2)); assert (a[1] == b[1]).all() and all((u == v).all() for u, v in zip(A.read(a[0], X), A.read(b[0], X)))


# ================================================================ the dial and the motion rule
def moving(n=14, T=60, seed=0):
    """Two motion rules: keep 0.9 and drift up, or swing around 0."""
    rng = np.random.default_rng(seed); X, Z = [], []
    for _ in range(n):
        z = np.repeat(rng.permutation(np.tile([0, 1], 4)), rng.integers(8, 16, 8))[:T]; x = np.zeros((len(z), 2))
        for i in range(1, len(z)): x[i] = (.9 * x[i - 1] + .3 if z[i] else -.7 * x[i - 1]) + rng.normal(size=2) * .1
        X.append(x); Z.append(z)
    return X, Z


@pytest.mark.parametrize("kappa", [0., 500.])
@pytest.mark.parametrize("motion", [False, True])
def test_dial_and_motion_rule_are_the_package(kappa, motion):
    np.random.seed(0); X, _ = moving(); a = A.make(3, 2, False, stay=kappa, motion=motion); b = ssm.HMM(3, 2, transitions="sticky", transition_kwargs=dict(alpha=1, kappa=kappa), observations="ar" if motion else "gaussian"); b.transitions.log_Ps = a.transitions.log_Ps.copy(); A.start(a, X, (), 2); A.start(b, X, (), 2); a.observations.watch(X); s, t = ((np.random.seed(7), m.fit(X, num_iters=12, initialize=False, verbose=0))[1] for m in (a, b)); a.observations.watch([])          # seeded: the package moves an empty motion rule to a random place
    assert np.allclose(s, t) and np.allclose(a.transitions.transition_matrix, b.transitions.transition_matrix) and all((u == v).all() for u, v in zip(A.read(a, X), A.read(b, X))) and np.isclose(A.score(a, X).sum(), b.log_likelihood(X)) and np.isclose(a.log_prior(), b.log_prior())
    if motion: assert np.allclose(a.observations.As, b.observations.As) and np.allclose(a.observations.Sigmas, b.observations.Sigmas)


def test_dial_off_is_the_old_fit():
    X = plays(); a, b = A.fit(X, 4, False, seed=5, rounds=8), A.fit(X, 4, False, seed=5, rounds=8, dial=0., motion=False); assert (a[1] == b[1]).all() and type(b[0].transitions).__name__ == "StationaryTransitions"


def test_motion_rule_never_looks_across_plays():
    X, _ = moving(); m = A.make(3, 2, False, motion=True); A.start(m, X, (), 0); no = lambda x: m.observations.log_likelihoods(x, None, None); alone = [no(x) for x in X]; m.observations.watch(X[::-1]); assert all(np.allclose(no(x), a) for x, a in zip(X, alone)); assert all(np.ptp(a[0]) < 1e-9 for a in alone)          # the first frame tells nothing


def test_motion_rules_are_found_again():
    X, Z = moving(40); m, _ = A.fit(X, 2, False, seed=1, motion=True); R = np.concatenate(A.read(m, X)); z = np.concatenate(Z); right = max((R == z).mean(), (R != z).mean()); assert right > .95; assert np.allclose(sorted(np.diag(a).mean() for a in m.observations.As), [-.7, .9], atol=.05)


def test_dial_makes_fewer_stays():
    X = plays(30); n = [sum((np.diff(z) != 0).sum() for z in A.read(A.fit(X, 6, False, seed=0, dial=d)[0], X)) for d in (0, 1, 1000)]; assert n[0] > n[1] >= n[2]
