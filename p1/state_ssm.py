"""The add-on around the package `ssm` (CLAUDE_state_models.md, LOG.md 2027-01-01). The fitting is the package's own.

What it changes, and nothing else:
1. Numbers and labels can go into one model (input AB).
2. Speed, same math: one matrix instead of a copy for every frame, the count of steps between states as a matrix product instead of a loop, and how well each frame fits each state worked out for all plays at once.
3. A state without stays keeps its last length curve instead of crashing.
4. In the duration model the start chances add up to 1 when plays are scored. A play can start in the middle of a stay, every step of the stay equally likely.

Added for the type lengths (LOG.md, 2027-01-01, step 1), both off unless asked for: the dial (the package's StickyTransitions) and the motion rule (the package's AutoRegressiveObservations, its sums over plays done at once, same math)."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import warnings

import numpy as np
import ssm
import ssm.observations as obs
import ssm.transitions as trans
from ssm.messages import backward_pass, forward_pass
from ssm.util import collapse, replicate

LONGEST_SHAPE = 20                                          # the package's default: a length is 1 + a negative binomial with a shape of at most this
warnings.filterwarnings("ignore", "divide by zero encountered in log", RuntimeWarning)          # log(0) of a step that can't happen


class Both(obs.Observations):
    """The first columns are numbers that vary on their own, the last ones are labels (0, 1, ...). Each part is a class of the package."""
    def __init__(self, K, D, M=0, labels=()):
        super().__init__(K, D, M); self.n = D - len(labels); self.num = obs.DiagonalGaussianObservations(K, self.n, M); self.lab = [obs.CategoricalObservations(K, 1, M, C=c) for c in labels]

    def parts(self, d):
        return [(self.num, d[:, :self.n])] * (self.n > 0) + [(o, d[:, self.n + j:self.n + j + 1].astype(int)) for j, o in enumerate(self.lab)]

    def log_likelihoods(self, data, input, mask, tag):
        return sum(o.log_likelihoods(d, input, np.ones(d.shape, bool), tag) for o, d in self.parts(data))

    def m_step(self, expectations, datas, inputs, masks, tags, **kw):
        P = [self.parts(d) for d in datas]
        for j in range(len(P[0])): z = [p[j][1] for p in P]; P[0][j][0].m_step(expectations, z, inputs, [np.ones(v.shape, bool) for v in z], tags)


class Once(obs.Observations):
    """Any class of the package, asked once for all plays after every round instead of once per play."""
    def __init__(self, o): super().__init__(o.K, o.D, o.M); self.o = o; self.at, self.L = {}, None

    def watch(self, X):
        """X has to stay as it is, the same arrays, while this is on. Empty = off."""
        self.X, e = list(X), np.r_[0, np.cumsum([len(x) for x in X])].astype(int); self.at, self.L = {id(x): slice(a, b) for x, a, b in zip(self.X, e[:-1], e[1:])}, None

    def log_likelihoods(self, data, input, mask, tag):
        if id(data) not in self.at: return self.o.log_likelihoods(data, input, mask, tag)
        if self.L is None: Z = np.concatenate(self.X); self.L = np.ascontiguousarray(self.o.log_likelihoods(Z, np.zeros((len(Z), 0)), np.ones(Z.shape, bool), None))
        return self.L[self.at[id(data)]]

    def m_step(self, *a, **kw): self.o.m_step(*a, **kw); self.L = None


class Motion(obs.AutoRegressiveObservations):
    """A frame = the state's rule x the frame before + a fixed step + noise. The package's class, with all plays at once.

    A play's first frame has no frame before it. It fits every state the same (the package never learns that part), so it tells nothing."""
    def __init__(self, K, D): super().__init__(K, D, lags=1); self.pairs = np.triu_indices(2 * D + 1); self.watch([])

    def rows(self, X):
        """-> frame before, 1, frame itself, for every frame of every play, and which frames are the first of a play (their frame before is 0)."""
        Y = np.concatenate(X); first = np.zeros(len(Y), bool); first[np.cumsum([0, *[len(x) for x in X[:-1]]])] = True; before = np.zeros(Y.shape); before[1:] = Y[:-1]; before[first] = 0; return np.c_[before, np.ones(len(Y)), Y], first

    def products(self, V, first): i, j = self.pairs; return V[:, i] * V[:, j] * ~first[:, None]

    def watch(self, X):
        """As in Once: the same arrays have to stay as they are while this is on. Empty = off."""
        self.X, self.at, self.L, self.V = list(X), {}, None, None
        if self.X: e = np.r_[0, np.cumsum([len(x) for x in self.X])].astype(int); self.at = {id(x): slice(a, b) for x, a, b in zip(self.X, e[:-1], e[1:])}; self.V, self.first = self.rows(self.X); self.VV = None
        else: self.VV = self.first = None

    def chances(self, V, first):
        D, O = self.D, np.zeros((len(V), self.K)); c = D * np.log(2 * np.pi) / 2; Y = V[:, D + 1:]
        for k, (A, b, S, m, S0) in enumerate(zip(self.As, self.bs, self.Sigmas, self.mu_init, self.Sigmas_init)):
            L = np.linalg.cholesky(S); W = np.linalg.solve(L, np.c_[-A, -b, np.eye(D)]); O[:, k] = -((V @ W.T) ** 2).sum(1) / 2 - np.log(np.diag(L)).sum() - c
            L = np.linalg.cholesky(S0); O[first, k] = -(np.linalg.solve(L, (Y[first] - m).T) ** 2).sum(0) / 2 - np.log(np.diag(L)).sum() - c
        return O

    def log_likelihoods(self, data, input, mask, tag=None):
        if id(data) not in self.at: return self.chances(*self.rows([data]))
        if self.L is None: self.L = self.chances(self.V, self.first)
        return self.L[self.at[id(data)]]

    def _get_sufficient_statistics(self, expectations, datas, inputs):
        seen = len(datas) == len(self.X) > 0 and all(a is b for a, b in zip(datas, self.X)); V, first = (self.V, self.first) if seen else self.rows(datas)
        if not seen: Q = self.products(V, first)
        else:
            if self.VV is None: self.VV = self.products(V, first)
            Q = self.VV
        E = np.concatenate([e[0] for e in expectations]); D, n = self.D, 2 * self.D + 1; M = np.zeros((self.K, n, n)); i, j = self.pairs; M[:, i, j] = M[:, j, i] = E.T @ Q; return M[:, :D + 1, :D + 1], M[:, :D + 1, D + 1:], M[:, D + 1:, D + 1:], E[~first].sum(0)

    def m_step(self, *a, **kw): super().m_step(*a, **kw); self.L = None


def steps(pi, P, l):
    """Chance of every state in every frame, expected number of steps from each state to each, and the score of one play. As the package's hmm_expected_states for one matrix."""
    a, b = np.zeros(l.shape), np.zeros(l.shape); s = forward_pass(pi, P, l, a); backward_pass(P, l, b); e = a + b; e = np.exp(e - e.max(1, keepdims=True)); e /= e.sum(1, keepdims=True); u, v = a[:-1], b[1:] + l[1:]; u, v = np.exp(u - u.max(1, keepdims=True)), np.exp(v - v.max(1, keepdims=True)); return e, ((u / ((u @ P[0]) * v).sum(1, keepdims=True)).T @ v * P[0])[None], s


class Plain(ssm.HMM):
    def expected_states(self, data, input=None, mask=None, tag=None):
        return steps(self.init_state_distn.initial_state_distn, self.transitions.transition_matrix[None].copy(), np.ascontiguousarray(self.observations.log_likelihoods(data, input, mask, tag)))


class Durations(ssm.HSMM):
    def expected_states(self, data, input=None, mask=None, tag=None):
        s = self.state_map; e, j, c = steps(replicate(self.init_state_distn.initial_state_distn, s), self.transitions.transition_matrix[None], np.ascontiguousarray(replicate(self.observations.log_likelihoods(data, input, mask, tag), s))); return collapse(e, s), collapse(collapse(j, s, axis=2), s, axis=1), c


class Lengths(trans.NegativeBinomialSemiMarkovTransitions):
    """The package's duration model: one matrix, and empty states are kept."""
    def transition_matrices(self, data, input, mask, tag): return self.transition_matrix[None]

    def m_step(self, expectations, datas, inputs, masks, tags, samples, **kw):
        here = np.unique(np.concatenate(samples)); gone = np.setdiff1d(np.arange(self.K), here); rs, ps = self.rs.copy(), self.ps.copy()
        extra = [np.array([k]) for k in gone]               # one stay of 1 frame, only so that the package's code runs. Its result is put back below
        super().m_step(expectations, datas, inputs, masks, tags, [*samples, *extra], **kw)
        self.rs[gone], self.ps[gone] = rs[gone], ps[gone]; self._transition_matrix = None


def make(K, D, lengths, labels=(), stay=0., motion=False):
    """A model that isn't fitted yet. labels: number of different values of every label column. stay: the dial, extra stay counts for every state (0 = off). motion: states are motion rules instead of values."""
    assert not (lengths and stay) and not (motion and labels)
    o = Motion(K, D) if motion else Once(Both(K, D, labels=labels) if labels else obs.GaussianObservations(K, D))
    if lengths: return Durations(K, D, transitions=Lengths(K, D, r_max=LONGEST_SHAPE), observations=o)
    return Plain(K, D, transitions=trans.StickyTransitions(K, D, alpha=1, kappa=stay), observations=o) if stay else Plain(K, D, observations=o)


def start(m, X, labels, seed):
    """First guess: k-means on all frames, labels as 0 and 1 columns. One run from one random place, so that starts differ."""
    from sklearn.cluster import KMeans
    Z = np.concatenate(X); n = Z.shape[1] - len(labels); V = np.c_[Z[:, :n], *[np.eye(c)[Z[:, n + j].astype(int)] for j, c in enumerate(labels)]]
    z = KMeans(m.K, n_init=1, init="random", random_state=seed).fit_predict(V); E = np.split(np.eye(m.K)[z], np.cumsum([len(x) for x in X])[:-1])
    m.observations.m_step([(e, None, None) for e in E], X, [np.zeros((len(x), 0)) for x in X], [np.ones(x.shape, bool) for x in X], [None] * len(X))


def fit(X, K, lengths, labels=(), seed=0, rounds=50, dial=0., motion=False):
    """X: plays, each frames x columns. dial: extra stay counts for every state, as a multiple of all frames in X. -> the fitted model and its score after every round (as the package gives it)."""
    np.random.seed(seed); seed_numba(seed); m = make(K, X[0].shape[1], lengths, labels, dial * sum(map(len, X)), motion); start(m, X, labels, seed); m.observations.watch(X); s = np.array(m.fit(X, num_iters=rounds, initialize=False, verbose=0)); m.observations.watch([]); return m, s


def seed_numba(s):
    """The package draws its sample stays inside numba, which has its own random numbers."""
    from .seq_setup import seed
    seed(s)


def score(m, X):
    """-> how well every play fits (log chance)."""
    O = np.zeros(len(X)); long = isinstance(m, ssm.HSMM); pi, P = m.init_state_distn.initial_state_distn, None
    if long: s = m.state_map; pi = replicate(pi / m.transitions.rs, s); P = m.transitions.transition_matrix[None].copy()
    else: P = m.transitions.transition_matrix[None].copy()
    for i, x in enumerate(X):
        l = m.observations.log_likelihoods(x, np.zeros((len(x), 0)), np.ones(x.shape, bool), None); l = np.ascontiguousarray(replicate(l, s) if long else l); a = np.zeros(l.shape); O[i] = forward_pass(pi, P, l, a)
    return O


def read(m, X):
    """-> the most likely state of every frame, per play."""
    return [np.asarray(m.most_likely_states(x), np.int64) for x in X]
