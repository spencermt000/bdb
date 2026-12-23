"""Scoring code shared by FS4b and FS5 (tested in tests/test_scoring.py; rules in LOG.md, 2026-12-21).

- knn: k nearest neighbours from OTHER players; majority vote, ties to the nearest tied neighbour; -1 if no finite
  neighbour.
- bal_acc: balanced accuracy per position group (mean recall over its classes), then the mean over groups.
- chance: mean over groups of 1 / (classes in group).
- tempo_thirds: slow / middle / fast thirds of average speed within drill x position group, cut points from training
  reps; cells with < min_cell training reps are left out (-1).
- equal_refs: slow and fast reference sets subsampled to equal size within each cell.
- mirror / dist2: curves compared as is and mirrored (signed columns negated together), smaller distance kept by the
  caller after summing over a set's columns.
- hit_prob: probability the true match beats n_dis random distractors (hypergeometric; ties count against).
"""
import numpy as np
from scipy.special import gammaln


def knn(D, lab, player, q, r, ncls, k=5):
    pred = np.full(len(lab), -1)
    qi, ri = np.flatnonzero(q), np.flatnonzero(r)
    if not len(qi) or not len(ri):
        return pred
    sub = np.array(D[np.ix_(qi, ri)], dtype=np.float64)
    sub[player[qi][:, None] == player[ri][None, :]] = np.inf
    k = min(k, len(ri))
    nn = np.argpartition(sub, k - 1, axis=1)[:, :k]
    dd = np.take_along_axis(sub, nn, 1)
    o = np.argsort(dd, 1, kind="stable"); nn = np.take_along_axis(nn, o, 1); dd = np.take_along_axis(dd, o, 1)
    labs = lab[ri][nn]
    fin = np.isfinite(dd)
    votes = np.zeros((len(qi), ncls))
    np.add.at(votes, (np.repeat(np.arange(len(qi)), k), labs.ravel()), fin.ravel().astype(float))
    top = votes.max(1)
    # ties: first (nearest) neighbour whose class has the top vote count
    istop = (votes[np.arange(len(qi))[:, None], labs] == top[:, None]) & fin
    first = np.argmax(istop, 1)
    p = labs[np.arange(len(qi)), first]
    p[top == 0] = -1
    pred[qi] = p
    return pred


def counts(pred, lab, pidx, q, n_players, ncls):
    C = np.zeros((n_players, ncls, 2))
    np.add.at(C, (pidx[q], lab[q], 0), (pred[q] == lab[q]).astype(float))
    np.add.at(C, (pidx[q], lab[q], 1), 1.0)
    return C


def bal_acc(S, cls_group, groups):
    """S (..., ncls, 2) correct / total -> (mean over groups of mean recall), per-group values."""
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = S[..., 0] / S[..., 1]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per = np.stack([np.nanmean(rec[..., cls_group == g], -1) for g in groups], -1)
        return np.nanmean(per, -1), per


def chance(cls_group, groups):
    return float(np.mean([1.0 / (np.asarray(cls_group) == g).sum() for g in groups]))


def tempo_thirds(speed, cell, train, min_cell=15):
    """speed, cell (hashable per rep), train mask -> third (0 slow, 1 middle, 2 fast, -1 left out), left-out cells."""
    speed = np.asarray(speed, float); cell = np.asarray(cell, object)
    third = np.full(len(speed), -1); out = []
    for c in sorted(set(cell)):
        m = cell == c
        n_tr = int((m & train).sum())
        if n_tr < min_cell:
            out.append((c, n_tr)); continue
        lo, hi = np.nanquantile(speed[m & train], [1 / 3, 2 / 3])
        third[m] = 1
        third[m & (speed <= lo)] = 0
        third[m & (speed >= hi)] = 2
    return third, out


def equal_refs(third, cell, pool, rng):
    """Slow and fast reference masks with equal counts per cell (subsample the larger), within `pool`."""
    cell = np.asarray(cell, object)
    slow = np.zeros(len(third), bool); fast = np.zeros(len(third), bool)
    for c in sorted(set(cell[pool & (third >= 0)])):
        m = pool & (cell == c)
        s, f = np.flatnonzero(m & (third == 0)), np.flatnonzero(m & (third == 2))
        n = min(len(s), len(f))
        slow[rng.choice(s, n, replace=False) if n else []] = True
        fast[rng.choice(f, n, replace=False) if n else []] = True
    return slow, fast


def mirror(X, signed, is_c):
    """Mirror a curve matrix (n, pts) of one column: signed linear -> negated; signed circular [cos|sin] -> sin
    negated; unsigned -> unchanged."""
    if not signed:
        return X
    if is_c:
        h = X.shape[1] // 2
        return np.c_[X[:, :h], -X[:, h:]]
    return -X


def dist2(A, B, is_c, min_ov=5):
    """Mean squared difference over overlapping finite points (inf if overlap < min_ov). Circular columns are stored
    as [cos | sin]; a point counts once."""
    MA = np.isfinite(A).astype(np.float64); MB = np.isfinite(B).astype(np.float64)
    A0 = np.nan_to_num(A).astype(np.float64); B0 = np.nan_to_num(B).astype(np.float64)
    num = (A0 ** 2) @ MB.T + MA @ (B0 ** 2).T - 2 * A0 @ B0.T
    cnt = MA @ MB.T
    if is_c:
        cnt = cnt / 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.maximum(num, 0) / cnt
    D[cnt < min_ov] = np.inf
    return D.astype(np.float32)


def hit_prob(r, N, n_dis=1000):
    """r = distractors at least as close as the true match, N = distractors available. If N >= n_dis: probability
    that none of n_dis random distractors is among the r; else 1 if r == 0."""
    r = np.asarray(r, float); N = np.asarray(N, float)
    big = N >= n_dis
    ok = big & (N - r >= n_dis)
    with np.errstate(invalid="ignore"):
        lp = gammaln(N - r + 1) - gammaln(N - r - n_dis + 1) - gammaln(N + 1) + gammaln(N - n_dis + 1)
    return np.where(big, np.where(ok, np.exp(np.where(ok, lp, 0.0)), 0.0), (r == 0).astype(float))


# ---------------------------------------------------------------- types with mirrored matching (small M1)
def mirror_z(V, sgn):
    """z-score descriptors over both orientations, so that mirroring = negating the signed dimensions."""
    Vm = V.copy(); Vm[:, sgn] *= -1
    both = np.r_[V, Vm]
    mu, sd = both.mean(0), both.std(0) + 1e-9
    return (V - mu) / sd, mu, sd


def assign(Z, C, sgn):
    """Nearest centre, comparing each row as is and mirrored. -> labels, flipped, squared distance."""
    Zm = Z.copy(); Zm[:, sgn] *= -1
    da = ((Z[:, None, :] - C[None]) ** 2).sum(-1); dm = ((Zm[:, None, :] - C[None]) ** 2).sum(-1)
    d = np.minimum(da, dm); lab = d.argmin(1)
    flip = dm[np.arange(len(Z)), lab] < da[np.arange(len(Z)), lab]
    return lab, flip, d[np.arange(len(Z)), lab]


def mirror_kmeans(Z, sgn, K, w=None, n_init=20, iters=100, seed=0):
    """Weighted k-means where each row matches a centre as is or mirrored. -> centres, labels, flips, inertia."""
    n = len(Z); w = np.ones(n) if w is None else np.asarray(w, float)
    Zm = Z.copy(); Zm[:, sgn] *= -1
    best = None
    for init in range(n_init):
        rng = np.random.default_rng(seed + init)
        C = [Z[rng.choice(n, p=w / w.sum())]]
        for _ in range(1, K):
            Ca = np.array(C)
            d = np.minimum(((Z[:, None] - Ca[None]) ** 2).sum(-1), ((Zm[:, None] - Ca[None]) ** 2).sum(-1)).min(1)
            p = w * d
            C.append(Z[rng.choice(n, p=p / p.sum())] if p.sum() > 0 else Z[rng.integers(n)])
        C = np.array(C); lab = None
        for _ in range(iters):
            new, flip, d = assign(Z, C, sgn)
            Y = np.where(flip[:, None], Zm, Z)
            for k in range(K):
                m = new == k
                if m.any():
                    C[k] = np.average(Y[m], axis=0, weights=w[m])
                else:
                    C[k] = Y[np.argmax(w * d)]
            if lab is not None and (new == lab).all():
                break
            lab = new
        lab, flip, d = assign(Z, C, sgn)
        inertia = float((w * d).sum())
        if best is None or inertia < best[3]:
            best = (C.copy(), lab, flip, inertia)
    return best
