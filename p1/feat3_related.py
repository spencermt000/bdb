"""v3.0 features, step 2: how related are they? (CLAUDE_v3.0_features.md section 6, LOG.md 2026-12-24)

    .venv/bin/python -m p1.feat3_related sample FOLDER     every 40th play
    .venv/bin/python -m p1.feat3_related                   -> out/reports/v3/features/step2/"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from itertools import combinations
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from . import feat3_setup as S
from .common import load_config, out_dir

STOPPED = ("16", "18", "25", "26", "32", "42", "43", "66")  # user, after step 1
NAMES = [n for n in S.NAMES if n.split()[0] not in STOPPED]
TIME = S.COL["58"]
LIST = [n for n in NAMES if n != TIME]                      # the 37 (41 has two versions)
LINES, LINE, GROUPS, FOLDS, TOP = (.8, .9, .95), .9, 20, 5, 30
COVER, NEARLY, STEADY = .81, .8, .95
SPEEDS = ("under 2", "2 to 4", "4 to 6", "over 6")


# ================================================================ the numbers
def codes(v):
    """Values as whole numbers in their order, equal ones the same (to 1 in 100,000 of the spread). Blank = -1."""
    ok = ~np.isnan(v); out = np.full(len(v), -1); out[ok] = np.unique(np.round(v[ok] / (v[ok].std() * 1e-5 or 1)), return_inverse=True)[1]; return out


def ranks(c, w):
    """Weighted rank from 0 to 1: the weight under a value plus half of its own."""
    own = np.bincount(c, w); return (np.cumsum(own) - own / 2)[c] / w.sum()


def correlations(P, Q, w):
    """Weighted correlation of every column of P with every column of Q (nan if a column never changes)."""
    w = w / w.sum(); P, Q = P - w @ P, Q - w @ Q; s, t = np.sqrt(w @ P ** 2), np.sqrt(w @ Q ** 2)
    with np.errstate(invalid="ignore", divide="ignore"): return np.where(np.outer(s, t) > 1e-12, (P * w[:, None]).T @ Q / np.outer(s, t), np.nan)


def tells(p, Q, w, fold):
    """How much of the spread of every column of Q (ranks) the groups of p (ranks) explain, on folds not used for the group averages. p: 0 to 1."""
    g = np.minimum((p * GROUPS).astype(int), GROUPS - 1); n = len(p); C = csr_matrix((w, (g * FOLDS + fold, np.arange(n))), (GROUPS * FOLDS, n)); W = np.asarray(C.sum(1)).reshape(GROUPS, FOLDS, 1); A = (C @ Q).reshape(GROUPS, FOLDS, -1); B = (C @ Q ** 2).reshape(GROUPS, FOLDS, -1)
    lw, la = W.sum(1, keepdims=True) - W, A.sum(1, keepdims=True) - A; allm = la.sum(0) / lw.sum(0); m = np.where(lw > 0, la / np.where(lw > 0, lw, 1), allm); off = lambda c: (B - 2 * c * A + c ** 2 * W).sum((0, 1)); t = off(allm[None])
    return np.where(t > 1e-12, 1 - off(m) / np.where(t > 1e-12, t, 1), np.nan)


def all_pairs(V, w, fold, names):
    """V: windows x features. -> one row per pair of features: a, b, windows, order (rank correlation), sizes (without plus or minus), a_tells_b, b_tells_a."""
    c, z = ([codes(q) for q in U.T] for U in (V, np.abs(V))); blank = np.isnan(V); kinds, k = np.unique(blank, axis=1, return_inverse=True); k = np.ravel(k); jobs = [(i, j) for i in range(kinds.shape[1]) for j in range(i, kinds.shape[1])]
    def job(a):
        i, j = a; ok = ~(kinds[:, i] | kinds[:, j]); u, f = w[ok], fold[ok]; I, J = np.flatnonzero(k == i), np.flatnonzero(k == j); mat = lambda L, q: np.stack([ranks(L[x][ok], u) for x in q], 1); P = mat(c, I); Q = P if i == j else mat(c, J); Y = mat(z, I); O, X = correlations(P, Q, u), correlations(Y, Y if i == j else mat(z, J), u)
        PQ = np.stack([tells(p, Q, u, f) for p in P.T]); QP = PQ if i == j else np.stack([tells(q, P, u, f) for q in Q.T]); return [(x, y, int(ok.sum()), O[m, n], X[m, n], PQ[m, n], QP[n, m]) if x < y else (y, x, int(ok.sum()), O[m, n], X[m, n], QP[n, m], PQ[m, n]) for m, x in enumerate(I) for n, y in enumerate(J) if i != j or x < y]
    with ThreadPool(6) as pool: R = sorted(r for q in pool.map(job, jobs, chunksize=1) for r in q)
    D = pd.DataFrame(R, columns=["a", "b", "windows", "order", "sizes", "a_tells_b", "b_tells_a"]); D["close"] = D[["order", "sizes"]].abs().max(axis=1); D["a"], D["b"] = (D[q].map(dict(enumerate(names))) for q in "ab"); return D


def grid(D, names, value="close"):
    """Pairs -> a square table. value "tells": row tells about column."""
    G = pd.DataFrame(np.nan, index=names, columns=names)
    for r in D.itertuples(): G.at[r.a, r.b], G.at[r.b, r.a] = (r.a_tells_b, r.b_tells_a) if value == "tells" else (getattr(r, value),) * 2
    return G


def families(G, line):
    """Groups in which every pair is at or over the line: join the two groups whose weakest pair is strongest, until none can be joined. Single features are left out."""
    F = [[n] for n in G.index]
    while True:
        best = max(((min(G.at[x, y] for x in p for y in q), -i, -j) for (i, p), (j, q) in combinations(enumerate(F), 2)), default=(0,))
        if best[0] < line: return [sorted(f, key=list(G.index).index) for f in F if len(f) > 1]
        i, j = -best[1], -best[2]; F[i] += F.pop(j)


# ================================================================ making it
def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); sample = "sample" in sys.argv; od = Path(sys.argv[sys.argv.index("sample") + 1]) if sample else out_dir(cfg, "reports", "v3", "features", "step2"); od.mkdir(parents=True, exist_ok=True); O, T, M = [], [], []
    for kind, short in (("back to back", "back"), ("sliding", "sliding")):
        X = S.load(short); X = X[X.id % 40 == 0].reset_index(drop=True) if sample else X; V, w, fold = X[NAMES].to_numpy(float), X.weight.to_numpy(), X.fold.to_numpy(); side = X.data.to_numpy(str); assert set(np.unique(fold)) == set(range(FOLDS)); sp = np.digitize(X[S.COL["1"]], (2, 4, 6))
        for g, q in (("both", np.ones(len(X), bool)), ("games", side == "games"), ("combine", side == "combine")): O.append(all_pairs(V[q], w[q], fold[q], NAMES).assign(kind=kind, group=g))
        D = O[-3]; top = D[(D.a != TIME) & (D.b != TIME)].nlargest(TOP, "close"); say(f"{kind}: {len(X):,} windows")
        for s, n in enumerate(SPEEDS):
            q = sp == s; use = [c for c in NAMES if c in set(top.a) | set(top.b)]; T.append(top[["a", "b"]].merge(all_pairs(X.loc[q, use].to_numpy(float), w[q], fold[q], use), on=["a", "b"], how="left").assign(kind=kind, group=n))
        for l in LINES:
            for i, f in enumerate(families(grid(D, NAMES).loc[LIST, LIST], l), 1): M += [{"kind": kind, "line": l, "family": i, "feature": c} for c in f]
    pd.concat(O).to_csv(od / "pairs.csv", index=False); pd.concat(T).to_csv(od / "top_by_speed.csv", index=False); pd.DataFrame(M).to_csv(od / "families.csv", index=False); say("saved")


if __name__ == "__main__":
    main()
