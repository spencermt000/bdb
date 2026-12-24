"""Frame map, step 2: PCA, clusters and 2D maps of the four runs, on real and slid layers (LOG.md, 2026-12-23). Needs p1.framemap_run.

    .venv/bin/python -m p1.framemap_fit [sample]     -> work/curves.csv, hdbscan.csv, ward.csv, pca.npz, maps.npz, told_apart.csv, distances.csv
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit, set_num_threads
from scipy import sparse
from sklearn.cluster import HDBSCAN, KMeans, AgglomerativeClustering
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import adjusted_rand_score as ari, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from . import framemap as F, together as G, typesplit as TS
from .common import load_config, out_dir
from .turning_run import SIX

EVERY, CELL, N_MAP, N_WARD, N_DENSE, HALVINGS, SLIDES = 5, 2000, 15000, 10000, 12000, 5, 3
KS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 25, 30)
SHARES = (.005, .01, .02)


@njit(cache=True)
def _slide(at, off, m, sh):
    """Row numbers of every layer after sliding (n x 3)."""
    for i in range(len(off)):
        for j in range(3):
            for q in range(m[i]): at[off[i] + q, j] = off[i] + (q - sh[i, j]) % m[i]


def slid_rows(B, n, draw):
    """Where every layer's values come from after sliding: path stays, speed and angle move by a random number of frames around the usable part."""
    rng = np.random.default_rng([61, draw]); m = B.usable.to_numpy(); sh = np.zeros((len(B), 3), np.int64)
    for j in (1, 2): sh[:, j] = np.where(m > 1, 1 + np.floor(rng.random(len(B)) * np.maximum(m - 1, 1)), 0)
    at = np.repeat(np.arange(n, dtype=np.int64)[:, None], 3, 1); _slide(at, B.off.to_numpy().astype(np.int64), m.astype(np.int64), sh); return at


class Data:
    """All frames, the fitting frames, and any slid version."""

    def __init__(self, wk):
        z = np.load(wk / "frames.npz"); self.z = {k: z[k] for k in z.files if not k.startswith("noisy")}; self.B = pd.read_parquet(wk / "plays.parquet"); self.T, self.P, self.S = (self.z[k] for k in "TPS"); self.play = self.z["play"]; self.n = len(self.play); self.use = np.arange(self.n) - self.B.off.to_numpy()[self.play] < self.B.usable.to_numpy()[self.play]
        rng = np.random.default_rng(60); start = rng.integers(EVERY, size=len(self.B))[self.play]; thin = np.flatnonzero(self.use & (self.z["frame"] % EVERY == start)); c = (self.B.data + self.B.position).to_numpy()[self.play[thin]]; cells = [d + p for d in ("games", "combine") for p in SIX]; self.cell = min(CELL, *[(c == k).sum() for k in cells]); self.fit = np.sort(np.concatenate([rng.permutation(thin[c == k])[:self.cell] for k in cells])); self.player = self.B.player.to_numpy()[self.play]; self.position = self.B.position.to_numpy().astype(str)[self.play]
        q = self.B[self.B.position != "LB"].sort_values("data", ascending=False, kind="stable").drop_duplicates("player").sort_values("player"); self.half = [q.player.to_numpy()[TS.halves(q.player.to_numpy(), q.position.to_numpy(str), np.random.default_rng([62, h]))] for h in range(HALVINGS)]; self.dist = F.saved_distances(); self.slid = {}; self.order = rng.permutation(len(self.fit))

    def rows(self, v, i):
        """Values of the frames i. v: 0 = real, 1.. = slid."""
        if v == 0: return self.T[i], self.P[i], self.S[i]
        if v not in self.slid: self.slid[v] = slid_rows(self.B, self.n, v)
        at = self.slid[v][i]; c = np.arange(3); return self.T[at, c], self.P[at, c], self.S[at, c]


def _init(wk):
    global D
    warnings.simplefilter("ignore"); set_num_threads(1); D = Data(wk)


def fit(X, k, seed=0, tries=3):
    """k-means centers and the share of the spread they explain. X dense or sparse."""
    m = KMeans(k, n_init=tries, random_state=seed, max_iter=100).fit(X); C = np.asarray(m.cluster_centers_); tot = (X.multiply(X).sum() - len_(X) * (np.asarray(X.mean(0)) ** 2).sum()) if sparse.issparse(X) else ((X - X.mean(0)) ** 2).sum(); return C, 1 - m.inertia_ / tot


len_ = lambda X: X.shape[0]


def halves(run, v, h):
    """Space and vectors from each half of the players, and the values of the whole sample."""
    r = D.rows(v, D.fit); inA = np.isin(D.player[D.fit], D.half[h])
    for m in (inA, ~inA): q = [x[m] for x in r]; s = F.Space(run, *q, D.dist); yield s, s.vectors(*q), r


def job(a):
    t0 = time.time(); kind, run, v, *o = a
    if kind == "curve":                                     # one halving: agreement of the two halves at every number
        C = [[(s, fit(X, k)[0]) for k in KS] for s, X, r in halves(run, v, o[0])]; r = D.rows(v, D.fit); out = [{"run": run, "slid": v, "halving": o[0], "clusters": k, "agree": ari(*[s.nearest(*r, c)[0][:, 0] for s, c in (x, y)])} for k, x, y in zip(KS, *C)]
    elif kind == "explained":
        r = D.rows(v, D.fit); X = F.Space(run, *r, D.dist).vectors(*r); out = [{"run": run, "slid": v, "clusters": k, "explained": fit(X, k)[1]} for k in KS]
    elif kind == "ward":
        r = D.rows(v, D.fit); out = []; K0 = [k for k in KS if k <= 20]
        def cut(s, X, q):
            i = np.random.default_rng(1).permutation(X.shape[0])[:N_WARD]; Y = X[i]; Y = np.asarray(Y.todense()) if sparse.issparse(Y) else Y; m = AgglomerativeClustering(None, distance_threshold=0, linkage="ward").fit(Y); L = from_tree(m.children_, len(Y), K0); return [s.nearest(*q, np.stack([Y[l == j].mean(0) for j in range(k)]))[0][:, 0] for k, l in zip(K0, L)]
        s = F.Space(run, *r, D.dist); X = s.vectors(*r); W = cut(s, X, r); H = [cut(*x) for x in halves(run, v, 0)]; out = [{"run": run, "slid": v, "clusters": k, "same as k-means": ari(w, s.nearest(*r, fit(X, k)[0])[0][:, 0]), "agree, halves of the players": ari(x, y)} for k, w, x, y in zip(K0, W, *H)]
    elif kind == "hdbscan":
        share = o[0]; r = D.rows(v, D.fit); dense = lambda X: np.asarray(X.todense(), np.float32) if sparse.issparse(X) else X
        def find(s, X, q): X = dense(X[np.random.default_rng(2).permutation(X.shape[0])[:N_DENSE]]); l = HDBSCAN(min_cluster_size=max(int(share * len(X)), 5), min_samples=10, copy=True).fit(X).labels_; at, _ = s.nearest(*q, X, 1); return l, l[at[:, 0]]
        s = F.Space(run, *r, D.dist); _, l = find(s, s.vectors(*r), r); H = [find(*x)[1] for x in halves(run, v, 0)] if v == 0 else None; big = np.bincount(l[l >= 0]) if (l >= 0).any() else np.zeros(1); out = [{"run": run, "slid": v, "smallest, %": 100 * share, "clusters": len(np.unique(l[l >= 0])), "left out, %": 100 * (l < 0).mean(), "largest, %": 100 * big.max() / len(l), "agree, halves of the players": np.nan if H is None else ari(*H), "both halves place it, agree": np.nan if H is None or ((H[0] >= 0) & (H[1] >= 0)).sum() < 10 else ari(H[0][(H[0] >= 0) & (H[1] >= 0)], H[1][(H[0] >= 0) & (H[1] >= 0)])}]; out = (out, l)
    elif kind == "pca":
        r = D.rows(v, D.fit); s = F.Space(run, *r, D.dist); out = {}
        for name in ("plain", "labels") if run[0] == "A" else ("plain",):
            X = s.vectors(*r); X = np.asarray(X.todense(), float) if sparse.issparse(X) else X.astype(float); b = s.blocks()
            if name == "labels":
                for l in G.LAYERS: c = b[f"{l} type"]; p = (X[:, c] > 0).mean(0); keep = p > 0; f = np.zeros(len(c)); f[keep] = 1 / np.sqrt(p[keep]); Y = (X[:, c] > 0) * f; X[:, c] = (Y - Y.mean(0)) / np.sqrt(max(Y.var(0).sum(), 1e-12)) * np.sqrt(X[:, c].var(0).sum())
            m = X.mean(0); e, U = np.linalg.eigh(np.cov((X - m).T, bias=True)); e, U = e[::-1], U[:, ::-1][:, :6]; load = {k: (U[c] ** 2).sum(0) for k, c in b.items()}; out[name] = (np.maximum(e, 0) / e.sum(), (X - m) @ U, load)
    elif kind == "map":
        import umap
        i = D.fit[np.sort(D.order[:N_MAP])]; r = D.rows(v, i); s = F.Space(run, *D.rows(v, D.fit), D.dist); X = s.vectors(*r); X = np.asarray(X.todense(), np.float32) if sparse.issparse(X) else X; out = (i, umap.UMAP(n_neighbors=30, min_dist=.1, random_state=0, n_jobs=1).fit_transform(X).astype(np.float32))
    elif kind == "apart":                                   # can real frames be told from slid ones, on players not seen? (coordinates for both versions)
        inner = o[0]; q = D.use.copy(); first = first_pieces(); i = np.flatnonzero(q & (D.position != "LB")); i = i[D.z["frame"][i] % EVERY == 2]; real, other = D.rows(0, i), D.rows(v, i)
        if inner: x, y = ~first[i].any(1), ~first[D.slid[v][i], np.arange(3)].any(1)
        else: x = y = np.ones(len(i), bool)
        s = F.Space(run, *D.rows(0, D.fit), D.dist); X = np.concatenate([s.vectors(*[w[x] for w in real]), s.vectors(*[w[y] for w in other])]); lab = np.r_[np.ones(x.sum()), np.zeros(y.sum())]; g = np.r_[D.player[i][x], D.player[i][y]]; cell = pd.factorize(np.r_[(D.B.data + D.B.position).to_numpy()[D.play[i]][x], (D.B.data + D.B.position).to_numpy()[D.play[i]][y]])[0]; w = 1 / np.bincount(cell)[cell]; u = np.unique(g); fold = dict(zip(np.random.default_rng(5).permutation(u), np.arange(len(u)) % 3)); f = np.array([fold[p] for p in g]); score = np.zeros(len(lab))
        for k in range(3): m = HistGradientBoostingClassifier(max_iter=150, learning_rate=.1, random_state=0).fit(X[f != k], lab[f != k], sample_weight=w[f != k]); score[f == k] = m.predict_proba(X[f == k])[:, 1]
        out = [{"run": run, "slid": v, "frames": "no layer in its first piece" if inner else "all", "number": len(lab), "told apart (50% = not at all), %": 100 * np.mean([roc_auc_score(lab[f == k], score[f == k], sample_weight=w[f == k]) for k in range(3)])}]
    return a, out, time.time() - t0


def first_pieces():
    """Per frame and layer: is he in the first piece (for angle also the hold)?"""
    z = D.z; f = z["frame"].astype(np.int64); out = np.zeros((D.n, 3), bool); same = np.r_[False, D.play[1:] == D.play[:-1]]
    for j in range(3): new = same & np.r_[False, (D.P[1:, j] < D.P[:-1, j]) | (D.T[1:, j] != D.T[:-1, j])]; new &= ~(np.r_[0, D.T[:-1, j]] == F.HELD) if j == 2 else True; c = np.cumsum(new); out[:, j] = c == c[D.B.off.to_numpy()[D.play]]
    return out


def from_tree(child, n, ks):
    """Ward's tree -> labels at every number in ks."""
    out = []
    for k in ks:
        up = np.arange(2 * n - 1)                           # merges are listed from the bottom up, so go down from the top
        for i in range(n - k - 1, -1, -1): up[child[i]] = up[n + i]
        out.append(np.unique(up[:n], return_inverse=True)[1])
    return out


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); small = "sample" in sys.argv; wk = out_dir(load_config(), "reports", "layers", "frame_map") / ("work_sample" if small else "work"); V_ = range(SLIDES + 1)
    jobs = [("map", r, v) for r in F.RUNS for v in (0, 1)] + [("curve", r, v, h) for r in F.RUNS for v in V_ for h in range(HALVINGS if v == 0 else 2)] + [("explained", r, v) for r in F.RUNS for v in V_] + [("ward", r, v) for r in F.RUNS for v in (0, 1)] + [("hdbscan", r, v, s) for r in F.RUNS for v in (0, 1) for s in SHARES] + [("pca", r, v) for r in F.RUNS for v in V_] + [("apart", r, v, i) for r in ("B6", "B9") for v in range(1, SLIDES + 1) for i in (False, True)]
    with Pool(10, initializer=_init, initargs=(wk,)) as pool: done = pool.map(job, jobs, chunksize=1)
    say("everything"); tm = pd.DataFrame([(a[0], a[1][0], t) for a, _, t in done]).groupby([0, 1])[2].agg(["sum", "max"]).round(1); print(tm.to_string()); get = lambda k: [(a, o) for a, o, _ in done if a[0] == k]
    for k, f in (("curve", "curves"), ("explained", "explained"), ("ward", "ward"), ("apart", "told_apart")): pd.DataFrame([r for _, o in get(k) for r in o]).to_csv(wk / f"{f}.csv", index=False)
    pd.DataFrame([r for _, o in get("hdbscan") for r in o[0]]).to_csv(wk / "hdbscan.csv", index=False); np.savez(wk / "hdbscan_labels.npz", **{f"{a[1]}|{a[2]}|{a[3]}": o[1] for a, o in get("hdbscan")}); np.savez(wk / "maps.npz", rows=get("map")[0][1][0], **{f"{a[1]}|{a[2]}": o[1] for a, o in get("map")})
    np.savez(wk / "pca.npz", **{f"{a[1]}|{a[2]}|{n}|{w}": x for a, o in get("pca") for n, q in o.items() for w, x in (("share", q[0]), ("scores", q[1]), ("loads", np.stack(list(q[2].values()))), ("names", np.array(list(q[2]))))}); say("saved")


if __name__ == "__main__":
    main()
