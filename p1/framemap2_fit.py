"""Frame map, round 2, step 2: PCA, clusters, maps, noise, links and the slid test of the versions, on frames of the whole play (LOG.md, 2026-12-23). Needs p1.framemap2_cut.

    .venv/bin/python -m p1.framemap2_fit [sample] [apart]     -> work/*.csv, maps.npz, pca.npz, 2_*.csv
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import set_num_threads
from sklearn.cluster import HDBSCAN, AgglomerativeClustering
from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
from sklearn.metrics import adjusted_rand_score as ari, roc_auc_score

from . import framemap as F, framemap2 as M, framemap_fit as H, together as G, typesplit as TS
from .framemap2_cut import folder, load
from .framemap_final import folds
from .turning_run import SIX

NEW, PARTS, SLIDES, MOST, SHORT, N_NOISE = ("count", "fill"), ("before", "recovered", "all"), 3, 2500, 8, 60000
CELLS = [d + p for d in ("games", "combine") for p in SIX]


class Data:
    """All frames in the three versions, clean and noisy, the fitting frames, and any slid version."""

    def __init__(self, od, small=False):
        self.z, self.B = load(); z, B = self.z, self.B; self.T, self.P, self.S, self.O, self.play = (z[k] for k in ("T", "P", "S", "O", "play")); self.n = len(self.play); L = np.load(od / "lengths.npz"); self.dist = F.saved_distances(); self.tables = [M.Lengths(L[f"{l}_type"], L[f"{l}_frames"], d) for l, d in zip(G.LAYERS, self.dist)]; self.V, self.filled = M.values2(self.T, self.P, self.S, self.O, self.tables); self.N = M.values2(*(z[f"noisy_{k}"] for k in "TPSO"), self.tables)[0]
        at = np.arange(self.n) - B.off.to_numpy()[self.play]; self.used = at < B.usable.to_numpy()[self.play]; self.ok = (self.T > 0).all(1); self.position = B.position.to_numpy(str)[self.play]; self.player = B.player.to_numpy()[self.play]; self.cell = (B.data + B.position).to_numpy(str)[self.play]; self.good = self.ok & (self.position != "LB"); f = z["frame"]; H.D = self; self.first = H.first_pieces()
        rng = np.random.default_rng(60); start = rng.integers(H.EVERY, size=len(B))[self.play]; self.fit = {}
        for name, use in (("old", self.used & self.ok), ("new", self.ok)):
            rng = np.random.default_rng(60); rng.integers(H.EVERY, size=len(B)); thin = np.flatnonzero(use & (f % H.EVERY == start)); c = self.cell[thin]; m = 200 if small else H.CELL; self.fit[name] = np.sort(np.concatenate([rng.permutation(thin[c == k])[:m] for k in CELLS]))
        q = B[B.position != "LB"].sort_values("data", ascending=False, kind="stable").drop_duplicates("player").sort_values("player"); self.half = [q.player.to_numpy()[TS.halves(q.player.to_numpy(), q.position.to_numpy(str), np.random.default_rng([62, h]))] for h in range(H.HALVINGS)]; self.slid, self.shift = {}, {}

    def sample(self, name): return self.fit["old" if name == "old" else "new"]

    def rows(self, name, v, i, part="all", noisy=False):
        """Values of the frames i in one version. v: 0 = real, 1.. = slid inside the part."""
        T, P, S = (self.N if noisy else self.V)[name]
        if v == 0: return T[i], P[i], S[i]
        at = self.where(v, part)[i]; c = np.arange(3); return T[at, c], P[at, c], S[at, c]

    def where(self, v, part):
        if (v, part) not in self.slid:
            rng = np.random.default_rng([91, v, PARTS.index(part)]); off, m, n = self.B.off.to_numpy(), self.B.usable.to_numpy(), self.B.frames.to_numpy(); o, k = {"all": (off, n), "before": (off, m), "recovered": (off + m, n - m)}[part]; sh = np.array([M.far_shifts(int(q), rng) for q in k]); at = np.arange(self.n, dtype=np.int64)[:, None].repeat(3, 1); H._slide(at, o.astype(np.int64), k.astype(np.int64), sh.astype(np.int64)); self.slid[v, part] = at; self.shift[part] = sh, k
        return self.slid[v, part]

    def space(self, name, r): return F.Space(M.AS[name], *r, self.dist)


def _init(od, small):
    global D
    warnings.simplefilter("ignore"); set_num_threads(1); D = Data(od, small)


def halves(name, v, h):
    r = D.rows(name, v, D.sample(name)); inA = np.isin(D.player[D.sample(name)], D.half[h])
    for m in (inA, ~inA): q = [x[m] for x in r]; s = D.space(name, q); yield s, s.vectors(*q), r


def clouds(s, X, q, share):
    """HDBSCAN on 12,000 frames -> label of every row of q (its nearest one), and a function for any other frame."""
    Y = X[np.random.default_rng(2).permutation(len(X))[:H.N_DENSE]]; l = HDBSCAN(min_cluster_size=max(int(share * len(Y)), 5), min_samples=10, copy=True).fit(Y).labels_; f = lambda *r: l[s.nearest(*r, Y)[0][:, 0]]; return f(*q), f


def region(part, inner, v):
    """Frames of a part of the play for the tests: the same number per cell. Parts under SHORT frames are left out."""
    m, n = D.B.usable.to_numpy()[D.play], D.B.frames.to_numpy()[D.play]; ok = D.good & {"all": n >= SHORT, "before": D.used & (m >= SHORT), "recovered": ~D.used & (n - m >= SHORT)}[part]; i = np.flatnonzero(ok); at = i[:, None].repeat(3, 1) if v == 0 else D.where(v, part)[i]; i = i[~D.first[at, np.arange(3)].any(1)] if inner else i; c = D.cell[i]; rng = np.random.default_rng([71, v]); return np.sort(np.concatenate([rng.permutation(i[c == k])[:MOST] for k in CELLS]))


def balance(a, b):
    """Weights that make every group as common in b as in a (groups only one side has get 0). a, b: labels."""
    u, k = np.unique(np.r_[a, b], return_inverse=True); na, nb = np.bincount(k[:len(a)], minlength=len(u)), np.bincount(k[len(a):], minlength=len(u)); both = (na > 0) & (nb > 0); return both[k[:len(a)]].astype(float), np.where(both, na / np.maximum(nb, 1), 0)[k[len(a):]]


def auc(X, Y, i, j, w):
    """Told apart, plain and weighted."""
    Z, lab, f, out = np.concatenate([X, Y]), np.r_[np.ones(len(X)), np.zeros(len(Y))], folds(np.r_[D.player[i], D.player[j]]), []
    for u in (np.ones(len(lab)), w): out.append(100 * np.mean([roc_auc_score(lab[t], HC(max_iter=100, random_state=0).fit(Z[r], lab[r], sample_weight=u[r]).predict_proba(Z[t])[:, 1], sample_weight=u[t]) for q in range(3) for r, t in [((f != q) & (u > 0), (f == q) & (u > 0))]]))
    return {"told apart, %": out[1], "without balancing, %": out[0]}


def job(a):
    t0 = time.time(); kind, name, v, *o = a; fit = D.sample(name) if name else None; r = D.rows(name, v, fit) if name else None
    if kind == "curve": C = [[(s, H.fit(X, k)[0]) for k in H.KS] for s, X, _ in halves(name, v, o[0])]; out = [{"run": name, "slid": v, "halving": o[0], "clusters": k, "agree": ari(*[s.nearest(*r, c)[0][:, 0] for s, c in (x, y)])} for k, x, y in zip(H.KS, *C)]
    elif kind == "explained": X = D.space(name, r).vectors(*r); out = [{"run": name, "slid": v, "clusters": k, "explained": H.fit(X, k)[1]} for k in H.KS]
    elif kind == "ward":
        K0 = [k for k in H.KS if k <= 20]
        def cut(s, X, q): Y = X[np.random.default_rng(1).permutation(len(X))[:H.N_WARD]]; m = AgglomerativeClustering(None, distance_threshold=0, linkage="ward").fit(Y); return [s.nearest(*q, np.stack([Y[l == j].mean(0) for j in range(k)]))[0][:, 0] for k, l in zip(K0, H.from_tree(m.children_, len(Y), K0))]
        s = D.space(name, r); X = s.vectors(*r); W = cut(s, X, r); J = [cut(*x) for x in halves(name, v, 0)]; out = [{"run": name, "slid": v, "clusters": k, "same as k-means": ari(w, s.nearest(*r, H.fit(X, k)[0])[0][:, 0]), "agree, halves of the players": ari(x, y)} for k, w, x, y in zip(K0, W, *J)]
    elif kind == "hdbscan":
        share = o[0]; s = D.space(name, r); l, f = clouds(s, s.vectors(*r), r, share); J = [clouds(*x, share)[0] for x in halves(name, v, 0)]; both = (J[0] >= 0) & (J[1] >= 0); part = D.where(v, "all")[fit] if v else fit[:, None].repeat(3, 1); held = D.T[part[:, 2], 2] == F.HELD; big = int(np.bincount(l[l >= 0]).argmax()) if (l >= 0).any() else -1
        out = {"run": name, "slid": v, "smallest, %": 100 * share, "clusters": len(np.unique(l[l >= 0])), "left out, %": 100 * (l < 0).mean(), "largest, %": 100 * (l == big).mean(), "held frames, %": 100 * held.mean(), "of the other groups' frames, held, %": 100 * held[(l >= 0) & (l != big)].mean() if ((l >= 0) & (l != big)).any() else np.nan, "agree, halves of the players": ari(*J), "both halves place it, agree": ari(J[0][both], J[1][both]) if both.sum() > 10 else np.nan}
    elif kind == "noise":                                   # both methods, by part of the play
        K = o[0]; s = D.space(name, r); X = s.vectors(*r); C = H.fit(X, K, 0, 5)[0]; _, f = clouds(s, X, tuple(x[:5] for x in r), .01); rng = np.random.default_rng(92); i = np.sort(np.concatenate([rng.permutation(np.flatnonzero(D.good & (D.cell == c)))[:N_NOISE // 12] for c in CELLS])); A, N = D.rows(name, v, i), D.rows(name, v, i, noisy=True); m = (N[0] > 0).all(1); i, A, N = i[m], tuple(x[m] for x in A), tuple(x[m] for x in N); out = []
        for method, g in (("k-means", lambda *q: s.nearest(*q, C)[0][:, 0]), ("HDBSCAN", f)):
            a_, b_ = g(*A), g(*N)
            for part, q in (("all", np.ones(len(i), bool)), ("before", D.used[i]), ("recovered", ~D.used[i])): x, y = a_[q], b_[q]; u = np.unique(np.r_[x, y]); out.append({"run": name, "method": method, "slid": v, "frames": part, "same after 0.5x noise, %": 100 * (x == y).mean(), "by luck, %": 100 * sum((x == k).mean() * (y == k).mean() for k in u), "agree (ARI)": ari(x, y), "left out, clean, %": 100 * (x < 0).mean()})
    elif kind == "pca":
        s = D.space(name, r); X = s.vectors(*r).astype(float); m = X.mean(0); e, U = np.linalg.eigh(np.cov((X - m).T, bias=True)); e, U = e[::-1], U[:, ::-1][:, :6]; b = s.blocks(); out = (np.maximum(e, 0) / e.sum(), np.stack([(U[c] ** 2).sum(0) for c in b.values()]), np.array(list(b)))
    elif kind == "map":
        import umap
        i = fit[np.sort(np.random.default_rng(64).permutation(len(fit))[:H.N_MAP])]; q = D.rows(name, v, i); out = (i, umap.UMAP(n_neighbors=30, min_dist=.1, random_state=0, n_jobs=1).fit_transform(D.space(name, r).vectors(*q)).astype(np.float32))
    elif kind == "apart":                                   # real or slid? also from the cut-off marks alone
        part, inner, vv = o; i, j = region(part, inner, 0), region(part, inner, vv); where = "no layer in its first piece" if inner else "all"; row = {"part of the play": part, "pieces": where, "slid": vv, "frames": len(i) + len(j)}; at = D.where(vv, part)[j]; c = np.arange(3); mark = lambda O, k: np.char.add(D.cell[k], (O @ np.array([1, 2, 4])).astype(str)); w = np.concatenate(balance(mark(D.O[i].astype(int), i), mark(D.O[at, c].astype(int), j)))
        if name is None: out = [row | {"run": "cut-off marks only"} | auc(D.O[i], D.O[at, c], i, j, w)]
        else: s = D.space(name, r); out = [row | {"run": name, } | auc(s.vectors(*D.rows(name, 0, i)), s.vectors(*D.rows(name, vv, j, part)), i, j, w)]
    elif kind == "known":                                   # each value from the other two layers, players not seen
        part, inner, l = o; i = region(part, inner, v); s = D.space(name, D.rows(name, 0, fit)); q = D.rows(name, v, i, part); X = s.vectors(*q); b = s.blocks(); f = folds(D.player[i]); held = q[0][:, 2] == F.HELD; ok = ~held if l == "angle" else np.ones(len(i), bool); Z = np.delete(X, np.concatenate([c for k, c in b.items() if k.split()[0] == l]), 1)[ok]; f = f[ok]; out = []
        for k, c in b.items():
            if k.split()[0] != l: continue
            y = X[ok][:, c]; g = np.zeros(y.shape)
            for h in range(3):
                for d in range(y.shape[1]): g[f == h, d] = HR(max_iter=80, random_state=0).fit(Z[f != h], y[f != h, d]).predict(Z[f == h])
            value = k.split()[1]; value = "frames so far" if name == "count" and value == "position" else value; out.append({"run": name, "part of the play": part, "pieces": "no layer in its first piece" if inner else "all", "layer": l, "value": value, "slid": v, "known, %": 100 * (1 - ((y - g) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())})
    return a, out, time.time() - t0


def told(done, od): pd.DataFrame([q for _, o in done for q in o]).groupby(["run", "part of the play", "pieces"], sort=False)[["frames", "told apart, %", "without balancing, %"]].mean().reset_index().to_csv(od / "2_told_apart.csv", index=False, float_format="%.2f")


def main():
    t0 = time.time(); small = "sample" in sys.argv; od, wk = folder(small); od = wk if small else od; V_ = range(SLIDES + 1); quick = lambda j: j[0] not in ("map", "ward", "curve")
    jobs = [("map", r, v) for r in NEW for v in (0, 1)] + [("ward", r, v) for r in NEW for v in (0, 1)] + [("curve", r, v, h) for r in NEW for v in V_ for h in range(H.HALVINGS if v == 0 else 2)] + [("hdbscan", r, v, s) for r in NEW for v in (0, 1) for s in H.SHARES] + [("explained", r, v) for r in NEW for v in V_] + [("pca", r, v) for r in NEW for v in V_] + [("apart", r, 0, p, n, v) for r in (*NEW, "old", None) for p in PARTS for n in (False, True) for v in (1, 2)] + [("known", r, v, p, n, l) for r in (*NEW, "old") for v in (0, 1) for p in PARTS for n in (False, True) for l in G.LAYERS]
    jobs = [j for j in jobs if j[0] == "apart"] if "apart" in sys.argv else jobs
    with Pool(9, initializer=_init, initargs=(od, small)) as pool:
        done = pool.map(job, jobs, chunksize=1); print(f"{time.time() - t0:.0f} s, most done", flush=True); get = lambda k: [(a, o) for a, o, _ in done if a[0] == k]
        if "apart" in sys.argv: return told(get("apart"), od)
        cu = pd.DataFrame([q for _, o in get("curve") for q in o]); m = cu[cu.slid == 0].groupby(["run", "clusters"]).agree.mean(); K = {r: F.number(m[r].index, m[r]) for r in NEW} | {"old": 14}; print("clusters:", K); noise = pool.map(job, [("noise", r, v, K[r]) for r in K for v in (0, 1)], chunksize=1)
    save = lambda t, f: pd.DataFrame(t).to_csv(f, index=False, float_format="%.4f"); cu.to_csv(wk / "curves.csv", index=False); save([q for _, o in get("explained") for q in o], wk / "explained.csv"); save([q for _, o in get("ward") for q in o], wk / "ward.csv"); save([o for _, o in get("hdbscan")], od / "2_hdbscan.csv"); save([q for _, o, _ in noise for q in o], od / "2_noise.csv"); told(get("apart"), od); N = pd.DataFrame([q for _, o in get("known") for q in o]); N["slid"] = N.slid.map({0: "real", 1: "slid"}); N.pivot(index=["run", "part of the play", "pieces", "layer", "value"], columns="slid", values="known, %").reset_index().to_csv(od / "2_known.csv", index=False, float_format="%.2f")
    np.savez(wk / "maps.npz", **{f"{a[1]}|{a[2]}": o[1] for a, o in get("map")}, **{f"rows|{a[1]}|{a[2]}": o[0] for a, o in get("map")}); np.savez(wk / "pca.npz", **{f"{a[1]}|{a[2]}|{w}": x for a, o in get("pca") for w, x in zip(("share", "loads", "names"), o)}); pd.Series(K).to_json(wk / "clusters.json"); print(pd.DataFrame([(a[0], t) for a, _, t in [*done, *noise]]).groupby(0)[1].agg(["sum", "max"]).round(0).T.to_string(), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
