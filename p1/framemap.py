"""Frame map: where a player is in all three layers at every frame (LOG.md, 2026-12-23). The settled layers are only read.

A frame = for path, speed and angle: type, relative position in the piece, log length of the piece. A `Space` turns that into distances:
version A (labels: same or different) or B (coordinates from the saved distances between types), with or without length."""
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy import sparse

from . import together as G, turnv1 as V
from .common import load_config

N_TYPES, HELD = (181, 156, 49), 49                          # held at the snap = angle label 49
RUNS = ("A6", "A9", "B6", "B9")
WEIGHTS = {"low": .1, "middle": 1 / 3, "high": 1.}
KEEP = .95


# ---------------------------------------------------------------- one play -> frames
def spread(first, n, types):
    """Pieces (first frame of each, sorted) -> per frame: type, relative position, frames in the piece, in the last piece. Before the first piece: type 0."""
    first = np.asarray(first, int); i = np.searchsorted(first, np.arange(n), "right") - 1; end = np.r_[first[1:], n]; size = np.maximum(end - first, 1); ok = i >= 0; t, p, l = np.zeros(n, int), np.zeros(n), np.ones(n)
    t[ok] = np.asarray(types)[i[ok]]; p[ok] = (np.flatnonzero(ok) - first[i[ok]] + 1) / size[i[ok]]; l[ok] = size[i[ok]]; return t, p, l, i == len(first) - 1


def values(k, x, y, left=None, defense=None):
    """One play -> type (n x 3), position (n x 3), log length (n x 3), cut off (n x 3), and the curves and angle pieces used."""
    L = G.path_layer(k, x, y, G.settled()[0]); s, a, e = G.speed_layer(k, x, y); A = V.cut_and_type(k, x, y, left, defense); n = len(s); pt = G.path_types(L)[0]; st = G.speed_types(s, a, e); T, P, S, O = np.zeros((n, 3), np.int16), np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32), np.zeros((n, 3), bool)
    for j, (f, t) in enumerate(((L["frame"][:-1], pt), (e[:-1], st), (A.first_frame.to_numpy(), A.type.to_numpy()))):
        if len(t): t_, p, l, o = spread(f, n, t); T[:, j], P[:, j], S[:, j], O[:, j] = t_, p, np.log(l), o
    held = T[:, 2] == 0; T[held, 2], P[held, 2], S[held, 2] = HELD, np.nan, np.nan; return T, P, S, O, {"L": L, "speed": s, "acc": a, "e": e, "A": A, "pt": pt, "st": st}


def slide(X, m, shift):
    """Each layer (column) moved by its shift around the first m frames; the rest of the play stays."""
    X = np.array(X); at = np.arange(m)
    for j, s in enumerate(shift): X[:m, j] = X[(at - s) % m, j]
    return X


# ---------------------------------------------------------------- distances between types
def saved_distances():
    """The three layers' saved distances between types, as square tables."""
    r = load_config()["paths"]["out"] / "reports"; p = pd.read_csv(r / "path/step5/gaps_between_types_best_turn.csv", index_col=0).to_numpy(float); out = [p]
    for f, c, n in ((r / "speed/types_shared/gaps_between_types_plain.csv", "gap_together", 156), (r / "angle/v1_final/gaps_between_types.csv", "squares_apart", 48)): q = pd.read_csv(f); D = np.zeros((n, n)); D[q.type_a - 1, q.type_b - 1] = q[c]; D[q.type_b - 1, q.type_a - 1] = q[c]; assert (D + np.eye(n) > 0).all(); out.append(D)
    assert [len(d) for d in out] == [181, 156, 48] and all(np.allclose(d, d.T) for d in out); return out


def with_held(D, w):
    """Adds the held label: the average distance between two frames' types, to every type. w: frames per type (held left out)."""
    w = np.asarray(w, float) / np.sum(w); m = w @ D @ w; return np.block([[D, np.full((len(D), 1), m)], [np.full((1, len(D)), m), np.zeros((1, 1))]])


def coordinates(D, w, keep=KEEP):
    """Classical scaling with weighted types. -> coordinates (types x parts), share of the positive part they hold, share of the total that is negative (distances no flat space can keep)."""
    w = np.asarray(w, float) / np.sum(w); u = np.maximum(w, 1e-9); u /= u.sum(); J = np.eye(len(D)) - np.outer(np.ones(len(D)), u); B = -.5 * J @ (D ** 2) @ J.T; q = np.sqrt(u); e, U = np.linalg.eigh(q[:, None] * B * q); e, U = e[::-1], U[:, ::-1]; up = e[e > 1e-12 * e[0]]; k = int(np.searchsorted(np.cumsum(up) / up.sum(), keep) + 1); return U[:, :k] * np.sqrt(e[:k]) / q[:, None], float(up[:k].sum() / up.sum()), float(-e[e < 0].sum() / np.abs(e).sum())


def kept(D, C, w, n=20000, seed=0):
    """How well coordinates keep the distances: correlation and typical miss (% of the typical distance), over type pairs and over random pairs of frames."""
    E = np.sqrt(np.maximum(((C[:, None] - C[None]) ** 2).sum(-1), 0)); i, j = np.triu_indices(len(D), 1); p = np.asarray(w, float) / np.sum(w); rng = np.random.default_rng(seed); a, b = rng.choice(len(D), n, p=p), rng.choice(len(D), n, p=p); f = lambda x, y: (float(np.corrcoef(x, y)[0, 1]), float(100 * np.sqrt(((x - y) ** 2).mean() / (x ** 2).mean()))); return {"type pairs": f(D[i, j], E[i, j]), "frame pairs": f(D[a, b], E[a, b])}


# ---------------------------------------------------------------- the four runs
class Space:
    """Scaling learned on the fitting frames. type (n x 3), position, log length -> vectors, or squared distances through tables."""

    def __init__(self, run, T, P, S, dist=None, wp="middle", wl="middle", length=None):
        self.run, a = run, run[0]; self.length = (length if length is not None else (True,) * 3) if run[1] == "9" else (False,) * 3; self.wp, self.wl = (WEIGHTS[w] if isinstance(w, str) else w for w in (wp, wl)); self.U, self.info = [], []; q = T[:, 2] != HELD
        for j, n in enumerate(N_TYPES):
            w = np.bincount(T[:, j] - 1, minlength=n).astype(float); p = w / w.sum()
            if a == "A": U = np.eye(n) / np.sqrt(max(1 - (p ** 2).sum(), 1e-9))
            else:
                D = dist[j] if j < 2 else with_held(dist[2], w[:48]); C, share, neg = coordinates(D, w); self.info.append({"parts": C.shape[1], "held": share, "negative": neg, **{f"{k}: {m}": v[i] for k, v in kept(D, C, w).items() for i, m in enumerate(("correlation", "typical miss, %"))}}); mean = p @ C; U = (C - mean) / np.sqrt((p @ (C - mean) ** 2).sum())
            tot = np.sqrt(1 + self.wp + (self.wl if self.length[j] else 0)); self.U.append(U / tot)
        ok = lambda Z: [Z[q if j == 2 else slice(None), j].astype(float) for j in range(3)]; self.pm, self.ps = np.array([(z.mean(), z.std()) for z in ok(P)]).T; self.lm, self.ls = np.array([(z.mean(), z.std()) for z in ok(S)]).T; f = np.array([np.sqrt(1 + self.wp + (self.wl if l else 0)) for l in self.length]); self.pf, self.lf = np.sqrt(self.wp) / f, np.where(self.length, np.sqrt(self.wl), 0) / f

    def numbers(self, P, S):
        """Scaled positions and lengths (n x 6); 0 where there is none (held)."""
        return np.nan_to_num(np.c_[(P - self.pm) / self.ps * self.pf, (S - self.lm) / self.ls * self.lf]).astype(np.float32)

    def vectors(self, T, P, S):
        """Full values. A: sparse (labels), B: dense. Columns: path, speed, angle types, then 3 positions, then the lengths in use."""
        Z = self.numbers(P, S)[:, np.r_[True, True, True, self.length]]
        if self.run[0] == "B": return np.concatenate([U[T[:, j] - 1] for j, U in enumerate(self.U)] + [Z], 1).astype(np.float32)
        return sparse.hstack([*[sparse.csr_matrix((np.full(len(T), U[0, 0], np.float32), (np.arange(len(T)), T[:, j] - 1)), shape=(len(T), n)) for j, (U, n) in enumerate(zip(self.U, N_TYPES))], sparse.csr_matrix(Z)], format="csr")

    def blocks(self):
        """Column numbers of each value in `vectors`."""
        o = np.r_[0, np.cumsum([U.shape[1] for U in self.U])]; c = {f"{l} type": np.arange(o[j], o[j + 1]) for j, l in enumerate(G.LAYERS)}; k = o[-1]
        for j, l in enumerate(G.LAYERS): c[f"{l} position"] = np.array([k + j])
        k += 3
        for j, l in enumerate(G.LAYERS):
            if self.length[j]: c[f"{l} length"] = np.array([k]); k += 1
        return c

    def tables(self, C):
        """Squared distance from every type to every row of C (points as in `vectors`), per layer, and C's numbers (rows x 6)."""
        C = np.asarray(C.todense() if sparse.issparse(C) else C, float); b = self.blocks(); T_ = [((U ** 2).sum(1)[:, None] + (C[:, b[f"{l} type"]] ** 2).sum(1) - 2 * U @ C[:, b[f"{l} type"]].T) for l, U in zip(G.LAYERS, self.U)]; Z = np.zeros((len(C), 6))
        for j, l in enumerate(G.LAYERS):
            Z[:, j] = C[:, b[f"{l} position"][0]]
            if self.length[j]: Z[:, 3 + j] = C[:, b[f"{l} length"][0]]
        return [np.maximum(t, 0).astype(np.float32) for t in T_], Z.T.astype(np.float32).copy()

    def nearest(self, T, P, S, C, k=1):
        """The k closest rows of C for every frame -> row numbers, distances. Uses all cores."""
        (a, b, c), Z = self.tables(C); return _nearest(T.astype(np.int64) - 1, self.numbers(P, S), a, b, c, Z, k)


@njit(parallel=True, fastmath=True, cache=True)
def _nearest(T, Q, A, B, C, Z, k):
    n, m = len(T), Z.shape[1]; at, far = np.zeros((n, k), np.int32), np.zeros((n, k), np.float32)
    for i in prange(n):
        d = A[T[i, 0]] + B[T[i, 1]] + C[T[i, 2]]
        for j in range(6):
            q, z = Q[i, j], Z[j]
            for r in range(m): d[r] += (q - z[r]) ** 2
        for h in range(k):
            u = np.argmin(d); at[i, h] = u; far[i, h] = np.sqrt(max(d[u], np.float32(0))); d[u] = np.inf
    return at, far


def on_map(at, far, XY, near=1.):
    """Place on the 2D map: average of the nearest sample frames, the closer the heavier, without those over `near` from the closest one's place."""
    Q = XY[at]; w = 1 / (far + 1e-4) * (np.hypot(*(Q - Q[:, :1]).transpose(2, 0, 1)) <= near); return ((Q * w[..., None]).sum(1) / w.sum(1)[:, None]).astype(np.float32)


# ---------------------------------------------------------------- small helpers
def runs_of(c):
    """Labels in time order -> labels without repeats."""
    c = np.asarray(c); return c[np.r_[True, c[1:] != c[:-1]]] if len(c) else c


def next_counts(c, play, k):
    """How often cluster j is the next different one after cluster i in the same play."""
    c, play = np.asarray(c), np.asarray(play); q = np.r_[True, (c[1:] != c[:-1]) | (play[1:] != play[:-1])]; c, play = c[q], play[q]; s = play[1:] == play[:-1]; N = np.zeros((k, k), int); np.add.at(N, (c[:-1][s], c[1:][s]), 1); return N


def by_size(lab, k):
    """New numbers, the largest cluster first. -> old number of each new one."""
    return np.argsort(-np.bincount(lab[lab >= 0], minlength=k), kind="stable")


def number(K, agree, line=.8):
    """The most clusters two halves of the players still agree on; if none reaches the line, the most agreed-on number."""
    K, agree = np.asarray(K), np.asarray(agree); ok = agree >= line; return int(K[ok].max() if ok.any() else K[agree.argmax()])
