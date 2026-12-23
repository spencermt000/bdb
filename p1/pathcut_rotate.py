"""Types made with the best rotation: each segment is rotated about its start (and flipped if that helps) onto the average it is
compared with. Same splitting, starts and stop as p1/pathcut_types.py; only the rotation differs. (LOG.md 2026-12-22)"""
import zlib

import numpy as np

from . import pathcut_types as T

TOL, ROUNDS, TIE = 1e-9, 300, 1e-7


def cx(X):
    n = X.shape[-1] // 2; return X[..., :n] + 1j * X[..., n:]


def flat(Z):
    return np.concatenate([Z.real, Z.imag], -1)


def compare(Z, C):
    """Complex shapes against complex averages -> squared distance after the best rotation (rows x averages), and is it flipped."""
    H = C.conj().T; a, b = np.abs(Z @ H), np.abs(Z.conj() @ H); q = (np.abs(Z) ** 2).sum(1)[:, None] + (np.abs(C) ** 2).sum(1)
    return np.maximum(q - 2 * np.maximum(a, b), 0), b > a


def onto(Z, C, flip):
    """Each row of Z rotated (and flipped) onto the matching row of C (or the one average)."""
    Z = np.where(np.asarray(flip)[:, None], Z.conj(), Z); u = (Z * C.conj()).sum(1); return Z * np.exp(-1j * np.angle(u))[:, None]


def _closest(Z, C):
    D, F = compare(Z, C); i = D.argmin(1); r = np.arange(len(Z)); return i, F[r, i], D[r, i]


def _lloyd(Z, C, w):
    lab = None
    for _ in range(ROUNDS):
        new, flip, d = _closest(Z, C); R = onto(Z, C[new], flip) * w[:, None]; N = C.copy()
        for k in range(len(C)):
            m = new == k
            if m.any():
                N[k] = R[m].sum(0) / w[m].sum()
            else:
                N[k] = Z[np.argmax(w * d)]
        done = lab is not None and np.array_equal(new, lab) and np.sqrt((np.abs(N - C) ** 2).mean(1)).max() < TOL; C, lab = N, new
        if done:
            break
    return (C, *_closest(Z, C))


def kmeans(Z, K, w, n_init=T.N_INIT, seed=0):
    """T.mirror_kmeans with the best rotation (the same random starts). -> averages, group, flipped, summed squared distance."""
    n = len(Z); best = None
    for init in range(n_init):
        rng = np.random.default_rng(seed + init); C = [Z[rng.choice(n, p=w / w.sum())]]
        for _ in range(1, K):
            p = w * _closest(Z, np.array(C))[2]; C.append(Z[rng.choice(n, p=p / p.sum())] if p.sum() > 0 else Z[rng.integers(n)])
        C, lab, flip, d = _lloyd(Z, np.array(C), w); s = float((w * d).sum())
        if best is None or s < best[3] * (1 - TIE):          # the same solution from two starts: keep the first, whatever the rounding
            best = (C, lab, flip, s)
    return best


class Slicer(T.Slicer):
    """T.Slicer with the best rotation in splitting and averaging."""

    def __init__(self, X, w, seed=0):
        self.X, self.w, self.seed, self.n = cx(np.asarray(X, float)), np.asarray(w, float) / np.sum(w), seed, X.shape[1] // 2; self.nodes, self.kid = {}, {}
        self._put("r", np.arange(len(X)), kmeans(self.X, 1, self.w, seed=seed)[0][0])

    def _put(self, path, idx, c):
        self.nodes[path] = (idx, c, np.sqrt(compare(self.X[idx], c[None])[0][:, 0] / self.n))

    def split(self, path):
        if path not in self.kid:
            idx = self.nodes[path][0]; self.kid[path] = None
            if len(idx) > 1:
                C, lab, _, _ = kmeans(self.X[idx], 2, self.w[idx], seed=(self.seed * 1000003 + zlib.crc32(path.encode())) % 2 ** 31)
                if 0 < lab.sum() < len(lab):
                    for k in (0, 1):
                        self._put(path + str(k), idx[lab == k], C[k])
                    self.kid[path] = (path + "0", path + "1")
        return self.kid[path]

    def types(self, limit, number=None):
        return flat(super().types(limit, number))


def nearest(X, C, chunk=4000):
    """T.nearest with the best rotation -> type, flipped, gap, gap to the second closest."""
    Z, A = cx(X), cx(C); n = Z.shape[1]; out = []
    for s in range(0, len(Z), chunk):
        D, F = compare(Z[s:s + chunk], A); r = np.arange(len(D)); i = D.argmin(1); g = D[r, i]; f = F[r, i]
        if len(A) > 1:
            D[r, i] = np.inf; h = D.min(1)
        else:
            h = np.full(len(D), np.inf)
        out.append((i, f, np.sqrt(g / n), np.sqrt(h / n)))
    return tuple(np.concatenate(v) for v in zip(*out))


def to_own(X, C, lab, chunk=20000):
    """Gap to the type each segment already has, after the best rotation; and the rotation that needs, in degrees (0 to 180)."""
    Z, A = cx(X), cx(C)[lab]; u, v = (Z * A.conj()).sum(1), (Z.conj() * A.conj()).sum(1); f = np.abs(v) > np.abs(u); d = (np.abs(Z) ** 2).sum(1) + (np.abs(A) ** 2).sum(1) - 2 * np.maximum(np.abs(u), np.abs(v))
    return np.sqrt(np.maximum(d, 0) / Z.shape[1]), np.abs(np.degrees(np.angle(np.where(f, v, u))))


def by_rule(X, rule, closed=None):
    """Shapes rotated so the end ('end') or the farthest point ('far') points right; 'current': the end, or the farthest point where closed."""
    Z = cx(X); far = Z[np.arange(len(Z)), np.abs(Z).argmax(1)]; e = {"end": Z[:, -1], "far": far, "current": np.where(closed, far, Z[:, -1]) if closed is not None else Z[:, -1]}[rule]
    return flat(Z * np.exp(-1j * np.angle(np.where(np.abs(e) > 1e-12, e, 1)))[:, None])
