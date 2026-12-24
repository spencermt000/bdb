"""Layer 4, round 2: types from fewer features (LOG.md, 2026-12-23). The parts without files. Pieces, features, scaling and the splitting rule are round 1's (fixed4.py)."""
import numpy as np

from . import fixed4 as F

CORE = ("net turn", "bulge", "sideways acceleration", "speed range", "speed variation")
IN = {"C": CORE, "D": (*CORE, "turn variation", "acceleration range")}
SUDDEN = [F.NAMES.index(n) for n in ("turn variation", "acceleration range")]
LEAST = 20                                                  # pieces a drill and position needs from both groups of years


def columns(v):
    """Column numbers of the features in a version (A: all 11)."""
    return [j for j, n in enumerate(F.NAMES) if v not in IN or n in IN[v]]


def weights(v):
    """Same weight for every feature in the version, 0 for the others. Adds up to 1."""
    w = np.zeros(len(F.NAMES)); w[columns(v)] = 1 / len(columns(v)); return w


def make(X, w, seed, wants):
    """One tree, several stops. wants: {key: (limit, number or None)} -> {key: averages, most weight first}, as fixed4.make."""
    S = F.Slicer(X, w, seed); out = {}
    for k, (l, n) in wants.items():
        C = S.types(l, n); out[k] = C[np.argsort(-np.bincount(F.nearest(X, C)[0], w, len(C)), kind="stable")]
    return out


def averages(Z, lab, w, n):
    """Weighted average of all 11 scaled features in each of n types (0 for a type without pieces)."""
    W = np.bincount(lab, w, n); return np.stack([np.bincount(lab, w * z, n) for z in Z.T], 1) / np.where(W > 0, W, 1)[:, None]


# ---------------------------------------------------------------- years
def cells(drill, position, late):
    """Rows of 2023-24 and of 2025 for every drill and position with LEAST of both."""
    key = np.char.add(np.char.add(np.asarray(drill, str), "|"), np.asarray(position, str)); out = []
    for k in np.unique(key):
        i = np.flatnonzero(key == k); a, b = i[~late[i]], i[late[i]]
        if min(len(a), len(b)) >= LEAST: out.append((a, b))
    return out


def apart(x, C, n):
    """% of pieces that would have to change type to make the two groups of years equal, drills weighted by their smaller group. x: types from 0."""
    a = b = 0.; s = 0
    for e, o in C:
        k = min(len(e), len(o)); a = a + k * np.bincount(x[e], minlength=n) / len(e); b = b + k * np.bincount(x[o], minlength=n) / len(o); s += k
    return 50 * np.abs(a - b).sum() / s if s else np.nan


def matched(Z, C, cols):
    """Give 2023-24 pieces 2025's values on these columns: same rank inside the drill and position, 2025's value."""
    Z = Z.copy()
    for e, o in C:
        for j in cols:
            v = Z[e, j]; r = np.empty(len(e)); r[np.argsort(v, kind="stable")] = (np.arange(len(e)) + .5) / len(e); Z[e, j] = np.quantile(Z[o, j], r)
    return Z


# ---------------------------------------------------------------- what is lost
def inside(Z, lab, w, n):
    """SD inside the types, as a share of the SD of all pieces, for every column: over all types, and per type."""
    w = w / w.sum(); all_ = np.sqrt(w @ (Z - w @ Z) ** 2); d = (Z - averages(Z, lab, w, n)[lab]) ** 2; W = np.bincount(lab, w, n); each = np.stack([np.bincount(lab, w * c, n) for c in d.T], 1) / np.where(W > 0, W, 1)[:, None]; return np.sqrt(w @ d) / all_, np.sqrt(each) / all_


def rms(a, b):
    return np.sqrt(((a - b) ** 2).mean(-1))


def most_apart(V, player):
    """Rows of the two pieces from different players that are farthest apart (V: two columns)."""
    t = np.linspace(0, np.pi, 24, endpoint=False); P = V @ np.stack([np.cos(t), np.sin(t)]); i = np.unique(np.concatenate([np.argsort(P, 0, kind="stable")[:15].ravel(), np.argsort(-P, 0, kind="stable")[:15].ravel()])); D = rms(V[i][:, None], V[i][None]); D[player[i][:, None] == player[i][None]] = -1; a, b = np.unravel_index(D.argmax(), D.shape); return i[a], i[b]


def random_pairs(lab, player, n, rng):
    """n random pairs from the same type and different players, types drawn by their size."""
    o = np.argsort(lab, kind="stable"); s = np.searchsorted(lab[o], np.arange(lab.max() + 2)); a = rng.integers(len(lab), size=n); k = lab[a]; b = o[s[k] + (rng.random(n) * (s[k + 1] - s[k])).astype(int)]; q = player[a] != player[b]; return a[q], b[q]


def closest_pairs(D, k=5):
    i, j = np.triu_indices(len(D), 1); o = np.argsort(D[i, j], kind="stable")[:k]; return list(zip(i[o], j[o]))
