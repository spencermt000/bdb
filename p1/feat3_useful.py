"""v3.0 features, step 4: scaling, gaps between plays with blanks left out, and the rows (CLAUDE_v3.0_features.md section 8, LOG.md 2026-12-24). No files here."""
import numpy as np
from numba import njit, prange

from . import fixed4 as F, fixed4v3 as E
from .feat3_setup import COL
from .fixed4seq import _slip

SPEED, ANGLE = ("1", "7", "9", "17", "36"), ("20", "24", "34", "36", "53")
OUT = {"speed": ("10", "15", "41a"), "angle": ("38",)}      # taken out of the layer after step 3
WHOLE = "7w"                                                # 7 with the top speed of the whole play
USED = (*dict.fromkeys(SPEED + ANGLE + OUT["speed"] + OUT["angle"]), WHOLE)
LOG, SIGNED, PLAIN = ("15", "20", "34", "36"), ("9", "10", "17", "24", "41a"), ("1", "7", "38", "53", WHOLE)
STRICT, SLIP = 0, 1
ASKED = ("17", "24", "36")


# ================================================================ scaling
def prepare(v, how, floor, logs=True):
    """One feature before it is cut off and divided. Blank stays blank."""
    if how == "plain" or not logs: return v
    return np.log(np.maximum(v, 0) + floor) if how == "log" else E.signed_log(v, floor)


def way(k): return "log" if k in LOG else "sign x log" if k in SIGNED else "plain"


def fit(v, w, how, floor, logs=True):
    """Where to cut off (0.1 and 99.9%) and the spread, from windows with a value."""
    q = ~np.isnan(v); u, w = prepare(v[q], how, floor, logs), w[q] / w[q].sum(); lo, hi = F.quantile(u, w, F.CAPS); u = np.clip(u, lo, hi); m = w @ u; return {"how": how if logs else "plain", "floor": float(floor), "low": float(lo), "high": float(hi), "mean": float(m), "sd": float(np.sqrt(w @ (u - m) ** 2))}


def scaled(v, sc):
    """0 stays 0 for the ones with a sign; the average is taken off the others."""
    return (np.clip(prepare(v, sc["how"], sc["floor"]), sc["low"], sc["high"]) - (0 if sc["how"] == "sign x log" else sc["mean"])) / sc["sd"]


def skew(u, w): q = ~np.isnan(u); u, w = u[q], w[q] / w[q].sum(); m = w @ u; return float(w @ (u - m) ** 3 / (w @ (u - m) ** 2) ** 1.5)


# ================================================================ gaps
@njit(cache=True)
def apart(a, b):
    """Root of the average squared difference over the features both have. Blank if there is none."""
    s, k = 0.0, 0
    for i in range(len(a)):
        d = a[i] - b[i]
        if d == d: s += d * d; k += 1
    return np.sqrt(s / k) if k else np.nan


@njit(parallel=True, cache=True)
def plays_apart(off, n, still, X, one_still, ok, how):
    """Plays x plays: average gap window by window over the time both have. X: windows x features (blank allowed). Blank where not ok, or where no window can be compared."""
    N = len(off); D = np.full((N, N), np.nan, np.float32)
    for i in prange(N):
        for j in range(N):
            if not ok[i, j]: continue
            m = min(n[i], n[j]); p, q = off[i], off[j]
            if how == STRICT:
                s, k = 0.0, 0
                for x in range(m):
                    a, b = still[p + x], still[q + x]; g = (0.0 if a == b else one_still) if a or b else apart(X[p + x], X[q + x])
                    if g == g: s += g; k += 1
                if k: D[i, j] = np.round(s / k, 6)
            elif m:
                M = np.full((m, m), np.inf)
                for x in range(m):
                    for y in range(max(0, x - 1), min(m, x + 2)):
                        a, b = still[p + x], still[q + y]; g = (0.0 if a == b else one_still) if a or b else apart(X[p + x], X[q + y]); M[x, y] = g if g == g else one_still
                D[i, j] = np.round(_slip(M, m), 6)
    return D


def random_gap(X, w, n=200_000, seed=0):
    """Average gap between two random moving windows."""
    i, j = np.random.default_rng(seed).choice(len(X), (2, n), p=w / w.sum()); d = (X[i] - X[j]) ** 2; k = (~np.isnan(d)).sum(1); q = k > 0; return float(np.sqrt(np.nansum(d[q], 1) / k[q]).mean())


# ================================================================ the rows
def name(k): return COL[k]


def rows():
    """name -> features. 'whole' rows use 7 from the whole play."""
    u = lambda *L: tuple(dict.fromkeys(k for l in L for k in l)); less = lambda L, k: tuple(x for x in L if x != k); R = {}; B = u(SPEED, ANGLE)
    for l, L in (("speed", SPEED), ("angle", ANGLE)):
        R[f"{l} list"] = L
        for k in L: R[f"{l} list without {k}"] = less(L, k)
        for k in OUT[l]: R[f"{l} list with {k} added back"] = L + (k,)
        if len(OUT[l]) > 1: R[f"{l}, all after step 2"] = L + OUT[l]
    R["speed list with 41a in place of 9"] = tuple("41a" if k == "9" else k for k in SPEED); R["both lists"] = B
    for k in ASKED: R[f"both lists without {k}"] = less(B, k)
    for k in B: R[f"{k} alone"] = (k,)
    w = lambda L: tuple(WHOLE if k == "7" else k for k in L); R["speed list, 7 from the whole play"] = w(SPEED); R["both lists, 7 from the whole play"] = w(B); R["7 alone, from the whole play"] = (WHOLE,); return R


SIX, AVG, TYPES = "layer 4's 6 features", "average speed in 18 groups", "layer 4 types"
MAIN = ("speed list", "angle list", "both lists")


def differences():
    """(row, against, what kind of question)."""
    O = []
    for l, L in (("speed", SPEED), ("angle", ANGLE)): O += [(f"{l} list without {k}", f"{l} list", "without") for k in L] + [(f"{l} list with {k} added back", f"{l} list", "added back") for k in OUT[l]]
    O += [("speed, all after step 2", "speed list", "added back"), ("speed list with 41a in place of 9", "speed list", "swap")] + [(f"both lists without {k}", "both lists", "without") for k in ASKED] + [("both lists", f"{l} list", "both") for l in ("speed", "angle")]
    O += [(m, r, "before") for m in MAIN for r in (SIX, AVG)] + [("speed list, 7 from the whole play", "speed list", "throw"), ("both lists, 7 from the whole play", "both lists", "throw"), ("7 alone, from the whole play", "7 alone", "throw")]; return O
