"""v3.0 analyses 1: do fixed and sliding windows make different types? (CLAUDE_v3.0_analyses.md section 5, LOG.md 2026-12-24.) Run types3_make first.

    .venv/bin/python -m p1.types3_same sample FOLDER
    .venv/bin/python -m p1.types3_same                  -> out/reports/v3/analyses/1_same_types/

Every set of types sorts the same windows, so this is about the types and not about which windows are read."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from . import fixed4 as F, together4 as T4, types3_make as K
from .feat3_setup import COL

DRAWS, TINY = 300, 10
SIDES, ON = ("both", "games", "combine"), ("all windows", "fixed windows")
r_ = range(1, K.TIMES + 1)
PAIRS = {                                                   # group -> pairs of sets
    "fixed and sliding": [("fixed", "sliding")],
    "fixed and sliding without fixed": [("fixed", "sliding without fixed")],
    "fixed and a quarter of sliding": [("fixed", "sliding, a quarter")],
    "other start frame": [(a, b) for i, a in enumerate(K.MAIN[:4]) for b in K.MAIN[i + 1:4]],
    "sliding and a quarter of it": [("sliding", "sliding, a quarter")],
    "fixed, other random start": [("fixed", "fixed, again")],
    "sliding, other random start": [("sliding", "sliding, again")],
    "other players, fixed": [(f"fixed, half {r}a", f"fixed, half {r}b") for r in r_],
    "other players, sliding": [(f"sliding, half {r}a", f"sliding, half {r}b") for r in r_],
    "fixed and sliding, same half": [(f"fixed, half {r}{h}", f"sliding, half {r}{h}") for r in r_ for h in "ab"]}
QUESTIONS = tuple(PAIRS)[:3]
AGAINST = [(q, b) for q in QUESTIONS for b in ("other start frame", "fixed, other random start", "sliding, other random start")] + [("fixed and sliding, same half", b) for b in ("other players, fixed", "other players, sliding")] + [("fixed and sliding", "fixed and sliding without fixed")]


# ================================================================ agreement
def rand(cells, a, b, n):
    """Adjusted Rand index from sums of squares-like pair counts: cells, rows, columns (last axis = draws)."""
    f = lambda c: (c * (c - 1.)).sum(0); j, x, y, t = f(cells), f(a), f(b), n * (n - 1.); e = x * y / t; return (j - e) / ((x + y) / 2 - e)


def agreement(a, b, player, D):
    """Two sortings of the same windows. D: draws x players, how often each is drawn. -> agreement per draw (1 = the same, 0 = chance)."""
    na, nb, P = int(a.max()) + 1, int(b.max()) + 1, D.shape[1]; u, code = np.unique(a.astype(np.int64) * nb + b, return_inverse=True)
    M = coo_matrix((np.ones(len(a)), (code, player)), (len(u), P)).tocsr() @ D.T; A, B = np.zeros((na, M.shape[1])), np.zeros((nb, M.shape[1])); np.add.at(A, u // nb, M); np.add.at(B, u % nb, M); return rand(M, A, B, M.sum(0))


def weighted(a, b, w):
    """The same with a weight per window (their sum = how many windows there are)."""
    nb = int(b.max()) + 1; w = w * len(w) / w.sum(); return float(rand(*(np.bincount(c, w) for c in (a.astype(np.int64) * nb + b, a, b)), float(len(w))))


def partner(A, B):
    """Every type of A -> closest type of B (from 0) and the gap between their averages."""
    s = 1 / np.sqrt(A.shape[1]); return F.nearest(A * s, B * s)[:2]


# ================================================================ workers
_G = {}


def start(d, od):
    d = Path(d); W = pd.read_parquet(d / "W.parquet"); K.start(d); ids, pl = np.unique(W.player.to_numpy(), return_inverse=True); pos = K.one_position(W).reindex(ids).to_numpy(str)
    _G.update(dir=d, W=W, Z=K._G["Z"], half=K._G["half"], M=K.load_types(Path(od)), pl=pl, D=T4.redraws(pos, DRAWS, K.HALF_SEED), P=len(ids), w=K.weights(W), games=(W.data == "games").to_numpy(), fixed=(W["shift"] == 0).to_numpy())


def file_of(d, l, s, k): return d / f"{l}_{s.replace(' ', '_').replace(',', '')}_{k:g}.npy"


def picks(g=None):
    """(windows, side) -> which windows."""
    G = g or _G; side = {"both": slice(None), "games": G["games"], "combine": ~G["games"]}; n = len(G["games"]); O = {}
    for on in ON:
        for s in SIDES: m = np.ones(n, bool) if on == ON[0] else G["fixed"].copy(); O[on, s] = m if s == "both" else m & side[s]
    return O


def w_sort(a):
    """One set sorts every window: labels to a file, and its rows of the size and fit tables."""
    l, s, k = a; C = _G["M"][l, s, k]; lab, gap, *_ = K.give(_G["Z"][l], C); np.save(file_of(_G["dir"], l, s, k), lab.astype(np.int16)); n = len(C); has = coo_matrix((np.ones(len(lab)), (lab, _G["pl"])), (n, _G["P"])).tocsr(); players = np.diff(has.indptr); O = []
    seen = None if "half" not in s else _G["half"][int(s[-2]) - 1] == (s[-1] == "a")
    for (on, sd), m in picks().items():
        w = _G["w"] * m; w = w / w.sum(); W = np.bincount(lab, w, n); tiny = players < TINY
        row = {"layer": l, "set": s, "limit": k, "on": on, "side": sd, "types": n, "hold 90%": F.holding(W), "largest, %": 100 * W.max(), "tiny types": int(tiny.sum()), "in tiny types, %": 100 * W[tiny].sum(), "fit, %": 100 * w[gap <= k].sum()}
        if seen is not None: u = w * ~seen; row["fit, unseen players, %"] = 100 * u[gap <= k].sum() / u.sum()
        O.append(row)
    return O


def w_pair(a):
    l, k, g, x, y = a; lx, ly = (np.load(file_of(_G["dir"], l, s, k)) for s in (x, y)); A, B = _G["M"][l, x, k], _G["M"][l, y, k]; head = {"layer": l, "limit": k, "group": g, "a": x, "b": y}; O, V = [], {}
    pa, pb = partner(A, B), partner(B, A)
    for (on, sd), m in picks().items():
        full = on == ON[0]; v = agreement(lx[m], ly[m], _G["pl"][m], _G["D"] if full else _G["D"][:1]); w = _G["w"] * m; w = w / w.sum()
        if full: V[sd] = v
        near = {f"{n}, partner within {t}, %": 100 * w[(p[1] <= c)[q]].sum() for n, p, q in (("a", pa, lx), ("b", pb, ly)) for t, c in (("the limit", k), ("half the limit", k / 2))}
        O.append({**head, "on": on, "side": sd, "agreement": v[0], "with weights": weighted(lx[m], ly[m], w[m]), **near, "a, types without": int((pa[1] > k).sum()), "b, types without": int((pb[1] > k).sum()), "a, typical gap": float(w @ pa[1][lx]), "b, typical gap": float(w @ pb[1][ly])})
    return O, (l, k, g, V)


def alone(W, Z, M, w, lab, l, k):
    """Every type of fixed and of sliding, its closest type in the other set, and its middle values."""
    O = []; cols = [COL[c] for c in K.LAYERS[l]]
    for a, b in (("fixed", "sliding"), ("sliding", "fixed")):
        i, g = partner(M[l, a, k], M[l, b, k]); by = W.assign(t=lab[a], w=w).groupby("t"); n = range(len(g))
        O.append(pd.DataFrame({"layer": l, "limit": k, "set": a, "type": np.arange(len(g)) + 1, "closest in the other set": i + 1, "gap": g, "has a partner": g <= k, "windows": by.size().reindex(n, fill_value=0), "players": by.player.nunique().reindex(n, fill_value=0), "share, %": 100 * by.w.sum().reindex(n, fill_value=0) / w.sum(), **{f"middle {c}": by[c].median().reindex(n) for c in cols}}))
    return pd.concat(O, ignore_index=True)


def ranged(v): lo, hi = np.quantile(v[1:], (.025, .975)); return {"value": v[0], "low": lo, "high": hi}


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); su, sample = K.where("setup"); od, _ = K.where("1_same_types"); W = K.windows(sample); M = K.load_types(su)
    with tempfile.TemporaryDirectory() as d:
        K.share_out(W, d)
        with Pool(K.WORKERS, start, (d, su)) as pool:
            jobs = sorted(M, key=lambda q: -len(M[q])); S = pd.DataFrame([r for o in pool.imap_unordered(w_sort, jobs, chunksize=1) for r in o]); say(f"{len(jobs)} sortings of {len(W):,} windows")
            jobs = [(l, k, g, *p) for k in K.LIMITS for l in K.LAYERS for g, v in PAIRS.items() for p in v]; out = pool.map(w_pair, jobs, chunksize=1); say(f"{len(jobs)} pairs of sets")
        w = K.weights(W); A = pd.concat([alone(W, None, M, w, {s: np.load(file_of(Path(d), l, s, k)) for s in K.SAVED}, l, k) for l in K.LAYERS for k in K.LIMITS], ignore_index=True)
    order = lambda T: T.assign(_l=T.layer.map(list(K.LAYERS).index), _s=T["set"].map(K.SETS.index)).sort_values(["_l", "limit", "_s"], kind="stable").drop(columns=["_l", "_s"]); order(S).to_csv(od / "sizes.csv", index=False); pd.DataFrame([r for o, _ in out for r in o]).to_csv(od / "pairs.csv", index=False); A.to_csv(od / "types_and_partners.csv", index=False)
    V = {}
    for _, (l, k, g, v) in out:
        for sd, z in v.items(): V.setdefault((l, k, sd, g), []).append(z)
    names = ("layer", "limit", "side"); G = pd.DataFrame([{**dict(zip(names, q)), "group": q[3], "pairs": len(v), **ranged(np.mean(v, 0)), "smallest": min(z[0] for z in v), "largest": max(z[0] for z in v)} for q, v in V.items()]); G.to_csv(od / "agreement.csv", index=False)
    D = pd.DataFrame([{**dict(zip(names, q)), "a": a, "b": b, **ranged(np.mean(V[*q, a], 0) - np.mean(V[*q, b], 0))} for q in dict.fromkeys(z[:3] for z in V) for a, b in AGAINST]); D.to_csv(od / "differences.csv", index=False); say("saved")
    print(G[G.side == "both"].pivot_table(index="group", columns=["layer", "limit"], values="value", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
