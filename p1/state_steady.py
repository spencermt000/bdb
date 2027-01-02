"""Type lengths, step 1b: a fair test for the motion rule (docs/Phase 2 - Type lengths.md, LOG.md 2027-01-02). Made-up plays, trial types, nothing is picked.

    .venv/bin/python -m p1.state_steady sample FOLDER     60 plays a kind, 1 start, 1 split, written to FOLDER
    .venv/bin/python -m p1.state_steady                   -> out/reports/state/2_steady/
    .venv/bin/python -m p1.state_steady times             -> times.csv there: how long a split into halves takes

New plays: movements that are steady changes, and fresh plays with no states. The saved fits of step 1 are only read, and scored again with a change as a stay of its own."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
import pickle
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import cutnoise as N, state_dial as L, state_made as M, state_setup as S, turncut as T
from .common import load_config, out_dir

NEW_KINDS, OLD = ("steady", "fresh none"), M.KINDS
NAME = ("speeds up hard", "speeds up gently", "slows hard", "slows gently", "bend tightens", "bend opens", "steady straight", "steady bend")
RATE, USUAL, OFTEN = np.array([5, 2, -5, -2, 0, 0, 0, 0.]) / 10, np.array([8, 14, 8, 14, 12, 12, 16, 10]), np.array([8, 3, 8, 3, 2, 2, 1.5, 2])     # yd/s per frame; frames; how often each is picked among those that fit
SLOWEST, FASTEST, WIDE, STRAIGHT, TIGHT, BEND, VARY = 1., 9., .2, 20., 180., 60., .1          # yd/s; spread of a length; deg/s; spread of a rate
CHANGES, WAY = 6, np.array([1, 1, -1, -1, 2, -2])          # movements 1 to 6 are changes; same size = can be compared, sign = direction
SHORT, DRAWS = 3, 20                                        # a change in the old plays has at least this many frames; draws for luck
CELL = L.CELL
WORKERS, BIG = 12, 5


def where():
    if "sample" in sys.argv: d = Path(sys.argv[sys.argv.index("sample") + 1]); (d / "work").mkdir(parents=True, exist_ok=True); return d, str(d)
    d = out_dir(load_config(), "reports", "state", "2_steady"); (d / "work").mkdir(exist_ok=True); return d, False


# ================================================================ the plays
def steady(rng, n):
    """-> speed, turn per second, movement and number of the stay, per frame. The play starts somewhere inside a stay."""
    s, W, Z, I, k, side = [rng.uniform(SLOWEST, FASTEST)], [], [], [], -1, 1; skip = int(rng.integers(60, 100))
    while len(Z) < n + skip:
        end = s[-1] + RATE * USUAL * (1 + VARY); ok = (end >= SLOWEST) & (end <= FASTEST); ok[k] &= k < 0; p = OFTEN * ok; bend = k in (4, 5, 7); k = int(rng.choice(8, p=p / p.sum())); m = max(SHORT, int(round(rng.normal(USUAL[k], WIDE * USUAL[k]))))
        side = side if bend else rng.choice((-1, 1)); v = RATE[k] * (1 + VARY * rng.normal()); v = np.clip(v, (SLOWEST - s[-1]) / m, (FASTEST - s[-1]) / m)
        w = np.geomspace(STRAIGHT, TIGHT, m)[:: 1 if k == 4 else -1] if k in (4, 5) else np.full(m, BEND * (k == 7)); w = w * (1 + VARY * rng.normal())
        I += [I[-1] + 1 if I else 0] * m; Z += [k] * m; W += list(side * w); s += list(s[-1] + v * np.arange(1, m + 1))
    c = slice(skip, skip + n); return np.array(s[1:])[c], np.array(W)[c], np.array(Z)[c], np.array(I)[c]


def make(a):
    """One play -> as state_made.make."""
    kind, i, n, W, nm = a; j = NEW_KINDS.index(kind); rng = np.random.default_rng([M.SEED, 20, j, i]); s, w, z = steady(rng, n)[:3] if not j else M.wander(rng, n, W); k, x, y = T.positions(s, np.cumsum(w) / 10, rng.uniform(0, 360)); x, y = N.add_tracking_noise(x, y, nm, .5, rng); O = {}
    for l, v in M.LEVELS.items(): r = np.random.default_rng([M.SEED, 21, j, i]); xx, yy = N.add_tracking_noise(x, y, nm, v, r) if v else (x, y); O[l] = S.measure(k, xx, yy)
    return {"truth": z[S.EDGE:n - S.EDGE], "x": x[k >= 0], "y": y[k >= 0], "levels": O}


@lru_cache(2)
def saved(kind, sample=False):
    d = Path(sample) if sample else out_dir(load_config(), "reports", "state", "2_steady"); return pickle.loads((d / "work" / f"{kind}.pkl").read_bytes())


def plays(od, sample, pool):
    """Made, measured and saved. Lengths of the plays, scale and real spread are those of E0."""
    nm, scale, W = N.noise_model(load_config()), json.loads((L.made() / "scale.json").read_text()), dict(np.load(L.made() / "real_spread.npz")); n = [len(z) + 2 * S.EDGE for z in M.data(L.made(), "lengths")["truth"]][:60 if sample else None]; new = 12 if sample else M.NEW
    for j, kind in enumerate(NEW_KINDS):
        P = pool.map(make, [(kind, i, m, W, nm) for i, m in enumerate(n)], chunksize=10); at = np.random.default_rng([M.SEED, 7]).permutation(len(n)); V = {l: [S.ready(p["levels"][l], scale, [M.SEED, 22 + j, i, q]) for i, p in enumerate(P)] for q, l in enumerate(M.LEVELS)}
        (od / "work" / f"{kind}.pkl").write_bytes(pickle.dumps({"levels": {l: {c: [v[c] for v in q] for c in L.INPUTS} for l, q in V.items()}, "truth": [p["truth"] for p in P], "see": [p["levels"]["as made"]["see"] for p in P], "raw": [p["levels"]["as made"]["D"] for p in P], "xy": [(p["x"], p["y"]) for p in P], "fit": np.sort(at[new:]), "new": np.sort(at[:new]), "settled": None if j else [np.ones(len(p["truth"]), bool) for p in P]}))


# ================================================================ changes as stays of their own
def parts(kind, D):
    """The true stays with every change as a stay of its own. -> number of the part for every frame, per play, and one row per part: play, start, length, whole (not cut off), change, what (the kind of change or the state), way (comparable size, sign = direction)."""
    Y, O = [], []; level = np.unique(M.SPEED, return_inverse=True)[1]
    for i, z in enumerate(D["truth"]):
        s = S.stays([z]); y = np.zeros(len(z), int); at = 0
        for q, (a, n, k, f, l) in enumerate(s[["start", "length", "state", "first", "last"]].itertuples(index=False)):
            if kind in OLD:
                ok = D["settled"][i][a:a + n]; c = int(np.argmax(ok)) if ok.any() else n; b = s.state[q - 1] if q else k; u, v = level[b], level[k]; c = c if c >= SHORT and not f else 0
                P = [(a, c, True, u * 10 + v, np.sign(v - u), not (l and c == n))] * (c > 0) + [(a + c, n - c, False, k, 0, not f and not l)] * (n > c)
            else: P = [(a, n, k < CHANGES, k, WAY[k] if k < CHANGES else 0, not f and not l)]
            for b, m, *r in P: y[b:b + m] = at; at += 1; O.append((i, b, m, *r))
        Y.append(y)
    return Y, pd.DataFrame(O, columns=["play", "start", "length", "change", "what", "way", "whole"])


def own(a, n, stay, size):
    """a, n: first frame (all plays in a row) and length of every window. stay: number of the found stay per frame, size: their lengths. -> does one found stay cover half of the window, with half of that stay inside the window?"""
    w = np.repeat(np.arange(len(a)), n); f = np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum()); P, c = np.unique(np.c_[w, stay[f]], axis=0, return_counts=True); ok = (2 * c >= n[P[:, 0]]) & (2 * c >= size[P[:, 1]]); return np.bincount(P[:, 0][ok], minlength=len(a)) > 0


def found(p, Z, seed=0):
    """p: parts that are whole. -> one row per part: found as a stay of its own, by luck, length of the found stay at its middle, and its type."""
    o = S.offsets(Z); stay, s = L.per_frame(Z); size = s.length.to_numpy(); i, n = p.play.to_numpy(), p.length.to_numpy(); a = o[i] + p.start.to_numpy(); mid = stay[a + n // 2]; rng = np.random.default_rng(seed); T_ = np.diff(o)[i]; luck = np.mean([own(o[i] + rng.integers(0, T_ - n + 1), n, stay, size) for _ in range(DRAWS)], 0); return p.assign(found=own(a, n, stay, size), luck=luck, got=size[mid], type=s.state.to_numpy()[mid])


def alike(f):
    """f: changes with their found type. -> % of pairs from different plays that got the same type: same kind, other kind the same way, opposite way."""
    k, w = np.unique(f.what, return_inverse=True); way = np.array([f.way[f.what == q].iloc[0] for q in k]); n = len(k); one = np.eye(n)[w]; tot = lambda key: (lambda g: (lambda G: (np.add.at(G, g, one), G.T @ G)[1])(np.zeros((g.max() + 1, n))))(np.unique(key, axis=0, return_inverse=True)[1].ravel()); t, p = f.type.to_numpy(), f.play.to_numpy()
    both = tot(t[:, None]) - tot(np.c_[t, p]); al = tot(np.zeros((len(f), 1))) - tot(p[:, None]); same = np.eye(n, dtype=bool); near = (way[:, None] == way) & ~same & (way != 0); far = (way[:, None] == -way) & (way != 0); return [100 * both[m].sum() / al[m].sum() if al[m].sum() else np.nan for m in (same & (way != 0), near, far)]


def rows(kind, D, Z):
    """The new rows of one reading."""
    Y, p = parts(kind, D); f = found(p[p.whole & (p.length >= SHORT)], Z); row = {}
    for c, q in (("changes", f[f.change]), ("settled parts", f[~f.change])): row |= {f"{c}": len(q), f"{c}: found, %": 100 * q.found.mean(), f"{c}: found, luck": 100 * q.luck.mean(), f"{c}: true length": q.length.mean(), f"{c}: found length": q.got.mean(), f"{c}: middle miss": (q.got - q.length).abs().median()}
    row |= dict(zip(("same kind, same type, %", "other kind same way, same type, %", "opposite way, same type, %"), alike(f[f.change]))); a, b = S.borders_back(Y, Z); c, d = S.borders_back(Z, Y); row |= {"borders with changes: found, %": a, "borders with changes: found, luck": b, "borders with changes: true, %": c, "borders with changes: true, luck": d}
    E = [{"change": bool(c), "what": int(k), "stays": len(g), "true length": g.length.mean(), "found, %": 100 * g.found.mean(), "luck, %": 100 * g.luck.mean(), "found length": g.got.mean(), "most common type holds, %": 100 * g.type.value_counts(normalize=True).iloc[0]} for (c, k), g in f.groupby(["change", "what"])]; return row, E


# ================================================================ kept in how many splits
def votes(A, halves, K):
    """In how many splits is each type found in both halves? halves: (reading, reading) per split, of the same plays as A. -> loosely, strictly."""
    F = np.array([np.logical_and(*[np.array(L.again(A, h, K)) for h in two]) for two in halves]); return F.sum(0)


def card(a):
    """One cell, whole: the rows of step 1 (made here for the new plays, read for the old ones) and the new rows."""
    sample, key, R, old = a; kind, *_, K = key; D = L.data(kind, sample); row, W, t = (dict(old), [], []) if old else L.card((sample, key, R)); Z = [z.astype(int) for z in R["start", int(row["start read"]), 0]["read"]]; E = []
    if D["settled"] is not None: q, E = rows(kind, D, Z); row |= q; E = [dict(zip(CELL, key)) | e for e in E]
    H = [[[R["half", r, p]["read"][i].astype(int) for i in D["new"]] for p in (0, 1)] for r in sorted({r for w, r, _ in R if w == "half"})]; n = np.bincount(np.concatenate(Z), minlength=K); n = n / n.sum(); V = []
    if H:
        v = votes([Z[i] for i in D["new"]], H, K); V = [dict(zip(CELL, key)) | {"type": k + 1, "time": n[k], "splits": len(H), "loose": v[0][k], "strict": v[1][k]} for k in range(K)]
        for name, u in zip(("loose", "strict"), v):
            for c in range(1, len(H) + 1): row |= {f"{name}, {c}+ splits": int((u >= c).sum()), f"time, {name}, {c}+ splits, %": 100 * n[u >= c].sum()}
    return row, E, V


def jobs(sample, starts, splits):
    A = [(sample, "steady", w, u, d, K, *x) for w in L.INPUTS for u in L.RULES for d in L.DIALS for K in L.SIZES for x in [("start", r, 0) for r in range(starts)] + [("half", r, p) for r in range(splits) for p in (0, 1)]]; B = [(sample, "fresh none", "D", u, d, K, "start", r, 0) for u in L.RULES for d in L.DIALS for K in L.SIZES for r in range(min(starts, 3))]
    return sorted(A + B, key=lambda j: -(j[5] ** 1.5) * (.5 if j[6] == "half" else 1))


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); od, sample = where(); G, sec = {}, []
    with Pool(WORKERS) as pool:
        plays(od, sample, pool); say("plays made"); J = jobs(sample, *((1, 1) if sample else (L.STARTS, L.SPLITS)))
        for i, (key, v) in enumerate(pool.imap_unordered(L.job, J), 1):
            G.setdefault(key[:5], {})[key[5:]] = v; sec.append((*key, v["seconds"]))
            if i % (len(J) // 10) == 0: say(f"{i} of {len(J)} fits")
        pd.DataFrame(sec, columns=[*CELL, "what", "r", "part", "seconds"]).to_csv(od / "seconds.csv", index=False); (od / "work" / "fits.pkl").write_bytes(pickle.dumps(G)); say("fits saved"); score(od, sample, G, pool); say("tables saved")


def score(od, sample, G, pool):
    one = out_dir(load_config(), "reports", "state", "1_dial"); was = {tuple(r[c] for c in CELL): r for r in pd.read_csv(one / "scorecard.csv").to_dict("records")}; A = [(sample, k, R, None) for k, R in G.items()]; A += [(False, k, {w: {"read": v["read"]} for w, v in R.items()}, was[k]) for k, R in pickle.loads((one / "work" / "fits.pkl").read_bytes()).items() if not sample or k[1:] == ("D", "values", 1., 16)]
    out = sorted(pool.imap_unordered(card, A), key=lambda o: [(*OLD, *NEW_KINDS).index(o[0]["kind"]), L.INPUTS.index(o[0]["input"]), o[0]["types"], L.RULES.index(o[0]["rule"]), o[0]["dial"]])
    for j, f in enumerate(("scorecard", "each_part", "each_type")): pd.DataFrame([o[0] for o in out] if not j else [l for o in out for l in o[j]]).to_csv(od / f"{f}.csv", index=False)


# ================================================================ how long does a split take?
def timed(a):
    """One fit of a half with 64 types. real: as many frames as half of the real WR and DB plays: made-up plays repeated with a fresh small shift, only to time it. full: all 50 rounds, else worked out from 3 and 6 rounds."""
    import resource
    which, rule, dial, part, real, full = a; D = L.data("lengths"); X = [D["levels"]["as made"][which][i] for i in D["fit"]][part::2]; from . import state_ssm as A; rng = np.random.default_rng([part, 1])
    if real:
        k, X = 0, list(X); n = sum(map(len, X)); base = list(X)
        while n < real: x = base[k % len(base)]; X.append(x + S.SHIFT * rng.normal(size=x.shape)); n += len(x); k += 1
    def run(r): t = time.time(); A.fit(X, 64, False, (), part, r, dial, rule == L.RULES[1]); return time.time() - t
    if full: s = run(L.ROUNDS)
    else: u, v = run(3), run(6); s = u + (L.ROUNDS - 3) * (v - u) / 3
    return {"input": which, "rule": rule, "dial": dial, "half": part + 1, "size": "real" if real else "made-up", "all rounds run": full, "plays": len(X), "frames": sum(map(len, X)), "seconds": s, "memory, GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30}


def times():
    """Made-up size: every fit in full, L.WORKERS side by side. Real size: one split in full, the other fits from a few rounds, BIG side by side because of memory."""
    od, _ = where(); U, _ = S.real(); half = int(U.frames.sum() - 2 * S.EDGE * len(U)) // 2; C = [(w, u, d) for w in L.INPUTS for u in L.RULES for d in (0., 1.)]; main_ = ("D", L.RULES[1], 1.); O = []
    for real, workers, J in ((0, L.WORKERS, [(*c, p, 0, True) for c in C for p in (0, 1)]), (half, BIG, [(*main_, p, half, True) for p in (0, 1)] + [(*c, 0, half, False) for c in C if c != main_])):
        with Pool(workers, maxtasksperchild=1) as pool:
            for o in pool.imap_unordered(timed, J, chunksize=1): O.append(o | {"side by side": workers}); print({k: round(v, 1) if isinstance(v, float) else v for k, v in O[-1].items()}, flush=True)
    pd.DataFrame(O).to_csv(od / "times.csv", index=False)


if __name__ == "__main__":
    times() if "times" in sys.argv else main()
