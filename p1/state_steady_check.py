"""Type lengths, step 1b, worked out again with separate code (LOG.md, 2027-01-02).

    .venv/bin/python -m p1.state_steady_check [sample FOLDER]     -> checks.csv next to the tables

Plain python, one play and one frame at a time, from the saved fits."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import state_dial as L, state_made as M, state_steady as Y
from .common import load_config, out_dir
from .state_dial_check import runs, w_again

BORDER = 2                                                  # frames: 0.2 s


def windows(kind, D):
    """True changes and settled parts of every play: (play, first frame, one past the last, is it a change, kind, way, whole), and the borders with changes as stays of their own."""
    O, B = [], []
    for i, z in enumerate(D["truth"]):
        z = z.tolist(); R = runs(z); b = []
        for q, (k, a, e) in enumerate(R):
            first, last = q == 0, q == len(R) - 1
            if kind in M.KINDS:
                c = a
                while c < e and not D["settled"][i][c]: c += 1
                if first or c - a < 3: c = a
                if c > a: u, v = float(M.SPEED[R[q - 1][0]]), float(M.SPEED[k]); O.append((i, a, c, True, (u, v), (v > u) - (v < u), not (last and c == e))); b.append(a)
                if c < e: O.append((i, c, e, False, k, 0, not first and not last)); b.append(c)
            else: O.append((i, a, e, k < 6, k, {0: 1, 1: 1, 2: -1, 3: -1, 4: 2, 5: -2}.get(k, 0), not first and not last)); b.append(a)
        B.append([x for x in b if x > 0])
    return O, B


def near(A, B):
    """Borders of A with a partner in B within 0.2 s: one to one, closest first, as everywhere in the project."""
    n = 0
    for a, b in zip(A, B):
        a, b = set(a), set(b)
        for d in range(BORDER + 1):
            for x in sorted(a):
                y = next((v for v in sorted({x - d, x + d}) if v in b), None)
                if y is not None: a.remove(x); b.remove(y); n += 1
    return 100 * n / max(sum(map(len, A)), 1)


def w_cell(a):
    sample, key, Z, H, mine = a; kind, *_, K = key; D = L.data(kind, sample); Z = [z.tolist() for z in Z]; O = {}; R = [runs(z) for z in Z]; O["stays per play"] = sum(map(len, R)) / len(R)
    if D["settled"] is not None:
        W, B = windows(kind, D); G = defaultdict(list); pairs = []
        for i, a_, e, c, k, way, whole in W:
            if not whole or e - a_ < 3: continue
            m = a_ + (e - a_) // 2; t, u, v = next(r for r in R[i] if r[1] <= m < r[2]); hit = any(2 * max(0, min(e, v2) - max(a_, u2)) >= max(e - a_, v2 - u2) for _, u2, v2 in R[i]); G[c].append((hit, e - a_, v - u))
            if c and way: pairs.append((i, k, way, t))
        for c, n in ((True, "changes"), (False, "settled parts")): g = np.array(G[c], float); O |= {n: len(g), f"{n}: found, %": 100 * g[:, 0].mean(), f"{n}: true length": g[:, 1].mean(), f"{n}: found length": g[:, 2].mean(), f"{n}: middle miss": np.median(np.abs(g[:, 2] - g[:, 1]))}
        al, same = Counter(), Counter(); C = Counter((i, k, w, t) for i, k, w, t in pairs); byplay = defaultdict(list); total = Counter()          # all pairs, minus those inside a play
        for (i, k, w, t), n in C.items(): byplay[i].append((k, w, t, n)); total[k, w, t] += n
        def add(items, sign):
            for k, w, t, n in items:
                for k2, w2, t2, n2 in items:
                    g = 0 if k == k2 else 1 if w == w2 else 2 if w == -w2 else None
                    if g is not None: al[g] += sign * n * n2; same[g] += sign * n * n2 * (t == t2)
        add([(*k, n) for k, n in total.items()], 1); [add(v, -1) for v in byplay.values()]
        for g, n in enumerate(("same kind, same type, %", "other kind same way, same type, %", "opposite way, same type, %")): O[n] = 100 * same[g] / al[g]
        F = [[u for _, u, _ in r[1:]] for r in R]; O["borders with changes: found, %"] = near(B, F); O["borders with changes: true, %"] = near(F, B)
    if H:
        time = Counter(u for z in Z for u in z); al = sum(time.values()); loose, strict = Counter(), Counter()
        for two in H:
            ok = []
            for h in two:
                J, n, m = Counter(), Counter(), Counter()
                for i in D["new"]:
                    for u, v in zip(Z[i], h[i].tolist()): J[u, v] += 1; n[u] += 1; m[v] += 1
                ok.append(({u for (u, v), c in J.items() if 2 * c >= n[u]}, {u for (u, v), c in J.items() if 2 * c >= n[u] + m[v] - c}))
            loose.update(ok[0][0] & ok[1][0]); strict.update(ok[0][1] & ok[1][1])
        for name, v in (("loose", loose), ("strict", strict)):
            for c in range(1, len(H) + 1): k = [u for u in v if v[u] >= c]; O[f"{name}, {c}+ splits"] = len(k); O[f"time, {name}, {c}+ splits, %"] = 100 * sum(time[u] for u in k) / al
    return key, {n: (O[n], mine[n]) for n in O}


def w_old(a):
    """A cell of step 1 through the changed code. -> numbers that differ from step 1's own table."""
    key, R, old = a; row = L.card((False, key, R))[0]; return sum(not (row[c] == old[c] or (isinstance(row[c], float) and (abs(row[c] - old[c]) < 1e-9 or row[c] != row[c] and old[c] != old[c]))) for c in row), len(row)


def main():
    od, sample = Y.where(); C = []
    def note(n, bad, of, more=""): C.append({"check": n, "wrong": int(bad), "of": int(of), "note": more}); print(f"{'ok ' if not bad else 'BAD'} {n}: {bad:,} of {of:,} {more}", flush=True)
    G = pickle.loads((od / "work" / "fits.pkl").read_bytes()); one = out_dir(load_config(), "reports", "state", "1_dial"); G1 = pickle.loads((one / "work" / "fits.pkl").read_bytes()); num = lambda f: {tuple(r[c] for c in L.CELL): r for r in pd.read_csv(f).to_dict("records")}; T, T1 = num(od / "scorecard.csv"), num(one / "scorecard.csv"); rng = np.random.default_rng(2); D = {k: L.data(k, sample) for k in Y.NEW_KINDS}
    n = bad = 0
    for i, z in enumerate(D["steady"]["truth"]):          # the measured speed change goes the way of the movement
        v = D["steady"]["raw"][i][:, 1]
        for k, a, e in runs(z.tolist())[1:-1]: n += k < 4; bad += k < 4 and np.sign(np.median(v[a:e])) != np.sign(Y.RATE[k])
    note("measured speed goes up or down as the movement says", bad > .02 * n, 1, f"{n - bad:,} of {n:,} stays, the rest are blurred short ones"); z = np.concatenate(D["steady"]["truth"]); note("every movement has at least 5% of the time", (np.bincount(z, minlength=8) < .05 * len(z)).sum(), 8)
    note("no new play was fitted", sum(not set(D[k]["fit"]).isdisjoint(D[k]["new"]) for k in D), 2); note("every frame has one type and every score is a number", sum(not np.isfinite(v["score"]).all() or any(len(a) != len(b) or a.min() < 0 or a.max() >= k[4] for a, b in zip(v["read"], D[k[0]]["truth"])) for k, R in G.items() for v in R.values()), sum(map(len, G.values())), "fits")
    note("the start that is read has the best score", sum(T[k]["start read"] != max((w for w in R if w[0] == "start"), key=lambda w: R[w]["total"])[1] for k, R in G.items()), len(G)); x, y = L.data("none"), D["fresh none"]; note("fresh no-states plays are not the old ones", sum(np.allclose(a[0][:20], b[0][:20]) for a, b in zip(x["xy"], y["xy"])), len(y["xy"]))
    with Pool(Y.WORKERS) as pool:
        J = [(k, w) for k, R in G.items() for w in R]; J = [J[i] for i in rng.choice(len(J), 10, replace=False)]; note("fits made again are the same", sum(d > 0 for d in pool.map(w_again, [((sample, *k, *w), G[k][w]) for k, w in J], chunksize=1)), 10)
        q = [list(G1)[i] for i in rng.choice(len(G1), 24, replace=False)]; r = pool.map(w_old, [(k, G1[k], T1[k]) for k in q], chunksize=1); note("step 1 cells through the changed code give step 1's numbers", sum(a for a, _ in r), sum(b for _, b in r), "numbers, 24 cells"); A = []
        for k in T:
            R = (G if k in G else G1)[k]; A.append((sample if k in G else False, k, R["start", int(T[k]["start read"]), 0]["read"], [[R["half", s, p]["read"] for p in (0, 1)] for s in sorted({s for w, s, _ in R if w == "half"})], T[k]))
        bad, n, worst = [], 0, 0
        for k, V in pool.imap_unordered(w_cell, A):
            for name, (a, b) in V.items(): n += 1; d = abs(a - b); worst = max(worst, d); bad += [(k, name, a, b)] if not d < 1e-8 else []
        note("changes, lengths, borders, pairs and splits, counted again frame by frame", len(bad), n, f"numbers, largest difference {worst:.1e}"); [print("   ", o) for o in bad[:12]]
    if not sample:
        n = bad = 0
        for k, r in T.items():
            if k in T1: n += 2; bad += (r["loose, 3+ splits"] != T1[k]["kept, other half"]) + (r["strict, 3+ splits"] != T1[k]["kept, other half, strict"])
        note("found in 3 or more of 5 splits is step 1's 'most splits'", bad, n)
    pd.DataFrame(C).to_csv(od / "checks.csv", index=False); sys.exit(any(c["wrong"] for c in C))


if __name__ == "__main__":
    main()
