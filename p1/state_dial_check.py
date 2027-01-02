"""Type lengths, step 1, worked out again with separate code (LOG.md, 2027-01-01).

    .venv/bin/python -m p1.state_dial_check                  -> out/reports/state/1_dial/checks.csv
    .venv/bin/python -m p1.state_dial_check sample FOLDER    the same for a sample

Plain python, one play and one frame at a time, from the saved fits."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
import sys
from collections import Counter, defaultdict
from itertools import groupby
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import state_dial as L, state_made as M


def runs(z):
    """-> (state, first frame, one past the last frame) of every stay."""
    O, at = [], 0
    for k, g in groupby(z): n = len(list(g)); O.append((int(k), at, at + n)); at += n
    return O


def w_again(a):
    """The same fit a second time. -> differences in score and reading."""
    job, old = a; _, v = L.job(job); return int((v["score"] != old["score"]).sum() + sum((p != q).sum() for p, q in zip(v["read"], old["read"])))


def w_rises(a):
    """The score of a fit round by round on 200 plays, with the dial's part and the fit from the same round (the package's own record mixes two rounds). Rounds in which the package moves an empty motion rule to a random place are left out. -> largest fall, as a share of the score."""
    from . import state_ssm as A
    sample, kind, which, rule, dial, K = a; D = L.data(kind, sample); X = [D["levels"]["as made"][which][i] for i in D["fit"][:200]]; np.random.seed(0); m = A.make(K, X[0].shape[1], False, stay=dial * sum(map(len, X)), motion=rule == L.RULES[1]); A.start(m, X, (), 0); m.observations.watch(X); p, moved = [], []; I = [np.zeros((len(x), 0)) for x in X]; Q = [np.ones(x.shape, bool) for x in X]; no = [None] * len(X)
    for _ in range(20):
        E = [m.expected_states(x, i, None, None) for x, i in zip(X, I)]; p.append(sum(e[2] for e in E) + m.log_prior()); moved.append(rule == L.RULES[1] and bool((sum(e[0].sum(0) for e in E) < 1).any()))
        for part in (m.init_state_distn, m.transitions, m.observations): part.m_step(E, X, I, Q, no)
    return max(0, *(-np.diff(p))[~np.array(moved[:-1])]) / abs(p[-1])


def w_cell(a):
    """One cell, every number that has its own new code. -> {name: value}"""
    sample, key, B, H, mine = a; kind, which, rule, dial, K = key; D = L.data(kind, sample); use = sorted([*D["fit"], *D["new"]]); new = set(D["new"].tolist()); read = {i: B["read"][i].tolist() for i in use}; O = {}
    R = {i: runs(read[i]) for i in use}; O["stays per play"] = sum(map(len, R.values())) / len(use)
    if kind != "none":
        whole, settled, found, miss, held, time, both, nearby = [], [], [], [], [], [], defaultdict(Counter), []
        for i in use:
            z, t = read[i], D["truth"][i].tolist(); n = len(t) + 4; s = M.by_states(np.random.default_rng([M.SEED, 2, M.KINDS.index(kind), i]), n, kind == "coin")[0]; ok = [abs(s[j + 2] - s[j + 1]) < 1e-9 for j in range(len(t))]; true = runs(t); parts = [[j for j in range(a, b) if ok[j]] for _, a, b in true]
            for (_, a, b), p in list(zip(true, parts))[1:-1]:
                if p: m = p[len(p) // 2]; f = next(d - c for _, c, d in R[i] if c <= m < d); whole.append(b - a); settled.append(len(p)); found.append(f); miss.append(abs(f - (b - a)))
            for _, c, d in R[i]: h = sum(1 for p in parts if p and sum(c <= j < d for j in p) >= len(p) / 2) >= 2; held.append(h); time += [h] * (d - c)
            if i not in new:
                for u, v in zip(z, t): both[u][v] += 1
        to = {u: max(sorted(c), key=c.get) for u, c in both.items()}; good = {True: [0, 0], False: [0, 0]}
        for i in new:
            t = D["truth"][i].tolist(); edge = [a for _, a, _ in runs(t)[1:]]
            for j, (u, v) in enumerate(zip(read[i], t)): c = any(abs(j - (e - .5)) < 3 for e in edge); good[c][0] += to.get(u) == v; good[c][1] += 1
        O |= {"whole": np.mean(whole), "settled": np.mean(settled), "found": np.mean(found), "middle miss, whole": np.median(miss), "too long, %": 100 * np.mean(held), "time in too long, %": 100 * np.mean(time), "right near borders, %": 100 * good[True][0] / good[True][1], "right away from borders, %": 100 * good[False][0] / good[False][1]}
    time, plays = Counter(), defaultdict(set)
    for i in use:
        for u in read[i]: time[u] += 1; plays[u].add(i)
    al = sum(time.values()); keep = {"1% of the time": {k for k in time if time[k] >= .01 * al}, "10 plays": {k for k in time if len(plays[k]) >= 10}}; votes = {"other half": Counter(), "other half, strict": Counter()}
    for two in H:
        got = {c: [] for c in votes}
        for h in two:
            J, n, m = defaultdict(Counter), Counter(), Counter()
            for i in new:
                for u, v in zip(read[i], h[i].tolist()): J[u][v] += 1; n[u] += 1; m[v] += 1
            got["other half"].append({u for u in J if max(J[u].values()) >= n[u] / 2}); got["other half, strict"].append({u for u in J if any(c >= (n[u] + m[v] - c) / 2 for v, c in J[u].items())})
        for c in votes: votes[c].update(got[c][0] & got[c][1])
    for c in votes: keep[c] = {k for k, v in votes[c].items() if v > len(H) / 2}
    for c, k in keep.items(): O[f"kept, {c}"] = len(k); O[f"time in kept, {c}, %"] = 100 * sum(time[u] for u in k) / al
    return key, {n: (O[n], mine[n]) for n in O}


def main():
    od, sample = L.where(); C = []
    def note(n, bad, of, more=""): C.append({"check": n, "wrong": int(bad), "of": int(of), "note": more}); print(f"{'ok ' if not bad else 'BAD'} {n}: {bad:,} of {of:,} {more}", flush=True)
    G = pickle.loads((od / "work" / "fits.pkl").read_bytes()); T = pd.read_csv(od / "scorecard.csv"); rows = {tuple(r[c] for c in L.CELL): r for r in T.to_dict("records")}; rng = np.random.default_rng(1); D = {k: L.data(k, sample) for k in M.KINDS}
    bad = sum(not (M.settled(k, i, len(z) + 4)[1] == z).all() for k in M.KINDS[:2] for i, z in enumerate(D[k]["truth"])); note("plays made again have the saved true states", bad, 2 * len(D["lengths"]["truth"]))
    bad = n = 0
    for k in M.KINDS[:2]:
        for i in range(0, 1000, 5):
            s = D[k]["levels"]["as made"]["D"][i][:, 1]; ok = D[k]["settled"][i]; n += 1; bad += ok.sum() > 5 and (~ok).sum() > 5 and not np.abs(s[ok]).mean() < np.abs(s[~ok]).mean()
    note("speed changes less in settled frames", bad, n, "measured after the noise, 200 plays a kind"); bad = n = 0
    for key, R in G.items():
        for w, v in R.items(): n += 1; bad += not np.isfinite(v["path"]).all() or not np.isfinite(v["score"]).all() or any(len(z) != len(t) or z.min() < 0 or z.max() >= key[4] for z, t in zip(v["read"], D[key[0]]["truth"]))
    note("every frame has one type and every score is a number", bad, n, "fits"); bad = sum(not set(D[k]["fit"]).isdisjoint(D[k]["new"]) for k in M.KINDS); note("no new play was fitted", bad, 3)
    bad = n = 0
    for key, R in G.items():
        st = {w[1]: v["total"] for w, v in R.items() if w[0] == "start"}; n += 1; bad += rows[key]["start read"] != max(st, key=st.get)
    note("the start that is read has the best score", bad, n); falls = [max(0, -np.diff(v["path"][1:]).min()) for k, R in G.items() if k[2] == "values" and not k[3] for v in R.values()]; note("no fit gets worse from round to round, values with the dial off", sum(f > 1e-3 for f in falls), len(falls), f"largest fall {max(falls):.1e}")
    if not sample:          # E0's own fits
        E = pickle.loads((L.made() / "work" / "fits.pkl").read_bytes()); bad = n = 0
        for key, R in G.items():
            kind, w, rule, dial, K = key
            if rule != "values" or dial: continue
            for q, v in R.items():
                old = E[kind, w, False, K].get(q)
                if old is not None: n += 1; bad += (v["score"] != old["score"]).any() or any((a != b).any() for a, b in zip(v["read"], old["read"]))
        note("values with the dial off are the fits of E0", bad, n, "fits, same seeds"); del E
    with Pool(L.WORKERS) as pool:
        falls = pool.map(w_rises, [(sample, k, w, u, d, K) for k in ("lengths", "none") for w in L.INPUTS for u in L.RULES for d in (0., 1., 100.) for K in L.SIZES], chunksize=1); note("no fit gets worse, every kind of model", sum(f > 1e-5 for f in falls), len(falls), f"new fits on 200 plays, rounds that move an empty type left out, largest fall {max(falls):.1e} of the score")
        pickd = [list(G)[i] for i in rng.choice(len(G), min(10, len(G)), replace=False)]; J = []
        for key in pickd: q = [*G[key]][rng.integers(len(G[key]))]; J.append(((sample, *key, *q), G[key][q]))
        note("fits made again are the same", sum(d > 0 for d in pool.map(w_again, J, chunksize=1)), len(J)); A = []
        for key, R in G.items(): A.append((sample, key, {"read": R["start", rows[key]["start read"], 0]["read"]}, [[R["half", r, p]["read"] for p in (0, 1)] for r in sorted({r for w, r, _ in R if w == "half"})], rows[key]))
        off, n, worst = [], 0, 0
        for key, V in pool.imap_unordered(w_cell, A):
            for name, (a, b) in V.items(): n += 1; d = abs(a - b); worst = max(worst, d); off += [(key, name, a, b)] if not d < 1e-9 else []
        note("lengths, borders and keeping rules, counted again frame by frame", len(off), n, f"numbers, largest difference {worst:.1e}"); [print("   ", o) for o in off[:10]]
    pd.DataFrame(C).to_csv(od / "checks.csv", index=False); sys.exit(any(c["wrong"] for c in C))


if __name__ == "__main__":
    main()
