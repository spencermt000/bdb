"""State models, E0, worked out again with separate code (LOG.md, 2027-01-01).

    .venv/bin/python -m p1.state_made_check                  -> out/reports/state/0_made_up/checks.csv
    .venv/bin/python -m p1.state_made_check sample FOLDER    the same for a sample

Plain python, one play at a time, from the saved fits."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
from collections import Counter
from itertools import groupby
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import state_made as M, state_setup as S
from .common import load_config, out_dir
from .splits import load_splits


def plain(z): return [(k, len(list(g))) for k, g in groupby(z)]


def w_again(a):
    """The same fit a second time. -> differences in the score and in the states."""
    od, key, what, old = a; _, v = M.job((od, *key, *what)); return int((v["score"] != old["score"]).sum() + sum((p != q).sum() for p, q in zip(v["read"], old["read"])))


def w_best(a):
    """The most likely states of short plays by trying every possible order of states, for a duration model with its steps written out. -> plays where the package's reading is less likely than the best one."""
    m, X = a; t = m.transitions; r, p, Ps = t.rs, t.ps, t.Ps; K = len(r); pi = np.exp(m.init_state_distn.log_pi0); pi /= pi.sum(); bad = 0
    sub = [(k, i) for k in range(K) for i in range(r[k])]; n = len(sub); A = np.zeros((n, n))
    for u, (k, i) in enumerate(sub):
        for v, (q, j) in enumerate(sub): A[u, v] = (1 - p[k]) ** (j - i) * p[k] if k == q and j >= i else (1 - p[k]) ** (r[k] - i) * Ps[k, q] if k != q and j == 0 else 0
    lA = np.log(np.maximum(A, 1e-300))
    for x in X:
        L = m.observations.log_likelihoods(x, np.zeros((len(x), 0)), np.ones(x.shape, bool), None); l = np.array([[row[k] for k, _ in sub] for row in L]); s = np.log([pi[k] for k, _ in sub]) + l[0]; back = []
        for row in l[1:]: c = s[:, None] + lA; back.append(c.argmax(0)); s = c.max(0) + row
        z = [int(s.argmax())]
        for b in back[::-1]: z.append(int(b[z[-1]]))
        bad += [sub[i][0] for i in z[::-1]] != m.most_likely_states(x).tolist()
    return bad


def main():
    od, sample = M.where(); C = []; cfg = load_config()
    def note(n, bad, of, more=""): C.append({"check": n, "wrong": int(bad), "of": int(of), "note": more}); print(f"{'ok ' if not bad else 'BAD'} {n}: {bad:,} of {of:,} {more}", flush=True)
    G = pickle.loads((od / "work" / "fits.pkl").read_bytes()); D = {k: M.data(od, k) for k in M.KINDS}; T = pd.read_csv(od / "scorecard.csv"); E = pd.read_csv(od / "each_state.csv"); best = {(r["kind"], r["input"], r["model"] == "durations", r["states"]): r["start read"] for r in T.to_dict("records")}; rng = np.random.default_rng(1)
    # who the scaling, the lengths and the wander come from
    U, tr = S.real(); sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(out_dir(cfg, "reports", "angle", "turns", "cutting") / "plays_to_mark.csv").play; note("test players, or players in no split, among the real plays", (sp.reindex(U.player.unique()).fillna("test") == "test").sum(), U.player.nunique()); note("marked plays among the real plays", U[U.data == "games"].play.isin(mark).sum(), len(mark)); note("plays that aren't WR or DB", (~U.position.isin(["WR", "DB"])).sum(), len(U))
    # every frame in one stay, and stays read again
    bad = n = wrong = 0
    for key, R in G.items():
        Z = R["start", best[key], 0]["read"]; X = D[key[0]]["xy"]; bad += sum(len(z) != len(x) - 4 or z.min() < 0 or z.max() >= key[3] for z, (x, _) in zip(Z, X)); n += len(Z)
    note("plays where a frame is in no state, or a state doesn't exist", bad, n, "2 frames left over at each end"); n = 0
    for key in G:
        Z = G[key]["start", best[key], 0]["read"]; s = S.stays(Z); 
        for i in rng.choice(len(Z), min(200, len(Z)), replace=False): q = s[s.play == i]; wrong += list(zip(q.state, q.length)) != plain(Z[i].tolist()); n += 1
    note("plays whose stays come out different in plain python", wrong, n, f"{n // len(G)} plays of every fit")
    # numbers of the scorecard
    off = []
    for r in T.to_dict("records"):
        key = (r["kind"], r["input"], r["model"] == "durations", r["states"]); d = D[key[0]]; Z = G[key]["start", r["start read"], 0]["read"]; P = [plain(z.tolist()) for z in Z]; L = [b for p in P for _, b in p]; off += [abs(np.median(L) - r["length, middle"]), abs(len(L) / len(Z) - r["stays per play"]), abs(100 * sum(b for b in L if b >= 15) / sum(L) - r["time in 15 or more, %"]), abs(len({a for p in P for a, _ in p}) - r["states used"])]
        m = {k: np.concatenate([d["see"][i][Z[i] == k] for i in d["fit"]]) for k in range(key[3])}; al = np.concatenate([d["see"][i] for i in d["fit"]]).mean(0); m = {k: v.mean(0) if len(v) else al for k, v in m.items()}; e = np.concatenate([(d["see"][i] - np.array([m[k] for k in Z[i]])) ** 2 for i in d["new"]]).sum(0); b = np.concatenate([(d["see"][i] - al) ** 2 for i in d["new"]]).sum(0); off += list(np.abs(100 * (1 - e / b) - [r["rebuild speed change, %"], r["rebuild turn, %"]]))
        if key[0] != "none":
            to = {k: Counter() for k in range(key[3])}
            for i in d["fit"]:
                for a, t in zip(Z[i].tolist(), d["truth"][i].tolist()): to[a][t] += 1
            g = [(a, t) for i in d["new"] for a, t in zip(Z[i].tolist(), d["truth"][i].tolist())]; off.append(abs(100 * np.mean([bool(to[a]) and to[a][t] > 0 and t == min(k for k, v in to[a].items() if v == max(to[a].values())) for a, t in g]) - r["frames right, closest true state, %"]))
    note("scorecard numbers that differ (middle length, stays per play, 15 or more, states used, rebuild, frames right)", (np.array(off) > 1e-6).sum(), len(off), f"largest difference {max(off):.1e}")
    # a length of its own, one stay at a time
    off = []
    for r in E[E.average.notna() & (E.sd > 0)].sample(min(60, len(E)), random_state=0).to_dict("records"):
        key = (r["kind"], r["input"], r["model"] == "durations", r["states"]); Z = G[key]["start", best[key], 0]["read"]; done, cut = [], []
        for z in Z:
            p = plain(z.tolist())
            for j, (k, m) in enumerate(p):
                if j and k == r["state"]: (cut if j == len(p) - 1 else done).append(m)
        p = len(done) / (sum(done) + sum(cut)); a = sorted(done + cut, reverse=True); top = a[19]; go, w = 1., 0.
        for d in range(1, top + 1): go *= 1 - done.count(d) / sum(v >= d for v in a); w = max(w, abs(go - (1 - p) ** d))
        off += [abs(np.mean(done) - r["average"]), abs(100 * w - r["gap"]), abs(np.std(done) - r["sd"])]
    note("a length of its own: numbers that differ", (np.array(off) > 1e-6).sum(), len(off), "60 random states")
    # fits a second time, and the most likely states by hand
    keys = [k for k in G if k[3] in (8, 16)]; pick = [keys[i] for i in rng.choice(len(keys), 2 if sample else 10, replace=False)]; short = lambda k: [x[:25] for x in D[k[0]]["levels"]["as made"][k[1]][:20]]; long = [k for k in G if k[2] and k[3] == 8]
    with Pool(M.WORKERS) as pool:
        a = pool.map_async(w_again, [(od, k, ("start", best[k], 0), G[k]["start", best[k], 0]) for k in pick], chunksize=1); b = pool.map(w_best, [(G[k]["start", best[k], 0]["model"], short(k)) for k in long], chunksize=1); note("fits that come out different a second time with the same seed", sum(v > 0 for v in a.get()), len(pick)); note("short plays read differently with the steps of the length curve written out by hand", sum(b), 20 * len(long), "duration models, 8 states")
    # the made-up plays
    q = [(k, a["truth"]) for k, a in D.items() if k != "none"]; note("made-up plays without a true state", sum((t < 0).any() for _, v in q for t in v), sum(len(v) for _, v in q)); note("new plays that were also fitted", sum(len(np.intersect1d(d["fit"], d["new"])) for d in D.values()), sum(len(d["new"]) for d in D.values())); note("numbers that aren't finite in any input", sum((~np.isfinite(x)).sum() for d in D.values() for l in d["levels"].values() for v in l.values() for x in v), sum(x.size for d in D.values() for l in d["levels"].values() for v in l.values() for x in v))
    pd.DataFrame(C).to_csv(od / "checks.csv", index=False); assert not any(c["wrong"] for c in C), "a check failed"


if __name__ == "__main__":
    main()
