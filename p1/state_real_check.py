"""State models, the small test on real plays, worked out again with separate code (LOG.md 2027-01-01).

    .venv/bin/python -m p1.state_real_check     -> checks.csv next to the tables

Plain python, one play at a time, from the saved fits and the raw tables."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import state_real as R
from .common import load_config, out_dir
from .splits import load_splits
from .state_dial_check import runs


def w_again(a):
    job, old = a; _, v = R.job(job); return int(v["total"] != old["total"]) + sum(int((p != q).sum()) for p, q in zip(v["read"], old["read"]))


def main(od=None, again=True):
    od = od or R.where(); cfg = load_config(); C = []
    def note(n, bad, of, more=""): C.append({"check": n, "wrong": int(bad), "of": int(of), "note": more}); print(f"{'ok ' if not bad else 'BAD'} {n}: {bad:,} of {of:,} {more}", flush=True)
    D = R.data(); U = D["U"]; G = pickle.loads((od / "work" / "fits.pkl").read_bytes()); N = pd.read_csv(od / "numbers.csv").set_index("fit"); T = pd.read_csv(od / "each_type.csv"); who = U.player.unique(); sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(out_dir(cfg, "reports", "angle", "turns", "cutting") / "plays_to_mark.csv").play
    note("test players, or players in no split", (sp.reindex(who).fillna("test") == "test").sum(), len(who)); note("plays to mark among the game plays", U[U.data == "games"].play.isin(mark).sum(), len(mark)); note("40 WR, 40 DB, and nobody else", (U.groupby("position").player.nunique().to_dict() != {"DB": 40, "WR": 40}), 1); note("more than 20 game plays of a player", (U[U.data == "games"].groupby("player").size() > 20).sum(), len(who)); note("a play twice", U.duplicated(["data", "play"]).sum(), len(U))
    bad = n = 0
    for f, Q in G.items():
        Z = Q["start", int(N.loc[f, "start read"]), 0]["read"]
        for z, m in zip(Z, U.frames):
            n += 1; seen = [0] * (m - 4)
            for k, a, b in runs(z.tolist()):
                for i in range(a, b): seen[i] += 1
                bad += not 0 <= k < R.K
            bad += len(z) != m - 4 or any(c != 1 for c in seen)
    note("every frame is in exactly one stay", bad, n, "plays, both fits. The first and last 2 frames of a play aren't part of the model")
    H = R.halves(U); note("a player in both halves, or a half without 20 and 20", sum(U.assign(h=h).groupby("player").h.nunique().max() > 1 or sorted(U.assign(h=h).groupby(["h", "position"]).player.nunique()) != [20] * 4 for h in H), len(H)); E = R.events(U); main_ = defaultdict(list)
    for p, at in E[E.main][["play", "at"]].to_numpy(): main_[p].append(at)
    off, n, worst, games = [], 0, 0, (U.data == "games").tolist(); wr = (U.position == "WR").tolist()
    for f, Q in G.items():
        Z = [z.tolist() for z in Q["start", int(N.loc[f, "start read"]), 0]["read"]]; rn = [runs(z) for z in Z]; L = [b - a for r in rn for _, a, b in r]; al = sum(map(len, Z)); O = {"stays per play": len(L) / len(Z), "length, middle": np.median(L), "length, 90%": np.quantile(L, .9), "states used": len({k for r in rn for k, _, _ in r})}; near = nb = 0
        for i, r in enumerate(rn):
            for _, a, _ in r[1:]: nb += 1; near += any(abs(a - .5 - e) <= 2 for e in main_[i])
        O["main, any: borders"] = 100 * near / nb; short = sum(b - a for r in rn for (_, p, q), (_, a, b), (_, c, d) in zip(r, r[1:], r[2:]) if b - a <= 5 and b - a < q - p and b - a < d - c); O["short 5: time, %"] = 100 * short / al; halves = [[Q["half", s, p]["read"] for p in (0, 1)] for s in range(R.SPLITS)]; O["halves"] = np.mean([adjusted_rand_score(np.concatenate(a), np.concatenate(b)) for a, b in halves]); votes, strict = Counter(), Counter()
        for two in halves:
            ok = []
            for h in two:
                J, c, m = Counter(), Counter(), Counter()
                for z, y in zip(Z, h):
                    for u, v in zip(z, y.tolist()): J[u, v] += 1; c[u] += 1; m[v] += 1
                ok.append(({u for (u, v), q in J.items() if 2 * q >= c[u]}, {u for (u, v), q in J.items() if 2 * q >= c[u] + m[v] - q}))
            votes.update(ok[0][0] & ok[1][0]); strict.update(ok[0][1] & ok[1][1])
        for m in (3, 5): O[f"loose, {m} of 5"] = sum(v >= m for v in votes.values()); O[f"strict, {m} of 5"] = sum(v >= m for v in strict.values())
        for k, v in O.items(): n += 1; d = abs(v - N.loc[f, k]); worst = max(worst, d); off += [(f, k, v, N.loc[f, k])] if not d < 1e-8 else []
        for row in T[T.fit == f].to_dict("records"):          # every type from its frames
            q = [(i, j) for i, z in enumerate(Z) for j, v in enumerate(z) if v == row["type"] - 1]; g = [games[i] for i, _ in q]; x = np.array([D["see"][i][j] for i, j in q]).reshape(-1, 3); ng = sum(len(z) for z, e in zip(Z, games) if e); mine = {"time, %": 100 * len(q) / al, "game time, %": 100 * sum(g) / ng, "combine time, %": 100 * (len(q) - sum(g)) / (al - ng), "players": len({U.player[i] for i, _ in q}), "found again": votes[row["type"] - 1]}
            if q: mine |= {"WR, %": 100 * np.mean([wr[i] for i, _ in q]), "speed, yd/s": x[:, 0].mean(), "speed change, yd/s per s": x[:, 1].mean(), "turn, deg/s": x[:, 2].mean()}
            for k, v in mine.items(): n += 1; d = abs(v - row[k]); worst = max(worst, d); off += [(f, row["type"], k, v, row[k])] if not d < 1e-7 else []
    note("numbers of the fits and of every type, counted again frame by frame", len(off), n, f"largest difference {worst:.1e}"); [print("   ", o) for o in off[:10]]
    if not again: return C, note, G, N
    J = [((f, *w), G[f][w]) for f in G for w in (("start", 1, 0), ("half", 2, 1))]
    with Pool(4) as pool: note("fits made again are the same", sum(d > 0 for d in pool.map(w_again, J, chunksize=1)), len(J))
    pd.DataFrame(C).to_csv(od / "checks.csv", index=False); sys.exit(any(c["wrong"] for c in C))


if __name__ == "__main__":
    main()
