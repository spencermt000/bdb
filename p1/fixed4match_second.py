"""Rows 1 and 2 of combine to games once more, from the saved v1.0 file and with plain, separate code (LOG.md, 2026-12-23). Scaled features come from the tested pieces.

    .venv/bin/python -m p1.fixed4match_second   -> tables/second_calculation.csv"""
from . import speedtypes_run as R0  # noqa: F401

import pickle
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .fixed4match_run import FEATURES

OD = lambda: out_dir(load_config(), "reports", "layers", "fixed4_combine_to_games")


def rest(cells, cell, me):
    """Rows and players in a cell without me."""
    z = cells.get(cell, {}); return [v for p, v in z.items() if p != me]


def residuals(rows, levels):
    """rows: (player, value vector, [cell names]). levels: least number of others. Values minus the plain average of the others."""
    cells = [defaultdict(dict) for _ in levels]
    for p, v, c in rows:
        for l, k in enumerate(c): s = cells[l][k].setdefault(p, [0., 0]); s[0] = s[0] + v; s[1] += 1
    memo, out = {}, []
    for p, v, c in rows:
        q = (p, tuple(c))
        if q not in memo:
            memo[q] = None
            for l, k in enumerate(c):
                o = rest(cells[l], k, p)
                if len(o) >= levels[l]: memo[q] = sum(a for a, _ in o) / sum(b for _, b in o); break
        out.append(None if memo[q] is None else v - memo[q])
    return out


def w_go(a):
    T, players, row = a; T = T[~T.jump]; res = {}
    for side in ("games", "combine"):
        t = T[T.data == side]; rows = []
        if side == "combine": k = t.groupby("drill").player.nunique(); t = t[t.drill.isin(k.index[k > 1])]
        if row == 2: t = t[t.type > 0]
        for z in t.itertuples():
            v = np.eye(19)[z.type] if row == 1 else np.array([getattr(z, f) for f in FEATURES]); y = () if row == 1 else (z.type,); m, late = min(z.first // 4, 15), z.first + 4 > z.throw; rows.append((z.player, v, [(*y, m, late, z.route), (*y, m, late), (*y, "x", late), (*y, "all")] if side == "games" else [(*y, z.drill, z.year), (*y, z.drill)]))
        r = residuals(rows, (8, 8, 8, 1) if side == "games" else (8, 1 if row == 1 else 3)); res[side] = [(p, z.drill, z.play, z.type, v) for (p, _, _), z, v in zip(rows, t.itertuples(), r) if v is not None and p in set(players)]
    K = 19 if row == 1 else 7; types = [0] if row == 1 else range(1, 19); least = 1 if row == 1 else 10; key = lambda q: 0 if row == 1 else q[3]
    g, plays, com = defaultdict(list), defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)); drills = defaultdict(set)
    for q in res["games"]: g[q[0], key(q)].append(q[4]); plays[q[0], key(q)][q[2]].append(q[4])
    for q in res["combine"]: com[q[0], key(q)][q[1]].append(q[4])
    for q in T[(T.data == "combine") & T.drill.isin({q[1] for q in res["combine"]}) & T.player.isin(players)][["player", "drill"]].drop_duplicates().itertuples(): drills[q.player].add(q.drill)
    def cm(p, y, ds):
        z = [com[p, y][d] for d in ds if d in com[p, y]]
        if row == 1: return np.mean([np.mean(v, 0) for v in z], 0) if z else None
        z = [v for w in z for v in w]; return np.mean(z, 0) if len(z) >= least else None
    G = {(p, y): np.mean(g[p, y], 0) for p in players for y in types if len(g[p, y]) >= least}; far, tot = defaultdict(float), defaultdict(float); info = {}
    for y in types:
        own = [p for p in players if (p, y) in G]; C = [c for p in players if (c := cm(p, y, drills[p])) is not None]
        if len(own) < 3 or len(C) < 3: continue
        M = np.array([G[p, y] for p in own]); luck = []
        for p, mean in zip(own, M):
            v = [np.array(z) for z in plays[p, y].values()]; n = sum(map(len, v))
            if len(v) > 1: luck.append(len(v) / (len(v) - 1) * sum((z - mean).sum(0) ** 2 for z in v) / n ** 2)
        sg, sc = M.std(0, ddof=1), np.std(C, 0, ddof=1); info[y] = (sg, sc, np.clip(1 - np.mean(luck, 0) / np.where(sg > 0, sg, 1) ** 2, 0, 1) * (sg > 1e-9) * (sc > 1e-9))
    win, n = 0., 0
    for i in players:
        for j in players:
            ds = drills[i] & drills[j]
            if i == j or len(ds) < 3: continue
            d = [0., 0.]; W = 0.
            for y, (sg, sc, w) in info.items():
                c = cm(i, y, ds)
                if c is None or (i, y) not in G or (j, y) not in G: continue
                u = w > 0; c = c[u] / sc[u]; W += w[u].sum(); d[0] += (w[u] * (c - G[i, y][u] / sg[u]) ** 2).sum(); d[1] += (w[u] * (c - G[j, y][u] / sg[u]) ** 2).sum()
            if W: win += (d[0] < d[1]) + .5 * (d[0] == d[1]); n += 1
    return 100 * win / n


def main():
    od = OD(); P = pickle.load(open(od / "work/pieces.pkl", "rb"))["clean"]; who = pickle.load(open(od / "work/scores.pkl", "rb"))["who"]; R = pd.read_csv(od / "tables/by_position.csv"); jobs = [(P[P.position == p], v.tolist(), r) for p, v in who.items() for r in (1, 2)]
    with Pool(10) as pool: S = pool.map(w_go, jobs, chunksize=1)
    O = pd.DataFrame([{"position": p, "row": r, "report": R[(R.position == p) & R.row.str.startswith(f"{r}.")]["score, %"].iloc[0], "second calculation": s} for (p, r), s in zip([(p, r) for p in who for r in (1, 2)], S)]); O["difference"] = O["second calculation"] - O.report; O.to_csv(od / "tables/second_calculation.csv", index=False); print(O.round(3).to_string())


if __name__ == "__main__":
    main()
