"""The main numbers of part 4 once more, from the saved files and with separate code (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.together4_second   -> tables/second_calculation.csv"""
from . import speedtypes_run as R0  # noqa: F401

import numpy as np
import pandas as pd

from .common import load_config
from .together4_run import where

SLOW, FAST, TURN = {9, 11, 12, 14, 16, 18}, {1, 2, 3, 5, 10, 15, 17}, {10, 13, 15, 16, 17, 18}


def equal(d, v):
    """Average inside players, then positions."""
    return d.assign(v=v).groupby(["position", "player"]).v.mean().groupby("position").mean().mean()


def main():
    rep = load_config()["paths"]["out"] / "reports"; od, _ = where(); M = pd.read_parquet(od / "work/moments.parquet"); rd = lambda f: pd.read_csv(od / f"tables/{f}.csv").fillna({"shuffled": ""} if "overlap" in f else {}); O = []; o, c, b = rd("1_overlap"), rd("3_cuts"), rd("4_beats"); add = lambda s, w, a, z: O.append({"data": s, "what": w, "report": a, "second calculation": z, "difference": z - a})
    S = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet", columns=["side", "play_or_rep", "start_frame"]); A = pd.read_parquet(rep / "angle/v1_final/pieces.parquet", columns=["data", "id", "first_frame"]); S = S[S.start_frame > 0]; cut = {"speed": {(("games" if a == "game" else "combine"), i, (f + 2) // 4) for a, i, f in S.itertuples(index=False)}, "angle": {(a, i, (f + 2) // 4) for a, i, f in A[A.duplicated(["data", "id"])].itertuples(index=False)}}
    T = pd.read_parquet(rep / "layers/together/work/turns.parquet"); T = T[(T.slope > 101) & ~T.start & ~T.slow & ~T.cut_off & (T.position.astype(str) != "LB")]; seq = {k: v.type.tolist() for k, v in M.sort_values(["data", "id", "piece"]).groupby(["data", "id"])}
    for s in ("games", "combine"):
        d = M[(M.data == s) & M.done]; w = 1 / M[M.data == s].groupby("position").id.transform("size")
        w = w.loc[d.index]; tot = d.assign(w=w).groupby("type").w.sum(); p = tot / tot.sum()
        for l in ("path", "speed", "angle"):
            j = d.assign(w=w).groupby([l, "type"]).w.sum(); q = j / j.groupby(level=0).transform("sum"); pt = d.type.map(p).to_numpy(); pj = q.loc[list(zip(d[l], d.type))].to_numpy(); v = 100 * (1 - equal(d, -np.log(pj)) / equal(d, -np.log(pt))); add(s, f"{l} types: uncertainty about layer 4 gone, % (here also on the players it learned from, so a bit higher)", o[(o.data == s) & (o.moments == "main") & (o.guessed == "layer 4") & (o["from"] == f"{l} types") & (o.shuffled == "")]["uncertainty gone, %"].iloc[0], v)
        m = M[M.data == s].sort_values(["id", "piece"]); m = m.assign(prev=m.groupby("id").type.shift(), j=m.groupby("id").cumcount()); m = m[m.j > 0]; keys = list(zip(m.data, m.id, m.j)); ok = m.id.map(m.groupby("id").size()) >= 2
        for l in ("speed", "angle"):
            h = np.array([k in cut[l] for k in keys]); z = m.assign(h=h, ch=m.type != m.prev)[ok]; g = z.groupby(["position", "player", "h"]).ch.mean().unstack().dropna(); g = g.groupby("position").mean().mean(); add(s, f"{l} cuts: type changes more often, points", c[(c.data == s) & (c.cuts == "real") & (c.layer == l) & (c["borders later"] == 0)].difference.iloc[0], 100 * (g[True] - g[False]))
        n, r = [], T[T.data == s]
        for a in r.itertuples():
            t = seq.get((s, a.id), []); q = [i for i in range(len(t)) if len([f for f in range(4 * i, 4 * i + 4) if a.first_frame <= f < a.last_frame]) >= 2] or [i for i in [(a.first_frame + a.last_frame) // 2 // 4] if i < len(t)]; n.append(np.nan if not q else any(t[i] in TURN and any(u in SLOW for u in t[max(i - 2, 0):i + 1]) and any(u in FAST for u in t[i:i + 3]) for i in q))
        r = r.assign(n=pd.Series(n, index=r.index, dtype=float)).dropna(subset=["n"]); add(s, "fast turns with all three beats, %", b[(b.data == s) & b.what.str.contains("all three beats")].value.iloc[0], 100 * equal(r, r.n))
    O = pd.DataFrame(O); O.to_csv(od / "tables/second_calculation.csv", index=False); print(O.round(2).to_string())


if __name__ == "__main__":
    main()
