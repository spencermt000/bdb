"""Layer 4, combine to games: tables from the saved scores (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.fixed4match_tables"""
from . import speedtypes_run as R0  # noqa: F401

import pickle
import warnings

import numpy as np
import pandas as pd

from . import fixed4match as G
from .common import load_config, out_dir
from .fixed4match_run import BLOCKS, DRAWS, INSIDE, R1, R2, R3, R5, R7, R7B, R8, VARIANTS
from .together_run import allowed
from .turning_run import SIX


def main():
    warnings.filterwarnings("ignore", message="Mean of empty slice|All-NaN slice")   # type 18 in row 2: no pair has 10 pieces
    od = out_dir(load_config(), "reports", "layers", "fixed4_combine_to_games"); Z = pickle.load(open(od / "work/scores.pkl", "rb")); out, who = Z["out"], Z["who"]; old = pickle.load(open(od / "work/earlier.pkl", "rb")); W = {p: G.redraws(len(who[p]), DRAWS, 8) for p in SIX}; save = lambda t, n: pd.DataFrame(t).to_csv(od / f"tables/{n}.csv", index=False, float_format="%.4f")
    assert all((old[p][0] == who[p]).all() for p in SIX)
    def by(get, pos=SIX):
        """get(p) -> list of score() results. -> draws x positions, the average over the list."""
        return np.stack([np.mean([G.pairwise(m, k, W[p]) for m, k in get(p)], 0) if any(k.any() for _, k in get(p)) else np.full(DRAWS + 1, np.nan) for p in pos], 1)
    al = lambda x: np.nanmean(x, 1); rg = lambda x, a=.025: (np.nanquantile(x[1:], a), np.nanquantile(x[1:], 1 - a)); row = lambda x: {"score, %": x[0], "low": rg(x)[0], "high": rg(x)[1]}
    X, SW, O, C = {}, {}, [], []
    def top(get):
        """Closest match: share of players and luck, positions equal, with the redraws."""
        a, b = [], []
        for p in SIX: t = [G.closest(m, k) for m, k in get(p)]; h, l = (np.array([np.mean(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in np.array([z[j] for z in t]).T]) for j in (0, 1)); q = np.isfinite(h); w = W[p][:, q]; a.append(100 * (w @ h[q]) / w.sum(1)); b.append(100 * np.mean(l[q]))
        return np.mean(a, 0), np.mean(b)
    for r in (*BLOCKS, R8):
        g1 = (lambda p, r=r: [(out["main", p]["across"][r][0], out["main", p]["across"][r][2])]) if r != R8 else (lambda p: [(old[p][1], old[p][3])]); g2 = (lambda p, r=r: [(out["main", p]["across"][r][1], out["main", p]["across"][r][3])]) if r != R8 else (lambda p: [(old[p][2], old[p][3])]); X[r] = by(g1); SW[r] = al(by(g2)); t, luck = top(g1); x = al(X[r]); O.append({"row": r, **row(x), "97.5% low": rg(x, .0125)[0], "97.5% high": rg(x, .0125)[1], "right pairing beats swapped, %": SW[r][0], "swapped low": rg(SW[r])[0], "swapped high": rg(SW[r])[1], "closest at his position, %": t[0], "closest low": rg(t)[0], "closest high": rg(t)[1], "closest by luck, %": luck}); C += [{"row": r, "position": p, "players": len(who[p]), **row(X[r][:, i])} for i, p in enumerate(SIX)]
    save(O, "scores"); save(C, "by_position"); D = [(R1, R5), (R2, R5), (R3, R5), (R7, R2), (R7B, R5), (R1, R8), (R2, R8)]; save([{"first": a, "minus": b, "difference": (z := al(X[a]) - al(X[b]))[0], "low": rg(z)[0], "high": rg(z)[1]} for a, b in D], "differences")
    sh = []
    for r in (R1, R2, R3): z, s = np.load(od / f"work/shuffled_{r[0]}.npy"), al(X[r])[0]; sh.append({"row": r, "score, %": s, "average of 300 shuffles": z.mean(), "95% of shuffles, low": np.quantile(z, .025), "high": np.quantile(z, .975), "shuffles at least as high, %": 100 * (z >= s).mean()})
    save(sh, "shuffled"); H = []
    for k in ("games", "combine"):
        for r in INSIDE: get = lambda p: [(m[0], m[2]) for m in out["main", p][k][r]]; x = by(get); t, luck = top(get); H.append({"inside": k, "row": r, **row(al(x)), "closest at his position, %": t[0], "closest by luck, %": luck, **{p: x[0, i] for i, p in enumerate(SIX)}})
    save(H, "inside"); H = []
    for k in out["main", "WR"]["few"]:
        for r in (R1, R2, R3, R5, INSIDE[-1]): get = lambda p: [(m[0], m[2]) for m in out["main", p]["few"][k][r]]; H.append({"inside, at least 3 pieces of a type": k, "row": r, **row(al(by(get)))})
    save(H, "inside_few"); print("types per pair in the combine halves, at least 3:", {p: round(float(out["main", p]["types_with_3"]), 1) for p in SIX}); V = []
    for v in VARIANTS:
        for r in (R1, R2, R3, R5): V.append({"check": v, "row": r, **row(al(by(lambda p: [(out[v, p]["across"][r][0], out[v, p]["across"][r][2])])))})
    for k in ("same year group", "2023-24 only", "2025 only"):
        for r in (R1, R2, R3, R5): get = lambda p: [(out["main", p]["years"][k][r][0], out["main", p]["years"][k][r][2])]; V.append({"check": k, "row": r, **row(al(by(get)))})
    save(V, "checks"); save([{"position": p, "players": len(who[p]), "2023-24": int((Z["year"].loc[who[p]] == 1).sum()), "2025": int((Z["year"].loc[who[p]] == 2).sum()), "pairs": o["pairs"][0], "types per pair in row 2": np.mean(o["how_numbers"]), "drills per player": o["has"].sum(1).mean(), "game pieces per player": o["pieces"][0] / len(who[p]), "combine pieces per player": o["pieces"][1] / len(who[p]), "row 1: combine pieces compared with all years, %": 100 * o["levels"]["combine", "use"][2], "row 2: the same": 100 * o["levels"]["combine", "how"][2], "row 2: left out, too few others": 100 * o["levels"]["combine", "how"][0], "inside the combine: pairs": o["combine_pairs"][0], "with a type in row 2": o["combine_pairs"][1], "types per pair": o["combine_pairs"][2]} for p in SIX for o in [out["main", p]]], "players")
    P = []
    for r in (R1, R2):
        for q in out["main", "WR"]["parts", r]:
            a, b = (al(by(lambda p: [(out["main", p]["parts", r][q][j][0], out["main", p]["parts", r][q][j][2])])) for j in (0, 1)); d = al(X[r]) - b; P.append({"row": r, "part": q, "alone, %": a[0], "low": rg(a)[0], "high": rg(a)[1], "lost without it, points": d[0], "lost low": rg(d)[0], "lost high": rg(d)[1]})
    save(P, "parts"); T = []
    for r in (R1, R2, R3):
        rng = np.random.default_rng(12); z = []
        for _ in range(20):
            s = {p: rng.permutation(len(who[p])) < len(who[p]) // 2 for p in SIX}; z.append([np.nanmean([G.pairwise(out["main", p]["across"][r][0], out["main", p]["across"][r][2] & np.outer(m, m), np.ones((1, len(m))))[0] for p in SIX for m in [s[p] if h else ~s[p]]]) for h in (0, 1)])
        z = np.array(z); T.append({"row": r, "average of the halves": z.mean(), "lowest half": z.min(), "highest half": z.max(), "both halves above 50, of 20": int((z > 50).all(1).sum())})
    save(T, "random_halves"); S = [{"block": b, "average steadiness in games": np.mean([np.mean(out["main", p]["weights", r]) for p in SIX])} for b, r in (("1. how often", R1), ("2. how", R2), ("5. baseline", R5), ("6. features", "6. the 6 features, no types"))]; save(S, "steadiness")
    r_ = allowed(load_config())[1].groupby("nfl_id").nfl_position.first(); L = []
    for p in ("DL", "OL"):
        q = r_.reindex(who[p]).to_numpy(str); same = q[:, None] == q[None]
        for r in (R1, R2, R3, R5):
            m, k = out["main", p]["across"][r][0], out["main", p]["across"][r][2]
            for what, z in (("all pairs", k), ("same listed position", k & same), ("different listed position", k & ~same)): L.append({"position": p, "row": r, "compared": what, "pairs": int(z.sum() // 2), **row(G.pairwise(m, z, W[p]))})
    save(L, "listed_position"); print(pd.DataFrame(L).round(1).to_string(index=False))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for n in ("scores", "differences", "shuffled", "inside", "inside_few", "by_position", "checks", "random_halves", "players", "steadiness"): print(n); print(pd.read_csv(od / f"tables/{n}.csv").round(1).to_string(index=False))
    q = pd.read_csv(od / "tables/parts.csv"); print(q.sort_values("alone, %").round(1).to_string(index=False))


if __name__ == "__main__":
    main()
