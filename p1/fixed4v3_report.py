"""Layer 4, round 3: report.md from the saved tables (LOG.md, 2026-12-23). The words are in fixed4v3_words.md, with {names} where a table goes.

    .venv/bin/python -m p1.fixed4v3_report           (tables = only print the tables)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .fixed4 import LIMITS, SPEEDS
from .fixed4_report import md
from .fixed4_run import tag
from .fixed4v3_run import where

n0 = lambda v, d=0: "-" if pd.isna(v) else f"{v:,.{d}f}"
nice = lambda s: s.replace("_", " ")


def tables(od):
    ck = od / "checks"; S = pd.read_csv(ck / "sets.csv").set_index("set"); K = pd.read_csv(ck / "keeps_its_type.csv"); Y = pd.read_csv(ck / "years.csv").set_index("set"); D = pd.read_csv(ck / "direction_and_shape.csv").set_index("set"); W = pd.read_csv(ck / "years_by_feature.csv"); out = {}; sets = [tag(v, l) for l in LIMITS for v in ("E", "C", "C like E")]
    def keep(sets, c, a, speed="all"): t = K[(K.change == c) & (K.amount == a) & (K["average speed"] == speed)].set_index("set").loc[sets]; return [f"{x.same:.0f} / {x.close:.0f} ({x.same_luck:.0f} / {x.close_luck:.0f})" for x in t.itertuples()]
    r = lambda h, c, d=0, T=S: [h, *(n0(v, d) for v in T.loc[sets, c])]; two = lambda h, a, b, d=1: [h, *(f"{n0(x, d)} ({n0(y, d)})" for x, y in zip(D.loc[sets, a], D.loc[sets, b]))]
    out["main"] = md(pd.DataFrame([r("Types", "types"), r("Types that hold 90% of pieces", "hold 90%"), r("Largest type, % of pieces", "largest, %", 1), r("Tiny types (under 10 players)", "tiny"), two("**Clear speed changes going the rarer way in their type, % (no types)**", "rarer direction, %", "types ignored, %"), two("**Pieces in types that mix shapes, % (chance)**", "line 0.1: in mixing types, %", "line 0.1: mixing by chance, %", 0), two("Pieces with the rarer shape in their type, % (chance)", "line 0.1: rarer shape, %", "line 0.1: rarer by chance, %"), r("Within the limit, %", "within limit, %", 1), r("Pieces with 2 to 4 slow frames within the limit, %", "within limit, slow, %"), r("Almost as close to a second type (1.1x), %", "second within 1.1x, %"), r("Same, 1.25x, %", "second within 1.25x, %"), r("Other half of the players within the limit, %", "other half within limit, %", 1), r("Two halves agree (ARI)", "halves ARI", 2), r("Same pieces, another random seed (ARI)", "seed ARI", 2), *(r(f"Types made again {k} frame{'s' * (k > 1)} later (ARI)", f"start +{k} ARI", 2) for k in (1, 2, 3)), *([f"{m}x noise: same / same or close, % (luck)" if m == .5 else "1x noise", *keep(sets, "noise", m)] for m in (.5, 1)), *([f"Piece moved {k} frame{'s' * (k > 1)}, types kept", *keep(sets, "moved", k)] for k in (1, 2, 3)), ["Game pieces put on the 1/30 yd grid", *keep(sets, "grid", 1)], ["**2023-24 and 2025 differ, same drill, % (years shuffled)**", *(f"{a:.1f} ({b:.1f})" for a, b in zip(Y.loc[sets].iloc[:, 2], Y.loc[sets, "years shuffled"]))], r("Same, with 2025 put on the grid too", "2025 on the grid", 1, Y)], columns=["", *map(nice, sets)]))
    out["shape"] = md(pd.DataFrame([[nice(s), *(f"{n0(D.loc[s, f'line {q}: {a}'], d)} ({n0(D.loc[s, f'line {q}: {b}'], d)})" for q in ("0.1", "0.2") for a, b, d in (("in mixing types, %", "mixing by chance, %", 0), ("rarer shape, %", "rarer by chance, %", 1))), n0(D.loc[s, "line 0.1: bent pieces in types mostly bent, %"])] for s in sets], columns=["Set", "Line 0.1: in types that mix, % (chance)", "Line 0.1: rarer shape, % (chance)", "Line 0.2: in types that mix, % (chance)", "Line 0.2: rarer shape, % (chance)", "Line 0.1: bent pieces in mostly bent types, %"]))
    N = pd.read_csv(od / "features/net_noise.csv"); out["noise"] = md(pd.DataFrame([["1/30 yd grid" if x.change == "grid" else f"{float(x.change):g}x noise", x[2], f"{x.pieces:,}", n0(x[4], 2), n0(x[5], 2), n0(x[6], 1), n0(x[7], 1), n0(x[8], 1)] for x in N.itertuples()], columns=["Change", "Average speed, yd/s", "Pieces", "Rank correlation", "Typical change, SD", "Over 1 SD, %", "Sign flips, %", "Sign flips, clear changes, %"]))
    G = pd.read_csv(od / "features/net_repeats.csv"); out["repeats"] = md(pd.DataFrame({"Feature": G.feature, **{a: G[b].map(lambda v: n0(v, 2)) for a, b in (("Rank correlation, signed", "rank correlation, signed"), ("Rank correlation, size only", "rank correlation, size only"), ("Correlation as scaled", "correlation as scaled"))}})); F_ = pd.read_csv(ck / "years_features.csv"); out["years"] = md(pd.DataFrame({"Feature": F_.feature, "2023-24 minus 2025, SD": F_.iloc[:, 1].map(lambda v: n0(v, 2)), "Same, with 2025 put on the grid": F_.iloc[:, 2].map(lambda v: n0(v, 2))}))
    out["left"] = md(pd.DataFrame([[nice(x.set), x.feature, *(n0(v, 1) for v in x[3:7])] for x in W[W.set == "E_0.75"].itertuples()], columns=["Set", "Feature", "Difference now, %", "Only this one made equal", "All but this one made equal", "All made equal"]))
    L = pd.read_csv(ck / "slow_pieces.csv"); L = L[L.set.isin(["E_0.75", "C_0.75", "C like E_0.75"])]; out["slow"] = md(pd.DataFrame([[nice(x.set), x.feature, *(n0(v) for v in x[5:9])] for x in L.itertuples()], columns=["Set", "Feature", "Share of the squared gap, %", "Largest part, % of those outside", "Inside if only this one fit, %", "Below the type's average, %"]))
    I = pd.read_csv(ck / "spread_inside.csv").set_index("set"); c = ["net turn", "bulge", "speed range", "speed variation", "sideways acceleration", "net speed change", "acceleration range", "turn variation"]; out["cost"] = md(pd.DataFrame([[nice(x), int(I.types[x]), *(n0(v, 2) for v in I.loc[x, c])] for x in sets], columns=["Set", "Types", *(k if k not in c[6:] else f"({k})" for k in c)]))
    B = pd.read_csv(ck / "neighbors.csv"); out["near"] = md(pd.DataFrame([[f"{x[2]} and {x[3]}", n0(x.gap, 2), n0(x[5], 2), n0(x[6], 2), x[7]] for x in B.itertuples()], columns=["Types", "Gap between averages", "Two pieces of one type", "One piece from each", "Differ most in"]))
    Q = pd.read_csv(ck / "round_2_pairs.csv"); ap = lambda q, s: "apart" if q[f"{s}, calm"] != q[f"{s}, sudden"] else "together"; out["pairs"] = md(pd.DataFrame([[q["C 0.75"], f"{q['calm net change']:+.1f}, {q['calm shape']}", f"{q['sudden net change']:+.1f}, {q['sudden shape']}{' (tracking jump)' if q['sudden position jump'] else ''}", *(ap(q, f"{v} {l:g}") for v, l in (("E", .5), ("E", .75), ("E", 1.), ("C like E", .75)))] for _, q in Q.iterrows()], columns=["C type", "Calmer piece: speed change, shape", "More sudden piece", "E 0.5", "E 0.75", "E 1", "C like E 0.75"]))
    v = ["E_0.75", "C_0.75", "C like E_0.75"]; out["speed"] = md(pd.DataFrame([[h.format(a), g, *keep(v, c, a, g)] for c, a, h in (("noise", .5, "{}x noise"), ("noise", 1, "{}x noise"), ("moved", 1, "moved {} frame"), ("moved", 2, "moved {} frames"), ("moved", 3, "moved {} frames")) for g in SPEEDS], columns=["Change", "Average speed, yd/s", *map(nice, v)])); return out


def main():
    od = where()[2]; T = tables(od)
    if "tables" in sys.argv: print("\n\n".join(f"== {k}\n{v}" for k, v in T.items())); return
    s = (Path(__file__).parent / "fixed4v3_words.md").read_text()
    for k, v in T.items(): assert "{" + k + "}" in s, k; s = s.replace("{" + k + "}", v)
    (od / "report.md").write_text(s)


if __name__ == "__main__":
    main()
