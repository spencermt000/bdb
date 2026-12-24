"""Layer 4, round 2: report.md from the saved tables (LOG.md, 2026-12-23). The words were written for the full run; the tables are read.

    .venv/bin/python -m p1.fixed4v2_report
"""
import numpy as np
import pandas as pd

from .fixed4 import NAMES, SPEEDS
from .fixed4_report import md
from .fixed4_run import tag
from .fixed4v2 import IN
from .fixed4v2_run import NEW, OLD, where

n0 = lambda v, d=0: "-" if pd.isna(v) else f"{v:,.{d}f}"
CHANGE = .4                                                 # yd/s: a clear change of speed, the line of the speed layer


def ups_and_downs(old, od):
    """Of the pieces with a clear net change of speed: share that goes the rarer way of its own type."""
    P = pd.read_parquet(old / "pieces.parquet", columns=["used", "weight", "net_speed_change"]); q = P.used.to_numpy(); v, w = P.net_speed_change.to_numpy()[q], P.weight.to_numpy()[q]; big = np.abs(v) >= CHANGE; rows = []
    for s, l in OLD + NEW:
        x = pd.read_parquet((od if s in IN else old) / "types" / tag(s, l) / "piece_types.parquet", columns=["type"]).type.to_numpy(float, na_value=0).astype(int)[q]; a, b = np.bincount(x, w * (big & (v > 0))), np.bincount(x, w * (big & (v < 0))); rows.append({"set": tag(s, l), "rarer way in its type, %": 100 * np.minimum(a, b).sum() / (a + b).sum(), "types ignored, %": 100 * min(a.sum(), b.sum()) / (a + b).sum(), "pieces with a clear change, %": 100 * w[big].sum() / w.sum()})
    t = pd.DataFrame(rows); t.to_csv(od / "checks/speeding_up_or_down.csv", index=False); return t


def main():
    old, od = where(); ck = od / "checks"; S = pd.read_csv(ck / "sets.csv").set_index("set"); K = pd.read_csv(ck / "keeps_its_type.csv"); Y = pd.read_csv(ck / "years.csv").set_index("set"); W = pd.read_csv(ck / "years_by_feature.csv"); I = pd.read_csv(ck / "spread_inside.csv").set_index("set"); U = ups_and_downs(old, od); pr = pd.read_csv(ck / "suddenness_pairs.csv").set_index("set"); nb = pd.read_csv(ck / "neighbors.csv"); yf = pd.read_csv(ck / "years_features.csv"); nice = lambda s: s.replace("_", " ")
    def keep(sets, c, a, speed="all"):
        t = K[(K.change == c) & (K.amount == a) & (K["average speed"] == speed)].set_index("set").loc[sets]; return [f"{x.same:.0f} / {x.close:.0f} ({x.same_luck:.0f} / {x.close_luck:.0f})" for x in t.itertuples()]
    def table(sets):
        r = lambda h, c, d=0: [h, *(n0(v, d) for v in S.loc[sets, c])]; y = Y.loc[[nice(s) for s in sets]]
        return md(pd.DataFrame([r("Types", "types"), r("Types that hold 90% of pieces", "hold 90%"), r("Largest type, % of pieces", "largest, %", 1), r("Tiny types (under 10 players)", "tiny"), r("Within the limit, %", "within limit, %", 1), r("Almost as close to a second type (1.1x), %", "second within 1.1x, %"), r("Same, 1.25x, %", "second within 1.25x, %"), r("Other half of the players within the limit, %", "other half within limit, %", 1), r("Two halves agree (ARI)", "halves ARI", 2), r("Same pieces, another random seed (ARI)", "seed ARI", 2), *(r(f"Types made again {k} frame{'s' * (k > 1)} later (ARI)", f"start +{k} ARI", 2) for k in (1, 2, 3)), ["0.5x noise: same / same or close, % (luck)", *keep(sets, "noise", .5)], ["1x noise", *keep(sets, "noise", 1)], *([f"Piece moved {k} frame{'s' * (k > 1)}, types kept", *keep(sets, "moved", k)] for k in (1, 2, 3)), ["Game pieces put on the 1/30 yd grid", *keep(sets, "grid", 1)], ["**2023-24 and 2025 differ, same drill, % (years shuffled)**", *(f"**{a:.1f} ({b:.1f})**" for a, b in zip(y.iloc[:, 2], y["years shuffled"]))], ["Same, with 2025 put on the grid too", *(n0(v, 1) for v in y["2025 on the grid"])]], columns=["", *map(nice, sets)]))
    new = [tag(v, l) for v, l in NEW]; first = [tag(v, l) for v, l in OLD] + new
    duel = md(pd.DataFrame([[nice(s), int(S.types[s]), *(f"{f(s)} / {f('A like ' + s)}" for f in (lambda k: n0(Y.loc[nice(k)].iloc[2], 1), lambda k: n0(S["halves ARI"][k], 2), *(lambda k, c=c, a=a: n0(K[(K.set == k) & (K.change == c) & (K.amount == a) & (K["average speed"] == "all")].same.iloc[0]) for c, a in (("noise", .5), ("noise", 1), ("moved", 1), ("moved", 3))), lambda k: n0(S["second within 1.1x, %"][k])))] for s in new], columns=["New set / A with as many types", "Types", "2023-24 against 2025, %", "Two halves agree", "Keeps type, 0.5x noise, %", "1x noise, %", "Moved 1 frame, %", "Moved 3 frames, %", "Almost as close to a second, %"]))
    left = md(pd.DataFrame([[nice(r.set), r.feature, n0(r._3, 1), n0(r._4, 1), n0(r._5, 1), n0(r._6, 1)] for r in W[W.set.isin(["C 0.75", "D 0.75"])].itertuples()], columns=["Set", "Feature", "Difference now, %", "Only this one made equal", "All but this one made equal", "All made equal"])); feats = md(pd.DataFrame({"Feature": yf.feature, "2023-24 minus 2025, SD": yf.iloc[:, 1].map(lambda v: n0(v, 2)), "Same, with 2025 put on the grid, SD": yf.iloc[:, 2].map(lambda v: n0(v, 2))}))
    out = [n for n in NAMES if n not in IN["C"]]; spread = md(pd.DataFrame([[s, int(I.types[s]), *(n0(v, 2) for v in I.loc[s, out])] for s in ("C 0.5", "A like C 0.5", "C 0.75", "A like C 0.75", "D 0.75", "C 1", "A like C 1")], columns=["Set", "Types", *out])); sp = [f"{v}_0.75" for v in "ACD"]
    speed = lambda c, A, h: md(pd.DataFrame([[f"{a:g}{h}", g, *keep(sp, c, a, g)] for a in A for g in SPEEDS], columns=["Change", "Average speed, yd/s", *map(nice, sp)])); near = md(pd.DataFrame([[r.set, f"{r._2} and {r._3}", n0(r.gap, 2), n0(r._5, 2), n0(r._6, 2), r._7] for r in nb.itertuples()], columns=["Set", "Types", "Gap between averages", "Two pieces of one type", "One piece from each", "Differ most in"]))
    (od / "report.md").write_text(f"""# Layer 4, round 2: types from 5 or 7 features

Same pieces, features, scaling and data as round 1. Only the features used for the gap change. **C** = net turn, bulge, sideways acceleration, speed range, speed variation. **D** = C plus turn variation and acceleration range. No set is chosen, nothing is locked or committed.

## Plain answer

**Is the year problem gone? In C it is much smaller, but not gone. In D it is only partly reduced.**
- At 0.75, 2023-24 and 2025 reps of the same drill and position differ in 5% of pieces in C, 13% in D and 21% in A. With the years shuffled it is 1 to 2%.
- Fewer types make this number smaller by themselves. Against A with the same number of types: C 5% against 16%, D 13% against 21%.
- **What is left comes from the rounding.** With the 2025 reps put on the same 1/30 yd grid, the difference drops to 1.7% (C) and 2.7% (D), close to shuffled years.
- **In C it comes mostly from sideways acceleration,** and a little from bulge. **In D mostly from acceleration range.**

**Are the types steadier? C against noise, yes. D, hardly.** Compared with A at the same number of types:
- **C:** 79% keep their type at 0.5x noise at 0.75, against 71% (at 0.5: 58 against 44%). Two halves of the players agree a bit better (0.84 against 0.81).
- **But C isn't steadier when a piece is moved.** Moved by 1 frame, 72% keep their type, against 74%. By 3 frames, 41 against 46%.
- **D:** within 1 to 4 points of A everywhere on noise, and two halves agree less at 0.75 (0.75 against 0.80).

**What was lost? In C, how sudden a movement is.**
- Inside a C type at 0.75, acceleration range is spread 87% as wide as over all pieces, jerk 81%, and turn variation and turn range 69%. So a C type says almost nothing about acceleration range.
- **Is it visible? In 10 of the 11 most different pairs, yes, but mostly in the speed, not the path.** (The other one, type 7, is a player barely moving.) One piece changes speed evenly, the other rises and falls or stops and goes again. 4 of the 11 sudden pieces drawn are marked tracking jumps, though, so not all of it is movement.
- **In ordinary large differences (90 to 95th percentile), mostly not.** In 7 of 11 pairs, both pieces look like the same smooth movement, and the difference is about the size of wobble. The other 4 are types with clear turns (8 to 11), where a sharp cut and a round turn share a type. That one is easy to see.
- 31% of random pairs inside a C type differ in suddenness by more than 0.5x noise can explain. Over all pieces it is 40%, in D at 0.75 it is 10%.
- SPARC and straight / actual are partly kept, because speed variation and bulge say much the same.

## The new sets beside A

Same type / same or a close type, luck in brackets. ARI: 1 = the same, 0 = chance.

{table(first)}

## Against A with the same number of types

The same limit gives fewer types when there are fewer features. So here A was stopped at the number of types the new set has. First number = new set, second = A.

{duel}

The full table for these A sets:

{table(["A like " + s for s in new])}

- Their "within the limit" is low because they were stopped early.

## The years

![](checks/years.png)

Which feature the difference comes from. "Made equal" = 2023-24 pieces get 2025's spread of values on that feature, inside the same drill and position, and are typed again. If "only this one" lowers the difference a lot, the feature carries it. If "all but this one" leaves it high, the feature is enough to cause it.

{left}

Middle values of all 11 features, same drill and position:

{feats}

- With both groups on the grid, every feature is within 0.03 SD. This is the most direct sign that rounding is the cause.

## What the features left out of C do inside its types

Spread (SD) inside the types, 1 = as wide as over all pieces. Games and 2025 only.

{spread}

- The pairs are in `pairs/suddenness_most_different.pdf` and `pairs/suddenness_large.pdf`.

## Do neighboring types look different?

**In C, yes for the groups, not for every piece. In D, not always.** I looked at all five pairs of both.
- **C:** 10 and 11 (sharper bend) and 5 and 8 (more curve) are easy to tell apart. 2 and 6, 8 and 9, and 9 and 10 differ in how steeply speed changes. That shows over 8 pieces, but single pieces overlap.
- **D:** 13 and 14 (curve) are easy to tell apart. 6 and 12, and 18 and 20 are mostly faster against slower pieces. **17 and 19, and 19 and 24 look the same to me.**
- In every pair, two pieces from different types are farther apart than two of the same type, but the ranges overlap.

{near}

Drawings: `pairs/closest_types_*.pdf` (A at 0.75 too).

## By average speed, at 0.75

Noise:

{speed("noise", (.5, 1.), "x noise")}

Pieces moved later, types not remade:

{speed("moved", (1, 2, 3), " frames")}

- Slow pieces (under 2 yd/s) are the least steady in every set. All other sets are in `checks/keeps_its_type.csv`.

## What is shaky

1. **No set tells speeding up from slowing down, and round 1 didn't either.** I should have said this in round 1. All 11 features drop the direction of the change. Of the pieces that clearly change speed (0.4 yd/s or more, {U.iloc[0, 3]:.0f}% of pieces), {U['types ignored, %'].iloc[0]:.0f}% slow down overall, and inside the types it is the same mix ({U.iloc[:, 1].min():.0f} to {U.iloc[:, 1].max():.0f}%). `net_speed_change` is saved beside each piece.
2. **The rounding is still in C.** At 0.5 the years differ in 13% of pieces (2% shuffled).
3. **C has few types:** 53, 11 and 5. At 1.0, five types hold everything.
4. **C counts bending three times and speed change twice.** Net turn, bulge and sideways acceleration follow each other (0.81 to 0.97), and so do speed range and speed variation (0.86).
5. **C at 0.75 depends on the starting frame.** Made again 1 or 2 frames later the types are nearly the same (0.97 and 0.95), but 3 frames later only 0.65.
6. **D at 0.5 has 286 types, and 33% keep their type at 0.5x noise.**
7. **Pieces with 2 to 4 slow frames fit badly in C:** 45% within the limit at 0.75, against 68% in A.

## Choices that weren't in the request

- **Left-out features** get weight 0. Their average in each type is saved and drawn, in brackets, but never used.
- **A at the same number:** same splitting tree, stopped or carried on. In the checks with halves and later starts, A gets the number the new set had in that same check. "Close" uses the same nominal limit.
- **Added by Claude:** the 2025 reps on the grid, making features equal one at a time, and the check on speeding up and slowing down.
- **Suddenness** = the typical difference over the two scaled features. The wobble line (1.12 SD) is what 0.5x noise stays under 95% of the time.
- **Pairs** come from every C type at 0.75 (there are 11): the two most different pieces, and one random pair at the 90 to 95th percentile. Tracking jumps weren't removed.
- **Neighbors** are drawn for C and D, and for A at 0.75 to compare.

## Files

- `types/<set>/`: as in round 1 (`averages.npz` also says which features are in the gap). `types/plays_C.pdf` and `plays_D.pdf` show the same plays as round 1.
- The pieces, the 11 features and the scaling are round 1's: `../fixed4/pieces.parquet` and `../fixed4/scaling.json`. Rows are in the same order.
""")


if __name__ == "__main__":
    main()
