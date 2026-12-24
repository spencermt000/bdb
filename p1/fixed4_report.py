"""Layer 4: report.md from the saved tables (LOG.md, 2026-12-23). The words were written for the full run; the tables are read.

    .venv/bin/python -m p1.fixed4_report
"""
import pandas as pd

from .fixed4 import NAMES, SPEEDS
from .fixed4_run import where

f = lambda d: lambda v: "-" if pd.isna(v) else f"{v:,.{d}f}"


def md(t):
    return t.to_markdown(index=False, disable_numparse=True)


def main():
    od, _ = where(); S = pd.read_csv(od / "checks/sets.csv"); K = pd.read_csv(od / "checks/keeps_its_type.csv"); N = pd.read_csv(od / "features/noise.csv"); X = pd.read_csv(od / "features/features.csv"); Y = pd.read_csv(od / "checks/years.csv"); G = pd.read_csv(od / "features/grid_and_years.csv"); LO = pd.read_csv(od / "checks/moved_left_out.csv"); names = [f"{a}, {b:g}" for a, b in zip(S.version, S.limit)]; sets = S.set.tolist(); N.noise = N.noise.astype(str)
    def keep(c, a, speed="all"):
        t = K[(K.change == c) & (K.amount == a) & (K["average speed"] == speed)].set_index("set").loc[sets]; return [f"{x.same:.0f} / {x.close:.0f} ({x.same_luck:.0f} / {x.close_luck:.0f})" for x in t.itertuples()]
    row = lambda head, col, d=0: [head, *S[col].map(f(d))]; T = [row("Types", "types"), row("Types that hold 90% of pieces", "hold 90%"), row("Largest type, % of pieces", "largest, %", 1), row("Tiny types (under 10 players)", "tiny"), row("Pieces in tiny types, %", "in tiny, %", 2), row("Within the limit, %", "within limit, %", 1), row("Types with over 5% of their pieces outside", "over 5% outside"), row("Almost as close to a second type (1.1x), %", "second within 1.1x, %"), row("Same, 1.25x, %", "second within 1.25x, %"), row("Other half of the players within the limit, %", "other half within limit, %", 1), row("Two halves agree (ARI, 1 = the same, 0 = chance)", "halves ARI", 2),
         ["Pairs together in both halves, % (chance)", *(f"{a:.0f} ({b:.0f})" for a, b in zip(S["halves together, %"], S["halves together by chance, %"]))], row("Same pieces, another random seed (ARI)", "seed ARI", 2), *(row(f"Types made again {s} frame{'s' * (s > 1)} later (ARI)", f"start +{s} ARI", 2) for s in (1, 2, 3)), ["0.5x noise: same / same or close, % (luck)", *keep("noise", .5)], ["1x noise", *keep("noise", 1)], *([f"Piece moved {s} frame{'s' * (s > 1)}, types kept", *keep("moved", s)] for s in (1, 2, 3)), ["Game pieces put on the 1/30 yd grid", *keep("grid", 1)], ["2023-24 and 2025 reps of the same drill differ, % (years shuffled)", *(f"{a:.0f} ({b:.0f})" for a, b in zip(Y.iloc[:, 1], Y["years shuffled"]))]]
    table = md(pd.DataFrame(T, columns=["", *names])); speeds = md(pd.DataFrame([[f"{m:g}x", g, *keep("noise", m, g)] for m in (.5, 1.) for g in SPEEDS], columns=["Noise", "Average speed, yd/s", *names])); moved = md(pd.DataFrame([[s, g, *keep("moved", s, g)] for s in (1, 2, 3) for g in SPEEDS], columns=["Frames moved", "Average speed, yd/s", *names]))
    def feat(col, d):
        return md(pd.DataFrame([[n, *(f(d)(N[(N.noise == m) & (N["average speed"] == g) & (N.feature == n)][col].iloc[0]) for m in ("0.5", "1.0") for g in ("all", *SPEEDS))] for n in NAMES], columns=["Feature", *(f"{m}x, {g}" for m in ("0.5", "1") for g in ("all", *SPEEDS))]))
    look = md(pd.DataFrame({"Feature": X.feature, "Unit": X.unit.fillna(""), "5%": X["5%"].map(lambda v: f"{v:.3g}"), "Middle": X["50%"].map(lambda v: f"{v:.3g}"), "95%": X["95%"].map(lambda v: f"{v:.3g}"), "Floor": X.floor.map(lambda v: f"{v:.2g}"), "At or under floor, %": X["at or under floor, %"].map(f(0)), "Weight in A": "0.091", "Weight in B": X["weight B"].map(f(3))})); grid = md(pd.DataFrame({"Feature": G.feature, "2023-24 minus 2025, same drill and position": G.iloc[:, 1].map(f(2)), "Game pieces on the grid minus the same pieces": G.iloc[:, 2].map(f(2))})); lost = md(LO.map(lambda v: f"{v:,}"))
    (od / "report.md").write_text(f"""# Layer 4: fixed 4-frame pieces, 11 features, six sets of types

17,256 game plays and 5,344 combine reps, development players only, without the 60 marked plays. No set is chosen, nothing is locked or committed.

## Plain answer

**Were the pieces, features and types built correctly? Yes.**
- **Pieces:** 318,655, plus 34,082 moves left over at the ends. Every move is in exactly one piece or left over, on every play.
- **Features:** the hand-worked tests pass, mirrored paths give the same 11 numbers, and 200 pieces recalculated from raw x and y with separate code match to 9 digits after the decimal point.
- **Types:** the saved types and gaps come out the same when worked out again from the saved averages (4,000 random pieces per set).
- **Version B's weights add up to 1,** as A's do, so the gaps are on the same scale.

**What is wrong or shaky?**
1. **The combine's position grid gets into the types. This is the biggest problem.** 2023 and 2024 positions are rounded to 1/30 yd. Games and 2025 are not. For the same drill and position, 2023-24 and 2025 reps are sorted differently: at 0.75, 21% (A) and 37% (B) of pieces would have to change type to make them equal. With the years shuffled between players it is 2%. At 1.0 it is 6% (1%).
   - Rounding is the likely cause, not the players. Putting game plays on the same grid changes each feature by about as much as the year does (jerk: 0.83 and 0.86 SD).
2. **At 0.5 the exact type is mostly noise.** 28 to 29% keep their type at 0.5x noise and 9 to 10% at 1x.
3. **Four features are weak:** jerk, acceleration range, turn variation and turn range. They are partly tracking wobble: 33 to 40% of pieces are at or under the floor. Jerk and acceleration range suffer most from noise.
4. **The 11 features are closer to 5 or 6.** Several are near copies: turn variation and turn range (1.00), bulge and straight / actual (1.00), both with net turn (0.97), SPARC and speed variation (0.94).
5. **SPARC on 4 moves says little of its own.** Most values sit right beside -2.02, the value of a steady run, and the rest mostly follows speed variation. The formula is meant for whole movements that start and end at rest.
6. **Where the pieces start matters.** Moved by 1 frame, 61 to 63% keep their type at 0.75. By 3 frames, 32 to 35%. Part of that is real, because the frames differ.
7. **The types are slices, not separate groups.** 14 to 29% of pieces are almost as close to a second type.
8. **Very big turns often come from very slow moments.** 45% of pieces with a net turn over 90° have a slow frame, against 3% of all. Such a piece can look perfectly straight and still have a net turn of 180°, because he moved a few hundredths of a yard the other way first.

## The six sets side by side

In the last rows: same type / same or a close type, and luck in brackets. Close = the averages of the two types are within the set's limit, so a higher limit makes "close" easier. Compare each number with its luck.

{table}

- **Fewer types are always steadier.** So the 1.0 sets look best on these checks partly because they say less: in A at 1.0, one type holds 33% of pieces.
- **The number of types no longer grows with more plays at 0.75 and 1.0.** At 0.5 it still does: on 1,516 plays it was 257 (A) and 261 (B).
- **A piece that moved by 1 frame keeps its type about as often as one with 0.5x noise** (a bit more often at 0.5 and 0.75, about the same at 1.0).
- **2 to 4 slow frames:** these pieces, typed afterward, fit worse: 53 to 85% within the limit.

## The features

![](features/before_after.png)

{look}

- For SPARC, "floor" is the middle value of a steady run, and "at or under" means as close to it as half of the steady runs.
- **Mostly noise when the real change is small:** turn variation, turn range, jerk and acceleration range. No feature is constant, but SPARC comes closest.

### How much they repeat each other

![](features/rank_correlations.png)

![](features/bulge_net_turn_ratio.png)

- **Bulge and straight / actual are nearly the same number.** They differ only in tiny wiggles, or when he turns back within the piece.
- **Net turn differs from both in two cases:** an S shape (bulge, but the turns cancel out), and starting or ending almost still (a big turn with no bend you can see).

### Noise, by average speed

How well the order of the pieces survives (rank correlation, 1 = the same order):

{feat("rank correlation", 2)}

How much the scaled value changes (middle piece, in SDs):

{feat("typical change, SD", 2)}

- **Turning features change most in slow pieces** (under 2 yd/s). A small wobble is a big change of direction there.
- **Jerk and acceleration range change most in fast pieces** (over 6 yd/s).
- Correlations inside one speed group are lower partly because the pieces there are more alike.

![](features/noise.png)

### The combine's grid

Middle value, in SDs. The closer the two columns, the more of the year difference the grid can explain. Different players or coaching could still explain a small part.

{grid}

## Noise and types, by average speed

Same / same or close, % (luck). Luck is worked out inside each speed group.

{speeds}

- **Slow pieces lose their type more often** at 0.75 and 1.0. Fast pieces keep it more often, but luck is higher there too, because they fall in fewer types.

## Pieces moved 1, 2 and 3 frames later, types not remade

{moved}

- Some of the change is real: after 3 frames only 1 of the 4 moves is the same.
- Fast pieces keep their type most often, slow ones least.

Left out of this comparison:

{lost}

## Drawings

- `types/<set>/types.pdf`: the 40 largest types of each set (all of them at 0.75 and 1.0), with 8 random pieces from different players.
- `types/plays_A.pdf`, `types/plays_B.pdf`: 3 random plays per position (LB marked) and one rep of each drill, at 0.75. The same plays in both.

## Choices that weren't in the request

- **Exactly still:** he keeps the last good direction since the snap. If there is none yet, he gets the next good one.
- **A turn of exactly 180°** takes the side of its neighbor in the piece. The first recalculation didn't have this rule and disagreed on one such piece out of 200. The feature was right, and the rule is now in both.
- **Bulge** uses the 5 smoothed points and the stretch between start and end. Distance = the 4 straight moves added up.
- **SPARC zero padding:** 128 points for 4 moves, 256 for 12 moves (padding level 4). The 12-move version exists for {100 * pd.read_parquet(od / 'pieces.parquet', columns=['SPARC on 12 moves']).iloc[:, 0].notna().mean():.0f}% of pieces, only from the snap on.
- **Floors:** 20,000 made-up runs at the speeds of the usable pieces, cut from the middle so smoothing has no edge.
- **Scaling** is fitted once, on the pieces that make the types, and kept for the noise, halves and later starts. Version B uses ordinary correlations of the scaled features.
- **Doubtful slow starts in the combine** (34 pieces) are used and marked `doubtful_start`. They were left out of the speed types, but your rules here don't exclude them.
- **Tracking jumps** (79 pieces, play 119206 among them) are used and marked `position_jump`.
- **Close type, luck, almost as close:** the averages within the set's limit. The type of a random other piece. Within 1.1 and 1.25 times the closest gap.
- **Noise** keeps the piece borders and marks of the clean play.
- **Added by Claude:** the same pieces split with another seed, the 1/30 yd grid check, and the comparison of combine years.

## Files

- `pieces.parquet`: every piece with its features, SPARC on 12 moves, and the marks. `draft_year` says which reps are on the grid. `scaling.json`: floors, caps, averages, SDs, weights.
- `types/<set>/`: `averages.npz`, `gaps.npz` (gap between every two types), `piece_types.parquet` (type, gap, second type, fits), `types.csv`.
- `checks/` and `features/`: every number behind this report. `work/` (215 MB) can be made again with `p1.fixed4_run`.
""")


if __name__ == "__main__":
    main()
