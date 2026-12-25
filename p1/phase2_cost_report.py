"""Phase 2, D12: the report.    .venv/bin/python -m p1.phase2_cost_report"""
import numpy as np
import pandas as pd

from .phase2_cost import COST, LAYERS, OWN, SIDES
from .phase2_cost_plots import chosen
from .phase2_freq_plots import NAME
from .phase2_moves_plots import root


def md(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    d = root() / "D12"; A = pd.read_csv(d / "counts.csv").groupby(["data", "layer"]).sum(numeric_only=True); U = pd.read_csv(d / "usual_cost.csv"); T = pd.read_csv(d / "players.csv"); B = pd.read_csv(d / "pairs_between_players.csv"); W = pd.read_csv(d / "games_against_combine.csv"); a = U[U.position == "all"]; star = lambda l, c: c + (" \\*" if COST.index(c) in OWN[l] else ""); f = lambda x, n=1: "" if pd.isna(x) else f"{x:.{n}f}".replace("-0.0", "0.0") if abs(x) < .5 * 10 ** -n else f"{x:.{n}f}"
    t = T[T.position == "all"]; V = lambda s, l, c, v, col: (lambda z: z[col].iloc[0] if len(z) else np.nan)(t[(t.data == s) & (t.layer == l) & (t.number == c) & (t.version == v)])
    R1 = [[s, NAME[l], *(f"{int(A.loc[(s, l), c]):,}" for c in ("changes", "cut_off", "no_window", "used", "in large pairs")), a[(a.data == s) & (a.layer == l)].drop_duplicates(["from", "to"]).shape[0]] for s in SIDES for l in LAYERS]
    R2 = []
    for s in SIDES:
        for l in LAYERS:
            for c in COST[:3]:
                q = a[(a.data == s) & (a.layer == l) & (a.number == c)]; R2.append([s, NAME[l], star(l, c), f(q.average.min()), f(q.average.median()), f(q.average.max()), f(q["random frames"].median()), f(q["same clock"].median())])
    R3 = []
    for s in SIDES:
        for l in LAYERS:
            for q in chosen(U, s, l): R3.append([s, NAME[l], q.kind.iloc[0], ", ".join(f"{r['from']} → {r.to} ({r.average:.1f})" for _, r in q.iterrows())])
    k, h = "between players, %", "halves, correlation"; R4 = [[s, NAME[l], star(l, c), f"{f(V(s, l, c, 'main', k))} ({f(V(s, l, c, 'main', 'low'))} to {f(V(s, l, c, 'main', 'high'))})", f(V(s, l, c, "random frames", k)), f(V(s, l, c, "players shuffled", k)), f"{f(V(s, l, c, 'main', h), 2)} ({f(V(s, l, c, 'main', 'halves, low'), 2)} to {f(V(s, l, c, 'main', 'halves, high'), 2)})", f(V(s, l, c, "random frames", h), 2), f(V(s, l, c, "players shuffled", h), 2)] for s in SIDES for l in ("angle", "layer4") for c in COST]
    R9 = [[NAME[l], star(l, c), *(f"{f(V('combine', l, c, 'minus the drill', x), n)} ({f(V('combine', l, c, 'minus the drill', y), n)} to {f(V('combine', l, c, 'minus the drill', w), n)})" for x, y, w, n in ((k, "low", "high", 1), (h, "halves, low", "halves, high", 2)))] for l in ("angle", "layer4") for c in COST]
    R5 = [[s, NAME[l], f"{int(V(s, l, COST[0], 'main', 'players'))}", f(V(s, l, COST[0], "main", "middle number of cuts per player"), 0), f(V(s, l, COST[0], "main", "players in halves"), 0)] for s in SIDES for l in LAYERS]
    P = T[(T.data == "games") & T.position.isin(["DL", "OL"]) & (T.layer == "layer4") & T.number.isin([COST[0], COST[2]])].pivot_table(index=["position", "number"], columns="version", values=h); R6 = [[i[0], i[1], *(f(r[v], 2) for v in ("main", "random frames", "minus lined-up position", "minus speed going in", "players shuffled"))] for i, r in P.iterrows()]
    g = ["data", "layer", "from", "to"]; B["blk"] = B.number.isin(COST[1:3]); x = B.groupby(g)["above luck"].any().rename("any").to_frame(); x["luck"] = (1 - B.drop_duplicates(g + ["blk"]).set_index(g)["any of the block by luck"]).groupby(level=[0, 1, 2, 3]).prod().rsub(1); R7 = []
    for (s, l), q in x.groupby(level=[0, 1]): R7.append([s, NAME[l], len(q), int(q["any"].sum()), f(q.luck.sum(), 0)])
    R8 = [[NAME[r.layer], star(r.layer, r.number), int(r.players), f"{f(r.correlation, 2)} ({f(r.low, 2)} to {f(r.high, 2)})", f(r["luck, 95% under"], 2)] for rule in W.rule.unique()[:1] for _, r in W[(W.rule == rule) & W.layer.isin(["angle", "layer4"])].iterrows()]; loose = W[(W.rule != W.rule.unique()[0]) & W.correlation.notna()]; over = loose[loose.correlation > loose["luck, 95% under"]]; one = over.iloc[0]
    assert len(over) == 1 and one.layer == "angle" and one.number == COST[5]
    z = lambda s, l: next(r for r in R7 if r[0] == s and r[1] == NAME[l])
    (d / "report.md").write_text(f"""# D12: what a change of type costs

**Plain answer**
- **The cost depends clearly on which change it is.** In games, angle changes go from {R2[6][5]} yd/s lost (type 1 → 7) to {f(-float(R2[6][3]))} yd/s gained (7 → 1). The same cuts at random frames lose about {R2[6][6]}. The same is true for layer 4, but its types are partly made from speed change, so part of that is built in.
- **It says almost nothing about the player.** In games, under 1% of the differences in cost are between players (angle and layer 4). Cuts moved to random frames give about the same, so the little there is comes from how he moves in general, not from the change itself.
- **Never getting back to 90% of his speed is the steadiest number in games** (two halves of his games: {f(V('games', 'layer4', COST[2], 'main', h), 2)} for layer 4 cuts, {f(V('games', 'angle', COST[2], 'main', h), 2)} for angle). At random frames it is {f(V('games', 'layer4', COST[2], 'random frames', h), 2)} and {f(V('games', 'angle', COST[2], 'random frames', h), 2)}, so this isn't about the cut either.
- **In the combine there is almost nothing.** Only once the drill is taken out, layer 4 cuts show a small trace: speed lost {f(V('combine', 'layer4', COST[0], 'minus the drill', h), 2)} between two halves of his reps, never recovering {f(V('combine', 'layer4', COST[2], 'minus the drill', h), 2)}. That version was not run at random frames, so it may not be about the cut.
- **Players who pay less in games don't clearly pay less in the combine.** With at least 5 cuts of the same pair on both sides, no number shows it.
- **Path and speed can't answer the player question.** The usual player has 2 to 4 cuts in pairs that are large enough.

## What was counted

{md(R1, ["side", "layer", "cuts with a new type", "left out: a cut-off piece", "left out: no whole window", "used", "in pairs with 20 players and 100 cuts", "pairs"])}

- The window is 0.5 s before to 1 s after the cut. Cuts too close to the start or end of the play don't have one.
- Path and speed have many types, so few pairs are large enough.

## The usual cost of a pair

Lowest, middle and highest pair, positions equal. Random frames and same clock are the middle over the pairs.

{md(R2, ["side", "layer", "number", "lowest pair", "middle pair", "highest pair", "random frames", "same clock, other player"])}

- **\\* = a number from the cut's own layer.** Speed cuts read speed lost and recovery from the layer that made the cut, so those two are partly true by design. All seven numbers are shown for every layer. The own ones are marked and don't carry the plain answer.
- Layer 4's types use speed change and speed range, so its speed lost isn't independent either. It has no \\* because the speed itself comes from another layer.
- Speed lost below 0 means he only got faster.
- Recovery is capped at 20 frames. Cuts where the play ended before we could know are blank.
- Every pair with its middle, spread (10 to 90%), range and luck, per position: `usual_cost.csv`.

## The costliest and cheapest pairs

In yd/s lost. Speed cuts in frames to recover.

{md(R3, ["side", "layer", "", "pairs"])}

- Speed curves: `pairs_games_path.png`, and the same for the other layers and the combine.
- Example plays on the four strips, with the window marked: `viewer_games.html` and `viewer_combine.html` (2 per pair, near the usual cost).
- Fewer than 20 pairs means half and half, so for path and speed "costliest" can be a small number.

## Is the cost the player's?

His cost minus the usual for that pair at his position. Positions equal, 95% range in brackets.

{md(R4, ["side", "layer", "number", "between players, %", "at random frames", "players shuffled", "two halves, correlation", "at random frames", "players shuffled"])}

![](players.png)

Cuts per player, in large enough pairs:

{md(R5, ["side", "layer", "players", "middle number of cuts", "players with 5 or more in both halves"])}

- Path and speed are left out of the table above, because they have so few cuts per player. Their numbers are in `players.csv`, with very wide ranges.
- A share can be below 0 by luck. In the combine it can also happen because a player does each drill only once or twice, so his two halves hold different drills. The same numbers minus the drill:

{md(R9, ["layer", "number", "between players, %", "two halves, correlation"])}

**DL and OL are the steadiest positions** (games, layer 4 cuts, two halves):

{md(R6, ["position", "number", "real", "at random frames", "minus lined-up position", "minus speed going in", "players shuffled"])}

- **Speed lost** mostly goes away once lined-up position or his speed going in is taken out.
- **Never recovering** stays, but it is just as steady at random frames.

## Pairs where players differ more than luck

A pair counts if any of its 7 numbers is above 97.5% of 200 shuffles of the players. With 7 tries per pair, some pass by luck.

{md(R7, ["side", "layer", "pairs tested", "above luck", "expected by luck"])}

- Layer 4 in games is clearly above luck: {z('games', 'layer4')[3]} of {z('games', 'layer4')[2]} pairs, {z('games', 'layer4')[4]} expected. This only says players differ around those changes. The random frames above show that they differ about as much anywhere in the play.
- Angle in the combine: {z('combine', 'angle')[3]} of {z('combine', 'angle')[2]}, {z('combine', 'angle')[4]} expected. That is few pairs, and all angle cuts together show nothing.
- The combine is minus the drill here.

## Games against combine

Pairs he has at least 5 cuts of on both sides. Luck = 95% of shuffles are closer to 0 than this.

{md(R8, ["layer", "number", "players", "correlation", "luck"])}

- One number passes the luck line, but the wrong way: never recovering at layer 4 cuts, -0.16. Its range includes 0.
- Path and speed have no players left with this rule.
- **Beside it, a looser rule:** 5 cuts over all his shared pairs together. {len(loose)} numbers were tested, and one is above luck: amount turned at angle cuts, {f(one.correlation, 2)} ({f(one.low, 2)} to {f(one.high, 2)}), {int(one.players)} players. It is one of {len(loose)} tries and a number from angle's own layer, so I wouldn't build on it.

## Choices not in your request

- 20 players and 100 cuts are counted per side over all positions. At each position alone, path and speed would keep 1 or 2 pairs. The usual cost is still given per position, where 10 players have the pair.
- Costliest = average speed lost. For speed cuts, frames to recover.
- "Same clock" (another player at the same time in a play, same position or drill), minus lined-up position, minus the drill, and minus speed going in are added beside your two kinds of luck.
- Two halves need 5 cuts in each.
- Mistake found and fixed: amount turned first used the angle pieces' slope, which differs from the layer's own amount by up to 25 degrees. A separate check caught it, and everything was run again. After the fix, all 11 checks pass (`../checks_step5.csv`).
- The full run takes 1.5 minutes.

No winner and no pass mark. You judge it.
""")
    print((d / "report.md").read_text())


if __name__ == "__main__":
    main()
