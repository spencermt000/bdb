"""Phase 2: the reports of B5, B6, B7 and T2 from the saved tables.    .venv/bin/python -m p1.phase2_freq_report"""
import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .phase2_freq_plots import strongest, top_pairs

L = {"path": "path", "speed": "speed", "angle": "angle", "layer4": "layer 4"}
TOP = "2026-12-23. Explore only: no layer changed, nothing locked, nothing committed, no winner picked. Development players only, without LB and the 60 plays to mark. Settings and changes along the way are in `LOG.md`.\n"
f1 = lambda v: "" if pd.isna(v) else f"{v:.1f}"
md = lambda d: d.to_markdown(index=False, disable_numparse=True)


def b5(od):
    T = pd.read_csv(od / "B5/tested.csv"); q = T[T.pieces_used == "finished"].copy(); q["v"] = q.clear.astype(str) + " of " + q.tested.astype(str) + " (" + q["clear, %"].map(f1) + "%, luck " + q["shuffled, clear %"].map(f1) + ")"; t = q.pivot(index=["data", "factor"], columns="layer", values="v")[list(L)].rename(columns=L).reindex(q[["data", "factor"]].drop_duplicates().apply(tuple, axis=1).tolist()).reset_index()
    R = {l: pd.read_csv(od / f"B5/ratios_{l}.csv", low_memory=False) for l in L}; same = {l: (lambda r: 100 * ((r.ratio > 1) == (r["ratio, cut-off pieces"] > 1)).mean())(R[l][R[l].clear & (R[l]["cut-off pieces"] >= 20)]) for l in ("path", "speed", "angle")}; A = []
    for f in ("coverage assignment", "coverage assignment, without NO_ASSIGNMENT"):
        for l in ("speed", "layer4"):
            r = R[l]; hi, lo = strongest(r[r.factor == f], 4); A += [{"factor": f, "layer": L[l], "assignment": x.level, "type": str(int(x.type)), "ratio (range)": f"{x.ratio:.2f} ({x.low:.2f} to {x.high:.2f})", "pieces": str(int(x.pieces)), "players": str(int(x.players))} for x in (*hi.itertuples(), *lo.itertuples())]
    g = lambda s, f, l: T[(T.data == s) & (T.factor == f) & (T.layer == l) & (T.pieces_used == "finished")].iloc[0]; c1, c2 = g("games", "coverage assignment", "layer4"), g("games", "coverage assignment, without NO_ASSIGNMENT", "layer4")
    (od / "B5/report.md").write_text(f"""# B5: which types go with which factors

{TOP}
## Plain answer

**In the combine, the drill decides which types are used, in all four layers. In games it is position, route and the moment in the play. Formation and coverage type do little.**
- **Drill:** 70 to 82% of the ratios are clear. Luck gives 7 to 8%.
- **Position in games:** 52 to 78% (luck 6 to 7%). **Route:** 46 to 67% (luck 7 to 9%).
- **Coverage type:** 7 to 8% for path, speed and angle, close to luck (4 to 8%). Layer 4 is at 18% (luck 4%).
- **Formation:** only speed (21%, luck 7%) and layer 4 (31%, luck 4%) are above luck.
- **Moment and throw:** most ratios are clear, but so are 28 to 54% after shuffling inside the play. Longer plays use other types, so only the part above that counts. Path types barely differ before and after the throw (51 against 50%).

**Coverage assignment, with and without NO_ASSIGNMENT**
- Layer 4: {c1['clear, %']:.0f}% clear with it (luck {c1['shuffled, clear %']:.0f}%), {c2['clear, %']:.0f}% without it (luck {c2['shuffled, clear %']:.0f}%). So the assignments do differ from each other, not only from players without one.
- Speed: 38% with it (luck 18%), 32% without it (luck 9%). Path is at about twice luck both ways (18 and 15%, luck 10 and 8%). Angle is close to luck.
- NO_ASSIGNMENT is mostly DL and EDGE. Without it, nearly only DB plays are left.

**Clear doesn't mean large.** With this many pieces, small differences are clear too. B6 says how much each factor really tells you.

Drawings: one page per layer for games and combine (`path_games.png` and so on), with the 10 largest ratios each way.

## How many ratios are clear

Clear = the 95% range doesn't include 1. Luck = the same after shuffling.

{md(t)}

- Blitzing is defense only, because it never changes on offense. For speed, luck is high (29%): nearly all DL plays count as a blitz, so the other side has few plays.

## Coverage assignment, the strongest clear ratios

{md(pd.DataFrame(A))}

## Cut-off pieces

Clear ratios that point the same way in cut-off pieces (20 or more of them): path {same['path']:.0f}%, speed {same['speed']:.0f}%, angle {same['angle']:.0f}%. That is little more than a coin flip, so **these results are about finished pieces only.** Likely reasons, not tested here: a cut-off piece isn't the whole movement, and it always comes at the end of the play.

## Choices not in your request

- Shares are worked out inside each position first and then averaged, so a level doesn't look special only because of who plays there.
- For routes, only pieces that end by the throw count.
- A level needs 10 players at a position, and a ratio needs at least 10 expected pieces. That rule was made stricter after the first pages, because a few plays at one position could carry a ratio.
- 1,000 redraws of players for the ranges, 300 for the shuffled ones.

All ratios: `ratios_path.csv`, `ratios_speed.csv`, `ratios_angle.csv`, `ratios_layer4.csv`. Counts: `tested.csv`.
""")


def b6(od):
    U = pd.read_csv(od / "B6/uncertainty.csv"); O = []
    for way in ("type from the factor", "factor from the type"):
        q = U[(U.way == way) & ~U.factor.isin(["position, on the same halves", "position and player", "player, beyond his position"])].copy(); q["v"] = [f"{a:.1f} ({b:.1f} to {c:.1f})" + ("" if pd.isna(d) else f", luck {max(d, 0):.1f}") for a, b, c, d in zip(q["uncertainty gone, %"], q.low, q.high, q["shuffled, %"])]; O.append(md(q.pivot(index=["data", "factor"], columns="layer", values="v")[list(L)].rename(columns=L).sort_index(ascending=[False, True]).reset_index().fillna("")))
    p = U[U.factor.isin(["position, on the same halves", "position and player", "player, beyond his position"])].copy(); p["v"] = [f"{a:.1f} ({b:.1f} to {c:.1f})" for a, b, c in zip(p["uncertainty gone, %"], p.low, p.high)]; P = md(p.pivot(index="factor", columns="layer", values="v")[list(L)].rename(columns=L).reset_index())
    (od / "B6/report.md").write_text(f"""# B6: which factors move the types most

{TOP}
## Plain answer

**In games, no factor says much about which type comes next. In the combine, the drill does.** The numbers are how much of the uncertainty about the type goes away (0% = nothing, 100% = always sure).

- **Combine:** the drill takes away 20% for path, 30% for speed, 11% for angle and 12% for layer 4. All factors together: 21, 34, 12 and 19%.
- **Games, all factors together:** path 4%, speed 15%, angle 5%, layer 4 8%.
- **The moment in the play is the largest single factor in games** for speed (8%), layer 4 (8%) and angle (4%). Position comes next for speed (4%). For path, position is largest (1.3%), and everything is small.
- **Route:** 1 to 3%, for WR and TE before the throw.
- **Formation, coverage type and pass rushers:** 0 to 0.2%, nothing useful.
- **The player adds nothing (0.0%) beyond his position** in any layer. This is about guessing one piece at a time. It doesn't test whether a player can be recognized from many pieces together.

**Coverage assignment, with and without NO_ASSIGNMENT**
- With it: speed 1.7% (luck 0.9) and layer 4 0.4% (luck 0.2). Path and angle 0.
- **Without it: 0.0% in all four layers.** What little there was came from having an assignment or not, which is mostly DL and EDGE against DB. The other way around, the speed type takes away 4.3% of the uncertainty about the assignment with it (luck 1.7) and 0.7% without it (luck 0).
- B5 still finds clear differences between assignments for layer 4 and speed. They are real but too small to help guess a type.

![](uncertainty.png)

## Type from the factor

{O[0]}

## Factor from the type

{O[1]}

- Read moment and throw with care: long pieces can only start early in short plays. The luck number covers only a part of that.

## The player, games dealt into two halves

{P}

## Choices not in your request

- Each factor is scored on the pieces where it is filled. So route (WR and TE) and assignment (defense) are not on the same pieces as the rest. `uncertainty.csv` also has what position alone gives on the same pieces.
- "All together" adds the factors up (logistic regression, at most 60,000 pieces). It can't see that two factors only matter together.
- How strongly rare labels lean on the plain shares is picked inside the players it learns from. The first version used one fixed number and gave values far below 0.
- Finished pieces only.
""")


def b7(od):
    M = pd.read_csv(od / "B7/summary.csv"); R = pd.read_csv(od / "B7/pairs.csv"); O, X = [], []
    for r in M.itertuples():
        q = R[(R.data == r.data) & (R["first"] == r.first) & (R["second"] == r.second)]; hi, lo = top_pairs(q, 1); h, l = hi.iloc[0], lo.iloc[0]; O.append({"data": r.data, "layers": f"{L[r.first]} + {L[r.second]}", "pairs seen": f"{M.loc[r.Index, 'pairs seen']:,}", "with 20 players": len(q), "clear (slid)": f"{100 * q.clear.mean():.0f}% ({100 * M.loc[r.Index, 'slid: clear'] / M.loc[r.Index, 'slid: pairs with 20 players']:.0f}%)", "at least twice as often (slid)": f"{M.loc[r.Index, 'at least twice as often']} ({M.loc[r.Index, 'slid: at least twice as often']:.0f})", "strongest together": f"{h.a} + {h.b}: {h.ratio:.1f}x", "strongest apart": f"{l.a} + {l.b}: {l.ratio:.2f}x"})
        c = q[q.clear]; X.append({"data": r.data, "layers": f"{L[r.first]} + {L[r.second]}", "frames used, %": f1(M.loc[r.Index, "of all frames, %"]), "clear pairs on the same side with all frames, %": f1(100 * ((c.ratio > 1) == (c["ratio, all frames"] > 1)).mean())})
    g = M[M.data == "games"]; c = M[M.data == "combine"]
    (od / "B7/report.md").write_text(f"""# B7: which types happen together

{TOP}
## Plain answer

**The layers go together far more than luck, and the strongest links are the expected ones.**
- **At least twice as often as their own shares give:** {int(g['at least twice as often'].sum())} pairs in games and {int(c['at least twice as often'].sum())} in the combine. With the layers slid against each other: {g['slid: at least twice as often'].sum():.0f} and {c['slid: at least twice as often'].sum():.0f}.
- **Angle and layer 4 are the closest pair.** Fast turns (angle 9, 13 and 20) go with layer 4 types 17 and 18 about 17 to 20 times as often as expected. Both layers measure turning, so this is partly the same thing seen twice.
- **Speed and layer 4 come next** ({int(g[(g['first'] == 'speed') & (g['second'] == 'layer4')]['at least twice as often'].iloc[0])} strong pairs in games). Both contain speed, so the same warning holds.
- **In games, path and speed go together least,** with {int(g[(g['first'] == 'path') & (g['second'] == 'speed')]['at least twice as often'].iloc[0])} strong pairs in games. These two layers share the least information, so their links say more about how players move.
- **Clear alone is weak evidence.** 20 to 57% of slid pairs are clear too, because some plays simply have more of everything. Use the size of the ratio.

Drawings: one page per pair of layers for games and combine (`angle_layer4_games.png` and so on), with the 20 strongest each way.

## The six pairs of layers

{md(pd.DataFrame(O))}

- At least twice as often = the whole 95% range is above 2.
- Strongest = furthest from 1 by the nearer end of its range, so rare lucky pairs don't lead.
- Pairs need 20 players that have them. So pairs that never happen are not in the "apart" list.

## With and without cut-off frames

The numbers above leave out frames where one of the two pieces is cut off by the end. With all frames, nearly all clear pairs stay on the same side of 1:

{md(pd.DataFrame(X))}

## Choices not in your request

- Both shares are worked out inside each position and then added up, so two types don't look linked only because the same position uses both.
- Frames after the snap hold that have a layer 4 piece.
- Slid = the four layers moved by 0, a quarter, a half and three quarters of the play, 5 times. The slid counts are averages of the first 2, with 300 redraws.

Every pair with its range, its ratio with all frames and its slid ratio: `pairs.csv`.
""")


def t2(od):
    d = od / "T2"; T, N, E, K = (pd.read_csv(d / f"{f}.csv") for f in ("types", "noise", "slid_and_cut_off", "knows_more")); n = {"version 1": "version 1", "as many": "version 2, as many", "half as many": "version 2, half as many", "twice as many": "version 2, twice as many"}; v1 = T[T.types == "version 1"].set_index("made on"); A = pd.DataFrame({"made on": T["made on"], "types from": T.types.map(n), "types": T["number of types"].map("{:,}".format), "for 50 / 90% of frames": T["types for 50% of frames"].astype(str) + " / " + T["types for 90%"].astype(str), "largest, %": T["largest, %"].map(f1), "10 largest, %": T["10 largest, %"].map(f1), "fits, %": T["fits, %"].map(f1), "fits, players not used, %": T["fits, other half, %"].map(f1), "halves agree": T.agreement.map("{:.2f}".format), "almost as close to a second type, %": T["almost as close to a second type, %"].map(f1)})
    z = N.pivot(index=["made on", "types"], columns="noise", values=["same, %", "same by luck, %"]); B = pd.DataFrame([{"made on": i[0], "types from": n.get(i[1], i[1]), "0.5x noise, same % (luck)": f"{r['same, %', .5]:.1f} ({r['same by luck, %', .5]:.1f})", "1x noise, same % (luck)": f"{r['same, %', 1.]:.1f} ({r['same by luck, %', 1.]:.1f})"} for i, r in z.iterrows()]); cl = N[N.types == "the combination itself"].set_index(["made on", "noise"])
    s = E[E.frames.str.startswith("slid")].groupby("made on")[["different combinations", "version 1 types", "types for 50% of frames", "types for 90%", "largest, %", "10 largest, %"]].mean().reset_index().assign(frames="slid, average of 3"); S = pd.concat([E[~E.frames.str.startswith("slid")], s])[["made on", "frames", "different combinations", "version 1 types", "types for 50% of frames", "types for 90%", "largest, %", "10 largest, %"]].sort_values(["made on", "frames"]); S = S.assign(**{c: S[c].map(lambda v: f"{v:,.0f}") for c in S.columns[2:6]}, **{c: S[c].map(f1) for c in S.columns[6:]})
    own = K[[("made on" not in f) or f.endswith(dd) for f, dd in zip(K["from"], K.data)]].copy(); own["f"] = own["from"].str.replace(r", made on.*", "", regex=True).map(lambda v: n.get(v, v)); own["v"] = [f"{a:.1f} / {b:.1f}" for a, b in zip(own["uncertainty gone, %"], own["guessed right, %"])]; own["g"] = own.data + ": " + own.guessed; Q = own.pivot(index="f", columns="g", values="v").reindex(["four labels", *n.values(), "the combination as one label"]).reset_index().rename(columns={"f": "from"}); b = K[K["from"].str.contains("made on")]; assert (b["minus, high"] < 0).all() and (b["right, high"] < 0).all()
    j = lambda s, f: E[(E["made on"] == s) & (E.frames == f)].iloc[0]; sl = lambda s, c: E[(E["made on"] == s) & E.frames.str.startswith("slid")][c].mean()
    (d / "report.md").write_text(f"""# T2: types of combinations

{TOP}
A combination = the four layers' types at one frame. Version 1 merges combinations that are close in all four layers, the most common first. Version 2 clusters them on the sum of the four gaps.

## Plain answer

**The combinations can be merged a lot, but the merged types say less about the play than the four layers' types side by side.**

- **How many are really different?** In games, the 90,281 combinations become {v1.loc['games', 'number of types']:,} types. {v1.loc['games', 'types for 50% of frames']} of them hold half of the frames (3,707 before), and {v1.loc['games', 'types for 90%']} hold 90%. In the combine, 35,524 become {v1.loc['combine', 'number of types']:,}, and {v1.loc['combine', 'types for 50% of frames']} hold half (854 before).
- **Did combining earn its place? No, not in these tests.** In all 6 (position and moment in games and combine, route, drill), every new set does worse than the four labels as four separate inputs, and the ranges leave no doubt. For example, drill: {K[(K.guessed == 'drill') & (K['from'] == 'four labels')]['uncertainty gone, %'].iloc[0]:.0f}% of the uncertainty gone with the four labels, at most {b[b.guessed == 'drill']['uncertainty gone, %'].max():.0f}% with a new set.
- **Against the combination as one label it is mixed.** The new sets take away more uncertainty in most tests, but they don't guess right more often for drill or for position in the combine.
- **The merging is not only luck.** With the layers slid against each other, half of the frames needs {sl('games', 'types for 50% of frames'):.0f} types in games instead of {j('games', 'real, after the hold')['types for 50% of frames']}, and {sl('combine', 'types for 50% of frames'):.0f} instead of {j('combine', 'real, after the hold')['types for 50% of frames']} in the combine.
- **The borders are arbitrary.** {v1.loc['games', 'close to 2 or more types, %']:.0f}% of game frames and {v1.loc['combine', 'close to 2 or more types, %']:.0f}% of combine frames are within the limits of 2 or more version 1 types. They join the most common one because of the rule.

**The combine's largest type** holds {v1.loc['combine', 'largest, %']:.0f}% of its frames: path 5, speed 15, angle 1 and layer 4 type 6 as its most common combination. That is nearly straight, at rising speed.

![](knows_more.png)

## The types

{md(A)}

- **Fits:** version 1 = close in all four layers, so it is 100% on its own data by the rule. Version 2 = the average gap to the type's members is at most the cut height. The two can't be compared.
- **Halves agree:** types made on each half of the players, all frames sorted by both, 0 = luck, 1 = the same. The high numbers for the combine ({v1.loc['combine', 'agreement']:.2f}) and both ({v1.loc['both', 'agreement']:.2f}) come partly from one very large type.
- "As many" = as many types as version 1 makes from the same common combinations ({T[(T['made on'] == 'games') & (T.types == 'as many')]['number of types'].iloc[0]} in games), not as many as it makes from all of them.

## After tracking noise

{md(B)}

- The noisy combination is close to the clean one in all four layers in {cl.loc[('games', .5), 'close in all four layers, %']:.0f}% of game frames and {cl.loc[('combine', .5), 'close in all four layers, %']:.0f}% of combine frames at 0.5x (luck {cl.loc[('games', .5), 'close by luck, %']:.0f} and {cl.loc[('combine', .5), 'close by luck, %']:.0f}%), and {cl.loc[('games', 1.), 'close in all four layers, %']:.0f} and {cl.loc[('combine', 1.), 'close in all four layers, %']:.0f}% at 1x.
- **Four layers together are less steady than any one of them,** because one changed layer is enough to change the combination.

## Slid layers, and without cut-off frames

{md(S)}

- Without cut-off frames there are fewer frames but the types are spread more evenly in the combine: the largest type drops from 16 to 5%.

## What one frame's type says about the play

Uncertainty gone, % / guessed right, %. Players not learned from. The sets made on both sides together give nearly the same numbers (`knows_more.csv`).

{md(Q)}

- **A single label can only lose information** compared with the four it was made from. The question was whether it is easier to learn from. Here it isn't.
- This looks at one frame at a time. It doesn't test order, or whether two moments with the same type look alike to you.
- The types were made with all development players, also the ones guessed for. If that matters, it should help the new types, and they still do worse.

## Choices not in your request

- All frames with a layer 4 piece are used, also cut-off ones, because that is what the 90,281 count.
- Held at the snap is only close to held, and still only to still.
- 3 random frames per play for the guessing test, the same kind of model for every set, with its one setting picked on a fifth of the players.
- No drawing of whole plays with these types yet.

Drawings of the 10 largest types: `largest_*.png`. Every frame's type: `frame_types.parquet`. Every type: `each_type.csv`.
""")


def main():
    od = out_dir(load_config(), "reports", "phase2"); b5(od); b6(od); b7(od); t2(od)


if __name__ == "__main__":
    main()
