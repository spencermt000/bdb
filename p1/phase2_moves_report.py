"""Phase 2: the reports of C8, C9, D11 and D13 from the saved tables.    .venv/bin/python -m p1.phase2_moves_report"""
import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .phase2_inside import INFO, LAYERS, NUMBERS, POSITIONS, SETS, SIDES

TOP = "Explore only: no layer changed, nothing locked, nothing committed, no winner picked. Development players only, without LB and the 60 plays to mark. Settings are in `LOG.md` (2026-12-24).\n"
N = {"path": "path", "speed": "speed", "angle": "angle", "layer4": "layer 4"}
md = lambda d: d.to_markdown(index=False, disable_numparse=True)
f1 = lambda v, n=1: "" if pd.isna(v) else (lambda s: s[1:] if float(s) == 0 and s[0] == "-" else s)(f"{v:.{n}f}")
rg = lambda v, l, h, n=1: "" if pd.isna(v) else f"{f1(v, n)} ({f1(l, n)} to {f1(h, n)})"
CHECK = "A selection of the numbers was worked out again with separate code (`checks_step4.csv` in the folder above), and all agree."


def c8(od):
    B = pd.read_csv(od / "C8/between_players.csv"); k = "between players, %"; A = B[B.number == "average"]; m = A[A.version == "main"]; av = lambda v, s, l: A[(A.version == v) & (A.data == s) & (A.layer == l)][k].mean(); clear = lambda v, s, l: 100 * (A[(A.version == v) & (A.data == s) & (A.layer == l)].low > 0).mean(); H = []
    S = pd.DataFrame([{"data": s, "layer": N[l], "types at a position": len(m[(m.data == s) & (m.layer == l)]), "average share, %": f1(av("main", s, l)), "clearly above 0, %": f1(clear("main", s, l), 0), "average share, players shuffled": f1(av("luck", s, l)), "clearly above 0, players shuffled": f1(clear("luck", s, l), 0), "average share, minus his lined-up position": f1(av("minus lined-up position", s, l)) if s == "games" else "", "clearly above 0, minus lined-up position": f1(clear("minus lined-up position", s, l), 0) if s == "games" else ""} for s in SIDES for l in LAYERS])
    Pz = m.pivot_table(index=["data", "layer"], columns="position", values=k).reindex([(s, l) for s in SIDES for l in LAYERS]).reset_index(); Pz["layer"] = Pz.layer.map(N); Pz[list(POSITIONS)] = Pz[list(POSITIONS)].map(f1)
    Nu = B[(B.version != "luck") & (B.number != "average")].groupby(["data", "layer", "number", "version"])[k].mean().unstack().reset_index(); Nu = pd.DataFrame({"data": Nu.data, "layer": Nu.layer.map(N), "number": [c.split("_", 1)[1].replace("_", " ") for c in Nu.number], "average share, %": Nu.main.map(f1), "minus his lined-up position": Nu["minus lined-up position"].map(f1)})
    for s in SIDES:
        for l in LAYERS:
            for p in POSITIONS:
                z = m[(m.data == s) & (m.layer == l) & (m.position == p)].sort_values(k, ascending=False); n = len(z)
                if not n: H.append({"data": s, "layer": N[l], "position": p, "types": "0", "highest": "no type is large enough", "lowest": ""}); continue
                g = lambda q: "; ".join(f"**{int(r.type)}**: {rg(r[k], r.low, r.high)}" for _, r in q.iterrows()); u = min(3, (n + 1) // 2); H.append({"data": s, "layer": N[l], "position": p, "types": str(n), "highest": g(z[:u]), "lowest": g(z[::-1][:min(3, n - u)])})
    n = lambda s, c: B[(B.data == s) & (B.version == "main") & (B.number == c)][k].mean()
    (od / "C8/report.md").write_text(f"""# C8: how differently do players do the same type?

{TOP}
Between-player share = how much of the spread inside a type goes along with the player. 0% = knowing the player says nothing, 100% = every player always does it his own way. Finished pieces, types with at least 20 players and 100 pieces at the position.

## Plain answer

**Inside a type, almost all of the difference is from play to play, not from player to player.**

- **Games, average over the types:** path {f1(av('main', 'games', 'path'))}%, angle {f1(av('main', 'games', 'angle'))}%, layer 4 {f1(av('main', 'games', 'layer4'))}%, speed {f1(av('main', 'games', 'speed'))}%.
- **Combine, after taking away the drill:** path {f1(av('main', 'combine', 'path'))}%, angle {f1(av('main', 'combine', 'angle'))}%, layer 4 {f1(av('main', 'combine', 'layer4'))}%, speed {f1(av('main', 'combine', 'speed'))}%.
- **Speed is the largest, and it comes from how fast he is:** his highest speed in the play {f1(n('games', 'speed_his_max'))}% in games and {f1(n('combine', 'speed_his_max'))}% in the combine, start and end speed {f1(n('games', 'speed_start_speed'))} and {f1(n('games', 'speed_end_speed'))}% in games. How well he fits the type's curve: {f1(n('games', 'speed_gap_together'))}%.
- **Layer 4 is small but clear:** clearly above 0 for {f1(clear('main', 'games', 'layer4'), 0)}% of the types in games. It has many more pieces, so small shares can be seen.
- **For path and angle there is no clear player part:** {f1(clear('main', 'games', 'path'), 0)} and {f1(clear('main', 'games', 'angle'), 0)}% of the types are clearly above 0 in games. With shuffled players it is {f1(clear('luck', 'games', 'path'), 0)} and {f1(clear('luck', 'games', 'angle'), 0)}%.
- **Part of it is his role, not him.** Minus his lined-up position, speed goes from {f1(av('main', 'games', 'speed'))} to {f1(av('minus lined-up position', 'games', 'speed'))}% and layer 4 from {f1(av('main', 'games', 'layer4'))} to {f1(av('minus lined-up position', 'games', 'layer4'))}%.

**A low share doesn't rule out a player number.** This is about one single piece. An average over many pieces can still be steady. That is E16.

![](shares_games.png)
![](shares_combine.png)

## Highest and lowest types, per layer and position

Type: share in % (95% range). By the average over the layer's numbers.

{md(pd.DataFrame(H))}

- **Read the ranges, not only the order.** The highest and lowest of many types are partly luck. A share below 0 is luck: it can't be a real one.
- A high share in a type with about 100 pieces rests on 1 to 3 pieces per player.

Drawn: `highest_lowest_games.png` and `highest_lowest_combine.png`.

## Per layer

{md(S)}

## Per position, average over the types

{md(Pz)}

## Per number, average over types and positions

{md(Nu)}

## Choices not in your request

- **How the share is worked out:** his games are dealt into two halves 10 times, and only what both halves have in common counts as the player. What one game has in common doesn't count.
- **Combine:** there are no games, so whole reps are dealt, and the drill's average at his position is taken away first (drills with 10 players or more). The two halves are from the same day, so its shares can include how he felt that day.
- **Minus his lined-up position** is added, because a position group mixes roles.
- "Highest" and "lowest" are by the average over a layer's numbers. Each number by itself is in the csv.
- The type limits how different two pieces can be, so all shares are about what is left inside the type.

{CHECK} All numbers: `between_players.csv`.
""")


def c9(od):
    T, Q = pd.read_csv(od / "C9/other_types.csv"), pd.read_csv(od / "C9/numbers.csv"); a = T[T.position == "all"]; a = a.assign(up=a["minus, low"] > 0); one = a[a["rank"] == 1]; g = lambda s, l, o, c, fr=SETS[0]: one[(one.frames == fr) & (one.data == s) & (one.layer == l) & (one["other layer"] == o)][c].mean(); out = []
    S = pd.DataFrame([{"frames": fr, "data": s, "in a type of": N[l], "types": len(one[(one.frames == fr) & (one.data == s) & (one.layer == l) & (one["other layer"] == o)]), "other layer": N[o], "most common type, %": f1(g(s, l, o, "share, %", fr)), "shuffled inside the play, %": f1(g(s, l, o, "shuffled, %", fr)), "clearly more than shuffled, % of types": f1(100 * g(s, l, o, "up", fr), 0)} for fr in SETS for s in SIDES for l in LAYERS for o in LAYERS if o != l])
    nm = Q[(Q.position == "all") & (Q.frames == SETS[0])]; v = lambda s, l, n, f: getattr(nm[(nm.data == s) & (nm.layer == l) & (nm.number == n)].value, f)()
    for l in LAYERS:
        for s in SIDES:
            R = []
            for t in sorted(one[(one.frames == SETS[0]) & (one.data == s) & (one.layer == l)].type.unique()):
                z = a[(a.frames == SETS[0]) & (a.data == s) & (a.layer == l) & (a.type == t)]; q = nm[(nm.data == s) & (nm.layer == l) & (nm.type == t)].set_index("number"); R.append({"type": str(t), "players": str(int(z.players.iloc[0])), **{N[o]: ", ".join(f"{int(r['other type'])}: {r['share, %']:.0f}{'*' if r.up else ''} ({r['shuffled, %']:.0f})" for _, r in z[z["other layer"] == o].iterrows()) for o in LAYERS if o != l}, **{i: f1(q.value[i], 0 if i != "frames per piece" else 1) + ("" if pd.isna(q.shuffled[i]) else f" ({f1(q.shuffled[i], 0)})") for i in INFO}})
            out.append(f"### {N[l].capitalize()} types, {s}\n\n{md(pd.DataFrame(R))}\n")
    hi = nm[(nm.data == "games") & (nm.layer == "angle") & (nm.number == INFO[2])].sort_values("value", ascending=False).iloc[:3]
    (od / "C9/report.md").write_text(f"""# C9: what are the other three layers doing inside a type?

{TOP}
Luck here = the other layers' frames shuffled inside the same play. So it shows what goes with the type beyond which play it is. It doesn't take away the time in the play. Frames with no cut-off layer, types with at least 20 players and 100 pieces at a position, positions equal.

## Plain answer

**Knowing the type in one layer says something about the others, mostly between layer 4 and speed or angle. Path says the least.** The number is the share of the most common type of the other layer, average over the types, games:

- **Angle type → layer 4:** {f1(g('games', 'angle', 'layer4', 'share, %'), 0)}% (shuffled {f1(g('games', 'angle', 'layer4', 'shuffled, %'), 0)}). **Speed → layer 4:** {f1(g('games', 'speed', 'layer4', 'share, %'), 0)}% ({f1(g('games', 'speed', 'layer4', 'shuffled, %'), 0)}). **Layer 4 → angle:** {f1(g('games', 'layer4', 'angle', 'share, %'), 0)}% ({f1(g('games', 'layer4', 'angle', 'shuffled, %'), 0)}).
- **Part of that is measuring the same thing twice.** Layer 4 is made from turning and speed, which angle and speed also use.
- **Path → layer 4:** {f1(g('games', 'path', 'layer4', 'share, %'), 0)}% ({f1(g('games', 'path', 'layer4', 'shuffled, %'), 0)}). **Path → speed:** {f1(g('games', 'path', 'speed', 'share, %'), 0)}% ({f1(g('games', 'path', 'speed', 'shuffled, %'), 0)}). **Speed → angle:** {f1(g('games', 'speed', 'angle', 'share, %'), 0)}% ({f1(g('games', 'speed', 'angle', 'shuffled, %'), 0)}). So the same path shape is run with many different speeds, and that is what a path type leaves open.
- **The combine looks the same,** with somewhat larger numbers: angle → layer 4 {f1(g('combine', 'angle', 'layer4', 'share, %'), 0)}% ({f1(g('combine', 'angle', 'layer4', 'shuffled, %'), 0)}), path → speed {f1(g('combine', 'path', 'speed', 'share, %'), 0)}% ({f1(g('combine', 'path', 'speed', 'shuffled, %'), 0)}).

**The numbers inside a type (games)**
- **Dips in speed go with some angle types much more than others:** from {f1(v('games', 'angle', INFO[2], 'min'), 0)} to {f1(v('games', 'angle', INFO[2], 'max'), 0)}% of frames. The most: types {', '.join(f'{int(r.type)} ({r.value:.0f}%, shuffled {r.shuffled:.0f}%)' for r in hi.itertuples())}.
- **Path types hardly differ in dips:** {f1(v('games', 'path', INFO[2], 'min'), 0)} to {f1(v('games', 'path', INFO[2], 'max'), 0)}%.
- **Speed kept** (end speed / start speed of the speed piece) goes from {f1(v('games', 'path', INFO[0], 'min'), 0)} to {f1(v('games', 'path', INFO[0], 'max'), 0)}% over the path types and {f1(v('games', 'angle', INFO[0], 'min'), 0)} to {f1(v('games', 'angle', INFO[0], 'max'), 0)}% over the angle types. Over 100% = the speed piece speeds up.

**These frames hardly see the end of plays** (0.8% come from the last fifth). With all frames the picture is the same, see the table.

## Summary

{md(S)}

## Every type, all positions, no cut-off layer

Type of the other layer: share in % (shuffled). \\* = clearly more than shuffled. 0 = no type (still, or angle's hold after the snap). Then the 5 numbers (shuffled). By position and for all frames: `other_types.csv` and `numbers.csv`.

{chr(10).join(out)}
## Drawings

`speed_games_*.png` and `speed_combine_*.png`: his speed during the 12 most common types of each layer.

## Choices not in your request

- "Shuffled inside the play" is worked out exactly: every frame gets the average of its own play, so there is no random draw.
- Speed kept = average end speed / average start speed over the type's frames. A ratio per piece blows up when a piece starts near 0.
- Dips and rises and falls are the two marks of layer 4. Direction is layer 4's: his own way in games, his first direction in the combine. Never compare the two.
- "Players" counts positions where the type is large enough. "All" is the average over those positions only, so two types can cover different positions.
- Many shares are tested, so a few stars can be luck.

{CHECK}
""")


def d11(od):
    S, G, P = (pd.read_csv(od / f"D11/{f}.csv") for f in ("summary", "gaps", "pairs")); al = S[S.moment == "all"]; z = lambda s, l, c, o="finished": al[(al.data == s) & (al.layer == l) & (al.order == o)][c].sum(); q = lambda s, l, o="finished": G[(G.data == s) & (G.layer == l) & (G.order == o) & (G.position == "all")].iloc[0]; more, luck = "more often than shuffled", "would pass by luck"; T = []
    for (s, l, o), w in al.groupby(["data", "layer", "order"], sort=False): g = q(s, l, o); T.append({"data": s, "layer": N[l], "order": o, "pairs in all": f"{w['pairs in all'].sum():,}", "kinds with 10 players": w["kinds with 10 players"].sum(), "more often than shuffled": w[more].sum(), "would pass by luck": f1(w[luck].sum()), "gap to the next piece": f1(g["gap to the next piece"], 2), "shuffled": f1(g.shuffled, 2), "difference": rg(g["minus shuffled"], g.low, g.high, 2)})
    f = S[S.order == "finished"]; Pz = pd.DataFrame([{"data": s, "layer": N[l], **{p: f"{w[more].sum()} of {w['kinds with 10 players'].sum()} ({f1(w[luck].sum())})" for p in POSITIONS for w in [f[(f.data == s) & (f.layer == l) & (f.position == p) & (f.moment == "all")]]}} for s in SIDES for l in LAYERS]); Mo = pd.DataFrame([{"data": s, "layer": N[l], **{m: f"{w[more].sum()} of {w['kinds with 10 players'].sum()} ({f1(w[luck].sum())})" for m in ("1st second", "2nd second", "later") for w in [f[(f.data == s) & (f.layer == l) & (f.moment == m)]]}} for s in SIDES for l in LAYERS])
    A = P[(P.moment == "all") & (P["more or less"] == "more")]; fix = set(map(tuple, A[A.order == "first piece stays"][["data", "layer", "position", "from", "to"]].to_numpy())); top = [x for s in SIDES for l in LAYERS for _, x in A[(A.data == s) & (A.layer == l) & (A.order == "finished")].sort_values("low", ascending=False)[:10].iterrows()]; To = pd.DataFrame([{"data": r.data, "layer": N[r.layer], "position": r.position, "pair": f"{r['from']} → {r.to}", "times": str(r.times), "players": str(r.players), "shuffled": f1(r.shuffled), "real / shuffled": rg(r.ratio, r.low, r.high), "also when the first piece stays": "yes" if (r.data, r.layer, r.position, r["from"], r.to) in fix else "no"} for r in top])
    slow = set(pd.read_csv(load_config()["paths"]["out"] / "reports/angle/v1_final/types.csv").pipe(lambda t: t[t["mostly slow"].astype(str).isin(["True", "yes", "1"])]).type); an = A[(A.layer == "angle") & (A.order == "finished") & (A.data == "games")]; sl = an["from"].isin(slow) | an.to.isin(slow); t20 = an.sort_values("low", ascending=False)[:20].index; same = A[(A.layer == "layer4") & (A.order == "finished") & (A.data == "games")]; same = same[same["from"] == same.to]
    r = lambda s, l, o="finished": f"{z(s, l, more, o)} of {z(s, l, 'kinds with 10 players', o)} pairs ({f1(z(s, l, luck, o))} by luck)"
    (od / "D11/report.md").write_text(f"""# D11: which type follows which?

{TOP}
Neighboring finished pieces in the same layer and play, against 200 shuffles of the order inside the play. **Rising and falling speed pieces are shuffled separately,** because the cuts always alternate between them. A pair is reported when at least 10 players have it and it comes more often than in 97.5% of the shuffles. Counts are over the 6 positions, so the same pair can count at more than one.

## Plain answer

**There is order in every layer, but in games path's order is only its first piece, and most of speed's is too.** Pairs that come more often than shuffled, games:

- **Path:** {r('games', 'path')}. With the first piece kept in place: {r('games', 'path', 'first piece stays')}. So path shows that some types start plays, not that one type leads to another.
- **Speed:** {r('games', 'speed')}. First piece kept: {r('games', 'speed', 'first piece stays')}. Some real order is left after the start.
- **Angle:** {r('games', 'angle')}. First piece kept: {r('games', 'angle', 'first piece stays')}. {sl.sum()} of the {len(an)} pairs have a mostly slow type in them, and {sl[t20].sum()} of the 20 drawn ones. Those are turns at under about 1 yd/s, where direction is shaky.
- **Layer 4:** {r('games', 'layer4')}. Neighbors are much more alike than in shuffled order (gap {f1(q('games', 'layer4')['gap to the next piece'], 2)} against {f1(q('games', 'layer4').shuffled, 2)}). That is mostly because movement is smooth: a 0.4 s piece looks like the next one.

**The combine keeps more order after the first piece:** path {r('combine', 'path', 'first piece stays')}, speed {r('combine', 'speed', 'first piece stays')}. Drills have a fixed order, and all drills are in one table here, so this is probably the drill.

**Are neighbors alike?** Only in layer 4. In speed they are barely closer than shuffled ({f1(q('games', 'speed')['minus shuffled'], 2)} in games), in path there is no difference ({rg(*q('games', 'path')[['minus shuffled', 'low', 'high']], 2)}). In angle they are a bit farther apart (+{f1(q('games', 'angle')['minus shuffled'], 2)} squares in games, +{f1(q('combine', 'angle')['minus shuffled'], 2)} in the combine), partly because two alike neighbors would often not have been cut.

**Path is thin:** {z('games', 'path', 'pairs in all'):,} pairs in games, because 61% of plays have 0 or 1 finished piece. With last pieces it is {z('games', 'path', 'pairs in all', 'with last pieces'):,} pairs and {r('games', 'path', 'with last pieces')}, but a last piece ends because the play did, so its type says something about where it is.

## All positions

{md(pd.DataFrame(T))}

- Gaps: path in % of the length, speed in limits (1 = the limit), angle in squares, layer 4 in its own distance. Don't compare layers.

## By position, finished pieces

Pairs more often than shuffled, of those with 10 players (would pass by luck).

{md(Pz)}

## By moment, finished pieces

The time of the border between the two pieces. In a shuffled play the borders move with the lengths of the pieces.

{md(Mo)}

- "Later" can have more pairs than "all" for path, because a type that starts plays is then compared at one time only.

## The 10 clearest pairs per layer

Ordered by the low end of the range. The 20 clearest are drawn in `pairs_games_*.png` and `pairs_combine_*.png`.

{md(To)}

## Choices not in your request

- **First piece kept in place,** as a second kind of shuffling, because every play starts from almost standing still.
- "Would pass by luck" = the same test with 40 of the shuffles in the place of the real order.
- Rising = the piece ends faster than it starts.
- Pairs that come less often than shuffled are only in `pairs.csv`.

{CHECK} All numbers: `pairs.csv`, `summary.csv`, `gaps.csv`.
""")


def d13(od):
    B, W, M = (pd.read_csv(od / f"D13/{f}.csv") for f in ("boundaries", "who_agrees", "moves_summary")); g = lambda s, v="corner", w=2, a="2 of 3 layers", p="all": B[(B.data == s) & (B["path cut"] == v) & (B["within, frames"] == w) & (B.agree == a) & (B.position == p)].iloc[0]; m = lambda s, v="corner", w=2, p="all": M[(M.data == s) & (M["path cut"] == v) & (M["within, frames"] == w) & (M.position == p)].iloc[0]; three = "all 3 layers"; X = pd.read_csv(od / "D13/pairs_of_layers.csv"); x = lambda s, l, v="corner", w=1, p="all": X[(X.data == s) & (X["path cut"] == v) & (X["within, frames"] == w) & (X.layers == l) & (X.position == p)].iloc[0]; xs = lambda s, l, **k: f"{f1(x(s, l, **k)['per play'], 2)} against {f1(x(s, l, **k)['same clock'], 2)}"; xt = pd.DataFrame([{"data": r.data, "path cut": r["path cut"], "within": f"{r['within, frames']} frame{'s' * (r['within, frames'] > 1)}", "layers": r.layers, "per play": f1(r["per play"], 2), "other players, same clock": f1(r["same clock"], 2), "slid": f1(r.slid, 2), "minus same clock": rg(r["minus same clock"], r["minus same clock, low"], r["minus same clock, high"], 2)} for _, r in X[X.position == "all"].sort_values(["data", "path cut", "within, frames"], ascending=[False, True, True], kind="stable").iterrows()]); sh = pd.read_parquet(od / "D13/moves.parquet").query("version == 'corner' and within == 2 and not ends_with_play"); sh = 100 * (sh.frames <= 5).groupby(sh.data).mean()
    tab = lambda q: pd.DataFrame([{"data": r.data, "path cut": r["path cut"], "within": f"{r['within, frames']} frame{'s' * (r['within, frames'] > 1)}", "agree": r.agree, "position": r.position, "per play": rg(r["per play"], r.low, r.high, 2), "other players, same clock": f1(r["same clock"], 2), "slid": f1(r.slid, 2), "minus same clock": rg(r["minus same clock"], r["minus same clock, low"], r["minus same clock, high"], 2), "minus slid": rg(r["minus slid"], r["minus slid, low"], r["minus slid, high"], 2), "per 10 s": f1(r["per 10 s"], 2), "plays with none, %": f1(r["plays with none, %"], 0), "share of moments, %": f1(r["share of moments, %"])} for _, r in q.iterrows()])
    mv = pd.DataFrame([{"data": r.data, "path cut": r["path cut"], "within": f"{r['within, frames']} frame{'s' * (r['within, frames'] > 1)}", "position": r.position, "moves per play": f1(r["moves per play"], 2), "plays with 1 move, %": f1(r["plays with 1 move, %"], 0), "finished moves": f"{int(r['finished moves']):,}", "middle length, s (10% to 90%)": f"{r['middle length, s']:.1f} ({r['10%, s']:.1f} to {r['90%, s']:.1f})", **{f"{N[l]} pieces": f1(r[f"{l} pieces"]) for l in LAYERS}, "last moves, middle length, s": f1(r["last moves, middle length, s"])} for _, r in M.sort_values(["path cut", "within, frames", "data"], ascending=[True, False, False], kind="stable").iterrows() if r.position == "all" or (r["path cut"] == "corner" and r["within, frames"] == 2)])
    we = W[W.position == "all"].drop(columns="position").copy(); we[["path", "speed", "angle", "path and speed", "path and angle", "speed and angle", "all 3"]] = we[["path", "speed", "angle", "path and speed", "path and angle", "speed and angle", "all 3"]].map(f1); we["moments"] = we.moments.map("{:,}".format); allp = B[B.position == "all"].sort_values(["data", "path cut", "within, frames"], ascending=[False, True, False], kind="stable"); byp = B[(B.position != "all") & (B["path cut"] == "corner") & (B["within, frames"] == 2)].sort_values(["data", "agree"], ascending=[False, True], kind="stable"); c = lambda s, **k: rg(*g(s, **k)[["minus same clock", "minus same clock, low", "minus same clock, high"]], 2)
    (od / "D13/report.md").write_text(f"""# D13: where the layers cut together

{TOP}
**Agreed = 2 of 3 layers.** The three are path (each cut moved back to its corner), speed and angle. Layer 4 doesn't count, because it has a border every 4 frames. The saved path cut is beside the corner version in the tables. Cuts within 2 frames unless a table says 1.

## Plain answer

**As a whole, the layers cut together (2 of 3) more often than when they are slid, but not more than the clock alone gives. Only path at its corner with speed clearly beats the clock. So 2 of 3 layers agreeing is not by itself a sign of a move boundary.**

- **Games: {f1(g('games')['per play'], 2)} agreed boundaries (2 of 3 layers) per play.** Slid layers give {f1(g('games').slid, 2)}. Path, speed and angle taken from three different players on the same clock give {f1(g('games')['same clock'], 2)}. The difference is {c('games')}.
- **Combine: {f1(g('combine')['per play'], 2)} per rep.** Slid {f1(g('combine').slid, 2)}, same clock in the same drill {f1(g('combine')['same clock'], 2)}. Difference {c('combine')}.
- **Why:** cuts of all three layers bunch up at the same times after the snap. Two layers then meet often without having to do with each other.
- **The total hides two opposite things** (within 1 frame, real against same clock, per play in games):
  - **Path corner and speed meet more often:** {xs('games', 'path and speed')}. Combine: {xs('combine', 'path and speed')}. So he often changes between slowing down and speeding up right at the corner.
  - **Path corner and angle meet less often:** {xs('games', 'path and angle')}. Combine: {xs('combine', 'path and angle')}. That is the cutting rules: angle cuts where a turn starts and ends, and the corner is in between.
  - **Speed and angle meet about as often as the clock gives:** {xs('games', 'speed and angle')}. Combine: {xs('combine', 'speed and angle')}.
- **All 3 layers:** rare, {f1(g('games', a=three)['per play'], 2)} per play in games and {f1(g('combine', a=three)['per play'], 2)} in the combine. {f1(g('games', a=three)['share of moments, %'])} and {f1(g('combine', a=three)['share of moments, %'])}% of all moments, as known from before. More than slid ({f1(g('games', a=three).slid, 2)} and {f1(g('combine', a=three).slid, 2)}), but hardly more than the same clock ({c('games', a=three)} and {c('combine', a=three)}).

**Corner against saved path cut**
- **The corner makes all 3 layers meet more often:** {f1(g('games', a=three)['per play'], 2)} against {f1(g('games', 'saved', a=three)['per play'], 2)} per play in games, {f1(g('combine', a=three)['per play'], 2)} against {f1(g('combine', 'saved', a=three)['per play'], 2)} in the combine.
- **For 2 of 3 layers, the saved cut agrees more,** {f1(g('games', 'saved')['per play'], 2)} in games, and is above the same clock ({c('games', v='saved')}). Path and angle then meet in {f1(W[(W.data == 'games') & (W['path cut'] == 'saved') & (W['within, frames'] == 2) & (W.position == 'all')]['path and angle'].iloc[0])}% of moments, against {f1(W[(W.data == 'games') & (W['path cut'] == 'corner') & (W['within, frames'] == 2) & (W.position == 'all')]['path and angle'].iloc[0])}% at the corner. A saved path cut comes after a bend, and angle also cuts where a bend ends. So this is probably the cutting rule and not the player.

**Moves (from one agreed boundary to the next, 2 of 3 layers)**
- **{f1(m('games')['moves per play'])} per play in games and {f1(m('combine')['moves per play'])} in the combine.** {f1(m('games')['plays with 1 move, %'], 0)} and {f1(m('combine')['plays with 1 move, %'], 0)}% have no agreed boundary, so the whole play is one move.
- **A finished move lasts {m('games')['middle length, s']:.1f} s in games** (middle, 80% between {m('games')['10%, s']:.1f} and {m('games')['90%, s']:.1f}) and {m('combine')['middle length, s']:.1f} s in the combine. In games it holds about {f1(m('games')['path pieces'])} path, {f1(m('games')['speed pieces'])} speed, {f1(m('games')['angle pieces'])} angle and {f1(m('games')['layer4 pieces'])} layer 4 pieces.
- **One turn can make two boundaries,** at its start and its end, with a very short move between them. {f1(sh['games'], 0)}% of finished moves in games and {f1(sh['combine'], 0)}% in the combine last 0.5 s or less.

**Corner rule:** tested first on paths with a known answer: a right angle, out and back, a 45-degree corner, two corners, a corner after a stop, and a straight line. Every cut came back to the corner (within 0.35 yd and 1 frame, 0.5 yd with two corners).

![](boundaries.png)

## Agreed boundaries, all positions

"2 of 3 layers" also counts moments with all 3.

{md(tab(allp).drop(columns="position"))}

## By position, path at its corner, within 2 frames

{md(tab(byp).drop(columns=["path cut", "within"]))}

## Which layers meet

Share of all moments with a cut, %. Agreed (2 of 3 layers) = the last four together.

{md(we)}

## Each pair of layers against luck

A moment with all 3 layers counts for each pair.

{md(xt)}

## Moves, from agreed boundaries (2 of 3 layers)

{md(mv)}

- Every move with its four type strings: `moves.parquet`. Last moves end because the play did.

## Drawings

`plays_games_*.png` and `plays_combine_*.png`: 6 random plays per position, with the agreed boundaries (2 of 3 layers) on the path and on the four strips.

## Choices not in your request

- **"Other players, same clock"** as a second kind of luck: path, speed and angle from three different players at the same position (same drill in the combine), with plays of nearly the same length. In the combine this also keeps what a drill makes everyone do at the same time. {100 * pd.read_parquet(od / 'D13/per_play.parquet', columns=['data', 'clock_two']).query("data == 'combine'").clock_two.isna().mean():.1f}% of reps have too few partners and are left out of it, together with that player's other reps.
- Slid layers: every two at least a quarter of the play apart, 50 times. Same clock: 20 times.
- The first cut of a moment opens it. Cuts within 1 or 2 frames after it belong to it. One layer cutting twice isn't agreement.
- A boundary is the average frame of its cuts. A piece belongs to a move if at least half of it lies inside, or else the piece at the move's middle does.
- Luck per pair of layers is added after seeing the drawings.
- The drawings are pictures, not the viewer.

{CHECK}
""")


def main():
    od = out_dir(load_config(), "reports", "phase2"); c8(od); c9(od); d11(od); d13(od)


if __name__ == "__main__":
    main()
