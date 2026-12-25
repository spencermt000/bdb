"""Phase 2: the reports of A4, A1 and A2 from the saved tables.    .venv/bin/python -m p1.phase2_rows_report [A4 A1 A2]"""
import json
import re
import sys

import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .phase2_rows import FULL, LAYERS, PAST, POSITIONS, SETS, SIDES, flags

TOP = "Explore only: no layer changed, nothing locked, nothing committed, no winner picked. Development players only, without LB and the 60 plays to mark. Settings and changes along the way are in `LOG.md`.\n"
f1 = lambda v: "" if pd.isna(v) else f"{v:.1f}".replace("-0.0", "0.0")
md = lambda d: d.to_markdown(index=False, disable_numparse=True)
ND = "fill B, no direction"
FILLS = ("fill A", "fill B", "fill A and B", "past only")
NICE = {"layer4": "layer 4"}


def names(cs):
    """Short names of columns; numbered ones as a range."""
    g = {}
    for c in cs: m = re.match(r"(.*?)(\d+)$", c) if c not in ("layer4",) else None; g.setdefault(m[1] if m else c, []).append(int(m[2]) if m else None)
    tidy = lambda s: s.replace("_from_his_own_way", "").replace("_from_his_first_direction", "").replace("layer4", "layer 4").replace("position", "place in piece").replace("_", " ").strip(); return ", ".join(tidy(k) + (f" {min(v)} to {max(v)}" if v[0] is not None and len(v) > 1 else f" {v[0]}" if v[0] is not None else "") for k, v in g.items())


def columns_of(row, side, blocks=LAYERS):
    """The columns of a row, without reading the frames."""
    s = json.loads((out_dir(load_config(), "reports", "phase2") / "scaling.json").read_text()); out = "combine_" if side == "games" else "games_"; use = lambda f: [c for l in blocks for c, q in s[f][l].items() if q["weight"] > 0]
    c = list(PAST) if row == "past only" else [c for c in use("fill_a") if c.endswith(("_position", "_log_frames"))] if row == "positions and lengths" else use("fill_a") if row == "fill A" else use("fill_b") if row == "fill B" else [c for c in use("fill_b") if "direction" not in c] if row == ND else list(dict.fromkeys(use("fill_a") + use("fill_b"))) if row == "fill A and B" else []
    return [x for x in c if not x.startswith(out) and f"_{out}" not in x and not (side == "combine" and x == "past_direction")]


def marked(row, side, frames, blocks=LAYERS, long=False):
    c = columns_of(row, side, blocks); m = [x for x in c if x in flags(side, frames)]; return f"{len(m)} of {len(c)}" + (f": {names(m)}" if long and m else "")


def a4(od):
    B, C = pd.read_csv(od / "A4/blocks.csv"), pd.read_csv(od / "A4/columns.csv"); b = lambda f, k, c="explained, both, %", s=SETS[0]: B[(B.frames == s) & (B.row == f) & (B.block == k)][c].iloc[0]; g = lambda c, k="explained, both, %", s=SETS[0]: C[(C.frames == s) & (C.column == c)][k].iloc[0]; T = []
    for s in SETS:
        for _, r in B[B.frames == s].iterrows(): T.append({"frames": s, "row": r.row, "block": NICE.get(r.block, r.block), "time, position, side": f1(r["explained, both, %"]), "position and side alone": f1(r["position alone, both, %"]), "games": f1(r["explained, games, %"]), "combine": f1(r["explained, combine, %"]), "WR and TE: time and position": f1(r["time and position, route frames, %"]), "with route": f1(r["with route, %"]), "combine: time and position": f1(r["time and position, drill frames, %"]), "with drill": f1(r["with drill, %"]), "flagged, games / combine": f"{r['flagged, games']} / {r['flagged, combine']} of {r['columns']}"})
    F = [{"frames": s, "side": d, "flagged columns": names([c for c in C[C.frames == s].column if c in flags(d, s) and not (("games_" in c or c == "past_direction") if d == "combine" else "combine_" in c)])} for s in SETS for d in SIDES]; q = C[(C.frames == SETS[0]) & ~C.column.str.contains(r"_a\d|shape|so_far_\d")]; one = pd.DataFrame({"column": [names([c]) for c in q.column], "in": q["in"], "time, position, side (range)": [f"{a:.1f} ({l:.1f} to {h:.1f})" for a, l, h in zip(q["explained, both, %"], q["low, both"], q["high, both"])], "position and side alone": q["position alone, both, %"].map(f1), "games": q["explained, games, %"].map(f1), "combine": q["explained, combine, %"].map(f1), "with route": q["with route, %"].map(f1), "with drill": q["with drill, %"].map(f1), "flag": np.where(q["flag, games"] & q["flag, combine"], "both", np.where(q["flag, games"], "games", np.where(q["flag, combine"], "combine", "")))})
    (od / "A4/report.md").write_text(f"""# A4: how much of the frame row is just the clock

{TOP}
## Plain answer

**About a third of the full row, and half of the past-only row, is only time since the snap, position and side.** The numbers are the share of the spread explained, for players not learned from. Frames with no cut-off layer.

- **Fill A (the types' averages): {b('fill A', 'whole row'):.0f}%.** By block: path {b('fill A', 'path'):.0f}, speed {b('fill A', 'speed'):.0f}, angle {b('fill A', 'angle'):.0f}, layer 4 {b('fill A', 'layer4'):.0f}%.
- **Fill B (his own numbers): {b('fill B', 'whole row'):.0f}%.** Path {b('fill B', 'path'):.0f}, speed {b('fill B', 'speed'):.0f}, angle {b('fill B', 'angle'):.0f}, layer 4 {b('fill B', 'layer4'):.0f}%.
- **Past-only: {b('past only', 'past only'):.0f}%.** Yards so far {g('past_yards'):.0f}% and max speed so far {g('past_max_speed'):.0f}% are nearly a clock by themselves.
- **Layer 4's high number is mostly by design.** Its place in the piece repeats every 4 frames, so the clock knows it completely, and that one column is half of its block. Its type numbers alone are at {C[(C.frames == SETS[0]) & C.column.str.match('layer4_a')]['explained, both, %'].mean():.0f}% on average.
- **Direction in games is flagged because of position, not time:** {g('games_direction_from_his_own_way'):.0f}% with time, {g('games_direction_from_his_own_way', 'position alone, both, %'):.0f}% from position alone. Offense and defense simply run different ways.
- **The drill adds a lot, the route little.** With the drill the full row goes from {b('fill B', 'whole row', 'time and position, drill frames, %'):.0f} to {b('fill B', 'whole row', 'with drill, %'):.0f}% (fill B). With the route, for WR and TE, from {b('fill B', 'whole row', 'time and position, route frames, %'):.0f} to {b('fill B', 'whole row', 'with route, %'):.0f}%.

**The rest, about two thirds of the full row, is not the clock.** That doesn't mean it is useful: it can also be noise. A1 and A2 look at that.

![](columns.png)

## Flagged columns (above 50%)

Flagged over both sides together, or inside that side. Every table in A1 and A2 marks these.

{md(pd.DataFrame(F))}

- "path shape x 2 to 20" is his own path so far. It is all zeros until he has traveled 1 yd, so it mostly shows whether he has started.
- Many flagged columns are just above the line (path shape about 52%, speed so far about 51%). The line is yours, not a natural border.

## Per block

A block's number is the average over its columns, with the weights they have in the distance.

{md(pd.DataFrame(T))}

- The route and drill numbers are on the same frames as the number before them.

## Per column, frames with no cut-off layer

Without the numbered columns (average shapes and curves, his shape and speed so far). Those are in `columns.csv`.

{md(one)}

## Choices not in your request

- Prediction = the average of the other players at the same frame, position and side, leaning on nearby frames where there are few. At late frames that almost nobody reaches it leans too far toward the average over all times. Yards so far in games come out 2 points low ({g('past_yards', 'explained, games, %'):.1f}, plain averages give 86.3). At most 0.3 points for the other 15 numbers checked, and no flag changes.
- I also show position and side without time, because position alone causes some flags.
- A column is also flagged when it is over 50% inside one side only.
- Path yards are in the table but not in the distance (weight 0).

All numbers: `columns.csv`, `blocks.csv`.
""")


def a2(od):
    A = pd.read_csv(od / "A2/agreement.csv"); G = lambda s, r, f, b=None, fr=SETS[0], p="all": A[(A.data == s) & (A.row == r) & (A.block == (b or {"past only": "past only"}.get(r, "all four" if r in FILLS else "luck"))) & (A.factor == f) & (A.frames == fr) & (A.position == p)].iloc[0]; v = lambda *a, **k: G(*a, **k).value; full = lambda r: "past only" if r == "past only" else "all four"
    dif = lambda r, h, n=1: "" if pd.isna(r[f"minus {h}"]) else f"{r[f'minus {h}']:.{n}f} ({r[f'minus {h}, low']:.{n}f} to {r[f'minus {h}, high']:.{n}f})"
    rng = lambda r: f"{r['minus same time']:.1f} points, range {r['minus same time, low']:.1f} to {r['minus same time, high']:.1f}"
    main = [("games", "position"), ("games", "moment"), ("games", "route"), ("combine", "position"), ("combine", "moment"), ("combine", "drill")]; T, Bk, Pz, Ou = [], [], [], []
    for fr in SETS:
        for s, f in main:
            T.append({"frames": fr, "data": s, "factor": f, **{r: f1(v(s, r, f, fr=fr)) for r in FILLS}, "random": f1(v(s, "random", f, fr=fr)), "same time": f1(v(s, "same time", f, fr=fr)), "same time and position": "" if f == "position" else f1(v(s, "same time and position", f, fr=fr)), "fill A and B minus same time": dif(G(s, "fill A and B", f, fr=fr), "same time"), "past only minus same time": dif(G(s, "past only", f, fr=fr), "same time")})
        for f in ("target", "target, plays with a yes", "separation at the throw", "pressure allowed", "pressure allowed, plays with a yes", "expected points added"): n = 2 if f.startswith(("sep", "exp")) else 1; Ou.append({"frames": fr, "outcome": f, "asked": f"{G('games', 'fill B', f, fr=fr).asked:,}", "same time": f"{v('games', 'same time', f, fr=fr):.{n}f}", **{f"{r}, minus same time": dif(G("games", r, f, fr=fr), "same time", n) for r in FILLS}})
    for s in SIDES:
        for b in ("all four", *LAYERS):
            for r in FULL: Bk.append({"data": s, "block": NICE.get(b, b), "row": r, **{f: f1(v(s, r, f, b=b)) for _, f in main if (_ == s)}, "route or drill": f1(v(s, r, "route" if s == "games" else "drill", b=b)), "different plays among the 20": f1(G(s, r, "position", b=b)["plays among the 20"]), "marked columns": marked(r, s, SETS[0], LAYERS if b == "all four" else (b,))})
        Bk.append({"data": s, "block": "past only", "row": "past only", **{f: f1(v(s, "past only", f)) for _, f in main if _ == s}, "route or drill": f1(v(s, "past only", "route" if s == "games" else "drill")), "different plays among the 20": f1(G(s, "past only", "position")["plays among the 20"]), "marked columns": marked("past only", s, SETS[0])})
    Bk = pd.DataFrame(Bk)[["data", "block", "row", "position", "moment", "route or drill", "different plays among the 20", "marked columns"]]
    for s in SIDES:
        for f in ("position", "moment", "route" if s == "games" else "drill"):
            for p in POSITIONS:
                if f == "route" and p not in ("WR", "TE"): continue
                Pz.append({"data": s, "factor": f, "position": p, **{r: f1(v(s, r, f, p=p)) for r in FILLS}, "random": f1(v(s, "random", f, p=p)), "same time": f1(v(s, "same time", f, p=p)), "same time and position": "" if f == "position" else f1(v(s, "same time and position", f, p=p))})
    mk = pd.DataFrame([{"frames": fr, "data": s, "row": r, "marked columns": marked(r, s, fr, long=True)} for fr in SETS for s in SIDES for r in FILLS]); ty, py = (G("games", r, "target, plays with a yes") for r in ("fill A and B", "past only")); ta, pa = (G("games", r, "pressure allowed, plays with a yes") for r in ("fill A and B", "past only"))
    (od / "A2/report.md").write_text(f"""# A2: do nearest moments share position, moment, route, drill and outcome?

{TOP}
For 2,000 random frames per position and side, the 20 nearest frames of other players. All numbers are for frames with no cut-off layer unless a table says otherwise.

## Plain answer

**Yes for drill, route and position, far more than the clock gives. For outcomes, only a little.**

- **Drill:** {v('combine', 'fill A and B', 'drill'):.0f}% of the nearest frames are from the same drill with fill A and B, {v('combine', 'past only', 'drill'):.0f}% with the past-only row. Frames from the same time: {v('combine', 'same time', 'drill'):.0f}%. Same time and same position: {v('combine', 'same time and position', 'drill'):.0f}%.
- **Route (WR and TE, before the throw):** {v('games', 'fill A and B', 'route'):.0f}% and {v('games', 'past only', 'route'):.0f}%, against {v('games', 'same time', 'route'):.0f}% at the same time and {v('games', 'same time and position', 'route'):.0f}% at the same time and position. Better than luck, but still about 3 of 4 neighbors ran another route.
- **Position:** {v('games', 'fill A and B', 'position'):.0f}% in games and {v('combine', 'fill A and B', 'position'):.0f}% in the combine, against {v('games', 'same time', 'position'):.0f} and {v('combine', 'same time', 'position'):.0f}%.
- **Moment:** nearest frames are usually from the same part of the play ({v('games', 'fill A and B', 'moment'):.0f} and {v('combine', 'fill A and B', 'moment'):.0f}%, random {v('games', 'random', 'moment'):.0f} and {v('combine', 'random', 'moment'):.0f}%). That is the clock inside the row, not a finding. The time-matched frames are higher by design.
- **His own numbers against type averages:** fill B agrees more than fill A on every one of these. The largest gap is position in games ({v('games', 'fill B', 'position'):.0f} against {v('games', 'fill A', 'position'):.0f}%). Fill A has no direction and fill B does, so part of that gap is direction, not how he did the type.
- **The four together beat each layer alone** for drill and route, with every fill. For position in games, layer 4 alone with fill B ({v('games', 'fill B', 'position', b='layer4'):.0f}%) comes close to all four ({v('games', 'fill B', 'position'):.0f}%).

**Outcomes**
- **Targets:** when a WR or TE was targeted, {ty.value:.0f}% of his nearest frames were from targeted plays too, against {v('games', 'same time', 'target, plays with a yes'):.0f}% at the same time (difference {rng(ty)}, past-only {rng(py)}).
- **Pressure allowed:** {ta.value:.0f} against {v('games', 'same time', 'pressure allowed, plays with a yes'):.0f}% (difference {rng(ta)}, past-only {rng(pa)}). Only {ta.asked:.0f} asked frames had a yes.
- **Separation and expected points added:** neighbors are closer by {-G('games', 'fill A and B', 'separation at the throw')['minus same time']:.2f} yd and {-G('games', 'fill A and B', 'expected points added')['minus same time']:.2f} points. Real, and too small to use.
- Some of this can simply be the route: similar routes get similar targets. It wasn't matched on route here. In frames with a cut-off layer, the gains for plays with a yes are mostly no longer clear.

![](agreement.png)

## Agreement, all four layers together

Share of the 20 nearest frames that agree, %.

{md(pd.DataFrame(T))}

## By block, no cut-off layer

{md(Bk)}

- "Marked columns" = columns the clock explains for more than half (A4).
- With fill A, one layer alone often has many frames at exactly the same distance (all frames of a type at the same place). Ties are broken at random.

## By position, no cut-off layer

{md(pd.DataFrame(Pz))}

- Positions with few frames (TE and EDGE) have few frames of their own to be found, so compare them with their own luck, not with other positions.

## Outcomes, games

Yes/no outcomes: share that agrees, %, and for plays with a yes, the share of neighbors with a yes. Separation (yards) and expected points: average difference, so **below 0 means closer than luck.** Differences with ranges.

{md(pd.DataFrame(Ou))}

- Target and separation: WR and TE before the throw. Pressure allowed: OL, before the throw or no throw. Expected points belong to the whole play.
- Many differences are tested here, so a few just past 0 can be luck.

## Columns marked by the clock

{md(mk)}

## Drawings

One page per position and side: 6 random moments with their nearest ones from 5 different plays, each with its path and the four strips. `moments_*_fill_A_and_B.png` and `moments_*_past_only.png`.

## Choices not in your request

- Never a neighbor from the same play, because teammates share the play's outcome.
- "Same time and position" as a third kind of luck, because drills and routes belong to positions.
- O1 isn't decided, so the outcomes here are only for this table: target, separation, pressure allowed and expected points. Sacks and tackles for loss are too rare.
- For route, target and pressure, neighbors are searched only among frames where that is known.
- Still and held frames stay in. Blanks count as the average.
- The 20 nearest can hold several frames of one play. The table by block shows from how many different plays they come.

All numbers: `agreement.csv`. The neighbors: `found.npz`.
""")


def a1(od):
    T, D = pd.read_csv(od / "A1/scores.csv"), pd.read_csv(od / "A1/differences.csv"); g = lambda s, q, r, c="guessed right, %", fr=SETS[0], p="all": T[(T.data == s) & (T.guessed == q) & (T.row == r) & (T.frames == fr) & (T.position == p)][c].iloc[0]; qs = [("games", "position"), ("games", "moment"), ("games", "route"), ("combine", "position"), ("combine", "moment"), ("combine", "drill")]; slid = [(s, q) for s in SIDES for q in ("real or slid", "real or slid, without layer 4")]; rows = ["fill A", ND, "fill B", "fill A and B", "past only", "positions and lengths", "time since snap alone"]
    def d(s, q, r, m="fill A", fr=SETS[0], c="right", p="all"):
        z = D[(D.data == s) & (D.guessed == q) & (D.row == r) & (D.minus == m) & (D.frames == fr) & (D.position == p)]
        if not len(z): return ""
        z = z.iloc[0]; a = ("guessed right, points", "right, low", "right, high") if c == "right" else ("uncertainty gone, points", "low", "high"); return f"{z[a[0]]:.1f} ({z[a[1]]:.1f} to {z[a[2]]:.1f})"
    def cell(s, q, r, fr):
        z = T[(T.data == s) & (T.guessed == q) & (T.row == r) & (T.frames == fr) & (T.position == "all")]; return "" if not len(z) else f"{z['guessed right, %'].iloc[0]:.1f} / {z['uncertainty gone, %'].iloc[0]:.1f}"
    M = pd.DataFrame([{"frames": fr, "data": s, "guessed": q, **{r: cell(s, q, r, fr) for r in rows}, "always the most common": f1(g(s, q, "fill A", "always the most common, %", fr))} for fr in SETS for s, q in qs + slid]); W = pd.DataFrame([{"frames": fr, "data": s, "guessed": q, "fill B without direction, minus fill A": d(s, q, ND, fr=fr), "fill B minus fill A": d(s, q, "fill B", fr=fr), "both minus fill A": d(s, q, "fill A and B", fr=fr), "past only minus fill A": d(s, q, "past only", fr=fr), "past only minus time alone": d(s, q, "past only", "time since snap alone", fr), "fill A minus positions and lengths": d(s, q, "fill A", "positions and lengths", fr)} for fr in SETS for s, q in qs + slid]); P = pd.DataFrame([{"data": s, "guessed": q, "position": p, **{r: f1(g(s, q, r, p=p)) for r in FILLS}, "fill B minus fill A": d(s, q, "fill B", p=p)} for s, q in qs + [(s, "real or slid") for s in SIDES] for p in sorted(T[(T.data == s) & (T.guessed == q) & (T.position != "all")].position.unique())]); mk = pd.DataFrame([{"frames": fr, "data": s, "row": r, "marked columns": marked(r, s, fr, long=True)} for fr in SETS for s in SIDES for r in (*FILLS, ND, "positions and lengths")])
    M, W = (z.rename(columns=lambda c: c.replace("positions and lengths", "place in piece and length")) for z in (M, W)); mk["row"] = mk.row.replace("positions and lengths", "place in piece and length")
    (od / "A1/report.md").write_text(a1_text(g, d, M, W, P, mk))


def a1_text(g, d, M, W, P, mk):
    r = lambda s, q, x: f"{g(s, q, x):.0f}"; o = "place in piece and length"
    return f"""# A1: his own numbers against type averages

{TOP}
Fill A = which types he is in (their averages). Fill B = his own numbers. Both also have the place in the piece and its length. Everything is guessed from one frame, for players not learned from.

## Plain answer

**His own numbers beat the type averages, but most of that is direction, which fill A doesn't have.** Frames with no cut-off layer, % guessed right:

| | fill A | fill B without direction | fill B | both | past-only |
|:--|:--|:--|:--|:--|:--|
""" + "\n".join(f"| {q}, {s} | " + " | ".join(f1(g(s, q, x)) for x in ("fill A", ND, "fill B", "fill A and B", "past only")) + " |" for s, q in (("games", "position"), ("games", "route"), ("combine", "position"), ("combine", "drill"))) + f"""

- **Position in games is the one clear gain without direction:** {d("games", "position", ND)} points over fill A. With direction it is {d("games", "position", "fill B")}.
- **Route:** fill B is {d("games", "route", "fill B")} points better than fill A, and without direction there is no clear difference ({d("games", "route", ND)}).
- **In the combine, how he did it adds almost nothing by itself:** position {d("combine", "position", ND)} and drill {d("combine", "drill", ND)} points, without direction.
- **For drills the two fills know different things.** Both together are {d("combine", "drill", "fill A and B")} points better than fill A alone. In games, both together do about as well as fill B alone.
- **So "performance within a type" is worth little at the level of one frame,** except for position in games. This doesn't test whether it is steady for a player. That is C8 and E16.

**Past-only row:** {r("games", "position", "past only")}% for position in games, better than fill A, because it has direction. For route ({r("games", "route", "past only")}%) and drill ({r("combine", "drill", "past only")}%) it is far behind both fills. The full row knows how long each piece will last and which type it ends up as, so part of its lead comes from later frames. **Place in piece and length alone, without any type, already get {r("games", "route", "positions and lengths")}% for route and {r("combine", "drill", "positions and lengths")}% for drill.**

**Time alone is not enough:** {r("games", "position", "time since snap alone")}% for position and {r("games", "route", "time since snap alone")}% for route, the same as always guessing the most common one. Moment is over 90% with every row, but that is only the clock inside the row.

**Real or slid layers:** the four layers clearly belong together. Real frames are told from slid ones {r("games", "real or slid", "fill A")}% (fill A) and {r("games", "real or slid", "fill B")}% (fill B) of the time in games, {r("combine", "real or slid", "fill A")} and {r("combine", "real or slid", "fill B")}% in the combine. 50% is chance.
- Fill B's lead is mostly the same thing measured twice (speed and direction are in layer 4 too). Without layer 4 the lead is {d("games", "real or slid, without layer 4", "fill B")} points in games and {d("combine", "real or slid, without layer 4", "fill B")} in the combine.
- Place in piece and length alone reach {r("games", "real or slid", "positions and lengths")}%, because all layers start together at the snap.
- The past-only {r("games", "real or slid", "past only")}% is partly the clock: yards and max speed so far both grow with time.

**What these frames leave out:** frames with no cut-off layer are 53% of all, and only 0.8% of them come from the last fifth of plays. The tables below also have the cut-off frames and all frames. Without direction, his own numbers do help for drills there: {d("combine", "drill", ND, fr=SETS[1])} points in frames with a cut-off layer.

![](guessed.png)

## All scores

Guessed right, % / uncertainty gone, %.

{md(M)}

## Differences

Points of guessed right, with 95% ranges.

{md(W)}

- Many differences are tested here, so a few just past 0 can be luck.

## By position, no cut-off layer

Guessed right, %.

{md(P)}

## Columns marked by the clock

Columns that time, position and side explain for more than half (A4).

{md(mk)}

## Choices not in your request

- **Fill B without direction,** added after the first results, because otherwise "how he did it" and "which way he ran" are mixed.
- "Place in piece and length" and time alone as comparisons, and real or slid also without layer 4.
- The same model for every row (gradient boosted trees). The first run made a few wildly sure and wrong guesses for drills. A penalty fixed that, picked on players that were not being scored at that moment, and all of A1 was run again.
- 5 random frames per play. Routes and drills need 10 players.
- Slid layers move only inside the stretch being tested, so each layer alone has exactly the same frames as before.

All numbers: `scores.csv`, `differences.csv`.
"""


def main():
    od = out_dir(load_config(), "reports", "phase2"); w = sys.argv[1:] or ["A4", "A1", "A2"]
    for n, f in (("A4", a4), ("A1", a1), ("A2", a2)):
        if n in w: f(od)


if __name__ == "__main__":
    main()
