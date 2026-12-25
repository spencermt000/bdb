"""v3.0 analyses 4: the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.types3_what_report     -> out/reports/v3/analyses/4_the_types/report.md"""
import pandas as pd

from .check1_setup_report import md
from .common import load_config, out_dir
from .feat3_setup import COL
from .types3_make import LAYERS

UNIT = {"1": "speed, yd/s", "7": "% of top speed", "9": "speed change, yd/s", "36": "acceleration, yd/s²", "20": "net turn, °", "34": "sideways acceleration, yd/s²", "53": "away (1) / back (-1)"}
A, B = "stronger", "stronger, draft's rule"


def main():
    od = out_dir(load_config(), "reports", "v3", "analyses", "4_the_types"); rd = lambda f: pd.read_csv(od / f"{f}.csv"); R, P, F, M, S, C = map(rd, ("types", "positions", "follows", "map", "steps", "checks")); assert not C.wrong.any(); T = R.set_index(["layer", "type"]); g = lambda l, j, c: T.at[(l, j), c]
    own = lambda l, j, v=A: g(l, j, f"on its own, {v}, % of runs"); half = lambda l, j, v=A: g(l, j, f"half-view, {v}, % of runs"); two = lambda f, l, j: f"{f(l, j):.0f} / {f(l, j, B):.0f}%"; near = lambda l, j, v=A: f"{g(l, j, f'next to a {v} one, % of windows'):.0f}% ({g(l, j, f'next to a {v} one, by luck, %'):.0f}%)"; time_ = lambda l, js: sum(g(l, j, "share of time, %") for j in js); z = lambda v, d: f"{(0. if round(v, d) == 0 else v):.{d}f}"
    def what(l):
        O = []
        for r in R[R.layer == l].to_dict("records"): O.append({"type": f"**{r['type']}**", **{UNIT[c]: z(r[f"{COL[c]}, 50%"], 0 if c in ("7", "20") else 1) for c in LAYERS[l]}, "share of time": f"{r['share of time, %']:.0f}%", "games / combine": f"{r['share of time, %, games']:.0f} / {r['share of time, %, combine']:.0f}%", "middle run, frames": f"{r['run, middle length']:.0f}", "keeps its type with noise": f"{r['keeps its type, %']:.0f}%", "almost as close to another": f"{r['almost as close to a second, %']:.0f}% (mostly {r['second type']})", "[page]": f"[{r['type']}](pages/{l}_{r['type']:02d}.png)"})
        return md(pd.DataFrame(O))
    def view(l):
        js = sorted(T.loc[l].index, key=lambda j: -(own(l, j) - half(l, j) + own(l, j, B) - half(l, j, B))); return md(pd.DataFrame([{"type": f"**{j}**" + ("*" if pd.isna(g(l, j, "types that are stronger")) else ""), "on its own": two(own, l, j), "half-view": two(half, l, j), "passed through": f"{g(l, j, 'passed through (1 or 2 frames), % of runs'):.0f}%", "next to a stronger one (luck)": near(l, j), "draft's rule": near(l, j, B)} for j in js]))
    def pos(l):
        q = P[P.layer == l]; return md(pd.DataFrame([{"type": f"**{j}**", **{f"{c}": " / ".join((lambda e: f"{e['against usual']:.1f}" + ("" if e["above luck"] else "·"))(q[(q.type == j) & (q.position == c) & (q.side == s)].iloc[0]) for s in ("games", "combine")) for c in ("WR", "TE", "DB", "EDGE", "DL", "OL")}} for j in T.loc[l].index]))
    fol = lambda l: ", ".join(f"{int(r['from'])} → {int(r.to)} {r['share, %']:.0f}% ({r['by luck, %']:.0f}%)" for _, r in F[(F.layer == l) & (F["from"] > 0) & (F.to > 0)].sort_values("share, %", ascending=False).head(8).iterrows()); far = R["gap to the fixed type"].max(); st = S.set_index("layer"); mp = M.drop_duplicates("layer").set_index("layer"); pages = lambda l: "\n\n".join(f"![{l} {j}](pages/{l}_{j:02d}.png)" for j in T.loc[l].index); sure = int(P["above luck"].sum())
    (od / "report.md").write_text(f"""# Analysis 4: what are the sliding window's types?

What does each type stand for, and which only exist because the window slides? Limit 0.75, your choice: 13 speed and 13 angle types. **Trial types**, with numbers only.

## Plain answer

- **No type exists only because the window slides.** All 26 have a fixed type that is nearly the same (largest gap {far:.2f}, the limit is 0.75). A fixed window can also start halfway a movement, so it catches half-views too.
- **A few types hold most of the time.** Speed types 1 to 4: {time_("speed", (1, 2, 3, 4)):.0f}%. Angle types 1 to 5: {time_("angle", (1, 2, 3, 4, 5)):.0f}%.
- **More often a half-view than on their own, with either rule:** speed 6, 10 and 11 ({time_("speed", (6, 10, 11)):.0f}% of the time) and angle 8, 9, 11, 12 and 13 ({time_("angle", (8, 9, 11, 12, 13)):.0f}%). For angle 11 it is close with the first rule. **Angle 12 is the clearest:** {near("angle", 12).split(" ")[0]} of its windows are next to a stronger turn, {g("angle", 12, "next to a stronger one, by luck, %"):.0f}% by luck, and only {own("angle", 12):.0f}% of its runs are on their own. For speed 10 the neighbor is no more common than luck, so there it is weak.
- **More often on their own, with either rule:** speed 8 and angle 3. Speed 1, 3 and 4 and angle 6 are too, but **they can't be half-views by this rule**, because no type is stronger.
- **Both, so phase 2 has to be careful:** angle 1 and 7 and speed 2. Angle 1 is the largest angle type: {own("angle", 1):.0f}% of its runs are on their own and {half("angle", 1):.0f}% are half-views.
- **For the rest it depends on the rule:** speed 5, 7, 9, 12 and 13, and angle 2, 4, 5 and 10. Most of these hardly turn or hardly change speed, so almost anything is "stronger" with the draft's rule (1.5 times as much), and much less is with mine (also 10° or 0.5 yd/s more).

**This can't show** if a half-view is a bad type. A half-view still says what he was doing in those 0.4 s. It does mean that the type alone doesn't say if it was a gentle movement or the edge of a sharp one. The windows around it do.

## The types

Middle values. A page per type is at the end, or behind the link.

**Speed**

{what("speed")}

**Angle**

{what("angle")}

- **How sure:** the smaller types are the shaky ones. Angle 10 keeps its type in {g("angle", 10, "keeps its type, %"):.0f}% of windows after noise, speed 1 in {g("speed", 1, "keeps its type, %"):.0f}%.
- **Speed 5 and 9 are combine types more than game types:** {g("speed", 5, "share of time, %, combine"):.0f} and {g("speed", 9, "share of time, %, combine"):.0f}% of the time there, {g("speed", 5, "share of time, %, games"):.0f} and {g("speed", 9, "share of time, %, games"):.0f}% in games.
- **Left and right:** {R[R.layer == "angle"]["to the right, %"].min():.0f} to {R[R.layer == "angle"]["to the right, %"].max():.0f}% of an angle type's turns go to the right. Angle 6, 12 and 5 go left a bit more often.

## On its own, or a half-view?

- **On its own** = a run of 4 frames or more, with no stronger type the same way within 3 frames.
- **Half-view** = a run of 1 or 2 frames, with a stronger type the same way within 3 frames.
- The rest is neither, so the two don't add up to 100%.
- **Stronger** = at least 1.5 times as much turn (angle) or speed change (speed). **First number: and at least 10° or 0.5 yd/s more. Second number: the draft's rule, only 1.5 times.** I added the first because 3° is also 1.5 times 2°.
- In brackets: luck, other players at the same moment.
- Sorted from most on its own to most half-view, over both rules. No line is drawn.
- \\* no type is stronger with the first rule.

**Speed**

{view("speed")}

**Angle**

{view("angle")}

- **Angle leans on its neighbors more than speed.** With the first rule, 1, 3, 7, 8, 12 and 13 are next to a stronger turn clearly more often than luck. For speed that is mostly 6 and 11.
- Being next to a stronger one **less** often than luck (speed 5, 9 and 13, angle 2, 4 and 10) could mean a longer stretch of the same movement. That isn't tested.
- "Stronger" only looks at the turn or the speed change. Two angle types can have the same turn and still differ in acceleration or in direction from his start.

## The maps

Close together = alike.

![Speed](map_speed.png)

![Angle](map_angle.png)

- The drawn gaps are {100 * mp.at["speed", "gaps off by"]:.0f}% off for speed and {100 * mp.at["angle", "gaps off by"]:.0f}% for angle, because 4 features don't fit on a flat page. Look at who is near whom, not at exact distances.
- **What follows what (luck = the same runs in random order):**
  - Speed: {fol("speed")}
  - Angle: {fol("angle")}
- **He mostly moves to a type close by.** The gap from one run to the next is {st.at["speed", "gap from one run to the next"]:.2f} for speed and {st.at["angle", "gap from one run to the next"]:.2f} for angle, against {st.at["speed", "in random order"]:.2f} and {st.at["angle", "in random order"]:.2f} in random order. Part of that is the window sliding: it can't jump.

## Who uses which type

Games / combine. 1 = as often as the average of the six positions, 2 = twice as often. **· = not above luck.** {sure} of {len(P)} are above luck, about {len(P) / 100:.0f} would be by chance.

**Speed**

{pos("speed")}

**Angle**

{pos("angle")}

In the combine, position and drill go together, so this says as much about the drills as about the players.

## A page for every type

12 random windows from 12 players. "On its own / half-view" on the pages uses the first rule.

{pages("speed")}

{pages("angle")}

## How it was made

- The sliding types from the setup, on all sliding windows of 22,443 plays of 430 players, without LB. Still windows left out of the types, but kept in the runs.
- Players the same inside positions, positions the same, games and combine half each. Ranges for the shares are in `types.csv`.
- **Changed after the first run:** luck first counted a stronger type going either way, while the real count needs the same way. That made luck far too high (angle 12: 50 instead of {g("angle", 12, "next to a stronger one, by luck, %"):.0f}%).
- Checks: all {len(C)} OK, with separate code. Luck there uses all other plays instead of at most 100: 0.1 points apart at most.
- Tables: `types.csv`, `positions.csv`, `follows.csv`, `map.csv`, `steps.csv`. Settings: `LOG.md`, 2026-12-24.
""")


if __name__ == "__main__":
    main()
