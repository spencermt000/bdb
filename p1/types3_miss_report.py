"""v3.0 analyses 2: the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.types3_miss_report     -> out/reports/v3/analyses/2_what_fixed_misses/report.md"""
import numpy as np
import pandas as pd

from . import types3_miss as X
from .check1_setup_report import md
from .common import load_config, out_dir

KINDS, LIMITS = tuple(X.KINDS), (.5, .75, 1.)
SLOW, END, START, ORD, SORD = "turns under 2 yd/s", "end of the play", "first 0.5 s", "ordinary moments", "ordinary moments under 2 yd/s"


def slow_plays():
    """Share of plays with a turn under 2 yd/s, and with one that is cut in two."""
    A, _, _, play, first = X.load(); S = X.Score(A); last = np.append(np.flatnonzero(np.diff(play)), len(play) - 1); E, *_ = X.events("sharp turn", A, play, first); q = E.group == SLOW; return S(100 * np.stack([np.bincount(play[E.row[m]], minlength=len(last)) > 0 for m in (q, q & E["cut in two"])], 1), last)["both"]


def main():
    od = out_dir(load_config(), "reports", "v3", "analyses", "2_what_fixed_misses"); rd = lambda f: pd.read_csv(od / f"{f}.csv"); T, Q, M, C = map(rd, ("events_table", "plays_table", "made_up", "checks")); assert not C.wrong.any(); sl = slow_plays()
    t = T.set_index(["kind", "events", "side"]); v = lambda k, e, c, s="both": t.at[(k, e, s), f"{c}, %"]; p = lambda *a: f"{v(*a):.0f}%"; p1 = lambda *a: f"{v(*a):.1f}%"; r = lambda k, e, c, s="both": f"{v(k, e, c, s):.1f} ({t.at[(k, e, s), f'{c}, % low']:.1f} to {t.at[(k, e, s), f'{c}, % high']:.1f})"; n = lambda k, e, s="both": f"{int(t.at[(k, e, s), 'count']):,}"; cap = str.capitalize; q = Q.set_index(["kind", "plays", "side"]).value
    rows = [(cap(k), k, "all") for k in KINDS]; apart = [(f"Sharp turn, under 2 yd/s", "sharp turn", SLOW)] + [(f"{cap(k)}, {g}", k, g) for g in (END, START) for k in KINDS]
    basic = lambda L: md(pd.DataFrame([{"Events": a, "Count": n(k, e), "Left on average": f"{v(k, e, 'left'):.0f}%", "Cut in two, %": r(k, e, "cut in two"), "Games, %": f"{v(k, e, 'cut in two', 'games'):.1f}", "Combine, %": f"{v(k, e, 'cut in two', 'combine'):.1f}"} for a, k, e in L]))
    off = md(pd.DataFrame([{"Events": cap(k), **{f"{o} off": f"{v(k, f'off {o}', 'left'):.0f}% / {v(k, f'off {o}', 'cut in two'):.1f}%" for o in range(4)}} for k in KINDS])); sizes = md(pd.DataFrame([{"Events": f"{cap(k)}, {e.removeprefix('size ')} {'°' if k == 'sharp turn' else 'yd/s'}", "Count": n(k, e), "Left on average": p(k, e, "left"), "Cut in two": p1(k, e, "cut in two"), **{f"Never seen, {x:g}": p(k, e, f"sliding {x:g}: never seen") for x in LIMITS}} for k in KINDS for e in T[(T.kind == k) & T.events.str.startswith("size")].events.unique()]))
    pos = md(pd.DataFrame([{"Position": g, **{cap(k): f"{v(k, g, 'cut in two'):.1f}%" for k in KINDS}, **{f"{cap(k)}, never seen at 0.5": p(k, g, "sliding 0.5: never seen") for k in KINDS}} for g in ("WR", "TE", "DB", "EDGE", "DL", "OL")]))
    def types(s): return md(pd.DataFrame([{"Events": a, "Limit": f"{x:g}", "Best fixed window has another type": p(k, e, f"{s} {x:g}: other type") if e not in (ORD, SORD) else "", "and not even a close one": p(k, e, f"{s} {x:g}: not a close type") if e not in (ORD, SORD) else "", "Never seen": p1(k, e, f"{s} {x:g}: never seen"), "nor a close one": p1(k, e, f"{s} {x:g}: nor a close one")} for x in LIMITS for a, k, e in [*rows, apart[0], *[(f"*Ordinary moments, {'angle' if k == 'sharp turn' else 'speed'} types*", k, ORD) for k in KINDS[:2]], ("*Ordinary moments under 2 yd/s, angle types*", "sharp turn", SORD)]]))
    ns = lambda k, x, e="all": p(k, e, f"sliding {x:g}: never seen"); plays = md(pd.DataFrame([{"Plays with": cap(k) if k != "any" else "Any of the three", **{f"{w}, {s}": f"{q[k, z, s]:.1f}%" for z, w in (("has one", "at least one"), ("has one cut in two", "one cut in two")) for s in ("both", "games", "combine")}} for k in (*KINDS, "any")]))
    m = M[M.types == "sliding"]; lf = {k: [100 * m[m.kind == k][f"left, {o} off"].mean() for o in range(4)] for k in KINDS}; made = md(pd.DataFrame([{"Movement": cap(k), "Limit": f"{x:g}", "Left, 0 / 1 / 2 / 3 off": " / ".join(f"{z:.0f}%" for z in lf[k]), "Different types from the 4 starts": f"{g['different types'].mean():.1f} (at most {g['different types'].max()})", "Movements with one type from every start": f"{(g['different types'] == 1).sum()} of {len(g)}", **{f"Right type seen with noise, {o} off": f"{g[f'noise, right seen, {o} off, %'].mean():.0f}%" for o in range(4)}, "Sliding": f"{g['noise, sliding: right seen, %'].mean():.0f}%"} for k in KINDS for x in LIMITS for g in (m[(m.kind == k) & (m.limit == x)],)]))
    share = 100 * int(t.at[("sharp turn", SLOW, "both"), "count"]) / (int(t.at[("sharp turn", SLOW, "both"), "count"]) + int(t.at[("sharp turn", "all", "both"), "count"])); d2 = [v(k, "off 2", "left") for k in KINDS]
    (od / "report.md").write_text(f"""# Analysis 2: what do fixed windows miss?

When something sharp happens, how often do fixed windows cut it in two, so it looks like two mild things? This is about the **reading**: both readings use the same trial types. Nothing here is picked.

**Sliding can't lose here.** It has every window, so it always has the one that lines up best. The question is how much fixed loses, and if it is enough to change the type.

## Plain answer

- **Fixed windows rarely cut a sharp moment in two.** Hard brakes {p1("hard brake", "all", "cut in two")}, hard speed-ups {p1("hard speed-up", "all", "cut in two")}, sharp turns {p1("sharp turn", "all", "cut in two")}. On average {p("hard brake", "all", "left")} to {p("sharp turn", "all", "left")} of the event is left in one fixed window.
- **Why so little:** these movements last longer than one window. With the fixed windows exactly halfway (2 off), {min(d2):.0f} to {max(d2):.0f}% is still left.
- **Turns at under 2 yd/s are the exception.** {p("sharp turn", SLOW, "cut in two")} are cut in two. They are {share:.0f}% of the sharp turns after the first 0.5 s, and most of the sharpest ones. But direction is shaky at that speed, so some of them may not be real turns.
- **If the type gets lost depends on the limit.** At 0.5, the type of the full window is in none of its fixed windows for {ns("hard brake", .5)} to {ns("hard speed-up", .5)} of events. At 0.75 that is {p1("hard brake", "all", "sliding 0.75: never seen")} to {p1("sharp turn", "all", "sliding 0.75: never seen")}, and at 1.0 at most {max(v(k, "all", "sliding 1: never seen") for k in KINDS):.1f}%.
- **That isn't special to sharp moments.** At ordinary moments the type is missed {p("sharp turn", ORD, "sliding 0.5: never seen")} (angle) and {p("hard brake", ORD, "sliding 0.5: never seen")} (speed) of the time at 0.5, and {p("sharp turn", ORD, "sliding 0.75: never seen")} and {p("hard brake", ORD, "sliding 0.75: never seen")} at 0.75. Hard speed-ups are missed more often than ordinary moments, but only at 0.5. Slow turns: {ns("sharp turn", .5, SLOW)}, {ns("sharp turn", .75, SLOW)} and {ns("sharp turn", 1., SLOW)}, against {ns("sharp turn", .5, SORD)}, {ns("sharp turn", .75, SORD)} and {ns("sharp turn", 1., SORD)} at ordinary moments under 2 yd/s.
- **How often it matters:** {q["any", "has one cut in two", "both"]:.1f}% of plays have at least one sharp moment that is cut in two (games {q["any", "has one cut in two", "games"]:.1f}%, combine {q["any", "has one cut in two", "combine"]:.1f}%). For slow turns alone it is {sl[0, 1]:.0f}% of plays.
- **Fixed windows also miss the end of a play.** Up to 3 moves are left over there. {p("sharp turn", END, "cut in two")} of turns and {p("hard speed-up", END, "cut in two")} of speed-ups at the very end are cut in two.

**This can't show** if fixed or sliding is better. It leaves out what sliding costs: 4 times as many windows, and half-views of the same movement (analyses 3 and 4).

## How much is left

**Left** = the largest turn or speed change in any one of the event's fixed windows, going the same way, as a share of the full window. **Cut in two** = under 75% left. Ranges are 95%, from redrawing players.

{basic(rows)}

### Shown apart

{basic(apart)}

- Turns at under 2 yd/s: direction is shaky there.
- End of the play: under 3 frames after the full window, so its last moves may be in no fixed window.
- First 0.5 s: the draft expected these to line up with the fixed windows. That holds for speed, not for turns. Many of those turns are at very low speed.

### By how the event lines up

Left / cut in two. 0 off = a fixed window sits right on it, so nothing can be lost. That is the check that it works.

{off}

### By size

With how often the type is never seen (sliding types, by limit).

{sizes}

Bigger events aren't cut in two more often in general. There are almost no turns over 90° in the main group: he slows down for them, so they are with the slow turns.

### By position

{pos}

OL loses the most in brakes and speed-ups.

## Does it change the type?

- **Another type** = the fixed window with the most left has another type than the full window.
- **Close** = the averages of the two types are within the limit.
- **Never seen** = the full window's type is in none of the event's fixed windows.

With the types made from **sliding** windows:

{types("sliding")}

With the types made from **fixed** windows:

{types("fixed")}

- Both sets of types say the same thing about what gets lost. The main difference is hard speed-ups at 0.5, where the fixed types more often have a close type.
- Ordinary moments = all other windows, by the same rules. Types change from window to window anyway, so only what goes beyond that belongs to the sharp moment.
- At 0.5 the types are small, so moving a window a little easily gives another one. A wider limit misses less, but it also tells less apart. That alone is not a win.

## How many plays

{plays}

Main events only.

## One movement, four starts

Made-up plays: 2 s straight at 3, 5 or 7 yd/s, a movement spread evenly over 4 moves, then 2 s straight on. The same track is read with fixed windows that start 0, 1, 2 and 3 frames before the movement. Averages over sizes and speeds, sliding types.

{made}

- **The same movement gets more than one type,** depending only on where the fixed windows start: about 2 at limit 0.5, and 1.3 to 1.8 at 0.75 and 1.0.
- **A movement this short does get cut:** 2 off, {min(lf[k][2] for k in KINDS):.0f} to {max(lf[k][2] for k in KINDS):.0f}% is left. Real events keep {min(d2):.0f} to {max(d2):.0f}%, because they last longer.
- The right type (of the window right on the movement, without noise) is always in the sliding reading without noise, and {m["noise, sliding: right seen, %"].min():.0f}% of the time or more with 0.5x noise.
- These aren't real movements: a 135° turn at 7 yd/s without slowing down doesn't happen. They only show what the reading does.

## 12 events

12 players, half picked at random and half from those that are cut in two.

![Sharp turns](sharp_turn.png)

![Hard brakes](hard_brake.png)

![Hard speed-ups](hard_speed-up.png)

## How it was made

- {sum(int(t.at[(k, "all", "both"), "count"]) for k in KINDS):,} main events: at least 30° or 1.5 yd/s, and the largest within 3 frames on both sides. A fixed window only counts if it shares a move with the full window and goes the same way.
- Players the same inside positions, positions the same, games and combine half each. LB is out.
- Changed after the first run: still windows count as having no turn, because their direction is only wobble.
- Everything is measured on the smoothed track, which spreads a sharp moment over a few more frames. That helps fixed windows a little.
- Checks: all {len(C)} OK. The events of 800 plays were found again from the tracks with separate code. No test player and none of the 60 plays to mark.
- All numbers: `events_table.csv`, `plays_table.csv`, `made_up.csv`, `events.parquet`. Settings: `LOG.md`, 2026-12-24.
""")
    print((od / "report.md").read_text())


if __name__ == "__main__":
    main()
