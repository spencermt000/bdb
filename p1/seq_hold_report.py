"""Trial sequences, M1: the report, from the saved tables (LOG.md, 2027-01-01).

    .venv/bin/python -m p1.seq_hold_report     -> out/reports/seq/1_hold/report.md"""
import pandas as pd

from . import seq_setup as Q
from .check1_setup_report import md

NAMES = dict(zip(Q.READINGS, ("Speed fixed", "Angle fixed", "Speed sliding", "Angle sliding", "Pairs fixed")))


def main():
    od, _ = Q.where("1_hold"); N, LE, HM, SI, C = (pd.read_csv(od / f"{f}.csv") for f in ("numbers", "lengths", "how_many", "half_views", "checks")); assert not C.wrong.any()
    N["group"] = N.group.fillna(""); N["frames more"] = N["frames more"].fillna(-1); ix = N.set_index(["reading", "what", "group", "frames more", "side"]).sort_index(); le, hm = LE.set_index(["reading", "side"]), HM.set_index(["reading", "counted by", "side"])
    def v(r, w, g="", f=-1, side="both", c="value"): return ix.at[(r, w, g, f, side), c] if (r, w, g, f, side) in ix.index else float("nan")
    p = lambda z, d=0, u="%": "" if pd.isna(z) else f"{z:.{d}f}{u}"; tab = lambda rows, heads=Q.READINGS: md(pd.DataFrame([{"": n, **{NAMES[r]: f(r) for r in heads}} for n, f in rows])); rng = lambda r, w, d=1, **k: f"{v(r, w, **k):.{d}f} ({v(r, w, c='low', **k):.{d}f} to {v(r, w, c='high', **k):.{d}f})"
    sf, af, ss, as_, pf = Q.READINGS; still = "still in it, %"; n1 = lambda r: v(r, "sequences per play")
    many = tab([("**Trial sequences per play**", lambda r: rng(r, "sequences per play")), ("games / combine", lambda r: f"{v(r, 'sequences per play', side='games'):.1f} / {v(r, 'sequences per play', side='combine'):.1f}"), ("windows per play", lambda r: f"{v(r, 'windows per play'):.1f}"), ("shuffled", lambda r: f"{v(r, 'sequences per play, shuffled'):.1f}"), ("left if 1 and 2 frames joined the closer neighbor", lambda r: p(v(r, "sequences left if 1 and 2 frames joined"), 1, ""))])
    lens = tab([("Middle (10 to 90%), own time", lambda r: f"{le.at[(r, 'both'), 'middle']:.0f} ({le.at[(r, 'both'), '10%']:.0f} to {le.at[(r, 'both'), '90%']:.0f})"), ("Middle, frames touched", lambda r: f"{le.at[(r, 'both'), 'touched, middle']:.0f}"), ("Average, own time: both / games / combine", lambda r: " / ".join(f"{le.at[(r, s), 'average']:.1f}" for s in Q.SIDES)), *[(f"Time in {g} frames (shuffled)", lambda r, g=g: f"{p(v(r, 'time in this length, %', g))} ({p(v(r, 'time in this length, shuffled, %', g))})") for g in Q.GROUPS], ("15 or more: games / combine", lambda r: f"{p(v(r, 'time in this length, %', '15 or more', side='games'))} / {p(v(r, 'time in this length, %', '15 or more', side='combine'))}"), ("Cut off by the end of the play", lambda r: p(v(r, "holds the play cuts off at its end, %")))])
    diff = tab([(f"{k.capitalize()}: {n}", lambda r, k=k, c=c, u=u: f"{hm.at[(r, k, 'both'), c]:.0f}{u}") for k in ("type", "type and length") for n, c, u in (("different ones", "different", ""), ("hold 90% of the time", "hold 90% of the time", ""), ("under 10 players", "under 10 players", ""), ("with 10 or more players", "with 10 or more players, %", "%"))] + [("The last row, games / combine", lambda r: f"{hm.at[(r, 'type and length', 'games'), 'with 10 or more players, %']:.0f}% / {hm.at[(r, 'type and length', 'combine'), 'with 10 or more players, %']:.0f}%"), ("Frames in a sequence", lambda r: p(v(r, "frames in a sequence, %")))])
    luck = tab([(f"{f} frames more: {n}", lambda r, f=f, w=w: p(v(r, w, f=f))) for f in (4, 8, 12, 20) for n, w in (("**his own play**", still), ("pairs only", "still in it, pairs only, %"), ("other players", "still in it, other players, %"), ("shuffled", "still in it, shuffled, %"))]); sides = tab([(f"8 frames more, {s}: {n}", lambda r, s=s, w=w: p(v(r, w, f=8, side=s))) for s in ("games", "combine") for n, w in (("his own play", still), ("pairs only", "still in it, pairs only, %"), ("other players", "still in it, other players, %"))])
    far = tab([("The same item 12 frames later", lambda r: p(v(r, "12 frames apart the same, %"), 1)), ("Two random windows of the play", lambda r: p(v(r, "12 frames apart the same, shuffled, %"), 1)), ("Difference, points", lambda r: rng(r, "12 frames apart, minus shuffled")), ("Games", lambda r: rng(r, "12 frames apart, minus shuffled", side="games")), ("Combine", lambda r: rng(r, "12 frames apart, minus shuffled", side="combine"))])
    hold = tab([(f"{t}: {n}", lambda r, k=k, w=w: p(v(r, f"{k}: {w}"))) for t, k in (("0.5x noise", "noise"), *[(f"Start {s} later", f"start {s} later") for s in (1, 2, 3)]) for n, w in (("borders that come back", "borders that come back, %"), ("by luck", "by luck, %"), ("keep their number", "keep their number, %"))] + [("0.5x noise, keep their number, games / combine", lambda r: f"{p(v(r, 'noise: keep their number, %', side='games'))} / {p(v(r, 'noise: keep their number, %', side='combine'))}")])
    short = tab([(n, lambda r, w=w: rng(r, w)) for n, w in (("Passing through, % of sequences", "passing through, % of sequences"), ("Flicker, % of sequences", "flicker, % of sequences"), ("Half-views, % of sequences", "half-views, % of sequences"), ("Half-views, % of time", "half-views, % of time"), ("On their own, % of sequences", "on their own, % of sequences"))], (ss, as_)); top = SI[SI["half-view, % of its sequences"] > SI["on its own, % of its sequences"]]; ty = lambda r: ", ".join(map(str, top[top.reading == r].type))
    gap = max(abs(v(r, still, f=f) - v(r, "still in it, pairs only, %", f=f)) for r in (sf, af, as_, pf) for f in (8, 12, 16, 20)); lo = lambda w, rs=Q.READINGS: min(v(r, w) for r in rs); hi = lambda w, rs=Q.READINGS: max(v(r, w) for r in rs)
    (od / "report.md").write_text(f"""# Trial sequences, M1: hold

**A trial sequence here** = the same type for as long as it lasts. This is the floor the other methods get compared with. {int(le.shape[0] / 3)} readings, 22,443 plays and reps, 430 development players. Nothing is picked.

## Plain answer

- **How many:** {n1(sf):.0f} to {n1(as_):.0f} per play, from 15 fixed or 59 sliding windows.
- **How long:** mostly short. The middle one is 4 frames in the fixed readings (one single window), 4 in speed sliding and 3 in angle sliding. But {v(ss, "time in this length, %", "15 or more"):.0f}% of speed time and {v(as_, "time in this length, %", "15 or more"):.0f}% of angle time (sliding) is in holds of 15 frames or more. For the pairs it is {v(pf, "time in this length, %", "15 or more"):.0f}%.
- **Above luck:** much longer than in shuffled plays. **But a hold has no length of its own.** If every type simply has one chance to go on, the same at every step, the lengths come out almost the same: at most {gap:.1f} points apart from 8 frames more on, in four of the five readings. In speed sliding, holds even end a bit sooner than that ({v(ss, still, f=8):.0f}% against {v(ss, "still in it, pairs only, %", f=8):.0f}% go on for 8 frames more).
- **Far apart, little is left.** 12 frames later the same type is at most {max(v(r, "12 frames apart, minus shuffled") for r in Q.READINGS):.1f} points more common than in two random windows of the play. In the fixed readings that hides two sides: about {min(v(r, "12 frames apart, minus shuffled", side="combine") for r in (sf, af, pf)):.0f} points above luck in the combine, and 1 to 2 points below it in games.
- **They hold up to noise:** {lo("noise: borders that come back, %"):.0f} to {hi("noise: borders that come back, %"):.0f}% of borders come back, and {lo("noise: keep their number, %"):.0f} to {hi("noise: keep their number, %"):.0f}% keep their number. The pairs are the weakest.
- **Where the fixed windows start matters more than noise.** Started 1 to 3 frames later, {min(v(sf, f"start {s} later: keep their number, %") for s in (1, 2, 3)):.0f} to {max(v(sf, f"start {s} later: keep their number, %") for s in (1, 2, 3)):.0f}% of speed, {min(v(af, f"start {s} later: keep their number, %") for s in (1, 2, 3)):.0f} to {max(v(af, f"start {s} later: keep their number, %") for s in (1, 2, 3)):.0f}% of angle and {min(v(pf, f"start {s} later: keep their number, %") for s in (1, 2, 3)):.0f} to {max(v(pf, f"start {s} later: keep their number, %") for s in (1, 2, 3)):.0f}% of pair sequences keep their number.

**What this means for the next methods:** holding adds little beyond "the next window is often the same type". So a long hold is not proof of one long movement. If a later method mostly finds holds, that alone is not more than this floor.

**This can't show** anything about movements made of more than one type.

## How many

{many}

The last row is only counted. Nothing was joined. It doesn't apply to fixed windows, because their shortest hold is 4 frames.

## How long

Frames, 10 per second. **Own time:** a fixed window counts as 4 frames and a sliding one as 1, so the two can't be compared directly.

{lens}

- Fixed holds can only be 4, 8, 12, ... frames long, so "5" is always empty there.
- Long holds are more common in the combine in every reading.

## Is it more than luck?

**Still in it** = from any window on, how often does the same item go on without a break for so many frames more?

![Still in it](still_in_it.png)

{luck}

- **Shuffled:** the same windows of the play in random order. Much lower, most of all for sliding, where neighbors share moves and have to look alike.
- **Pairs only:** each type's usual chance to go on, used again at every step. **Nearly the same as the real thing.** This is the average over all types. Single types can differ, and that wasn't tested.
- **Other players:** how often someone else at his position (combine: in the same drill) is in the same type from the same moment on for that long. His own play starts at 100% because it is his own type, so the gap at the start means nothing. **Look at games and combine apart.** In the combine the others come close for long holds ({v(sf, still, f=20, side="combine"):.0f}% against {v(sf, "still in it, other players, %", f=20, side="combine"):.0f}% at 20 frames more, speed fixed), because the drill sets what everyone does. In games they stay far lower ({v(sf, still, f=20, side="games"):.1f}% against {v(sf, "still in it, other players, %", f=20, side="games"):.1f}%), so there a long hold is not just what everyone does at that moment.

{sides}

### Far apart

Windows 12 frames apart share no moves and no smoothing.

{far}

- For sliding, the random windows are often close together, and those look alike because they overlap. That pushes the comparison up, so the minus there is at least partly built in.
- **Below luck in games** means that two windows 12 frames apart are less alike than two random ones. A likely reason, not tested: random pairs are often neighbors, and neighbors are alike.

## Different ones, and who has them

{diff}

- Counted by type, nearly everything is seen in many players, because a hold is just a type.
- Counted by type and length, about a third are tiny. Those hold under 1% of the time.
- The frames that aren't in a sequence are the last 1 to 4 of a play, where no window starts.

## Does it hold up?

{hold}

Luck = as many borders at random places. It is high because there are so many borders.

## Short ones and half-views (sliding)

{short}

- **Half-view** = 1 or 2 frames with a stronger type the same way within 3 frames. **On its own** = 4 frames or more with none close by.
- More often a half-view than on their own: speed {ty(ss)}, angle {ty(as_)}. These replace the type numbers of analysis 4, which were the old types.

## The 12 plays

The same 12 for every method, 2 per position. They were picked at random, so one of them is only 6 frames long.

![Plays 1 to 4](plays_1.png)
![Plays 5 to 8](plays_2.png)
![Plays 9 to 12](plays_3.png)

## What is shaky

- **The speed types know the whole play,** because "% of his top speed" uses the top speed of that play.
- **{min(v(r, "holds the play cuts off at its end, %") for r in Q.READINGS):.0f} to {max(v(r, "holds the play cuts off at its end, %") for r in Q.READINGS):.0f}% of holds are cut off by the end of the play,** so their real length isn't known.
- **The types were made from these same players.** Only new players could show if this holds for them.
- **Noise is a lower limit on doubt,** because the saved track already has its own noise.
- **Later starts also move the grid.** A border can land up to 2 frames away just because of that, and the first frames are left out.

## Not done for M1

- **Two halves of the players, and players it wasn't made from:** nothing is learned here, so there is nothing to compare.
- **A stronger type with half-views on both sides:** a hold has only one type. The share of half-views is shown instead.

## Checks

{len(C)} checks, all right (`checks.csv`). The four single readings equal analysis 6 exactly (214 numbers), and so do the half-views. 200 plays and {int(C[C.check.str.startswith("averages made again")]["of"].iloc[0])} averages were worked out again in plain Python. No test players and none of the 60 plays. A second full run gave exactly the same tables.

Code: `p1/seq_setup.py`, `p1/seq_hold.py`, `p1/seq_hold_check.py`, `p1/seq_hold_report.py`. Settings: `docs/LOG.md`, 2027-01-01.
""")


if __name__ == "__main__":
    main()
