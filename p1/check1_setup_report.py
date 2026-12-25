"""Phase 1 check, step 0: the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.check1_setup_report     -> out/reports/phase1_check/setup/report.md"""
import pandas as pd

from .common import load_config, out_dir

ALL, TYPES = "all without LB", {"path": "181", "speed": "156", "angle": "48", "layer 4": "18 and still", "average speed": "18 groups", "direction": "5 groups and none"}
SECONDS = (0, 2, 4, 6, 8, 10)


def md(d): return d.to_markdown(index=False, floatfmt="", intfmt=",", disable_numparse=True)


def n(v): return "" if pd.isna(v) else f"{v:,.0f}"


def main():
    od = out_dir(load_config(), "reports", "phase1_check", "setup"); rd = lambda f: pd.read_csv(od / f"{f}.csv", keep_default_na=False, na_values=["nan"]); C, S, K, Q, O = map(rd, ("counts", "noise_source", "checks", "checks_plays", "others")); assert not K.wrong.any() and not Q.wrong.any(); at = C.set_index(["layer", "side", "position"])
    main_ = pd.DataFrame([{"Row": l.capitalize(), "Types": t, **{f"{w}: {c}": n(at.loc[(l, s, ALL)][c]) for w, s in (("Games", "games"), ("Combine", "combine")) for c in ("plays", "players", "pieces", "finished", "tiny")}} for l, t in TYPES.items()]); L = main_.columns; main_.columns = [c.replace("finished", "finished pieces").replace("tiny", "in tiny types") for c in L]
    pos = pd.DataFrame([{"Side": s, "Position": p, "Plays": n(at.loc[("path", s, p)].plays), "Players": n(at.loc[("path", s, p)].players), **{l.capitalize(): n(at.loc[(l, s, p)].pieces) for l in ("path", "speed", "angle", "layer 4")}} for s in ("games", "combine") for p in ("WR", "TE", "DB", "EDGE", "DL", "OL", "LB")])
    by = O.groupby(["data", "position", "drill"], sort=False); G, B = [], []
    for (s, p, d), q in by:
        z = q.set_index("second"); r = {"Position": p, **({"Drill": d} if s == "combine" else {}), "Plays": n(z.plays[0]), **{f"{t} s": n(z.middle.get(t)) for t in (SECONDS if s == "games" else SECONDS[:5])}, "Smallest at 0 s": n(z.smallest[0]), "Fewer than 5 at 0 s": n(z["plays with fewer than 5"][0]), **{f"at {t} s": n(z["plays with fewer than 5"].get(t)) for t in (4, 8)}}; (G if s == "games" else B).append(r)
    T = O[O.position != "LB"].groupby(["data", "second"])[["plays", "plays with fewer than 5"]].sum().reset_index(); T["%"] = (100 * T["plays with fewer than 5"] / T.plays).map("{:.1f}".format); late = pd.DataFrame([{"Second": t, **{f"{w}: {k}": v for w, s in (("Games", "games"), ("Combine", "combine")) for k, v in (lambda z: (("still running", n(z.plays.iloc[0])), ("fewer than 5", f"{n(z['plays with fewer than 5'].iloc[0])} ({z['%'].iloc[0]}%)")) if len(z) else (("still running", "0"), ("fewer than 5", "")))(T[(T.data == s) & (T.second == t)])}} for t in range(0, 17, 2)])
    noise = pd.DataFrame({"Data": S.data, "Still stretches": S["still stretches"], "Players": S.players, "Wobble, yd (95% range)": [f"{a:.3f} ({b:.3f} to {c:.3f})" for a, b, c in zip(S["wobble, yd"], S.low, S.high)]}); chk = pd.DataFrame({"Check": K.check, "Wrong": K.wrong.map(n), "Of": K.of.map(n)}); two = pd.DataFrame({"Side": Q.data, "Check": Q.check, "Wrong": Q.wrong.map(n), "Tied": Q["differ but tied"].map(n), "Of": Q.of.map(n)})
    rare = sum(1 for (s, p, d), q in by if s == "combine" and p != "LB" and q.set_index("second").middle[0] < 5); drills = sum(1 for (s, p, d), q in by if s == "combine" and p != "LB"); z = lambda s, t: T[(T.data == s) & (T.second == t)].iloc[0]
    (od / "report.md").write_text(f"""# Phase 1 check, step 0: the shared setup

## Plain answer

- **The setup is ready and every check passes.** All four layers made again from x and y equal the saved ones: every cut and every type, on all 17,256 game plays and 5,344 combine reps.
- **There are enough other plays to compare with,** for almost every play. Fewer than 5 at the start: {n(z('games', 0)['plays with fewer than 5'])} of {n(z('games', 0).plays)} game plays and {n(z('combine', 0)['plays with fewer than 5'])} of {n(z('combine', 0).plays)} reps (LB out). It gets thin late: at 8 s in the combine it is {z('combine', 8)['%']}%, at 14 s in games {z('games', 14)['%']}%.
- **The noise model was measured on games only.** Still players in the 2025 combine wobble about as much as in games. In 2023-24 they seem to wobble more, but that rests on {S['still stretches'][1]} stretches, and the ranges overlap.
- No layer was tested here, so this says nothing about how good they are.

## All rows

LB is not in this table.

{md(main_)}

- **Finished** = not ended by the end of the play. Layer 4, average speed and direction only have whole pieces of 0.4 s.
- **Tiny types** have under 10 players. Layer 4 has none.
- **Length** is a column of path (yards), speed and angle (frames).
- Three game plays have no angle pieces.

## By position

{md(pos)}

## Noise

**Where the noise model comes from:** still players in games, up to 30 plays per player, development players only. Nothing from the combine. So before using it on the combine, this is how far still players drift from a straight line (stretches of 2 s or more under 0.5 yd/s):

{md(noise)}

- 1x noise is 0.035 yd, 0.5x is 0.018 yd. Real shifting is part of the numbers above, so they are upper limits.
- The noisy copies are rounded to 0.01 yd. The 2023-24 combine is recorded on a 1/30 yd grid, so its noisy copies leave that grid.
- **In every later noise test the 2023-24 and 2025 combine are reported apart** (your decision).

## How many other plays there are

Other plays = another player, the same position (combine: the same drill too), nearly the same length, and **still running at that moment**. The numbers are the middle play's. "Fewer than 5" counts plays.

**Over time, all positions without LB**

{md(late)}

**Games, by position**

{md(pd.DataFrame(G))}

**Combine, by position and drill**

{rare} of the {drills} pairs of position and drill have fewer than 5 for the middle rep. Most of them are drills that only one or two players ran at that position. LB has 3 players.

{md(pd.DataFrame(B))}

Every second is in `others.csv`, every play in `others.parquet` (`few` = fewer than 5).

## What this step can't tell

- Whether the layers are any good. That starts with step 1.
- Whether the noise fits the combine. There are too few still stretches, and moving players can't be checked this way.
- **The types already know these plays.** The path and speed types were made with the 60 marked plays in, and the path types from games only. The tests can't undo that.

## Choices that weren't in the request

1. 0.5x and 1x use the same random draw, so 1x is the same wobble at twice the size.
2. The combine gets the same noise as games, and is not put back on its grid.
3. "Nearly the same length" = the shorter play has at least 80% of the frames of the longer one.
4. Other plays can be a teammate's from the same game play.
5. Still pieces have no direction (group 0), and average speed includes them.

## Checks

{md(chk)}

**200 random plays from the raw csv files, with separate code**

{md(two)}

- **Tied** = two answers equally good. For speed, two frames of a play are equally fast, and the saved positions (rounded to about 0.000004 yd) decide which one gets the cut. The other frame is 1 to 3 frames away. It happened in 9 of 300 combine reps and 1 of 300 game plays over three sets of 200 plays.
- **Angle cuts got a weaker check:** adding, removing or moving any cut by up to 3 frames never fits better. That is not the same as finding the cuts again.
- Two more sets of 200 plays were checked the same way, also with nothing wrong.
""")
    print("report written")


if __name__ == "__main__":
    main()
