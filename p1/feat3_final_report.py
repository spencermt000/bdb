"""v3.0 features: the README of the final set and the report of the last check, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.feat3_final_report     -> out/reports/v3/features/final/README.md, report.md"""
import json

import pandas as pd

from . import feat3_final as X, feat3_setup as S3, feat3_useful as U
from .check1_setup_report import md
from .common import load_config, out_dir
from .feat3_adds_report import AVERAGED, FROMS, KINDS, SHOWN, nice, num, pc

TESTS = ("routes", "drills", "position"); T_ = {"routes": "Routes (WR)", "drills": "Drills", "position": "Position"}; LISTS = tuple(X.NEW)
SHOW = {"speed list": "speed (1, 7, 9, 36)", "angle list": "angle (20, 34, 36, 53)", "both lists": "both (7 features)", "speed list, step 4": "speed, old list of 5", "angle list, step 4": "angle, old list of 5", "both lists, step 4": "both, old lists (9)", U.SIX: U.SIX, U.AVG: "average speed alone"}
sg = lambda v: f"{v:+.1f}"
HOW = {"1": "average of the 5 speeds", "7": "average speed ÷ the highest speed he held for 3 frames in a row in the **whole play**, x 100. It can go a little over 100", "9": "last speed - first speed. Plus = faster", "36": "forward and sideways acceleration together, average over the 4 moves", "20": "the 4 turns added up with their sides, then without plus or minus", "34": "speed x how fast he turns, average size over the 4 moves", "53": "change in his distance from where he started ÷ the yards run in the window. 1 = straight away, -1 = straight back"}
BLANK = {"7": "his top speed in the play is under 0.5 yd/s", "53": "he runs less than 0.2 yd in the window"}


def readme(od, F, s):
    unit = {n.split()[0]: u for n, u, *_ in S3.FEATURES}; m = ~F.is_still & ~F.is_LB; q = F[m]; f3 = lambda v: f"{v:.4g}"; how = {"plain": "as it is", "log": "log(value + floor)", "sign x log": "sign x log(1 + size ÷ floor)"}
    T = md(pd.DataFrame([{"Feature": f"**{s[k]['name']}**", "Layer": " and ".join(s[k]["layers"]), "Unit": unit[k], "How it's worked out": HOW[k], "Blank when": BLANK.get(k, "never"), "Blank windows": f"{int(q[s[k]['name']].isna().sum()):,}"} for k in X.FINAL])); P = md(pd.DataFrame([{"Feature": s[k]["name"], "Step 1": how[s[k]["how"]], "Floor": f3(s[k]["floor"]) if s[k]["how"] != "plain" else "", "Cut off under": f3(s[k]["low"]), "Cut off over": f3(s[k]["high"]), "Take off": f3(s[k]["mean"]) if s[k]["how"] != "sign x log" else "nothing (0 stays 0)", "Divide by": f3(s[k]["sd"])} for k in X.FINAL])); g = lambda a: f"{len(a):,}"; b = F["shift"] == 0
    C = md(pd.DataFrame([{"Windows": n, "Games": g(F[c & (F.data == "games")]), "Combine": g(F[c & (F.data == "combine")])} for n, c in (("all, sliding", F.is_LB | True), ("all, back to back", b), ("still", F.is_still), ("LB", F.is_LB), ("without still and LB, sliding", m), ("without still and LB, back to back", m & b))]))
    (od / "README.md").write_text(f"""# v3.0 features: the final set

Decided by the user on 2026-12-24. **Speed layers: 1, 7, 9, 36. Angle layers: 20, 34, 36, 53.** The back-to-back and sliding layers use the same features. There are no types here.

| File | What |
|:--|:--|
| `windows.parquet` | every window with the 7 features, as they are and prepared, and what is saved beside them |
| `scaling.json` | how each feature is prepared |
| `report.md`, `check/` | the last check of the two lists |

## A window

4 moves = 5 frames = 0.4 s, on the smoothed path. Windows start at every frame from the snap (games) or the first frame (combine).

- **Back to back:** `shift` = 0. **Sliding:** all rows.
- `shift` = what is left when `first_frame` is divided by 4.

{C}

## The 7 features

{T}

- Blank windows are counted without still windows and LB. Blank is never 0. 7 is blank in {int(F[s['7']['name']].isna().sum())} windows, all of them still.
- **7 knows what comes after the window,** because it uses the top speed of the whole play. In a slow play a jog can be 100%. For the scores in step 4 and in `report.md`, routes and position only used the frames up to the throw. This table doesn't.
- Speeds, turns and accelerations come from the smoothed path. Turns take the shortest way.

## The same 7, prepared

Columns ending in "(prepared)". Every feature gets the same spread, so they can count the same.

{P}

- The order is: step 1, cut off, take off, divide. Set on back-to-back windows without still and LB, positions equal, games and combine half each. Used as it is for sliding.
- **Floor** = the middle size that tracking noise (0.5x) gives on straight steady runs.

## Saved beside each window, in no layer

| Column | What |
|:--|:--|
| `19 side` | side of the net turn: right (clockwise), left, or none if it is exactly 0 |
| `58 time since the start` | seconds from the snap or the start of the rep |
| `59 distance already run` | yards run before the window |
| `60 distance from where he started` | straight line from his first frame to the window's first frame, in yards |
| `is_still` | all 5 frames under 0.5 yd/s |
| `is_LB` | linebacker (only {F[F.is_LB].player.nunique()} players) |
| `data`, `play` | games or combine, and the number of the play or rep. **Use both together** |
| `player`, `position`, `year_group`, `first_frame`, `shift` | |

- **Still windows have numbers too, but they are mostly wobble.** Leave them out with `is_still`. `load()` leaves out still windows and LB.
- A very small net turn also has a side. It means little there.

## Using it

```python
from p1.feat3_final import load, new_play
X = load("back to back")            # or load("sliding"). used=False keeps still windows and LB
W = new_play(k, x, y)               # k = frames since the snap, raw x and y, 10 per second
```

`new_play` needs the **whole** play, because of 7. It gives the same feature columns as the table.

## Who is in it

{F[F.data == 'games'].play.nunique():,} game plays and {F[F.data == 'combine'].play.nunique():,} combine reps from {F.player.nunique()} development players. No test players, and none of the 60 plays to mark. Everything about how the features were chosen is in `CLAUDE_v3.0_features.md`.
""")


def main():
    od = X.folder(); ck = od / "check"; V, O, L, SZ, K = (pd.read_csv(ck / f"{f}.csv") for f in ("results", "differences", "lost", "sizes", "checks")); assert not K.wrong.any(); F = pd.read_parquet(od / "windows.parquet"); s = X.scaling(); readme(od, F, s)
    O = O.rename(columns={"diff": "diff_"}); val = {(r.kind, r.check, r.test, r.what, r.row): r for r in V.itertuples()}; dif = {(r.kind, r.check, r.test, r.what, r.a, r.b): r for r in O.itertuples()}; B, SL, AG = "back to back", "sliding", "sliding against back to back"
    v = lambda r, t, w="closer", k=B: f"{val[k, 'main', t, w, r].value:.1f}"; vr = lambda r, t, k=B: f"{(z := val[k, 'main', t, 'closer', r]).value:.1f} ({z.low:.1f} to {z.high:.1f})"; dv = lambda a, b, t, w="closer", k=B, c="main": dif[k, c, t, w, a, b]; clear = lambda z: z.low > 0 or z.high < 0; xr = lambda z: f"{sg(z.diff_)} ({sg(z.low)} to {sg(z.high)})" + ("" if clear(z) else ", unclear")
    chance = {"Row": "chance", **{T_[t]: "50" for t in TESTS}}
    def scores(k): return md(pd.DataFrame([{"Row": SHOW[r], **{T_[t]: vr(r, t, k) for t in TESTS}, **{f"10 closest: {t}": v(r, t, "ten", k) for t in TESTS}} for r in (*X.ROWS, *X.REFS)] + [{**chance, **{f"10 closest: {t}": v("chance", t, "ten", k) for t in TESTS}}]))
    def against(pairs, w="closer", k=B): return md(pd.DataFrame([{"Row": SHOW[a], "Against": SHOW[b], **{T_[t]: xr(dv(a, b, t, w, k)) for t in TESTS}} for a, b in pairs]))
    now = [(r, f"{r}, step 4") for r in LISTS]; refs = [(r, q) for r in LISTS for q in X.REFS]; seeds = md(pd.DataFrame([{"Row": SHOW[a], "Against": SHOW[b], **{T_[t]: " / ".join(sg(dv(a, b, t, c=c).diff_) for c in ("main", "seed 1", "seed 2")) for t in TESTS}} for a, b in now + refs])); slide = md(pd.DataFrame([{"Row": SHOW[r], **{T_[t]: xr(dif[AG, "main", t, "closer", r, r]) for t in TESTS}} for r in (*LISTS, *X.REFS)]))
    N = L[L.side == "both"]; old = pd.read_csv(out_dir(load_config(), "reports", "v3", "features", "step4") / "lost.csv"); old = old[old.side == "both"].set_index(["list", "feature"]); mean = lambda l, k, c, src=N: src[(src.list == l) & src.feature.isin([f for f in AVERAGED if k in (None, FROMS[f])])][c].mean(); ob = old.reset_index()
    lost = md(pd.DataFrame([{"From": SHOW[l], "All": f"{pc(mean(l, None, 'seed_1'))} / {pc(mean(l, None, 'seed_2'))}", "With 17 or 24 still in": pc(mean(l, None, "seed_1", ob)), **{SHOWN.get(k, k).capitalize(): f"{pc(mean(l, k, 'seed_1'))} / {pc(mean(l, k, 'seed_2'))}" for k in KINDS}, "5 worst": ", ".join(f"{num(r.feature)} ({pc(r.seed_1)})" for r in N[(N.list == l) & N.feature.isin(AVERAGED)].nsmallest(5, "seed_1").itertuples())} for l in LISTS]))
    U_ = N[N.list == "both lists"].set_index("feature"); cell = lambda l, f: "in the list" if (z := N[(N.list == l) & (N.feature == f)].iloc[0]).in_list else f"{pc(z.seed_1)} / {pc(z.seed_2)}"; low = [f for f in U_.index if not U_.in_list[f]]; low = sorted(low, key=lambda f: U_.seed_1[f]); poor = [f for f in low if min(U_.seed_1[f], U_.seed_2[f]) < .8]; gone = [S3.COL["17"], S3.COL["24"]]
    left = md(pd.DataFrame([{"Feature": nice(f), "Both lists": cell("both lists", f), "Before (9 features)": "in the list" if old.in_list["both lists", f] else pc(old.seed_1["both lists", f]), "Speed list": cell("speed list", f), "Angle list": cell("angle list", f), "Mark": "**can't be rebuilt well**" if f in poor else ""} for f in low if U_.seed_1[f] < .95 or f in gone]))
    three = lambda f: ", ".join(f"{t} {f(t)}" for t in TESTS); up = lambda a, b, k=B: three(lambda t: sg(dv(a, b, t, k=k).diff_) + ("" if clear(dv(a, b, t, k=k)) else " (unclear)")); mx = max(abs(dif[AG, "main", t, "closer", r, r].diff_) for r in LISTS for t in TESTS); other = [f for f in poor if f not in gone and num(f) not in ("59", "60")]; beside = [f for f in poor if num(f) in ("59", "60")]; size = md(SZ[(SZ.check == "main") & (SZ.kind == B)][["test", "plays", "players"]].rename(columns=str.capitalize))
    (od / "report.md").write_text(f"""# v3.0 features: the final set and one last check

The set itself is explained in `README.md`. Here: do the two final lists still do as well as the old lists of 5? Scores = how often the play with the same route, drill or position is the closer one, **50% is chance.** Differences are in points.

## Plain answer

- **Taking out 17 and 24 didn't hurt the scores.** Against the old lists: speed {up(*now[0])}. Angle {up(*now[1])}. Both together {up(*now[2])}.
- **Next to layer 4's 6 features,** both together: {up('both lists', U.SIX)}. **Next to average speed alone:** {up('both lists', U.AVG)}.
- **What is lost: {' and '.join(poor and [num(f) for f in gone if f in poor])} can't be rebuilt from what is left.** Both lists together rebuild 17 at {pc(U_.seed_1[gone[0]])} and 24 at {pc(U_.seed_1[gone[1]])}. On average {pc(mean('both lists', None, 'seed_1'))} of the 37 features is rebuilt, against {pc(mean('both lists', None, 'seed_1', ob))} before.{' Also under 80%: ' + ' and '.join(f'{num(f)} ({pc(U_.seed_1[f])}, was {pc(old.seed_1["both lists", f])})' for f in beside) + '. Both are saved beside each window, so they are not lost.' if beside else ''}{' And: ' + ', '.join(other) + '.' if other else ' Every other feature stays at 93% or more.'}
- **The angle list alone rebuilds less:** {pc(mean('angle list', None, 'seed_1'))} on average, against {pc(mean('angle list', None, 'seed_1', ob))} with 24. The speed list goes from {pc(mean('speed list', None, 'seed_1', ob))} to {pc(mean('speed list', None, 'seed_1'))}.
- **So the layers can't say** if he sped up and slowed down inside one window (17), or if his turn got sharper or wider (24). The order inside a window is mostly gone.
- **Sliding windows give nearly the same scores,** at most {mx:.1f} points different.
- The final set is saved: {len(F):,} windows with the 7 features, as they are and prepared.

## The scores, back to back

With the 95% range over players. **10 closest** = share of the 10 closest plays with the same label.

{scores(B)}

### Against the old lists

{against(now)}

The 10 closest:

{against(now, 'ten')}

### Against layer 4's 6 features and average speed

{against(refs)}

The 10 closest:

{against(refs, 'ten')}

- "Unclear" = the range includes 0.

### Seeds

All plays (position: pick 1) / seed 1 / seed 2. As in step 4: each seed is a random two thirds of the plays for routes and drills, and another random pick of plays for position.

{seeds}

## Sliding windows

**The scoring allows it.** Window 1 meets window 1, window 2 meets window 2, only now at every frame instead of every fourth. Same plays, partners and preparation.

{scores(SL)}

Sliding against back to back:

{slide}

- Neighboring windows share 3 of 4 moves, so sliding adds little that is new. The ranges draw players, not windows, so they aren't too narrow because of it.

## What is lost

Seed 1 / seed 2, step 3's models. Averages leave out 59 and 60, and 19 counts by its size. "With 17 or 24 still in" = step 4's lists.

{lost}

Under 95% from both lists, and 17 and 24. **Can't be rebuilt well** = under 80%, as before.

{left}

## What this can't tell

- **If 17 and 24 matter for something else.** Routes, drills and position don't need them. Another question might.
- **Nothing here is a fresh test.** The same development players were used in every step, and 17 and 24 stopped after their step 4 scores. So a gain here was expected.
- How the features should become types. That gets its own plan.

## Choices that weren't in the request

1. Sliding uses the preparation set on back-to-back windows.
2. The final table also holds still windows and LB, marked.
3. 19's side is "none" when the net turn is exactly 0 ({int((F['19 side'] == 'none').sum()):,} windows).
4. `new_play` in `p1/feat3_final.py` makes the same columns for a new play.

## Checks

{md(pd.DataFrame({"Check": K.check, "Wrong": K.wrong.map('{:,}'.format), "Of": K.of.map('{:,}'.format), "Note": K.note.fillna("")}))}

{size}

Everything: `check/results.csv`, `check/differences.csv` (all with ranges), `check/lost.csv`.
""")
    print("report written; under 80%:", poor)


if __name__ == "__main__":
    main()
