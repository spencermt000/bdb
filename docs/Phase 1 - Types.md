---
type: experiment
status: v3.0 saved
code: "CLAUDE_v3.0_analyses.md in bdb, out/reports/v3/analyses/, out/reports/v3/final/"
as_of: 2026-12-25
---

# Phase 1 - Types for the new layers

**Question:** How do the windows get turned into types, and do sliding windows give something that fixed windows don't?

**Where it is now:** The types are decided: the splitting rule with limit 0.75, for fixed and sliding windows. Six analyses led to that. They are saved as v3.0, and phase 2 is next.

The features are in [[Phase 1 - Features]].

## The types

| Layer | Fixed | Sliding |
|---|---:|---:|
| Speed | 13 types | 11 types |
| Angle | 18 types | 17 types |

Windows where he stands still are kept apart from these. A type number only means something inside its own layer.

**Saved in** `bdb/out/reports/v3/final/`. The report there has all four type tables. `windows_and_types` in `p1/v3final.py` gives the windows and types of a new play. It needs the whole play, because one feature uses his top speed in that play.

## Decided

- **The splitting rule makes the types, with limit 0.75** for speed and angle.
- **Both fixed and sliding windows are used,** each in its own layers.
- **Each layer gets its own set of types,** no matter how many layers there are.
- **Speed change (9) goes in as it is,** without a log. Only the extremes are cut off.
- **Turn size (20) keeps its log, with a larger floor:** 8.6° instead of 0.87°. Differences the size of tracking noise count for less.
- **Slow windows (under 2 yd/s) keep helping to make the types.**
- Everything else is prepared as before.

## How the types are made

Start with one group, and split it as long as more than 5% of its windows are farther from its average than the limit. Every feature counts the same. Three limits were tried: 0.5, 0.75 and 1.0. **0.75 was picked:**
- At 0.5 there are about 50 speed types and 65 angle types, and some keep only about a third of their windows with noise.
- At 1.0 sharp and mild movements share types again. Hard braking has no type of its own.
- At 0.75 they come apart, and most types hold up to noise.

"Fixed" means windows back to back: frames 1 to 5, 5 to 9, 9 to 13. "Sliding" means one starting at every frame.

## What we found

Analyses 1 to 4 used the old preparation. Analysis 6 ran them again with the new one.

### 1. Do fixed and sliding make different types?
**No, nearly the same.** They agree 0.81 to 0.93 for speed and 0.94 to 0.99 for angle (1 = the same). So the difference is in how a play gets read, not in the vocabulary.

### 2. What do fixed windows miss?
**Not much.** "Cut in two" means no fixed window holds 75% of the movement.

| Movement (0.4 s) | Cut in two | Games | Combine |
|---|---:|---:|---:|
| Turn of 30° or more | 0.6% | 0.4% | 0.8% |
| Loses 1.5 yd/s or more | 8.4% | 3.8% | 13.0% |
| Gains 1.5 yd/s or more | 3.7% | 2.1% | 5.4% |

- **Slow turns are the weak spot.** 15% of the turns under 2 yd/s are cut in two. They aren't in the table, and they are about three quarters of the sharp turns after the first 0.5 s.
- 5.7% of plays have at least one movement cut in two (1.6% in games, 9.8% in the combine).
- Sliding can't lose this one, because it has every window.

### 3. What does a play look like when sliding reads it?
A run is the same type in windows that follow each other. At limit 0.75:

| | Speed | Angle |
|---|---:|---:|
| Sliding runs per play | 11.7 | 13.4 |
| Fixed runs per play | 9.2 | 9.2 |
| Middle length of a sliding run | 4 frames | 3 frames |
| Flicker: another type for 1 or 2 frames and back | 3% of runs | 7% of runs |
| Passing through: 1 or 2 frames between two other types | 21% of runs | 29% of runs |

- **Hardly any flicker, but a lot of passing through.**
- **A long run doesn't prove one long movement.** From 9 frames on, the same type is no more common than in other players' plays.

### 4. What are the sliding types?
At limit 0.75 there were 13 for speed and 13 for angle.

- **No type exists only because the window slides.** Each one has a fixed type that is nearly the same.
- **Some are often half-views,** the edge of a stronger movement: speed 6, 10 and 11 (16% of the time) and angle 8, 9, 11, 12 and 13 (9%).
- **The problem:** sharp and mild movements shared types. The hardest braking type ran from losing 0.2 to losing 2.1 yd/s. The sharpest angle type ran from 22° to 158°, or 19° to 50° without its slow windows.

### 5. Does preparing turn and speed change differently fix that?
**Mostly.** The log made 2° and 5° count as far apart as 45° and 90°. Four versions were compared, with 13 types per layer (sliding, 0.75):

| | Old | Larger floor | Square root | As it is |
|---|---:|---:|---:|---:|
| Turns of 30 to 60° in a mild type | 81% | 60% | 76% | 51% |
| Turns of 60 to 90° in a mild type | 73% | 7% | 4% | 4% |
| Turns of 90° or more in a mild type | 49% | 0% | 0% | 0% |
| Hardest braking type, yd/s | -2.1 to -0.2 | -2.0 to -0.2 | -2.1 to -0.2 | -2.4 to -1.2 |
| Angle keeps its type with noise | 86% | 87% | 86% | 88% |
| Speed keeps its type with noise | 90% | 91% | 91% | 92% |
| Angle, drills score against the old | | -0.3 | -0.4 | -1.1 |

- **Speed change as it is,** because at 0.75 only that gives hard braking its own type. Routes and drills don't change, and position goes up 0.7 points.
- **Larger floor for turn.** It fixes most of the mixing and costs little. "As it is" costs more on drills, and puts 30% of the time in one type that mixes 1° and 12°.
- **Slow windows stay in,** because players slow down for their hardest cuts. With the larger floor, most of the sharpest slow turns land in a few types that are mostly slow windows (6% of the time): two with 13 types, three with 17. Direction is shaky there, so those need care.
- **What it doesn't fix:** the types for the sharpest slow turns are still wide.
- **Limit 1.0 is too wide** in every version.
- At limit 0.75 this gives 11 speed types and 17 angle types (sliding).

### 6. Do the answers still hold with the new types?
**Mostly yes.** All at limit 0.75.

| | Old | New |
|---|---:|---:|
| Fixed and sliding agree, speed (1 = the same) | 0.93 | 0.80 |
| Fixed and sliding agree, angle | 0.99 | 0.98 |
| Fixed window loses the type of a sharp turn | 8% | 16% |
| Fixed window loses the type of a hard brake | 9% | 18% |
| Fixed window loses the type of a hard speed-up | 10% | 26% |
| Sliding runs per play, speed | 11.7 | 10.9 |
| Sliding runs per play, angle | 13.4 | 14.2 |
| Both lists together, routes | 59.5% | 59.4% |
| Both lists together, drills | 92.1% | 91.6% |
| Both lists together, position | 66.1% | 66.8% |

- **Speed agrees less because of one big group.** It sits right on the 5% line, so it gets split in fixed and not in sliding. Starting the fixed windows at another frame does the same.
- **Fixed windows lose more types,** probably because sharp and mild now have different ones. For speed-ups it is nearly always a type close by. (With fixed types.)
- **Still true:** every sliding type has a fixed type close to it, there is little flicker, and from about 9 frames on a type says little about what comes later.

**Can the types that are mostly slow windows be trusted?** Sliding, share of windows that keep their type with noise. The real noise for slow windows is probably between the two.

| Type | 0.5x noise | 1x noise |
|---|---:|---:|
| Speed 4 | 96% | 93% |
| Speed 7 | 92% | 84% |
| Angle 6, about 62° | 91% | 84% |
| Angle 15, about 114° | 91% | 84% |
| Angle 17, about 133° | 87% | 78% |

## Be careful with in phase 2

| | Angle, fixed | Angle, sliding |
|---|---|---|
| Often change type with noise (they keep 62 to 73% of their windows) | 9, 11, 12, 13, 14 | 10, 11, 12, 13 |
| A big turn, but left and right can swap with noise | 18 | 17 |

- **The first group** is mostly small turns, about 7 to 8% of the time.
- **Fixed 18 and sliding 17 are also wide.** Only 73% of their windows are within the limit. About 1.5% of the time.
- **No speed type has this problem.** They all keep at least 82% of their windows.
- **Half-views:** some types are often just the edge of a stronger movement. The windows around them say which it is.

## Next

- Phase 2: build the variable-length vocabulary from these layers.

## Still open

- K = 6 or K = 8.
