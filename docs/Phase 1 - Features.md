---
type: experiment
status: features chosen, two are prepared differently since 2026-12-25
code: "CLAUDE_v3.0_features.md in bdb, out/reports/v3/features/"
as_of: 2026-12-25
---

# Phase 1 - Features for the new 4 layers

**Question:** Which features should the new speed and angle layers be made from?

**Where it is now:** The features are chosen. 45 went in, and 7 are left: 4 for speed and 4 for angle, with one in both. The final lists are checked and saved. The types made from them are in [[Phase 1 - Types]]. The v1.0 layers stay saved as they are.

## The new layers

Every window is 4 moves (5 frames, 0.4 s). There is no path layer.

| Layer | Focus | Windows |
|---|---|---|
| 1 | Speed | Back to back: frames 1 to 5, 5 to 9, 9 to 13 |
| 2 | Angle | Back to back |
| 3 | Speed | Sliding, one starting at every frame: 1 to 5, 2 to 6, 3 to 7 |
| 4 | Angle | Sliding |

- The variable-length vocabulary gets built from these in phase 2.
- **Back to back and sliding use the same features.** Steps 1 to 3 gave nearly the same results on both.
- **No game-only features.** If the combine doesn't have it, it isn't used. That includes facing.

## The features now

The numbers come from the first brainstorm list of 68.

**Speed layer**

| # | Feature | What it says |
|---:|---|---|
| 1 | Average speed | How fast he is |
| 7 | % of his top speed in that play | How close he is to his fastest moment in the play |
| 9 | Net speed change | Faster or slower, and by how much |
| 36 | Average total acceleration | How hard he's working: speeding up, braking and turning together |

**Angle layer**

| # | Feature | What it says |
|---:|---|---|
| 20 | Net turn, size only | How much he turned |
| 34 | Average sideways acceleration | How hard he turns for his speed |
| 36 | Average total acceleration | The same one as in the speed layer |
| 53 | Away from or back toward his start | 1 = straight away, -1 = straight back |

**Saved next to each window, not in the types**
- **Left or right (19).** With the side inside, the same cut to the left and to the right would be two types. Phase 2 needs the side: left then right is an S, left then left is a U-turn.
- **Distance already run (59) and distance from where he started (60).** Inside the types, the same cut at 3 yards and at 20 yards would get different types.
- **Time since the start (58).** The same reason: a cut early and a cut late in the play should be one type.

**How two of them are prepared (changed 2026-12-25)**
- **9 net speed change** goes in as it is, without a log. Only the extremes are cut off.
- **20 net turn** keeps its log, with a floor of 8.6° instead of 0.87°.
- **Why:** the old log made small differences count as much as big ones, so sharp and mild movements ended up in the same types. The details are in [[Phase 1 - Types]].
- The scores below were made with the old preparation. The new one changes them little: speed gains 0.7 points on position, and angle loses 0.3 on drills and gains 0.2 on position. The feature selection wasn't run again.

## How we got there

### Step 0: build them
All 45 measured on 318,655 back-to-back and 1,240,902 sliding windows, from 17,256 game plays and 5,344 combine reps. Development players only. Every check passed.

- **Changed on the way:** 7 now uses his top speed in that play, not his best over all plays. So a jog can be 100% in a slow play.
- Not much happens *inside* 0.4 s. He's nearly always just speeding up or slowing down, and bending one way or not at all.

### Step 1: is anything broken, flat or noisy?
Nothing was broken. 8 features stopped here:

| # | Feature | Why |
|---:|---|---|
| 25 | Switches between left and right | 98% of windows have the same value |
| 26 | One clean turn or a wiggle | 91% have the same value, 36% blank |
| 16 | Dip or burst | 80% have the same value |
| 42 | When he brakes hardest | 73% blank, light noise changes the answer 27% of the time |
| 43 | When he turns sharpest | 38% blank, light noise changes the answer 27% of the time |
| 32 | Where the path bends most | 36% blank, and noisy |
| 66 | Wobble | Partly measures the tracking system, not the player |
| 18 | Jerk | The same, less strongly |

17 and 24 are a bit noisy too, but they stayed. They say if something came early or late in the window, and they're never blank.

### Step 2: how related are they?
Most of the 37 left were near-copies. At a closeness of 0.9, 28 of the 38 columns fell into 8 families.

| Family | Features | Stayed |
|---|---|---|
| How fast he is | 1, 2, 3, 4, 5, 6, 28, 40 | 1 |
| Speed change | 9, 11, 13 | 9 |
| Speed change, relative | 10, 12 | 10 |
| How much he turns | 19, 20, 21, 22, 23, 27, 29 | 20 (19 saved beside) |
| Sideways acceleration | 34, 35 | 34 |
| Total acceleration | 36, 37 | 36 |
| Losing speed | 39, 44 | None. 9 tells 96% about 39 and 90% about 44 |
| Power | 41a, 41b | 41a |

- **Some copies only go one way.** 9 net speed change tells 96% about 11 speed range, but 11 tells only 21% about 9, because it can't say if he sped up or slowed down.
- **Body weight is out** (40, 41b). It changed almost nothing.
- **In no family, stayed:** 7, 15, 17, 24, 38, 53.
- **In no family, dropped:** 14 hardest speed-up (0.94 close to 9) and 8 share standing still (0 in 92% of windows).

### Step 3: what does each one add?
Each feature was guessed from the others in its layer, with 2 seeds. The seeds agree within 0.3 points. What can't be guessed is the feature's own.

| Layer | Feature | Its own | Noise in it | |
|---|---|---:|---:|---|
| Speed | 1 Average speed | 1% | 0% | Stayed |
| Speed | 7 % of his top speed in that play | 18% | 0% | Stayed |
| Speed | 9 Net speed change | 0% | 1% | Stayed |
| Speed | 17 First half against second half | 37% | 26% | Stayed |
| Speed | 36 Average total acceleration | 34% | 2% | Stayed |
| Speed | 10 Speed change as % | 0% | 2% | Out |
| Speed | 15 Hardest brake | 3% | 10% | Out |
| Speed | 41a Power, without body weight | 1% | 5% | Out |
| Angle | 20 Net turn, size only | 13% | 10% | Stayed |
| Angle | 24 Tightening or opening up | 79% | 38% | Stayed |
| Angle | 34 Average sideways acceleration | 1% | 8% | Stayed |
| Angle | 36 Average total acceleration | 1% | 2% | Stayed |
| Angle | 53 Away from or back toward his start | 66% | 2% | Stayed |
| Angle | 38 Share of the effort that is turning | 0% | 5% | Out |

- **"Almost nothing of its own" doesn't mean it can go.** Features that explain each other all look replaceable, but only some of them can go. So they were also taken out one at a time.
- **Speed:** going from 8 features to 5 takes the rebuilding score from 94% to 91%. At 4 it falls to 85%.
- **Angle:** without 38 it stays at 83%. At 4 it falls to 73%.
- **9 instead of 41a.** The test's own last 5 for speed had 41a. The two say nearly the same thing, and 9 is simpler and has less noise in it. This exact list of 5 wasn't tested in step 3.
- **Dropping features in step 2 lost almost nothing.** The two full lists together rebuild every dropped feature at 94% or better. The exceptions are 59 (81%) and 60 (79%), which are saved beside each window.

### Step 4: are the lists useful?
How often is the play with the same route, drill or position the closer one? 50% is chance.

| | Routes | Drills | Position |
|---|---:|---:|---:|
| Speed list (with 17) | 57.8% | 88.2% | 67.9% |
| Speed list without 17 | 58.6% | 90.5% | 68.5% |
| Angle list (with 24) | 56.5% | 88.5% | 59.9% |
| Angle list without 24 | 57.1% | 90.6% | 61.7% |
| Both lists (with 17 and 24) | 58.1% | 89.4% | 65.0% |
| Layer 4's 6 features (v1.0) | 58.7% | 88.7% | 62.3% |
| Average speed alone | 57.0% | 90.3% | 68.0% |

- **17 and 24 went out.** All three scores go up without them. They were also marked as noisy in step 1, and noise is 26% of 17 and 38% of 24 (step 3). They're close to 0 in most windows, so small noisy differences count too much.
- **What that costs:** nothing in the types says anymore if something came early or late inside a window. Phase 2 can still get some of that from which window comes next.
- **36 stayed.** Scores go down without it. Position in the angle list falls by 5.4 points.
- **9 stayed instead of 41a.** 41a scored only 0.2 to 0.5 points higher.
- **Average speed alone is hard to beat,** because drills and positions really do differ in how fast people run. The lists are better at finding the closest plays: 28% of the 10 closest have the same route, against 23% for average speed. It stays the one to beat once there are types.
- **This was a check, not a fresh test.** Steps 1 to 4 all used the same development players.

### Last check: the final lists
Same scores as step 4, with 17 and 24 both out.

| | Routes | Drills | Position |
|---|---:|---:|---:|
| Speed: 1, 7, 9, 36 | 58.6% | 90.5% | 68.5% |
| Angle: 20, 34, 36, 53 | 57.1% | 90.6% | 61.7% |
| Both together | 59.0% | 91.9% | 66.0% |
| Average speed alone | 57.0% | 90.3% | 68.0% |

- **Both together now beat average speed alone** on routes and drills, but not on position.
- **Sliding windows** change these by 0.5 points at most.
- **What is lost:** both lists still rebuild 96% of the 37 features on average. 17 and 24 can't be rebuilt (about 50%), so what comes early or late inside a window is mostly gone.
- **Saved in** `out/reports/v3/features/final/`: all 1,240,902 windows with the 7 features, and how to prepare a new play the same way.

## Next

- **The types,** see [[Phase 1 - Types]].

## Still open

- K = 6 or K = 8. Longer windows have more room for shape, but that isn't tested.
