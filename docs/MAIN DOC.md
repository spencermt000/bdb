# I. Phase 0: Overview
## a. Competition Goal

From the 2027 Big Data Bowl competition page:

> The goal of this year's competition is to better understand how player movement during Combine drills translates to performance on the field during the NFL regular season.

- The analysis should be something coaches, scouts and front offices can understand and use, like a new metric or a comparison of movement traits across positions.
- It's encouraged to focus on something small: one part of movement, one position group, or one drill.

## b. Available Data

Everything is about 510 rookies from the 2023, 2024 and 2025 drafts.

| Data | What's in it |
|---|---|
| **Combine tracking** | 6,310 drill reps at 10 Hz: the 40, shuttle, 3-cone and position drills. No facing (orientation) |
| **Game tracking** | The same players in NFL games, 2023 to 2025, at 10 Hz. Has facing and event tags (snap, throw, tackle) |
| **Player-play** | 316,338 rows, one per player per play: route, coverage, down and distance, and results like separation, pressure and tackles |
| **Combine results** | Height, weight, 40, shuttle, 3-cone, jumps, bench, and Next Gen Stats scores |
| **Career** | Snaps, games started, Pro Bowls, All-Pros |
| **Players and games** | Position, college, draft pick, schedule |

- The game tracking only has these rookies. The other players on the field and the ball aren't in it.
- Every column is explained in the data dictionary (`data_dictionary.md` in the project files).

### 1. Preprocessing

1. **Pick the plays.** WRs need a charted route and DBs a coverage assignment. Everyone else needs a play where at least one of those was charted. RBs and FBs are left out.
2. **Clean.** Plays with no snap tag, missing frames or impossible jumps in the tracking are dropped. That leaves 161,304 game clips (one player on one play) and 6,283 combine reps.
3. **Trim.** A game clip runs from the snap to the event that ends the play, like a tackle or an incompletion. Frames after the catch are kept.
4. **Smooth.** x and y are lightly smoothed (Savitzky-Golay, 5 frames, order 2). Speed, acceleration and direction are worked out from the smoothed x and y, not taken from the raw columns.
5. **Split by player.** 75 test players are locked until the end. The other 433 are the development players, in 5 folds.

| | WR | TE | DB | EDGE | DL | OL | LB | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Development | 90 | 36 | 100 | 26 | 75 | 103 | 3 | 433 |
| Test | 16 | 6 | 18 | 4 | 13 | 18 | 0 | 75 |

The 4 layers use up to 60 plays per development player, about 17,300 game plays, and about 5,300 combine reps. LB has too few players to help make the types.

## c. Basic Idea

Describe how any player moves, in games and at the combine, in one language.

- **Learn it from everybody.** The language comes from all positions, not from one position or one drill.
- **No movement categories picked in advance.** Nothing starts out as a "cut" or a "break". The types come from the tracking and only get numbers.
- **Cut, then sort.** Each play is cut into pieces, and similar pieces get the same type. A play can then be read as a sequence of types.
- **Use it to connect the combine to games.** Once both are in the same language, we can ask how often a movement happens, how steady it is, how well a player does it, how much it matters, and how his combine movement relates to his game movement.



# II. Phase 1: The 4 Layers

The same movement is read in four separate ways. Each layer cuts the play in its own places and has its own types. All four use only the smoothed x and y, and left and right count as the same.

## a. Layer One: Path [[Layer 1 - Path]]

**What it reads:** the shape of the path. No speed, direction or time.

- **Cutting:** go forward along the path and cut once it's about 0.44 yd longer than the straight line from where the segment started.
- **Types:** 181, made from game segments only. Segments are compared by shape at the same size. 18 types hold 90% of segments.
- **How steady:** 91% of segments keep their type after a little added noise.
- **Combine:** 97% of combine segments fit a type, even though the types came from games.
- **Main limit:** it says little about the route. A play with the same route is the closer one 52% of the time, and 50% is chance.

## b. Layer Two: Speed/Acceleration [[Layer 2 - Speed]]

**What it reads:** how he speeds up and slows down.

- **Cutting:** cut where speed stops rising or stops falling, as long as it changes by at least 0.4 yd/s on both sides. That's about 2 cuts per game play and 2.5 per combine rep.
- **Types:** 156, made from games and combine together. Each one is a pattern of speed (% of his max on that play) and acceleration.
- **How steady:** 88% of game segments keep their type after a little added noise.
- **Combine:** about 98% of finished segments from new players fit a type, in games and in the combine. Two players in the same drill share a type 21% of the time, against 4% in different drills.
- **Main limit:** the types describe the speed change, not the player.

## c. Layer Three:  Angle [[Layer 3 - Angle]]

**What it reads:** how he turns, meaning how much and how fast. Which way he's going is saved beside the type, not in it.

- **Cutting:** add up all his turning over the play and cut wherever the rate changes. Flat is close to a hold, a gentle climb is a bend, a steep one is a sharp turn. That's 4.6 pieces per game play and 5.8 per combine rep.
- **Types:** 48, on a plain grid of amount turned by how fast. Shared by games and combine. 16 types hold 90% of pieces.
- **How steady:** 68% of pieces keep their type after a little added noise, and 94% stay in the same type or one next to it.
- **What it adds:** guessing the WR route goes from 41.9% with path and speed to 53.4% with angle types and direction. Most of that gain is direction.
- **Main limit:** it doesn't help tell drills apart or match a player's combine to his games.

## d. Layer Four: Fixed-Length  [[Layer 4 - Fixed]]

**What it reads:** what happens in every 0.4 s.

- **Cutting:** there are no cuts to find. Every play is chopped into 0.4 s pieces from the snap, or from the start of the rep.
- **Types:** 18, shared by games and combine, made from 6 numbers per piece: net turn, bulge, sideways acceleration, speed range, speed variation and net speed change. A direction group from 1 to 5 sits beside the type, so 3.1 is type 3 going in direction 1.
- **How steady:** 77% of pieces keep their type after a little added noise. Types made from two halves of the players match 0.95 (1 = the same).
- **What it adds:** with direction, a play with the same WR route is the closer one 61.4% of the time, against 57.1% without. 50% is chance.
- **Main limit:** average speed with direction does just as well on routes (61.3%). Matching a player's combine to his own games is about chance (50.9%).

## e. Analyzing the 4 views



## f. The New 4 Layers (in progress) [[Phase 1 - Features]] [[Phase 1 - Types]]

Layers a to d are v1.0 and stay saved. A new version is being built where every layer is fixed length, so there are no cuts to find. There is no path layer.

- **Windows:** all K = 4 (4 moves, 0.4 s). Speed and angle each get one layer with windows back to back, and one with sliding windows that start at every frame.
- **Features:** 45 went in and 7 are left after checking for noise, near-copies, what each one adds, and if they help tell plays apart.
	- **Speed:** average speed, % of his top speed in that play, net speed change, total acceleration.
	- **Angle:** net turn, sideways acceleration, total acceleration, moving away from or back toward his start.
- **Saved beside the types:** left or right, time since the start, distance already run, and distance from where he started.
- **Types:** made with the splitting rule, limit 0.75. Each layer has its own set. Saved as v3.0.
	- **Speed:** 13 types with fixed windows, 11 with sliding.
	- **Angle:** 18 types with fixed windows, 17 with sliding.
	- Fixed and sliding windows make nearly the same types. The difference is in how they read a play.
	- The types mixed sharp and mild movements, so two features are prepared differently now: net speed change goes in without a log, and net turn keeps its log with a larger floor (8.6°).
	- Windows under 2 yd/s stay in, because players slow down for their hardest cuts.
- **Checked again with the new types:** most answers held. The types that are mostly slow windows hold up to noise too.
- **Next:** phase 2, where the variable-length vocabulary gets built from these layers.



# Phase 2: Building off the 4 Layers





