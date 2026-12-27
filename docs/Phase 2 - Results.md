---
type: results
phase: 2
status: in progress
code: "PHASE2.md in bdb, out/reports/phase2/"
as_of: 2026-12-24
---

# Phase 2 - Results

**Question:** What do the four layers say together, can types be made out of them, and does anything in them carry the player or the outcome?

**Where it is now:** 13 runs done (the two tables, B5, B6, B7, T2, A4, A1, A2, C8, C9, D11, D13, D12). The layers clearly belong together in time, but merging them into one type set loses information, and at the level of a piece or a cut they describe the movement and not the mover. Everything else in `PHASE2.md` is still a draft. Nothing is committed.

This note covers only the runs that have finished. The problem statement is [[Phase 2 - MAIN]]. The P1 to P3 ideas (predicting across layers, attention, Bayesian) are in [[Phase 2. Transcripts]] and have not run.

## Setup

- **Data:** 17,256 game plays and 5,344 combine reps, development players only, 60 hand-marking plays out. LB placed and marked, builds nothing. Games and combine kept apart in every table, positions equal.
- **The four layers are frozen** (path 181, speed 156, angle 48, layer 4 18 + direction). Phase 2 reads their saved outputs.
- **Time is the axis.** Every layer sits on the 0.1 s frame clock from the snap. No layer is the main one.
- **Cut-off pieces are marked, not filled.** Most tables are given for frames with no cut-off layer (52% of frames) and again for all frames.
- **Luck sits beside every number:** shuffled players, shuffled order inside the play, the same cuts moved to random frames, or the layers slid against each other by at least a quarter of the play. Unseen players throughout, 5 folds.
- **Terms.** *Fill A* = the type's average numbers at every frame of that type. *Fill B* = his own numbers at that frame. *Past-only* = columns that use only frames up to now (speed, max so far, yards so far, turn so far, direction), no types, no piece lengths. *Clear* = the 95% range leaves out the luck value.

## The two tables

- `pieces.parquet`: 555,171 pieces, all four layers stacked, with the same context columns on every row (moment in play, what he was asked to do, the play, the outcome, the drill).
- `frames.parquet`: 1,331,302 frames, four blocks (type, where in the piece, length) each with fill A and fill B, direction as its own block, marks, and the past-only columns.
- Every cut, type and mark equals the saved layers. The known combination counts come back (90,281 in games, 35,524 in the combine). 200 frames recomputed from raw x and y with separate code match. Full run 1.2 minutes.
- **What they showed before any experiment:** only 52% of frames are in no cut-off piece (path 33%, speed 37%, angle 28% of frames are in one), and 0.8% of those come from the last fifth of plays. Outcomes among the plays in use are rarer than the whole dataset suggests: separation at the throw (WR 3,238 plays, 70 players; TE 1,118, 28), get-off (DL 2,929, 61; EDGE 901, 23), pressure allowed (OL 359, 72), targets (WR 596). Sacks and tackles for loss are a few dozen plays. DB has no outcome of its own.

## Group B: frequency across factors

### B5. Which types go with which factors
Share of pieces per type inside each factor level, divided by the share over all, with ranges from 1,000 redraws of players.
- **Combine: the drill decides,** in all four layers. 70 to 82% of drill ratios are clear, luck 7 to 8%.
- **Games: position (52 to 78% clear, luck 6 to 7%) and route (46 to 67%, luck 7 to 9%).** Formation and coverage type do nearly nothing. Moment in the play looks strong but 28 to 54% is clear after shuffling inside the play, so only the part above that counts.
- **Coverage assignment:** differences between assignments are real but small. Layer 4 23% clear without NO_ASSIGNMENT (luck 7), speed 32% (luck 9). NO_ASSIGNMENT is mostly DL and EDGE, so without it almost only DB plays are left.
- **In cut-off pieces, clear ratios point the same way only 54 to 61% of the time.** Finished pieces are the result.
- *Clear doesn't mean large.* With this many pieces, small differences are clear. B6 says how much a factor really tells you.

### B6. Which factors move the types most
How much of the uncertainty about the type goes away when the factor is known (0% nothing, 100% always sure), unseen players.

| | Path | Speed | Angle | Layer 4 |
|---|---:|---:|---:|---:|
| Games, all factors together | 4% | 15% | 5% | 8% |
| Combine, all factors together | 21% | 34% | 12% | 19% |
| Combine, drill alone | 20% | 30% | 11% | 12% |

- **In games, no factor says much about which type he is in.** The moment in the play is the largest single factor for speed (8%), layer 4 (8%) and angle (4%). Route 1 to 3% for WR and TE. Formation, coverage type and pass rushers 0 to 0.2%.
- **The player adds nothing (0.0%) beyond his position,** in every layer. This is per piece; it doesn't test whether many pieces together carry him.
- **Coverage assignment without NO_ASSIGNMENT: 0.0% in all four.** What little there was came from having an assignment or not.
- **What it means:** the types are mostly about *how he moved*, not what the play sheet said. For a universal vocabulary that is what you want. For a player metric from type shares, it closes the door.

### B7. Which types happen together
Pairs of types at the same frame, against the product of their own frequencies, inside position, with ranges from redrawing players and slid layers as luck.
- **Far more than luck:** 592 pairs at least twice as often as expected in games, 473 in the combine. Slid layers: 4 and 39.
- **Angle and layer 4 are the closest pair** (fast turns, angle 9, 13, 20 with layer 4 types 17 and 18, about 17 to 20 times expected). Speed and layer 4 next (271 strong pairs). Both are partly the same thing seen twice.
- **Path and speed go together least** (19 strong pairs in games). They share the least by construction, so their links say the most about how players actually move.
- 20 to 57% of slid pairs are "clear" too, because some plays have more of everything. Use the size of the ratio, not clear alone.

## Group T: types out of the four layers

### T2. Types of combinations
The four-type combination at a frame, merged where close in every layer by its own limit (version 1), or clustered on the sum of the four gaps (version 2, on the common combinations only).
- **How many are really different:** 90,281 combinations in games become 9,192 types; 31 hold half of the frames (3,707 before) and 493 hold 90%. Combine: 35,524 become 4,908, 24 hold half.
- **Do they know more than the four labels side by side? No.** In all six tests (position and moment in games and combine, route, drill), every merged set does worse than the four labels as four separate inputs, and the ranges leave no doubt. Drill: 49% of uncertainty gone with the four labels, at most 31% with a merged set.
- **The merging is not only luck:** slid layers need 89 types for half the frames in games instead of 27.
- **The borders are arbitrary:** 83% of game frames and 70% of combine frames are within the limits of 2 or more version 1 types. Version 2 fits only about 70% of frames. Four layers together are less steady under noise than any one of them (64% keep their version 1 type at 0.5x, against 77 to 91% for single layers), because one changed layer changes the combination.
- **Decision (user, 2026-12-23): the four labels stay separate.** T2's types are saved for reference and used by nothing. This closes the *per-frame* version of the question only; T5 and T7 (windows, words) would test whether merging helps with order. Not run.

## Group A: the frame row

### A4. How much is just the clock
Share of the row's spread explained by time since snap, position and side alone, unseen players.
- **Fill A 30%, fill B 36%, past-only 51%.** Yards so far (83%) and max speed so far (71%) are nearly a clock by themselves.
- **Layer 4's block is 60% clock by design:** its place in the piece repeats every 4 frames. Its type numbers alone are at 25%.
- **Direction in games is 60% explained, but 52 of that is position,** not time: offense and defense run different ways.
- **The drill adds a lot** (fill B 34 to 54%), **the route little** (33 to 39%).
- Two thirds of the full row is not the clock. That doesn't make it useful; A1 and A2 test that.

### A1. His own numbers against type averages
Guessed right from one frame, unseen players, frames with no cut-off layer.

| | Fill A | Fill B without direction | Fill B | Both | Past-only |
|---|---:|---:|---:|---:|---:|
| Position, games | 46% | 52% | 62% | 63% | 55% |
| Route | 36% | 36% | 42% | 42% | 25% |
| Position, combine | 58% | 58% | 60% | 62% | 45% |
| Drill | 66% | 65% | 68% | 72% | 40% |

- **How he did the type adds almost nothing over which type,** once direction is taken out: position in games is the one clear gain (5.6 points, range 4.5 to 6.7); route -0.6, combine position 0.1, drill -0.9. In cut-off frames his own numbers do help for drills (3 to 4 points).
- **Most of fill B's lead was direction,** which fill A didn't have. This is why direction became its own block (decision below).
- **The layers belong together:** real frames are told from slid ones 92% (fill A) to 97% (fill B) of the time, 50% is chance. Without layer 4 the fill B lead shrinks to 1.3 points, because speed and direction are in layer 4 too.
- **Place in piece and length alone, with no type at all, get 31% on route and 48% on drill.** The timing structure of the layers carries a lot by itself.
- The full row knows later frames (final type, length, max on the play). The past-only row is behind on route and drill but ahead of fill A on position in games, because it has direction.

### A2. Do the nearest moments agree?
For 2,000 frames per position and side, the 20 nearest frames of other players.
- **Drill 54%** (same time 6%, same time and position 19%), **route 27%** (11 and 12%), **position 43% in games, 48% in the combine** (16 and 18%). Past-only: 37, 21, 46, 40%.
- **Outcomes barely:** targeted plays 20% of neighbors against 17% at the same time (3.0 points, range 1.4 to 4.9), pressure allowed 16 against 12% (4.1, range 1.4 to 6.5, from only 176 frames with a yes). Separation 0.11 yd closer, EPA 0.03. Not matched on route, so part of the target result may be the route.
- The four together beat each layer alone for drill and route. For position in games, layer 4 alone with fill B (42%) comes close to all four (45%).

## Group C: performance within a type

### C8. Is the difference inside a type the player's?
The exact numbers saved beside each type, split into between players and play to play (game halves, 10 draws), inside position.

| Between-player share | Path | Speed | Angle | Layer 4 |
|---|---:|---:|---:|---:|
| Games | 1% | 6% | -1% | 1.5% |
| Combine, drill removed | -1% | 10% | 2% | 2% |

- **Almost all of it is play to play.** Path and angle show no clear player part (13 and 5% of types clearly above 0, against 5 and 2% with shuffled players).
- **Speed's share is how fast he is:** his max in the play 7.8% in games and 24.6% in the combine; how well he fits the type's curve 2.0%. Minus his lined-up position, speed drops from 6.0 to 2.9%, layer 4 from 1.5 to 0.8%.
- The highest types per layer and position have wide ranges (speed type 2 for OL 29%, range 8 to 48; type 97 for DL 24%, range 9 to 35).
- **A low share per piece doesn't rule out a player number from many pieces.** That is E16 and the pooled model in P3, neither run.

### C9. What are the other layers doing inside a type?
Share of the most common type of another layer, inside each type, against shuffled inside the play.
- **Layer 4 goes with angle and speed:** inside an angle type the most common layer 4 type covers 28% of frames (shuffled 9); inside a speed type 27% (15); inside a layer 4 type the most common angle type 43% (26). Partly the same thing measured twice.
- **Path says the least:** path → speed 7% (6), path → layer 4 17% (15). The same path shape is run at many speeds.
- **Dips in speed go with some angle types far more than others:** 0 to 71% of frames (angle 22: 71% against 6% shuffled; 13: 66%; 18: 63%). Path types hardly differ in dips (1 to 5%).
- Speed kept across the concurrent speed piece runs from 84 to 360% over path types and 30 to 230% over angle types.

## Group D: transitions

### D11. What follows what
Pairs of consecutive finished pieces in one layer, against shuffled order inside the play (speed's rising and falling pieces shuffled separately).

| Games | Pairs above shuffled | By luck | First piece kept in place | By luck |
|---|---:|---:|---:|---:|
| Path | 36 of 144 | 4 | 5 | 3 |
| Speed | 202 of 280 | 5 | 70 | 2 |
| Angle | 262 of 757 | 24 | 221 | 24 |
| Layer 4 | 540 of 1,167 | 44 | 536 | 45 |

- **Path's order in games is only how plays start.** With the first piece kept in place, nothing is left. Path is thin anyway: 8,415 pairs, since 61% of plays have 0 or 1 finished piece.
- **Speed keeps some real order after the start** (70 pairs, luck 2).
- **Angle's clearest pairs are mostly very slow turns** (107 of 262 pairs have a mostly-slow type; 17 of the 20 drawn), where direction is shaky.
- **Layer 4's order is smoothness:** neighbors are much more alike than shuffled (gap 0.71 against 1.13) because a 0.4 s piece looks like the next one.
- The combine keeps more order after the first piece, which is probably the drill's fixed order.

### D13. Do agreed cuts mark a move?
Cuts of path (moved back to its corner), speed and angle within 1 or 2 frames of each other. Layer 4 doesn't vote, because it has a border every 4 frames by design. The corner rule was tested first on hand-worked paths and passed.
- **2 of 3 layers agreeing is not a move boundary.** Games: 1.36 agreed boundaries per play; the same three layers taken from three different players on the same clock give 1.35 (difference 0.01, range -0.02 to 0.04). Slid layers 1.13. Combine 1.85 against 1.88. Cuts of all three layers bunch at the same times after the snap, so two of them meet without having to do with each other.
- **The total hides two opposite things** (within 1 frame, per play in games): path corner and speed meet more than the clock gives (0.28 against 0.20; combine 0.40 against 0.32), so he often switches between slowing and speeding up right at the corner. Path corner and angle meet less (0.25 against 0.33), because angle cuts where a turn starts and ends and the corner is in between. Speed and angle meet as often as the clock gives.
- **All 3 layers:** 0.11 per play in games, 2.1% of moments, hardly more than the same clock.
- **The saved path cut agrees more than the corner** (1.47 per play, 0.16 above the clock), probably its cutting rule: it comes after the bend, where angle also cuts.
- **Moves as defined:** 2.4 per play in games, 2.7 per rep; a finished move lasts 1.8 s in games and holds about 1.1 path, 1.3 speed, 1.8 angle and 5.1 layer 4 pieces. One turn often makes two boundaries with a very short move between them (12% of moves last 0.5 s or less).
- **T4 (types of moves) is undecided.** Either it doesn't run, or only with path-corner-plus-speed boundaries.

### D12. What a change of type costs
At every cut where the type changes (path: saved cut), read the other layers from 0.5 s before to 1 s after: speed lost, frames to recover to 90%, never recovering, layer 4 types passed, angle turned, direction change. Luck: the same cuts at random frames, another player at the same clock, shuffled players.
- **The cost depends clearly on which change it is.** Angle changes in games go from 3.0 yd/s lost (type 1 → 7) to 1.1 gained (7 → 1); random frames lose about 0.4. Layer 4 the same, but its types are partly made from speed change, so part of that is built in.
- **It says almost nothing about the player.** Under 1% of the differences in cost are between players (angle and layer 4, games), and the same cuts at random frames give about the same. So the little there is comes from how he moves in general, not from the change.
- **Steadiest player number: never getting back to 90% of his speed** (two halves of his games 0.26 for layer 4 cuts, 0.21 for angle), but random frames give 0.24 and 0.15, so it isn't about the cut either.
- **Combine: almost nothing.** With the drill removed, layer 4 cuts show a small trace (0.10 for speed lost between halves), not checked at random frames.
- **Players who pay less in games don't clearly pay less in the combine** on the same pairs.
- **Path and speed can't answer the player question:** the usual player has 2 to 4 cuts in pairs large enough to count (20 players and 100 cuts over all positions).
- Mistake found and fixed before the final run: amount turned first came from the wrong column (up to 25° off). A separate check caught it.

## What the 13 runs add up to

1. **The four layers belong together in time.** Real frames are told from slid-layer frames 91 to 97% of the time (A1), 592 type pairs happen at least twice as often as their frequencies give (B7), and where he is in one piece says where he is in the others.
2. **Merging them into one type set loses information** (T2). The four labels side by side know more about position, route, moment and drill than any merged set, and the merged borders are arbitrary.
3. **They describe the movement, not the mover.** Which type he is in adds 0% beyond his position (B6). Inside a type, 1 to 6% of how he did it is between players, half of that his role (C8). What a cut costs him is under 1% between players, no more than at random frames (D12). This is three independent tests pointing the same way.
4. **Why that is probably built in:** the layers normalize away what distinguishes players in raw tracking. Speed is a share of his own max, path is shape without speed, angle is turn without speed, layer 4 is what happens inside 0.4 s. Raw speeds, by contrast, matched a player to himself inside games 72% of the time in the layer 4 combine test ([[Layer 4 - Fixed]]).
5. **Timing carries a lot on its own.** Place in piece and length alone get 31% on route and 48% on drill (A1). The moment in the play is the largest single factor behind type in games (B6). Layer 4's block is 60% clock by design (A4).
6. **Agreed cuts are the clock, not moves** (D13), except a small path-corner-plus-speed signal.
7. **Outcomes are barely visible at the frame level** (A2: 3 to 4 points above luck on targets and pressure, route not matched) and rare among the plays in use.

## Decisions made along the way

- **The four labels stay separate; T2's types for reference only** (user, 2026-12-23).
- **Direction is its own block** in the frame row, beside the four layers. Fill A and fill B contain no direction; every comparison reports fill A, fill B, direction alone, and all three together (user, 2026-12-24, option 3).
- **Path position in the frame row is saved in frames and in yards** (user).
- **D11 and T7 are allowed;** the hold on sequences in `CLAUDE.md` is lifted for those two (user).
- **D13 counts path at its corner, speed and angle; layer 4 doesn't vote; agreement means 2 of 3** (user).
- **E15 reads only the past-only row** (user).
- **T4: undecided.** **P1 to P3: parked for another day.**

## Open questions

- Does the player show up once many pieces are pooled with the right shrinkage (P3's hierarchical model, E16), and in absolute units rather than the layers' normalized ones?
- Do the other layers' past predict what one layer does next, and when (P1, P2)? Nothing has asked about time ahead yet.
- Do merged types help with *order* (T5 windows, T7 words), where T2 could only test one frame at a time?
- Which outcomes count as value per position (O1 in `PHASE2.md`)? Needed before E14, E15, F18.
- T4: run with path-corner-plus-speed boundaries, or not at all?

## Links

- Problem and setup: [[Phase 2 - MAIN]]. Ideas not yet run: [[Phase 2. Transcripts]], papers: [[Phase 2 - RESEARCH]].
- The layers: [[Layer 1 - Path]], [[Layer 2 - Speed]], [[Layer 3 - Angle]], [[Layer 4 - Fixed]], and [[Mixed-Layers]].
- Spec with every change marked: `bdb/PHASE2.md`. Settings and changes along the way: `bdb/LOG.md`, the five phase 2 entries of 2026-12-23 and 24.
- Reports: `bdb/out/reports/phase2/`: `tables/`, `B5/`, `B6/`, `B7/`, `T2/`, `A4/`, `A1/`, `A2/`, `C8/`, `C9/`, `D11/`, `D13/`, `D12/`, each with `report.md` and drawings. D12 has `viewer_games.html` and `viewer_combine.html`.
