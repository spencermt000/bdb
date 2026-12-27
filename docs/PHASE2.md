# PHASE2.md: making use of the four layers

**Status, 2026-12-23: the user approved §2 (the two tables), then B5, B6, B7 and T2, with a stop after each of the two parts. The tables are built and checked (`out/reports/phase2/tables/report.md`), and the user went on with them. B5, B6, B7 and T2 are run (`report.md` in each folder of `out/reports/phase2/`), and the user has judged them. A4, A1 and A2 are run (`report.md` in `A4/`, `A1/` and `A2/`). C8, C9, D11 and D13 are run (`report.md` in `C8/`, `C9/`, `D11/` and `D13/`). D12 is run (`D12/report.md`), not judged yet. Everything else is still a draft.**

**Decided after T2 (user, 2026-12-23): the four labels stay separate.** T2's types are saved for reference (`out/reports/phase2/T2/`) and not used by any later experiment.

**Decided after A1 (user, 2026-12-24), direction, option 3:** direction is its own block in the frame row, beside the four layers. Fill A = the types' averages, fill B = his own numbers, and neither contains direction. Every table that compares fills reports fill A, fill B, direction alone, and all three together. Angle and layer 4 keep direction beside the type, never in it, as they were built.

**T4: not decided yet.** The user's line still held both choices: it does not run, or it runs only with path-corner-plus-speed boundaries. T4 doesn't run until one is picked.

D11 and T7 are allowed, so the hold on sequences in `CLAUDE.md` is lifted for those two (user's decision). Changes to the first draft are marked **[changed]**. The four layers are v1.0 and are not changed by anything here. The current `CLAUDE.md` sections on the path, speed, angle and layer 4 layers stay the reference for what each layer is and where its files are. This file covers phase 2 only: experiments that read the four layers together.

## Purpose

Four base vocabularies exist. Phase 2 finds out what they say together, whether types can be made out of them, and what in them goes with football value. Everything here is an experiment with a question. Nothing is a metric until it has passed the checks in §3.

## Rules

- **The four layers are frozen.** No cut, type, limit or file of path, speed, angle or layer 4 changes. Phase 2 reads their saved outputs.
- **Time is the axis.** Every layer is placed on the 0.1 s frame clock from the snap (games) or the first frame (combine). Path's position inside a piece is in frames here, even though its pieces were cut in yards.
- **No layer is the main one.** The four are read side by side. Nothing resamples one layer onto another's pieces, except where an experiment says that is its unit (T3).
- **Development players only.** Test players stay locked. The 60 plays in `to_mark/` stay out. LB is placed and reported, and builds nothing.
- **Games and combine both,** kept apart in every table, positions equal, as in the layers. Combine direction columns and game direction columns are never mixed.
- **Cut-off pieces are marked, not filled.** A frame in a path, speed or angle piece that the end of the play cut short keeps the type it got and a `cut_off` mark. Frame map round 2 showed estimated lengths don't repair the type, so there is no fill-in. Every result is reported with and without cut-off frames where that can matter.
- **Use the gaps between types, never only same or different.** All four layers have gap tables. Luck for "same type" is always next to the number.
- **Log the settings in `LOG.md` before running,** like every earlier step. Report small choices under "Choices not in your request".
- **No pass marks unless the user set one.** Report, stop, the user judges.
- **Claude does not pick.** Where a setting had to be chosen to run at all, it is listed in §13 and marked as Claude's starting choice, not approved.
- **Types get numbers only.** No names, no movement categories.
- **Nothing is committed** without the user's OK.

## 1. Inputs

| Layer | Pieces | Types and gaps | Notes |
|---|---|---|---|
| Path (181) | `out/reports/path/step4/segment_types.parquet` (C yards, few, 4%), combine: `out/reports/path/step6/combine_segments.parquet` | `step4/types.csv`, `step4/average_shapes.npz`, `step5/gaps_between_types_best_turn.csv` | Games-only types. Last segments marked. Exact numbers: length in yards, gap, corner distances |
| Speed (156) | `out/reports/speed/types_shared/segment_types.parquet`, columns ending `_plain` | `types_plain.csv`, `average_curves.npz` key `plain_rule`, `gaps_between_types_plain.csv` | `kind` = finished / last / no cuts. Exact numbers: his max, start and end speed, gap |
| Angle (48) | `out/reports/angle/v1_final/pieces.parquet` | `types.csv`, `types.npz`, `gaps_between_types.csv`, `distance(a, b)` in `p1/turnv1.py` | Exact numbers: amount, slope, length, variance, direction at start and end. Marks: start, slow, cut off, LB |
| Layer 4 (18 + direction) | `out/reports/layers/fixed4_v1_final/pieces.parquet` | `types.csv`, `types.npz`, `gaps_between_types.csv`, `types_with_direction.csv` | Exact numbers: the 6 features, average speed, exact angle. Marks: still, slow, LB, tracking jump, first direction uncertain |

Already built and reusable:
- `out/reports/layers/together_4/work/moments.parquet`: every layer 4 piece with the three other types active at its middle.
- `out/reports/layers/frame_map_2/work/frames_placed.parquet`: every frame with type, position and length in path, speed and angle, and the cut-off and too-short marks. Layer 4 and direction are not in it.
- `together_run.allowed` and `tracking` (`p1/together_run.py`): the same plays and reps as every layer, marked plays out, `assert_dev` inside.
- `pathcut_types.Slicer` and `speedshared.weights` / `halves`: the splitting rule, the position and side weights, and the player halves.
- `p1/framemap2.py`: how frames were placed and how layers were slid.
- Context: `player_play.csv` via `p1/data.py` (`route_ran` and `coverage_assignment_at_snap` are already read).

## 2. Two tables to build first

Everything below reads one of these two. Build them once, check them, then run experiments.

### 2.1 Pieces table (`out/reports/phase2/pieces.parquet`)
One row per piece per layer, all four layers stacked with a `layer` column, and the **same context columns on every row**:

- Keys: `data` (games / combine), `id`, `player`, `position`, `layer`, `piece`, `first_frame`, `last_frame`, `type`, `direction` where the layer has it, `cut_off`, `is_LB`, the layer's own marks, the layer's exact numbers in their own columns.
- Moment in play: `t0` (seconds since snap or rep start), `before_throw` (the piece ends by `pass_forward`), `phase` from the event tags (before throw / ball in air / after arrival).
- Asked to do: `lined_up_position`, `route_ran`, `coverage_assignment_at_snap`, `in_motion_at_ball_snap`, `blitzing`, `pass_rushers_encountered`.
- The play: `down`, `yards_to_go`, `offense_formation`, `receiver_alignment`, `team_coverage_man_zone`, `team_coverage_type`, `cushion` **[changed: known before the play, so not an outcome]**, `pass_length`, `dropback_duration`.
- How it went (outcomes, see §12 O1; saved with the prefix `outcome_`): `target`, `separation_at_pass_forward`, `yards_after_catch`, `expected_points_added` (belongs to the whole play, not one player), `pressure_allowed`, `time_to_pressure_allowed`, `peak_pressure_probability_allowed`, `player_get_off`, `time_to_pressure`, `sack`, `tackle`, `tackle_for_loss`.
- Combine: `drill_type`, `drill_name`, `attempt`, `draft_year`.

### 2.2 Frame row (`out/reports/phase2/frames.parquet`)
One row per frame per play, from the snap (or rep start) to the last frame. Four blocks, same shape each:

| Block | Type | Fill A: the type's average | Fill B: his own numbers | Where in the piece | Length |
|---|---|---|---|---|---|
| Path | 1 of 181 (0 = none yet / no segment) | the type's 20-point average shape | his segment's shape so far, resampled to 20 points, turned by the current rule | frames in / frames total | frames and yards (O2, the user's choice) |
| Speed | 1 of 156 | the type's 40-number curve (20 speed, 20 acceleration) | his speed (% of his max on the play) and acceleration at this frame, plus speed so far in the piece as 20 points | same | frames |
| Angle | 1 of 48 | the type's middle amount and slope | his amount turned so far in the piece, his slope so far, his direction (games: own way; combine: first direction) | same | frames |
| Layer 4 | 1 of 18, direction group 1 to 5 | the type's 6 middle values | his 6 features, average speed, exact direction | 1 to 5 | always 5 |

Plus the marks on every row: `cut_off` per layer, `too_short` per layer (frame map round 2's lines: path under 16 frames, speed under 31, angle under 3), `still`, `slow`, `tracking_jump`, `is_LB`, `first_direction_uncertain`, and `event`.

- **[changed] Fill A is saved once,** in `fill_a.npz`. Each frame has the type number, which finds the average.
- **[changed] A past-only row (user's decision),** prefix `past_`: speed in yd/s, his max speed **so far**, speed as % of that, acceleration, yards so far, amount turned so far, and direction (games only). Each uses only frames up to now, smoothed as if the play ended there. No types and no piece lengths, because those need later frames. The full row (fills A and B) knows later frames: the piece's final type and length, and his max on the whole play.
- **Both fills are saved.** Experiments say which they read. Fill A says *which* type in a form distances work on. Fill B says *how he did it*.
- **Scaling (Claude's starting choice, §13 S1):** each column divided by its spread over the frames that build (no cut-off, no still, no LB), then each block's columns weighted so the four blocks count the same. Position and length each count a third of a block, as in the frame map's middle weight. Saved in `scaling.json`.
- **Path frames before the first segment is cut** exist (the first path segment is long). The path block is "in piece 1, position so far" for them. If the whole play has one path segment, every frame is cut off in path.
- **Checks before use:** every type and cut equals the saved layers for all plays and reps; moves in pieces plus leftovers equal all frames; 200 frames recomputed from raw x and y with separate code; no test player, no marked play.

## 3. Shared checks

Run for every type set made in T1 to T7, and for anything per player in E and F.

| Check | What it tells |
|---|---|
| Halves of the players agree (make on each half, sort the same units with both; 1 = the same, 0 = chance), 5 halvings | Do the types fit players they weren't made from |
| Same type after 0.5x and 1x tracking noise, with luck beside it; also same or close (within the set's limit) | Does a unit keep its type |
| Fit on unseen players: share within the limit | Do the types cover the data |
| Almost as close to a second type (within 1.25x) | How arbitrary the borders are |
| Slid layers: redo on data where the layers are slid against each other by at least a quarter of the play | Is the result about the layers together, or about each alone |
| **Knows more than the four labels side by side:** predict route, position, drill and moment in play (a) from the new type and (b) from the four layer types as four separate inputs, on unseen players. **[changed]** The 4-tuple as one label is reported beside it, because most 4-tuples are too rare to learn from. Report the number of types in each | Did combining earn its place |
| Stability for anything per player (E16) | Can it ever be a metric |

## 4. Group A: does the frame row hold anything the layers don't?

**A1. Own numbers against type averages.**
*Asks:* does how he did it carry more than which type he was in?
*How:* two rows, fill A and fill B. For each: tell real frames from slid-layer frames; predict route, position, drill and moment in play from one frame, on unseen players. Also fill A and B together. Per position and per side. Frames with any cut-off layer reported separately. **[changed] Run on the full row and on the past-only row, and report both (user's decision).** Frames with no cut-off layer are 53% of all, and only 0.8% of them come from the last fifth of plays: say so in the plain answer, and also give all frames.
*Out:* one table, both fills, both tasks; the gap is what "performance within a type" is worth at the frame level.

**A2. Nearest moments.**
*Asks:* when two frames are close in the row, do they share route, position, drill, moment, outcome?
*How:* 2,000 frames per position and side, drawn at random. For each, the 20 nearest frames from other players, in the full row and in each block alone. **[changed] Also in the past-only row, and report both (user's decision).** Share that agrees on each factor, against (a) random frames and (b) frames matched on time since snap within 0.3 s. Draw 6 moments per position with their 5 nearest, as small path pictures with the four strips.
*Out:* table of agreement by factor, by block, by position; drawings.

**A4. How much is just the clock.**
*Asks:* how much of the row is explained by time since snap and position alone?
*How:* predict each row column from (time since snap, position, side) on unseen players; report the share of spread explained. Repeat with route or drill added.
*Out:* one table per block. Columns well explained by the clock are flagged in every later experiment.

(A3 was dropped and replaced by T1 to T7.)

## 5. Group B: frequency across factors

**B5. Type use by factor, per layer.**
*Asks:* which types does each position, route, coverage assignment, formation, coverage type, drill, moment in play use more than everyone else?
*How:* from the pieces table. Share of pieces per type inside each factor level, divided by the share over all, with 95% ranges from redrawing players (1,000 draws). Finished pieces main, cut-off beside. Moment in play as first second / second / later, and before vs. after the throw. Factor levels need at least 10 players. **[changed]** A factor is used only for positions where it is filled. Report how many ratios were tested, and how many pass in shuffled data.
*Out:* four tables (one per layer), one page of drawings per layer: the 10 largest ratios each way, with the type's average drawn.

**B6. Which factors move the types most.**
*Asks:* is each type set mostly about position, route, moment, coverage, drill, or the player?
*How:* for each layer, uncertainty gone about the type (the together_4 measure, unseen players) from each factor alone, and from all together. Player as a factor is measured on game halves. Also the other way: uncertainty gone about the factor from the type.
*Out:* one table, layers × factors, both directions.

**B7. Co-occurrence.**
*Asks:* which types of one layer happen inside which types of another, beyond what their separate frequencies give?
*How:* at every frame, count the pair (type in layer i, type in layer j) for all six pairs of layers, against the product of the two frequencies, with ranges from redrawing players. **[changed]** Slid layers as luck, because neighboring frames are not separate evidence. Only pairs with at least 20 players. Report the 20 strongest in each direction per pair of layers, and draw them (both types' averages side by side).
*Out:* six tables, drawings.

## 6. Group C: performance within a type

**C8. Spread inside a type, and whose it is.**
*Asks:* when two players are in the same type, how differently do they do it, and is that the player or the play?
*How:* per layer, per type with at least 20 players and 100 pieces, the exact numbers (path: length, gap; speed: his max, start and end speed, gap; angle: amount, slope, length; layer 4: 6 features, average speed). Split each number's spread into between players and within player (game halves, 10 draws), inside position. Report the between-player share per type and number.
*Out:* one table per layer, a drawing of the types with the highest and lowest between-player share.

**C9. Read the other layers inside a type.**
*Asks:* at a given type in one layer, what are the other three doing?
*How:* condition on each type of each layer (same size rule as C8). Over its frames: the distribution of the other three types (top 5 with shares), and of their exact numbers: speed kept (end over start speed of the concurrent speed piece), frames spent, layer 4 dips (the rise-and-fall mark), direction. Per position. Against shuffled-inside-the-play as luck. **[changed]** Also with all frames, because frames with no cut-off layer miss the end of plays.
*Out:* one table per layer; a page per layer with 12 types drawn with their concurrent speed curves.

**C10. Same type, same way, games and drills.**
*Asks:* within a type, is how he does it his own across the two settings?
*How:* the combine-to-games test (`p1/fixed4match.py`), with the profile conditioned on type: for each type he has in both settings (at least 5 pieces each side), his exact numbers minus the usual for that type at his position (and drill), then the closer-to-himself score, 50% is chance, 95% ranges from 1,000 redraws. **[changed]** Path, speed and angle only. Layer 4 was already run: 52.0% (49.2 to 55.1), no clear match. Beside it: the same inside games and inside the combine. Report the smallest effect the players could show before looking, as before.
*Out:* one table, layers × (across, inside games, inside combine).

## 7. Group D: transitions

**D11. Transition tables per layer.**
*Asks:* what follows what, by position and by moment in play?
*How:* type-to-type counts of consecutive finished pieces in one layer, against the same pieces in shuffled order within the play (200 shuffles), per position and side. Also at the gap level: average gap between consecutive types against shuffled. Report only pairs that beat shuffling with at least 10 players. **[changed]** Speed: rising and falling pieces alternate by the cutting rule, so shuffle them separately. Path is thin: 61% of plays have 0 or 1 finished piece, about 8,500 neighboring pairs in all, so show it with last pieces beside it. Layer 4: order is already known to add little; report it anyway for completeness.
*Out:* four tables, the top 20 pairs per layer drawn.

**D12. Cost of a transition.**
*Asks:* what does it cost to go from type A to type B, and who pays less?
*How:* **[changed: in layer 4, only borders where the type changes, reported apart]** at each cut in one layer, read the other three around it: speed lost from the frame 0.5 s before to the lowest within 1 s after, frames until speed recovers to 90% of before, layer 4 types passed through, angle amount turned. Per (layer, type before, type after) pair with at least 20 players. Then per player, his cost minus the usual for that pair at his position, averaged over his transitions; stability by game halves (E16).
*Out:* table of pairs with their usual cost; a per-player table for pairs that pass stability.

**D13. Agreed boundaries.**
*Asks:* where two or more layers cut together, is that a move boundary, and how many moves does a play have?
*How:* **[changed, user's decision]** Three layers count: path with each cut moved back to its corner, speed, and angle. Layer 4 doesn't count, because it has a border every 4 frames by design. **Agreement means 2 of 3 layers, and every table says so.** The saved path cut is reported beside the corner version. The corner rule (`corner` in `p1/together.py`: the point where two straight lines recover the most path) is logged and tested on the hand-worked paths first. Count cuts within 1 frame and within 2 frames (O3), against slid layers. Report boundaries per play and per 10 s by position and side, for 2 and for all 3 layers agreeing.
*Already known:* all three layers cut together in 1.2% of moments, the same as chance. **That is before path cuts move to the corner.** At the corner it is 2.1% in games and 3.7% in the combine (1.2 and 1.9% by chance).
*Also:* The stretch between two agreed boundaries is a *move*: report moves per play, their lengths in frames, and the four type strings inside (number of pieces per layer). Draw 6 plays per position with the agreed boundaries marked on the four-strip viewer.
*Out:* tables, drawings. Whether moves become a unit is the user's decision after seeing this; T4 needs it.

## 8. Group E: value

**E14. Types and outcomes, one layer at a time.**
*Asks:* does the presence or share of a type on a play go with the outcome?
*How:* per position and per outcome chosen in O1. For each type: outcome on plays where the type appears before the throw (or its share of frames), against plays matched on time to throw **[changed: a longer play has more pieces, so any type is more likely to appear]**, route, coverage man/zone, down and distance band, same position, with 95% ranges from redrawing players. Only types with at least 20 players on each side. Report the raw difference and the matched difference. Also how many types are tested, so the reader can see how many would pass by luck.
*Out:* one table per layer per position; the 10 strongest in each direction drawn.

**E15. Moment of value.**
*Asks:* at which frame does a play's outcome become predictable from the row?
*How:* for WR (target, separation) and OL (pressure allowed): predict the outcome from the frame row at frame t, for t from the snap to the throw in 0.2 s steps, unseen players, against (a) the clock and route alone and (b) slid layers. **[changed, user's decision] It reads only the past-only row.** Types may be added only if they are made again on the play cut at frame t. Report the curve of how much is explained by t. Expensive; sample 4,000 plays per position first and give a time estimate before the full run. Most speculative item here.
*Out:* one curve per outcome.

**E16. Stability test for anything per player.**
*Asks:* does a player number hold across his games and seasons?
*How:* for every per-player number produced in C8, C10, D12, E14 and F18: split his games into two halves (whole games dealt at random with even plays, 10 times, as in `p1/fixed4match.py`) **[changed: even/odd plays is only one split]**, correlate the two halves across players inside position; also season against season for players with two seasons. Report the correlation and its range. Nothing becomes a metric unless this is reported beside it.
*Out:* one table, all per-player numbers, with halves and seasons.

## 9. Group F: combine against games, on the four layers directly

**F17. Type use, drill against game, same player.**
*Asks:* which types does a drill exercise, compared with the player's own games?
*How:* per drill (FS4b's merges, at least 30 reps and 10 at the position) and per layer: type shares in the drill against type shares in games at that position, with gap-level distance between the two share vectors, against the distance between two random halves of games. Also per player: his drill shares against his own game shares, against another player's.
*Out:* one table per layer, drills × positions; drawings of the 5 drills closest to and farthest from games.

**F18. Does the drill number predict the game version of the same type?**
*Asks:* does his forty, ten-yard split, three cone or shuttle predict how he does the matching types in games?
*How:* take the types each drill exercises (F17, ratio above 1.5). For each player, his game-side exact numbers inside those types, minus the usual at his position (C8's residuals), averaged. Correlate with the official drill time from `combine_results.csv`, inside position, controlling for height and weight. Also against draft pick. Report ranges; the player counts are small (WR 83, DB 90 across both settings, fewer in development).
*Out:* one table per drill, with the number of players.

## 10. Group T: types made out of the four layers

All that split use the project's rule, with the slicer in `p1/fixed4.py` **[changed: `pathcut_types.Slicer` flips half of the columns left to right]**: keep splitting a group while more than 5% of it is farther than the limit from the group's average, positions equal, games and combine half each; then every unit gets the nearest type. All get the §3 checks, including "knows more than the four labels".

**T1. Types of moments.**
*Unit:* one frame. *In:* the frame row, fill A, fill B, and both. *Limit:* three levels of the row distance so the user picks the size after seeing them (§13 S2). Frames that build: no cut-off layer, not still, not LB; the rest typed afterward and marked. **[changed]** Building frames hardly see the end of plays (0.8% from the last fifth), so also make a version with all frames.
*Asks:* is there a moment vocabulary across the four layers? *Also report:* how many types, the largest type's share, and what the k-means frame maps got on the same checks.

**T2. Types of combinations.** **Run. The types are kept for reference and not used by any later experiment (user's decision, 2026-12-23).**
*Unit:* the 4-tuple of layer types at a frame. *In:* only the four gap tables. *Make:* two 4-tuples are close when each of the four parts is the same or within that layer's own limit (path 4%, speed both limits, angle distance 1, layer 4 0.75). Merge greedily from the most common tuple: a tuple joins the most common type it is close to. Second version: average-linkage clustering on the sum of the four scaled gaps. **[changed]** Only on the most common tuples that hold half of the frames (3,707 in games, 854 in the combine), because all 90,281 need about 33 GB. The rest get the nearest type. No natural cut height, so three: as many types as the first version, half as many, twice as many.
*Asks:* how many of the 90,281 are really different? *Report:* types, share of frames in the 10 largest, how many types hold 50 and 90% of frames, against the 3,707 and 90,281. **[changed]** The same merge on slid layers beside it: luck alone calls 60% of path and 65% of angle types close.

**T3. Types of layer 4 pieces, described by the other three.**
*Unit:* a 0.4 s layer 4 piece. *In:* its layer 4 type and direction, the path, speed and angle types active at its middle as fill A, and how far into each; second version with fill B.
*Asks:* does the fixed grid plus context give a steadier, richer piece type than layer 4 alone? *Check beside §3:* the WR route and drill tests from the layer 4 analysis (same route closer, 50% chance), against layer 4 alone (61.4% with direction) and average speed with direction (61.3%).

**T4. Types of moves.** (After D13 and the user's decision on moves.)
*Unit:* the stretch between two agreed boundaries. *In:* the four type strings inside, compared with the gap tables and aligned on the time axis (both moves stretched to 20 points); the number of pieces per layer; length in frames.
*Asks:* do the layers agree on units above the piece, and do those units repeat across players?

**T5. Types of windows.**
*Unit:* a fixed window from the snap, 1 s and 2 s (O4), no overlap. *In:* per layer, the share of frames in each type inside the window; types with under 0.5% of frames pooled into "other" per layer; the four share vectors joined, blocks equal.
*Asks:* at a coarser clock, do plays fall into kinds? *Report:* also the share of windows that are the same type at 1 s and at 2 s.

**T6. Types of transitions.**
*Unit:* a cut in any one layer (layer 4: only where the type changes **[changed]**). *In:* the type before and after in that layer (fill A), what the other three layers were at that frame (fill A), and D12's cost numbers.
*Asks:* are there kinds of transition, and are they the same kinds in every layer? One run per layer, and one run with all four layers' cuts together with the layer as a column.

**T7. Types of sequences inside one layer.**
*Unit:* a run of consecutive finished pieces in one layer. *Make:* count neighboring pairs of types; merge the most common pair into one new symbol; repeat until no pair has at least 50 players and 200 occurrences (§13 S3). Also at the gap level: pairs are counted as the same when both parts are within the limit.
*Asks:* which pairs and triples recur enough to be words, and in which layers? *Report:* the merge list, how many plays each word covers, words by position and by route or drill, against the same on shuffled-order plays.

## 11. Order (lines 1 and 2 approved 2026-12-23, the rest proposed)

Stop after each line so the user can look.

1. §2 tables, with their checks. Time them.
2. B5, B6, B7 and T2 (saved files only, cheap).
3. A1, A2, A4 (the frame row).
4. C8, C9, D11, D13.
5. T1, T3, T5, T6, T7.
6. C10, D12, F17, E16 on whatever per-player numbers exist so far.
7. E14, F18, then E15 last. These need O1.
8. T4 only if the user decides moves are a unit after D13.

Before any full run that could take long (A1, A2, E15, T1): time a sample and stop if the projection is over 3 hours.

## 12. Open choices for the user

| # | Choice | Options | Needed by |
|---|---|---|---|
| O1 | Which outcomes count as value, per position | WR/TE: target, separation at throw, YAC, EPA. OL: pressure allowed, time to pressure allowed, peak pressure probability. DL/EDGE: get-off, time to pressure, sack, TFL. DB: none of its own (nearest defender inside separation would need opponent tracking, which the data doesn't have). Any subset, not necessarily one per position. **Counts on the 17,256 plays we use:** sacks 31 DL and 12 EDGE (half sacks included), tackles for loss 25 and 7, pressure allowed 359 OL, targets 596 WR and 202 TE, yards after catch 374 and 146 (`out/reports/phase2/tables/outcome_counts.csv`) | E14, E15, F18 |
| O2 | Path length and position in the frame row | **Both, frames and yards (the user's choice, 2026-12-23)** | §2.2 |
| O3 | How close two cuts must be to agree | 1 frame, 2 frames, both reported. Which cuts count is decided: path at the corner, speed, angle; 2 of 3 agree | D13, T4 |
| O4 | Window lengths | 1 s and 2 s, or others | T5 |
| O5 | "Role" columns | `lined_up_position`, `route_ran`, `coverage_assignment_at_snap`, `blitzing`, or something else. Claude's choice for B5 and B6: all four, each only where it is filled | B5, B6 |
| O6 | Whether T4 runs at all | after D13 | T4 |

## 13. Settings Claude had to choose to make this runnable (not approved)

| # | Setting | Starting choice | How the result could change |
|---|---|---|---|
| S1 | Frame row scaling | columns divided by their spread over building frames; blocks equal; position and length each a third of a block | A different weight on position or length moves T1's types toward timing or toward length, as the frame map showed (0.15 to 0.72 agreement when changed) |
| S2 | T1 limits | three levels of row distance, chosen so a steady straight run at steady speed moves about 0.5, 0.75 and 1.0 of a limit under 0.5x noise | Sets how many types come out |
| S3 | T7 stop | no pair with at least 50 players and 200 occurrences | Lower gives longer words from fewer players |
| S4 | Minimum size for a type or pair to be reported | 20 players and 100 units (C8, C9, D12, E14), 10 players (B5, D11) | Lower finds rarer things and more luck |
| S5 | Redraw count | 1,000 player redraws for ranges, 200 shuffles for order, 10 half-draws for player halves | More is slower and smoother |
| S6 | Matching in E14 | route, man/zone, down, distance band (short / medium / long), position | Other controls change what "goes with" means |
| S7 | Fill B path shape | the segment so far, resampled to 20 points, turned by the current rule, zero-padded when under 1 yd | Another turning rule changes path's block |
| S8 | Nearest moments | 20 nearest, Euclidean on the scaled row, 2,000 frames per position and side | More neighbors blur, fewer are noisy |
| S9 | Unseen players everywhere | the layers' 5 player folds | None if the folds are the same as before |
| S10 | Slid layers | at least a quarter of the play apart, as in the frame map | Milder sliding understates the layers' links |

## 14. What gets saved

`out/reports/phase2/`: `pieces.parquet`, `frames.parquet`, `scaling.json`, then one folder per experiment (`A1/`, `B5/`, `T2/`, ...) with its tables as csv, drawings as png or pdf, `report.md` with a plain answer first, the tables, the choices not in the request, and the checks. The four-strip viewer (`p1/together4_view.py`) is reused for any drawing of a play; new strips (agreed boundaries, T1 or T4 types) go on top of it, the viewer itself is not changed.

Code in `p1/phase2_*.py`, tests in `tests/test_phase2*.py`, with hand-worked answers for the frame row and the T2 merge rule.
