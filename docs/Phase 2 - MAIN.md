---
type: main
status: in progress
code: "PHASE2.md in bdb, out/reports/phase2/"
as_of: 2026-12-24
---

# Phase 2 - MAIN

Phase 1 built four separate movement vocabularies from the tracking. Phase 2 asks what they say together. This note states the problem and describes what exists. It does not say how the problem will be attacked; that lives in [[Phase 2. Transcripts]] and in `PHASE2.md`.

## 1. The problem

**The goal of the whole project** has not changed: describe any player's movement, in games and in the combine, in one language that was learned from everybody and uses no predefined movement categories. Then use that language to say how often movements occur, how stable they are, how well they are performed, how much they matter, and how a player's combine movement relates to his game movement.

**Phase 1 delivered the language, but as four languages, not one.** Each layer reads a different thing from the same smoothed x and y, cuts the play in its own places, and has its own set of types. The four were made separately on purpose, so none of them is contaminated by another: path has no speed in it, speed has no shape, angle has no speed, and layer 4 ignores where the cuts of the other three fall.

**The phase 2 problem is to read the four at once.** Concretely:

1. At any moment of a play, a player is in one piece of each layer at the same time. The four pieces have different lengths, different start frames and different types. What does that four-way state mean, and does it carry more than each layer alone?
2. The four type sets together give far more combinations than there is data for. In games, 90,281 distinct four-type combinations occur, and 3,707 of them hold half of the frames. There is no vocabulary at that level, so something has to be read across the layers rather than enumerated.
3. Each layer's types are slices of a smooth range, not natural groups. About a third to a half of pieces are almost as close to a second type. So "same type" is weak evidence, and every layer ships a table of gaps between its types that has to be used instead of same or different.
4. The layers were built to describe the movement, not the mover. Speed is a share of his own max, path is shape without speed, angle is turn without speed, layer 4 is what happens inside 0.4 s. What makes one player differ from another in raw tracking was normalized away by design. Whether anything about the player survives in the four layers together, or only in the exact numbers saved beside the types, is open.
5. Time is the only axis the four share. Each layer's pieces are placed on the 0.1 s frame clock from the snap (games) or from the first frame (combine). Path's pieces were cut in yards and are placed in frames here.

**Constraints that every phase 2 step inherits**

- The four layers are frozen at v1.0. No cut, type, limit or file changes. Phase 2 reads their saved outputs.
- No layer is the main one.
- Development players only. The 75 test players stay locked. The 60 plays set aside for hand marking stay out. LB is placed and reported, but builds nothing.
- Games and combine both, kept apart in every table. Positions count equally.
- Cut-off pieces are marked, not filled. A piece that the end of the play cut short keeps the type it got and a mark.
- Gaps between types are used, never only same or different. Luck sits beside every number.
- No pass marks unless the user set one. Report, stop, the user judges. Claude does not pick.
- Types get numbers only. No names, no movement categories.

## 2. The data under it

- **Games:** 10 Hz tracking with position and body orientation, seasons 2023 to 2025, from the snap to the play-ending event. Frames after the catch are kept.
- **Combine:** 10 Hz position tracking of drill reps, no orientation.
- **Positions:** WR, DB, TE, OL, DL, EDGE, LB. No ball carriers.
- **Split:** by player. 433 development players in 5 folds, 75 test players locked. About 17,300 game plays and 5,300 combine reps are in use, all from development players.
- **Smoothing:** Savitzky-Golay, 5 frames, order 2. Speed and direction come from the smoothed positions, never from the vendor's columns.
- **Context that joins on play and player:** lined-up position, route, coverage assignment, motion, blitz, down and distance, formation, coverage, pass length, dropback duration, and the outcome columns (target, separation at the throw, pressure allowed, get-off, sacks, tackles, EPA). See `/mnt/project-files/data_dictionary.md`. In the combine, only the drill name and attempt.

## 3. The four layers

All four use only smoothed x and y. Left and right count as the same everywhere. Each layer saves exact numbers beside its type, so a piece is never just a label.

| | Path | Speed | Angle | Layer 4 |
|---|---|---|---|---|
| **Reads** | shape of the path, distance only | speed and acceleration | how he turns: amount and rate | what happens inside 0.4 s |
| **Cuts** | going forward, when the path gets about 0.44 yd longer than the straight line from the segment's start; 0.75 cuts per 10 yd | where acceleration crosses zero, once speed has moved 0.4 yd/s; at least 3 frames | where the slope of the running total of turning changes, by fitting connected lines (cost 200 per extra cut) | every 5 frames from the snap, no cuts to find |
| **Pieces per game play** | 9% have 1, 52% have 2, 39% have 3 or more | 2.1 cuts | 4.6 pieces | one every 0.4 s |
| **Types** | 181 | 156 | 48 | 18, plus a direction group 1 to 5 |
| **How types were made** | shapes at 20 points, same size, rotated to line up; split while more than 5% of a group is over a 4% gap | 20 points of speed (% of his max on the play) and acceleration; split while more than 5% is outside 12.5% and 1.25 yd/s² | a plain grid: rows of 30° turned, columns of turn rate (0, 20, 45, 101, 228, 513, 1,153 deg/s) | 6 features (net turn, bulge, sideways acceleration, speed range, speed variation, net speed change); split while more than 5% is farther than 0.75 |
| **Made from** | games only | games and combine, half each | games and combine | games and combine, half each |
| **Direction** | none | none | saved beside the type, never in it | saved beside the type as a group of 5, never in it |
| **Concentration** | 18 types hold 90% of segments; 114 are tiny | 87 hold 90% in games | 16 hold 90%; type 1, nearly a hold, has 28% | 14 hold 90%; none tiny |
| **Keeps type after 0.5x noise** | 91% | 88% | 68% (94% same or touching) | 77% |
| **Halves of players agree** | 0.53 | 0.58 | grid, so by construction | 0.95 |
| **Exact numbers saved** | length in yards, gap to type, three corner distances | length in frames, his max, start and end speed, second closest type | amount, slope, length, variance, direction at start and end | the 6 features, average speed, exact direction, second closest type |
| **Marks** | last segment, tiny type | finished / last / no cuts, tracking jump | start, slow, cut off by the end, LB | still, slow, tracking jump, first direction uncertain |

Notes on the four, from the results notes:

- **Path** types say little about the route in games (a same-route path is the closer one 52% of the time, chance 50%). On whole combine paths the shapes without types do better than the types. Full story: [[Layer 1 - Path]] and `bdb/out/reports/path/`.
- **Speed** types alternate by construction: a rising piece is followed by a falling one. Pieces are shared with the combine, and the same drill gives the same type across players 21% of the time against 4% for different drills. Full story: [[Layer 2 - Speed]].
- **Angle** types describe the turn. Most of what the angle layer adds to route guessing is the direction saved beside the type, not the type itself. 19 of the 48 types are mostly near-stopped pieces. Full story: [[Layer 3 - Angle]].
- **Layer 4** has a border every 0.4 s whether or not anything changed, so its borders are not cuts. Its types change most where speed and angle cut. Knowing the other three types removes 41% of the uncertainty about its type in games. On WR routes, average speed with direction does as well as its types with direction. Full story: [[Layer 4 - Fixed]].

### Direction

Direction is its own block, beside the four layers, in every row (user's decision, 2026-12-24). Games: 0° is the way his own side goes, 180° straight back, defense turned around. Combine: measured from his first direction over the first 2 yards, because drills have no agreed forward. The two are never mixed.

## 4. How the four are laid side by side

Two tables, built once and checked against the saved layers, are what phase 2 reads (`out/reports/phase2/`).

**Pieces table**, 555,171 rows. One row per piece per layer, all four stacked under each other with a layer column, and the same context columns on every row: keys, type, direction where the layer has it, cut-off mark, the layer's own marks and exact numbers, the moment in the play (seconds since snap, before or after the throw, phase), what he was asked to do, what the play was, how it went, and the drill in the combine.

**Frame row**, 1,331,302 rows. One row per frame per play, with four blocks of the same shape, one per layer: the type, where in the piece (frames in over frames total), and the piece's length. Each block can be filled two ways:

- **Fill A, the type's average.** Every frame of the same type gets the same numbers. The row then says which type, in a form distances work on.
- **Fill B, his own numbers.** His own shape so far, his own speed and acceleration, his own amount turned, his own 6 features. Frames of the same type differ by how he did it.

Plus direction as its own block, and the marks on every row: cut-off per layer, too-short per layer, still, slow, tracking jump, LB, first direction uncertain, and the event tag.

**A past-only version of the row** exists beside the full one. The full row knows later frames: the piece's final type and length, and his max speed on the whole play. The past-only columns use only frames up to now, smoothed as if the play ended there: speed in yd/s, max so far, speed as a share of that, acceleration, yards so far, amount turned so far, direction. It has no types and no piece lengths, because those need later frames.

## 5. Facts about the data that shape the problem

- **Only 52% of frames are in no cut-off piece.** The other 47% sit in at least one path, speed or angle piece that the end of the play cut short, so that piece's type and length are not what they would have been. Layer 4 never has a cut-off piece.
- **The clock shows through.** Time since the snap, position and side alone explain a large share of the frame row. Layer 4's place-in-piece repeats every 4 frames by design, and the past-only yards and max so far grow with time. Anything well explained by the clock is not movement vocabulary.
- **The layers belong together.** A model tells real frames from frames with the layers slid against each other 87 to 97% of the time. Where he is in one piece says where he is in the others.
- **The layers describe the movement, not the mover.** Which type he is in adds nothing beyond his position once the play is known. Inside a type, 1 to 6% of the difference in how he did it is between players, and what a cut costs him is under 1% between players. Raw speeds, by contrast, matched a player to himself inside games 72% of the time in the layer 4 combine test.
- **Path is thin in sequences.** 61% of plays have 0 or 1 finished path piece.
- **Outcomes are rare among the plays in use.** Sacks and tackles for loss are a few dozen plays. Separation at the throw (WR, TE), get-off (DL, EDGE), targets (WR) and pressure allowed (OL) are the outcomes with usable counts. DB has no outcome of its own in the data.
