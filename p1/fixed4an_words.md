# Layer 4, analysis 1: what the 18 types are and where they show up

Set E at 0.75, 18 types, not changed. {n_pieces} pieces from 17,256 game plays and 5,344 combine reps, development players only. Types are numbers only. Nothing is locked.

**How to read it**
- "Points" = the share of a type in one group minus its average share in the other groups.
- **Solid** = same direction with pieces starting 0, 1, 2 and 3 frames later, the 95% range leaves out no difference each time, and not thin.
- **Same speed** = only pieces in the same speed group are compared (under 2, 2 to 4, 4 to 6, over 6 yd/s).
- **Thin** (never called solid): under 10 players, under 100 pieces, under 10 pieces of the type both seen and expected, or a comparison that covers under half of the group's pieces.

## Plain answer

**The types say a lot about what a player is doing at that moment, a fair amount about position and drill, and only a little about the route.** Much of it is what anyone would expect.

**Positions**
- Positions use the types differently, and that is still true at the same speed. In games by the throw, 73 of 114 position findings are solid as they are and 73 at the same speed (luck gives about 1). But they are not all the same ones: 45 point the same way as they are, at the same speed, and at the same speed and time. 4 are solid in opposite directions.
- **Clearest, by the throw** (points as it is, then at the same speed and time): type 3 more for WR (+12.3, +14.4) and TE (+5.4, +6.5), less for OL (-8.1, -8.9) and DL (-6.2, -6.8). Type 2 more for DB (+4.3, +6.5). Types 4, 5 and 7 more for OL. Types 9 and 11 more for DL. Still more for DB (+3.9, +3.7).
- **After the throw** it changes: WR and TE have more of the slowing types (14, 9, 12, 11), OL more of 4 and 8, DL more of 1 and 2.
- **Players of one position are much alike.** In games by the throw, a player's share list is 0.18 away from his own other half, 0.21 from another player at his position and 0.27 from other positions (0 = the same, 1 = nothing shared). The gap to teammates in position is real but small (0.025), and not clear for EDGE.
- **In the combine, position mostly means different drills.** In the 3 drills everyone runs, only 12 of 100 findings are solid (11 at the same speed).

**When**
- In the first 0.8 s, type 3 is 48% of pieces and type 1 is 27%. **Anyone would expect this:** players start from standing and speed up.
- After the throw there are more of 9, 11, 8, 14 and 4 and less of 1, 5, 2 and 10, also at the same speed and time, but only by 4 points or less. Type 3 looks 16 points lower after the throw, and nearly all of that is just time (-0.7 left).

**WR routes**
- Routes differ in their types: 102 of 175 findings are solid as they are, 79 of 158 at the same speed, 58 of 126 at the same speed and time (luck: about 2). 39 point the same way in all three.
- **Left at the same speed and time:** HITCH has more of 14, 12 and 9. IN has more of 13. OUT more of 7. SLANT more of 10 and 5. CROSS more of 1 and 5. POST and GO more of 3 and 2. **Most of this is what anyone would expect:** a hitch slows down, in, out and slant turn, post and go start straight.
- **One piece says little about the route.** Two pieces of the same type from different WRs share a route 13.8% of the time, against 12.6% by chance (+1.2 points). At the same speed and time it is also +1.2. Types 14 and 12 do much better (37 and 41%, against 15 and 17%), because hitches use them a lot. Types 3, 1 and 15 are near chance.

**Drills**
- Drills differ the most: 628 of 843 findings are solid as they are (luck 16), 544 of 802 at the same speed (luck 20), 423 of 681 at the same speed and time (luck {luck_d}). **Expected too:** a drill tells the player what to do.
- Two pieces of the same type share a drill 7 to 18 points more often than chance at the same speed and time, depending on position.
- 2023-24 and 2025 mostly agree. At the same speed and time, 281 of 423 solid findings hold in 2025, 100 could come from the position rounding, and 42 have too few players in one year group. **{n_ok} findings point the same way in all three comparisons and hold in 2025 in each.** The largest: types 6 and 8 in the forty-yard dash and line drill, 5 in the OL deep/short pull and slot strike route, 1 and 5 in the slant, 2 in the pass rush drop, 10 and 13 in run the hoop.

**What follows what**
- The order inside a play is far from random: 84 to 92% of tested pairs are solid (luck: none). 39 to 55% are **left** after the two checks (also there with one piece skipped, not made by steady runs with noise): 151 of 326 by the throw, 172 of 332 after it, 172, and 192 of 351 in the combine.
- **Most of the pairs that are left are ones that happen less often than chance, many of them never:** at the same speed, only 41 of 123 by the throw, 33 of 146 after it and 41 of 159 in the combine are "more often than chance".
- **Pattern:** slowing pieces are followed by slower or more turning ones (9 to 14 or 12, 14 to 18, 12 to 17, 11 to 13 or 16), and speeding up fades (3 to 2, 1 to 2 or 5, 2 to 6 or 4). Hard slowing is almost never followed directly by hard speeding up in the types with little turn (14 to 3: almost never). It does happen in the types with a larger turn (16 to 15 or 10).
- **This is mostly what anyone would expect,** because a body can't change speed or direction at once. A type following itself is mostly not left.
- It is much the same at every position: 95 to 100% of the pairs that are left point the same way there. The few solid exceptions are mostly OL in the combine (3 pairs).

## 1. What each type is

![The 18 types](types_overview.png)

Games and combine together, half each. Middle value, with the 10% to 90% range in brackets. Ordered by turn (four groups), then from slowing down to speeding up. Games and combine apart: `tables/types.csv`.

{types}

- Speed is wide inside almost every type, because it isn't one of the 6 features.
- Types 17 and 18 are the slowest, and about a third of their pieces have 2 to 4 slow frames. Their turn is the least certain, because direction is hard to measure when he barely moves.

## 2. Who uses them

![By position](positions.png)

Pieces and players behind each position:

{who}

**Largest findings that hold as it is, at the same speed, and at the same speed and time** (the 8 largest in each part, by the last column):

{pos}

**How different are players of the same position?** Distance between share lists. "Himself" is his own other plays, or another rep of the same drill in the combine.

{players}

- At the same speed the distances are all larger, because each speed group has fewer pieces.

## 3. When

![By time](time.png)

All positions together, games. Share, and points against the other times:

{when}

**After the throw minus before,** all positions, solid at the same speed and time:

{throw}

## 4. WR routes

![By route](routes.png)

![By route and time](routes_by_time.png)

Only pieces that end by the throw. ANGLE and WHEEL are left out (under 20 players). **Solid in all three comparisons,** the 16 largest:

{routes}

**Same type, same route?** Pairs of pieces from different WRs, %:

{same_route}

- Knowing only the speed group gives about the same (+1.1 points) as knowing the type. At the same speed the type still adds +1.2, so the two are not the same information.

Players, pieces and how much of each route can be compared at the same speed and time:

{route_n}

## 5. Drills

![By drill](drills.png)

By time: [drills_by_time.pdf](drills_by_time.pdf). **The 20 largest that hold in all three comparisons and in 2025:**

{drills}

**Same type, same drill?** Inside one position, same speed and time, %:

{same_drill}

**Flagged: solid, but could come from the position rounding** (2025 points the other way or is under half as large). The 10 largest at the same speed:

{flags}

- In the same drill and position, 2025 has a bit more of types 8, 6 and 3 and still, and less of 2 and 7 (0.6 to 1.3 points each). This can be the rounding or different players. The data can't separate them.
- Every flag is in `tables/combine_by_year.csv`.

## 6. What follows what

![What follows what](follows.png)

Same, shuffled only among pieces of the same speed group: [follows_same_speed.png](follows_same_speed.png). By position: [follows_by_position.pdf](follows_by_position.pdf).

{follow_n}

**Pairs that are left at the same speed and happen more often than chance,** in games by the throw, after the throw and in the combine alike. Numbers are times chance:

{follow}

- The steady runs land almost only in types 8, 4, 6 and 9. So they show that 8 after 8 or 4 after 4 can be made by nothing happening, but they say nothing about the other pairs.
- With one piece skipped, the effect is usually clearly weaker. So part of the neighbor effect may come from the shared frame and the smoothing.

## The 5 strongest findings, drawn

8 random real pieces each, with the play around them: [strongest_findings.pdf](strongest_findings.pdf). The strongest one from each part at the same speed. Strongest means the most certain, not the most interesting.

{strong}

All five are close to what anyone would expect. The first one partly reflects which drills WRs run.

## Extra: rise and fall, or dip, as a mark

Beside every piece in `pieces_with_marks.parquet`: the mark, its size in yd/s and whether there is a tracking jump. 4.0% of pieces have the mark (12,725, of which 43 have a tracking jump). Share of pieces, %:

{marks}

- Dips are most common in drills with hard changes of direction: pass pro mirror 15%, short shuttle 13%, box drill 9%. Hitches have the most rise and fall of the 10 routes (3.1%).
- These have no "solid" check. {dip}% of all dips sit in types 17 and 18, the ones that turn the most.

## What did not hold at all four starts

{n_not} comparisons leave out "no difference" at the normal start but are not solid. {n_flip} of them even change direction at another start. By part:

{not_n}

The clearest examples, points at each start:

{not_ex}

- **When:** type 3 at 0.8 to 1.6 s flips, probably because moving the pieces later moves them out of the speeding up at the start. So exact shares by time depend on where the pieces start.
- **Positions:** DB having less of type 3 by the throw fades from -5.6 to -0.5.

## What is shaky

- **Speed is only taken out roughly.** Inside a group like "over 6 yd/s" players can still differ in speed.
- **Same speed can create differences.** Some findings change direction once speed is fixed (WR and type 5: +1.5 as it is, -5.0 at the same speed). Neither number is wrong. They answer different questions.
- **FLAT and SCREEN** have few plays and few matching pieces (47 and 37% covered), so nothing about them is solid at the same speed and time.
- **Time groups are 0.8 s wide,** so routes and drills can still differ in time inside a group.
- **EDGE (23 players) and TE (28)** are small in games. Fewer findings there doesn't mean fewer differences.
- **336 players are in both games and combine,** so the two are not fully separate checks.
- **Many findings are tested at once.** The luck counts (shuffled labels) show up to about 2.5% would be solid by luck. There is no luck count for "when".
- **Solid doesn't mean large.** Many solid findings are under 2 points.
- **The four starts are not four separate checks.** They use the same plays and mostly the same frames.
- **The types are slices of a continuous range,** so a share can move because pieces sit close to a border.

## Choices that were not in the request

- Shares count still pieces. Each player counts the same inside his position. LB is left out (2 players in games, 3 in the combine).
- Positions are also compared at the same speed and time, not only the same speed.
- Pieces that cross the throw, and plays with no throw, are in `tables/phases.csv`, but have no findings of their own.
- Drills are compared with other drills of the same position, then averaged over positions.
- The time groups, the limits for thin, "left" for the follow table and the four turn groups used for ordering.
- Two rules were added after seeing numbers: a type with almost no pieces is thin (after the small sample), and a comparison that covers under half the pieces can't be solid (after the full run).
- The 5 drawn findings are ones where something happens more often, because an absence can't be drawn.
- **Checks:** 13 new tests, the types at the normal start equal round 3's, and 9 numbers worked out a second time in separate code (7 equal, 2 that use random shuffles within 1%).
