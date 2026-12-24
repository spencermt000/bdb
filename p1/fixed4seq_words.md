# Layer 4, analysis 2: whole plays as strings of types

Set E at 0.75 (18 types and still), not changed. 3,217 WR plays up to the throw and 5,277 combine reps, development players only. Nothing is locked.

**How to read it**
- **Same one closer** = take a play, one with the same route (or drill) and one with a different one, all from different players. How often is the same one closer? 50% is chance.
- **10 closest** = share of a play's 10 closest plays that have the same route or drill. Chance is about 14% for routes and 26% for drills.
- **Strictly in time** = piece 1 with piece 1, and so on. **Slip** = a piece may also meet the one before or after.
- Only the time both plays have is compared, and only plays of similar length.
- **\*** = the 95% range leaves out no difference at all four starts, in the same direction.

## Plain answer

**Do strings of types find the route and the drill?**
- **Route: a little.** The same route is closer 57.2% of the time (57.5% with a slip). Of the 10 closest plays, 26% have the same route, against 14% by chance.
- **Drill: yes, clearly.** 86.4% (89.7% with a slip), and 86% of the 10 closest against 26% by chance. **Anyone would expect this,** because a drill tells the player what to do.

**Does the order matter?**
- **Against the same types shuffled, yes:** +3.7 points for routes and +14.4 for drills.
- **Against a better way of ignoring order, not clearly.** If the types are paired up in the cheapest way without order, routes reach 57.8% and drills 89.4%. That is as good as the real order with a slip, and better than the real order strictly in time. So for the main test, which types a play has says about as much as their order.
- Order does help find the closest plays for drills: 86 to 87% of the 10 closest, against 79% without order. For routes that is not clear.

**Do they beat speed alone?**
- **Routes:** not on the main test (57.2 against 57.0%). Yes for the 10 closest (26.2 against 22.7%\*).
- **Drills: no.** Average speed in 18 groups does better on the main test, 90.3 against 86.4%\*, and still 1.3 points better with a slip\*. For the 10 closest they are about equal.

**Do they beat layers 1 to 3?**
- **Path and angle types alone: yes,** for routes and drills.
- **Speed types alone: mixed.** On the main test for routes, the speed types are slightly ahead (58.7 against 57.2%), but not clearly at all four starts. Layer 4 is ahead on the 10 closest. For drills they tie strictly in time, and layer 4 is 2 points ahead with a slip.
- **All three together: no.** They beat layer 4 by 2.2 points for routes\* and 1.5 for drills strictly in time\*. With a slip, drills are equal. Part of the lead in routes comes from seeing past the throw. Without that it is 0.9 points.
- **Layer 4 adds something to each single layer** (+1 to +2 points for routes, +3 to +7 for drills\*), but **very little to all three together** (+0.3 and +1.0\*).

**What does sorting into types lose?** About 2 points on the main test (6 features: 58.7 for routes and 88.7 for drills), and 3 to 4 points for the 10 closest\*.

**Length alone** gives nothing for routes (50.5%), but 66% for drills, even though only plays of similar length are compared.

## The table: WR routes in games

3,187 plays are scored, from 70 players. Every row uses exactly the same plays.

{games}

## The table: combine drills

Inside one position, then the six positions averaged. Every row uses exactly the same reps.

{combine}

![Main results](main.png)

**Differences, on the same plays.** WR routes:

{dif_games}

Drills:

{dif_combine}

**By position** (drills, same one closer, strictly in time):

{positions}

- WR is the only position where layer 4 beats speed alone on drills.

## By route: which are found, which get mixed up?

![Route against route](routes.png)

"Most mixed with" = the two routes that are hardest to tell apart from it, with how often the same route is closer than that one (50 = mixed up).

{routes}

- **Found best:** POST, CORNER and SLANT on the main test. HITCH by the 10 closest (40%, against 15% by chance).
- **Mixed up:** POST, CORNER, GO, CROSS and IN. They start the same way, and many throws come before the route breaks.
- **FLAT is below chance** (42.9%). A flat play is usually closer to another route than to another flat play. FLAT and SCREEN also have the fewest plays.
- The types don't say which way he runs. In the drawing of 12 plays, a flat run sideways and an in run straight upfield have exactly the same string.

## Combine: by drill

{drills}

- Drills with many changes of direction are found worst: four bag agility (50 to 57%), five yard wave (61%), TE short shuttle (52%). Speed alone does much better on several of them. They have the same types over and over, at slightly different times, which probably hurts lining up by time.
- Matrix for each position: [drills.pdf](drills.pdf).

## When in the play does the match come from?

![When](when.png)

Only plays with at least 6 pieces (2.4 s). The first two columns are the same amount of time.

{when}

- **Mostly later.** The first 1.2 s say almost nothing about the route (51.8%) and a little about the drill (65%). The next 1.2 s say more, and everything after 1.2 s does as well as the whole play or better. **Expected:** most plays start with speeding up from standing.
- Layers 1 to 3 do much better in the first 1.2 s, but not fairly. Their pieces are longer, so a piece that starts early already contains what comes next.

## The checks

![Checks](checks.png)

Same one closer, %:

{checks}

- **Four starts:** almost no change (57.1 to 57.5% for routes, 86.4 to 86.7% for drills).
- **One play at start 0, the other at start 2:** it costs little. Routes go from 57.2 to 56.5% and drills from 86.4 to 85.4%. For the 10 closest it goes from 26.2 to 24.0% and from 85.9 to 82.9%. With a slip the main test loses only about 0.5 points.
- **0.5x noise:** 57.1 and 86.0%. Almost no change.
- **Lengths within 90%:** length alone drops to 50.0% for routes and 55.9% for drills. Layer 4 goes up to 57.8 and 90.8%, so its result doesn't come from length.
- **Shuffled labels:** 49.4 to 50.1% everywhere, as it should be.

**Seeing past the throw.** Layers 1 to 3 cut and type the whole play, so a piece can carry something from after the throw. Here every play ends at the throw before anything is smoothed or cut:

{throw}

Differences when every play ends at the throw (95% range, start 0 only):

{throw_dif}

**2023-24 and 2025 apart** (drills, same one closer, strictly in time):

{years}

{year_sizes}

- Between the year groups it drops to 84.2% for layer 4, from 87.7% inside 2023-24 and 91.8% inside 2025. The other descriptions drop too, by less for speed alone. The rounding of positions, or drills being run differently, could both do this. The data can't separate them.
- Scores inside one year group may be a little too high, because reps of one year group share the same tracking and setup.

## 12 random plays

[twelve_plays.pdf](twelve_plays.pdf): one random play for each of the 10 routes, and 2 more. Random, not the best ones. {twelve_n} of the closest plays have the same route (bold). The gap is in brackets.

{twelve}

## What is shaky

- **WR strings are short.** The middle pair of plays shares only 6 pieces. 55% of plays have at least one other play with exactly the same string over the shared time, and 22% have 10 or more. Their closest plays are then a tie.
- **Similar length is not equal length.** For drills, length alone still gives 66%. The check with 90% lowers this to 56%.
- **The gap for still is our choice.** With the largest gap instead, layer 4 gets 56.8 and 86.2%.
- **The slip helps some descriptions more than others.** For drills it adds 3.3 points to layer 4 and 0.8 to speed. So how plays are lined up matters about as much as what is compared.
- **"Together" uses equal parts.** Other parts could give other results. None were tried.
- **Ranges for the 10 closest sit a bit too low.** When players are redrawn, some count twice and fill up the 10 places.
- **The types have seen these players.** They were made from the same development players, and so were the path, speed and angle types. The 6 features and the speed groups got their scales from them too.
- **Some drills have few players:** EDGE short shuttle 9, short zone breaks 8 to 14, three cone 10. Their ranges are wide.
- **Many comparisons are shown.** Some of the small ones will look clear by luck.
- **Drills are set tasks,** so a good score there doesn't show that the strings work in games.

## Choices that were not in the request

- **Still:** its gap to every type is {still_gap}, the average gap between two random moving pieces of different types. Reason: speed is not in the types, so a player who stands still would otherwise look like one who runs straight at a steady speed. The 6 features use the same number.

{still}

- **Similar length:** the shorter play has at least 80% of the frames of the longer one.
- **Plays used:** routes with at least 20 players, drills with at least 10 players at the position, at least 11 frames, LB left out. A play is scored if it has 20 possible partners and same-label partners from 5 players.

{plays}

{sizes}

- **Slip:** order is kept, and the first and last shared pieces always meet. A match straight across counts double, so every pair has the same total weight.
- **Shuffled:** one play of each pair, inside the shared time. Average of 5 shuffles.
- **How much of each type** is done in two ways: plain shares, and the cheapest pairing with the gaps. The second one is fairer to compare with, because it also uses that some types are close.
- **Speed groups:** 18 equal groups over games and combine. The gap is the difference between their average speeds.
- **Layers 1 to 3:** the type at the middle frame of each piece. Gaps: best-turn gaps for path, combined gaps for speed, squares apart for angle.
- **Together:** each distance divided by its average, then added.
- **Added rows and checks:** all three layers together with and without layer 4, plays ended at the throw, lengths within 90%, the largest gap for still, and shuffled labels.
- **Checked:** 15 new tests. The types equal analysis 1's, and the path, speed and angle types equal the saved ones on every play. {second} scores were worked out a second time in separate code, all the same.
