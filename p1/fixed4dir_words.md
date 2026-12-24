# Layer 4 with direction: the route test again, and a quick once-over

Set E at 0.75 (18 types and still), not changed. Each moving piece now also has a direction group from 1 to 5, so a type reads 3.1 or 3.2. Development players only. The combine half of Part 2 was run twice: the first rule for "his first direction" didn't work, so it is now the line over his first 2 yards (your decision). v1.0 is saved in `../fixed4_v1_final/`.

## Plain answer

**Does direction help find the route? Yes, clearly.**
- The same route is closer 61.4% of the time with direction, 57.1% without (+4.4 points, range 3.5 to 5.0). Of the 10 closest plays, 30% have the same route instead of 26% (14% by chance).
- It helps every description by 3 to 4 points, at all four starts.

**But most of it is direction itself.** Direction alone, with no types, already reaches 60.0%. The layer 4 types add 1.5 points to that. For the 10 closest plays they add more: 30 against 23%.

**Does layer 4 beat the others once all have direction? No.**
- Average speed in 18 groups does the same (61.3%). Layer 4 is only ahead on the 10 closest (30.3 against 28.4%\*).
- The 6 features without types (61.9%\*) and path, speed and angle types together (61.9%) are about half a point better.
- All four layers with direction reach 62.0%. Layer 4 adds 0.1 points to the other three.

**Which routes get better?**
- **FLAT: yes, a lot.** From 43.2 to 68.7%. It was below chance before.
- **IN: a little.** From 54.8 to 59.1%. It is still mixed up with POST (47%) and CORNER (49%).
- **Also:** SCREEN (47.5 to 75.0%), CROSS (54.8 to 64.5%), CORNER, POST and SLANT.
- **No clear change:** GO and HITCH. OUT is clearly better only with a slip (+3.7\*). The 10 closest get worse for HITCH (40 to 34%\*).
- **For FLAT and SCREEN, direction alone does even better** (73.9 and 76.3%). The types pull them back a little.
- **POST and CORNER stay mixed up,** as you expected: 55 and 47%, as before (56 and 47%).

**Part 2: are the types with direction in order? Yes, with the new first direction in the combine.**
- The 18 types are exactly round 3's.
- At 0.5x noise, 100.0% of pieces without a slow frame stay in the same or a touching direction group, and 98% in exactly the same one. That holds for games and for the combine.
- **The new first direction works.** In forties, the fast part is more than 22.5° away from it in 3% of reps, instead of 63% with the old rule.
- **It is still uncertain in 5% of reps,** mostly in a few drills: the screen drill (48%), the fold block pull (39%) and the slide and shuffle wave (25%). There he already turns inside the first 2 yards.

## Part 1. The route test

3,187 plays are scored, from 70 WRs, the same ones as in analysis 2. Every play ends at the throw before anything is smoothed or cut. **How to read it:** as in `fixed4_sequences`. 50% is chance for "same one closer", 13.9% for the 10 closest. \* = the 95% range leaves out no difference at all four starts.

{main}

![](direction_helps.png)

**Differences** (points, 95% range):

{dif}

**By route,** layer 4 types, strictly in time:

{routes}

![](route_against_route.png)

- **The exact angle does slightly better than the groups:** +0.5 points\*, and +1.8 for the 10 closest\*.
- **Four starts:** 61.4 to 62.0% with direction, 57.1 to 57.5% without.
- **Direction as one equal part** beside three or four layers instead of half: 61.2%, so 0.7 to 0.9 points lower.

## Part 2. Quick once-over

**How many types?**

{many}

- All 90 possible combinations exist on both sides. None is tiny: the rarest has {rare} players.
- Pieces in each group: {groups}. Not one moving piece ends where it started.

**Do pieces keep their type and direction?** Share in %, luck in brackets. LB left out.

{keep}

- **Your 90% line is passed.** But luck alone gives 58%, because a group touches one or two of only five. The exact group is the harder test: {gkeep}% in games and {ckeep}% in the combine (81% with the old rule).

**The first direction in the combine: the line over his first 2 yards traveled.** 5,307 reps. {short} of them never travel 2 yards, so they use the line to his farthest point and are marked.

{bydrill}

- **Turns inside** = the largest angle between any two of the four half-yard stretches. **Uncertain** = the line over 2 yards is more than 22.5° from the line over the first yard. The 15 drills with the most uncertain reps are shown, plus the forty. Drills with under 30 reps are left out here. All are in `tables/first_direction_by_drill.csv`.
- **24% of reps already turn more than 22.5° inside the first 2 yards.** Mostly the two lines still agree: the middle difference is 3°, and 90% are within 14°.
- In drills like the screen drill, "first direction" is partly a direction after a turn. Compare directions there with care.

**Before the decision,** on the 672 forties (these five use straight-line distance, not yards traveled):

{first}

**Which way do they go?** Share of moving pieces in each group, every player the same.

{where_}

**WR routes:**

{where_r}

- As anyone would expect, WRs mostly go upfield before the throw and DBs and OL mostly go back.
- **FLAT and SCREEN go sideways,** which is why direction finds them. IN looks like the deep routes up to the throw: 66% straight upfield, and only 9% sideways.

![](types_with_direction.png)

**The 18 types:** made again from scratch, they equal round 3's exactly. All 318,655 pieces get the same type.

## What is shaky

- **Combine direction in drills that start with a turn,** see above. Those reps are marked. Nothing in Part 1 uses it.
- **Some of the gain is simple.** Going sideways or back before the throw nearly gives FLAT and SCREEN away. For the other eight routes, the change is between -1 and +10 points.
- **FLAT and SCREEN are thin:** 95 and 87 plays.
- **WR strings are short,** about 6 shared pieces, as before.
- **Left and right are the same,** so a route breaking inside looks like one breaking outside. That alone can keep POST with CORNER and IN with OUT.
- **Half direction, half types** is your rule. Other mixes could do better or worse and were not tried, except direction as one equal part.
- **Slow pieces:** their direction moves more with noise, and they are marked.

## Choices that were not in the request

- **Added per play:** a pair of plays gets one average type gap and one average direction gap. Each is divided by its average over all pairs, then added. With a slip, each part finds its own best slip.
- **Direction is half in every row,** also beside three or four layers.
- **Direction gap:** 45° per group, or the exact difference. Still against any direction = {still}°, the average gap between two random moving pieces of different groups.
- **A border belongs to the group above it.**
- **"Aren't slow"** was tested two ways, no slow frame and at most one. Both give 100.0%.
- **Types with direction are counted apart** in games and combine, because a group means something else there.
- **Added checks:** labels shuffled between plays (49.8 to 50.1%, as it should be), the forties test, the four half-yard stretches, and a second calculation of the main numbers in separate code (same results). Without direction, all 21 numbers shared with analysis 2 come out the same.
