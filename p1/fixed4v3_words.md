# Layer 4, round 3: speeding up against slowing down

One new set, **E**: the 5 features of C plus net speed change, signed (last minus first speed). "C like E" = C split to the same number of types as E. No set is chosen, nothing is locked or committed.

## Plain answer

**Does E separate direction? Yes, at 0.5 and 0.75. Mostly at 1.0.**
- Of the pieces with a clear speed change, 0.0% (0.5), 0.4% (0.75) and 6.1% (1.0) go the rarer way in their type. In C it is 29.6%, the same as with no types at all, even with as many types as E.

**Does E separate shape? No better than C.** (Shape = a steady speed change against a rise and fall or a dip.)
- At 0.75, 37% of pieces are in types that mix the two. C has 47%, but C with as many types has 32%.
- Counted per piece: 4.4% have the rarer shape in their type, against 4.3% in C, 3.7% in C with as many types, and 5.7% by chance.
- At 0.75, about half of the bent pieces (49%) are in types that are mostly steady. At 1.0 all of them are.
- Bent pieces are rare: 3.8% of all pieces.

**What did it cost?**
- **More types at the same limit:** 76, 18 and 7, against 53, 11 and 5.
- **Not steadiness.** At 0.75, 77% keep their type at 0.5x noise (C 79%, C with as many types 70%). Two halves of the players agree better: 0.95, against 0.84 and 0.82.
- **Less detail for the same number of types.** Inside an E type at 0.75, the 5 features of C are spread 0.40 to 0.49 as wide as over all pieces. In C with as many types it is 0.32 to 0.42. So E spends its extra types on direction.
- **The year problem is about the same as in C:** 5.9% at 0.75, against 5.1% (shuffled years about 1%).

## The new feature first

**It is steady and hardly affected by the rounding, but its size is the speed range again.**

{noise}

- With 1x noise, a clear change flips its sign in 0.1% of cases.
- Small changes flip more often: 3.5% of all pieces flip at 0.5x noise.

2023-24 against 2025, same drill and position (middle values):

{years}

How much it repeats the other five:

{repeats}

- **Without its sign it is almost the same as speed range (0.99).** So the new part is the direction. The size of the speed change now counts three times: speed range, speed variation and net speed change.
- Floor: 0.059 yd/s. Before and after scaling: `features/net_speed_change.png`.

## The table

Same type / same or a close type, luck in brackets. ARI: 1 = the same, 0 = chance.

{main}

- "Same or close" is lower in E partly because fewer of its types are close to each other (luck is lower too).
- E's better numbers against "C like E" don't come from finer cuts. The new feature moves only 0.04 SD at 0.5x noise, so splits on it hold.

Where the year difference in E comes from: still mostly sideways acceleration.

{left}

## Shape

**The line.** From the 5 speeds: how far does speed go above both ends (rise and fall) or under both ends (dip)? 0.1 yd/s or more = bent, because 99% of made-up steady runs with 0.5x noise stay under it. Steady = ends 0.4 yd/s or more faster or slower, and isn't bent. That gives 62.2% steady, 1.4% rise and fall, 2.3% dip. The rest is neither and isn't counted. A type mixes when the rarer shape holds at least half of its share over all pieces. Chance = shapes shuffled inside position and games or combine.

{shape}

- With the 0.2 line the answer is the same.
- **The size of the bend doesn't decide it alone.** At 0.75, bent pieces left in mostly steady types turn back by 0.15 yd/s (middle), the others by 0.26. At 0.5 there is almost no difference (0.17 and 0.18).

## Pieces with 2 to 4 slow frames

**At 0.75, 57% are within the limit in E, 45% in C and 64% in C with as many types.** Sideways acceleration puts most of the rest outside: it is the largest part for half of them, and 64% of them would be inside if it fit perfectly. They are nearly always below their type's average there. Net speed change plays almost no part.

{slow}

## Round 2's most different pairs

**At 0.75, E separates 7 of the 11:** C types 2, 3, 4, 6, 8, 9 and 10. **1, 5, 7 and 11 stay together.** C with as many types also separates 7, though not the same ones, so the count alone says little.

{pairs}

- In 2, 6, 8 and 9 the two pieces change speed in opposite directions. Pairs 3, 4 and 10 don't, or hardly.
- **1 and 11 show what E still misses.** Both pieces end about as much slower (1) or faster (11), but one does it evenly and the other dips and comes back. In 1 the dip is a tracking jump. In 11 it isn't: one is a round, slow turn and the other a sharp cut.
- 4 of the 11 sudden pieces are tracking jumps. In 7 one player is barely moving.
- Drawn in `pairs/round_2_pairs.pdf`.

## The 5 closest pairs of types at 0.75

{near}

- **15 and 17, and 16 and 18: easy to tell apart.** The second one bends more.
- **2 and 3, and 10 and 15: they differ in how steeply speed changes.** It shows over 8 pieces, but single pieces overlap.
- **6 and 8: hard to tell apart.** Both are nearly straight. Speed rises slightly in 6 and stays flat in 8.
- In 4 of the 5 pairs both types go the same way. In 6 and 8 the change itself is small.
- Drawn in `pairs/closest_types_E_0.75.pdf`.

## What E loses on the other features

Spread (SD) inside the types, 1 = as wide as over all pieces. Brackets = not in E or C.

{cost}

- Suddenness (acceleration range, turn variation) is lost as much as in C.

## By average speed, at 0.75

{speed}

## What is shaky

1. **Shape is still mixed.** No feature in E measures it directly. It only shows when speed range is bigger than the net change, and the log makes that difference small.
2. **The scaling pulls small changes apart.** Pieces at +0.1 and -0.1 yd/s are 0.87 SD apart, pieces at +1.0 and +1.2 only 0.08 SD. So one hump around 0 becomes two (see the drawing), and small changes count for more than their size suggests. At 0.75, types 7 and 8 sit at 0, so there the smallest changes aren't forced to a side.
3. **"In types that mix" jumps,** because a whole type counts or doesn't. The share per piece is steadier, but it can't get far from chance when only 3.8% are bent.
4. **At 1.0, 45% of pieces are in types that still mix directions** by the same rule as for shapes.
5. **The rounding is still there:** at 0.5 the years differ in 11.6% of pieces (2.4% shuffled). With 2025 on the grid too it is 4.5%.
6. **Tracking jumps** are still in the data, as in rounds 1 and 2.

## Choices that weren't in the request

- **SD of the new feature** is measured around its average, as for the others, but the average isn't taken off. That changes no gap, only where 0 is in the drawings.
- **C like E:** C's own splitting tree, carried on to E's number of types, also in the checks with halves, later starts and another seed.
- **The shape line (0.1), the second line (0.2) and "mixes"** are Claude's, set before any types were made. The shuffling for chance was corrected after the first run: over all pieces it changed the weighted shares (5.0 instead of 5.7). No result changed.
- **Added by Claude:** which bent pieces stay unseparated, the spread inside the types, and which feature carries the year difference.
- **The noisy, moved and grid copies were made again,** because round 1 saved only its 11 features. Those 11 came out exactly the same, and C and its checks equal round 2's.

## Files

- `types/<set>/`: as before. `averages.npz` has 12 features and says which are in the gap. `types.pdf` for the three E sets, `types/plays_E.pdf` for the same plays as before.
- `net_speed_change_scaling.json`: floor, caps and SD of the new feature. The other five: `../fixed4/scaling.json`.
- `checks/`, `features/`: all tables. Pieces: `../fixed4/pieces.parquet`, same rows.
