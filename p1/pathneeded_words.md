# Can the path layer be dropped?

Nothing was remade or deleted. Path v1.0 is unchanged. You make the decision.

## Plain answer

<<LINE>>

- **By your line, path can go.** On routes, drills and position it never reaches 1 point, at full or half weight. The highest top of a range is +0.6 (drills, half weight, without direction). It also stays under 1 with noise, at the other three starts, with a slip, in both combine year groups and in the other two picks of plays. The closest is +0.95.
- **Path makes position worse** (-1.5 points, -0.7 at half weight), and does nothing for routes.
- **Look-back is at least as good as path within your 1 point,** so it could replace it. But path passed by itself, so nothing has to replace it.
- **Look-back doesn't earn its place under your line.** It helps drills clearly (+2.6 points, +0.7 with direction). But it is slightly below 0 on routes with direction (-0.2) and on position (-0.3). Both are small, but fully below 0.
- **Angle adds nothing on the main score** (1 - 4): about 0 on routes, -0.1 and -0.3 on drills, -1.8 on position. Report only.

**Where path does help:** drills for DB, +1.5 points at full weight and +1.2 at half, without direction. With direction it is +0.2. Averaged over the six positions this disappears, because it makes TE and OL worse. Look-back helps DB drills more (+3.0).

## The line

Points, 95% range. Path can go: the top of 2 - 1 under +1, at both weights. Replace: the bottom of 3 - 2 above -1, at both weights. Earns its place: 3 - 1 fully above 0 somewhere and nowhere fully below 0.

<<LINED>>

## All rows

Same label closer, strictly in time, in %. 50% is chance. 95% range in brackets. "Direction alone" already is direction.

<<MAIN>>

- **The shortest list does about as well as the longer ones.** Speed + layer 4 (row 4) is as good or slightly better on routes and position. Only drills gain clearly, from look-back.
- **Position with direction** is not used for the line, because direction partly gives position away: alone it reaches 73.8%.

**Same label among the 10 closest,** in %:

<<TEN>>

## All differences

**Same label closer, strictly in time**

<<DIFF>>

**With a slip of one place**

<<DIFFSLIP>>

**10 closest, strictly in time**

<<DIFFTEN>>

- For the 10 closest, angle does add a little without direction: +1.4 on routes (0.0 to 2.3) and +0.8 on drills. On position it is worse there too.

## Does it hold?

**At all four starts:**

<<STARTS>>

**With other random plays,** position without direction:

<<PICKS>>

**Only windows with a full 2 s behind them:**

<<FULL>>

- With a full 2 s, look-back also helps routes without direction (+0.6) and is no longer below 0 on position. With direction it is still slightly below 0 on routes.

## Other look-backs

3 - 1, so against no look-back:

<<SPANS>>

3 - 2, so against path:

<<SPANS2>>

- Sorting look-back into 16 groups costs little. So it doesn't beat path only because it is raw numbers.

## Splits

**Routes**

<<BYROUTE>>

- Look-back helps SLANT, OUT, FLAT and SCREEN, and hurts GO, POST and HITCH. That cancels out.

**Position,** without direction

<<BYPOS>>

- Path hurts OL most (-4.0). Look-back helps OL (+2.5) and hurts WR (-3.5).

**Drills,** without direction. Row 1 in %, the rest in points

<<BYDRILL>>

- **Path helps most in** the DB back pedal with a 90-degree break (+9.0), the WR slot sail route (+5.5) and the WR gauntlet (+4.2).
- **It hurts most in** the TE block explosion (-13.5) and end zone fade (-6.9). Single drills have few players, so read these loosely.
- **Look-back helps most in** the short shuttle (up to +15).

## Noise

**How far the look-back numbers move**

<<MOVES>>

- With a full 2 s behind it, net turn moves about 1 to 4 degrees (middle). In early windows it moves 5 to 16.

**How far each part moves,** as a share of the gap between two random windows (same data):

<<MOVESB>>

- In games, look-back moves about as much as angle and layer 4, and about twice as much as path. In the combine it moves about as little as path.

**The line on noisy plays**

<<NOISE>>

**The rows on noisy plays,** without direction, in %:

<<NOISEROWS>>

**The two combine groups apart,** drills:

<<YEARS>>

- In 2025 path is worse than in 2023-24 (-0.8 against +0.1 without direction). Look-back helps in both, less in 2025.

## What this test can't tell

- **Whether path knows nothing.** Every part counts the same, so adding one makes the others count less. A drop only means path adds less than it takes away.
- **Other uses of path.** This test asks how alike whole plays are. It says nothing about describing a route in words, telling players apart, guessing with a model, or the parts of phase 2 that use path.
- **How good look-back could be.** Its net turn follows layer 4's rule, so wobble while he still stands counts as turning. In a check on 400 plays, about 34% of look-backs in games start while he is still standing (combine 7%). A version that starts counting when he moves could do better. I didn't try it, because the rule was set before the run.
- **What happens after the throw,** for routes and position. Those plays end there.

## The plays

<<SIZES>>

Look-back windows, in %. Early = less time behind them than asked. None = under 1 yd traveled.

<<FACTS>>

- **Correction to my plan:** I expected 12 to 15% of game windows without look-back. It is 22 to 24%, because these plays end at the throw and I had measured whole plays.

## Choices not in the request

1. The line is read at start 0. The other starts are shown beside it.
2. "Both weights" also counts for 3 - 2.
3. Under 1 yd traveled there is no look-back, and the window is treated like still.
4. Look-back numbers are prepared like layer 4's features, and both count the same.
5. Position: up to 10 random plays per player, up to the throw, plays without a throw left out.
6. Every part counts the same. With direction, direction is half of the total.
7. 300 redraws of the players for the ranges, as before.

## Checks

- All 857 tests pass. The report code isn't covered by them.
- 28 numbers known from `fixed4_sequences` and `fixed4_direction` come out exactly the same, for example layer 4 alone 57.1% on routes and 86.4% on drills.
- **The look-back check failed at first** (928 of 12,375 numbers). My check used the angle layer's rule for standing still, and the run layer 4's, as logged. I corrected the check, not the run.

<<CHECKS>>
