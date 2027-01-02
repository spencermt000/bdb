# State models on real plays: more starts, all four combinations

**This is a small sample:** the same 40 WR and 40 DB development players as in `3_real_small`, 1,198 game plays and 1,116 combine reps. 32 types, dial at 0.1x. Trial types with numbers only. Nothing is picked.

## Plain answer

- **More starts don't make the types steady.** On the same players, the best of 10 starts agrees with the best of 10 others 0.49 to 0.63. With 1 start it was 0.41 to 0.58. Plain values on the plain frame don't gain at all (0.53 and 0.51).
- **Two halves of the players gain little or nothing:** values 0.47 to 0.47 and 0.51 to 0.50, the motion rule 0.38 to 0.43 and 0.35 to 0.37.
- **So starts weren't the cure.** Many different sets of 32 types fit these plays about as well, and the best-scoring ones don't look alike.
- **Values come back more than the motion rule, with both inputs.** Halves: 0.47 against 0.37 on the plain frame, 0.50 against 0.43 on the features.
- **Features come back a little more than the plain frame, with both rules** (0.50 against 0.47, 0.43 against 0.37). For values the ranges of the 5 splits overlap.
- **Some types come back in every split:** 5 to 14 of 32, by fit. The fastest running does in all four fits, standing still in three (4 of 5 splits with the motion rule on the features).

## Do more starts help?

Best of n starts against the best of n others. Same players: middle 80% of 200 random draws in brackets. Two halves: lowest and highest of 5 splits.

{{starts}}

![More starts](more_starts.png)

{{each}}

- **Not tested:** the fits were still gaining a little in round 50. More rounds could bring starts closer together, or not.

## Next to the made-up plays

The made-up plays had 1 start per half, so the real number with 1 start is the one to compare. They had no 32 types.

{{made}}

- Values land between steady changes and no states. The motion rule lands inside the range of the no-states plays.
- Only a rough comparison: other numbers of plays and types, and the real halves are also compared on plays they were fitted on.

## Which types are found again?

Found again = in both halves of a split, at least half of the type's frames are one type there. Strict = the two also overlap by at least half of all their frames together. Best of 4 starts per half. No cut-off is set.

{{kept}}

## Stays and types

{{stays}}

- **The motion rule on the plain frame makes longer stays and some rare types.** Its rarest type has only 23 of the 80 players.

## Borders where something happens

Main events of analysis 2: 1.5 yd/s lost or gained, or 30° turned, in 0.4 s. Within 0.2 s of the middle. Luck = all borders of a play moved by the same random amount.

{{events}}

- **These numbers depend on the start.** In `3_real_small`, with another best start, fit 1 had a border at 88% of hard brakes (luck 68). Here it is 67% (luck 67). Fit 2 went from 66 to 46% for sharp turns. So no single row should be trusted.
- A stay that covers a whole speed-up has its borders at the start and the end, and counts as a miss here.

## Every type

Slowest first. WR / DB = whose frames they are. All frames together are 51% WR and 49% DB. Type numbers can't be compared between fits, or with `3_real_small`.

**1. Values, plain frame**

{{types1}}

**2. Motion rule, 7 features**

{{types2}}

**3. Values, 7 features**

{{types3}}

**4. Motion rule, plain frame**

{{types4}}

## Pictures

The same 12 random plays as before. Color = average speed of the type, darker is faster.

![WR](plays_WR.png)

![DB](plays_DB.png)

## What this can't show

- **If states are real,** or how many there are.
- **Why the types aren't steady.** Too many types, too few rounds, too few players, or movement that has no clear borders would all look like this.
- **Which fit is right.** Coming back more often isn't the same as being right.
- **If it holds for other dial settings or other players.**

## Checks

{{checks}} checks with separate code, all right (`checks.csv`). Every frame is in exactly one stay, no test player, none of the 60 plays, the best start is the one that is read, and 8 fits made again are the same. The model doesn't read the first and last 2 frames of a play.
