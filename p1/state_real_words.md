# State models: a first small test on real plays

**This is a small sample:** 40 WR and 40 DB development players, 1,198 game plays and 1,116 combine reps. Trial types with numbers only. Nothing is picked. Two fits, 32 types, dial at 0.1x, WRs and DBs, games and combine in one model.

## Plain answer

- **Both fits cut real plays into short pieces.** 8 to 10 stays per play, the middle one 5 frames (0.5 s).
- **The types aren't steady yet.** Two halves of the players agree 0.49 with plain values and 0.39 with the motion rule (1 = same, 0 = chance). Values land between the made-up plays with steady changes and those with no states. The motion rule lands inside the range of the no-states plays.
- **Part of that isn't the players.** The same 80 players fitted from another random start agree only 0.51 and 0.53.
- **Some types do come back:** 11 of 32 in all 5 splits with values, 6 of 32 with the motion rule. With values they are mostly standing still, starting, and running fast.
- **Borders land near brakes, speed-ups and sharp turns only a little more than by luck:** 15% against 12% with values, 13% against 11% with the motion rule.
- **All 32 types are used,** and no type belongs to a few players. The one with the fewest still has 59 of the 80.

## The plays

{{sample}}

Not every player has game plays. No test players, and none of the 60 plays to mark.

## Stays and types

{{stays}}

- The first and last stay of a play are cut off by the play itself, and are counted.

## Do two halves agree?

Real: 5 splits of the players, lowest and highest in brackets. Made-up: step 1b, same fit and dial. It had no 32 types, so 16 and 64 are both shown.

{{halves}}

- **Only a rough comparison.** The made-up fits had other numbers of plays and types. The real halves are also compared on plays they were fitted on, the made-up ones on new plays. That helps the real numbers a little.

## Which types are found again?

Found again = in both halves of a split, at least half of the type's frames are one type there. Strict = the two also overlap by at least half of all their frames together. No cut-off is set.

{{kept}}

The same for the made-up plays, number of types with 16 / 64:

{{madekept}}

## Do borders land where something happens?

The events of analysis 2: 1.5 yd/s lost or gained, or 30° turned, in 0.4 s. A border counts if it is within 0.2 s of the middle of the event. Luck = all borders of a play moved by the same random amount, 200 times. "All" also has events in the first 0.5 s, at the very end, and turns under 2 yd/s.

{{events}}

- **The share of borders can't get high.** There are about 6 borders for every main event. The share of events with a border says more: 80% against 63% by luck with values, 61% against 54% with the motion rule.
- **With the motion rule, hard speed-ups get no more borders than by luck** (50 against 51%). With values, sharp turns don't either (62 against 63%).
- **This test isn't fair to a type that is a movement.** If a whole speed-up is one stay, its borders are at the start and the end, not in the middle where the event is measured. So few borders there can be good or bad.

## Changes: short stays between two longer ones

Shorter than the stay before and the one after. "Short" has no agreed limit, so there are three.

{{short}}

- This only says how common they are, not that they are real changes. Flicker looks the same here.

## Every type

Slowest first. Speed change: + = speeds up. WR / DB = whose frames they are. All frames together are {{wr}}% WR and {{db}}% DB.

**1. Plain values, plain frame**

{{types1}}

**2. Motion rule, 7 features**

{{types2}}

- **Games and combine differ.** The fastest type of fit 1 (10.4 yd/s) is 5.7% of combine time and almost never in games. The fastest of fit 2 (9.4) is 8.5 against 0.3%.
- **Some types lean to one position.** Fit 1: type 6 is 91% DB, type 15 82% WR. Fit 2: type 17 is 85% WR, type 9 84% DB.
- With the motion rule a type is a way of changing, so its averages describe it less well.

## Pictures

12 plays of 12 players, picked at random. Color = average speed of the type, darker is faster.

![WR](plays_WR.png)

![DB](plays_DB.png)

## What this can't show

- **If states are real.** Plays with no states also give stays, types and partly the same types twice.
- **Which fit is better.** They differ in two things at once, the rule and the inputs.
- **If it holds for more players, or other numbers of types or dial settings.** 80 players, one setting.
- **Values of a number without a range.** The differences are from one sample of players.

## Checks

{{checks}} checks with separate code, all right (`checks.csv`): every frame is in exactly one stay, no test player, none of the 60 plays, every number of every type counted again, and 4 fits made again the same. The model doesn't read the first and last 2 frames of a play.
