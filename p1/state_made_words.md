# State models with durations, E0: made-up plays

Three kinds of made-up plays, 1,000 each, where the answer is known. The models were fitted on 800 and tested on the 200 others. Everything here is a trial. Nothing is picked.

**How to read the tables:** every cell has one number per kind of play: **states with lengths / states with coin lengths / no states**. Where there are only two numbers, "no states" has no truth to compare with. D = plain frame, C = features, AB = labels and closeness.

## Plain answer

- **Are the states found? Partly.** With 8 states, the plain frame (D) puts 74 to 77% of frames in the right state, C 66 to 71%, AB 64%. In the middle of a stay D is right 91 to 93% of the time. Within 0.3 s of a true border it is 43 to 48%.
- **Are the borders found? Most are, but with many extra ones.** D finds 82 to 93% of the true borders (luck: 43 to 54%). Only about half of the borders it gives are true.
- **Are the lengths found? (Corrected 2027-01-01.) About right for the settled part with D and C, too short with AB.** A stay of 16 frames is found as 9, but only 10 of its frames are settled. In the other 6 the speed is still on its way. The first version of this report only compared with the 16 and called it too short.
- **Are coin lengths wrongly called real? Sometimes.** 22 to 41% of the time is in states that look like they have a length, where none has one.
- **What if there are no states? The models still use every state they are given, and those look real on most rows.** They hold up to noise nearly as well as true states, one follows another about as clearly, and 52 to 84% of the time is in states that look like they have a length.
- **The duration model adds almost nothing, even when the lengths are real.** With D it fits new plays 0.03 better per frame. With no states at all it gains 0.01 to 0.03.
- **The number of states can't be read from the fit.** There are 8 true states, and the fit keeps getting better up to 64.

**What does tell states from no states:** the other half, most clearly with D and 16 states. Two halves of the plays give nearly the same states when there are some (0.89 to 0.92), and not when there are none (0.41 to 0.44). With AB the difference is small (0.63 to 0.70 against 0.57 to 0.58). With D and 16 states, other starts (0.91 to 0.95 against 0.52) and every 4th frame (0.85 to 0.93 against 0.37) show the same.

**About the package:** it runs, gives the same fit twice, and reads plays as its own rules say. The misses come from what the models look for, not from a fault that was found.

## Next to the truth

{{truth8}}

{{truth16}}

With 16 states more of each true state is covered, but true states are cut into pieces: almost every border is found, and more of the given ones are false.

### Where it goes wrong

{{near}}

At a border the speed is still moving to its new level, and the smoothing and the 0.4 s window blur it further. In the made-up truth that stretch belongs to the new stay. **(Corrected 2027-01-01)** That explains the lengths, but with 8 states not the misses near borders: frames that are already settled are right about as rarely as frames that are still changing. With D and 16 states it does matter.

{{nearsettled}}

### Is the search stuck?

The same fits, started from the true states. A higher fit than the usual starts means the usual starts missed something.

{{fromtruth}}

- In 11 of 12 cases the usual starts already fit better. Started from the truth, the models move away from it.
- So this is mostly not a stuck search. The models like other states better than the true ones.
- The exception is C, plain, coin lengths: from the truth it fits 0.09 better per frame. It still ends up only 0.50 like the truth.

## Lengths

![Spread of the stays](own_length.png)

One dot = one found state, 8 states per model. At 1 its stays are as spread out as a coin's. Lower = more alike in length. The true states with lengths are at 0.24 to 0.37.

{{own8}}

{{own16}}

- **Smooth movement alone gives "lengths".** The plays with no states are at 0.72 to 0.88 with 8 states. Real data has to be clearly lower than that before a length means anything.
- **The overlap row doesn't remove this.** With every 4th frame the spread for no states stays under 1 (0.76 to 0.89). Far fewer states count as having a length there, but there are also far fewer stays to tell it from.

**Found lengths next to both targets** (added 2027-01-01). Every true stay that isn't cut off, in frames. Found = the found stay at the middle of the settled part.

{{settled}}

Average length and spread per state, in frames, for the states with lengths. True length = the whole stay. "In the model" is the length curve the duration model fitted.

{{lengths}}

## Does the duration model fit new plays better?

Duration model minus plain model, per frame, with the range from redrawing plays.

{{new}}

- Only D is steady. There the gain is small, and nearly the same with and without states.
- With C and AB the sign goes both ways. The two models ended in different states, and that matters more than the lengths.
- AB has 28 closeness numbers per frame. They weigh far more than any length, so the plain and the duration model give almost the same stays with 8 states.

## How many states?

![Fit by number of states](how_many.png)

Plain model, fit on new plays per frame (higher is better). Only compare inside a row.

{{sizes}}

The gain does get smaller after 8 states with D when there are 8, but the curve never flattens.

## The rest of the scorecard

{{steady8}}

{{steady16}}

- "Rebuild" is % of the squared error of always guessing the average that is gone. D already has speed change and turn in it, so it has an advantage there.
- The phase 1 sliding types on the same made-up plays:

{{phase1}}

## The pictures

![States with lengths](plays_lengths.png)
![States, coin lengths](plays_coin.png)
![No states](plays_none.png)

## What this means for reading E1

These are not decisions, only what E0 shows about the rows:

- **Weak rows:** holds up, what follows what, and stays. They look nearly as good without states.
- **"A length of its own" and "new plays"** have to be read next to the "no states" numbers here, not next to a coin or next to 0.
- **Strongest row:** other half. With D also other start and the same states on every 4th frame.

## This can't show

- That real movement is like any of the three kinds.
- What 32 or 64 states with durations look like. Only the plain model was run there.
- Anything about a model that sets its own number of states. The package has none.
- How sure the scorecard numbers are. Only the "new plays" table has ranges.

## Checks and details

- {{checks}} checks with separate code, all right.
- "No states" has the real spread of speed and turn, but not the real start: real players speed up from standing, so their speed change leans to plus. Here it is even.

{{spread}}
