# Type lengths, step 1b: a fair test for the motion rule

Made-up plays, where the answer is known. New: 1,000 plays whose movements are steady changes, and 1,000 fresh plays with no states. The three old kinds use the saved fits of step 1, scored again with every change as a stay of its own. Everything is a trial type. No winner is named.

**How to read it:** D = plain frame, C = features. "Values" = a type is where the numbers are. "Rule" = a type is how they change. The dial runs from off to 100x. **Luck** = the same windows or as many borders at random places. A score only counts for what it is above luck.

## Plain answer

- **Does the motion rule do better on steady changes than plain values? Yes with a light dial, no with a strong one.** With D and the dial at 0.1x:
  - Its types match the true movements better: 0.43 against 0.33 (16 types), 0.48 against 0.16 (64 types). 1 = the same, 0 = chance.
  - Stays swallow less: 7% of the time is in stays that hold two or more true ones, against 13% (16 types).
  - Most of the gain is in bends. Values glue bends together: a 12-frame bend that tightens comes out at 16 to 20 frames, the rule gives 10.
- **For speeding up and slowing down, values do as well.** Speed change is already one of the inputs, so a steady change is also a steady value.
- **With a strong dial and D the motion rule fails here too.** At 10x, 57% of the time is in stays that swallow two or more movements, with values 18%. With C it holds up much better (13 against 10%).
- **Two halves don't agree more with the rule.** 0.58 against 0.60 with D, 0.1x and 16 types.
- **Do no-states plays still become 2 to 3 long stays? Yes, also fresh ones.** With D, the rule and the dial at 1x: 3.1 stays per play, at 100x 1.9. At 0.1x they don't: 8.1.
- **But a strong dial also shrinks plays with real movements.** Steady-change plays really have {{truestays}} stays. They come out at 5.9 with the dial at 1x, 4.4 at 10x and 3.3 at 100x. So few stays alone doesn't prove there are no states. 1x shows the difference best (5.9 against 3.1).

## Changes as stays of their own

- **In the old plays changes are found, by values and by the rule.** With D and 16 types values find 76 to 94% (luck 44 to 49%). A change of 4.8 frames comes out at 4 to 6.
- **The same kind of change often gets the same type.** Old plays, D, 16 types, values: 52 to 71% of pairs of the same kind, 13 to 22% for another kind in the same direction, 0 to 2% for the opposite direction. So types keep speeding up and slowing down apart, but not always how much.
- **With a strong dial the motion rule loses the changes:** 53% found at 10x, 45% at 100x (D, 16 types), and they come out at 10 to 14 frames.
- **More types split a kind up.** With 64 types the same kind gets the same type less often. That isn't a mistake by itself.

![Changes, plain frame](changes_D.png)
![Changes, features](changes_C.png)

### Steady changes

"Changes" = speeding up, slowing down, bends that tighten or open. "Rest" = steady straight and steady bend. There is no separate change between two movements here.

{{steady}}

### States with lengths (old plays)

"Changes" = speed on its way to the next level. "Rest" = the settled part, now the target.

{{lengths}}

### States with coin lengths (old plays)

{{coin}}

## Each movement

Steady changes, 16 types: % found as a stay of its own, and the found length in frames.

{{each}}

![Four plays](plays_steady.png)

## Stays per play

Stays per play, and the middle length of a stay in frames.

{{stays}}

## Keeping: found in the other half

Types found again in both halves of at least that many of the 5 splits, and the time in them. Cells: **steady changes / states with lengths / no states**. No cut-off is set.

{{keep64}}

{{keep16}}

- **With values, "found again" separates:** 64 types, D, in 3 or more splits: 44 to 55 types with steady changes, 13 to 23 without states.
- **With the motion rule and D it doesn't:** 17 to 24 against 6 to 23. From 0.1x on the two are about the same. With C it still separates (22 to 37 against 4 to 10).
- **Strict does separate with the motion rule and D when there are 16 types:** 3 to 8 types with steady changes against 1 to 2 without states, in 3 or more splits. With 64 types only at 0.1x (8 against 2).
- **Strict keeps few types.** In all 5 splits, at most 3 types with steady changes.
- **The share matters a lot.** With values, D and 64 types, going from "at least 1 split" to "all 5" takes steady changes from 54 to 63 types down to 17 to 33.

## How long would the splits take?

One split = two fits of 50 rounds with 64 types. **Real size** = {{frames}} frames in a half, as many as half of the WR and DB plays have. Made-up plays were repeated to get there, only for timing. No real play was fitted.

{{times}}

Added up (dial setting: one):

{{sums}}

- Made-up size: 10 fits side by side. Real size: 5, because of memory.
- At real size one split was run in full. The other fits are worked out from their first rounds.
- This machine only, and it was doing other things too. Expect these to be off by a third or so.
- Every extra dial setting costs the same again. Fitting the types themselves (the starts) comes on top.

**Not picked:** how many splits, and in what share of them a type has to be found.

## This can't show

- **That real movement is made of steady changes.** Only that the motion rule works with a light dial when it is.
- **Which dial is right for real plays.** What is best here depends on lengths and noise that were made up.
- **Bends with sudden starts.** Turn jumps from one movement to the next here, and smoothing flattens the sharpest turns.
- **How sure small differences are.** One set of plays, 5 starts, 5 splits.

## Checks

{{checks}} checks with separate code, all right. The old cells scored again give step 1's own numbers.
