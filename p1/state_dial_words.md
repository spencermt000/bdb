# Type lengths, step 1: dial against motion rule on made-up plays

The same made-up plays as E0, where the answer is known: 1,000 per kind, 800 fitted and 200 new. Everything here is a trial type. No winner is named and no rule is picked.

**How to read it:** D = plain frame, C = features. "Values" = a type is where the numbers are. "Rule" = a type is how they change. The dial runs from off to 100x (extra "stay" counts, as a multiple of all frames). In the full tables a cell has one number per kind of play: **states with lengths / coin lengths / no states**. Two numbers = no truth to compare with for "no states".

## Plain answer

- **No setting finds the whole stay without gluing stays together.** True stays last 14.3 frames on average, 10.2 of them settled.
- **Dial on values: stays get close to the settled part, and not beyond.** With D from 9.3 to 10.7 frames (16 types) and from 6.9 to 10.1 (64 types). It mostly takes away extra cuts: with 16 types, 35% of the found borders are true with the dial off, 48% at 100x. It loses a few true borders (99 to 91%).
- **Motion rule without the dial: worse.** It cuts more, up to 44 stays per play where there are no states.
- **Motion rule with the dial: reaches the whole length with D, for the wrong reason.** At 10x the average is 13.6 frames. But states that really last 5 to 8 frames come out at 12 to 15, 10% of the time is in stays that swallow two or more true ones, and only 71% of the true borders are still found.
- **Nothing clearly makes frames near borders better.** With D and 16 types the floor is 63%. The dial on values leaves it there, the motion rule lowers it. The best change anywhere is 5 points (C, 16 types, motion rule, 0.1x).
- **The guard holds, but no fix clearly improves it.** Two halves agree more with states than without, in every setting. Most settings differ by less than the splits do among themselves.

**What the motion rule does show:** with D and the dial at 1x or more, plays with no states become 2 to 3 long stays, and plays with states keep 5 to 9 (coin lengths 4 to 7). With values the two stay much closer. That may say more about "are there states at all" than any length does. It doesn't show with C.

## The short table

States with lengths, unless it says otherwise.

{{short}}

- **Miss** = the middle difference from the true length, in frames. An average can be right while single stays are wrong: with D the miss against the whole stay is 5 to 6 frames at every setting with 16 types.
- **More types look better near borders** (84% with 64, D), because small types can be given to the true state they fit best. Only compare inside the same number of types.

![Lengths](lengths.png)

![Halves](halves.png)

## Each true state

Found length per true state, D, 16 types, states with lengths, in frames.

{{each}}

With values, short states stay short and long ones long. With the motion rule and a strong dial they all move toward the same length. Then the dial sets the length, not the movement.

## Which types would be kept?

Types left, and the time in them. A useful rule keeps more with states than without.

{{keepD64}}

{{keepC64}}

{{keepD16}}

{{keepC16}}

| Rule | With 64 types |
|:--|:--|
| **1% of the time** | Wrong way around with values: more types stay with no states. With the motion rule mixed |
| **10 plays** | Drops almost nothing with values. With D, the motion rule and the dial on it keeps more with states |
| **Keeps its frames with noise** | No help with values. With the motion rule it does separate, most clearly with the dial off |
| **Found in the other half** | Separates in every setting |
| **Found in the other half, strict** | Separates most clearly: 17 to 35 types with states against 1 to 4 without, with values. But it also drops 39 to 72% of the time in plays that do have states |

- With only 16 types the 1% and 10-play rules drop next to nothing with values.
- The strict rule was added by Claude to the four candidates. All limits are starting choices.
- With 8 true states and 64 types, several types share one state. So "types left" can't be read as "states found".

## All rows

{{D16}}

{{D64}}

{{C16}}

{{C64}}

## The pictures

![States with lengths](plays_lengths.png)
![Coin lengths](plays_coin.png)
![No states](plays_none.png)

## This can't show

- **Which target is right for real players.** If the change into a movement belongs to it, the whole stay counts. If not, the settled part. That is a choice, not a result.
- **That real movement is like one of these kinds.** The made-up states hold one speed and one turn. A motion rule is made for movement that keeps changing in its own way, and none of the made-up states does that. So this test is hard on the motion rule.
- **A longer look back.** The rule uses 1 frame, MoSeq usually 3. A small trial with 3 was no better.
- **Labels and closeness,** and a model that grows its own number of types. Neither is possible here with `ssm`.
- **How sure the differences are.** One set of made-up plays, 5 starts, 5 splits. Small differences between neighboring settings mean little.

## Checks

{{checks}} checks with separate code, all right. With the dial off, values give exactly the fits of E0.
