# All four layers together (2026-12-23)

Layer 4 v1.0 next to the path (181 types), speed (156) and angle (48) layers, on the same frames. Explore only: nothing was picked or changed.
All 17,136 game plays and 5,307 combine reps without LB. Games and combine apart, positions equal, every player the same. Ranges (95%) come from redrawing players.

## Plain answer
- **Layer 4 is partly the same as speed and angle, and has little to do with path.** Knowing all three types at a moment takes away 41% (games) and 45% (combine) of the uncertainty about the layer 4 type. Speed alone 24 and 28%, angle alone 21 and 21%, path alone 4 and 8%.
- **Part of the rest is only timing.** Also knowing how far into each piece he is brings it to 58 and 64%. A long piece holds several different moments.
- **About half of layer 4's numbers is still open inside the other layers' types** (49 and 46%), mostly how much the speed goes up and down within the 0.4 s. What the others know best is the net speed change.
- **Layer 4 types change more often where the others cut,** most at speed cuts, then angle cuts. Path cuts hardly matter.
- **Slow, turn, go does show up in fast turns, but mostly inside the turn itself.** All three beats are there in 88% of them. But with the turn kept and the play's other pieces in random order it is already 73 and 76%, because the types used in turns often slow down or speed up themselves. The order adds 15 and 13 points.
- **The four types together are far too many to be a vocabulary:** 90,281 combinations in games, and 3,707 of them hold half of the frames.

## The viewer
`viewer.html`: the same 54 plays with layer 4 as a fourth strip (type, direction group, arrow), and his piece on top of the usual one. For any other development play:

    .venv/bin/python -m p1.together4_view 58005 1024 rep:12

Checked in a real browser on all 3,633 frames: no problems. The pieces are the saved v1.0 ones, and the other three layers are the same as in the old viewer, which is unchanged.

## 1. Overlap
One moment = the middle of a layer 4 piece. **Uncertainty gone:** 0% = knowing nothing more than how common each type is, 100% = always sure. Always for players the guess wasn't learned from. Main rows: moments where no path, speed or angle piece is cut off by the end (56% of moments in games, 52% in the combine).

![](overlap.png)

**How much of the layer 4 type is known**

{known}

**The other way around: how much layer 4 says about the other types**

{back}

**The 6 features: how much of their spread is left when the types are known (%)**

{left}

- 100 = the types say nothing about it. Shuffled inside the play it is 94 (games) and 87 (combine) for all three.
- Layer 4's own 18 types leave 20 and 16%, so they also don't keep everything.

## 2. Cuts
How often the layer 4 type changes at a border with a cut of another layer, against that player's other borders.

{cuts}

- **"Beyond moved cuts" is the number to use.** The same cuts moved to random places also score above 0, mostly in the combine, because drills with many cuts have many changes everywhere.
- Speed and angle cuts stand out at the cut itself. Path cuts in games are a bit higher 2 borders before the cut (+5.5), which fits that path cuts come late.
- Layer 4 types change a lot anyway: at 69 to 73% of the borders without that cut in games, and 64 to 69% in the combine.

![](cuts.png)

## 3. Slow, turn, go
{turns} finished fast turns (30° or more, over 101 deg/s, without start and slow pieces).
Slowing types = 9, 11, 12, 14, 16, 18 (middle net speed change of -0.4 yd/s or less). Speeding up = 1, 2, 3, 5, 10, 15, 17 (+0.4 or more). Turning = 10, 13, 15, 16, 17, 18 (middle net turn of 22° or more).

**Types that come more often than in random order, points**

{types}

![](fast_turns.png)

**The three beats**

{beats}

- The first random order mixes all of a play's types, so it also takes away the turn. The second one keeps the turn and is the fair one.
- **The other way around:** where the strings show all three beats in order, a fast turn is there {there}. For any turning type it is {any}. So the beats point to fast turns, but not perfectly.
- This was tested where the angle layer already found a turn. It doesn't show that layer 4 finds turns by itself as well as the angle layer.

## 4. The four types together
{combos}

- Counted over frames, not positions equal. The number of combinations grows with more plays.

## 5. What only layer 4 sees, and what it misses
8 random pairs of moments each, always two different players.

**Same layer 4 type, very different types in the other three.** Layer 4 misses what comes before and after: whether these 0.4 s are part of a long bend, a hook or a straight run.

![](pairs_same_layer4.png)

**Same path, speed and angle type, very different layer 4 type.** The others miss where in the piece he is: speeding up hard at the start of a run and holding top speed at the end of it have the same three types.

![](pairs_other_way.png)

## What is shaky
- **The layers share the same smoothed positions,** so some overlap comes from that alone.
- **Layer 4's borders are fixed,** so a cut can fall in the middle of a piece. That makes the link with cuts look weaker than it is.
- **Fast turns are picked by how fast he turns,** and layer 4's types are partly made from turning. A turning type in 99% of them is close to automatic.
- **All three types together use a tree model,** one layer alone uses simple counts. Rare combinations are hard to learn, so 41 and 45% may be a bit low.
- **The path share is small partly because path pieces are long.** A type that lasts 3 s can't say much about one 0.4 s piece.
- 8 pairs are examples, not proof.

## Checks
- The path, speed and angle types equal the saved ones on all 22,443 plays and reps.
- Shuffling the types inside a position brings the overlap to 0 or below, as it should.
- A second calculation from the saved files gives the same numbers for cuts and beats. For the overlap it is 0.3 to 2.4 points higher, because it also scores the players it learned from (`tables/second_calculation.csv`).

## Choices not in the request
{choices}

All numbers are in `tables/`.
