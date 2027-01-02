---
type: experiment
status: planned, nothing run
code: "CLAUDE_state_models.md, out/reports/state/0_made_up/"
as_of: 2027-01-02
---

# Phase 2 - Type lengths

**Question:** State models cut a play into stays, but E0 showed they get the lengths wrong. What can we do about that, and which fix works best?

**Where it is now:** Three fixes are listed. Two of them, the dial and the motion rule, get tested against each other. Nothing has been run.

## The problem (from E0, made-up plays)

- **Stays come out too short.** A made-up stay of 16 frames was found as about 9.
  - **(corrected by Claude, 2027-01-01)** Mostly caused by how the plays were made. In a 16-frame stay speed is still changing for about 6 frames, and only 10 are settled. With the plain frame and the features the found length is close to the settled part (all stays: 14 whole, 10 settled, 8 to 10 found). Labels and closeness are still too short (6 found for 10 settled).
- **Borders are blurry.** Away from a border the model is right 91 to 93% of the time. Within 0.3 s of one it is right 43 to 48%.
- **The model invents lengths.** On made-up plays with no states at all, 52 to 84% of the time was in states that seemed to have their own length.
- **The duration model barely helped,** even when the lengths were real.

So a length that comes out of the model is not evidence of anything by itself.

## What other people do

- **MoSeq** (mouse behavior from tracking) doesn't discover the length. It has a dial, kappa, for how reluctant the model is to switch. The user picks a target length and turns the dial until the middle stay matches it. The target comes from an outside check of where movement changes. [Keypoint-MoSeq guide](https://keypoint-moseq.readthedocs.io/en/latest/FAQs.html)
- **Plain state models switch too fast.** That is why the sticky model was made. [Fox et al.](https://ics.uci.edu/~sudderth/papers/aoas11hdphmm.pdf)
- **Duration models** were made because the sticky fix was still crude. [Johnson and Willsky](https://ar5iv.labs.arxiv.org/html/1203.1365)
- MoSeq uses a dial and motion rules together, so the two are not either-or.

## The three fixes

| | Fix | How it works | Catch |
|:--|:--|:--|:--|
| **1** | Dial | Make the model reluctant to switch, and turn the dial until stays reach a target length | It makes long stays out of anything, also out of plays with no states. The length is chosen, not found |
| **2** | Motion rule | A type is "how he is changing", not "where his numbers are". A smoothed change no longer looks like a short in-between stay | Not tried yet. It may fix blur and still get lengths wrong |
| **3** | Outside borders | The model only labels frames. Borders come from a separate change detector | A different family of methods. Two tools have to agree |

## The test: dial against motion rule

Because they can be combined, the test is four fits, not two:

| | No dial | Dial |
|:--|:--|:--|
| **Values** | the E0 model, as the floor | dial only |
| **Motion rule** | motion rule only | both, as MoSeq does |

The dial is not set to one value. It is run at several settings and everything is reported at each.

### Step 1: made-up plays, where the answer is known

The same three kinds as E0: states with lengths, states with coin lengths, no states.

| What | E0 floor | Better means |
|:--|:--|:--|
| Length found for a true 16-frame stay | about 9 | closer to 16 **(corrected by Claude: shown next to both 16 whole and 10 settled, as the user chose)** |
| Right within 0.3 s of a border | 43 to 48% | higher |
| Right away from borders | 91 to 93% | not lower |
| Two halves of the players agree, with states against without | about 0.9 against 0.4 | the gap stays wide |

The last row is the guard. A fix that makes long, steady-looking stays on the "no states" plays too has fixed nothing.

### Step 2: real WR and DB plays

Only the fixes that got through step 1. Lengths are not the evidence here. These are:

- Do two halves of the players give the same types?
- Do borders land where something happens? Near the hard brakes, hard speed-ups and sharp turns found in phase 1 (analysis 2), next to the same borders moved at random.
- Do the stays hold up with added noise?
- How do all of these compare with the "no states" made-up plays?

### Fix 3

Fix 3 is tested after these two, as its own comparison: the best fit from above with its own borders, against the same labels with borders from a change detector.

## Decided (2027-01-02)

- **All three fixes get tested.** The dial and the motion rule are tested against each other.
- **No fixed number of types.** The model makes many, and only the ones that should be kept are kept.
- **The data is not changed for now.** No plays are copied to even out WR and DB or games and combine.

## Decided after step 1 (2027-01-02, added by Claude from the user's answers)

- **A change into a movement is its own type.** The target for a stay is the settled part. Changes get stays of their own.
- **The motion rule gets a fair test first,** on made-up plays whose movements are steady changes. Nothing runs on real plays yet.
- **Keeping rule: found in the other half,** the strict version beside it. "At least some share of the time" is dropped. The halves are split many times. How many splits, and in what share of them a type has to be found, is still open.

## Still open

- **The rule for keeping a type.** Candidates: used for at least some share of the time, seen in at least 10 players, found again in the other half of the players, keeps its frames with noise.
- **What the dial aims at.** The spacing of the phase 1 brakes and turns, or no target and only the sweep.
- **"Many" types:** a large fixed number such as 64, or the version that grows on its own if the package has one.
- **With the data left as it is, games have far more frames than the combine.** The combine will shape the types very little. Is that acceptable for now?
- Whether the package has the dial and the grow-on-its-own version. To be checked before the test.
