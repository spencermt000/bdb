so we currently have 4 layers, each with their own type vocabulary. meaning we can make a sequence for each layer right?

why don't we do that, and use the other layers to predict the next type and when? we should try that experiment

like we try to predict layer A (speed, for example) using any combination of layer B, layer C, and Layer D.

Yes, and it's the first phase 2 experiment that uses time as time rather than as a column. Here's how I'd set it up. Call it P1, predicting across layers.

**Question.** Does what the other layers have done so far say what layer A does next, and when, beyond what layer A's own past says?

**Unit.** A moment: every frame where layer A's current piece is still running (so its type isn't known yet, no hindsight). Past-only everywhere: finished pieces of all four layers up to now, the current piece of each layer so far (frames in, exact numbers so far), direction so far, time since snap.

**Two targets per layer A**

- _What:_ the type of A's current piece when it finishes, and the type of the one after it. Scored as guessed right, uncertainty gone, and the gap to the right type, so a near miss counts.
- _When:_ frames until A's next cut. Scored as the error in frames, and as right within 2 frames.

**Inputs, nested so the gain is readable**

1. Clock only: time since snap, position, side (the floor).
2. A's own past: its last 2 finished types and the current piece so far.
3. Each other layer alone, added to 2.
4. All three others, added to 2.
5. All three others without A's own past (how far the others get alone).

Run it for all four choices of A, so you get a 4 by 4 table: which layer leads which. Same players held out, 5 folds.

**Luck.** Slid layers again: the others' past moved by a quarter of the play. Whatever beats the slid version is a real link in time, not shared clock.

**What it would tell you**

- If speed's past predicts angle's next type but not the reverse, speed leads angle. Together_4 hinted at this (layer 4 changes at speed cuts), but only at the same moment, never ahead.
- "When" is the new one. Nothing so far has asked whether a cut in one layer announces a cut in another a few frames later. That's also what D13's agreed boundaries assume.
- It's the forecast-shift idea from your research note in a cheap form: where the others suddenly predict A well, something is starting.

**Two things to watch**

- Layer 4's cuts are every 4 frames, so "when" is trivial for it. For A = layer 4, predict only _what_; for A = others, layer 4 as an input is fine.
- Speed's next type is half known from its own past, because its pieces alternate rising and falling. The own-past baseline handles that, which is why 2 has to be in there.

**Where it goes.** It uses the frames table as is, so it can run now. It doesn't depend on C8 or D13, and D13 would read better after it. If you want it next, say so and I'll write the paste with the direction choice folded in.

that's nice. another angle we can try is an attention-based method (maybe with multiple heads) so we can have a different way of looking at it. not only are we trying to predict what type occurs next, but how soon the change happens.

and a completely separate angle we can try is a bayesian-based model too. with that, we can see uncertainty and account for sample sizes

Both fit, and they answer different things than P1. The way to make them worth running is to keep P1's plain model as the baseline every one of them has to beat on the same held-out players. Otherwise a fancier model that scores the same tells you nothing.

### P2. Attention over the last few seconds

_In:_ the past-only row for the last 30 frames (3 s), one token per frame, the four blocks plus direction kept as separate parts of the token so heads can look at one layer at a time.  
_Out, two heads:_ the next type in layer A (over that layer's types, scored with the gaps too), and frames until A's next cut as a per-frame hazard, which gives "how soon" as a curve, not one number.  
_Run:_ one model per layer A, and one shared model with A as an input, so you see if sharing helps. Small: 2 to 4 layers, 4 heads, CPU is fine at 1.3 million frames.  
_What it adds over P1:_ it can look back further than two pieces, and it can weigh frames unevenly. The attention weights show _which frames and which layers_ it looked at before a cut.  
_Watch:_ your research note already flagged that attention weights aren't reliable credit, because neighboring frames are almost identical after smoothing. Read them as "where it looked", confirm with leave-one-layer-out scores. Also, your phase 1 spec kept attention out on purpose. Phase 2 is a different question, but that's your rule to lift.

### P3. Bayesian, three places where it pays

1. **Transition and next-type tables with priors** (D11, P1). Dirichlet counts: every "after type A comes type B" gets a posterior and a credible range, and rare contexts shrink toward the overall rate instead of looking certain from 4 pieces. That's the sample-size problem in B5 and D11 solved directly.
2. **Hierarchical player model** (C8, D12, E16). A player's within-type number as his own effect inside his position, partially pooled. A player with 8 pieces gets pulled toward the group, one with 300 keeps his value. This is the one that matters for the competition, because every per-player metric has small and uneven counts, and it replaces the game-halves stability test with a posterior spread per player.
3. **Time to next cut as a hazard with priors** (P1's "when"). Gives a distribution over when, so "how soon" comes with uncertainty attached.  
    _Watch:_ the heavy Bayesian sequence models in your notes (sticky HDP-HMM and friends) are slow and answer a different question. These three are cheap: conjugate counts, a hierarchical normal, a discrete-time hazard. They need pymc or numpyro installed, which is a Claude Code question.

### How they relate

- P1 is the floor. P2 asks whether looking back further and unevenly helps. P3 asks how sure we are, and fixes the small-count problem that every per-player result has.
- P2 and P3 don't depend on each other, and both can run on the frames table as it is.

**Your calls:** P1 first as the baseline, or all three in one go. Whether to lift the no-attention rule for phase 2. And whether the hierarchical player model (P3.2) should also become the way C8 and E16 report their per-player numbers, since that would change those two before they run.

I'm reading "these two" as P2 (attention) and P3 (Bayesian) from the end of the transcript, with P1 as the plain baseline. The "Phase 2 - MAIN" file came through empty, so if you meant something in it, re-attach it. Nothing below is a decision. It's the set of angles I'd want on the table before a spec.

One fact first. The phase 1 rule was "attention only if M3 beats M1." M3 was never fitted, because the splitting design replaced the model ladder. So the condition can't be met or failed. Lifting the rule is a fresh call, not a broken promise.

P2, attention
Tokens per piece, not per frame. The transcript's version uses one token per frame for 30 frames. Your research note already said neighbouring frames are near-identical after smoothing, so attention weights would smear. Alternative: one token per finished piece, all four layers interleaved by end time, each token carrying layer id, type, length, direction, and time since it ended, plus one "current piece so far" token per layer. That's about 10 to 30 tokens a play instead of 30 near-copies, heads can attend to a layer directly, and a weight on a token means something because tokens are distinct events. It also looks back over the whole play for free.
Three heads, not two. Next type in A, frames until A's next cut as a per-frame hazard, and a new one: which layer cuts next, over path, speed and angle. That third head asks the lead/lag question directly instead of reading it off a 4 by 4 table.
Credit by removal, not by weights. For each prediction, re-run with one layer's tokens masked and report the loss. Keep the attention maps as pictures only. The slid-layer null stays as the luck floor.
A capacity-matched comparison. Alongside P1, give a plain model the same 30 frames flattened. If attention beats P1 but ties that model, the gain is longer memory, not attention. That separates two stories that would otherwise look the same.
Shared model with a layer-A input, and per-layer models. As in the transcript. Add a player embedding as a switch: if it helps on held-out games of seen players, the sequence carries the player in a way C8's per-piece test couldn't see. If it doesn't, that's the fourth independent "no" on player signal.
Watch: censoring at the play's end for the hazard head, the 48% of frames with a cut-off piece, layer 4's trivial "when", and that speed's own alternation gives half its next type away.
P3, Bayesian
Dirichlet transition tables need no library. Hierarchical: a global prior, position-level tables under it, player under position. D11's pairs would become "posterior probability the ratio is above 1," and rare contexts stop looking certain from four pieces. The shuffles stay as the luck floor; the posterior adds the uncertainty on each pair.
Hierarchical player model. Honest expectation given C8: most players collapse onto their position mean, and the posteriors overlap. Where it pays is the idea from the end of the last thread, absolute units with the normalization undone, pooled properly. For the competition, the output is "probability he's above his position's usual," not a point rank. It also replaces the game-halves test with a posterior predictive check on held-out games.
Hazard with priors. Discrete-time, per-frame cut probability, with position and current-type baselines and player and play effects. Cheap version: Beta-Binomial per time bin, no sampler. Full version needs pymc or numpyro.
A fourth angle, Bayesian online changepoint. Run forward over layer A's features, it gives P(a cut is happening now) as a stream, which is "how soon" from the opposite direction. Caution: phase 1 cuts are frozen, so this would be a signal beside them, not a re-cut.
Compute: items 1 and the cheap hazard are conjugate counts. The player model and full hazard are the only parts that need a sampler, and installing one is a Claude Code question.
Open for you
Lift the no-attention rule for phase 2, yes or no.
P2 tokens: per frame as written, per piece, or both as a comparison.
Whether the hierarchical player model also becomes how C8, D12 and E16 report per-player numbers.
Order: P1 alone first as the floor, or P1 with P3's cheap parts, or all of it in one paste.
Whether the player embedding switch in P2 is worth its cost, given three "no" results already.