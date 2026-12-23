# Phase 1 build log

## 2026-12-21

**Rule:** every other project is read-only. The V3 code (`bdb-27-passing/codebase_v2`) and the raw CSVs are read in
place. Nothing is imported from there; the V3 logic is ported into `p1/units.py`, so no `__pycache__` is written.

### Milestone 1: inventory (done)
- `p1/units.py` ports V3's unit rules and D39 glitch filter, with LB (ILB, MLB) added. The regression check against
  V3's `out/v3/data` matches exactly for the six V3 groups: 161,119 units and 12,197,155 frames, with x, y, s, dis, o,
  dir and I2 identical. LB adds 185 units.
- LB has only 3 players: 57272 and 57362 have games, and 59000 has combine data only. **The user decided** to put all 3
  in development, with no LB test players. LB results are anecdotal.
- Drill reps: 6,310 raw. 27 RB/FB reps were excluded, leaving 6,283 kept. No rep failed the NaN, gap or glitch rules.
  Combine `dis` is about 2.2× smaller than the x/y step, not 1.7× as the spec says, so the dis_step glitch rule is skipped
  for drills.
- `p1/splits.py`: the split is locked as `64f027486a3d0d7c` (seed 20261221). Players are stratified by group and by
  whether they have games. There are 75 test players, and each group except LB has at least 4. Inventory:
  `out/reports/inventory.md`.

### Milestone 2: smoothing pilot (done; awaiting decision)
- `p1/preprocess.py` (§4) and `tests/test_preprocess.py` (§4.8 synthetic checks, 8 passing).
- `p1/pilot_smoothing.py` → `out/reports/pilot_smoothing/`. Applying the §4.3 rule literally picks **S0 in all 5
  folds**, but every option passes by a wide margin:
  - Lag-1 ACF of differences is +0.8 to +0.95 for all three options. The vendor positions are already smooth, so the
    -0.3 noise threshold does not separate the options.
  - The shuttle structure check (turns located from the layout's far points) passes 94.6% of reps for S0, 94.0% for
    S1 and 94.6% for S2.
  - Smoothed speed differs from vendor s by 0.05-0.14 yd/s on average. The difference is largest for DL and OL and at
    low speed.
- **Conflict:** S0 uses vendor `s` and `dir`, but §4.2 says vendor values are cross-checks only and positions are the
  single source. Needs a decision.
- Of the shuttle failures, 9 of 10 are truncated reps: the span between far points is under 6 yd, against 10 yd for a
  full shuttle. Test 1 needs a rule for incomplete reps.
- A design note visible in the plots: during a pivot ds ≈ 0, so dp ≈ L·dψ and each 0.5-yd step holds at most 0.5 rad
  (28.6°). Turn share A1 therefore saturates at 1 during plants, as §4.6 intends.

### Milestone 2, extended pilot (user 2026-12-21)
- Added position-only options R1 (raw x/y, central differences) and R2 (raw x/y, interpolating cubic spline
  derivatives). S0 is kept as a reference only and can't be chosen: it ignores x/y changes, so FS1, FS2 and test 2
  can't test it, and it conflicts with §4.2.
- **Selection rule, fixed before the run:** per fold, on the other 4 folds, keep options within 0.02 of the best
  complete-rep shuttle pass rate and within 0.02 of the best correlation in each of 16 cells (warp 0.8 / 1.2 and
  noise 0.01 / 0.03, × turn per step and Δlog(speed+1) per step, × drills and games, all speeds pooled). Pick the
  lightest of R1, R2, S1, S2. Low-speed (< 2 yd/s) splits are reported only.
- **Complete shuttle rep = far-point span ≥ 6 yd (user decision).** The first cutoff, 9 yd, was wrong: the tracked
  point turns short of the lines, so no development rep reaches 9 yd (max 8.23, median 7.37). 6 yd was chosen from the
  span distribution alone, before any extended-pilot smoothing results were seen. That distribution is the same for
  every option: 9 truncated reps under 5 yd, none between 5 and 6, and 175 from 6 to 8.2 yd.
- **The same 6 yd rule defines a complete shuttle rep for acceptance test 1.** Test 1 must report how many reps it
  excludes (in development, 9 of 184).
- **Result (run 2026-12-21, 4 min, 5,344 drill reps + 3,373 game plays, development only):** the rule picks
  **S1 in folds 1, 2 and 3, and no option in folds 0 and 4.** The rule says to stop here, so no option is chosen.
  - S1 is the only option that comes close everywhere. It fails in folds 0 and 4 on one cell only: drills, noise sd
    0.03, turn per step. There S2 beats it by 0.0224 (fold 0) and 0.0200 (fold 4, just over the 0.02 tolerance).
  - R1 and R2, the raw-position options, break down under noise. Drill turn correlation at sd 0.03: R1 0.78,
    R2 0.56, S1 0.91, S2 0.93. R2, the interpolating spline, is the worst option on every noise cell.
  - S2 fails the tempo test. Drill turn correlation at warp 1.2: S2 0.907, S1 0.974. GCV picks the spline's smoothing
    separately for each trajectory, and the choice changes with tempo, so S2 is not tempo-free.
  - Shuttle, complete reps (175): R1 0.989, R2 0.971, S1 0.989, S2 0.994, S0 0.994. R2 fails the shuttle tolerance in
    every fold.
  - Speed vs vendor s: S1 is closest at every band, 0.03-0.12 yd/s for drills and 0.05-0.10 yd/s for games.
  - Report: out/reports/pilot_smoothing/report.md (the first pilot is in v1/).

### Smoothing decision (user 2026-12-21): S1 for all folds. Post hoc judgment call.
- The pre-set rule picked S1 in folds 1-3 and nothing in folds 0 and 4. **The user chose S1 for all folds after seeing
  the results.** This is a judgment call, not the output of the rule. The tolerance was not changed and nothing was
  rerun.
- S2 is out because its automatic (GCV) smoothing amount changes with tempo. Drill turn correlation at warp 1.2 is
  0.907, against S1's 0.974, so S2 is not tempo-free.
- R1 and R2 are out because raw positions don't hold up under noise.
- **Known limit of S1:** a fixed 5-frame (0.5 s) window may blunt fast plants. This should be watched in test 1's fast
  vs. slow comparison and in boundary uncertainty.
- S1 (Savitzky-Golay, window 5, order 2) is set in config.yaml `preprocess`, and spec §4.3 is updated.

### Feature candidates (spec §5.2) and milestone 2 completion (2026-12-21)
- `p1/features.py` holds all of A-F (F for games only). Windowed features come at 1.5, 3 and 5 yd. That gives 58
  drill columns (46 tempo-free A-D, 12 E) and 68 with F. Every interpreted definition is listed in the module docstring.
- `tests/test_features.py` covers lines, an accelerating line, circles (analytic values), a reversal (braking then
  driving), rotation and mirroring (signed features flip, the rest are unchanged), tempo (A-D unchanged under a 20%
  warp, E changes), and facing (forward, backpedal, sideways). 19 tests pass, preprocessing included.
- `preprocess.prep` now reads config `preprocess` (`prep_params`) and carries orientation `o` (games) to steps.
  Orientation is never a type input.
- `p1/plot_candidates.py`: every candidate on the same 20 known movements as the pilot → out/reports/candidates/figs/.

### Milestone 3: structure check (2026-12-21): PASS
- `p1/structure_check.py` → out/reports/structure_check/. The data are 175 complete development shuttle reps (9
  excluded by the 6 yd rule) from 137 players.
- The rules were fixed before running. Turns come from the layout's far points (±1.5 yd of progress). Mid-run is the
  stretch between turns more than 3 yd from both. A rep shows the structure if the mean |difference| turn 1 vs turn 2
  is smaller than turn vs mid-run. The mirrored variant is primary and the raw variant is reported. Intervals come
  from a player cluster bootstrap.
- **32 of 46 tempo-free (A-D) columns show the structure in at least 90% of reps (mirrored)**, so milestone 3
  passes. All A1-A6 columns, B4, C2, C3, C6, D1 and D3 are at 98-100%.
- 61% of reps turn to opposite sides at the two reversals. That is why signed features like A1, A3 and D1 drop to
  about 0.39-0.41 unmirrored, which supports mirroring whole segments (§5.6).
- Columns that change within a turn (C1, C7, A7, short-window B1 and C4/C5) score near 0. The region-mean test pools
  the brake, pivot and drive phases, while the similarity matrices show those phases lining up between the two turns.
  This is a limit of the test. **Nothing was dropped or ranked; that is FS1-FS6.**

### Milestone 4 decisions, logged before any FS result (user 2026-12-21)
- FS4 compares windows as curves (5 points across the window), not averages. Each window is mirrored so its net turn
  is positive.
- FS4 drill phases: each reversal is split into brake, pivot and drive using distance to the far point only, never
  speed or any candidate. The distances are proposed to the user before FS4.
- Game matching test: before each copied window, a random 0-50% of the play's start is cut off and all features are
  recomputed, so history features (B2, B5, C2) can't identify the play.
- FS5 score: each part is rescaled as (score - chance) / (1 - chance) before averaging.
- The three window lengths of a feature are one candidate. The length is picked in FS4, inside each fold.
- Side is "none" when net turn is under 15° or at least 150° (spec §5.6).
- Run now: FS1-FS3 only, on each fold's training players.
  - FS1: noise sd 0.01 and 0.03, plus S2. Drop only on 0.03 (self-correlation < 0.8 or undefined on > 20% of moving
    steps). Disagreement between drills and games, or between folds, means keep and flag.
  - FS2: warps 0.8 and 1.2, flag below 0.9, drop nothing.
  - FS3: duplicate groups, held-out R² ≥ 0.9, non-linear, split by player, drop nothing.
  - Thresholds stay fixed after results.
- Implementation details, fixed by Claude before running:
  - Perturbed steps are matched to the original at the same clock time (rescaled for warps), by linear interpolation
    within a moving piece. Circular columns are interpolated along the shorter arc.
  - Circular columns (D1, B5, F1): self-correlation is the mean of the Pearson correlations of cos and of sin.
  - Undefined share is the share of the 0.03-noise trajectory's moving steps where the column is NaN.
  - A candidate is dropped only if all its window lengths are dropped.
  - FS2 also reports Lin's CCC (reported only), because Pearson can't see a uniform rescaling such as E_speed / f.
  - FS3 uses pairwise single-predictor binned regression with 50 quantile bins. R² is held out by player: within the 4
    training folds, fit on 3 and score the 4th, rotating. Columns are linked only if both directions reach 0.9, and
    groups are connected components. One-way links are reported. Columns FS1 dropped are excluded. For circular
    targets, R² is the mean over cos and sin.
  - Data: all development drill reps, and the §5.3 game sample (20 players × 30 plays per group). Both are restricted
    to the fold's training players.

### Milestone 4, FS1-FS3 results (run 2026-12-21; development only; thresholds unchanged)
- `p1/fs123.py` → out/reports/fs123/ (report.md, fs1.csv, fs2.csv, fs3_*). The data are 5,344 drill reps and 3,373
  game plays. The run took 3 min for the preps and about 7 min for FS3.
- **FS1 dropped:**
  - Whole candidates: A7, D2, E_jerk, E_turnacc.
  - Single lengths: B1_w1.5, E_alat_sd_w1.5, E_alat_sd_w3, E_acc_sd_w1.5 and F3_w5.
  - F3_w5 is dropped only on undefined share 0.21 against the 0.20 limit; its r is 0.98. That follows from Claude's
    trailing-window F3 definition and is flagged for the user.
- **FS1 kept and flagged:** D1, which fails on drills (0.77) and passes on games (0.87).
- **FS2 flagged:** A7, B1_w1.5, B1_w3, C7, E_alat_sd_w1.5, E_acc_sd_w1.5, E_jerk and E_turnacc. FS2's Pearson can't
  detect tempo rescaling: E_speed scores 1.00, though its CCC is 0.86. FS4's slow vs fast comparison is the real
  tempo test.
- **FS3 groups:** two groups cross candidates, {A1, A3} and {A2, A4, A5, A6_w1.5}. The rest are window lengths of one
  candidate: B3, B4, C3, D3, and F4, F5 in games.
- **FS4 phase proposal** (positions and clock order only; out/reports/fs123/phase_proposal.md): pivot when within
  0.5 yd of the far point along the main axis, brake or drive at 0.5-2.0 yd (before or after the far-point frame),
  and run split into start, middle and finish by clock order. This gives about 3 / 7 / 3 steps per reversal, with
  every phase non-empty in every rep. **Awaiting user approval.**

### F3 build fix and FS1-FS3 rerun for F3 (2026-12-21)
- **Build fix:** F3 (body turning before the path) used a trailing window, which left the first W yd of every piece
  undefined. Spec §5.2 says windowed candidates use a centred window, so F3 now uses one:
  (o_hi - o_lo) - (psi_hi - psi_lo). A test was added (20 tests pass).
- Rerun on games only (out/reports/fs123/f3_rerun/, f3_summary.md). Every non-F3 game value is identical to the
  first run.
  - FS1 keeps all three F3 lengths: r at noise 0.03 is at least 0.962, undefined at most 2.2%.
  - FS2: r is at least 0.987, so nothing is flagged.
  - FS3: F3 is in no duplicate group and has no one-way links.
- User decisions: accept the FS1 drops (A7, D2, E_jerk, E_turnacc; B1_w1.5, E_alat_sd_w1.5, E_alat_sd_w3,
  E_acc_sd_w1.5). Keep D1 (flagged) and C7. F3_w5's earlier drop is reversed by the fix.
- FS2: concordance (CCC) is reported next to correlation, report only. A spec note says correlation misses features
  that only scale with tempo.

### FS4 design, logged before running (user 2026-12-21; Claude's implementation details marked "impl")
- **Answer key** (drill layout and clock order only; never speed or a candidate):
  - Shuttle (complete reps, far-point span ≥ 6 yd): d_k is the distance along the rep's main axis to far point k.
    - Pivot: d_k ≤ 0.5.
    - Brake: 0.5 < d_k ≤ 2.0, before far point k's frame.
    - Drive: 0.5 < d_k ≤ 2.0 after it, plus 0.5-2.0 yd along the axis from the start position.
  - 40: drive is 0.5-2.0 yd from the start, and top speed is 30-38 yd. All 676 development 40 reps travel at least
    38.5 yd.
  - Everything else is unlabeled, including the shuttle's middle and finish.
  - impl: a step that meets two labels is unlabeled. "Start" is the first moving position, since combine tracking
    begins after first motion.
- **Bend (3-cone) is left out.** The rule was fixed before looking at features:
  - Centre: the tracked point farthest from the start.
  - Found: that point is at least 5 yd away, the path both reaches it and leaves it by more than 2 yd, and the points
    2 yd of path before and after are at least 0.75 yd apart (a loop, not a plant).
  - Complete rep: far point at least 5 yd away, and the rep ends within 2.5 yd of the start.
  - It found the bend in 97 of 169 complete development reps (57%), under the 90% bar. The loop at cone 3 is often
    narrow: median gap 0.80 yd, 10th percentile 0.49 yd.
- **Windows:**
  - Each contiguous labeled run is one instance. Its window is 2 yd of progress (5 points, centre ± 2 steps) centred
    on the run's middle step. The length is the same for every phase.
  - Each window is compared as a 5-point curve of the feature and mirrored so its net turn (psi end - start) is
    positive, which multiplies signed features by -1 when needed.
  - impl: a window that leaves its moving piece is skipped and counted.
- **kNN:** windows from the fold's training players only, with neighbours always from other players.
  - impl: k = 5, Euclidean distance on the 5 points (circular columns use wrapped differences), majority vote, and
    ties go to the class of the nearest tied neighbour.
  - impl: a window with any NaN in the feature counts as wrong.
- **Scores:**
  - Balanced accuracy over the classes pivot, brake, drive and top speed (chance 0.25).
  - Slow to fast (neighbours from slow reps, scoring fast reps) and fast to slow.
  - Slow and fast are split at the median rep duration within each drill, computed on the fold's training reps.
  - A report-only repeat splits at the median within drill × position group.
- **impl, selection score:** the mean of the three balanced accuracies (all, slow to fast, fast to slow). The spec
  calls slow/fast the real tempo test, so tempo counts toward selection.
  - SE comes from a player cluster bootstrap (1,000 resamples) over the fixed predictions. Differences use a paired
    bootstrap.
- **Window length (per candidate, per fold):** the shortest length whose score is within one paired SE of the best
  length's (spec §5.5 one-SE rule, simplest = shortest).
- **Carry forward (per fold):**
  - Duplicate groups are FS3's drill consensus groups, applied to each candidate's chosen-length column.
  - In each group, the best scorer is carried forward, plus any other within one paired SE.
  - Candidates in no group are carried forward.
  - FS4 drops nothing else.
- **Random floor:** an iid N(0,1) value per step, seeded per rep. Its score is reported, and every candidate is
  marked as above or not above the floor (difference > 1 paired SE). Report only; the floor rule that removes
  features is FS5's.
- **Candidates:** A-E after the FS1 drops. F is excluded because drills have no orientation. Accuracy is reported
  per phase.
- **Route drills (report only, not in the score):**
  - Route name is the drill name with LEFT/RIGHT removed.
  - The break is located from the layout: the step farthest from the line between the rep's first and last
    positions. The window is 2 yd centred there.
  - kNN from other players gives balanced accuracy over routes with at least 20 development reps, per fold.

### Milestone 4, FS4 results (run 2026-12-21; development only; rules unchanged)
- `p1/fs4.py` → out/reports/fs4/. Windows: pivot 350, brake 345, drive 1,202, top 676, from 175 complete shuttle reps and 676 40-yd reps. 3 windows were skipped. Routes: 1,156 windows.
- **Ceiling.** 22 of 50 candidate columns score at least 0.99 balanced accuracy (34 at least 0.95), including A2, A3-A6, B4, C1, C3,
  D3 and E_speed (random floor 0.264, chance 0.25). This answer key is easy: pivot, brake, drive and top speed differ
  grossly in turning and speed, so FS4 barely separates the leading candidates. Differences among the leaders are
  about 0.001-0.01, and the one-SE rule acts on SEs of about 0.001.
- **The tempo split is not a real test here.** No candidate loses accuracy from slow to fast. E_speed, the plain
  tempo feature, scores 0.999 to 1.000 in both directions, because the speed gaps between phases (about 0.5 vs 9 yd/s)
  dwarf the gap between slow and fast players (about 10-20%). The within-position-group split gives the same
  picture. FS4 as designed cannot penalise tempo features.
- **Weaker columns, with the phases they miss:**
  - B3 (sideways deviation) misses brake, with brake recall as low as 0.33.
  - B5 (displacement angle) misses drive (0.30).
  - C2 (speed / max so far) misses top speed (0.70), and C4 (braking load) does too (0.71-0.88).
  - D1 (acceleration direction) misses top speed (0.74).
  - The random floor gets 0.62 drive recall only because drive is the largest class.
- **Carried forward per fold** (best in its FS3 group plus any within one paired SE):
  - Not carried in any fold: A1 (loses to A3), A2 (loses to A4/A6).
  - A5 is carried in 2 folds and A4 in 4.
  - Every other candidate is carried in all 5 folds.
  - Every candidate is above the random floor in all 5 folds.
- **Lengths chosen** (shortest within one SE of the best):
  - 1.5 yd: A3, A4, B3, C6, D3. A5 also gets 1.5 yd in 4 folds.
  - 3 yd: B4, C3, and A6 in 4 folds.
  - 5 yd: B1, C4, E_alat_sd, E_acc_sd.
  - C5 varies by fold.
- **Routes** (report only, 15 routes, chance 0.067): balanced accuracy 0.31-0.61 from a single 2-yd window at the
  break. Path-shape and turning columns do best: B5 0.61, A3_w5 / A4_w5 about 0.55. Speed-pattern columns score
  0.35-0.48.
- Stopped before FS5, as instructed.

### FS4b, a post hoc change (user 2026-12-21), logged before running
- **Why:** FS4 hit a ceiling (22 of 50 columns at least 0.99), and its slow/fast split could not penalise tempo
  features. FS4 stays as a coarse filter. FS4b runs before FS5, and **its length and duplicate picks replace FS4's.**
- **Task:** name the drill from one full rep by kNN, with neighbours from other players.
  - Merged names (same drill): POST_CORNER_ROUTE_LEFT + _RIGHT → POST_CORNER;
    OVER_SHOULDER_ADJUST + OVER_THE_SHOULDER_ADJUST; PASS_PRO-MIRROR_DRILL + PASS_PRO_MIRROR_DRILL;
    SPEED_OUT_LEFT + SPEED_OUT_ROUTE_LEFT; LINE (2023 only) + LINE_DRILL (2024-25).
  - Not merged: SHORT_ZONE_BREAKS (2023-24) and its three 2025 parts (SHORT_ZONE_BREAK_FLAT_WHEEL / _FORWARD /
    _INSIDE). A part is not the same unit as a whole rep, and each part has fewer than 30 reps. END_ZONE_FADE and
    RED_ZONE_FADE co-occur in the same years, so they are different drills.
  - Drills with at least 30 development reps are kept.
  - Each position group is scored separately, and the groups with at least 3 drills are averaged.
  - impl: a drill enters a group's task only if that group has at least 10 development reps of it. A group's
    neighbours come only from its own reps, from other players and the fold's training players.
  - Each feature is sampled at 20 equal points over the first 20 yd of trajectory-level progress (pieces
    concatenated; still spans add 0). A shorter rep uses what exists, and only overlapping points are compared.
  - Each rep is mirrored so its net turn over the sampled span is positive. No break is located.
  - impl: distance = RMS difference over overlapping finite points, with at least 5 points required. Circular
    columns use the chord distance on (cos, sin). k = 5, majority vote, ties to the nearest.
  - impl: balanced accuracy per group, then the mean over eligible groups. Chance = mean over groups of 1/(drills).
- **Tempo:** within each drill (all groups), reps are ranked by average speed (mean S1 frame speed) and split into
  thirds on the fold's training reps.
  - Cross-tempo: neighbours from the slowest third score the fastest third, and the reverse.
  - Same-tempo: neighbours from the same third (other players) score the same queries. Terciles keep the reference
    set sizes equal to within 1 per drill.
  - Loss = same-tempo minus cross-tempo, averaged over both directions, reported by feature.
- **Columns:** every FS1 survivor (A-E) at every surviving window length, including A1 and A2, which FS4 did not
  carry.
  - Lengths and duplicates are re-picked with the one-SE rule, ties going to the higher mean. In practice the length
    is the highest-mean one, and in each FS3 drill consensus group the best is carried plus any other within one
    paired SE.
  - impl: the selection score is the mean of FS4b accuracy and FS4b cross-tempo accuracy.
  - SE comes from a player cluster bootstrap (1,000 resamples), paired for differences.
- **Baselines:** a random N(0,1) value per step, and rep length alone (total progress in yd, as one value).
- **Usability gate:** the test is usable only if the best single column has FS4b accuracy below 0.95 and beats both
  baselines by at least 0.10 (mean over folds). Otherwise report that and stop.

### FS5 rules, set before seeing FS4b (user 2026-12-21)
- The forward/backward score is equal parts FS4b accuracy, FS4b cross-tempo accuracy and game matching. Each part is
  rescaled as (score - chance) / (1 - chance).
- Fold agreement (a small M1) chooses the set size, not individual features.
- Two arms are run: A-D only, and A-E. The report shows what tempo features add to each part of the score. The user
  decides whether that justifies them.
- No final set may have recall below 0.90 on any FS4 phase (pivot, brake, drive, top speed).
- The random control rule (§5.4) still applies.

### FS4b results (run 2026-12-21; development only; rules unchanged)
- `p1/fs4b.py` → out/reports/fs4b/. 5,218 reps; groups DB, DL, EDGE, OL, TE and WR (10-16 drills each). LB has no drill with at least 10 reps, so it is not scored. The first run crashed while writing summary.json (a numpy float could not be serialised); it was rerun unchanged, with identical results.
- **Gate: usable.** The best single column is A4_w5 at 0.864 accuracy, below the 0.95 limit. The best baseline is LEN
  at 0.529; RAND scores 0.069 against a chance level of 0.073. The margin is 0.335, above the 0.10 required.
  - Rep length alone is a strong baseline (0.53, and 0.64 within TE).
  - C7 scores 0.506 and does not beat LEN in any fold, by one paired SE. Every other candidate beats LEN and RAND in
    all 5 folds.
- **Leaders (selection score = mean of acc and cross):**
  - A4_w5 0.758, A5_w5 0.750, D3_w5 0.747, A2 0.738, A4_w3 0.737, E_atot 0.733, E_speed 0.725.
  - The lowest are C7 0.397, C6_w1.5 0.487 and C1 0.527.
- **Tempo loss** (same-tempo minus cross-tempo, at equal neighbour counts):
  - Largest for E_speed at 0.162; E_speed falls from 0.752 same-tempo to 0.591 cross-tempo.
  - Next come E_atot 0.127, E_power 0.124 and D1 0.124.
  - Most A-D columns lose 0.08-0.11. The C speed-ratio columns lose least (C6_w5 0.046, C4_w5 0.070, C5_w5 0.073).
  - Cross-tempo accuracy is lower for every column. Part of this is common to all columns: the same-tempo queries
    get neighbours from a more homogeneous set.
- **Lengths:** the 5-yd window has the highest mean in every fold for every windowed base. These picks replace
  FS4's 1.5/3-yd picks.
  - This is expected: a 20-point summary of 20 yd favours smoother columns. Here a "tie" never decided a pick.
- **Duplicates among the chosen columns:** only A4_w5 and A5_w5 remain duplicates (mutual FS3 R² at least 0.95), and
  A4 is carried in all 5 folds while A5 is carried in none.
  - At 5 yd, A3 and A4 are no longer duplicates of A1 and A2 (R² 0.73-0.80; they were duplicates at 1.5 yd).
  - A6_w5 and A4_w5 reach 0.898 in one fold, just under 0.9.
  - So A1, A2, A3 and A6 are all carried.
- **By group:** TE and WR are hardest (best about 0.81-0.86). D1 is unusually even across groups (0.80-0.88) and is
  the best TE/WR column apart from E_atot.
- Stopped after FS4b, as instructed.

### FS5, post hoc additions (user 2026-12-21, after FS4b), logged before running
- **Why:** FS4b favours long, smooth windows: 5 yd won for every feature in every fold, and 5 yd is the longest
  length tried. Nothing yet tests whether segment boundaries land in the right place. A shuttle pivot covers about
  3.5 yd of progress, and braking about 1.5 yd.
- **Window lengths:** FS4b's 5-yd picks are not carried over. Every FS1-surviving length can enter, at most one per
  candidate. A1-A6 and all of B, C and D stay eligible. A5 enters at 1.5 and 3 yd only, because A5_w5 duplicates
  A4_w5.
- **Boundary part:** complete shuttle reps are segmented with the small M1.
  - For each reversal, take the segment that contains the far point and compute its overlap (intersection over
    union, in progress) with the layout zone within 2 yd of that far point.
  - If one segment contains both far points, both reversals score 0.
  - Chance = the expected overlap with the same number of cuts placed at random.
- **Score:** equal parts drill naming, cross-tempo drill naming, game matching and boundary overlap. Each part is
  rescaled as (s - chance) / (1 - chance), and all four are reported. *This replaces the three-part FS5 score logged
  before FS4b.*
- **Small M1:** K = 8. The cut penalty is calibrated for every feature set to give 3 segments per 10 yd on training
  drills; 2 and 4 per 10 yd are run as a check.
- **Search:** forward and backward, arms A-D and A-E, up to 10 columns, with the random feature included. Selection
  uses each fold's training players, and the chosen set is scored on the held-out fold.
- **Set size:** among sizes within one SE of the best score, take the one with the highest fold agreement; ties go to
  the smaller set. Recall must be at least 0.90 on every FS4 phase. One forward step is timed first; if the projected
  total exceeds 3 hours, stop and propose a cheaper version.

#### FS5 implementation choices (mine, logged before running)
- **Columns:** the FS1 survivors among A-E (all lengths) except A5_w5, plus RAND (iid N(0,1) per step). There is at
  most one length per base in any set.
- **Scaling:** each column is divided by its SD on the fold's training data, separately for each representation
  (drill samples, game windows, steps).
  - Circular columns are represented as (cos, sin), scaled by sqrt(var cos + var sin).
  - The set distance is sqrt(mean over columns of (per-column RMS distance / SD)²). A pair with any column undefined
    (overlap below the minimum) is not a neighbour.
- **Drill naming and cross-tempo:** exactly FS4b's representation and scoring (20 points over the first 20 yd,
  overlap of at least 5 points, k = 5, neighbours from other players within the same group, balanced accuracy per
  group averaged over groups; chance = mean of 1/(drills in group)).
  - Selection: queries and references are both the fold's training reps.
  - Held-out: queries are held-out reps and references are training reps.
  - Tempo thirds use the training reps' speed quantiles within each drill, applied to all reps.
- **Game matching** (spec §5.3, using the 0-50% start cut):
  - Game sample: 20 development players per group, 30 plays each, seed 0.
  - Each play gets 3 windows of 5 yd of progress at random starts (seeded per play), each sampled at 11 equal
    progress points and mirrored to positive net turn.
  - Window 1 gets a copy:
    - Cut c = min(U(0, 0.5) x frames, frames before the window) frames from the play's start.
    - Time warp by 0.8 or 1.2, chosen at random.
    - Add noise of sd 0.03 yd.
    - Recompute preprocessing and features, locate the window by rescaled clock time, sample it at 11 points, and
      mirror it by its own turn.
  - Distractors are the original windows from other plays in the same group, within the pool (training players for
    selection; all development players for held-out queries).
  - Hit probability = probability the original is nearer than all of 1,000 random distractors (hypergeometric, ties
    count against). If fewer than 1,000 distractors exist, every one is used. Chance = 1/1001.
  - Distances need an overlap of at least 5 of the 11 points. Plays shorter than 5 yd, or whose copy window cannot be
    located, are skipped and counted.
- **Boundary:**
  - The layout axis and far points are as in FS4.
  - Zone k = the contiguous run of steps within 2 yd (axis distance) of far point k, around the step nearest in time
    to the far-point frame. Its interval is measured in trajectory progress, with pieces concatenated.
  - Chance = mean overlap over 50 random placements of the rep's number of cuts among its step boundaries.
  - The score is the mean overlap over reversals. The rescaling uses mean chance.
- **Segmenter (small M1, §6.3 step 1):**
  - Exact optimal partition (dynamic programming) of each piece, minimising the sum of each segment's per-column
    linear-trend residual sum of squares (trend in step index, scaled steps, missing values set to 0) plus a penalty
    per segment.
  - Minimum length 2 steps. Piece breaks are forced cuts.
  - The penalty is found by bisection on log penalty so that segments per 10 yd = 3.00 ± 1% on a fixed sample of 1,500
    of the fold's training drill reps (FS4b task drills plus the shuttle).
- **Fold agreement (small M1 types, §6.3 steps 2-3), inside fold f's training players:**
  - Run 4 inner fits, each dropping one of the other 4 folds.
  - Each fit calibrates its own penalty, segments its drill reps (the same sample, restricted to its players) and its
    game sample plays, and describes each segment by its columns at 5 points (0-100%), mirrored, plus log length,
    z-scored.
  - It then fits a Gaussian mixture with K = 8 (diagonal covariance, 2 inits, seeded).
  - Each fit labels every step of fold f's training players' game sample plays. Agreement = mean adjusted Rand index
    over the 6 pairs, at step level, ignoring side.
  - Fold agreement is computed only for the sizes it is needed for (within one SE).
- **Search per fold and arm:**
  - Forward: start empty and add the column with the best training score, up to 10 columns.
  - Backward: start from every base in the arm at its best single-column length (by training score) plus RAND, and
    remove the column whose removal leaves the best score, down to 1 column.
- **Random control (§5.4: anything that does not beat it is out):**
  - Forward: only sizes before RAND would be added are eligible.
  - Backward: only sets after RAND has been removed are eligible, and only up to 10 columns.
- **SE:** a player cluster bootstrap (200 resamples) of the training score for each eligible size. "Within one SE"
  means best score minus score ≤ the SE of the best size.
  - Fold agreement equal to 2 decimals counts as a tie, which goes to the smaller set.
  - The FS4 phase check runs on training players (k = 5, other players, combined distance on FS4's 5-point windows).
    A size failing it is skipped for the next eligible one.
- **Reported:** the forward path's four parts (training and held-out) as columns are added; chosen sets for both arms
  and both directions per fold; lengths picked; A-E minus A-D for each held-out part; boundary and fold agreement of
  the chosen sets at 2 and 4 segments per 10 yd.
- Small-M1 simplifications for FS5 only:
  - No cap on over-represented straight segments.
  - 2 Gaussian-mixture inits instead of 20 restarts.
  - The model is fit on the drill calibration sample plus game sample plays.
  The full M1 (§6.3) keeps the spec's settings.

### FS5 boundary part, a post hoc change (user 2026-12-21, after the fold-0 smoke test; no search results seen)
- **The boundary definition was wrong.** The 2-yd zone around a far point holds several real phases (brake, pivot,
  drive), so good feature sets cut inside it. Random cuts already overlap it heavily.
- **Smoke-test evidence (fold 0, training reps):** as defined, every real feature scored below random cuts (for
  example A4_w5 0.25 vs 0.40), and RAND scored best. The "best run" variant (the run of consecutive segments around the
  far point that overlaps the zone most) has chance 0.82-0.89, and real gaps of only 0.01-0.04.
- **Decision (option 3):** the FS5 score = equal parts drill naming, cross-tempo drill naming and game matching, each
  rescaled for chance. The best-run boundary number is reported for every path set and chosen set but is not used.
  An edge-hit variant (option 4) is not tried, because the 2-yd edges are not true boundaries.
- Everything else is as logged: all window lengths are eligible, A5 at 1.5 and 3 yd only, the set size goes by fold
  agreement within one SE, FS4 recall must be at least 0.90, and the 3-hour limit applies.
- impl: best-run chance = the mean over 50 random placements of the rep's number of cuts. The penalty for the
  reported boundary is calibrated on the fold's training drills (3 segments per 10 yd; 2 and 4 for chosen sets).

### FS6 window-length check (user 2026-12-21), logged before seeing FS5 results
1. **Synthetic paths with exact, known change points.**
   - Movements: straight, bend (radius 2-10 yd), sharp cut (45-135°) and reversal.
   - Combined with braking, holding and driving.
   - Speeds 3-9 yd/s; movement pieces 1.5-8 yd long.
   - Sampled at 10 Hz, with 0.01 and 0.03 yd noise added, then run through the normal preprocessing.
2. **Versions compared:** the final set's chosen window lengths vs all-1.5, all-3 and all-5 yd versions, where FS1
   allows each length. Features without a window are unchanged.
3. **Segmentation:** the small M1, forced to the true number of cuts for every version.
   - Measures: the median distance from each true change point to its nearest cut, and the share found within 1 yd.
   - Random cuts are the floor.
4. **Rule:** among versions whose FS5 score is within one SE of the best, use the one with the highest share found
   within 1 yd at 0.03 noise. Ties go to the shorter windows. If no version beats random cuts by at least 0.10,
   report that and stop.

### User decision (2026-12-21): no predefined movement categories in feature selection or modeling
- Predefined categories (pivot, brake, drive, top speed, bend, cut, reversal) are removed from feature selection and
  modeling. No replacements are added.
- **FS5:** the rule requiring recall of at least 0.90 on FS4 phases is deleted. So is the superseded "phase accuracy"
  score line, which was based on FS4 phases.
- **FS4:** marked as not used for any decision. Its results stay on record only.
- **FS6:** the synthetic-path window-length check (logged earlier today) is deleted.
- **Models:** M0 (hand-written rules) is removed: its row in the model table, §6.2, and its mentions in the test
  notes and milestones. Section numbers are left as they were.
- **Spec examples removed** because they assume what the types will be:
  - The "brake into a sharp turn" template example.
  - The "M3 may learn whole cuts or phases" paragraph.
  - The M4 "sharp cut / bend" blend example.
  - The §7.3 illustrative segment readout.
  - The §7.4 phrase table.
  - The "plants or bends" use-case row.
- FS5 was running when this decision arrived. Its code still applied the recall rule; whether that rule changed any
  chosen set is recorded below.
- FS5 run stopped by the user (2026-12-21) after 2 forward steps of fold 0, A-E. It had chosen no set, and its results are not used.
- `p1/fs5.py` brought into line with the spec (2026-12-21): the FS4 phase-recall rule and the FS4 window loading are removed. A set's size is now the highest fold agreement within one SE (ties to the smaller set). A timing run verified it: setup works and the projected total is 1.1 h. FS5 has not been run.

## 2026-12-21: user instructions before any FS5 run (logged before any code change or run)

### Corrections
- **FS4b chance was 0.088, not 0.073.** The FS4b report computed and printed 0.088 (the mean over groups of
  1/(drills in group): 11, 11, 11, 10, 11 and 16 drills). The summary in this log and in the report misquoted it as
  0.073 (RAND's cross-tempo value). So RAND's 0.069 is *below* chance; the rerun reports why.
- **The FS4b tempo losses logged earlier are INVALID.** The thirds were set within drill only, not within drill x
  position group, and slow and fast neighbour counts were not equal per drill. Do not use them.

### Part 1: fixes (then rerun FS1-FS3 and FS4b, show old vs new, stop)
1. **Tempo test:**
   - Slow/fast thirds by average speed within drill x position group, with cut points from the fold's training reps
     in that cell.
   - In every cell, the slow and fast reference sets are subsampled (seeded) to the same size, min(n_slow, n_fast),
     for both the cross-tempo and same-tempo comparisons.
   - impl: a drill x group cell with fewer than 15 training reps (fewer than 5 per third, and k = 5) is left out of
     the tempo test, both as queries and as neighbours. Left-out cells are listed per fold.
2. **Left/right:** no flipping by net turn.
   - Each pair is compared as is and mirrored, keeping the smaller distance. Mirrored means every signed column of
     one member is negated together (circular signed columns: sin negated).
   - For a set, the as-is and mirrored totals are each summed over the set's columns, then the minimum is taken.
   - Applies to FS4b and FS5 (drill naming and game matching).
3. **Game matching:** features come only from the path inside the 5-yd piece.
   - The piece is located on the full clip (random start in progress, as before). Its raw frames, from floor(ta/0.1)
     to ceil(tb/0.1), are re-preprocessed and re-featurised alone, for the original and for the copy (warp 0.8/1.2,
     noise 0.03).
   - Each is sampled at 11 equal points over its own progress.
   - The 0-50% start cut is dropped: with no path before the piece it has no effect.
   - Consequence noted before running: centred windowed features need half a window on each side. In a 5-yd piece,
     5-yd windows are defined only near the centre, and 3-yd windows only on about the middle 2 yd.
4. **Game clips end at the play-ending event:** the first event after the snap in {tackle, out_of_bounds,
   pass_outcome_incomplete, touchdown, pass_outcome_touchdown, qb_sack, qb_kneel, qb_slide, qb_spike, safety,
   touchback}.
   - The clip keeps frames up to and including that frame.
   - Frames after a catch are kept (pass_outcome_caught does not end a clip; nor do interception, fumble, strip
     sack, dropped_pass or penalty_flag).
   - No such event: the full clip is kept.
   - impl: computed from the raw tracking `event` column (read-only), using the same per-player frame index as
     units.py, and applied in `data.game_trajectories`. Units are unchanged. Counts by event, and the number of clips
     left with fewer than 15 post-snap frames (kept), are reported.
5. **FS5 set size:** the smallest set within one SE of the best training score. Fold agreement is reported only.
6. **The shuttle boundary number is removed from FS5.**
7. **Tests for the scoring code:** kNN (no same-player neighbours, ties), balanced accuracy, chance, tempo thirds and
   equal references, mirrored distance, and the hit probability. These live in `p1/scoring.py` and
   `tests/test_scoring.py`, which FS4b and FS5 both use.
8. **Rerun FS1-FS3 and FS4b.** The old outputs are kept in out/reports/fs123_v1 and fs4b_v1 and shown next to the
   new ones. Then STOP.

### Part 2: window-length experiment (design only; run only after the user says go)
1. **Three FS5 versions on A-D:** every windowed feature at 1.5, at 3, or at 5 yd. Non-windowed features are in all
   three.
   - A feature FS1 dropped at that length is left out and listed.
   - A5 is left out of the 5-yd version (A5_w5 duplicates A4_w5), as in the FS5 rule.
   - impl: FS5 is run as specified (forward and backward, smallest set within one SE). The set carried into
     step 2 is the direction with the higher training score (ties go to forward). The other direction is reported.
2. **Training types (each version, each fold):**
   - Segment the fold's training players' game sample plays with the small-M1 segmenter, the penalty calibrated to 3
     segments per 10 yd on those plays.
   - impl: describe each segment by its columns at 5 points (0-100%) plus log length, z-scored over the segments in
     both orientations, so that mirroring negates the signed dimensions.
   - impl: weighted k-means with K = 8, where each segment matches a centre as is or mirrored, whichever is closer.
     Weights balance position groups (each group's segments sum to the same weight). 20 restarts (k-means++), keeping
     the lowest weighted inertia.
3. **Held-out reconstruction:**
   - Segment the held-out players' game sample plays at the training penalty, and assign each segment its nearest
     type (as is or mirrored).
   - Targets per step: turn (dpsi, rad per step) and change in log speed, Δlog(speed + 1), with a piece's first step
     excluded.
   - Each type's average training curve is the group-weighted mean of its members' target curves, resampled to 20
     points over relative position, with the turn negated for mirrored members.
   - A held-out segment's prediction is its type's curve stretched to the segment's steps (turn negated if assigned
     mirrored).
4. **Score:** for each target and position group, the sum of squared errors divided by the sum of squared errors
   from always guessing the training mean. Averaged over both targets and the groups present.
   - impl: each development player is held out once, so held-out steps are pooled over folds within each group
     before the ratio is taken.
   - The targets are identical for every version.
5. **Pick:** the lowest error. Versions whose error is within one SE of the best (paired player bootstrap of the
   difference, 1,000 resamples) are tied, and the tie goes to the higher fold agreement.
   - impl: fold agreement = the mean ARI over the 10 fold pairs, at step level, with all game sample plays labelled
     by each fold's types.
6. **Report only:**
   - K = 4 and 16.
   - 2 and 4 segments per 10 yd.
   - Error over 2-yd and 5-yd stretches: sums over consecutive 4- and 10-step stretches within pieces, with the
     baseline being the training mean times the length.
   - Held-out drills: FS4b task reps, at the games' penalty.
   - Overlap of the three versions' chosen sets: Jaccard of bases, per fold.
7. If 1.5 or 5 yd wins, the report says the best length may lie outside the tested range.
- Development players only. No predefined movement categories anywhere.
- impl (item 2, applied to the small M1 as well): the FS5 fold-agreement types no longer mirror segments by net turn.
  - Descriptors are z-scored over both orientations, and types come from weighted k-means with mirrored matching
    (`scoring.mirror_kmeans`, K = 8, 5 inits): the same method as the Part 2 design.
  - This replaces the Gaussian mixture in the small M1. Fold agreement is report-only.

### Part 1 results (2026-12-21)
- **Game clips** now end at the play-ending event (out/reports/game_end.md).
  - 161,280 of 161,304 units have an ending event; the other 24 keep the full clip.
  - 1.69 M of 10.68 M post-snap frames are removed, about 10 frames per clip.
  - 262 clips are left with fewer than 15 post-snap frames; they are kept.
- **FS1-FS3 (out/reports/fs123; old in fs123_v1):** drill results are identical.
  - Game correlations move by at most 0.055 (E_turnacc under noise 0.03: 0.554 → 0.609).
  - FS1 drops, FS1 flags, FS2 flags, and the FS3 drill and game groups are all unchanged.
  - The only change: F3_w5 is no longer dropped. That comes from the earlier centred-window build fix, not from the
    clips.
- **FS4b (out/reports/fs4b; old in fs4b_v1, marked invalid for tempo):**
  - Chance is 0.088.
  - Only 6 of 5,218 reps are too short to compare (under 4.2 yd of progress). They always count as wrong, which is
    why RAND (0.069) sits below chance.
  - Two tempo cells are left out (fewer than 15 training reps): EDGE | SHORT_SHUTTLE and EDGE | THREE_CONE_DRILL.
  - **Accuracy:** about the same, except the signed columns, which gain from the as-is/mirrored minimum: D1
    0.837 → 0.852, B5 0.829 → 0.838, A3_w5 0.808 → 0.819, A1 0.754 → 0.761.
  - **Cross-tempo accuracy rises 0.03-0.08 for every column.** Thirds within drill x group are less extreme than
    thirds within drill pooled over groups.
  - **Tempo loss (same minus cross; the old values are invalid):**
    - Largest: E_speed 0.160, E_atot 0.138, D1 0.130, E_power 0.127.
    - Most A-D columns: 0.09-0.12.
    - Smallest: C6 0.053-0.068, C7 0.062, C5_w5 0.078.
    - RAND -0.003.
  - **Gate:** still usable. The best column is A4_w5 at 0.865; the best baseline is LEN at 0.527, a margin of 0.338.
  - **Top 10 by score:** A4_w5, A5_w5, A4_w3, D3_w5, B5, A2, E_atot, A5_w3, D1, D3_w3. B5 and D1 moved up; E_speed fell
    out.
  - **Picks:** the 5-yd length still wins for every windowed base in every fold. A5 is now carried in 2 folds (was 0).
    C7 still does not beat LEN in any fold.
- FS5 code updated per items 1-6 (`p1/fs5.py`); it parses but has NOT been run. Tests: 30 pass (10 new for the scoring code). Stopped after Part 1, as instructed.

### Correction (2026-12-21): windowed features in 5-yd game pieces
- **My claim was wrong** that 5-yd (and 3-yd) columns would be undefined in most of a 5-yd piece. `features._win`
  clips windows at the piece edges and accepts a window when at least half of it fits.
- Measured on the game sample (out/reports/fs5/game_piece_undefined.csv; 10,005 original pieces, 3,334 copies):

  | length | undefined points (orig / copy) | pieces under the 5-point minimum (orig / copy) |
  |---|---|---|
  | 1.5 yd | 9.5% / 10.5% (the last point of each piece) | 0.00% / 0.06% |
  | 3 yd | 0.08% / 0.12% | 0.00% / 0.06% |
  | 5 yd | 0.28% / 0.37% | 0.01% / 0.21% |
  | no window | mean 10.1% / 10.8% (max: B5, 24.6% / 26.3%) | max 1.3% / 1.6% (B5) |

- No length has more than 5% of pieces under the minimum, so the 5-yd pieces are kept and Part 2 goes ahead.

### Part 2 design updates (user 2026-12-21), logged before running
- **Speed target:** the change in log(max(speed, 0.5)) per step, as in C1. This replaces Δlog(speed + 1). The turn
  target is unchanged (dpsi per step). Both are backward differences within a piece; the first step of a piece is
  excluded.
- **Held-out segment rate:** the actual held-out segments per 10 yd are reported for each version.
  - If the versions differ by more than 5% (max / min > 1.05), every version's penalty is recalibrated in each fold to
    3.0 per 10 yd on the held-out plays.
  - The recalibration uses segment counts only, never error. Types and their curves stay as trained, and the
    recalibrated result becomes the primary one (the uncalibrated result is reported too).
- **No-pick rule:** if no version's error is below 1 by more than one SE (1 - error > SE, player bootstrap), report
  that and pick nothing.
- impl:
  - Held-out drills (report only) are the held-out players' FS4b task reps, segmented at the games' penalty.
  - The 2- and 4-per-10-yd checks recalibrate the training penalty and refit the types.
  - The K = 4 and 16 checks refit the types at 3 per 10 yd.
  - Output: out/reports/winlen/.
- Part 2 run started 2026-12-21. The time estimate was 1.6 h (under the 3-h limit). Before the run, a bug found in the timing run was fixed: the as-is/mirrored distance combination subtracted inf - inf (NaN) for undefined pairs. It now sums directly, with a test (31 tests pass).

## 2026-12-21: user decision, number of types by splitting (design only, NOT RUN)
- **The number of types is found by splitting, never by sweeping K.** This replaces every earlier K-sweep design,
  including Part 2's K = 4 / 16 report-only check.
- The goal is unchanged: the most detailed set of types the data supports.
- K = 8 and 3 segments per 10 yd were placeholders. The window-length result (Part 2, running when this was decided)
  is provisional.
- Design: design_types.md.
  - §1 split on half the players, dip test on the other half, Bonferroni over every test in the tree, mirrored
    throughout.
  - §2 100 halvings in both directions; hold-up rates; majority-rule consensus tree.
  - §3 HDBSCAN cross-check, comparing types, not counts.
  - §4 cuts tested against tracking noise (σ estimated from still spans; null penalty β(n) at the 95th
    percentile); no preset rate.
  - §5 synthetic tests (no types, clear, overlapping, rare, mirror-only, cuts), with pass rules fixed in advance.
  - §6 settings S1-S18.
- Estimated time 2.5-4 h. Waiting for the user before anything runs.

## 2026-12-21: design revision 1 (user), logged before any code ran: design_types.md "Revision 1"
- **R1. Gap-test p-values use players as the unit.** n_eff = N / DEFF, where DEFF comes from a player cluster
  bootstrap of the ECDF at the projection quartiles. New null case: player styles, no types (offset SD 1.0 and 2.0).
- **R2. The 1% / 10-player rule is now a label.** Such passing splits are listed as "possible types" with counts.
  They are not recursed into and not kept as types.
- **R3. Cutting.**
  - Noise is also estimated from moving frames (Δ³-Δ⁵, AR(1), by speed bin); the still-span estimate is reported.
  - Binary segmentation with a per-cut noise test (gain > q95(n) of no-cut null paths) replaces the DP with a
    constant β.
  - New made-up smooth paths with gradual changes and no cuts: cuts per 10 yd reported.
  - Made-up plays with known cuts: recall and precision reported.
- **R4. Stop rules for the null scenarios** (no types, mirror only, player styles).
  - 20 datasets × 20 trees each.
  - Stop if the per-tree rate of any passing split exceeds 5% (mean − 1.645·SE > 0.05, or mean > 0.10), or if the
    consensus has more than one leaf in ≥ 4 of 20 datasets.
- **R5. Order.**
  - Made-up type tests now, with 3 workers, while Part 2 runs.
  - After Part 2: made-up cut tests, then real cutting only. Then stop. No types on real data.
- Feature set for cutting = S1: the set carried most often by Part 2's picked version (or, if nothing is picked,
  the most-carried A-D set over all versions). Ties go to the higher mean held-out score.
- **impl (2026-12-21), found by the made-up tests before any real data:** mirrored 2-means could place a type in one
  centre and its own mirror image in the other.
  - B segments then matched either centre equally, so the aligned projection was bimodal by construction.
  - Effect on clear-types data: 12 leaves for 4 true types, and 31 "possible types".
  - Fix: the second centre is taken as is or mirrored, whichever is nearer the first (`typesplit.reorient`), and
    each segment is oriented towards its nearest centre.
  - Tried and rejected: one orientation per node, towards the node's mirrored mean. It splits types whose signed
    part is nearly perpendicular to that mean (ARI 0.84).
  - After the fix, on one dataset each: mirror only, no types and styles SD 2.0 make no splits. Clear-types: 4
    leaves in every tree, hold-up 1.0, ARI 0.871.
  - Nearest-centre assignment with the TRUE centres gives only 0.918, because Euclidean assignment ignores the types'
    covariance. Pass rule ARI ≥ 0.9 unchanged.
- Dip port checked against the `diptest` package (0.12.0, in a scratch venv outside the project): identical
  statistics on 5 samples; p-values within table noise. Null table: 50k uniform draws per n (out/data/dip_null.npz).

### 2026-12-21: tracking-noise estimate (R3) result and decision, logged before any cutting ran
- **The moving-frame estimate does not work on this data.**
  - Every raw position sits on a 0.01-yd grid (100% of 2 M frames checked), and the vendor has already smoothed the
    positions.
  - Robust variances of Δ³, Δ⁴ and Δ⁵ give σ = 0.0033-0.0037 yd in every speed bin: the rounding error
    (0.01/√12 = 0.0029), not tracking noise.
  - The AR(1) fit hits its boundary (ρ = -0.5). So moving noise cannot be separated from real motion by
    differencing; whatever noise remains is smooth (low-frequency).
- **Still spans (≥ 20 frames, linearly detrended):** SD 0.032 yd; autocorrelation 0.80, 0.51, 0.21 at lags 1-3,
  and -0.28 at lag 5. A smooth wander over about 1 s, which may be real body sway rather than noise.
- **Decision (impl):**
  - The noise model is an AR(2) process fitted to still-span residuals (Yule-Walker, x and y pooled), at all speeds.
  - The data give no basis for speed dependence.
  - Positions are rounded to the 0.01-yd grid after adding noise.
- **Sensitivity (because moving noise may be larger, per the user):** the whole cutting procedure (null q95, made-up
  checks, real cuts, re-noising) also runs at 2× the noise SD. Both are reported. The 1× run is primary. No choice
  between them is made from the real cuts.

### Part 2 result (2026-12-21; PROVISIONAL per the user's decision; the K = 8 / rate 3 placeholders apply)
- **Error (SSE / SSE of the training mean, held-out players' games):**

  | version | error | SE | fold agreement |
  |---|---|---|---|
  | 1.5 yd | 0.437 | 0.005 | 0.55 |
  | 3 yd | 0.452 | 0.005 | 0.54 |
  | 5 yd | 0.521 | 0.008 | 0.98 |

- **Pick: 1.5 yd.** It is the only version within one paired SE of the best: the gap to 3 yd is 0.015, with paired
  SE 0.007. The winner is at the edge of the tested range, so the best length may lie below 1.5 yd.
- Held-out segments per 10 yd: 3.00 / 3.00 / 2.99, so no recalibration.
- **Feature sets differ in stability.** The 5-yd version carried the same set in every fold (B5 C3_w5 B3_w5 B4_w5).
  The 1.5-yd and 3-yd versions vary across folds.
- **Report-only checks:**

  | check | 1.5 yd | 3 yd | 5 yd |
  |---|---|---|---|
  | K = 4 types | 0.70 | 0.82 | 0.72 |
  | K = 16 types | 0.37 | 0.37 | 0.47 |
  | 2 segments per 10 yd | 0.49 | 0.48 | 0.48 |
  | 4 segments per 10 yd | 0.42 | 0.52 | 0.72 |
  | held-out drills | 0.67 | 0.62 | 0.65 |

  The K checks are superseded by the splitting decision.
- **Feature set for cutting (S1):** the set the 1.5-yd version carried most often, in 2 of 5 folds:
  B2 B3_w1.5 C2 C3_w1.5 D1.

### Made-up type tests (design R4), result
- **Stop rules pass.** No types, skewed, mirror only, and player styles (SD 1.0 and 2.0): 0 passing splits in
  2,000 trees; consensus is 1 leaf in all 100 datasets.
- **Clear types (4 at 6 SD):** 4.4 leaves on average (max 5), ARI 0.88, which misses the fixed 0.9 rule. With the
  true centres, nearest-centre assignment reaches 0.918.
- **Overlap:** 1, 2 and 3 SD are never split; 4 SD is split in 67% of trees.
- **Rare types:** a type at 0.5-5% of segments, 6 SD away, is never found and never listed as a possible type.
  - Diagnosis: 2-means separates the large types first, and the rare type's segments are divided between the
    children (e.g. 937 → 519 and 418), so no node holds it concentrated.
  - The overlap-3 dip is small even at segment-level n (p = 0.21), so the player adjustment is not the main limit.
- **HDBSCAN (20 dims, 3k subsample)** marks about 90% of points as noise, even with clear types.
- No changes made. These are for the user's review.

### 2026-12-21: cutting bug fix (impl), found in the made-up checks before real cuts were looked at
- **Bug:** q95(n) was a quadratic in log n, evaluated from n = 1 and then made non-decreasing. The quadratic's
  extrapolation to n = 1 (about 210) was carried to every length, so q95 was flat at 210.
  - Result: made-up recall 0.6%, and no cuts on held-out null or smooth paths.
- **Fix:** binned 95th percentiles interpolated linearly in log n, held constant beyond the end bins. No
  monotonicity is imposed. This is the logged rule (q95 at each n) without extrapolation.
  - The binned values (1× noise) rise from about 7 at 10-20 steps to 126 at about 165 steps. The no-cut null
    (linear speed and turn rate in time) gives nonlinear feature trends over long paths.
- Synth and real cutting rerun at 1× and 2×. The first real outputs (computed with the bug) were not looked at;
  they are overwritten.

### 2026-12-21: cutting results (design R3). STOPPED here; no types on real data
- Features: B2 B3_w1.5 C2 C3_w1.5 D1. Noise: AR(2) still-span wander, SD 0.035 yd, rounded to 0.01 yd. 1× is
  primary; 2× is the sensitivity check.
- **Made-up checks:**
  - Held-out no-cut null paths with any cut: 5.9% at 1× (5.1% at 2×).
  - Smooth paths with no true cut: sine-varying turn rate is cut in 48% of paths (0.19 cuts/10 yd); the others
    0-2.4%.
  - Known cuts: recall 0.43 at ±1 yd, precision 0.69 (2×: 0.34 and 0.61). Recall by kind of join: turn 0.45,
    acceleration 0.27, both 0.56.
- **Real development plays:** 17,311 plays, 336 players, up to 60 plays each.
  - 1×: **1.39 cuts / 10 yd**; mean segment 5.2 yd; 4.2% of segments at the 1-yd minimum. By group: WR 0.93,
    TE 1.14, DB 1.29, LB 1.45, EDGE 1.67, DL 1.79, OL 2.06.
  - 2×: 1.11 cuts / 10 yd; 2.1% at the minimum.
  - **Recurrence under re-added noise** (2,000 plays × 20 replicates, ±0.5 yd):
    - 1×: median 0.70; 76% of cuts come back in ≥ 50% of replicates; 37% in ≥ 80%.
    - 2×: median 0.40; 38% and 4%.
  - Drawn plays: out/reports/cuts/noise_x1/plays.png (and noise_x2/).

## 2026-12-22: fixed-length types v1.0 (spec approved by the user), logged before anything ran
- **Scope now:** build-order steps 1-4: `p1/fixedlen.py`, tests, a 200-play run, then STOP. Tables, PCA, matching and
  replay tests (spec §6-7) wait for the go-ahead. No grouping.
- **Settings approved (spec §9):**
  1. Divide by progress (`turn / dp`, L = 1 yd/rad).
  2. Up to 60 plays per development player, seed 0 (`cutnoise.real_units`, the cutting run's sample).
  3. Equal block weights.
  4. LB left out of fitting, projected in.
  5. Effort set to (0, 0) when |net turn| and |net dlogv| are both under the 95th percentile of made-up straight,
     constant-speed runs with 1x tracking noise, at the sample's median speed (one pair per version), or when 2+ moves
     are filled.
  6. Turning = top third by total turn; braking or driving = top half of the rest by |speed change|; rest straight.
  7. Smoothing S1, whole play with pre-snap frames, split at the snap. Must be fixed before any forecasting.
  8. Ks with 2+ filled moves are left out of scaling, PCA and matching (kept in the table).
  9. Frame moves turning > 50 degrees are marked, not clipped.
  10. Floors: path 0.75 yd; Path angle 1.15 yd; highest speed in J 1.2 yd/s; dp 0.05 yd (frames version and raw J);
      speed 0.5 yd/s in every log speed. J = 4, 8, 12, 16 frames.
- **Impl choices where the spec leaves room (for the user's review):**
  - Move i = frame i -> i + 1. J of n frames = the last n moves ending at or before the start of K.
  - Frames version, Still: all 4 frames the moves arrive at are in a still span. Partly still: 1-3 of them.
  - Distance version, Still row: every move that touches a still span, so the moves into and out of a stop (and their
    interpolated turn) belong to the Still row. `prep` already left these moves out of the moving pieces. The Still
    row saves its net turn. Still spans are found on the whole play and cut at the snap.
  - Filled frame: speed < 0.5 yd/s with a moving frame before and after it anywhere in the play, pre-snap included. A
    move is filled if either end is a filled frame. A step is filled, or marked as a big turn, if any part of it
    overlaps such a move.
  - Shape divides by the sum of the floored dp. B3 and D3 use the K's 5 points, as `features` does.
  - Facing: circular mean of (o - psi) over the K's 5 points; F3 = (net change in o - net turn) / progress.
  - Total acceleration = |(ax, ay)| from S1; power = v . a; jerk = |change in the acceleration vector| / dt. K
    averages are time averages. Share of what's possible is taken frame by frame, then averaged; peak also saved.
    95th percentiles use post-snap frames; speed bins with < 50 frames take the nearest usable bin.
  - leaving / entering uses the 0.5 yd/s floor on both speeds.
  - J summaries use the moves that exist; the missing count is saved per length. Braking is stored as a negative sum.
- **200-play run:** drawn at random (seed 0) from the full game sample. The Effort thresholds and 95th percentiles
  come from those 200 plays only and will be redone on the full sample. Output: out/reports/fixedlen/pilot/.

### 2026-12-22: fixed-length rows, 200-play pilot. STOPPED here (spec §8 step 4); waiting for the user
- `p1/fixedlen.py` and `tests/test_fixedlen.py` written; 61 tests pass. `data.game_trajectories` now also returns `k`;
  every other field is identical on 300 plays, and all earlier files in out/ are unchanged.
- 200 plays, 145 players. Frames: 2,579 Ks, 44 Still rows, 2.6% of moves in leftovers. Distance: 1,730 Ks, 150 Still
  rows, 7.1% in leftovers. Report and drawn rows: out/reports/fixedlen/pilot/.
- Ks with 2+ filled moves: 2.8% (frames), 4.2% (distance). 3.8% of all progress comes from filled moves and 1.3% from
  big turns, nearly all under 2 yd/s.
- Path floor (0.75 yd) hit by 30% of frames Ks (OL 47%, first K of a play 96%) against 4.0% of distance Ks.
- The Effort noise threshold depends strongly on speed: net turn 20.8 deg at 1 yd/s, 7.0 at the sample median (2.94),
  3.4 at 6 yd/s (frames version). The approved single threshold is kept unless the user changes it.
- Not written yet: scaling, PCA, matching, replay, noise and shift tests (spec §6-7).

## 2026-12-22: fixed-length types, step 5 approved with changes (user), logged before the code was written or run
- **User's changes to the v1.0 spec:**
  1. The Effort noise threshold depends on the K's average speed. Report the share of Ks set to 0 by speed band and
     position group.
  2. A K is left out (scaling, PCA, matching) only if it contains 2 or more filled FRAMES (was: 2 filled moves). The
     same rule sets Effort to 0. Report the turning Ks left out under the old and new rules.
  3. Turning / braking or driving / straight are split by total turn and |net dlogv| divided by progress.
  4. Frames vs. distance is judged on K-core. The other sets are reported too.
  5. Report how much turning sits in distance-version Still rows, and how many leftovers end at a stop vs. at the end
     of the play.
  - A time estimate comes before the full run: over 3 h = stop and ask; otherwise run, write the report, stop.
- **Impl, changes:**
  - Threshold: the made-up straight runs are repeated at 13 speeds, 0.5-10 yd/s; the 95th percentiles are interpolated
    linearly at the K's path / time and held constant outside that range.
  - A K contains frame f if f lies between its start and end, both included (it uses its end points). One filled frame
    makes 2 filled moves, so the new rule keeps single-frame dips.
  - Split cut points: from all non-Still development game Ks of that version except LB, left-out Ks included. Drills
    use the same cuts.
  - A leftover ends "at a stop" if a Still span follows it, otherwise "at the end".
- **Impl, section 6:** caps, means and SDs use rows weighted so WR / DB / TE / OL / DL / EDGE count equally, over both
  orientations (so signed columns have mean 0 and symmetric caps). Raw J: the turn columns share one SD, and so do the
  dlogv columns; raw J is one block. For held-out results the scaling is refitted on the 4 training folds too.
- **Impl, section 7:**
  - 7.1: dimensions = the smallest number that reaches 80 / 90 / 95% of held-out variance; mean over 5 folds. J is
    compared on rows where all 16 frames exist, and also on the rows with no blank at any length. K-core + J is run
    with raw J and with all J blocks. Drills and LB are projected in. The dip statistic of each PC is reported as a
    size, not tested.
  - 7.2: overlap of the 10 closest matches: 3,000 random query Ks against all kept game Ks of other players. Drawn
    matches use K-core.
  - 7.3: `time_warp` factors 0.8 and 1.2 (time x 0.8 = faster, x 1.2 = slower), as in FS2. The warp grid is lined up
    so the snap stays on a frame; otherwise it is the same cubic. "Same place on the path" = progress along the
    original play; a K's midpoint is its third point. The 1,000 random Ks are original Ks of other players. Rank = 1 +
    random Ks strictly closer + half the ties. Closest 1% = rank <= 10. Ks with no usable partner are counted and
    dropped. All 4 starts are reported two ways: smallest distance (favoured, 4 tries), and the closest midpoint among
    the 4 starts (no extra tries). Run for both versions.
  - **Rule for frames vs. distance, fixed now:** K-core, closest-1% share, turning Ks and braking or driving Ks, faster
    and slower (4 comparisons). A version wins if it is ahead in all 4 with player-bootstrap 95% intervals of the
    difference excluding 0. Otherwise the result is reported as mixed.
  - 7.5: variance of the shifted Ks captured by the original dimensions vs. by their own best dimensions, at the
    original's 80 / 90 / 95% dimensions; the same loss between 20 random halves of players.
  - 7.6: outcome = net dlogv (log leaving / entering, 0.5 yd/s floor). Turning distance Ks, non-LB. Mean of the k
    closest K-path matches; k in {10, 25, 50, 100, 200} and the weight of log entering speed in {0.5, 1, 2, 4} are
    picked inside the training folds; R2 on the held-out fold's players. Leftover: player mean in odd vs. even games
    (games in date order), players with >= 10 turning Ks in each half; correlation with position-group means removed is
    the main number. Also run on Ks entering at >= 2 yd/s, because Ks that start from a stop can only gain speed.

### 2026-12-22: step 5, timing run and additions made AFTER seeing a 1,000-play subset, before the full run
- 1,000 plays + 308 drill reps took 55 s. Upper estimate for the full run: 20 min (limit 3 h), so it goes ahead.
- Added, report only: replay with the windows starting 2 moves / steps late (half a K out of line). Why: a replay shares
  its snap with the original, so distance windows line up by construction. Real plays will not. The rule for frames vs.
  distance is unchanged.
- 7.6 picking grids widened: k also 5; speed weight also 0, 0.1 and 0.25. Why: the subset always picked the smallest
  values offered, and could not switch the speed term off.

### 2026-12-22: step 5, two report-only additions made AFTER seeing the first full run (5.5 min); full run repeated
- Replay: "average start" = closest-1% share averaged over the 4 possible window starts, for both versions. Why: with
  windows half a K out of line, distance fell from about 95% to 15-22%. The pre-set rule scores distance only with its
  windows lined up, while frames windows drift. Averaging gives both the same chance of being out of line. The pre-set
  rule and its result stay as they are.
- 7.6: R2 split by the K's sharpest step (|turn / dp| under or over 0.5). Why: a turn with almost no ground covered can
  only happen when he has nearly stopped, so part of "the path explains the speed loss" may be circular.

### 2026-12-22: step 5 results. STOPPED here; no grouping
- 17,336 plays (336 players) and 5,344 drill reps; run time 5.5 min; 80 tests pass; earlier files in out/ unchanged.
  Tables: out/data/fixedlen_frames.parquet, out/data/fixedlen_dist.parquet. Report: out/reports/fixedlen/report.md.
- **Frames vs. distance:** distance by the pre-set rule (closest 1%: 92-96% vs. 37-57%). Averaged over the 4 window
  starts (post hoc) it is mixed: +2.4 and +14.9 points faster, -13.6 and -2.9 slower. Window line-up is the main issue.
- K-core: 4 dimensions for 90%, one smooth cloud; the only lump is leaving the stance.
- Speed loss, entering at >= 2 yd/s: path alone R2 0.84 (0.57 without near-stop turns), entering speed +0.01; leftover
  odd-even r within position 0.14 (0.02 to 0.27).
- pilot/ now holds the last timing subset; it replaced the first 200-play report, whose numbers are logged above.

## 2026-12-22: window alignment (user's next step), logged before any code was written or run
- **User's request:** distance version, K-core, no grouping. Compare 4 ways to place windows: (a) from the snap; (b)
  sliding, a start every 0.5 yd, matched at the best start; (c) starting at a turn or speed-change onset; (d) centred on
  the peak of turning or speed change. Test on faster and slower replays whose start is moved by a random 0-2 yd (not
  only whole steps), and again with 1x noise. Events and peaks are found again on each replay. In (b) the random Ks get
  as many tries as the true partner. Report the share of movement covered, and turning / braking or driving / straight.
  Also refit K-core scaling and PCA without first Ks. Report, then stop.
- **RULE FOR THE WINNER, fixed now:**
  - Score = the mean of 8 closest-1% shares on K-core: turning and braking or driving Ks x faster and slower x without
    and with 1x noise, start always moved. A K with no usable partner on the replay counts as a miss.
  - To be eligible, a method's usable Ks must cover at least 50% of all post-snap turning and 50% of all speed change.
  - The winner is the eligible method with the highest score, if the 95% player-bootstrap interval of its lead over
    every other eligible method excludes 0. Otherwise the methods that cannot be separated are reported as tied.
  - Straight Ks, coverage and the checks below are reported but do not decide.
- **Impl:**
  - A K is 4 steps of 0.5 yd of progress inside one moving piece, as before, but may start anywhere. Left-out rule (2+
    filled frames) and K-core columns unchanged. (a) must reproduce the step 5 table exactly.
  - Replay: time x 0.8 or 1.2, then noise (if any), then smoothing. Each moving piece then loses its first d yd of
    progress, d uniform in 0-2 (own draw per piece, same with and without noise). Everything, events included, is
    computed only from what is left. Originals that overlap a removed part are not tested, for any method.
  - True partner = the replay K whose midpoint is nearest along the original play. In (b): the 4 sliding Ks nearest the
    place; the smallest distance counts. Originals tested in (b) are the Ks of (a).
  - Random Ks: 1,000 per K from other players' original plays, from the same method. In (b) each is a random place with
    4 neighbouring starts, and gets as many tries as the true partner had usable ones.
  - Signals for (c) and (d): turn and dlogv per yd of progress, averaged over 1 yd (centred, shorter at piece ends),
    every 0.05 yd. Event level for each signal = the value exceeded by the top third of step 5 distance Ks (|net turn|
    and |net dlogv| per yd).
  - (c) Onset: a signal rises above its level; it must fall below half the level before the next one counts. Already
    above at the start of a piece = an onset there. An onset under 1 yd after the last one is merged into it. Needs
    2 yd left in the piece.
  - (d) Peak: a local maximum of the larger of the two signals (each divided by its level), at least 1, standing out by
    at least 0.5, at least 1 yd apart (highest first). A window that would leave the piece is moved just inside it.
  - One K per event; Ks may overlap. Coverage counts overlapped movement once.
  - Class cuts (turning / braking or driving / straight) = step 5's values for every method. Distances use step 5's
    K-core scaling for every method, so only the windows differ.
  - Report only: start not moved (control, should repeat step 5 for (a)); how far partners land from the true place;
    event level at the top half and top fifth instead of the top third (4,000 plays); the whole test with scaling
    refitted without first Ks; share of all turning and speed change that is found again (coverage x hits).
  - Without first Ks: k_num 0 removed; compare caps, SDs, held-out dimensions, loadings, 10 closest matches.
- 2026-12-22, window alignment, 800-play subset: a bug was found by the "start not moved" control ((a) gave 21% on
  faster replays instead of step 5's 95%). The map from replay time to the original play used the last replay's speed
  for every replay, so all faster results of that subset were wrong. Fixed, and the test now covers both speeds. The
  rule for the winner is unchanged.
- After the fix: control matches step 5; all 87 tests pass. Checked: noise hurts slower replays more, smoothly from x0.8
  to x1.2 (turning 82 / 75 / 68 / 58 / 44%), because the same noise is larger next to less movement per frame.
- Added after the subset, before the full run, report only: (a) and (b) scored on just their Ks that share at least half
  their time with an onset K (or a peak K). Why: (c) and (d) are tested on sharper movements than (a) and (b).

### 2026-12-22: window alignment results. STOPPED here; no grouping
- 17,336 plays, 3 min; 88 tests pass; step 5 tables and all earlier outputs unchanged. Report:
  out/reports/fixedlen/align/report.md.
- **Winner by the pre-set rule: (b) sliding,** 72.7%; (c) onset 67.3, (d) peak 61.0, (a) snap 47.1. Lead over (c) 5.4
  points (5.1 to 5.8). Coverage of turning / speed change: (b) 92 / 93%, (c) 54 / 70%, (d) 56 / 68%, (a) 83 / 87%.
- Noise is now the larger loss: slower replays with 1x noise, sliding: 42% turning, 14% braking or driving.
- Without first Ks: speed-change SD 0.42 -> 0.28; dimension 2 is no longer leaving the stance; still 4 dimensions for 90%.
- Sliding Ks overlap (about 4 per movement), so any grouping has to allow for that.

## 2026-12-22: noise check and cross-player check (user's next step), logged before any code was written or run
- **User's request:** distance version, K-core, no grouping, no smoothing changes. Ks entered under 1 yd/s go to their own
  "from a near stop" set (by entering speed, not k_num); K-core scaling and PCA are fitted on the rest. Items =
  back-to-back Ks from the snap, each compared with the 4 nearest sliding starts of the other K. (1) Noise results by
  average speed and by size relative to the noise threshold at that speed; share of each class below the threshold;
  repeat at 0.5x noise. (2) WR Ks at a similar distance into the route: do the closest matches from other players share
  the route label more often than chance? Snap-only vs. sliding. Report, then stop.
- **Setup, impl:** same 17,336 plays. Fit rows: development games, not left out, not LB, entering speed >= 1 yd/s. A
  near-stop item is never a query or a random K for the main set; the near-stop set is tested by itself with its own
  scaling. Class cuts stay at step 5's values, so classes compare with earlier reports.
- **1. Noise, impl:**
  - Replays x0.8 and x1.2 in time, start moved 0-2 yd, with 0x, 0.5x and 1x noise (the same noise draw, scaled). True
    partner and 1,000 random Ks get equal tries, as in the alignment test. Found = closest 1%.
  - Threshold = the Effort threshold of the distance version (95th percentile of |net turn| and |net dlogv| on made-up
    straight constant-speed runs) at the ORIGINAL K's average speed. For 0.5x noise it is recomputed with 0.5x noise.
  - Turn size = |net turn| / threshold, speed size = |net dlogv| / threshold, size = the larger. Bands: < 1, 1-2, 2-4,
    >= 4. Speed bands: < 2, 2-3, 3-5, 5-7, >= 7 yd/s. Below the threshold = both sizes under 1.
  - **Reading rules, fixed now** (1x noise, faster and slower averaged, cells with >= 200 Ks):
    - "Size, not speed, is what matters" if the average spread of found across size bands (within a speed band) is at
      least twice the average spread across speed bands (within a size band). At most half = "speed matters more".
      Anything between = "both".
    - Smallest usable size = the lowest size band from which every band up is found at least 50% of the time.
- **2. Cross-player, impl:**
  - WR items with a route label, entering speed >= 1, not left out. Main set: plays with a pass, Ks that end by the
    throw (after it he adjusts to the ball, or runs after the catch). Check: all plays, all Ks to the end of the clip.
  - Distance into the route = yards run since the snap, at the start of the K. For each query and each play of another
    player, the one item nearest in distance is the candidate, if within 1 yd. So a play counts once.
  - Snap-only: distance to the candidate itself. Sliding: the smallest distance over the candidate's 4 nearest sliding
    starts. Same queries, same candidates; only the alignment differs. As is or mirrored, as always.
  - Share = same route label among the 10 closest candidates. Chance = same label among ALL candidates of that query.
    Lift = share / chance. Queries with under 50 candidates are dropped.
  - **Rules, fixed now:** "Yes, more than chance" if the 95% interval of share - chance, resampling query players, is
    above 0. "Sliding is better than snap-only" if the 95% interval of the paired difference in share is above 0; "worse"
    if below 0; otherwise no difference shown.
  - Null check: route labels shuffled across plays (20 times); share - chance must be about 0.
  - Report only: by class, distance band and route; 1 and 50 closest; the check set above.

### 2026-12-22: noise check and cross-player check, results. STOPPED here; no grouping, no smoothing changes
- 17,336 plays, 2 min; 93 tests pass; step 5 tables and earlier outputs unchanged. Report:
  out/reports/fixedlen/check/report.md.
- Noise, by the pre-set rules: 1x = size, not speed, is what matters; smallest usable size >= 4 x threshold (31% of
  Ks). 0.5x = both matter; smallest usable size 1-2 x threshold.
- Below the threshold in both: turning 0.4%, braking or driving 1.4%, straight 28.1%.
- Cross-player WR, 10 closest, to the throw: same route 23.4% sliding, 23.2% snap-only, chance 14.1%. More than chance:
  yes for both. Sliding vs. snap-only: better, by 0.22 points (0.05 to 0.39). Shuffled labels: 0.
- Near-stop set (entering < 1 yd/s): 12.5% of Ks; found 47-52% even without noise.

## 2026-12-22: noise limit from sprints and a look at turning Ks (user's next step), logged before the code was written or run
- **User's request:** (1) development players' 40-yard sprints: fit a straight line to each after the start and before he
  slows, no flexible curve; measure sideways drift; report its size and carry-over from frame to frame, by speed, next to
  the 1x noise model over windows of the same length; call it an upper limit. (2) Turning Ks: counts by position and
  average speed, share of all turning, 10 random ones drawn per speed band, and the 10 "straight" Ks at 5+ yd/s with the
  most turning. No grouping, no smoothing changes.
- Seen before writing this: 676 sprints, 356 players, about 52 frames each, run along x. **Sprint positions sit on a
  1/30-yd grid, game positions on a 0.01-yd grid.** Nothing about drift had been computed.
- **1. Impl:**
  - Used part: from the first frame at 3 yd/s to the last frame at 97% of his top speed (S1 speed, used only to choose
    the part). Under 20 frames = dropped. Check: start at 5 yd/s instead.
  - Drift = distance of each RAW position from one straight line (least squares, perpendicular), signed by side. Size =
    SD with n - 2 in the denominator. Carry-over = correlation of drift between frames 1, 2, 3, 5 and 8 apart.
  - The same with a line refitted to every window of 5, 10 and 20 frames, because a K only sees the drift inside its own
    short window. 10 frames is the main length: a K of 3-6 frames plus the 2 frames S1 sees on each side.
  - Next to it, the noise model at 1x and 0.5x and with rounding only (0x), 5 draws per sprint: added to the fitted
    line at his real progress along it, rounded to the 1/30-yd grid, then the same line fits.
  - Speed bands 3-5, 5-7, 7-9, >= 9 yd/s (frame speed for the whole sprint, average speed for windows). 95% intervals
    resample players.
  - Noise limit = the multiple m of the 1x model that would give the drift seen, after taking out rounding:
    m^2 = (sprint^2 - rounding^2) / (1x^2 - rounding^2), on squared SDs.
  - **Rule, fixed now** (10-frame windows, each speed band with >= 200 windows): "1x is too large for running" if the
    upper end of m's interval is under 1 in every band; "0.5x is too large too" if under 0.5 in every band; otherwise
    the bands are listed and nothing general is said. m >= 1 would say nothing about noise, since sway is included.
  - Report only: the same sprints and model through the K pipeline (S1, 2-yd windows): 95th percentile of |net turn|, in
    degrees. This is the unit in which noise reaches K.
  - Always called an upper limit: it includes real sway and curving, and drill tracking may differ from game tracking.
    It measures sideways noise only, not noise along the path.
- **2. Impl:** step 5 distance table. Turning Ks = class turning (step 5 cuts), not left out, entering speed >= 1 yd/s.
  Near-stop turning Ks are counted separately. Share of all turning = of all post-snap |change in direction| in the
  17,336 plays, with everything else that holds turning listed so it adds to 100%. Speed bands <2, 2-3, 3-5, 5-7, >=7.
  - Drawings: seed 0, any position, up to 10 per band, with 1 s before and after, turned so he enters to the right.
  - "Straight" Ks: class straight, average speed >= 5, entering >= 1, not left out, LB left out; the 10 with the largest
    total turn. By definition of the class they sit just under its cut (0.139 per yd, about 16 degrees per K).
  - Report only: sideways acceleration (speed x turn rate) of those Ks, and how much turning each class holds at 5+ yd/s.

### 2026-12-22: noise limit and turning Ks, results. STOPPED here; no grouping, no smoothing changes
- 676 sprints, 356 players; 40 s; 99 tests pass; earlier outputs unchanged. Report: out/reports/fixedlen/limit/report.md.
- Fixed after the first full run: the carry-over correlation divided by the variance of the first frame's speed band only
  (gave 1.00 at 7-9 yd/s). It now uses both frames of each pair. Only that table and its plot changed.
- Limit over 10 frames, x the 1x model: 5-7 yd/s 0.97 (0.86 to 1.09), 7-9 0.54, >= 9 0.28. Rule: no general statement (1x
  not ruled out at 5-7). Check from 5 yd/s on: 0.59 at 5-7. 3-5 yd/s: too few windows.
- Turning Ks: 39,360 (28% of Ks), 46% of all turning; 92% are under 5 yd/s. At 5+ yd/s "straight" Ks hold 55% of the
  turning, and the most-turning ones are real bends: the per-yard cut misses fast turns.
- Two turning Ks at 7+ yd/s look like tracking errors. Not removed.

## 2026-12-22: path strategy (Mixed Layers), step 1, logged before the code was written or run
- **User said to start building** (`CLAUDE.md`). Read as: step 1 only, then stop. Nothing here picks a method or setting.
- **Provisional settings, not approved by the user, all in `p1/pathcut.py: Settings`:** standing still = at least 5
  frames in a row within 0.25 yd of the first of them; a segment "ends where it started" if its straight line is under
  0.5 yd (turned by its farthest point, drawn separately).
- **Impl:**
  - Plays: the 17,336 development game plays used by the earlier checks. S1 on the whole play with pre-snap frames, cut
    at the snap, clip ends at the play-ending event.
  - Each standing-still run becomes one point (its mean). The path is then straight lines between the remaining points,
    resampled about every 0.1 yd traveled (adjusted per play so that the last point is the true end).
  - Minimum segment 1 yd for every method. The unfinished last segment of A, B and C may be shorter, because a method
    going forward cannot know where the play ends. D and E keep 1 yd on both sides of every cut.
  - C cuts at the first point where the limit is passed, so it cuts late.
  - Tuning: one setting per method and level, on all plays together (total cuts / total yards), within 1% of 0.75, 1.5
    and 3 cuts per 10 yd. Not tuned by fold: no result is scored in step 1.
  - Plays drawn, the same for all levels: per position 3 random and 3 where methods disagree most, one per player.
    Disagreement = share of cuts with no cut of the other method within 1 yd along the path, averaged over all pairs of
    B-E versions, medium level, plays with at least 2 cuts on average. A is left out of the ranking because it ignores
    shape and would disagree everywhere.
  - Overlays: one random segment per player. Orange stub = the direction to the end of the next segment.
  - Variety: length, farthest stray from the straight stretch, path / straight line, and the average gap between random
    pairs of segments from different players after stretching to the same path length.

### 2026-12-22: path strategy step 1, results. STOPPED here for the user to choose methods and level
- 17,316 plays with a path (20 of 17,336 never move after the snap or have no usable path), 336 players; under 1 min;
  146 tests pass. Code: p1/pathcut.py, p1/pathcut_step1.py. Report: out/reports/path/step1/report.md.
- Every version is within 1% of its target rate. C, D and E agree on 60-86% of cuts (medium, 1 yd); with A and B 21-32%.
- Near-straight segments (path within 2% of the line): 80-84% at many, 47-74% at medium, 0-59% at few.
- Under 1.15 yd at medium: C ratio 26%, D ratio 19%, D yards 13%, C yards 8%, E 2%.
- Standing still removes 0.5% of yards. The settings (5 frames, 0.25 yd) were not varied.

## 2026-12-22: path strategy, step 2 (do the cuts hold up?), logged before the code was written or run
- **User's choices:** E, D yards, C yards; few and medium. Step 1 settings kept, never retuned on changed plays. No pass
  mark, no winner. Changes, each separately: noise 0.5x and 1x; remove the first 0-2 yd; remove the last 0-2 yd; remove
  the last third; replay 20% faster and slower. An original cut is found if the changed play has a cut within 0.5 yd of
  the same place on the original path; only cuts on the part still there are scored; the same score for random cuts
  beside it; new cuts; by position; by corner sharpness as a continuous value; how far cuts move; the 38 step 1 plays.
- **Impl:**
  - Same 17,336 plays as step 1. The run stops if the original cuts differ from the ones saved in step 1.
  - Noise: the 1x model of p1/cutnoise.py on the raw positions, pre-snap frames included, one draw per play; 0.5x is the
    same draw at half size. Then smoothing, standing still and cutting from scratch.
  - Replays: `warp` with 0.8 and 1.2 times the duration, as in the earlier checks (0.8 is 25% more speed, 1.2 is 17%
    less). Then smoothing, standing still and cutting from scratch.
  - Removals are made on the finished path (after smoothing and standing still) at an exact yard mark, uniform 0-2 yd,
    and the rest is re-spaced and cut from scratch. So they test the cutting only, not the smoothing near a new end.
  - Same place: for noise and replays, a new cut's yards -> its moment in the play -> yards on the original path at that
    moment. Time is used only for this bookkeeping, never for cutting. For removals the yards carry over directly.
  - New cut = a cut on the changed play with no original cut within 0.5 yd. A cut that moves farther than that counts
    both as not found and as new.
  - Random cuts: as many as the method made on that changed play, placed at random on the changed path under the same 1-yd
    minimum (C may end with a shorter last segment), 20 draws per play, scored the same way.
  - A cut under 1 yd from a new end usually cannot be made again because of the 1-yd minimum. All are scored, as asked;
    removals are also shown without them.
  - How far: distance along the original path to the nearest new cut. Plays left with no cut are counted separately.
  - Corner sharpness: the turn in degrees worked out from the three saved distances by the law of cosines (0 = carries
    straight on, 180 = comes straight back). The step 1 ratio is not used because it also depends on how unequal the two
    segments are. Shown as a smooth curve (Gaussian weights, 8 degrees) and a rank correlation, no groups.
  - 95% intervals resample players (1,000 times).

### 2026-12-22: path strategy step 2, results. STOPPED here for the user to judge; no winner picked
- 17,316 plays, 336 players, 92 s; original cuts identical to step 1; 166 tests pass. Code: p1/pathcut_step2.py. Report:
  out/reports/path/step2/report.md.
- Found within 0.5 yd, few / medium (random 9-22%): noise 0.5x E 93/91, D yards 93/88, C yards 96/90. Noise 1x 87/83,
  88/80, 92/79. First 0-2 yd removed 78/77, 85/83, 74/71. Last 0-2 yd removed 76/76, 83/82, 99/98. Last third removed
  36/46, 58/59, 99/98. Faster 94/93, 95/92, 98/95. Slower 97/96, 97/94, 98/96.
- C yards only looks backward, so removing the end cannot move its earlier cuts (by design).
- Gentle turns are the weak spot for every method: medium, noise 1x, 10 degrees 53-59% found, 90 degrees 98-100%.
- One noise draw and one removal amount per play. Intervals cover players, not repeated draws.

## 2026-12-22: path strategy, step 3 (do segments repeat across players?), logged before the code was written or run
- **User's choices:** E, D yards, C yards; few and medium; step 1 settings. No pass mark, no winner, no grouping. Segments
  compared stretched to the same size and in real yards, as is or mirrored. Last segments left out, then the main table
  again with them in. Baselines: each play's own segment lengths in random order (main), and A at the same cut rate.
- **Impl, comparing:**
  - Paths and cuts are the ones saved in step 1. 20 points evenly spaced along each segment (40 for two joined ones).
    A segment ending under 0.5 yd from its start is turned by its farthest point, as in step 1.
  - Gap = root mean square distance between matching points. Same size = divided by path length, so in % of length.
  - Matches come from other players AND other game plays, because a defender following a receiver on the same play would
    be a near copy. All positions can be matches.
  - Closest = average gap to the 5 closest. Random = average gap to 50 random segments from the same candidates.
    Main number: closest / random, in %. Lower = repeats more.
  - Queries: up to 1,500 random segments per position. Candidates: all segments.
  - Totals weigh six positions equally. LB (2 players with games) is shown but not in the totals, as in earlier steps.
  - 95% intervals resample players within position (1,000 times), with the same players for a method and its baseline.
- **Impl, shuffled:** all of a play's lengths, last included, in random order; then the new last one is left out. 3
  independent shuffles, results pooled. A random order can equal the real one, which makes the baseline partly the method
  itself, so the share of unchanged cuts is reported and the main table is repeated with orders that always differ.
- **Impl, similar length and stray:** candidates within a factor 1.2 in length, and within a factor 1.2 or 0.05 yd in
  stray. 100 of them at random per query (queries with fewer are dropped and counted), closest 5 of the 100 against the
  average of the 100, so every query has the same number of tries. Shuffled queries are reweighted within position to the
  method's own mix of length and stray (5 x 5 cells); cells without shuffled queries are dropped from both. A is shown
  as it is, because its single length does not cover the cells.
- **Impl, yardstick:** the step 2 noise draw at 0.5x; the piece between the same two moments of the play, not cut again.
- **Impl, almost straight:** path within 2% of the straight line, as in step 1.
- **Impl, routes:** WR plays with a throw; segments that end by the throw. For each segment every other play (other player,
  other game play) counts once, by its closest segment. Share of the 10 closest plays with the same route; chance = that
  share among all candidate plays. Route labels shuffled across plays 20 times as a check. Joined = two neighbors, neither
  the play's last.
- **Impl, cloud:** PCA on the points, positions weighted equally, each segment as is and mirrored. Look only.

### 2026-12-22: path strategy step 3, results. STOPPED here for the user to judge; no winner, no grouping
- 17,316 plays, 336 players, 3 min; 178 tests pass. Code: p1/pathcut_step3.py. Report: out/reports/path/step3/report.md.
- Closest / random %, method (shuffled). Same size, few: E 6.8 (5.6), D yards 7.2 (5.6), C yards 6.9 (5.7); medium 4.9
  (4.1), 5.1 (4.0), 4.7 (4.2). Real yards, few: 2.5 (4.2), 2.1 (3.9), 2.0 (3.8); medium 1.2 (2.5), 1.0 (2.5), 0.8 (2.4).
- Similar length and stray, method - shuffled, points. Same size few / medium: E +1.5 / +1.5, D yards +0.7 / +1.0, C yards
  -2.9 / -1.6. Real yards: E +0.5 / -0.4, D yards 0.0 / -1.4, C yards -1.9 / -4.4. C yards' rule fixes the excess length,
  which makes its segments alike by design.
- WR same route above chance, single, same size, few / medium: E 4.7 / 2.9, D yards 5.1 / 3.5, C yards 8.3 / 4.4, A 3.6 /
  3.1; shuffled 2.5-3.0 / 1.6-1.9. Shuffled labels: about 0.
- One smooth cloud in every density plot, by eye.
- Limits: 22-37% of shuffled cuts land on a real cut; the main table is repeated without that. Closeness cannot be compared
  between few and medium (different number of candidates).

## 2026-12-22: path strategy, step 4 (segments into types), logged before the code was written or run
- **User's choices:** E, D yards, C yards; few and medium; methods unchanged; the step 3 segments; shapes at the same size
  with yards saved beside the type; A and shuffled lengths as baselines. Part 1 = the splitting test, not loosened. Part 2 =
  split a group while more than 5% of it is farther than 1%, 2% or 4% from its average shape. Numbers only. No pass mark.
- **Impl, points the plan left open (Claude's choices, not approved).** Correction, 2026-12-22: this line first said the user
  had been told before coding. That was false. The code, tests and two pilots (1,500 and 4,000 plays) were done before the
  user was told. The full run is on hold until the user has answered:
  - Baselines stopped at the method's number of types: the group with the most weight outside the limit is split first; if
    no group breaks the rule and the number is not reached, the group with the largest summed squared gap is split next.
  - No smallest group size in part 2, as the rule is written. Tiny types are counted and reported.
  - Almost as close to a second type = second gap at most 1.25 x the first (1.1 x also shown).
  - Pages show the 40 largest types; all types are in types.csv. Part 2 runs whatever part 1 finds.
- **Impl, both parts:** 20 points, divided by path length, gap as in step 3 (as is or mirrored). Fitted without last
  segments and LB; positions weigh equally, also in the 5% rule. "Shuffled" = step 3's first shuffle.
- **Impl, part 1:** p1/typesplit.py unchanged (alpha 0.05 / tests in the tree, 1% and 10-player rule, consensus), on the
  shapes without z-scoring, so its distance is the step 3 gap. 100 random halvings in both directions = 200 trees per set,
  as in the 2026-12-21 design. mirror_kmeans and assign are replaced by compiled versions tested to give the same result.
- **Impl, part 2:** each split is mirrored 2-means (10 starts), seeded by the group's place in the tree, so the 1% types
  refine the 2% and 4% ones. Afterwards every segment, last ones and LB included, gets the type with the nearest average
  shape; mirrored = it matched that average flipped. Types are numbered by size, 1 = largest.
- **Impl, checks:**
  - Halves: 5 random halvings by player, stratified by position. Fit = share of the other half within the limit of its
    type, next to the same share for the half the types came from. Together = both halves' types sort all segments: ARI
    (0 = chance), and the share of pairs together in one sorting that are together in the other, next to chance; computed
    within position, then averaged. Baselines with a matched number are matched half by half.
  - Noise: step 2's 0.5x draw, same moments, as in step 3. Chance = two random segments sharing a type.
  - Routes: WR segments ending by the throw. For each, the other plays (other player, other game play) with a segment of
    its type: share on the same route, minus that share among all other plays. Segments whose type has no other play are
    left out and counted. Labels shuffled 10 times as a check.
  - 95% intervals resample players 1,000 times.

## 2026-12-22: path strategy, step 4, part 2 changed by the user, logged before running
- **User's choices, replacing the entry above where they differ:**
  - The 5% rule applies to all segments together. Keep splitting the group with the most weight outside the limit; stop once
    95% of all segments (positions weighted equally) are within the limit of their nearest average shape, checked after
    sorting every segment to its nearest average. No minimum group size.
  - Limits 2% and 4%. 1% is dropped. Baselines use the same splitting order. The other assumptions above are approved.
  - Gate: rerun the 1,500 and 4,000 play pilots. If the number of types for E at few grows by more than a quarter between
    them, at either limit, stop and show the user before the full run.
  - Added to the report: types at 1,500, 4,000 and all plays; one-segment types and types holding 90%; types with more than 5%
    of their own segments outside the limit, and the share of segments they hold; one group in part 1 is not proof.
- **Impl:** "all segments" = those used to make the types (no last segments, no LB). The group to split is picked from the
  groups the splitting made, by weight farther than the limit from the group's own average; ties go to the largest summed
  squared gap. Only the stop check and the final types use the nearest average. "Own segments outside" is counted after the
  final sorting, positions weighted equally. In the half-sample check each half stops by its own 95%. The order now depends
  on the limit, so the 2% types need not refine the 4% ones.
- The old-rule pilot (4,000 plays) is kept in out/reports/path/step4/pilot/old_rule/.
- **Pilots with the new rule (1,500 -> 4,000 plays), E at few:** 2%: 76 -> 96 types (+26.3%), 4%: 10 -> 10. The gate is over a
  quarter, so 2% trips it. Stopped before the full run; waiting for the user. One draw of plays per pilot size, so how much
  of the growth is chance is not known. Both reports are in out/reports/path/step4/pilot/1500/ and pilot/4000/.

## 2026-12-22: path strategy, step 4, part 2 back to the first rule, logged before running
- **User's choices:** the 5% is counted inside each group again: split a group while more than 5% of it (positions weighted
  equally) is outside the limit. No minimum group size. Limits 2% and 4%. Baselines as with the first rule. The stop for growth
  between pilots is removed; the growth is only reported. This replaces the overall 95% rule in the entry above.
- **Impl:** splitting code and order as in the first entry of today (group with most weight outside first; past the limit, the
  largest summed squared gap). Final type = nearest average, so the 5% may not hold exactly afterward.
- **Pilots kept:** pilot/overall_rule/1500 and 4000 (overall 95% rule), pilot/old_rule (first rule, 4,000 plays, with 1%).
  The first-rule 1,500 pilot was overwritten by the 4,000 one on the day, so both sizes are rerun with the first rule into
  pilot/1500 and pilot/4000, for the growth table.
- **Full run stopped by the user, 2026-12-22,** shortly after it started. No full results. The first-rule pilots are done
  (E at few, 1,500 -> 4,000 plays: 130 -> 240 types at 2%, 43 -> 63 at 4%), and all 190 tests pass. Side analysis: no code yet.
- **User's choice, 2026-12-22:** instead of the full run, one bigger pilot of 8,000 plays with the first rule and the same settings
  as the other pilots (5 halvings in part 1). Output: pilot/8000/. Logged before running.
- **8,000-play pilot done.** Part 1: one group everywhere. Types, E at few, 1,500 / 4,000 / 8,000 plays: 130 / 240 / 353 at 2%,
  43 / 63 / 96 at 4%. Side analysis: still no code; its open points are with the user.

## 2026-12-22: side analysis, comparing whole paths step by step, logged before the code was written or run
- **User's choices:** as in "Side analysis" in CLAUDE.md (updated today with the user's answers): two lists per pair (turned on
  the whole path; on the first 5 yd, repeated with 3 yd), exact-match lengths within 10% picked at random, WR route pairs up to
  the throw, closed paths and side as in step 3, PCA on both lists at 10 and 15 yd turned within the yards used, 10% cuts
  within position and similar shorter length, best stretch with the whole-stretch turn only, LB left out. No pass mark.
- **Impl, choices the plan leaves open (not approved by name):**
  - Points exactly every 0.1 yd, interpolated from the step 1 paths. Paths under 1 yd are left out and counted.
  - Flip with the first-5 or first-3 turn: each flip gets its own turn, and the one with the smaller average gap over the whole
    list is kept. Deciding it on the first yards alone would be a coin toss when both start straight.
  - Where they separate = the first yard where the gap passes 1 yd (2 yd also shown). 5 against 3 yd: the same pairs' two answers.
  - Similar shorter length for the 10% cuts = 10 equal-size bins within position.
  - A third WR set, different routes at any length, is only for the plot. PCA uses the random pairs, positions weighing equally.
  - PCA of best stretches: the spot found with the whole shorter path, then turned again on the yards used.
  - Clustering: S3.shapes in yards on the first 5, 10, 15 yd, 100 halvings, the test unchanged, LB left out.
  - 95% intervals resample players 500 times; a pair weighs the product of its two players' counts.
- **Side analysis run in full** (17,316 plays, 179,999 pairs, 82 s; pilot on 3,000 plays first; 13 tests pass). WR same route against
  different routes of similar lengths: average gap 0.34 and 0.41 yd (-0.08, 95% -0.10 to -0.05), same-route pair closer 56% of
  the time (computed from pairs.parquet afterward). 1 same-route pair had no match. Clustering: one group at 5, 10 and 15 yd.

## 2026-12-22: path strategy, step 4, full run, logged before running
- **User's choices:** all 17,316 plays, same settings as the 8,000-play pilot (first 5% rule inside each group, 2% and 4%), 100
  halvings in part 1, every method, level and baseline. Pilots kept. After the pilots the user picked C yards, few, 4% to move on.
- **Added to the report (user):** types, and types holding 90% of segments, at 1,500 / 4,000 / 8,000 / all plays; and for C yards,
  few, 4%, how well the full-run types match the 8,000-play types.
- **Impl:** pilot numbers are read from the pilots' saved reports. The match sorts the full run's C yards, few segments (no last
  segments, no LB) with both sets of average shapes: ARI and share of pairs kept together next to chance, computed within
  position and averaged, as in check 2. Shown for all segments, for plays that were in the 8,000 and for plays that were not,
  because the 8,000 plays are part of the full set and the players are mostly the same.
- **Full run done** (258 s). Part 1: one group everywhere, 200 trees each. C yards, few, 4%: 181 types, 18 hold 90% of segments; against
  the 8,000-play types ARI 0.77 (0.76 on plays not in the 8,000); two halves of the players 0.53. No setting was changed.

## 2026-12-22: path strategy, step 5 (understand the 181 types), logged before the code was written or run
- **User's choices:** step 5 in CLAUDE.md, updated today with the user's answers: bend and turning added; tiny against bigger at the same
  length, and at the same length and bend; best turn for both groups; gaps between types under both rules; raw-to-smoothed distance
  compared at similar bend and not called an error; bigger types beside tiny ones in the half-player check. Measurements only.
- **Second option (user):** the full-run types of D yards, few, 4% are copied to out/reports/path/step5/second_option/.
- **Impl, choices the plan leaves open (not approved by name):**
  - Saved types are read, never remade. Tiny = fewer than 10 players: 114 types, 398 segments.
  - Best turn = smallest average squared gap, about the start, as in the side analysis. Average shapes stay as saved.
  - Same length = within 5%; same bend = within 0.05 of the share lost. Every tiny segment is compared with the average of all its
    matches; tiny segments with no match are left out of that comparison and counted. 95% intervals resample players 500 times.
  - Gap to the closest bigger type: for a bigger type's segment, the closest bigger type other than its own.
  - Noise: draw 1 is the step 4 draw, 19 new ones. Noise gap = the noisy shape against the same segment's own shape.
  - Raw to smoothed: the largest and the middle distance over the frames from just before to just after the segment.
  - Half-player types are rebuilt with step 4's splits and seeds; their number is checked against step 4.
  - Random pairs: 500 per type, different players. Thirds: 200 random draws. Map: metric MDS on the current gaps.
- **Step 5 run** (130 s, 8 tests pass; run twice, the second time only to make the tiny types' dots visible on the map, same numbers).
  98 of the 114 tiny types have segments under 1.5 yd. Tiny types within 4% of a bigger type: 11 with the current turning rule, 21 with
  the best turn (bigger types: 57 and 62 of 67). No type was changed.
- **Second option saved:** D yards, few, 4%, from the step 4 full run (125 types), in out/reports/path/step5/second_option/. Not used.

## 2026-12-22: path strategy, step 5, added section: when the tiny segments happen and on what plays, logged before running
- **User's choices:** description only, no type changes. Frames each segment takes, with and without standing still; frames after
  the snap, before or after the throw; route (WR, TE), coverage assignment and team coverage (DB) against how common each is; pass or
  run and how the play ended. For tiny segments, bigger types' segments of the same length, and all bigger segments. Counts shown.
- **Impl, choices the request leaves open (not approved by name):**
  - Frames = 0.1 s steps from first reaching the segment's start to first reaching its end, so a play's segments add up to the whole
    play and a stop at a segment's start counts in that segment. Without standing still = minus the steps inside still runs.
  - Throw: the segment ends by the throw, the throw falls inside it, it starts after the throw, or the play has no throw.
  - Same length = within 5%, each tiny segment against the average of its matches, as in step 5. For routes and coverage the
    matches are also the same position. How common = share of that position's plays (clips) in the 17,316.
  - Chance check for the label tables: 10,000 random draws of the same number of plays from that position; how often the total
    difference from the common shares is at least as large. For pass results: draws with the same positions as the tiny segments.
  - pass_result, route, coverage from player_play.csv (as given: C, I, IN, S, R, or empty); how the clip ended from game_end.parquet.
- **Step 5, plays section run.** A guard caught a timing bug before any result was used (a boundary just past a stop spread the standing
  time over the next step); fixed, with a test. 6 tests pass. Tiny segments: 17 frames on average, 10 standing still; 191 of 398 are the
  first segment. Data limit: 30 of 17,316 clips have no pass result, so pass against run can't be compared. No type was changed.
- **Moving frames and fit (user's request, 2026-12-22), game half run** (`p1/pathcut_frames.py`, 2 tests pass; out/reports/path/step5/game_frames_fit.md).
  Added to the step 6 draft in CLAUDE.md. Combine half not run: combine paths have not been cut, and step 6 is not approved. Within 4%,
  types from other players: 78.9% under 6 moving frames, 91.2% at 6 to 10, 98.0% at 10 to 20, 98.9% over 20. Impl: 6 and 10 go in the
  higher group, 20 in "10 to 20"; last segments and LB left out; the shares count segments equally, not positions.

## 2026-12-22: path strategy, the user's decisions after step 5
- Keep all 181 types and mark the 114 tiny ones (the `tiny` mark in out/reports/path/step5/). No merging or dropping.
- The 1-yd minimum, the 4% limit and the turning rule stay. If the types are remade, the ideas are: 4% or a set number of yards,
  whichever is bigger, and the best turn instead of the 0.5-yd switch.
- Distances between types = the best-turn gaps.
- Step 6 is approved with additions (CLAUDE.md). Unclear points told to the user before coding; settings not logged until answered.

## 2026-12-22: path strategy, step 6 settings (combine paths and the 181 types), logged before running
- **User's settings:** the 13 points and the additions listed under step 6 in CLAUDE.md.
- **Impl, not approved by name:**
  - C yards, few, with the exact saved setting (step2/settings.json). Fit = share within 4%. "All" counts every segment equally.
  - Matched = each combine segment against the average of the game segments that match it (length within 5%, same position; with bend:
    also within 0.05). Rows with no match are left out and counted. 95% intervals resample players (300 draws), the same draw for
    combine and games, because they are mostly the same people.
  - Moving frames and the raw-to-smoothed distance (largest in the segment) are measured as in step 5.
  - Standing still at the start = a standing-still run that begins at the first frame.
  - Same drill: all pairs of reps from different players, every pair equal within a drill; positions average their drills equally.
    Closest match: each segment of either rep against the closest type in the other rep, averaged over both reps; "same type" = that
    type is somewhere in the other rep. Within 10% = the longer is at most 1.1 times the shorter; segments with no such partner are
    skipped. A rep with no segment to compare is skipped, but it counts for "same number of segments".
  - Types used: combine shares against game shares at the same position, and again at the same position and length. Types never used:
    also counted in 200 random draws of as many game segments with the same positions.
  - Farthest segments: finished ones, best-turn gap to the closest of the 181 types, at most one per rep, 24 per list.
  - **Changed after the first run:** drills that are hardly ever cut (FORTY_YARD_DASH, LINE_DRILL and others) had the same weight as full
    drills in the "same drill" averages, on 3 to 20 pairs. The averages now need at least 10 reps with a segment to compare at that
    position. These drills stay in the drill table. Nothing else changed.
- **Step 6 run** (46 s, 8 tests pass; games reproduce step 4's types and gaps exactly). Finished segments within 4%: combine 97.2%, games 98.1%,
  matched games 97.6%. Lowest against matched games: SCREEN_DRILL and FOUR_BAG_AGILITY_DRILL. Same type for the same drill 30.6%, other
  drills 9.1%. No type was made or changed. Stopped; the user judges next.

## 2026-12-22: path strategy, test of the turning rule (current rule against the best rotation), logged before the code was written or run
- **User's choices:** the pasted plan (three versions: 1 current, 2 the saved 181 averages re-sorted by best rotation, 3 types remade
  with the best rotation in splitting, averaging and sorting) with the points settled in review. Only the rotation changes. No saved
  type or output is replaced. No pass mark, no pick. "Rotate" is used for rotating a segment to compare shapes.
  - Part A tests rotating by the end point directly, not only the 0.5-yd switch; misfits before and after; loss by bend too.
  - Version 1 measured with the best rotation = its gap to the type it already has. Fit = half-player types the player didn't help make.
  - Yardstick for 1 against 3: versions 1 and 3 made again with 5 other random starts each.
  - Same number: versions 1 and 3 at 181 and at version 3's own number; for halves, the number the other version reached in that half.
  - 50 player resamples, the same draw for both, only for the difference between versions 1 and 3; a repeated player counts once for tiny.
  - Halves: step 4's 5 splits, all 5 shown. Shuffled lengths: step 4's shuffle, types made with each version's rotation, at the same
    limit and the same number; version 2 re-sorts version 1's shuffled types.
  - Drawings only: averages rotated so the end points right, by the farthest point if the end is within 0.5 yd at the middle length.
- **Impl, not approved by name:**
  - Splitting as in step 4 (same start seeds, 10 starts, same order and stop). Each round: closest average by best rotation, rotate each
    segment onto it (flipped if closer), average; stop when no segment changes group and no average moves more than 1e-9, at most 300 rounds.
  - Fit counts segments equally (step 6). Halves match, noise, second type and types holding 90% weigh positions equally (step 4).
  - Direct test of the end point: rotate segment and average by the same rule (the end always; the farthest point always; the current
    rule; the best rotation) and find the closest average. Also the angle between the current rotation and the best one.
  - Misfit = step 6's meaning (within 4% in under half of the sets). Gap before and after = averages over the same sets.
  - Resamples: players drawn within position; positions weigh equally again in every draw. Two sets of 95% intervals: step 4's 1,000 draws
    for game checks, step 6's 300 draws for fit and drills. Types are fixed in both.
  - Same drill: finished segments, step 6's rules, any length and within 10%.
  - **Added after seeing the first results (Claude's addition, not in the user's plan):** the same number of types is not the same detail. At 181
    types version 3 needs 56 types to hold 90% of segments, version 1 needs 18; at 112 it is 9 against 17. So version 3 is also stopped at
    the first number where as many types hold 90% as in version 1 (for halves, as in version 1's types from that half). Kept apart in the report.
- **Turning rule test run** (232 s in full, before the equal-detail column was added; every check that version 1 reproduces steps 4 to 6 passed; saved
  outputs unchanged). Version 1 / 2 / 3: types 181 / 181 / 112; types holding 90% 18 / 18 / 9; fit in games 98.1 / 99.3 / 98.5%, on the same measure
  98.8 / 99.3 / 98.5%; combine 97.2 / 99.0 / 98.2%; halves match 0.53 / 0.51 / 0.73; same type after noise 90.7 / 89.6 / 92.8%; WR routes
  +2.9 / +2.7 / +1.7. Version 3 at equal detail (124 types): 99.1%, 98.7%, 0.57, 89.7%, +3.4. The 0.5-yd switch is not the cause; rotating by the end
  point costs about 0.15% of length everywhere. Corrects step 6: FOUR_BAG_AGILITY_DRILL misfits are mainly shapes between types, just over 4%.
  - Fixed while building: two random starts reaching the same solution were told apart by rounding; now the first one is kept.
- No type was replaced. Stopped; the user decides.

## 2026-12-22: path strategy, how the 181, 112 and 124 types sort the same segments (overlap), logged before the project code was written or run
- **Trial numbers seen first:** before these settings were fixed, Claude ran a read-only trial and saw: how much of each type stays in one type of
  another version, 168 cores of 10+ players holding 95% of segments (unrelated versions: about 425 cores, 54%; only the 181 shuffled: about 366, 80%),
  4 of the 112 groups split into 16 pieces in the 124, 65% of next segments are last segments, 35 types of the 181 with 20+ players put at
  least half of their segments in one 112 type. No route, drill or next-segment result had been seen.
- **User's choices:** the pasted plan with points 1 to 16 of the review, plus: the joined gap is read only in the matched comparison (it contains the segment
  the types were made on); type-by-type results shuffled within position and again within position and similar length (length itself:
  within position only), too small pieces left out and said so; pairs without a match are described; 181 against 124 leads, 181 against 112 second with a
  reminder that the 112 is coarser. No pass mark, winner or recommendation. No saved type is changed.
- **Fixed settings**
  - Types: 181 with the current rule for sorting; 112, 124 and "re-sorted" (181 averages) with the best rotation. Every gap reported uses the best rotation.
  - Held-out pairs: step 4's 5 splits = 10 half-player sets per version (average 126, 89, 97 types). Both segments of a pair come from players with no part
    in the set. Same position, different players, different plays (games), longer at most 1.1 times the shorter. The saved types are shown beside, on all players.
  - Pair weights: every pair equal; and every segment equal (a pair counts 1/pairs of the one segment + 1/pairs of the other, within its group).
  - Matching: cells of set x position x gap (0.25 points wide) x average length (10% wide). Cell weight n1 n2 / (n1 + n2). A pair is unmatched if its cell
    has no pair of the other group. Balance after matching is shown.
  - Sets are pooled within position; positions count equally in totals. Routes: WR and TE separately, segments finished by the throw (step 4's rule).
  - Next segment: both finished, both last, one of each, apart. Its gap (% of length), difference in length (yd), and the joined gap (40 points, step 3).
  - 95%: 300 draws of players, types and matching cells fixed, a pair counts the product of its two players' counts.
  - 112 against 124: pairs the 124 keeps together against pairs it splits, among pairs together in the 112.
  - Part B: share of a segment's group still with it, positions weighted equally, itself left out; chance = weight of its type in the other version.
    Matched segments: each factor in thirds (position as is), highest against lowest third inside cells of all other factors.
  - Part C chance: 20 draws each of all three shuffled within position, only the 181 shuffled, and arbitrary slices (random segments as averages).
  - Type by type: pieces need 20+ players; 999 shuffles of blocks (one player's segments in one piece; also one length cell in the second version);
    measure = share of the variation the pieces explain, minus the same share for shuffled pieces. Next-segment gaps use at most 2,000 segments per group.
    Done for the 124 as well as the 112 (the plan names the 112; added because the 124 leads the report).
  - 124 with other random starts: stopped by its own rule, the first number where 18 types hold 90%.
- **Overlap run** (about 3 min; 13 tests pass). The turning test was rerun in full in a scratch folder: every line of its report and every table is the same.
  Saved files unchanged. Held-out types, pairs equal, matched, unless said otherwise.
  - Kept: 181 to 124 40.5% (chance 6.7), back 47.7% (9.4); 181 to 112 63.7% (19.4), back 31.3% (9.4); 181 to re-sorted 67.3%; other random starts 92% or more on average.
  - Cores with 10+ players: 168, 95.1% of segments; only the 181 shuffled 80.5%, arbitrary slices 70.6%; halves match 0.44.
  - 181 against 124: WR route +0.4 (-2.1 to +3.2), TE +1.8 (-7.3 to +10.3), drill -3.4 (-5.9 to -1.7). 181 against 112: WR +0.9 (-1.7 to +3.8), drill -0.5 (-4.0 to +2.4).
  - Together in both the 181 and 124 against neither: WR route +4.6 as is, 0.0 matched; drill +34 as is, -6.3 matched (not explained).
- **Added after seeing the first results (Claude's additions):** the "together in both against neither" comparison with its own matching; and a scratch check, not in the
  project, that also matched on bend, to test a guess about the drill result. It barely changed it (-3.3 and -6.0), so the guess was wrong.
- **Fixed after the first run:** "different pairs" in the matched tables counted pairs from before the matching. Averages without matching are now added up per two players (same results, faster).
- No type was changed and no version was picked. Stopped; the user judges next.

## 2026-12-22: path strategy, the 181 or the 124 (choose), logged before the code was written or run
- **Seen first:** a read-only count of repeats, routes, drills and segments per path, and the typical gap (4.6%) and length ratio (1.76) of random segments. No type result.
- **User's choices:** the pasted plan that replaces the first one. Whole paths, nothing stops at the throw. Rebuilding, the near-identical check, the skip cost and
  types + length are dropped. Players get types made without them: 10 player groups, 10 versions with one group left out and 45 with two. Repeats are a small side check.
  Report only, no recommendation. No saved type is changed.
- **Small choices (Claude):**
  - Player groups: only players who help make the types, dealt out at random within position, one after another over the 10 groups. Combine players who
    helped make none have no group: with a grouped player the one-left-out version is used, two such players get the saved sets (neither helped make them).
  - Types: seed 0 and each set's own method. The 124 method starts at its own 4% number and stops at the first number where as many types hold 90% as in the 181 method.
  - Match with the saved set: step 4's match (1 = the same) on all finished game segments.
  - Main paths have two or more segments, both paths of a pair. One-segment paths are compared among themselves, apart.
  - Drills: at least 30 reps, 10 at that position, and 10 of them with two or more segments there (leaves out the hardly cut ones).
  - Check 1: each path against its same-label and different-label partners; every path counts once; ties half. Check 2: 10 closest, ties shared out evenly.
  - "Same type" as a closeness: the larger share is closer. Numbers rounded to 6 decimals so equal scores tie.
  - Number and lengths only: each segment is matched with the one closest in length, both directions; average |log length ratio| plus |log ratio of the numbers|. In step 3: lengths in order.
  - Step 3: 5 different shuffles of one path of each pair, the same for both sets, results averaged. The kept-last version is compared with the real order on the same paths (three or more segments).
  - Random pairs for the scale: 200,000 pairs of segments (last ones too) of different players at the position, with types neither helped make.
  - Too small to read: under 50 paths or under 10 players.
  - Catch: the event pass_outcome_caught, or pass_outcome_touchdown (a catch in the end zone), in the player's own frames; a segment ending on that frame is "before". Interception plays are counted apart.
  - Repeats: paths with two or more segments. One vote per player and drill or route; the comparison is the same paths against other players on the same drill or route at the same position.
  - Saved matches: all combine pairs; for games all same-route pairs and as many random different-route pairs (every pair is scored, but saving all would be tens of millions of rows).
  - 95%: 300 draws of players within position, types fixed; both players of a pair count.
- **Results (choose), 2026-12-22** (`out/reports/path/choose/report.md`). The saved 181 and 124 were reproduced exactly; earlier files unchanged; 12 new tests pass. No recommendation.
  - Segments per path, one / two / three or more: games 9 / 52 / 39%, combine 22 / 27 / 51%.
  - Same label is closer (chance 50%), same type, 181 / 124: games 51.5 / 51.7 (+0.2, -0.0 to +0.5), combine 67.3 / 69.2 (+1.9, +1.2 to +2.6). Distance: games 51.7 / 51.8, combine 70.0 / 71.0 (+0.9, +0.4 to +1.5; leans toward the 124).
  - 10 closest, same type (chance 12%): games 14.7 / 15.1, combine 46.0 / 47.1 (+1.1, -0.5 to +2.9). DB goes the other way (62.2 / 58.1).
  - Real minus shuffled order, same type: games +1.6 / +2.1, combine +21.1 / +21.7; last kept in place +0.9 / +1.2 and +10.5 / +11.7.
  - Without types, check 1: shape gap 52.9 games, 79.7 combine; number and lengths only 54.0 and 84.3.
  - Repeats share a type more often than other players: combine +3.6 / +4.1 points; games unclear.
  - Versions: match with the saved set 0.80 / 0.79 with one group left out, 0.74 / 0.75 with two.
  - Added after seeing results: every remade version scored separately (combine check 1, same type: 124 minus 181 from -0.2 to +3.3, higher in 54 of 55). Changed: random ties in the closest-path drawing, chart title, a note on a small group.

## 2026-12-22: user's decision on the types
- **Keep the 181 types as they are, with the current rotation rule.** The re-sorted 181 will not be run on whole paths. The 124 stays saved, but testing it stops. No type or file was changed.
- **Turning:** 124 against 181: fit 99.1 / 98.1% in games and 98.7 / 97.2% in the combine; same drill, same type minus other drills 25.8 / 21.5 points; keep their type after noise 89.7 / 90.7%; almost as close to a second type 34.7 / 30.6%.
- **Overlap:** 54% of segments go to the 124 type that takes most of their 181 type (60% the other way). WR route difference unclear (181 minus 124: +0.4, -2.1 to +3.2).
- **Choose:** same label is closer, same type, 181 / 124: games 51.5 / 51.7%, combine 67.3 / 69.2% (chance 50%). Without types in the combine: shapes 79.7%, number and lengths 84.3%.

## 2026-12-22: speed layer, first look at the numbers (explore), logged before the code was written or run
- **User's request:** one vector per player, play and post-snap frame: [speed, acceleration]. Look only: no segments, cuts, types, grouping or scoring. No path file is changed.
- **Told the user before coding:** LB has 2 players, so 6 plays from different players can't be done there (3 plays from each instead); step 4's plays already leave out 20 plays
  that never move or have no usable path; plays with vendor glitches (s > 12, speed jump > 20 yd/s^2, position step > 1.5 yd, dis off by > 0.5 yd) were dropped when the plays were built.
- **Data:** the 17,316 development plays of step 4, LB included and marked (2 players). Frame 0 = the snap frame, as in the path layer. Ends at the play-ending event. Nothing is cut at the throw or catch.
- **Speed:** length of the S1 velocity (Savitzky-Golay, 5 frames, order 2) from x and y, with pre-snap frames in the smoothing. yd/s.
- **Acceleration:** (speed one frame later - speed one frame before) / 0.2 s; at the last frame, (last - the one before) / 0.1 s. yd/s^2, plus or minus.
- **End of the play:** cut before smoothing, as in the path layer, so S1 is one-sided on the last 2 frames. Side check: the same frames when the frames after the end are used in the smoothing.
- **Raw version (smoothing check only):** central differences of the raw x and y, then the same acceleration rule.
- **Small choices (Claude):** random plays: seed 0, 6 players per position, one play each. Density: bins of 0.25 yd/s and 0.5 yd/s^2, share of a position's frames in each bin, every frame counts the same inside a position,
  log color, same scales everywhere; "everyone" = the average of the 7 positions, LB included (a note says how much it changes without LB). By frame: percentiles 5, 25, 50, 75, 95, drawn while 50 or more plays are left
  (all frames are in the csv). Smoothing check: the first drawn play of each position except LB.
- **Impossible-looking (set before running):** speed over 12 yd/s (the project's glitch limit), acceleration over 12 (the project's flag) and over 20 yd/s^2 (the glitch limit) in either direction. Counted and shown, never removed.
- **Results (speed, explore), 2026-12-22** (`out/reports/speed/explore/report.md`; code `p1/speed.py`, `p1/speed_explore.py`, `tests/test_speed.py`). 969,417 vectors, 17,316 plays, 336 players. 6 new tests; all 271 pass; earlier files unchanged.
  - Middle speed WR 4.9, TE 4.3, DB 3.6, EDGE 3.2, DL 2.6, OL 1.9, LB 3.2 (2 players) yd/s. Acceleration, middle 90%, positions equal: -3.2 to +4.2 yd/s^2.
  - Middle acceleration peaks 3 to 10 frames after the snap (OL 2.2 to WR 4.8). The spread of acceleration narrows at high speed. The all-frames plots look like one connected cloud (looked at, not tested).
  - Impossible-looking: 1 frame over 12 yd/s, 24 over 12 yd/s^2, 8 of them over 20. 22 of the 24 are within 4 frames of a jump in the raw position. Raw y sticks at 53.17 yd (the sideline) in 70 frames of 26 plays.
  - Raw against S1, middle difference: speed 0.02 yd/s, acceleration 0.14 to 0.18 yd/s^2. Last frame of a play if later frames were used: 0.05 yd/s and 0.45 yd/s^2.
- **Added after seeing the first run (Claude):** the check of raw position jumps against the vendor's speed (a check only, no value uses it) and the count of y stuck at the sideline. Plot fixes: line color by share of the play, legend moved. The vectors are identical in both runs.
- Nothing was removed, cut, sorted or scored. Stopped; the user judges next.

## 2026-12-22: speed layer, three ways of cutting (cuts), logged before the code was written or run
- **User's request:** draw three ways of cutting a play, from speed and acceleration in `out/reports/speed/explore/vectors.parquet` only. No types, grouping or scoring. The user picks by looking. No recommendation.
  1. Set frames: every N frames. 2. Set change in speed: X% of his max away from the segment's first frame. 3. Acceleration crosses 0: where speed stops rising or falling, if it moves at least Y% of his max to the cuts on both sides.
- **Told the user before coding:** N is a whole number, so it can't hit a rate exactly: N is the one closest to 2 (or 4) cuts per 5.6 s, and X and Y are tuned to the rate that N gives.
  LB has 2 players, so it can't be in the segment drawings (different players, same number per position): 16 players from each of the other 6, 96 per drawing.
- **Small choices (Claude):**
  - His max = the highest speed in the play's saved frames (frame 0, the snap frame, included).
  - A cut is a frame. The segments on both sides share it. Length = frames from one cut to the next. The 3-frame minimum also holds for the last segment, so no cut falls in the last 2 frames.
  - Way 2: the first frame at least 3 frames after the segment's start where speed is X% or more away.
  - Way 3: the cut is the frame of the highest or lowest speed (the first frame if speed stays level there). Weak cuts are removed one at a time, smallest change in speed first: a cut next to the snap or the end goes alone,
    two neighboring cuts go together (a small rise and its fall). A segment under 3 frames is handled the same way.
  - Rate = a position's cuts divided by its seconds, then the average of the 6 positions without LB.
  - Disagree most: cuts of two ways match if they are within 3 frames, one to one. The score is the share of cuts without a match over the three pairs and both levels. Only plays with 2 or more cuts on average over the ways at the 4-cut level;
    ties go to the play with more unmatched cuts. Different players (LB: 2 plays from each), and never a play already drawn.
  - Segment drawings: the same 96 players in every drawing, one random segment each, last segments included and in another color. Seed 0.
  - Segment lengths in the table: positions equal, LB left out, finished and last segments apart.
- **Results (speed, cuts), 2026-12-22** (`out/reports/speed/cuts/report.md`; code `p1/speedcut.py`, `p1/speedcut_run.py`, `tests/test_speedcut.py`). 17,316 plays, 336 players. All 281 tests pass, 10 of them new; earlier files unchanged. No recommendation.
  - 2-cut level: every 21 frames, 44.9% and 9.3% of his max; all three 2.03 cuts per 5.6 s. 4-cut level: every 12 frames and 28.3%, both 3.95.
  - **Way 3 can't reach the 4-cut level:** 2.92 with Y at 0. There are 3.91 turns before the 3-frame minimum; at most 3.27 would fit under any way of removing the short ones.
  - Plays with no cuts, 2-cut level: 0.3 / 1.1 / 6.2%. Finished segments where speed only rises or only falls: 19 / 58 / 82%.
  - His max under 2 yd/s: 225 plays (180 are OL). His max in the last 2 frames: 1,908 plays (11.0%). None removed.
- **Fixed during the work:** the first run tuned way 2 from X = 0, which makes no cuts, and stopped there; it now starts at 1%. **Added after seeing the first results (Claude):** the most turns that fit, and the small "inside the finished segments" tables.
- Stopped; the user picks next.

## 2026-12-22: user's decision on the speed cuts
- **Kept: way 3 (acceleration crosses 0) at the 2-cut level.** Y stays at its saved value, 9.35% of his max (shown as 9.3% in the report). Set frames (21) stays as a baseline.
- **Dropped: way 2 (set change in speed) and the 4-cut level.** Their results are kept.

## 2026-12-22: speed layer, do the cuts hold up? (hold), logged before the code was written or run
- **User's request:** way 3 on all 17,316 development plays; change each play, cut again, see whether the same cuts come back. Noise at 0.5x and 1x; first 5 and 10 frames removed; last 5, last 10 and last third removed.
  Removals twice: his max from what is left, and from the full play. Within 2 frames (also 1 and 3), one to one. Random cuts beside it, set frames shown too. No types, no pass mark, no recommendation.
- **Told the user before coding:** LB has 2 players, so 2 random plays there, not 3 (32 drawn plays); the points on removing the start and the end below; set frames is perfect or terrible by design.
- **Small choices (Claude):**
  - Noise: the 1x model of p1/cutnoise.py on raw x and y, pre-snap frames included, one draw per play; 0.5x is the same draw at half size. Then S1, speed, his max and the cuts from scratch.
  - Start removed: the removed frames still help the smoothing, as pre-snap frames do, so speed is unchanged. End removed: x and y are shortened first, then speed is recomputed. Last third = round(frames / 3).
  - Scored: original cuts on a frame inside the part that is left. A cut under 3 frames from a new end can't be made again because of the 3-frame minimum; the main numbers include it, and a second number leaves it out.
  - Matching: as many pairs as possible, then the smallest total distance, done apart for 1, 2 and 3 frames. New cut = a cut on the changed play without a match within 2 frames.
  - How far: the move of the cuts that come back, and for every cut the distance to the nearest new cut.
  - Random cuts: as many as way 3 made on that changed play, on its frames, at least 3 apart and 3 from both ends, every placement equally likely, 20 draws, scored the same way.
  - Set frames: cut again every 21 frames from the first frame that is left.
  - Totals: each position's share, then the average of the 6 positions without LB. 95%: 500 draws of players within position.
  - Change in speed beside a cut = the smaller of its two sides (to the cut or end of the play before and after it) on the original play. Groups set before running: % of his max under 20, 20 to 40, 40 to 70, over 70;
    yd/s under 0.5, 0.5 to 1, 1 to 2, 2 to 4, over 4; his max under 2, 2 to 4, 4 to 6, 6 to 8, over 8 yd/s. In these splits every position weighs the same over all its cuts. Splits use his max from what is left.
  - Drawn "moves the most": the average, over the 7 changes, of the distance from each original cut to the nearest new cut, counted as 10 at most (10 if no cut is left). Plays with 2 or more cuts, without LB, one per player, none of the random players. Seed 1.
- **Results (speed, hold), 2026-12-22** (`out/reports/speed/hold/report.md`; code `p1/speedhold.py`, `p1/speedhold_run.py`, `tests/test_speedhold.py`). 17,316 plays, 336 players; the original cuts are identical to the saved ones. All 289 tests pass, 8 of them new; earlier files unchanged. No pass mark, no recommendation.
  - Come back within 2 frames (random 23 to 26%): noise 0.5x 95.4, 1x 90.4; first 5 / 10 frames removed 97.4 / 89.6; last 5 / 10 / third removed 89.4 / 86.0 / 83.4.
  - His max from the full play instead: within 0.1 points, except the last third (82.8 against 83.4).
  - Noise moves cuts (same frame 62% at 0.5x, 47% at 1x). Removals never move a cut that comes back; they lose the ones near the new start or end: 3 to 5 frames away 44 to 85% come back, 10 or more 97% or more.
  - Noise 1x, under 0.5 yd/s of change on the smaller side: 73%; 2 to 4 yd/s: 94%. New cuts at 1x: 15.5% of the cuts after the change.
  - Last third removed: WR 73, DL 92. First 10 removed: EDGE and DL 82, WR 96.
- **Fixed during the work:** a test showed random cuts could land 2 frames from the end; corrected before the first run. **Added after seeing the first results (Claude):** the table by distance to the new start or end.
- Stopped; the user judges next.

## 2026-12-22: speed layer, user's decision after the hold-up test
- **Way 3 stays as it is** (acceleration crosses 0, 9.35% of his max). Next: one set of types from speed and acceleration together, as a pilot.

## 2026-12-22: speed layer, types pilot, logged before the code was written or run
- **User's request:** each segment stretched to 20 points in time, speed (% of his max) and acceleration (yd/s^2), 40 numbers. A segment fits a type only if both root mean square gaps are within their limits: 10% with 1 yd/s^2, 15% with 1.5.
  Each gap divided by its own limit, equal weight, for splitting and for the nearest type. Path step 4's rule (split while more than 5% of a group, positions equal, doesn't fit). No flipping. Last segments and LB left out when making types, typed afterward and marked.
  4,000 and 8,000 plays. Splitting test first. Checks, comparisons and drawings as listed in the request. No recommendation, no names.
- **Told the user before coding:** both limit pairs have the same 10 to 1 balance, so they share one tree and differ only in where it stops; way 3 itself can make a gap between rises and falls, so the splitting test also runs on set frames and shuffled lengths;
  some of the random plays drawn are not in the 8,000 plays.
- **Small choices (Claude):**
  - Plays: path step 4's pilot samples (seed 0; the 4,000 are part of the 8,000). Splitting, starts, seeds, 5 player halvings, 100 halvings for the splitting test: as in path step 4.
  - Stretching: straight lines between frames, from the cut's frame to the next cut's frame, both ends included. Acceleration is the saved value at each frame, not recomputed from the stretched curve.
  - The combined gap = root of (speed gap / limit)^2 + (acceleration gap / limit)^2. Used for the nearest type and the second nearest. Fitting uses the two gaps apart.
  - Types are numbered from the largest down, after every segment has its nearest type.
  - Noise: the hold-up test's draws (0.5x is the same draw at half size); speed, acceleration and his max recomputed; same start and end frames.
  - Comparisons run on the 8,000 plays, each stopped at the number of types way 3 got for that limit pair (in the halves: the number each half got). Shuffled lengths: path's shuffle, one draw, last segment included in the shuffle.
  - Speed only and acceleration only: the types use only that half. The other half's average is taken over the type's own segments, to see how often both would fit.
  - WR routes: segments finished by the throw, compared with other players on other plays, as in path.
  - Sorted by position or by his max: how much of the variation the types explain (position as six yes/no columns), next to the same types with shuffled labels; his max also after taking out each position's average.
  - Tiny = under 10 players. Size of the speed change = |end - start|, in the hold-up test's groups.

## 2026-12-22: speed layer, types pilot, results (`out/reports/speed/types/report.md`)
- **Changed while running, results not affected:** the first run was stopped because putting the splitting test's trees together was slow. That step now uses packed bits, and a test checks it gives the same answer as the original. No path file was edited.
- **8,000 plays, 15,776 finished segments.** 10% with 1 yd/s^2 and 15% with 1.5 yd/s^2, in that order:
  - Types: 443 and 39 (4,000 plays: 331 and 48). Types holding 90%: 228 and 27. Types under 10 players: 145 (4.1% of segments) and 1 (0.0%).
  - Other half of the players, both limits: 96.5 and 98.0%. Match between halves: 0.38 and 0.59. Second type within 1.25x: 47.0 and 38.2%.
  - Same type after 0.5x noise: 84.2 and 93.4%. After 1x: 69.3 and 86.7%.
  - WR same type, same route: +6.3 (5.3 to 7.3) and +3.8 (3.2 to 4.5) points above chance.
- **Splitting test:** two groups in all 200 trees, speed going up and speed going down. No split inside them. Set frames also give two groups (slow start, fast start). Shuffled lengths give one.
- **Comparisons at the same number of types, both limits, other half:** set frames 81.4 and 87.0%, shuffled lengths 80.2 and 85.2%, speed only 75.8 and 90.6%, acceleration only 45.1 and 62.6%. On WR routes, speed only (+5.3, +3.9), acceleration only (+5.7, +4.2) and set frames (+6.5, +3.2) are close to way 3. Shuffled lengths are lower (+4.5, +2.0).
- **What types sort by:** starting speed and size of the change most; his max 32.5 and 14.7%; position 15.3 and 6.3%.
- **Small changes** land in tiny types less often than big ones. In yd/s, changes of 1 to 4 switch type most after noise.
- **Last segments** fit less well: 79.9 and 90.7%.
- **Checks:** all 299 tests pass, 10 of them new. A second run gave the same segment types. Earlier files in out/, p1/ and tests/ are unchanged. Drawings looked at.
- **Stopped here.** The user picks the limits, then the full run.

## 2026-12-22: speed layer, types pilot, a middle limit pair, logged before the code was written or run
- **User's request:** before picking limits, one more pair: 12.5% of max with 1.25 yd/s^2. Same plays (4,000 and 8,000), seeds and checks. No comparisons with set frames, shuffled lengths, speed only or acceleration only.
  All three pairs side by side, whether the count settles, the 40 largest types, where the segments of the 10 largest 15% types go, and the middle numbers on the same random plays. Saved in `out/reports/speed/types_mid/`. No recommendation, no full run.
- **Small choices (Claude):**
  - Same balance (10 to 1), so the middle pair is the same tree stopped in between. The splitting test doesn't depend on the limits, so it is not run again.
  - The two earlier pairs are worked out again next to the middle one, and the run stops if any segment's type or fit differs from the saved ones.
  - Does the count settle: the counts at 4,000 and 8,000 plays, and also the counts from the 5 player halvings already in the checks (each half has about half the plays). Those show how much the count moves with other players. No new sizes.
  - Where segments go: finished segments of the 8,000 plays, positions equal. One page per 15% type: the type, then its middle types from the largest share down, up to 9. The whole list is saved.

## 2026-12-22: speed layer, middle limit pair, results (`out/reports/speed/types_mid/report.md`)
- **12.5% with 1.25 yd/s^2, 8,000 plays:** 129 types (4,000 plays: 126). 69 hold 90% of segments. 23 have under 10 players and hold 0.7%.
  Other half of the players, both limits: 97.4%. Match between halves: 0.46. Second type within 1.25x: 45.2%. Same type after 0.5x noise: 88.7%, after 1x: 78.3%. WR same type, same route: +5.2 (4.2 to 6.2) points above chance. Last segments that fit: 87.2%.
- **Does it settle:** barely moves from 4,000 to 8,000 plays (126 to 129), while 10% grows (331 to 443) and 15% doesn't (48 to 39). But it runs from 99 to 137 between halves of the players on the 8,000 plays, so two sizes don't prove it has settled.
- **The 10 largest 15% types** each send 90% of their segments to 3 to 8 middle types. Not a clean split: some middle types take from several 15% types.
- **Checks:** the 10% and 15% pairs, worked out again, match the saved types exactly. All 302 tests pass, 3 of them new. A second run gave the same types. Earlier files in out/, p1/ and tests/ are unchanged. Drawings looked at.
- **Stopped here.** The user picks the limits. The full run has not been started.

## 2026-12-22: speed layer, the line for way 3, logged before the code was written or run
- **User's decision:** types are paused. The 9.35% came from matching a cut rate, so first measure how big the rises and falls are that tracking wobble makes by itself. No saved cuts or types change. No recommendation. Saved in `out/reports/speed/line/`.
- **Seen before writing this** (lengths and average curves only, no dips): tracking starts 9 or 10 frames before the snap, in the raw data too. 676 sprints, 356 players, about 51 frames, on a 1/30-yd grid (games: 0.01 yd). Average sprint speed: 9.2 yd/s at 15 yd, 9.7 at 20, 10.0 at 25, 10.35 at 35.
- **Told the user before coding:** standing still gives only about 0.6 s per play, so it can give the size of the wobble but not a share of plays; the noise model comes from still players too, so sources 1 and 3 are not independent, and the model may be too rough from frame to frame.
- **What counts as fake (all sources):** cut as normal. A rise or fall is real if the known speed moved the same way over the same frames by at least half as much. Drop the others, join neighbors that go the same way, count the changes of direction left = real cuts. Fake cuts = cuts found - real cuts.
  Known speed: standing still = level, sprint = only climbing, made plays = the flattened curve.
- **1. Standing still:** the path layer's rule (5 frames within 0.25 yd) on raw frames up to the snap. Only frames whose whole 5-frame smoothing window is inside the still run; at least 5 of them. His max = his max on that play. Size = the biggest rise or fall in the stretch.
  - **Match to the noise model:** a still player with the model at 0 to 1x (steps of 0.1), same frames. The multiple whose average biggest rise or fall equals the real one. Real shifting while set is included, so it is an upper limit.
- **2. Sprints:** climb = first frame at 3 yd/s to the first frame 20 yd from the start (the average curve still climbs clearly there). Near the top = from there to 2 frames before the end. The same stretches with a made sprint that only climbs, at 0 to 1x on the 1/30-yd grid: 0x shows what the grid does alone, and the multiple is found as in 1 (biggest fall).
  - A stretch is shorter than a play. Share of 5.6 s plays = 1 - (1 - share of stretches)^(5.6 s / average stretch length), which treats stretches as independent. Both shares are given.
- **3. Made plays:** all 17,316 plays. Large = way 3 with 20% and with 40% of his max. Between large turns: speed held between the two ends' speeds, then the closest curve that only rises or only falls (isotonic regression).
  Rebuilt by moving along the smoothed real path (cubic curve through the frames), so a frame sits where the new speed has brought him. Pre-snap frames keep their real speed. Noise: the project's model at 1x and the same draw at 0.5x, plus the multiple matched to standing still, and 0x to see what rebuilding and smoothing do alone. One draw per play, everything recomputed.
- **Lines tried:** 0.02 to 0.6 yd/s in steps of 0.02, then to 4 in steps of 0.05. 0.2 to 6% of his max in steps of 0.2, then to 40% in steps of 0.5. The line for 10, 5 and 1% = where the share, made to only fall as the line rises, reaches it. 500 draws of players within position. Six positions equal, LB apart.
- **Which unit is steadier:** the 5% line worked out apart for each group of his max (under 4, 4 to 6, 6 to 8, over 8 yd/s) and each position. The unit whose highest and lowest line are closer (as a ratio) is steadier.
- **Real plays with no line:** every change of direction of the speed curve; size = speed between two neighbors. Dip: is there a low point between two peaks on a log scale. Stay / go / new = same frame as today's cuts.
- **Drawings:** the first 3 plays per position of the 6 random plays used before. Each source has its own 5% line, so every source gets its own row of cuts instead of picking one.

### Changed after the first run of the line test (first results seen)
- **Made plays without any noise already have fake cuts:** at 0.3 yd/s, 5.3% of plays (large = 20%) and 16.0% (large = 40%). Flattening takes a player through a bend faster than he really ran it, and smoothing across the bend then lowers his speed. That is not tracking wobble.
  The count the user asked for is kept. Next to it, a second count, "noise alone": the known speed is that of the same made play rebuilt with no noise, so only what the noise adds is fake.
- **Bug fixed:** the plot of all rises and falls in % of his max stopped at 25%.
- **Low points between peaks** are listed only if at least 10% lower than the lower peak, because the first version listed ripples.
- **Added:** the noise multiple that matches standing still, by position. Wobble from tracking alone should not depend on position.

### 2026-12-22: speed layer, the line for way 3, results (`out/reports/speed/line/report.md`)
- **5% lines, noise alone (large 20 / 40%):** 0.5x noise 0.27 / 0.30 yd/s, 0.73x 0.38 / 0.42, 1x 0.51 / 0.57. In % of his max: 6.2 / 7.9, 8.6 / 11.2, 11.8 / 14.9. Sprints near the top: 0.30 yd/s, 3.0%.
- **5% lines, all fakes (as asked):** 0.5x 0.38 / 0.80 yd/s, 1x 0.57 / 0.88. The two choices of large disagree because of bends, not noise.
- **Can't give a line:** standing still (about 0.6 s per play) and the sprint climb (almost no fakes: 0.5% of 5.6 s plays at 0.1 yd/s).
- **How much of the noise model fits:** standing still 0.73x (0.70 to 0.75), from 0.38x (WR) to 0.95x (DL). Sprints near the top 0.22x (0.15 to 0.27). Upper limits, real movement included.
- **Unit:** yd/s is steadier across his max. Standing still 1.5 times against 4.6 in %. Made plays 1.04 to 1.14 against 2.4 to 3.0, partly built in by the noise model.
- **Today's 9.35%:** a fake cut from noise alone in about 1 to 3% of plays at 0.5x, 4 to 8% at 0.73x, 10 to 19% at 1x (read at 9.5%).
- **All rises and falls in real plays:** one smooth range, no dip, every position and both units.
- **Checks:** all 312 tests pass, 10 of them new. A second run gave the same fake cuts. Today's cuts worked out again equal the saved ones. Earlier files in out/, p1/ and tests/ are unchanged. Drawings looked at.
- **Stopped here.** The user picks the line. Types stay paused.

## 2026-12-22: speed layer, user's decision: the line for way 3 is 0.4 yd/s for every player
- Replaces 9.35% of his max. **Reason (user):** standing still shows wobble at 0.73x of the noise model, and a fake cut in 5% of plays at that level gives 0.38 to 0.42 yd/s. Everything else about way 3 stays. The old cuts and types are kept and marked as replaced (a REPLACED.md beside them; no result file is touched).

## 2026-12-22: speed layer, new cuts and the full run of types, logged before the code was written or run
- **User's request:** cut all 17,316 plays again and compare with the old cuts, with the 0.5x and 1x noise check. Then types with 12.5% and 1.25 yd/s^2 on 4,000, 8,000 and all plays, everything else as in the pilot. No comparisons with set frames, shuffled lengths, speed only or acceleration only. Saved in `out/reports/speed/types_full/`. No recommendation.
- **Small choices (Claude):**
  - A cut stays if the old and new rule cut on the same frame.
  - Noise check: the hold-up test's own draws, matching and random cuts. The old rule is worked out again next to the new one and must give the old report's numbers.
  - Types: same samples, seeds, halvings and splitting test as the pilot. The old middle pair is worked out again and must equal its saved types.
  - Gap together = root of (speed gap / 12.5)^2 + (acceleration gap / 1.25)^2, the gap the nearest type is chosen by. Used for the second closest type and between types too.
  - Types are numbered from the largest down. Numbers have nothing to do with the old types' numbers.
  - Tiny = under 10 players among the segments that made the types. Their drawings also show last segments and LB that got the type afterward, marked.
  - Jump in the tracked position = the first look's check: a raw step whose speed differs from the vendor's speed by over 3 yd/s (the vendor's speed is used for this check only), in the segment or within 2 frames of it, because smoothing reaches that far. y stuck at the sideline (53.17 yd) is reported apart. All other segments are shown beside it.
  - The random plays are the 42 of the earlier drawings, with the new cuts and the full run's types. All are in the full run.

## 2026-12-22: speed layer, new cuts and the full run of types, results (`out/reports/speed/types_full/report.md`)
- **Cuts (LB left out):** 34,194 old, 35,256 new. 33,181 stay (97.0%), 1,013 go, 2,075 are new. Per play 2.00 to 2.08 (WR 1.49 to 1.68, OL 2.31 to 2.14). Plays with no cuts: 6.2 to 4.7%.
- **Slowest players:** max under 2 yd/s (222 plays), the line is about 22% of his max, and cuts per play go from 2.68 to 1.94.
- **Noise check, back within 2 frames, old then new:** 0.5x 95.4 and 95.4%, 1x 90.4 and 90.2%.
- **Types at 4,000 / 8,000 / all plays:** 131 / 121 / 136. Holding 90%: 72 / 70 / 64. With 10 or more players: 106 / 106 / 111. Match between halves: 0.45 / 0.49 / 0.56.
- **All plays:** 97.7% of the other half's segments fit. Same type after 0.5x noise 89.7%, after 1x 79.9%. Second type within 1.25x: 44.5%. WR same type, same route +5.5 (4.9 to 6.0). Last segments that fit: 88.4%. Splitting test: the same two groups (speed going up, going down).
- **Types under 10 players:** 25, with 77 segments (0.25%). 17 of the 77 have a jump in the tracked position (22%), against 27 of the other 35,179 (0.08%). In 10 types every segment has one, in 11 none has.
- **Changed after the first run:** drawings only (acceleration scale on the page with the smallest types) and one sentence.
- **Checks:** all 317 tests pass, 5 of them new. Old cuts, old types and the old noise check were worked out again and match what is saved. A second run gave the same types. No test players. Earlier files in out/, p1/ and tests/ are unchanged. Four REPLACED.md notes were added beside the old results. Drawings looked at.
- **CLAUDE.md:** added a Speed layer section with the new line and its reason, and marked the older speed idea under Waiting.
- **Stopped here.** The user judges the types.

## 2026-12-22: speed layer, plays with no cuts, settings (written before running)
- User's request: look only at plays with no cuts, from the saved full run (`out/reports/speed/types_full/`). No cuts or types change.
- A play with no cuts has one segment, the whole play. It is saved as a last segment, so it didn't help make the types.
- Compared with: other last segments, finished segments, and finished first segments (added by Claude, because they also start at the snap).
- By position: count, share within both limits, types. Totals count the six positions equally. LB apart. Also fit by length in frames (under 10, 10 to 20, 20 to 30, 30 or more), and which limit is missed.
- Drawings: 12 plain random plays (seed 0) and the 12 with the largest gap together, LB left out, each with its type's average.
- `p1/speednocut.py` adds section 11 to report.md. Running `p1/speedfull_run.py` again would write the report without it, so run this after it.
- **Added after the first look (Claude):** play 99827 has no cut although his speed falls and rises by over 0.4 yd/s. Cause: a weak cut next to the snap or the end goes alone, so the change before it is then measured to the end itself, and can become weak too. Count the segments that hold a turn with at least 0.4 yd/s and 3 frames on both sides, in all four kinds of segments. Length groups: 30 or more is split into 30 to 39 and 40 or more, because these plays are long. Also fit by his max. No cuts change.

### 2026-12-22: speed layer, plays with no cuts, results (section 11 of `out/reports/speed/types_full/report.md`)
- 860 plays without LB (4.7%, positions equal), 12 for LB. Middle length 38 frames. Faster at the end than at the start: 96.6%.
- **Within both limits:** 88.7%, other last segments 88.3%, finished 98.0%. WR 95.9 against 83.2% for its other last segments, OL 80.8 against 95.8%. Max under 2 yd/s: 46.2% (26 plays).
- **Types:** 43 of 136 used, 18 hold 90%. Types 8, 2 and 15 hold 39%.
- **Side effect of way 3's rule:** a small change at the snap or the end removes the cut next to it, and the change before it is then measured to the end itself. Segments that hold a turn of at least 0.4 yd/s on both sides and got no cut there: 36 of 860 plays with no cuts, 139 of 16,336 other last segments, 55 of 35,256 finished ones. The rule and the cuts are unchanged. For the user to judge.
- **Checks:** all 320 tests pass, 3 new. The drawn curves give the saved gaps. A second run gave the same report and drawings. Among earlier files in out/, p1/ and tests/, only report.md changed, and only by the added section.
- **Stopped here.**

## 2026-12-22: speed layer, fixing way 3's side effect, settings (written before coding or running)
- **User's decision:** fix the side effect. The 0.4 yd/s line stays. This replaces "don't remake the 136 types", for this fix only. The 136 stay, marked as replaced. Saved in `out/reports/speed/types_fixed/`.
- **New rule:** go forward from the snap, tracking the highest and lowest speed so far. A high point becomes a cut once speed has dropped 0.4 yd/s or more below it, a low point once speed has risen 0.4 or more above it. Snap and end are never cuts. Small cuts aren't removed afterward.
- **Told the user before coding (nothing blocks):**
  1. Read literally, the first high or low could have under 0.4 before it, against the user's own check. So the first move of 0.4 only sets the direction, and the high or low it started from is not a cut.
  2. "0.4 on both sides" = the biggest change between the cut and the next cut, the snap or the end. Not the change to the snap or the end itself.
  3. 3-frame minimum: runs once, after the rule, on frames only. A cut under 3 frames from the snap or the end goes alone. Two cuts under 3 frames apart both go, the pair with the smallest change first, so segments still go up and down in turn. Count what it removes.
  4. The line test keeps its made plays exactly as they were (their large turns come from the old rule). Only the rule that cuts them changes.
- Ties: the first frame of a level high or low. Backward this gives the other end of a level stretch, so backward cuts count as the same if speed is level between them.
- **Line test:** same made plays, noise seeds, lines and count as in `line/`, 0.73x, both sizes of large. The old rule is run again and must give the saved 0.38 and 0.42. Outside 0.35 to 0.45 with either size: stop before the types.
  The count compares speed at the two ends of each segment. With the new rule the first and last segment can hold a big move and end near where they began, so a second count measures those two by their biggest move from the cut. Both are reported. The first is the one that decides.
- **Cuts:** stay = same frame. Noise check as in types_full.
- **Types:** 12.5% and 1.25 yd/s^2, all plays only, same seeds and checks. Next to the current 136, which are made again and must equal the saved ones.
- **New types against old, on segments with the same start, end and play that made the types in both runs:** pairs kept together by both (as for the halves), and the share of segments whose new type is their old type's partner. Partners = one to one, the pairing that keeps the most segments. Also the gap between partners.
- Section on plays with no cuts as before, now counted with the new cuts. plays.pdf: fixed spacing in place of the automatic one that squashed page 17.
- **Checks passed before the types (2026-12-22):** every turn found (second method agrees on all 17,316 plays), smallest side 0.4000, backward the same on 17,263 plays and the same apart from ties on 53. The 3-frame minimum removes 132 of 35,634 cuts (0.37%). 5% line at 0.73x: 0.390 (large 20%) and 0.435 yd/s (large 40%), old rule again 0.378 and 0.425. Inside 0.35 to 0.45, so the types go ahead.

### 2026-12-22: speed layer, fixing way 3's side effect, results (`out/reports/speed/types_fixed/report.md`)
- **Cuts (without LB):** 35,256 old, all stay. 246 new, 35,502 in all. 1.2% of plays change, OL most (2.1%). Plays with no cuts 860 to 823. Noise check, back within 2 frames, old then new: 0.5x 95.4 and 95.6%, 1x 90.2 and 90.5%.
- **Types:** 121 (136 before), 63 hold 90% (64), 16 under 10 players (25). Other half's segments fit 97.7% (97.7), halves match 0.56 (0.56), same type after 0.5x / 1x noise 89.5 / 79.6% (89.7 / 79.9), WR route +5.4 (+5.5), last segments fit 88.2% (88.4).
- **New against old on 35,207 finished segments that didn't change:** match 0.86, 88.1% in the partner type, 98.8% in a type whose average is within both limits of the old one's. 67 of 121 partners have almost the same average.
- **So the count isn't exact:** 246 more cuts moved it by 15. With half the players: 104 to 138.
- **Plays with no cuts:** 92.4% within both limits (88.7 before), OL 92.4 (80.8). None holds a turn of 0.4 on both sides anymore.
- **Code:** `p1/speedfix.py` (rule), `p1/speedfix_check.py`, `p1/speedfixed_run.py` (run the check first, the report uses its file). `p1/speednocut.py` can now take a folder; run as before it gives the same section in types_full.
- **Checks:** all 325 tests pass, 5 new. The old rule run again gives the saved 136 types, its noise check and its fake-cut lines. A second and third run gave the same types. No test players. Among earlier files in out/, p1/ and tests/, only `p1/speednocut.py` changed. Drawings looked at, page 17 fixed.
- **CLAUDE.md:** updated with the new rule and the 121 types. REPLACED.md added in types_full/.
- **Stopped here.** The user judges the types.

## 2026-12-23: speed layer, combine check of the 121 types, settings (written before running)
- **User:** keeps the 121 types and approves this check. No new types, no changes to the 121. Saved in `out/reports/speed/combine/`.
- **Seen before writing this:** all 2023 and 2024 combine reps are on the 1/30-yd grid. None of the 1,816 reps from 2025 are.
- **User's answers to four open choices:**
  1. Grid test on both the smoothed real plays and the made plays of the line test. Stop if either is over 5%.
  2. Added cut = a cut with no cut within 2 frames without the grid (one to one). Removed = the other way around.
  3. 2025 stays in the totals. Results are also shown for 2023-24 and 2025 apart.
  4. Same player: compared with pairs of different players who also did that drill twice or more, same position.
- **Part 0:** smoothed real = S1 positions of all 17,316 plays, put on the grid, then speed as always, against the same without the grid. Made plays = large turns at 20% and at 40% of his max (both count for the stop). Random grid offset per play, seed [20261225, uid]. Shares weigh the six positions equally. LB apart.
  Acceleration: difference per frame, and as a gap over the 20 points of each segment. Type change = closest of the 121 with and without the grid, same start and end frames.
- **From step 6:** five drill merges (left and right as one). Half-player types: step 4's 5 halvings, made again as in types_fixed, 5 of 10 sets for game players, all 10 for the others. Misfit = fits in under half of the sets used. Same drill: pairs of reps from different players, drills with 30 or more reps and 10 or more at the position, 10 or more reps with a segment to compare, drills and positions equal.
  Closest match and chance as there. Similar length = the longer has at most 1.1 times the frames of the shorter. 95% intervals resample players (300 draws for fit, 200 for drills). Standing start = a still run from the first frame. Farthest: at most one per rep. 6 random reps per drill from different players.
- **Kinds, never mixed:** finished, last (of reps with a cut), and reps with no cuts. Each is compared with the same kind in games, and in Part 2 with the same kind in the other rep.
- **Matched with games:** same position and kind, frames within 5% (or 1 frame), his max within 5%. 5% is step 6's length rule. Each combine segment against the average of its matches. Rows without a match are left out and counted.
- **Worst 24:** finished segments by combined gap to the 121 (step 6 used finished ones). A second page for last segments and reps with no cuts.
- **Same player:** drills with 10 or more players who did it twice or more at the position. Drills and positions equal.
- **Path numbers beside these:** step 6's same_drill.csv, ending with the same averages. Its distance is in % of length, ours in units of the limits, so only the same-type numbers compare directly.
- **Added by the user before anything was run:**
  - Of the plays that gain a cut, show how many have a truly new cut and how many only an old cut that moved by 3 or more frames. The stop still counts both.
    Moved = the added cut can be paired one to one with a removed cut of the same kind (high or low point), with no kept cut between them, closest first. The rest are truly new.
  - Cuts per rep, 2023-24 against 2025, inside the same drill and position (10 or more reps in both; cells equal), not only overall.
  - Same drill: also pairs with both reps from 2023-24, both from 2025, and one from each. Chance has the same mix of years.

### 2026-12-23: speed layer, combine check, Part 0 results: stopped (`out/reports/speed/combine/report.md`)
- **Plays that gain a cut on the 1/30-yd grid:** smoothed real 6.24%, made plays 3.24% (large 20%) and 5.53% (large 40%). Over 5%, so Parts 1 and 2 were not run.
- **Smoothed real plays:** 637 of the 1,105 have a truly new cut (3.55% of plays, positions equal), 468 only a moved one. 4.41% lose a cut. Cuts per play 2.09 to 2.11. OL 8.1%, DL 7.0%, the others 5.5 to 5.7%.
- **Acceleration:** gap over a finished segment 0.19 yd/s^2 in the middle, 0.28 at 95%. Type changes for 5.2% of finished segments, 6.9% of last ones and plays with no cuts.
- **Combine cuts:** 2.52 per rep, 24.9% with none. Same drill and position (60 pairs), 2025 has 0.23 fewer per rep than 2023-24 (0.17 to 0.30).
- One random grid offset per play. The settings above for Parts 1 and 2 stand, but are not coded or run.
- **Checks:** 328 tests, 3 new. Earlier files in out/, p1/ and tests/ unchanged. No test players. Drawing looked at.
- **Stopped here.** The user decides how to go on. The line and the smoothing are unchanged.

## 2026-12-23: speed layer, combine check, Parts 1 and 2 go ahead, with two checks first (logged before the full run)
- **User:** run Parts 1 and 2 as planned, with the grid's effect next to the results. Two checks first. Fit also for 2023-24 and 2025 apart. Chance pairs in Part 2 have the same mix of years as the same-drill pairs. The result to trust most is pairs with one rep from each.
- **Seen before writing this** (scratch look at raw steps): the 2023-24 positions look rounded one by one.
- **Check 1:** constant stretch = 5 or more steps in a row with the same dx and the same dy (raw, within 0.001 yd). Standing (no movement) and moving stretches are counted apart. Marked reps = a stretch of either kind.
  Test of how the data was made: take the 2025 reps, which are on no grid, and round (a) each position, (b) each step, to 1/30 yd. Compare the size of the 2nd and 4th differences of position and the share with a constant stretch to the real 2023-24 reps, over all drills and by drill.
  Part 0 is run again only if plain rounding doesn't look like the 2023-24 data.
- **Added by Claude:** the 2025 reps put on the grid (random offset, seed [20261226, rep]) are cut again and taken through Parts 1 and 2. That measures the grid on combine reps themselves. The raw game plays are put on the grid the same way for fit.
- **Check 2:** cells = drill and position with 10 or more reps in both. Per cell 2025 minus 2023-24, cells equal, 95% from drawing players again. Length in frames, distance (sum of smoothed steps), his max, speed at the first and last frame, begins standing still (step 6's rule), end speed in % of his max, cuts per rep, cuts per second.
- **Part 2, years:** all pairs: chance is the average of the three mixes, weighted by how many same-drill pairs each mix has. The three mixes use drills with 10 or more reps with something to compare in each of the two year groups.
- **Same player:** two reps of one player are always from the same year. So the pairs of different players come from the same year group too, weighted the same way.
- **With and without marked reps:** the main tables of Part 1 and Part 2.

### 2026-12-23: speed layer, combine check, results of the two checks and Parts 1 and 2 (`out/reports/speed/combine/report.md`)
- **Check 1:** 2023-24 looks like plain rounding of each position. Reps with a constant moving stretch: 10.0% (2023), 10.5% (2024), 0 (2025), 11.5% (2025 with positions rounded), 52.1% (2025 with steps rounded). 4th difference 2.46, 2.58, 0.76, 2.52, 1.43. Part 0 was not run again. The line drill has fewer (20 to 21%) than the rounded copy (32%). Games: 0.0 to 0.4% of plays per position (LB 1 of 120). 370 reps marked, nothing removed.
- Rep 756 (short shuttle, 2024) has no movement at all for 52 steps, in a long wait at the start. Kept.
- **Check 2** (60 drill and position pairs): 2025 minus 2023-24: cuts per rep -0.23, per second -0.012 (-0.021 to -0.004), frames -2.15, distance -0.72 yd, his max -0.02, begins standing still 26.2 against 34.6%, end speed the same. On the grid, 2025's difference is -0.20 per rep. The rest is not explained.
- **2025 reps put on the grid:** 7.0% gain a cut, 4.0% a truly new one, 4.9% lose one.
- **Part 1:** half-player types made again give 116 (104 to 138), 97.7%, 0.56. Game segments give exactly the saved types. Fit: finished 89.2% (matched 89.5 against 96.7% in games), last 83.4% (83.5 against 81.8%), no cuts 90.2% (only 316 of 1,321 matched). 2023-24 88.8%, 2025 90.1%. Without marked reps 89.3%.
  Finished misfits: 93% over acceleration only. In 88% of those over it, acceleration is stronger than in the type's average. Four drills (71 to 74% fit) hold 21% of segments and 54% of misfits. 16 of 121 types unused.
- **Part 2,** one rep from each year group, same drill against other drills: finished same type 23.5 and 5.8%, gap 1.34 and 2.36. Similar length 31.1 and 12.8%, 0.97 and 1.88. Last 31.3 and 7.6%. No cuts 59.8 and 14.7%. Same number of segments 55.2 and 16.0%. Inside a year group more alike (28.3 and 37.5%). 41 of 49 drill and position pairs clearly closer than chance.
  One player twice against two players: same type 29.3 and 27.0% (+2.3, -2.0 to +6.3), gap 1.35 and 1.49.
- **Changes while running:** the averages of same and other drills now use only drills that have both (differences unchanged). Two columns added to the misfits table after seeing the drawings: whether the acceleration is stronger than the type's average, and whether the segment ends faster than it starts.
- **Checks:** 337 tests, 9 new. Reruns give the same tables and drawings. Earlier files in out/, p1/ and tests/ unchanged, except the text of `speedcombine_grid.py`, and `report.md` in combine/, whose Part 0 page is now `part0_grid.md`. No test players. Drawings looked at.
- **Stopped here.** The user judges.

## 2026-12-23: speed layer, one shared set of types for games and combine, step 1 (logged before the full run)
- **User:** wants one shared base vocabulary for games and combine, and OK'd making a new set. The 121 stay saved and unchanged. Neither set is chosen until the user judges. Saved in `out/reports/speed/types_shared/`.
- **Repo:** clean before starting, one branch (main), no remote.
- **Step 1, settings** (chosen after a scratch look at the first frames):
  - Sudden slowdown at the start = average smoothed acceleration over the first 3 frames of -2 yd/s^2 or lower. Counts at -3 and -4 are also shown.
  - Check = the vendor's speed, only to compare, never as a value. Drop = the biggest fall within the first 9 frames, starting in the first 3. Ratio = the vendor's drop / ours.
  - Known slowdowns to compare with: 5,000 random game plays and all combine reps, cut at 8 random later moments each, so smoothing has the same kind of edge. Known real = the drop with all frames is at least 60% of the drop at the edge.
  - Real: ratio of 0.5 or more. Not real: under 0.25. In between: can't tell.

### 2026-12-23: shared types, step 1 result and settings for steps 2 and 3 (logged before running)
- **Step 1:** 45 of 5,344 reps begin with a sudden slowdown (0.84%): 11 real, 31 not real, 3 can't tell (reps 2472, 1573, 3294). 37 have a finished first segment without LB: 11 real, 23 not, 3 can't tell. The edge alone makes such a start in 0.27% (games) and 0.48% (combine) of random moments. At a rep's first frames the vendor's speed and the raw steps agree within about 0.3 yd/s in 95% of reps, so the vendor can be used to check there.
- **User's answers (asked before running):**
  1. The first segments of the 23 and the 3 are left out of making types, typed afterward and marked. The 11 real ones stay in.
  2. Stop rule when one side is small: split if over 5% of the side with 10 or more players doesn't fit, or over 5% of the whole group doesn't fit. If both are small, only the whole group counts.
  3. Hard burst = a finished segment that ends faster than it starts, is over 1.25 yd/s^2 with the 121, and has stronger acceleration (average size) than its type's average. Combine-made = over half of the type's weight in such bursts is from the combine.
  4. Mostly from games or from the combine = over half with the weights used to make the types, raw counts next to it. Step 1 reps: over half of all the type's segments. One drill: over half of its combine segments, in types mostly from the combine. No close match = the closest 121 average is over 12.5% or 1.25 yd/s^2.
- **Weights:** positions equal inside each side, then each side half. The 5% shares use these weights, inside a side too.
- **Halves:** all three sets are made again on the same halves: players of games and combine together, stratified by position (the game position if he has one), step 4's seed and first 5 halvings (10 halves). LB out. Segments are scored only with the sets their player didn't help make (5 of 10). The 121's half sets use only the game segments of the half. So its numbers differ a little from types_fixed, whose halves had game players only.
- **Noise:** the same draws as before (seed [20261223, play]), games only, 0.5x and 1x, cuts kept.
- **Same drill, same type:** the combine check's code with each set's own types and gaps. Combine reps only, finished, one rep from each year group.
- **Rest as in types_fixed and the combine check.** Position jumps stay in, as there.

### 2026-12-23: shared types, results (`out/reports/speed/types_shared/report.md`)
- **Types:** 121 (games only, exactly the saved ones), 205 (shared, new rule), 156 (plain 5% rule). From half the players: 116 (110 to 127), 187 (167 to 216), 142 (132 to 151). Hold 90% in games 63, 106, 87, in the combine 50, 90, 79. Under 10 players 16, 23, 9. Made from 35,502 game and 13,323 combine segments, 26 left out.
- **Fit on players who didn't make the types** (positions equal; 121, shared, plain): games finished 97.7, 98.7, 98.3, last 87.8, 91.0, 90.3, no cuts 90.5, 94.4, 91.9. Combine finished 89.7, 98.2, 97.6, last 84.1, 92.0, 90.9, no cuts 86.4, 94.3, 92.8.
- **Games-only types stopped at the shared set's number** (added by Claude): combine 92.9%, games 98.8%.
- **Four worst drills,** finished, 121 to shared: Teryl Austin 2 70.2 to 97.2, short shuttle 74.6 to 97.3, three-cone 75.8 to 95.6, front start wave 76.1 to 98.0. Short shuttle's last segments 17.0 to 71.9.
- **Games:** same type after 0.5x noise 89.5, 87.1, 87.6%, after 1x 79.6, 75.2, 76.7. Second type within 1.25x 44.6, 48.6, 47.7. Halves match 0.51, 0.51, 0.58. WR same type, same route +5.4, +6.3, +5.9 points.
- **Same drill,** one rep from each year group, finished: same type 23.5 and 5.8% (121), 19.4 and 4.1 (shared), 21.1 and 4.4 (plain). Gap 1.34 and 2.36, 1.43 and 2.48, 1.42 and 2.48. With half-player types on players who didn't make them: 4.8, 6.0 and 5.3 times chance.
- **Shared types:** 114 mostly from games, 91 mostly from the combine. 23 only games, 5 only combine. 18 with no close match in the 121 (14 mostly from the combine). 36 mostly from the combine and one drill. None mostly from slow-start reps.
- **Hard bursts:** 386 in games (370 plays, 15 of the segments with a position jump), 910 in the combine. 190 of the game ones land in types that combine bursts made. 63.7% of the 386 fit the shared types.
- **Checks:** 349 tests, 12 new. The 121 give the saved types for games and combine, and the combine check's numbers. Reruns give the same tables. No tracked earlier file changed. No test players. Drawings looked at.
- **Stopped here.** The user judges.

## 2026-12-23: plain-rule set (156 types), drawings (logged before running)
- **User:** draw the plain-rule set. No types are made or changed, and no set is chosen. Saved in `out/reports/speed/types_shared/plain/`.
- Same drawing code, random segments and example plays and reps as the shared set. Worst 24 = finished segments that made the types, by combined gap, at most one per play or rep, as there.
- Types under 10 players: players among the segments that made the type. Drawn: every segment with the type, also the ones typed afterward, marked. Jump = as before (a raw step over 3 yd/s off the vendor's speed, in the segment or within 2 frames).
- Short shuttle: last segments over a limit with the full set, without LB. 12 random ones from different players (seed 0). Over by = the gap minus the limit.
- **Results** (`plain/report.md`): all 71,849 segments already had their type, both gaps and second closest type, and working them out again gives the same values. 9 types under 10 players, made by 27 segments (3 with a jump, and types 155 and 156 are one segment each, both with a jump, 156 from play 119206), 24 more typed afterward.
- **Short shuttle, last segments:** 51 of 183 don't fit, all on acceleration only, over by 0.16 yd/s^2 in the middle (0.01 to 1.58). Added by Claude: where the miss is. At the last point the player is still speeding up (middle 3.8 yd/s^2), the type's average is near 0, and the last quarter holds 63% of the squared gap in the middle.
- **Checks:** 353 tests, 4 new. Same 102 example plays and reps as before. No earlier result changed. No set is chosen. **Stopped here.** The user judges.

## 2026-12-23: the speed vocabulary is chosen: the 156 (user's decision)
- **The user chose the plain-rule set, 156 types** made from games and combine together, in `out/reports/speed/types_shared/`. The speed layer is resolved. Only the docs were changed.
- **Why:** they fit almost as well as the 205 (97.6 and 98.2% in the combine, 98.3 and 98.7% in games), and match better between two halves of the players (0.58 and 0.51).
- **Where:** `average_curves.npz` key `plain_rule`, `gaps_between_types_plain.csv`, `segment_types.parquet` columns ending in `_plain` (type: `type_plain`), `types_plain.csv`, drawings in `plain/`. The key `shared`, the columns ending in `_shared`, and `gaps_between_types.csv` and `types.csv` are the 205.
- **Kept for reference, not used:** the 121 (`types_fixed/`) and the 205.
- **Rules:** keep last segments apart from finished ones. Keep the 9 types under 10 players (143, 145, 149, 150, 152 to 156), marked as tiny. Use the gaps between types, not only same or different. Don't merge, drop or remake the 156 without the user's OK.
- **Still open:** play 119206.
