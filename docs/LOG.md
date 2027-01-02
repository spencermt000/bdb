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

## 2026-12-23: angle layer, first look at the numbers (explore), logged before the code was written or run
- **User's request:** direction, angle and rate of turn per player, play and post-snap frame. Look only: nothing is cut, sorted, removed, typed or scored. No path or speed file is changed. No setting is picked and nothing is recommended.
  Output `out/reports/angle/explore/`, code `p1/angle.py`, `p1/angle_explore.py`, tests `tests/test_angle.py`.
- **Checked and told the user before coding:** (1) 283 frames in 196 plays have a smoothed velocity of exactly 0, so they have no direction. Direction, angle and any rate that needs them are left blank and counted, never filled in.
  (2) The left-to-right flip alone already makes "same way as the offense" 90 for defenders. The mirror only swaps their two sides (0 with 180, and the sign of signed angle and signed rate). Done as written.
  (3) The shortest way around is at most 180 degrees, so rate can't read over 900 deg/s (1,800 on the last frame).
  `play_direction` is there for every play (right 8,844, left 8,472), is the same for everyone on a play, and agrees with the side the defense lines up on.
- **Data:** the 17,316 development plays of the speed explore. Frame 0 = the snap, to the play-ending event, nothing cut at throw or catch. LB included and marked (2 players).
- **Standardizing:** plays going left are flipped: x -> 120 - x, y -> 53.3 - y, direction + 180. Then defense (DB, EDGE, DL, LB) is mirrored over the long axis: y -> 53.3 - y, direction -> 180 - direction. 0 = toward +y, clockwise, 90 = toward +x. Plays flipped are reported by position.
- **Numbers:** direction (0 to 360) from the S1 velocity (Savitzky-Golay, 5 frames, order 2), pre-snap frames in the smoothing, play cut at its end before smoothing. Signed angle = direction - 90, from -180 to 180 (plus = clockwise from the offense's way).
  Angle = its size, 0 to 180. Rate of turn = (direction one frame later - one frame before) / 0.2 s, shortest way; last frame (last - one before) / 0.1 s; signed (plus = clockwise) and unsigned. Speed is joined from the speed layer.
  Vendor dir is used only in checks. Raw version (smoothing check only): central differences of raw x and y, same rules.
- **Impossible-looking (set before running):** unsigned rate over 360 and over 720 deg/s. Counted and shown, never removed. With how many are within 4 frames of a raw position jump (the speed explore's rule: raw step x 10 differs from vendor s by over 3 yd/s) and how many are under 1 yd/s.
- **Tables and plots:** as the user listed, mirroring the speed explore, with the same drawn plays (seed 0).
- **Small choices (Claude):** "rate of turn" in the plots is the signed one, except by frame, which uses unsigned as asked. Boxes of 5 degrees, 20 deg/s and 0.25 yd/s. Plots show rate from -360 to 360 deg/s so the middle can be seen; the share of frames outside is written on each density panel,
  and in single plays such frames get a triangle at the edge. Tables and csv use every value. "Everyone" = the 7 positions counted equally. The largest rates are drawn twice: over all frames, and over frames above 1 yd/s. The raw-to-smoothed differences are also given for frames over 1 yd/s.
- **Results (angle, explore), 2026-12-23** (`out/reports/angle/explore/report.md`). 969,417 frames, 17,316 plays, 336 players. 12 new tests; all 365 pass; earlier files unchanged.
  - Flipped: 8,472 of 17,316 plays. No direction: 283 frames in 196 plays. No rate of turn: 760 frames.
  - Middle angle, all frames: WR 33, TE 49, DB 54, LB 80 (2 players), EDGE 119, DL 123, OL 123. EDGE, DL and OL start at 141 to 165 and turn around between about 2.5 and 4 s.
  - Unsigned rate, positions equal: middle 22 deg/s, 95% under 139 (all frames), 93 (over 1 yd/s), 71 (over 2 yd/s). Under 1 yd/s: 9% (WR) to 19% (OL) of frames. Under 2: 19% (WR) to 52% (OL).
  - Over 360 deg/s: 9,823 frames, 9,774 of them under 1 yd/s, 10 within 4 frames of a position jump. Over 720: 1,987, 1,986 and 3.
  - Against vendor dir, over 1 yd/s: middle size 0.7 degrees, 95% under 5.1. Over 30 degrees apart: 171 frames, 140 of them under 2 yd/s.
  - Last frame of a play if later frames were used: middle change 0.8 degrees and 6.5 deg/s.
- **Added after seeing the first run (Claude):** the table of rate by speed, and a plot fix where direction passes north. The vectors are identical in all runs.
- Nothing was cut, sorted, removed, typed or scored. Stopped; the user judges next.

## 2026-12-23: angle layer, explore, correction for defense (explore_v2), logged before the code was changed or run
- **User's correction:** defense (DB, EDGE, DL, LB) is turned around, so 0 = the way the defense goes (toward the offense's backfield) and 180 = straight back. Offense stays as it is. Look only: no cuts, types or scoring.
- **How:** plays going left are flipped as before (x -> 120 - x, y -> 53.3 - y, direction + 180). Then defense is turned half a turn (the same step again) instead of mirrored. So for defense direction + 180, angle = 180 - the first version's angle,
  and signed angle is worked out from the new direction by the same rule. The left/right swap is gone: plus is clockwise on the field for everyone, and the sign of defense's rate of turn is the opposite of the first version's.
- **Checked on every frame against the first version:** unsigned rate and speed don't change, offense doesn't change, defense angle = 180 - the old one, defense rate = minus the old one (a half turn between frames has no sign, so those are counted apart).
- **Output:** `out/reports/angle/explore_v2/`. The first version in `explore/` is kept as it is. Every table, plot and sentence using angle, signed angle or signed rate is redone. Everything else keeps its settings, with the same drawn plays.
- **New plot (user):** 6 random plays per position (seed 1) where speed drops under 1 yd/s and later goes back over 2 yd/s: the path on the field with the slow frames marked, next to angle, rate of turn and speed over time.
- **Small choices (Claude):** "drops under 1" needs an earlier frame after the snap at 1 yd/s or more, because most plays start slow and almost all would count otherwise. Slow frames = every frame under 1 yd/s, also at the start. 6 different players where possible (LB: 3 plays from each of 2).
  The path is the tracked x and y, turned so the player's own way is to the right. Each play has its own zoom, with a line every 5 yd.
- **Results (angle, explore_v2), 2026-12-23** (`out/reports/angle/explore_v2/report.md`; code `p1/angle_explore_v2.py`, `own_way` in `p1/angle.py`). 3 new tests; all 368 pass. The first version's files are untouched.
  - **Checked on all 969,417 frames:** speed identical, unsigned rate the same (largest change under 0.000001 deg/s), offense unchanged, defense angle = 180 - the old one, defense rate = minus the old one. 39 defense frames turn exactly half a circle, so their sign means nothing.
  - Middle angle, all frames: WR 33, TE 49, OL 123 (unchanged), DB 126, EDGE 61, DL 57, LB 100 (2 players).
  - For the first 2 s EDGE is at 15 to 33 and DL at 17 to 26, then both reach about 120 at 4 s and about 135 at 5 s. DB is at 122 to 147, then 108 at 4 s.
  - Speed drops under 1 yd/s and later goes over 2: DL 42.5% of plays, OL 36.5, EDGE 35.9, LB 35.0, DB 22.9, TE 16.5, WR 11.7. In all 42 drawn plays the fastest turn is on a slow frame.
- Nothing was cut, typed or scored. Stopped; the user judges next.

## 2026-12-23: angle layer, a second look: how much he turns (turning), logged before the code was written or run
- **User's request:** total and net turning, look only. Nothing is cut, typed, scored or removed. No path, speed or earlier angle file is changed. No setting is picked or recommended. Output `out/reports/angle/turning/`, code `p1/turning.py`, `p1/turning_run.py`, tests `tests/test_turning.py`.
- **Told the user before coding (all can be done as written):** (1) the 5,307 combine reps are the 5,344 development reps without the 37 LB reps. (2) A step of exactly half a turn has no side (30 in games, every frame counted). It takes the side he has turned to so far, or, if he hasn't turned yet, the side he turns to next,
  so that a mirrored path gives the same numbers. (3) Path segments start and end between frames, so the nearest frame is used. (4) Low and high in plot 6 depend on the slow-frame version, so all three are drawn.
- **Data:** games = 17,316 plays, direction, angle and speed from `out/reports/angle/explore_v2/vectors.parquet`, LB marked (2 players). Combine = 5,307 reps, direction and speed from x and y with S1, from the rep's first frame, drill names with the five merges. Combine has total and net only.
- **Step:** change in direction to the next frame, shortest way, signed. **Total** = sum of the sizes. **Net** = size of the sum of the signed steps (a loop is 360). **Start-to-now** (games) = shortest gap between the first direction and the current one, 0 to 180, and how often it differs from net by more than 5 degrees.
- **Each saved two ways:** running from the start, and trailing over 0.3, 0.5 and 1.0 s (3, 5, 10 steps back), blank until the window is full.
- **Three slow-frame versions, always side by side:** every frame; frames at 0.5 yd/s or faster; frames at 1 yd/s or faster. A stretch that isn't used counts as one step from the last used frame before it to the first used one after it. Frames with no direction are handled the same way. Under 2 used frames = no usable value.
- **Small choices (Claude):** during a slow stretch the values stay where they were, and the bridging step lands on the first used frame after it (also in a trailing window). By-frame plots use these held values, so plays don't drop in and out. Tables of trailing values and plots against speed or angle only use the frames the version uses.
  Averages over positions = six positions counted equally, LB shown apart. "By speed" compares trailing net / 0.5 s with the per-frame rate, both in deg/s. Low / high quarters are taken inside each position and version; example plays: seed 0, different players where possible.
- **Noise:** the existing AR(2) model at 0.5x and 1x on every play and rep, with the speed layer's seeds for games. Speed is worked out again from the noisy path, so slow frames can change too.
- **Overlap:** whole game plays: Spearman correlation, by position, of total and net with path length (path layer), path length minus straight line, frames, number of speed cuts. Finished game segments without LB: average angle (circle average of the used frames, then folded), total and net, all worked out inside the segment alone.
  Spread left inside a type = squared differences from the type's average as % of those from the average of all segments, positions equal; also with plain distances from the middle value, which a few huge values move less. Next to both: the same with the type numbers shuffled inside each position, because many small types lower the number by themselves.
- **Changed after seeing the first tables (Claude):** the by-speed table now measures both on exactly the same frames, so they can be compared. Added a table of the biggest single step per play (`near_half_turns.csv`). No other number changed.
- **Results (angle, turning), 2026-12-23** (`out/reports/angle/turning/report.md`; code `p1/turning.py`, `p1/turning_run.py`, `p1/turning_plots.py`). 24 new tests; all 392 pass. Three numbers in a row = every frame, 0.5 yd/s or faster, 1 yd/s or faster.
  - Games, six positions equally: middle total 215 / 197 / 182, middle net 126 / 121 / 115. Net is under half of total in 34 / 31 / 28% of plays. No usable value: 0 / 1 / 16 plays, 0 / 0 / 2 reps.
  - Net over 0.5 s is calmer than the frame-by-frame rate only under 0.5 yd/s (middle 119 against 206 deg/s). From 1 to 4 yd/s its high values are higher (95% from 1 to 2 yd/s: 226 against 172).
  - **Net is shaky when one step is near 180 degrees.** Short shuttle and three cone split into two clumps about 360 apart on net, with almost the same total. Games with a step over 150: 2.4 / 8.3 / 11.2% of plays, because a slow stretch becomes one step.
  - 0.5x noise moves net by over 30 degrees in 14.8 / 1.6 / 1.4% of plays, total in 19.5 / 2.4 / 1.5%.
  - Left inside the 181 path types: average angle 92%, total 66 to 73%, net 76 to 83%. Inside the 156 speed types: 83%, 63 to 71%, 79 to 82%. Shuffled types: 93 to 99%.
- Nothing was cut, typed, scored or removed. Stopped; the user judges next.

## 2026-12-23: angle layer, a third look: how sudden his turns are (sudden), logged before the code was written or run
- **User's request:** four versions of the rate of turn, look only. Nothing is cut, typed, scored or removed. No path, speed or earlier angle file is changed. No version is picked or recommended. No orientation. Output `out/reports/angle/sudden/`, code `p1/sudden.py`, `p1/sudden_run.py`, `p1/sudden_plots.py`, tests `tests/test_sudden.py`.
- **Data:** games = 17,316 plays, angle, rate of turn (unsigned) and speed as in `explore_v2/vectors.parquet`, LB marked. Combine = the turning round's 5,307 reps, rate made the same way from the rep's first frame, 2023-24 and 2025 apart, no angle.
- **Standing still (path layer's rule, on smoothed positions since the snap):** 5 or more frames in a row within 0.25 yd of the first of them. Direction there is filled evenly between the good frame before and after, shortest way, and held if one side has none. The rate is then made again. Everything is computed as is and filled. Slow frames that are not standing still are never filled.
- **Versions:** A = deg/s. B = A but at most 180, 360 or 720. C = % of his own highest on that play or rep, highest taken over every frame, over frames at 1 yd/s or faster (slower frames can pass 100%), and after topping out at 360. D = rank 0 to 100 among game frames in the same 0.25 yd/s speed band (bands under 1,000 frames are merged), against his own position and against six positions counted equally. Combine uses the second.
- **Told the user before coding (small choices, Claude):** (1) if he is still at the snap, frames before the snap are not used and the first good direction is held; a play with no good frame stays blank. (2) The standing-still rule can catch frames where he is arriving or leaving; they are filled as asked and counted. (3) "Counted equally" in D = every position has the same total weight over all frames, not inside each band.
  (4) Filled rates are ranked against filled rates; noisy values against the reference without noise. Combine speeds above the fastest game frame use the top band and are marked. (5) C is blank if a play never turns. (6) Plot 3 is drawn for both D references, as is and filled. (7) Made-up turns have no position: D is shown against all positions and as a range over the six.
  Also: equal values share the middle rank. Two standing-still stretches in a row are filled as one. A fill of exactly half a turn takes the side he was last turning to, else the side he turns to next.
- **Made-up turns:** 90 degrees at an even rate in 0.3, 0.5, 1.0 and 2.0 s, at 3 and 6 yd/s, straight before and after, 10 frames per second, S1. Tried with the turn starting at 10 places between two frames. The flattening is shown against the true rate, and split into what the smoothing does and what the two-frame difference does.
- **Noise:** the existing model at 0.5x and 1x, the same seeds as the turning round; standing still is found again on the noisy path.
- **Overlap:** finished game segments without LB, as in the turning round; highest and average of each version inside the segment; shuffled 20 times inside position.
- **Added after seeing the first run (Claude):** a table of the filled stretches (`filled_stretches.csv`), because filling turned out to spread out real turns too. No other number changed.
- **Results (angle, sudden), 2026-12-23** (`out/reports/angle/sudden/report.md`). 23 new tests. All 415 pass. The rate as is matches the first look on every frame.
  - Made-up 90 degree turns in 0.3 / 0.5 / 1.0 / 2.0 s: A reads 229 / 174 / 90 / 45 (true 300 / 180 / 90 / 45). C's highest is always 100. D reads 100 / 100 / 96 / 77 at 3 yd/s and 100 / 100 / 100 / 92 at 6.
  - A play's highest rate is under 1 yd/s in 63% of plays and on a standing-still frame in 46%. Filled: 34% under 1 yd/s, and the middle highest goes from 200 to 134 deg/s.
  - **Filling also spreads out real stop-and-turns:** 4,130 of the 4,874 filled stretches in the middle of a game play hold a turn of over 90 degrees. 49% of filled frames are at 0.5 yd/s or faster. It touches 9.8% of game frames and 62% of plays.
  - Nearly straight plays: middle highest A 104 (all plays 200), D 90 (96), C always 100.
  - 0.5x noise, highest per play: A moves by 25 deg/s in the middle and over 376 in the worst 5%, filled 7 and 101. D by 1 rank, and 6 to 8.
  - Left inside the 181 path types: average A 46%, highest A 70%, average D 68 to 69%. Inside the 156 speed types: 55, 61, 68 to 70%. Shuffled: 98 to 99%.
- Nothing was cut, typed, scored or removed. No version picked. Stopped; the user judges next.

## 2026-12-23: angle layer v1.0, part 1: where to cut, logged before the code was written or run
- **User's request:** two parts. Part 1 draws and measures three ways of cutting, then stops; the user picks the way and the level. Part 2 (types) only after that. No path, speed or earlier angle file is changed. No winner recommended. Output `out/reports/angle/v1/part1/`, code `p1/angle_cut.py`, `p1/angle_cut_run.py`, `p1/angle_cut_plots.py`, tests `tests/test_angle_cut.py`.
- **Curves (user, decided):** direction from x and y with S1; angle as in explore_v2; rate in deg/s, no side, topped out at 360, the rate before topping out saved too. Standing still at the snap (path layer's rule): the first good direction after it is held and the rate there is 0, marked. Later standing-still stretches: unchanged, marked, direction before and after saved. (P) Frames with no direction: filled evenly between their neighbors, marked.
- **(P) Three ways:** 1 = one turn per piece, a cut at the low point of the rate between two humps. 2 = straight and turning apart, a cut where the rate goes up through a line or back down through it. 3 = turning one way, a cut where he stops turning one way and starts turning the other.
- **(P) Lines:** set so each way averages 1, then 2, cuts per game play, WR, TE, DB, EDGE, DL and OL counted equally. The same line for the combine. Pieces are at least 3 frames.
- **How each line works (Claude, told the user before coding):** way 1: the rate has to rise by the line on both sides of the low point. Way 2: the line is the rate itself; two lines give the same number of cuts (about 2 or 135 deg/s for 1 cut, about 5 or 60 for 2), and the high one is used. Way 3: the speed layer's fixed rule on the running direction (left and right turning added with their sign): a cut once he has turned back by the line, in degrees.
  A probe before writing this showed that way 3 needs a line under 1 degree to reach 2 cuts.
- **Too close (Claude):** a cut under 3 frames from the snap or the end goes. Two cuts under 3 frames apart: ways 2 and 3 drop both, smallest change first, as the speed cuts do; way 1 keeps the lower low point. Way 2 cuts at the first frame on the new side of the line. An exact half turn takes the side he was last turning to, else the side he turns to next, so mirrored paths get the same cuts.
- **Drawings:** one page per play and level: three rows (ways), path, angle, rate, speed. Same random and slow-and-go plays, WR 283, 156309, 90332. 3 random reps each of the forty, short shuttle, three cone and 5 other drills (seed 0, drills with 3 or more reps). Drills show direction on the field instead of angle.
- **Noise:** existing model at 0.5x and 1x, same seeds as before, the whole curve made again. A cut comes back if a cut on the noisy play is within 2 frames, one to one. Random cuts: the same number as on the noisy play, at random, 3 frames apart (200 draws). Positions equal.
- **Speed and path cuts:** share of angle cuts within 2 frames of a speed cut (the 156 set's cuts) or a path cut (C yards, few), next to the same number of random cuts on the same play (200 draws).
- **Which way drills were recorded:** per drill (original names, because the merges join left and right versions) and 2023-24 / 2025: start x and y, direction over the first 1 yd traveled (path layer's yards, so standing still adds nothing), direction from the start to the farthest point, reps per way (nearest of +x, -x, +y, -y). 10 random reps per drill and year group drawn (seed 0). No rule is chosen.
- **Results (angle v1.0, part 1), 2026-12-23** (`out/reports/angle/v1/part1/report.md`). 24 new tests; all 439 pass. Away from the held and filled frames, the rate is the same as the first look's (905,119 frames).
  - Lines for 1 and 2 cuts per game play: way 1: 32.6 and 13.2 deg/s. Way 2: 134 and 62.7 deg/s. Way 3: 11.26 and 0.65 degrees (its limit without a line is about 2.1 cuts).
  - Plays with no cuts: 35 / 54 / 35% at 1 cut, 9 / 23 / 11% at 2 (ways 1 / 2 / 3). Finished pieces of 3 or 4 frames: 4 / 40 / 1% and 5 / 13 / 9%.
  - Cuts that come back with 0.5x noise: 75 / 94 / 92% at 1 cut, 82 / 94 / 89% at 2; random cuts 17 to 30%. 1x noise doubles way 1's number of cuts.
  - Near a speed cut: way 2 at 1 cut 68% (random 26%), every other case about the same as random. Near a path cut: way 2 31 and 23% (random 12%), the others about random.
  - Drills: in 69 of 99 drill and year groups, 90% or more of the reps have their farthest point the same way. Gauntlet, pass rush, line drill, back pedal and 90 degree break and front start wave run both ways. No rule for turning them was chosen.
- Nothing was typed or picked. Stopped; the user picks the way and the level before part 2.

## 2026-12-23: angle layer v1.0, part 2: making the types, logged before the code was written or run
- **User's pick after part 1:** way 3 (turning one way) at 1 cut per play, the 11.26 degree line. The combine stays out of the types for now.
- **User's change:** last pieces and plays with no cuts are used to make the types too, not only finished pieces. LB stays out and gets a type afterward. Finished, last and no-cut pieces are reported apart everywhere, with how many types are made up mostly of last or no-cut pieces. Everything else as written in the request.
- **As written:** 20 points per piece, angle and topped-out rate (P). The angle keeps its side inside a piece. Two pieces are compared as they are and with one mirrored, the closer counts (P). Angle gaps the shortest way around the circle, averages on the circle. Both limits must hold: 15 degrees and 20 deg/s, 20 and 30, 30 and 45 (P). Split a group while over 5% of it doesn't fit, positions equal (P). Types get numbers only.
- **Small choices (Claude), the first three told to the user before coding:** (1) average gap = root mean square over the 20 points, as for the speed types; the fit with the plain average is shown beside it. (2) About half of all pieces are last or no-cut, so types made mostly of them are counted next to the same count with the labels shuffled. (3) WR routes: finished pieces that end by the throw, as in the earlier layers; last and no-cut pieces apart, with how many run past the throw.
  (4) Pieces share their border frame, as in the speed layer. (5) The closest type is the one with the smallest gap when both gaps are divided by their limits and put together; when splitting, both count the same way. (6) The average on the circle is the point with the smallest summed squared short-way gap, found step by step from the group's own center. (7) Whole pieces are mirrored (angle side only; the rate has no side).
- **Checks:** 5 random halvings of the players, both directions, seeds as in the speed layer. Noise: same draws and same start and end frames as before, 0.5x and 1x. Second type within 1.1x and 1.25x. WR routes against chance, 95% range from 1,000 player draws.
- **Overlap:** share of the variation left inside types, next to shuffled types (5 shuffles). Inside the 181 path types and 156 speed types: angle (0 to 180) and rate at 20 points, and total turning. The reverse, inside the angle types: path shape at the same size, length in yards, share of the length lost to bending, speed (% of his max) and acceleration at 20 points. Path measures only for pieces of 1 yd or more.
- Output `out/reports/angle/v1/part2/`, code `p1/angle_types.py`, `p1/angle_types_run.py`, `p1/angle_types_plots.py`, tests `tests/test_angle_types.py`. No earlier file is changed.
- **Added after seeing the first run (Claude):** the run gave 8,695, 4,983 and 2,079 types, so a look at why: types by the piece's highest rate, types with only one of the two limits, types from finished pieces only, types from fewer pieces, and how much the rate gap grows when the same rate curve is moved by 1 of the 20 points. These only explain the number. No limit, rule or type was changed.
- **Results (angle v1.0, part 2), 2026-12-23** (`out/reports/angle/v1/part2/report.md`). 34,046 pieces (16,850 finished, 11,087 last, 6,109 no cuts), LB left out. 14 new tests; all 453 pass.
  - Types at 15° and 20 deg/s / 20° and 30 / 30° and 45: 8,695 / 4,983 / 2,079. Hold 90% of pieces: 4,730 / 2,290 / 736. Under 10 players: 8,281 / 4,587 / 1,647.
  - Fit with other players' types: 69 / 84 / 94%. Same type after 0.5x noise: 80 / 84 / 89%. Match between halves: 0.44 / 0.53 / 0.64.
  - **Why so many:** fast turns are short, high humps in the rate, and the same hump at a slightly different moment doesn't fit. At the widest limits, the 25% of pieces that pass 180 deg/s are spread over more than 1,400 types; the 28% that stay under 45 use 41. Finished pieces alone: 3,483 / 2,079 / 1,003 types. Only the angle: 2,528 / 1,231 / 359. The number doesn't settle with more pieces.
  - Over half last or no-cut pieces: 5,202 / 3,036 / 1,301 types (labels shuffled: 3,763 / 2,142 / 908).
  - WR routes, finished pieces ending by the throw: +7.1 / +6.2 / +3.8 points above chance.
  - Left inside the 181 path types: angle 93%, rate 65%, total turning 67%. Inside the 156 speed types: 83, 45, 64% (finished pieces; shuffled 99%).
- No pair of limits was picked and nothing was changed. Stopped; the user judges next.

## 2026-12-23: angle layer v1.0, part 2b: simpler types, logged before the code was written or run
- **User's request:** same pieces and cuts as part 2 (way 3, 11.26 degrees), nothing earlier changes, no winner recommended. Output `out/reports/angle/v1/part2b/`, code `p1/angle_types_b.py`, `p1/angle_types_b_run.py`, `p1/angle_types_b_plots.py`, tests `tests/test_angle_types_b.py`. Same splitting rule (over 5% of a group doesn't fit, positions equal). LB and the combine stay out.
- **A, three numbers per piece:** angle at the start with its side, how much he turned from start to end with its side, highest rate topped out at 360. A mirrored piece gets the same type. All three must be within limits. The rate is compared as a ratio, everything under 15 deg/s counts as 15. Limits (starting guesses): 20°, 20°, 1.35x / 30°, 30°, 1.5x / 40°, 40°, 1.75x.
- **B, the angle curve only:** 20 points, limits 20, 30 and 40 degrees. The highest rate is saved beside it.
- **Each made twice:** from finished pieces only, and from finished, last and no-cut pieces.
- **Saved beside every piece:** length in frames and yards, when the turn is fastest (0 to 100%), speed at that moment, whether it has a later standing-still stretch.
- **Checks:** those of part 2, plus the number of types from 2,000, 4,000, 8,000, 16,000 and all pieces; for A, the angle curve rebuilt from the three numbers against the real one; for B, how much the highest rate varies inside a type; drawings of the 20 most common types, and of 10 random pieces with a sudden turn next to their type's other pieces.
- **Small choices (Claude), the first five told to the user before coding:** (1) the amount turned is not on a circle (350 is not -10). (2) Rebuilt curve: one smooth hump in the rate (raised cosine) at the saved time, as high as the highest rate, its width set so the piece turns the right amount; needs the length in time. An even turn from start to end is shown beside it. (3) Sudden turn = highest rate 180 deg/s or more and 45 degrees or more turned; the same 10 finished pieces (seed 0) for every set. (4) For types from finished pieces only, last and no-cut pieces get a type afterward, reported apart. (5) 2,000 to 16,000 pieces: average of 3 random draws, smaller draws inside the bigger ones.
  (6) B's gap is the root mean square over the 20 points, as in part 2. (7) A's closest type: the three gaps divided by their limits, squared and added. Ratios are averaged as ratios (on a log scale). (8) Fastest moment: the highest rate before topping out, first one if tied. (9) Spread left inside the path and speed types is measured for the three numbers (sides dropped, rate on a log scale); the angle curve's is in part 2. (10) A table by highest rate is added, because fast turns were the problem in part 2.
- **Added after seeing the first run (Claude):** `p1/angle_types_b_noise.py`, which of A's three numbers moves under noise, because A's types changed much more often than B's. It changes no type. One noisy piece at 0.5x and 3 at 1x have no direction and are left out of the noise check, as in part 2.
- **Results (angle v1.0, part 2b), 2026-12-23** (`out/reports/angle/v1/part2b/report.md`). 11 new tests; all 464 pass. Order below: A at 20/20/1.35x, 30/30/1.5x, 40/40/1.75x, then B at 20, 30, 40 degrees.
  - Types from finished pieces: 703, 306, 148, 654, 234, 79. From all pieces: 927, 354, 169, 1,229, 357, 101.
  - Fit with other players' types (all pieces): 99, 99, 99, 96, 98, 99%. Same type after 0.5x noise: 57, 65, 73, 92, 94, 96%. Match between halves: 0.41, 0.51, 0.61, 0.71, 0.73, 0.74.
  - Growth from 16,000 to 34,046 pieces: +16, +10, +5, +41, +26, +16%. None stops growing.
  - A's types change under noise mostly because of the highest rate, most of all in pieces that never turn fast.
  - A's three numbers with the saved time rebuild the angle curve within 30 degrees for 89% of pieces (even turn 78%), sudden turns 73% (27%). Without the time: 74%.
  - B: 32, 35 and 40% of the variation in highest rate is left inside the types (finished pieces, types from finished pieces).
- Nothing was picked. Stopped; the user judges next.

## 2026-12-23: angle layer, is B just path? (against_path), logged before the code was written or run
- **User's request:** analysis only. No type is locked, changed or remade, except the simple label combinations in question 3. Nothing is recommended. Output `out/reports/angle/v1/against_path/`, code `p1/angle_path.py`, `p1/angle_path_run.py`, `p1/angle_path_plots.py`, tests `tests/test_angle_path.py`.
- **Types:** B = part 2b, 30 degrees, from all pieces (357). Path = the 181. Speed = the 156. Development game plays, LB out.
- **Same stretches, both ways:** B's pieces get their closest path type by the path layer's rules (its evenly spaced points, its turning, its closest average shape). Path's finished segments get their closest B type (20 points in time between their exact start and end). Both get their closest speed type (20 points of speed in % of his max on the play and of acceleration). Stretches under 1 yd are left out and counted. Check: the saved path, B and speed types must come back.
- **Questions (user):** 1 overlap of the labels. 2 the angle curve split into overall direction (straight line from start to end) and the turning left after it, by time and by yards. 3 predicting the angle curve for players not used, from path / path + direction in 30 degree steps / path + direction + speed / B. 4 where they disagree, with 12 random pairs of each drawn. 5 predicting WR route (stretches ending by the throw) and position. 6 what is left of the highest rate.
- **Small choices (Claude), logged before coding but not told to the user until the results:** (1) as under "same stretches". (2) Direction, left and right the same = 6 steps from 0 to 180. Beside it, 12 steps with the side measured against the side he bends to. (3) Curves are compared as is and mirrored, the closer counts, and averages are made the same way, as in B. (4) Next to shuffled labels (5 shuffles), the variation left for players not used (5 folds of players, split inside position). (5) Too few = under 5 stretches from the other players; then the next simpler label, last of all the average of everything. (6) For a pair with the same path type and different B types, both turned to the path type's side: one gets the other's direction, or the other's timing (yards against time), or both; does the B type then match? (7) B's label is made from the curve it predicts and from all players, so it has an edge in question 3.
  (8) A stretch that ends within 0.5 yd of its start takes its direction from its farthest point, as in the path layer. (9) Angle over yards = the angle at the moment he first reaches each yard, so standing still takes no room. (10) Pairs are always from different players of the same position, positions equal. (11) "Predicts, corrected" = the share of the uncertainty about one label that the other takes away, minus what shuffled labels take away (20 shuffles). (12) Route and position guess = the most common one with that label, 10 different splits of the players, 95% range from 1,000 player draws.
  (13) Highest-rate steps in question 5: 45, 90, 180, 360 deg/s. (14) Highest rate in question 6 in deg/s, and on a ratio scale with 15 deg/s as the floor beside it. (15) Slow = under 1 yd/s. Stop = a frame of the path layer's standing still inside the stretch. (16) Path pairs are also compared with the best possible turn, because the path layer's turning rule can split equal shapes.
- **Added after seeing the first run (Claude):** where path + direction still misses the angle curve (`where_it_misses.csv`): the predictions of question 3 by stop and amount turned, and two made-up cases beside them, path type with his exact direction, and path type with his exact direction and his real timing. They only explain the gap to B. Also fixed: label counts now count only labels that occur, and the timing swap in question 4 uses the finer curve (101 points) made for it.
- **Results (against_path, B's pieces / path's segments):** 31,883 / 24,042 stretches (2,163 of B's pieces under 1 yd left out, none of path's). All saved types come back. Full suite: 478 tests pass. Nothing locked, changed or recommended.
  - Same path type, different B type: giving one the other's direction makes the B types match in 66 / 47% of pairs. Timing alone 2 / 4%, only both together 10 / 13%, neither 23 / 37%.
  - Angle curve within 30 degrees, players not used: path 13 / 13%, + direction 70 / 68%, + direction with the side he bends to 83 / 83% (Claude's addition), + speed adds 0 to 1 point (many fall back), B 98 / 97% (B has an edge: its label comes from the same curve).
  - What path + direction still misses is mostly stretches with a stop (66 / 66% against B's 95 / 93%) and over 180 degrees of turning (34 / 9% against 89 / 80%).
  - Position right: B 40.3 / 40.3%, path + direction 35.7 / 36.9%. WR route: no clear difference between those two.
  - Highest rate left, players not used: path 50 / 70%, path + direction 51 / 69%, path + speed 43 / 43%, B 34 / 34%.
  - Same B type, different path type: shapes 4.4 / 4.8% of length apart (middle), over the path layer's 4% limit.
  - Report: `out/reports/angle/v1/against_path/report.md`. Not judged by the user yet.

## 2026-12-23: angle layer, is wobble at low speed a real problem? (turns/wobble), logged before the code was written or run
- **User's request:** describe and draw only. No cuts, no types, no fixes, no settled data changed, no fix or speed cutoff recommended. Output `out/reports/angle/turns/wobble/`, code `p1/wobble.py`, `p1/wobble_run.py`, `p1/wobble_plots.py`, tests `tests/test_wobble.py`.
- **As written:** settled v1.0 curves for games and combine, apart. Positions equal (WR, TE, DB, EDGE, DL, OL), LB apart. Frames held at the snap out of every count. Vendor dir only as a check. Speed from the same smoothed x and y. Speed steps 0.25 up to 2, then 0.5. Slow lines 0.5, 1 and 1.5 yd/s, 3 frames in a row over 2 yd/s within 10 frames on both sides. Groups 30 and 90 degrees. 4 + 4 random plays per position, 4 random forty reps, seed 0.
- **Small choices (Claude), told to the user before coding:** (1) The combine has no own way, so drawings show direction on the field. (2) The 37 LB combine reps aren't in the settled file and go through the same code. (3) Change at a frame = the step from the frame before into it, against speed at that frame; steps that touch the snap hold are out. (4) Before and after = the nearest 3 frames in a row over 2 yd/s, circle average. (5) Total inside = the steps into, inside and out of the slow stretch only, so a point can sit below the line; beside it, the total from the middle frame of "before" to the middle frame of "after". (6) Added: every qualifying stretch rebuilt with the same speeds, straight in and straight out with one turn of the same lasting size at its slowest frame, with 0, 0.5x and 1x noise and the same smoothing.
- **Small choices not told before coding:** (7) Steps that touch a frame with no direction (filled) are out of 1 and 2. (8) Made-up straight runs: true speeds 0 to 12 yd/s every 0.05, 40 runs of 56 frames each, random directions, 3 frames cut at each end, grouped by the speed measured after noise and smoothing, like the real frames. (9) Size of change is drawn on a log scale; the top speed step is 10 and over. (10) Where the vendor's dir comes from: compared with raw steps (into, out of, across the frame), our smoothing at the frame and one frame early or late, and longer windows (7, 9, 11 frames). Still = raw x and y don't move for 2 frames on either side, or the vendor's speed is 0. (11) Swings around and comes back = over 90 degrees extra; also shown with a lasting change under 30. (12) Going all the way round one way also counts as extra turning, so stretches whose signed change passes 180 are counted. (13) Before and after also tried with all frames of the nearest run over 2 yd/s.
- **Added after seeing the first run (Claude):** (a) Fixed: made-up frames with no direction (exactly still) blanked the wobble lines under 0.25 yd/s; they are now left out, also in the rebuilt stretches. (b) The combine by 2023-24 and 2025 in sections 1 and 2, because the 2023-24 positions look rounded. (c) The vendor's dir while he stands still at the snap, in its own row, since almost no other frames are still. It is in no other count. (d) How much of the turning under 1 yd/s lies in stretches that qualify. (e) For where the vendor's dir comes from: the gap that rounding positions to 0.01 yd would make by itself.
- **Added after seeing the drawings (Claude):** (f) How often our running total and the vendor's end over 180 degrees apart, because near zero speed the two can go around opposite ways, and how many of the swings turned mostly one way.
- **Results (wobble; games / combine), 2026-12-23** (`out/reports/angle/turns/wobble/report.md`). 12 new tests; all 490 pass. No earlier file changed, nothing committed, nothing recommended. Not judged by the user yet.
  - Over 90 degrees extra turning: 4.4 / 1.3% of qualifying slow stretches under 1 yd/s (127 plays, 0.8% / 26 reps, 0.5%). Rebuilt with one clean turn: 0.3 / 0.4% at 0.5x noise, 2.4 / 0.9% at 1x. 69 of the 127 in games turned over 180 degrees one way.
  - Only 17 / 28% of slow stretches qualify; they hold 38 / 51% of our turning under 1 yd/s.
  - Our running total and the vendor's end over 180 degrees apart in 0.9% of plays / 3.1% of reps. In all 179 such game plays he dropped under 0.5 yd/s.
  - Ours and the vendor's over 30 degrees apart: 27 / 36% of frames under 0.25 yd/s, 7 / 12% from 0.25 to 0.5, 2 / 3% from 0.5 to 0.75, at most 0.3% over 1.
  - Under 1 yd/s: 8.5 / 6.3% of frames, 28 / 32% of all turning.
  - The vendor's dir matches neither the raw nor the smoothed positions exactly, is never blank, and isn't held when he stands still.

## 2026-12-23: angle layer, ways to split a play into turns and holds (turns/cutting), logged before the code was written or run
- **User's request:** test 4 methods (slope changes, rate peaks, variance spikes, none) on made-up plays and real data. No types, no settled data changed, no method or setting locked. Output `out/reports/angle/turns/cutting/`, code `p1/turncut.py`, `p1/turncut_run.py`, `p1/turncut_plots.py`, tests `tests/test_turncut.py`.
- **Signals (user):** only angle, change of angle, signed running total, variance of the angle, after the snap hold. Speed never affects a cut. Mirrored = same cuts.
- **Papers read:** CPOP (Fearnhead and Grose): squared misfit plus a cost per cut, lines connected, solved exactly; the paper says larger costs are needed when noise carries over between frames. Potts 2018: spread (squared circular standard deviation, -2 ln R) over the play's average = spike; turns under a set size dropped. El-Gohary 2013: peak over 15 deg/s.
- **Settings tried.** 1: cost per cut 10, 30, 100, 300, 1000, 3000 degrees squared x turn line 10, 15, 20, 30, 45, 60, 90 deg/s. 2: high line 15, 20, 30, 45, 60, 90, 120, 180 x low line 5, 10, 15, 20, 30, 45 (low at most high). 3: window 3, 5, 7, 9, 11, 15 frames x line 2, 3, 5, 8, 12, 18, 25, 35 degrees of spread, or the play's average. The paper's own versions of 2 (15 and 5) and 3 (average, 30 degrees smallest size) shown beside.
- **Picking (Claude's choice):** the highest score = 2 x found / (real turns + turns given), both noise levels together, on the first half of the speed-curve players; scored on the other half. This is only to compare the methods, nothing is locked.
- **Found:** same side, overlapping, middles within 0.3 s or half the turn's length (the larger), and not longer than 3 times its length plus 0.5 s; one to one, closest overlap first. Invented = not matched and under half of it inside real turns. Split = two or more given turns, same side, at least half inside one real turn. Joined = one given turn covers at least half of two or more real turns. Other way around = a given turn placed right but with the other side.
- **Made-up plays:** 6,000, each at 0.5x and 1x noise. 0 to 4 turns equally often; sizes, lengths, holds and drift drawn evenly from the user's lists; speed curve from a random play long enough (position drawn evenly, six positions). Half of the plays with turns have one placed over the slowest moment. Turn shapes: even, humped (slow-fast-slow), or for 1 s and longer also a slow bend ending in a snap (60% of the size in the last 0.2 s). A turn counts as one turn whatever its shape. Direction before the snap is constant (5 frames, for the smoothing).
- **Turns of 10 deg/s or less** (15 degrees in 2 or 3 s, 30 in 3 s) are no faster than drift. They stay in, and scores are also given without them.
- **Method details:** 2: a change of side also ends a turn. 3: windows are cut short at the ends of a play; a spike of one frame gets one frame on each side. Size = running total at the end minus at the start.
- **Real data:** positions equal (six), LB apart. Come back within 0.2 s = same side, start and end both within 2 frames; beside it, found at all, and the same with the noisy turns of another random play of that position. Noise seeds as in the settled part 1.
- **Marking set:** 60 plays (10 per position, no LB, seed 60), drawn before anything else and left out of every number, drawing and speed curve here.
- **Added after seeing the first full run (Claude):** invented turns by speed, per minute of hold; turns found by speed at the same mix of sizes and lengths; a 95% range for the score differences (1,000 draws of the made-up plays). No setting or rule changed.
- **Results (2026-12-23), report in `out/reports/angle/turns/cutting/report.md`. Not judged by the user yet, nothing locked or committed.** Picked for the comparison: cost 300 and line 20; high 60 and low 15; window 7 and 8 degrees.
  - Made-up plays, score / found / invented per play: slope changes 77.0 / 74% / 0.30, rate peaks 67.0 / 73% / 0.71, variance spikes 77.3 / 72% / 0.19, no turns 0. Slope changes and variance spikes tie (gap 0.2, -0.5 to 1.0). All miss 15 degree turns and slow bends. 48 to 81% of invented turns touch a frame under 0.5 yd/s.
  - Forties: 0.71, 0.78 and 0.57 turns per rep, about 99% starting in the first second. So the "close to none" check isn't met at the picked settings.
  - Both ends back within 0.2 s: 81, 78 and 92% at 0.5x, 67, 60 and 83% at 1x. Turns per game play 1.7, 1.3 and 1.5.
  - Mirrored plays get the same turns in all 22,600. 60 plays to mark are drawn without cuts in `to_mark/`. Full suite: 525 tests pass.

## 2026-12-23: angle layer, every fitted line is its own piece (turns/pieces), logged before the code was written or run
- **User's request:** slope changes only, no turn line, no joining; every line between two cuts is a piece. Pick the cost again, describe the pieces on real plays, test if they hold anything path and speed types don't, drawings. No types, nothing locked, no settled data changed, no commit. The 60 plays in `to_mark/` stay out of everything. Output `out/reports/angle/turns/pieces/`, code `p1/pieces.py`, `p1/pieces_run.py`, `p1/pieces_plots.py`, tests `tests/test_pieces.py`.
- **Small choices (Claude), told to the user before coding:** (1) Real cuts in made-up plays = the start and end of every turn, and the corner inside "bend then snap", where the true slope really changes. Every other cut is invented, also inside a smooth turn; the best cost if those are forgiven is shown beside. (2) Costs 10, 20, 30, 50, 100, 150, 200, 300, 500, 1000, 2000, 3000. Picked by 2 x found / (real + given), both noise levels together, on the picking half. Low and high in the drawings = the costs nearest a tenth and ten times the picked one. (3) First movement = first frame after the snap hold, so every play's first piece is a "start" piece; start = begins at most 10 frames later. (4) Combine: no own way, so the angle is from his first direction, 0 to 180. (5) Unexplained = squared miss of predictions for players not used (5 folds of players, inside position) over the variation, on a ratio scale (log of slope + 15 deg/s, amount + 15 degrees, length, typical miss from the line + 1 degree) with plain units beside. (6) Too small = under 5 pieces from the other players, then the simpler label. (7) Natural groups: typesplit's test, plus the same data with middle slopes taken out to see if it would notice.
- **Small choices not told before coding:** (8) Found = one to one, closest first, within 2 frames. (9) A made-up turn becomes 2 or more pieces when at least 2 pieces have over half of themselves inside it; the extra ones = all but the one that turns the most. (10) Slope error = the piece covering most of the real stretch, against its average true slope, with the real side as plus. (11) Amount turned = the running total at the end minus the start, without side; the fitted line's is saved too. Variance = mean squared miss of the running total from the line over the piece's frames, degrees squared. (12) Noise on real plays: settled seeds; cuts one to one within 2 frames; chance = the same number of cuts at random places in the play. A piece's new slope = the noisy piece covering most of it; beside it, the noisy lines read at the piece's own start and end. (13) Path and speed segments include the last ones, or else the ends of plays would have no type. (14) Both types: the pair, then the path type, then nothing; beside it, path and speed added up (ridge), because pairs are thin. (15) Shuffled = labels dealt out at random within position, 20 times. (16) Noise share = how much of a piece's value is left when guessed from its own 0.5x noise copy. (17) Cuts near path or speed cuts: only cuts inside the play; chance = random places in the play, and beside it the path or speed cuts of another play at that position. (18) Positions equal, LB out of sections 3 and the totals.
- **Added after seeing the first full run (Claude), no setting changed:** the splitting test again on the combine without forties, because it found a gap there; and the predictions of section 3 on only the pieces that nearly match one path or speed segment (at least 70% shared), because a piece and a segment often have different borders.
- **Also added after the first run (Claude):** how slow he was in each slope group (`slope_and_low_speed.csv`), the splitting test by year group, and the amount turned at costs 50, 200 and 800 (both side checks, numbers only in the report text).
- **Results (pieces), 2026-12-23** (`out/reports/angle/turns/pieces/report.md`). Not judged by the user yet, nothing locked or committed.
  - Picked cost 200 (100 at 0.5x alone, 300 at 1x alone). Made-up plays: 68% of real cuts found, 1.17 invented per play against 4.3 real. Costs 100 to 300 score 69 to 70. A made-up turn becomes 2 or more pieces 18% of the time (even 3, humped 13, bend then snap 69).
  - Real plays: 4.6 pieces per game play and 5.8 per combine rep (3.1 and 4.1 without start pieces). Cuts back within 0.2 s: 92 / 86% in games, 92 / 87% in the combine (0.5x / 1x). Typical change of slope 3 and 6 deg/s on 31.
  - Slope is one smooth spread (0 of 6 tries). Only the combine without start pieces shows a gap for slope with length and with amount turned (6 of 6; 2025 alone 0 and 3 of 6).
  - Left unexplained by path and speed types together, games / combine: slope 77 / 72%, amount turned 82 / 76%, length 76 / 68%, variance 85 / 81%. Pieces that nearly match a path segment: path type leaves 25 / 20% of the amount turned. Angle cuts within 0.2 s of a path cut 16 / 16% (chance 11 / 15%), speed cut 32 / 38% (chance 22 / 26%).
  - Of pieces over 300 deg/s, 82 / 79% touch a frame under 0.5 yd/s.
  - Mirrored plays get the same cuts in all 22,600. Full suite: 537 tests pass.

## 2026-12-23: angle layer, do the pieces add anything useful to path and speed? (turns/useful), logged before the code was written or run
- **User's request:** five sets (types; + plain path and speed numbers; + angle pieces; + shuffled angle pieces; angle alone), five questions (WR route up to the throw, position, drill within position, own other half, combine to field), three versions of the pieces (all, without start, without pieces touching a frame under 0.5 yd/s). Angle helps only if set 3 beats 2 and 4. No types, nothing locked, no commit, 60 marked plays out. Output `out/reports/angle/turns/useful/`, code `p1/useful.py`, `p1/useful_run.py`, `p1/useful_plots.py`, tests `tests/test_useful.py`.
- **A problem with set 4 in questions 2 and 3, told to the user before coding:** shuffled inside the same position (and drill), the angle pieces still carry the answer (position, drill). So set 4 is run as asked, and beside it "4, fair": shuffled between all positions (question 2) and between drills at the same position (question 3). Both verdicts are reported.
- **Told to the user before coding:** (1) Verdicts: helps = both 95% ranges (3 minus 2, 3 minus 4) above 0. Doesn't help = the top of one of the ranges is under the smallest gain worth having, 1 point in questions 1 to 3 and 3 points in 4 and 5. Else can't tell. (2) Question 1: raw tracking is cut at the throw first, then path, speed and angle are cut and typed again. (3) The model is picked on a third of the players, looking only at sets 1 and 2.
- **Small choices not told before coding:** (4) Data = the settled 17,256 plays and 5,307 reps, LB out. (5) Per play and layer: number of pieces, is there a 1st / 2nd / 3rd, and for each value the middle, the highest and the first three. Types: how often each occurs and which is 1st, 2nd, 3rd; types in under 20 plays of a question are one group. (6) Values: path yards, bend, seconds; speed change (end minus start), seconds; angle slope, amount turned, length, variance, angle at start and end. Skewed ones on a ratio scale. Missing = the average. (7) Model for 1 to 3: logistic regression, strength picked on the sample out of 0.003, 0.01, 0.03, 0.1, 0.3, 1; one value for all three. 5 folds of whole players, 3 times. Check beside: a forest of 300 random trees. (8) Questions 4 and 5: a player's profile = the average over his plays, scaled by the spread between players at his position; distance = summed squared differences, either plain or weighted by how steady a number is (share of its spread between players that isn't play-to-play luck), picked on the sample. (9) Question 1: routes with at least 30 plays; share right; guess = most common. Question 2: positions equal. Question 3: drills with at least 30 reps and 10 at the position, one model per position, positions equal. (10) Question 4: games dealt at random into two halves with even numbers of plays, 10 times; players with 20 plays in both halves every time; both directions. Beside the top match: how often his own half is closer than another player's. (11) Question 5: combine numbers minus the average of that drill at that position; every pair of players is compared on the drills both ran (at least 3), at least 20 game plays; score = how often his combine profile is closer to his own game profile than to the other's, 50% is chance. Beside it: the right pairing against the swapped one. No start and end angles on either side. (12) Shuffles 3 times, averaged (10 in question 5). Ranges: 1,000 redraws of players, inside position. (13) Which numbers help: each angle number added alone to set 2, and taken away from set 3.
- **Picked on the sample (a third of the players, sets 1 and 2 only, angle never built in):** logistic regression strength 0.3; profiles weighted by how steady a number is. Fixed from here on (`picked.json`, `sample_models.csv`, `sample_profiles.csv`).
- **Added after seeing the full results (Claude), model and summaries unchanged:** nearly all of the gain came from the angle at the start and end, which is direction, and path and speed types hold no direction. So for questions 1, 2 and 4: set 2 plus the plain direction of every path segment (start to end, or to the farthest point when it ends within 0.5 yd of its start; 0 to 180 from his own way), then angle pieces on top, against the fair shuffle. And set 2 plus only the turning numbers (no start and end angle), against their shuffle. The start and end angle columns in question 3 were blank (zero) and count as not used.
- **Results** (`out/reports/angle/turns/useful/report.md`). Share right, set 2 to set 3: WR route 41.9 to 53.3% (+11.4, 9.8 to 13.0), position 53.8 to 67.2% (+13.4, 12.5 to 14.3), drill 94.4 to 94.5%, own other half 11.7 to 12.2% (+0.5, -0.8 to +1.7), combine to field 52.7 to 52.4% (50% is chance).
  - Angle helps for routes, and for position with the fair shuffle. It doesn't help for drills, for telling players apart (at most a small gain, WR +2.0) or for combine to field, where path and speed barely work either.
  - With set 4 as asked, angle loses by 1.1 (position) and 1.2 (drill), because shuffling inside a position or drill keeps the answer in.
  - Most of the gain is direction. After giving path segments a plain direction, angle pieces add 3.6 points for routes and 1.1 for position. The turning numbers alone add 2.1 and nothing.
  - Leaving out pieces under 0.5 yd/s changes little (+10.3 and +11.9). Without start pieces: +6.0 and +10.9.
  - The user has not judged it yet. 550 tests pass.

## 2026-12-23: angle layer, types from the pieces, a few versions (angle/types), logged before the code was written or run
- **User's request:** types say only how he turns. Two numbers, amount turned and slope; direction, length, variance, order and marks are saved beside a piece and never used to make or give a type. One shared set for games and combine. Limits: amount within 10, 15 or 20 degrees; slope within a factor of 1.25, 1.5 or 2, or 10 deg/s if wider; both must fit; all 9 pairs. A = the splitting rule (over 5% of a group doesn't fit; positions equal inside each side, sides half each, as the 156). B = a plain grid. Finished pieces only, LB out; cut-off pieces and LB typed afterward and marked. No version is chosen, nothing locked, no settled data changed, no commit. The 60 marked plays stay out. Output `out/reports/angle/types/`, code `p1/turntypes.py`, `p1/turntypes_run.py`, `p1/turntypes_plots.py`, tests `tests/test_turntypes.py`.
- **Choices told to the user before coding:** (1) A splits on a slope scale where 1 step = the limit: deg/s / 10 up to 10 / ln(factor), then ln(slope) / ln(factor). Amount / its limit. Fit is always checked with the exact rule in deg/s. (2) B starts at 0; amount squares are 2 limits wide; a slope square starts at e, its middle is the larger of e + 10 and e x factor, its end the larger of middle + 10 and middle x factor. Everything in a square fits its middle. A type = a square with at least one piece that made the types; a piece in an empty square gets the nearest type and is checked with the exact rule. (3) With and without start / slow pieces: the same types counted without them, and types made again without them. (4) Route and position test: types are made again for every fold from the pieces (games and combine) of all players who aren't predicted.
- **Not told before coding:** (5) A piece gets the type with the smallest combined gap (root of the summed squares of both scaled gaps), as for the 156. (6) Unseen players: 5 random halvings of the players inside position (seed 4), types from each half, scored on the other. (7) Match of halves: ARI over all finished pieces without LB, same 5 halvings. (8) Almost as close = second type within 1.25x of the nearest (1.1x beside), as before. (9) Noise = the saved noisy copies from turns/pieces: the noisy piece that covers most of the original. (10) More pieces: a random eighth, quarter and half of the plays and reps, 3 draws each. (11) Types are numbered by weight, 1 = most common. (12) Mostly slow = over half of its pieces touch a frame under 0.5 yd/s. (13) Route and position: same model, settings, folds and 1,000 redraws as turns/useful. Types enter as before: how many pieces, how often each type, and the 1st, 2nd, 3rd type. Extra comparisons: direction beside the pieces without types, and raw amount and slope only, to separate what the labels lose from what leaving out length and variance loses. (14) Path and speed types were still made from all players.
- **Added after the sample run (Claude), no rule changed:** A stopped at B's number of types for the same limits (as in path step 4), because A made more types than B at every pair. Largest weight outside first, going on past the 5% rule if needed.
- **Added after the full run (Claude):** noise split by whether the noisy piece has the same length within a frame, and the share that keeps its type by luck (`noise_and_length.csv`).
- **Results (2026-12-23), `out/reports/angle/types/report.md`. No version chosen, nothing locked or committed, not judged by the user yet.** 85,121 pieces made the types.
  - Types: A 156 (10°, x1.25) to 30 (20°, x2), B 107 to 27. Types holding 90%: A 62 to 14, B 36 to 8. New players' pieces that fit: A 98.7% or more, B 100% by design.
  - Keep their type after 0.5x / 1x noise: A 47 to 64 / 32 to 51%, B 59 to 75 / 46 to 64%. B is 8 to 12 points ahead at 0.5x at every pair. Noise moves 15 to 29% (0.5x) and 25 to 46% (1x) of game pieces past at least one limit.
  - Halves of the players: A 0.84 to 0.94, B 1.00 by design. Largest type: A 12 to 22%, B 25 to 30% of pieces. 11 to 43 types are mostly slow pieces (12 to 17% of pieces).
  - Route (path + speed 41.9, + direction 49.7, + raw angle 53.3): types only 50.1 to 51.3, with direction 52.2 to 53.4. Position (53.8, 66.6, 67.7): types only 65.4 to 66.6, with direction 66.5 to 67.5. A is never clearly ahead of B.

## 2026-12-23: angle layer, grid B at 15 degrees, x1.5: two checks before v1.0 (angle/v1_final), logged before the code was written or run
- **User's request:** check grid B, 15°, x1.5 first. (a) After 0.5x and 1x noise: share of pieces that keep their type, move to a touching type (corners count), or go farther, against luck, with and without slow pieces. (b) Move the borders by half a square in amount, slope and both: number of types, share that keep their type, route and position scores, 95% ranges. **Stop and tell the user before saving anything if** under 90% stay in the same or a touching type at 0.5x, or if moving the borders clearly changes the route or position score. If both pass, save v1.0.
- **What counts, decided before running:** (1) The 90% is over all finished pieces without LB, positions equal inside each side, games and combine half each, the same weights as for the types. (2) "Clearly changes" = the 95% range (1,000 redraws of players) of moved minus current leaves out 0, for any of the 3 moves, either question, with or without direction beside the types. That is 12 comparisons, so one can be off by luck; the size is reported too.
- **Choices:** (3) Half a square: the old middles become the borders and the old borders the middles, so every square still fits the exact rule. The first square is then half as wide. (4) Touching = row and column both differ by at most 1. A noisy piece in a square that isn't a type gets the nearest type, as before. (5) Luck = every piece gets the noisy type of a random other piece (same weights). (6) Noise copies, model, settings, folds and redraws as in angle/types; types made again for every fold without the predicted players. (7) Ranges for shares also from redrawing players inside position.
- Code `p1/turnv1.py`, `p1/turnv1_check.py`, tests `tests/test_turnv1.py`.
- **Results of the checks (2026-12-23), `out/reports/angle/v1_final/checks/`: both pass.** Same or touching type at 0.5x noise 93.9% (93.7 to 94.1; luck 40.6), same type 67.5%, farther 6.1%. At 1x 89.5, 55.2 and 10.5%. Without slow pieces 97.0% at 0.5x and 94.2% at 1x. Moving the borders: 0 of 12 score changes are clear, all between -0.44 and +0.24 points. Types 48 to 53. 2 to 4 points fewer pieces keep their type.
- **Saving v1.0, choices:** saved like the speed types: a table of types, their squares, gaps between types, and one table of pieces, plus code in `p1/`. `turnv1.cut_and_type` takes one play's tracking and gives its pieces. The save script runs it on every raw play and stops unless it equals the tested pieces. A piece in a square that isn't a type gets the nearest type and is marked. Distance between types = the larger of the row and column difference (1 = touching), with rows and columns apart beside it. "Tiny" = under 10 players, as in the other layers. "Mostly slow" = over half of its pieces touch a frame under 0.5 yd/s.
- **Decision (user, 2026-12-23): angle layer v1.0 = grid B, 15 degrees, x1.5, 48 types,** cut at slope changes (cost 200), shared by games and combine, left and right the same, same type numbers. The user's rule was to save it if both checks passed. Saved in `out/reports/angle/v1_final/` (`types.csv`, `types.npz`, `gaps_between_types.csv`, `pieces.parquet`, `grid.png`, `report.md`), code `p1/turnv1.py`, `p1/turnv1_check.py`, `p1/turnv1_save.py`. Not committed. Path and speed layers unchanged.
  - Reasons: as good as the splitting rule with fewer types and steadier; keeps what the raw numbers had when direction is beside it; both checks passed.
  - Known weaknesses: a third of pieces change their exact type at 0.5x noise; 89.5% same or touching at 1x; type 1 holds 28.5%; 19 types mostly slow; 8 tiny (41 to 48); borders are ours.
  - `cut_and_type` gives exactly the tested pieces and types on all 22,597 plays and reps (108,321 pieces).
- **Error found and fixed (Claude):** `turntypes_run.load` read wrong speeds for the 37 LB combine reps, which aren't in the saved curves, so 33 LB pieces had a wrong slow mark in `angle/types/pieces_typed.parquet`. LB was in no number. The code is fixed, the old file is left as it was, v1.0 is right.

## 2026-12-23: all three layers together (layers/together), logged before the code was written or run
- **User's request:** look at the 181 path types, 156 speed types and angle v1.0 (48) on the same plays: a synced viewer (#0), still pictures and how many cuts fall together (#1), what comes first, slowing down or turning (#2). Explore only. No new types or cuts, no layer changed, nothing locked, no commit. Development players only, the 60 plays in `to_mark/` stay out. Output `out/reports/layers/together/`, code `p1/together*.py`, tests `tests/test_together.py`.
- **Data:** the 17,316 plays of path step 4 without the 60 marked ones (17,256), and the 5,344 reps. LB is shown apart and is in no total. In totals the six positions count equally, games and combine apart.
- **Path cuts to frames:** the cut's frame is the first whole frame at which he has traveled that many yards (same yards as the path layer). A standing-still stretch is one point and adds no yards, so a cut never falls inside one, and the stop belongs to the piece in which he arrived there. Speed and angle cuts already are frames.
- **#1, moments:** go through a play's cuts in order; a moment starts at the first free cut and takes in every cut at most 2 frames after it (no chaining past that). Only cuts inside the play count: not the snap, the end, or the end of the hold where angle starts. Chance, main: the same number of cuts per layer at random different frames after the hold, layers independent, 200 draws. Beside it: each layer's cuts moved around the play together, which keeps their spacing.
- **#2, the exact rule** (frames, 10 per second; same time = 2 frames or less):
  1. Turns: angle pieces of v1.0 that turned 30 degrees or more. A = first frame, B = last frame. Main group: finished, not a start piece, not a slow piece. Start, slow, start and slow, and cut-off pieces apart.
  2. Slowdowns come from the settled speed cuts (line 0.4 yd/s). A slowdown runs from a high point (starts slowing) to the next low point (lowest). In the play's first segment the high is the fastest frame before the first low; in the last segment the low is the slowest frame after the last high. Play without cuts: its largest drop, if larger than its largest rise. Only drops of 0.4 yd/s or more.
  3. Speeding up again = the last frame within 0.1 yd/s of the lowest speed, before he is 0.4 yd/s above it. Blank if he never gets there.
  4. A slowdown belongs to a turn if it is still going within 2 frames of A or later (low >= A - 2) and starts no later than B + 2.
  5. Not usable: (a) it starts more than 2 frames after A and within 2 frames of B, before or after; (b) speed has fallen under 0.4 yd/s by B + 2; (c) it starts at the first frame of the play and A is at most frame 2.
  6. Of the usable ones, the one that gets slowest between A - 2 and B + 2 is the turn's slowdown. **Slowed before** = it starts more than 2 frames before A. **Slowed during** = it starts from 2 frames before A on. **Can't tell** = only slowdowns that aren't usable. **Never slowed** = none at all (so also: slowed under 0.4 yd/s, or was speeding up again more than 0.2 s before the turn).
  7. Shown beside, not in the rule: before split by whether the lowest point is at the start or later; during split by whether it starts with the turn (within 2 frames of A); never-slowed turns with a slowdown that ended up to 1 s before A; how the groups change if the last slowdown is used instead of the slowest.
- **#2, chance:** the same turn (same length) at every other place in the same play where it would get the same marks (start, slow, finished), averaged. That is the exact value of random placing. Ranges: 1,000 redraws of players inside position.
- **#2, smoothing check (Claude's addition):** smoothing over 5 frames cuts corners, which by itself lowers the computed speed in a sharp turn. So every main turn is also made up with constant speed (his speed going in, same amount and length, straight before and after) and run through the same steps. Any slowdown found there is fake.
- **#2, noise:** one 0.5x noisy copy of each play for all layers together (speed seed 20261223). The noisy turn = the noisy piece that covers the most of the real one. Lost if that piece turned under 30 degrees. Luck = the noisy group of a random other turn.
- **#2, routes:** WR turns that end by the throw. Turns still going at the throw are counted and left out.
- **Path delay:** for each path cut, the point of its segment where two straight lines recover the most path (the corner, as in method D) to the cut, in yards and seconds. Also how the shares in #1 change when path cuts are moved back to their corner. And from each main turn's start and end to the next path cut. This describes the cutting rule, not the player.
- **Plays:** the named five, 3 random per position from different players where possible (LB too, marked), one random rep each of the forty, short shuttle, three cone and gauntlet, seed 20261224. Then 6 random main turns per group (3 games, 3 combine, different players).
- **Added after the first full run (Claude), no rule changed:** the smoothing check a second time with a harder speed: the speed he had when he started slowing (never slowed: his fastest in the second before the turn). His speed going in is often already low, so the first version is too kind. A real drop counts as more than smoothing if it is at least 0.4 yd/s larger than the made-up one.
- **Also added after the first run (Claude), no rule changed:** a stricter chance. Fast turns happen at low speed, and low speed in mid-play mostly means he slowed down first. So each main turn is also compared with the same turn at places that don't overlap the real one and where he goes in at nearly the same speed (within 10% of his max). Turns with no such place are left out and counted.
- **Results (2026-12-23), `out/reports/layers/together/report.md`. Not judged by the user yet, nothing locked or committed.**
  - Every cut and type equals the saved files on all 17,256 plays and 5,344 reps. The viewer (54 plays) shows the same frame in every part on all 3,633 frames.
  - Moments cut by one layer: games 72.5% (chance 79.6), combine 69.4% (76.1). Two: 26.3 (19.2) and 29.2 (22.0). All three: 1.2 (1.2) and 1.4 (1.9).
  - Slowed before the turn: games 59.4% (chance 40.4), combine 57.6% (31.2). Over 101 deg/s 78 to 100% at every size (chance 32 to 55), from 45 to 101 deg/s 35 to 76%, under 45 deg/s 18 to 37%. In fast turns he starts slowing 0.5 to 1.1 s before and is slowest near the middle.
  - Equal-speed chance, 101 to 228 deg/s: 94.0% against 21.9% (games), 84.8% against 34.1% (combine). Over 513 deg/s chance is already 94 to 95%.
  - Keeps its group at 0.5x noise: 91.2 and 90.3% (luck 42 and 40%). Constant-speed made-up turns explain almost none of the real drops.
  - Path cuts come 0.7 s / 2.0 yd (games) and 0.6 s / 1.8 yd (combine) after the corner: the cutting rule, not the player.
  - Full suite: 592 tests pass.

## 2026-12-23: frame map, every frame by where he is in all three layers (layers/frame_map), logged before the code was written or run
- **User's request:** nine values per frame (type, relative position, log length for path, speed, angle) and six (no length); version A (labels: same or different) and B (coordinates from the saved distances between types); four runs. PCA, a UMAP picture, clusters with at least two methods, a test with the layers slid against each other, what the clusters mean, the map in the viewer. Explore only, nothing locked, no layer changed, no commit, 60 marked plays out. Output `out/reports/layers/frame_map/`, code `p1/framemap*.py`, tests `tests/test_framemap.py`.
- **Installed with the user's OK (2026-12-23):** umap-learn 0.6.1, pynndescent 0.8.2, tqdm 4.70.2, in `.venv` only.
- **Frames:** a frame belongs to the piece that started last (a cut's frame is the first frame of the new piece, as in the viewer). Relative position = (frame - first frame + 1) / frames in the piece. Length = natural log of the frames in the piece.
- **Usable frames** = no layer in its last piece (cut off by the end, also in the combine; a play without cuts in a layer has none). Only these build anything. All others are placed afterward with their false values and marked. Plays with no path piece (he never moves) can't be placed.
- **Held:** a 49th angle label. Its relative position and length are the average (0 after scaling), so they add no difference. In B it gets the average distance between two frames' angle types to every type.
- **Scaling:** type, position and length are each brought to variance 1, position and length are then multiplied by a weight (low 0.1, middle 1/3, high 1, as variance against type), and each layer is brought to the same total variance. Middle is used everywhere else.
- **A:** one column per type; two different types are always equally far apart. PCA for A = the version for labels (columns divided by the root of how common the type is, as in multiple correspondence and mixed data analysis); the plain version beside it.
- **B:** coordinates by classical scaling of the saved distances (path: best-turn gap; speed: `gap_together` of the 156; angle: squares apart), types weighted by how many frames they have. As many coordinates as hold 95% of the positive part. How well they keep the distances is reported over all type pairs and over random frame pairs.
- **Thinning and fitting sample:** one frame every 0.5 s per play with a random start, then the same number at random from each of the 12 cells (6 positions x games, combine). LB is placed but builds nothing.
- **Clusters, on the full values:** (1) k-means, 2 to 30 clusters. Number = the most clusters that two halves of the players still agree on (ARI 0.8 or more on average over 5 halvings; else the most agreed-on number). k-means always gives as many as asked, so the same curve is made on slid layers. (2) Ward's method at the same numbers. (3) HDBSCAN, which finds its own number and leaves frames out; smallest cluster 0.5, 1 and 2% of the sample, 1% shown. Clusters are numbered by size.
- **Noise:** the same 0.5x copy as in layers/together. The value at the same frame, sorted with the clean clusters. Only frames usable in both.
- **Slid layers:** inside the usable part of a play, path stays and speed and angle are each moved by a random number of frames, around the end. So every play keeps exactly the same values per layer. 3 draws. Short windows can't be slid far, so this test is mild. Beside it: a model that has to tell real frames from slid ones, on players it hasn't seen (50% = the combination holds nothing), for all frames and for frames where no layer is in its first piece (all layers start together at the snap).
- **What is a cluster made of:** share of each value's variance the clusters explain; share of its most common type per layer; how well the cluster can be guessed from one layer alone (players not seen).
- **What length adds:** how much of each layer's length is known from its own type, from all six values, and from the rest of the nine; how much the clusters change when that length is left out; and the slid test with six and nine.
- **2D map:** UMAP on 15,000 sample frames, 30 neighbors, minimum distance 0.1, seed 0. Every other frame goes to the average place of its 5 nearest sample frames, using only neighbors close on the map to the nearest one. Never used for clusters or numbers, except the jump on the map the user asked for (the jump in full values is beside it).
- **Order:** the next different cluster in the same play, usable frames only, against how common clusters are and against slid layers.
- **Changed after the small sample (Claude), before the full run:** HDBSCAN gets 12,000 random frames of the fitting sample (memory); every frame then joins its nearest one.
- **Added after the first full tables (Claude), before running it:** clusters look almost the same on slid layers, but a model tells real frames from slid ones 86 to 87% of the time. To say what links the layers (`p1/framemap_links.py`): (1) the real-or-slid model again with only two layers at a time, and with only types, only positions, only lengths; (2) each value of each layer guessed from the other two layers, on players not seen, real against slid. Both also on frames where no layer is in its first piece. (3) One layer alone guessing the cluster, on slid layers too.
- **Results (2026-12-23, `out/reports/layers/frame_map/report.md`):** 1,331,302 frames, 707,315 usable (47% have a layer cut off by the end). No separate groups: in B, HDBSCAN finds one cloud (89 and 85%) plus the held frames; in A, one group per common angle type. k-means: 6, 3, 9, 14 clusters (A6, A9, B6, B9), slices that explain little more than on slid layers (B9 56 against 49%). The layers are linked: real told from slid 87% (six) and 90% (nine), 86 and 87% without first pieces. Mostly timing (path position 53% known from the other two layers, 0% slid). Clearest order: slowing, sharp turn at low speed, going again. Length adds a little; angle length is 84% known from the six values. A cut moves him about 12 times a normal step with six and nine. Weak: the number 14, the angle coordinates (typical miss 22%), a mild slid test. 611 tests pass. Not judged by the user yet.

## 2026-12-23: frame map, round 2: the cut-off pieces (layers/frame_map_2), logged before the code was written or run
- **User's request:** use every frame from the snap to the end to build the map. Two fixes, both with types as coordinates: **count up** (type and log frames so far in each layer) and **fill in** (type, relative position, log length, with the length of a cut-off piece estimated). Old B9 beside them. Test both on finished pieces cut short, rebuild everything, slide farther, report frames used before, recovered now and all. Explore only, no fix picked, nothing locked, no commit, 60 marked plays out. Output `out/reports/layers/frame_map_2/`, code `p1/framemap2*.py`, tests `tests/test_framemap2.py`. Round 1 stays as it is and is only read.
- **Frames so far** = 1 at the first frame of a piece. **Fill in:** the middle (median) length of finished pieces of the same type that lasted at least as many frames as this one already has. Fewer than 20 such pieces: the next closest type is added, whole, until there are 20. None long enough anywhere: the length so far is used. Uncertainty: the 10 to 90% range of the same pieces. Pieces of games and combine together, each counts once, LB left out. Held frames as in round 1.
- **Cutting short on purpose:** the raw tracking of a play is ended at a random frame (3 per play, at least 6 frames kept) and all three layers are run again. So smoothing at the new end and cuts not found yet are part of the test. Counted when the piece he is in at that frame is finished in the full play. Lengths come from other players (5 parts). Right length = from the start found in the shortened play to the real end of the piece.
- **Matched to real cut-off pieces:** weights per layer so that games or combine, frames so far (1-2, 3-5, 6-10, 11-15, 16-20, 21-30, 31+) and the type shown (when at least 5 test pieces have it) are as common as in the real ones. Real ones: positions equal, games and combine half.
- **Same type**, or a **close type:** path gap at most 4%, speed within both limits (12.5% and 1.25 yd/s²), angle touching. Luck: the same for a random full type of the same layer.
- **Too short to trust:** below the first number of frames so far from which the type is the same or close at least half of the time, there and for every longer group. One number per layer, only a mark.
- **Known weakness, checked beside it:** long pieces are cut off more often, so finished pieces are too short a sample, and the test has the same slant. Beside the fill-in: the length from a survival estimate (Kaplan-Meier, which also counts cut-off pieces as "at least this long"), for real cut-off pieces. Not used on the map.
- **Rebuilding:** all frames (LB builds nothing), one per 0.5 s, 2,000 from each of the 12 cells, middle weights, same PCA, k-means (same rule for the number), Ward, HDBSCAN, UMAP and settings as round 1.
- **Slid layers:** speed and angle move by a random number of frames so that every two layers end up at least a quarter of the play apart (around the end). 3 draws. For "used before" and "recovered" the layers are slid only inside that part of the play, because otherwise a cut-off piece could end up where there never is one, and that alone would give it away. Parts under 8 frames are left out of those two tests. Beside every test: how well the three cut-off marks alone tell real from slid (never an input).
- **Late in the play:** share of recovered and of last-third frames in every cluster. New ground: how many frames lie farther from the nearest used-before frame of other players than 95% of used-before frames do.
- **Slow, turn, go:** old clusters 6, 10 and 11 are followed to the new cluster that holds most of their used-before frames; then the order real against slid.
- **Noise:** k-means and HDBSCAN, real and slid. **Jumps:** real and slid, 4,000 random plays.
- **Changed after seeing the cut-short test (Claude):** "too short to trust" now also asks for more than luck. Luck alone gives a close type 60% of the time for path and 65% for angle, so the 50% line alone said nothing there. Path goes from 11 to 16 frames; speed (31) and angle (3) stay. Also: 2,500 instead of 4,000 frames per cell in the real-or-slid and link tests, for time.
- **Changed after the first full tables (Claude):** in whole plays the three cut-off marks alone tell real from slid 75 to 85% of the time (50% inside the part used before), so part of that test was only about where the cut-off pieces are. Slid frames are now weighted so that every combination of marks is as common as in the real ones, in each of the 12 cells. The unbalanced numbers stay beside it. HDBSCAN's groups are looked at by what they are made of (`2_hdbscan_groups.csv`).
- **Results (2026-12-23, `out/reports/layers/frame_map_2/report.md`):** every frame is now used (old map: 0.9% of its frames from the last fifth of plays, new: 21%). The type of a cut-off piece is weak: same or close 67% for path (luck 60), 44% for speed (11), 82% for angle (65). Too short to trust below 16, 31 and 3 frames; 21% of frames are in such a piece. Fill in: length off by 1.29, 1.18 and 1.20 times, probably too short because finished pieces are the shorter ones; for path one typical length does as well. Picture mostly the same: one cloud in Fill in, dense spots of common types in Count up, links in recovered frames too (real told from slid 90 and 91%), slow-turn-go still there, late frames not new ground (4 and 5% far away, 5% by luck). 12 and 8 clusters, again a weak number. 619 tests pass. No fix picked; the user decides.

## 2026-12-23: layer 4, fixed 4-frame pieces (layers/fixed4), logged before the code was run
- **User's request:** cut every play and rep into back-to-back pieces of 4 moves (5 frames), describe each with 11 numbers, make one shared set of types for games and combine in two versions (A, B) and three limits (0.5, 0.75, 1.0). Build and check only: no meaning, no set chosen, nothing locked, no commit. Development players, 60 marked plays out. Output `out/reports/layers/fixed4/`, code `p1/fixed4*.py`, tests `tests/test_fixed4.py`. The older fixed-length work and layers 1 to 3 are not changed. Plan approved by the user, with two added checks (below).
- **Pieces:** same plays and reps as layers/together (17,256 and 5,344), S1. From the snap (combine: first frame): frames 0-4, 4-8, ... 1 to 3 moves left over get no type. Slow = under 0.5 yd/s. 5 slow frames = still, no type. 2 to 4: typed afterward, marked. 1: used, marked. LB typed afterward.
- **The 11 features** are the user's: turn variation, turn range, net turn, bulge, straight / actual, speed range, speed variation, acceleration range, sideways acceleration, jerk, SPARC. SDs divide by n.
- **Choices (Claude's):**
  - Exactly still (under 1e-6 yd/s): the last good direction since the snap, else the next good one. A turn of exactly 180 takes the side of the turn before it in the piece, else of the next one.
  - Bulge at the 5 smoothed points, to the stretch between start and end. Distance = the 4 straight moves added up.
  - SPARC: magnitude spectrum of the 5 speeds, divided by its largest value, zero padded to 128 points (padding level 4), up to 5 Hz, threshold 0.05, arc length with frequency divided by the range kept. 12-move version: 13 frames, 256 points, all from the snap on, never an input.
  - Floors: middle value on 20,000 made-up straight, steady runs with 0.5x noise, speeds drawn from the usable pieces with their weights, 5 extra frames on both sides, seed 20261225. SPARC has no floor.
  - log(value + floor) for features 1 to 10 (1 - ratio for 5), caps at the weighted 0.1 and 99.9 percentiles, weighted SD 1. Fitted on the pieces that make the types, then kept for noise, halves and later starts.
  - Version B: ordinary weighted correlations of the scaled features. Its weights are divided by their sum, so they add up to 1 as A's do (1/11 each).
  - Splitting: the Slicer of the speed types without mirroring, one tree per version for all three limits. Types numbered by the weight of the pieces nearest to them.
  - Doubtful slow starts in the combine: used, marked. Play 119206: used, marked for its position jumps.
- **Checks:** 5 halvings by player (the speed layer's). Noise 0.5x and 1x with the speed layer's seed, same piece borders and marks. Close type = the two averages within the set's limit. Luck = the type of a random other piece, worked out exactly. Almost as close to a second type = within 1.1 and 1.25 times the closest gap. Types made again with the pieces starting 1, 2, 3 frames later, and once more on the same pieces with another seed (Claude's addition, shows what splitting alone changes). 200 pieces recalculated from raw x and y with separate code.
- **Added by the user at approval:** (1) each piece moved 1, 2 and 3 frames later also gets a type from the original sets: same, and same or close, next to luck, by frames moved. Some change is real because the frames differ. (2) Noise results for features and types also by the piece's average speed: under 2, 2 to 4, 4 to 6, over 6 yd/s.
- **Order:** small sample first, numbers and drawings checked, then the full run. Over 3 hours expected: stop and ask.
- **Added after the small sample (Claude), before the full run, no rule changed:** acceleration range and sideways acceleration have spikes at steps of 1/3 yd/s² in the 2023 and 2024 combine, whose positions are on a 1/30 yd grid. Games and 2025 don't have them. So: (1) every game play is also put on that grid (the speed layer's `on_grid`), and its features and types are compared with the real ones, as for noise. (2) For the same drill and position, the features of 2023-24 are compared with 2025. Sample: 200 pieces recalculated within 1e-10, drawings looked at, about 3 minutes in all.
- **Changed after the first full run (Claude):** the second calculation disagreed on 1 of 200 pieces: a turn of exactly 180 degrees, possible on the combine's grid, where it lacked the tie rule written above. The features were right and did not change. The rule is now in both, and the run stops if they disagree. Also added: the type mix of 2023-24 against 2025 in the same drill and position, next to shuffled years.
- **Results (2026-12-23), `out/reports/layers/fixed4/report.md`. Not judged by the user yet, no set chosen, nothing locked or committed.**
  - 318,655 pieces (295,726 used, 5,278 still, 34,082 moves left over). 200 pieces recalculated within 4e-10. Version B's weights add up to 1.
  - Types at 0.5, 0.75, 1.0: A 357, 33, 9; B 385, 32, 12. Two halves of the players (ARI): A 0.56, 0.80, 0.95; B 0.57, 0.72, 0.89.
  - Keeps its type at 0.5x noise: A 29, 59, 82% (luck 1, 6, 22); B 28, 56, 77% (1, 6, 15). Moved 1 frame: A 37, 63, 81%; B 36, 61, 76%. Moved 3 frames: A 12, 35, 60%; B 12, 32, 51%.
  - **The 1/30 yd grid of the 2023-24 combine gets into the types:** same drill and position, 2023-24 against 2025 differ in 21% (A) and 37% (B) of pieces at 0.75, 43% at 0.5 and 6% at 1.0 (shuffled years 1 to 6%). Game plays put on the grid shift by about the same amounts, feature by feature (jerk 0.83 against 0.86 SD).
  - Weak features: jerk, acceleration range, turn variation, turn range (33 to 40% of pieces at or under the floor). Near copies: turn variation and range, bulge and straight / actual, both with net turn, SPARC and speed variation.
  - Full suite: 692 tests pass.

## 2026-12-23: layer 4, round 2: fewer features in the types (layers/fixed4_v2), logged before the code was written or run
- **User's request:** the same pieces, features, floors, scaling, data, splitting rule and marks as round 1. Only the features in the gap change, all with the same weight: **C** (5): net turn, bulge, sideways acceleration, speed range, speed variation. **D** (7): C plus turn variation and acceleration range. Limits 0.5, 0.75, 1.0: six sets. 2023-24 stays in, on its own grid. Build and check only: no set chosen, nothing locked, no commit. Round 1 is only read. Output `out/reports/layers/fixed4_v2/`, code `p1/fixed4v2*.py`, tests `tests/test_fixed4v2.py`.
- **Input:** round 1's saved pieces, noisy copies, moved pieces, grid copies and scaling. Same seeds, same halves.
- **Gap** = root mean square difference over the features in the set. The left-out features get weight 0. Their average in each type is saved beside, never used.
- **A at the same number of types:** A's tree stopped at (or carried on to) the number each new set ended up with, same nominal limit for the order of splitting. Every remade version (halves, later starts, other seed) of A gets the number the new set had there. "Close" uses the same nominal limit.
- **Years:** as in round 1: share of pieces that would have to change type to make 2023-24 and 2025 equal inside each drill and position (20 or more pieces from both), next to 20 shuffles of the years between players. Claude's additions: (1) the 2025 reps put on the 1/30 yd grid and compared with 2023-24 again: if the difference goes away, the grid is the cause. (2) Which features it comes from: each feature of the 2023-24 pieces is given 2025's spread of values in the same drill and position (same rank, 2025's value), one feature at a time, all but one, and all at once, and the pieces are typed again with the types unchanged.
- **What C loses, games and 2025 only:** SD of each left-out feature inside a type against all pieces, averaged over types by weight (as variances). Pairs: for the 12 largest types of C at 0.75, the two pieces from different players that differ most in turn variation and acceleration range together, and one random pair at the 90 to 95th percentile of random pairs. Wobble line: how far 0.5x noise moves a piece on those two features, 95th percentile.
- **Neighboring types:** the 5 closest pairs of types of each set at 0.75, 8 random pieces each from different players, with the gap between random pieces inside a type and across the pair.
- **Order:** round 1's small sample first, numbers and drawings checked, then the full run.
- **Results (2026-12-23), `out/reports/layers/fixed4_v2/report.md`. Not judged by the user yet, no set chosen, nothing locked or committed. Round 1's files are unchanged (checksums).**
  - Types at 0.5, 0.75, 1.0: C 53, 11, 5; D 286, 26, 9.
  - 2023-24 against 2025, same drill and position, % of pieces (shuffled years): C 12.7, 5.1, 2.4 (2.1, 1.0, 0.6); D 30.9, 13.2, 3.8 (4.7, 1.6, 0.8). A with as many types: 39.2, 15.9, 5.7 and 43.1, 21.1, 5.8. With 2025 on the 1/30 yd grid too: C 3.2, 1.7, 1.3; D 5.8, 2.7, 1.2, so the rounding is the cause. What is left comes mostly from sideways acceleration in C and acceleration range in D.
  - Keeps its type at 0.5x noise, against A with as many types: C 58, 79, 87% (44, 71, 84); D 33, 61, 83% (29, 60, 82). Moved 1 frame: C 51, 72, 82% (50, 74, 84), so C is steadier against noise but not against moving.
  - Lost in C at 0.75: spread inside types against all pieces: acceleration range 0.87, jerk 0.81, turn variation 0.69.
  - No set, round 1 included, tells speeding up from slowing down: all 11 features drop the direction of the change.
  - Full suite: 700 tests pass.

## 2026-12-23: layer 4, round 3: speeding up against slowing down (layers/fixed4_v3), logged before the code was written or run
- **User's request:** one new set, **E** (6 features, same weight): net turn, bulge, sideways acceleration, speed range, speed variation, and net speed change, signed (last minus first speed of the piece). Limits 0.5, 0.75, 1.0. Same pieces, data, splitting rule and marks as round 2. Build and check only: no set chosen, nothing locked, no commit. Rounds 1 and 2 are only read. Output `out/reports/layers/fixed4_v3/`, code `p1/fixed4v3*.py`, tests `tests/test_fixed4v3.py`.
- **Scaling of net speed change (user's):** sign x log(1 + size / floor), floor = middle size on round 1's made-up steady runs, capped at the weighted 0.1 and 99.9 percentiles, divided by the SD (around the average, as for the others). The average is not taken off, so 0 stays 0. The other five keep round 1's scaling. (Taking off the average would not change any gap; it only matters for what the drawings show.)
- **Copies:** round 1 saved only its 11 features for the noisy, moved and grid copies. They are made again with the same seeds and must give the same 11 features.
- **Compared with:** C at the same limit, and C's own tree carried on to E's number of types ("C like E", also in halves, later starts and other seed). C made here must equal round 2's saved C.
- **Checks on the new feature:** rank correlation and typical change after 0.5x and 1x noise by speed, and how often a clear change (0.4 yd/s or more) flips its sign; 2023-24 against 2025; rank correlation with the other five, signed and by size.
- **Direction:** as in round 2: of the pieces with a net change of 0.4 yd/s or more, the share that goes the rarer way in its type. Chance = the same without types.
- **Shape, from the 5 speeds, chosen before any types were made:** turning back = how far the speed goes above both ends (rise and fall) or under both ends (dip). **Line: 0.1 yd/s,** which 99% of made-up steady runs with 0.5x noise stay under (0.099). Bent = 0.1 or more (1.4% of pieces rise and fall, 2.3% dip). Steady change = net change of 0.4 or more and under 0.1 of turning back (62%). The rest is neither and not counted. Repeated with 0.2. Two measures, never an input: (1) the share of bent and steady pieces that have the rarer of the two shapes in their type; (2) the share of all pieces in types that mix: the rarer shape holds at least half of its share over all pieces. Chance = shapes shuffled over the pieces, 20 times.
- **2 to 4 slow frames:** share within the limit; for those outside: which feature holds the most of the squared gap, and how many would be inside if that one feature fit perfectly.
- **Drawings:** type pages, plays, the 5 closest pairs at 0.75, and round 2's 11 most different pairs with their types in E.
- **Order:** the small sample of rounds 1 and 2 first, then the full run.
- **Changed after the first run:** chance for shapes is shuffled inside position and games or combine, not over all pieces, because that changed the weighted shares (5.0 instead of 5.7%). No result changed. Added by Claude: `bent_pieces.csv`, `spread_inside.csv` and the side on which slow pieces miss.
- **Results (2026-12-23), `out/reports/layers/fixed4_v3/report.md`. Not judged by the user yet, no set chosen, nothing locked or committed. Rounds 1 and 2 unchanged (checksums); C and its checks equal round 2's.**
  - Types at 0.5, 0.75, 1.0: E 76, 18, 7 (C 53, 11, 5).
  - Direction, clear changes going the rarer way in their type: E 0.0, 0.4, 6.1%; C and C with as many types 29.6% (no types: 29.6%).
  - Shape, pieces in types that mix steady with bent: E 26, 37, 49%; C 21, 47, 58%; C with as many types 23, 32, 57%. So E doesn't separate shape better.
  - Keeps its type at 0.5x noise: E 62, 77, 88%; C 58, 79, 87%; C with as many types 51, 70, 83%. Halves agree (ARI) at 0.75: 0.95, 0.84, 0.82.
  - 2023-24 against 2025: E 11.6, 5.9, 2.3% (shuffled 2.4, 1.3, 0.7), about as in C. Mostly from sideways acceleration.
  - 2 to 4 slow frames within the limit at 0.75: E 57, C 45, C with as many types 64%. Sideways acceleration puts most of the rest outside.
  - Round 2's 11 most different pairs at 0.75: E separates 7, C with as many types also 7.
  - Net speed change: floor 0.059 yd/s, clear changes flip sign in 0.1% at 1x noise, no year difference, but its size repeats speed range (0.99).
  - Full suite: 707 tests pass.

## 2026-12-23: layer 4, analysis 1: what the 18 types are and where they show up (layers/fixed4_analysis), logged before the code was written or run
- **User's decisions:** (1) use set **E at 0.75, 18 types** (`out/reports/layers/fixed4_v3/types/E_0.75/`). (2) Rise and fall or dip is **not** in the types. It is saved as a mark beside each piece with round 3's 0.1 yd/s line, plus its size and whether there is a tracking jump, and only reported as an extra. Analysis only: no types remade or changed, nothing locked, no commit. Types stay numbers.
- **User's rules:** games and combine apart; game pieces split into ends by the throw, crosses it, after it; routes only with pieces that end by the throw; positions equal and ranges from redrawing whole players; thin numbers marked; slow pieces count, their share is shown; still is its own group beside the 18; every main result with pieces starting 0, 1, 2 and 3 frames later in the same 18 types; **solid** = same direction in all four and the range leaves out chance each time; each main result as it is and inside the same speed group (under 2, 2 to 4, 4 to 6, over 6 yd/s).
- **Claude's settings, chosen before any result was seen:**
  - **Share of a type:** over all pieces, still ones included. Each player counts the same inside his position (his own shares are averaged), positions count the same. LB is left out of comparisons (2 players in games, 3 in the combine) and only counted. Plays with no throw are their own group and not used in the phases.
  - **Ranges:** 95%, whole players drawn again inside their position, 1,000 times.
  - **Comparison:** a type's share in one cell (a position, a time, a route, a drill) minus the average of the other cells, in points. Drills are compared with the other drills of the same position, then averaged over positions.
  - **Same speed:** the same difference inside each speed group, averaged with that cell's own mix of speeds. A speed group counts if the cell and at least one other cell have 10 players and 50 pieces there. Routes and drills also inside speed group x time group.
  - **Time groups:** seconds since the snap (combine: since the start of the rep) at the piece's start: under 0.8, 0.8 to 1.6, 1.6 to 2.4, 2.4 to 3.2, 3.2 or later. Drawings use every piece number.
  - **Thin:** under 10 players or under 100 pieces in the cell. Thin cells are shown but never called solid. Routes need 20 players (this leaves out ANGLE and WHEEL).
  - **How many solid findings come from luck alone:** the same counting after shuffling position labels between players, route labels between a player's plays, drill labels between a player's reps, and pieces inside their play. 5 shuffles each.
  - **Players of one position:** each player's plays split in two random halves, 20 times. Distance between two share lists = half the summed differences. Compared: a player with himself, with others at his position, with other positions. Combine: two reps of the same drill, same player against different players.
  - **Same type, same route (or drill):** all pairs of pieces from different players, every player counting the same. Chance = pairs that ignore the type, inside the same speed (and time) group with the same mix of groups. Drills inside one position.
  - **2023-24 against 2025:** each combine finding worked out in each year group alone. Flagged if 2025 points the other way or is under half as large. Also: types whose share differs between the year groups in the same drill and position.
  - **What follows what:** games by the throw, games after the throw, and combine, separately. Chance is exact: a play's own pieces in random order. Repeated with shuffling only among pieces of the same speed group, with one piece skipped, and on 6,000 made-up steady straight runs with 0.5x and 1x noise. A pair is **left** if it is solid next to each other and with one piece skipped, in the same direction, and the steady runs don't show at least half as strong an effect the same way.
  - **Order of the types in drawings:** 4 groups by middle net turn (under 8, 8 to 22, 22 to 60, over 60 degrees), inside them by middle net speed change. For drawing only.
  - **The 5 findings drawn:** the strongest solid one at the same speed from each part (positions, when, routes, drills, what follows what). Strongest = smallest difference / SE over the four starts.
  - **Added after the small sample, before the full run:** a type is also thin in a cell if under 10 pieces of it are seen and under 10 expected (with shuffled labels a rare type with no pieces looked solid, because redrawing players always gives 0). "Left" and "solid" are counted for shuffled labels on the full data.
  - **Added after the first full run:** positions are also compared at the same speed and time (Claude's addition). The 5 findings drawn are the strongest where something happens **more** often, because an absence can't be drawn. A second calculation of some numbers in plain code.
  - **Added after seeing results:** a comparison that covers under half of a cell's pieces (no partner at that speed or time) can't be solid. It only affects a few cells, mainly the FLAT and SCREEN routes at the same speed and time.
- **Results (full run, `out/reports/layers/fixed4_analysis/report.md`):** 318,655 pieces.
  - **Positions, games by the throw:** 73 of 114 findings solid as they are and 73 at the same speed (luck about 1). 45 point the same way in all three comparisons. Largest: type 3 more for WR and TE, less for OL and DL. Type 2 more for DB. Types 4, 5 and 7 more for OL. Players of one position are much alike (himself 0.18, same position 0.21, other positions 0.27). In the 3 drills everyone runs, only 12 of 100 are solid.
  - **When:** types 3 and 1 are 75% of pieces in the first 0.8 s. After against before the throw differs by 4 points or less at the same speed and time.
  - **Routes (WR):** 102 of 175 solid as they are, 79 of 158 at the same speed, 58 of 126 at the same speed and time (luck about 2). One piece says little: same type, same route 13.8 against 12.6% by chance. Types 12 and 14 do much better (41 and 37%).
  - **Drills:** 628 of 843, 544 of 802 and 423 of 681 solid. 198 hold in all three comparisons and in 2025. At the same speed and time, 100 could come from the position rounding.
  - **What follows what:** 84 to 92% of pairs solid, 39 to 55% left after the two checks. Most of those are pairs that happen less often than chance. It is much the same at every position.
  - Much of this is what anyone would expect. No types changed, nothing locked, no commit.

## 2026-12-23: layer 4, analysis 2: whole plays as strings of types (layers/fixed4_sequences), logged before the code was written or run
- **User's request:** are two plays with the same route (WR, games, up to the throw) or the same drill (combine, inside one position) more alike in layer 4 than two with different ones? Does order matter, and does it beat simpler descriptions? Test only: no types or layers changed, nothing locked, no commit. Type set E at 0.75 (18 types and still).
- **User's rules:** one play, one with the same label, one with a different label, all three from different players: how often is the same-label one closer (50% = chance)? Also the 10 closest plays. Players and positions equal, ranges from redrawing players. Pieces lined up by time, average gap between their types from the saved gaps, strictly in time and with a slip of one place. Only the time both plays have, only plays of similar length, length alone as its own row. Eight descriptions on exactly the same plays. Checks: starts 0 to 3, start 0 against start 2, 0.5x noise, by route, 2023-24 and 2025 apart, first 1.2 s against later. 12 random plays drawn with their 3 closest.
- **Claude's settings, chosen before any result was seen:**
  - **Plays:** the plays of analysis 1 (60 marked plays out). Games: WR, routes with at least 20 players (ANGLE and WHEEL out), frames from the snap to the throw. Combine: whole reps, drills with at least 10 players at that position. LB left out. Every play needs at least 11 frames after its start, so it has 2 pieces at all four starts. Same plays in every row and every start.
  - **Similar length:** the shorter play has at least 80% of the frames of the longer one. Repeated with 90%.
  - **Which plays are scored:** at least 20 possible partners, and same-label partners from at least 5 players.
  - **Still:** the gap between still and any type = the average gap between two random moving pieces of different types (one number). Still and still = 0. Reason: speed isn't in the types, so a player who doesn't move would otherwise look like one who runs straight at a steady speed. Repeated with the largest gap between any two types. The 6 features use the same number for still.
  - **Slip of one place:** the usual time matching (dynamic time warping) where piece k may only be matched with piece k - 1, k or k + 1, order kept, first with first and last with last of the shared time. A match straight across counts double, so every pair of plays has the same total weight.
  - **Shuffled:** the pieces of one play of each pair in a random order, inside the time both have. 5 shuffles, results averaged.
  - **How much of each type:** two ways. Half the summed differences in shares. And the cheapest way to match all pieces without order, with the same gaps (this one can use that some types are close).
  - **Average speed in 18 groups:** equal shares of pieces (weights as for the types: games and combine half each, positions equal), one set for both. Gap = difference between the groups' average speeds in yd/s.
  - **Layers 1 to 3:** the type at the middle frame of each piece, from the settled cuts and types on the whole play. Gaps: path = saved best-turn gaps, speed = saved combined gaps, angle = squares apart. Before the first angle piece there is no type: its own group, gap set like still. **These pieces can see past the throw** (a path piece ends later, speed is a share of his top speed in the whole play), so games are repeated with every play ended at the throw before anything is smoothed or cut.
  - **Together:** each distance divided by its average over all compared pairs, then added, equal parts. Also all three layers, and all three plus layer 4.
  - **Length alone:** the ratio of the two lengths in frames.
  - **Counting:** a play's score uses all its partners, every partner player counts the same. Plays averaged inside a player, players inside a position, positions the same. 10 closest: plays from other players, ties shared. Chance = the share of same-label plays among its possible partners. 95% ranges: 300 redraws of players inside their position, the player and his partners both.
  - **First 1.2 s or later:** plays with at least 6 pieces: pieces 1 to 3, pieces 4 to 6 (as much time), all from piece 4 on, and the whole shared time.
  - **Year groups:** both plays from 2023-24, both from 2025, and one from each.
  - **Which labels get mixed up:** the main test with the different-label play taken from one label at a time.
  - **Check of the test itself:** labels shuffled between plays must give 50%.
  - **Called clear:** the 95% range leaves out no difference at all four starts, same direction.
  - **Drawing:** strictly in time, one random play from each of the 10 routes and 2 more random ones.
- **Results (analysis 2, `out/reports/layers/fixed4_sequences/report.md`):** 3,187 WR plays and 5,203 reps scored. Same label closer, strictly in time / with a slip of one (chance 50%):
  - **Layer 4 types:** routes 57.2 / 57.5, drills 86.4 / 89.7. 10 closest: routes 26 (chance 14), drills 86 (chance 26).
  - **Order:** +3.7 (routes) and +14.4 (drills) over the same types shuffled. But the types without order, paired in the cheapest way, reach 57.8 and 89.4.
  - **Speed in 18 groups:** routes 57.0, drills 90.3 (better than layer 4). For the 10 closest routes layer 4 is 3.5 points better.
  - **Layers 1 to 3:** layer 4 beats path and angle alone, is about even with speed types, and is behind all three together (59.4 and 87.9). It adds 0.3 and 1.0 points to all three together.
  - **Features without types:** 58.7 and 88.7, so types lose about 2 points.
  - **Checks:** start 0 against 2 costs 0.7 and 1.0 points, 0.5x noise almost nothing. The match comes mostly after the first 1.2 s. Between 2023-24 and 2025 drills drop to 84.2. Length alone: routes 50.5, drills 66.0.
  - No types or layers changed, nothing locked, no commit.

## 2026-12-23: layer 4 v1.0: direction, checks, saving, and all four layers together (layers/fixed4_direction, fixed4_v1_final, together_4), logged before the code was written or run
- **User's decisions:** (1) layer 4 = set E at 0.75 (18 types), with direction added. (2) It is saved as v1.0. Whether it becomes the main vocabulary is decided later. Four parts in order: direction and the route test again, a quick once-over, saving, all four layers together. Docs after each part. No commit. Layers 1 to 3 and all earlier files stay as they are.
- **User's rules, part 1:** the 18 types don't change. Direction = the straight line from a piece's first to its last frame. Games: 0 to 180 degrees from his own way, defense turned around, left and right the same. Combine: from his first direction. Separate columns, never mixed. Groups: 1 = 0 to 22.5, 2 = 22.5 to 67.5, 3 = 67.5 to 112.5, 4 = 112.5 to 157.5, 5 = 157.5 to 180. Exact angle saved. Type with direction = type.group. Still has none. Pieces with slow frames are marked. WR route test of `fixed4_sequences` on the same plays, every play ended at the throw before anything is smoothed or cut. Gap = type gap and direction gap, each divided by its average, then added. The added direction is the same for every row.
- **User's stop rules, part 2:** the 18 types don't match round 3, a check breaks, or fewer than 90% of pieces that aren't slow stay in the same or a touching direction group at 0.5x noise. If direction doesn't help with routes: say so and go on.
- **Claude's settings for parts 1 to 3, chosen before any result was seen:**
  - **A border belongs to the group above it** (22.5 = group 2). A piece that ends exactly where it started has no direction (counted).
  - **First direction in the combine:** the angle layer's, the direction at the first frame after the standing-still hold, from the same curves.
  - **Direction gap:** 45 degrees per group, or the difference in degrees for the exact angle. Still against moving = the average gap between two random moving pieces of different groups (WR pieces of this test), the same number for both.
  - **Added per play:** each pair of plays gets the average gap of the description and the average gap of direction, each divided by its average over all compared pairs, then added. With a slip of one, each part finds its own best slip. **Direction is always half,** also beside three or four layers. Repeated with direction as one equal part among the layers.
  - **Everything else as in analysis 2** (similar length, scored plays, still gap, gap tables, speed groups, redraws). Layer 4 without direction must give analysis 2's numbers for plays ended at the throw.
  - **Clear** = the 95% range leaves out no difference at all four starts, same direction. Also for single routes.
  - **Pieces that aren't slow** (stop rule): both ways of counting must pass, no slow frame at all, and at most one (the pieces that made the types). LB left out, positions equal, games and combine half each.
  - **Noise and moving:** the noise seed of rounds 1 to 3. In the combine the first direction is found again in the noisy copy, so its noise counts too. Luck: the type or group of a random other piece on the same side (games or combine).
  - **Types with direction are counted apart** for games and combine, because a group means something else there.
  - **Shares by position and route:** every player counts the same. Games: pieces that end by the throw and pieces after it (pieces that cross it left out). Routes with at least 20 players.
  - **The 18 types:** made again from scratch with round 3's splitting, and every piece typed again. Both must equal the saved ones.
  - **Slow mark in v1.0:** the number of frames under 0.5 yd/s (0 to 5) is saved, a piece with 1 to 4 is slow in direction terms. Rounds 1 to 3 called a piece slow from 2.
  - **v1.0 function:** gives every column it can work out from frames, x and y. Player, position, LB, route, drill and throw are added when saving.
- **Added after the small sample of part 2, before saving anything:** a test of the combine's first direction on forties, where he runs straight, with four other ways beside it for comparison. No way is chosen (`p1/fixed4dir_first.py`). Found while preparing part 3: the tracking-jump mark comes from the vendor's speed, so the v1.0 function can't give it from x and y. It has to be added when saving, like position.
- **Results, part 1 (`out/reports/layers/fixed4_direction/report.md`):** 3,187 WR plays ended at the throw. Without direction, the 21 numbers shared with analysis 2 come out the same. Same route closer, strictly in time: layer 4 57.1 -> 61.4 with direction (+4.4, 3.5 to 5.0, clear), 10 closest 26.0 -> 30.3.
  - Direction alone 60.0 (10 closest 22.6). Speed groups 57.0 -> 61.3, the 6 features 58.7 -> 61.9, path + speed + angle 58.0 -> 61.9, all four 58.4 -> 62.0. Exact angle about 0.5 better than the groups.
  - FLAT 43.2 -> 68.7, IN 54.8 -> 59.1, SCREEN 47.5 -> 75.0, CROSS 54.8 -> 64.5. GO and HITCH no clear change. POST and CORNER still mixed up (55 and 47).
- **Results, part 2:** the 18 types made again equal round 3's exactly, and so do all 318,655 piece types. 90 types with direction in games and in the combine, 64 hold 90% on each side, none tiny. Same or touching group at 0.5x noise without slow frames: 99.3% (luck 58). Same group: games 98%, combine 81%.
  - **A check broke: the combine's first direction.** It is read at 0.67 yd/s (middle). In 63% of 672 forties the fast part is over 22.5 degrees away from it (17% over 67.5). The angle layer's saved combine column has the same problem. Other ways, for comparison only: first frame at 1 yd/s 22%, at 2 yd/s 3%, line over the first yard 6%, over the first 2 yards 3%.
  - **Stopped before part 3,** as the user asked if a check breaks. v1.0 is not saved. Parts 3 and 4 wait for the user.
- **User's decisions after parts 1 and 2 (2026-12-23), logged before the code was changed:**
  - **First direction in the combine = the line over his first 2 yards traveled.** Reps that never travel 2 yards: the line to his farthest point, marked. Games stay as they are.
  - Before going on: part 2's combine half again, same stop rule. By drill: how often he already turns more than 22.5 degrees inside those 2 yards, and how far this direction is from the line over his first yard. Reps where the two lines differ by more than 22.5 degrees are marked "first direction uncertain", with no other rule for them.
  - If it passes: parts 3 and 4 as planned. Tracking-jump mark added when saving, not by the function. The angle layer's files and types stay; one line is added under its known weaknesses in the docs. The docs say plainly that on WR routes average speed with direction does as well as layer 4 with direction (61.3 and 61.4%), and that direction alone gets 60.0%.
  - **Claude's settings:** yards are counted along the smoothed path from the first frame after the angle layer's standing-still hold, so wobble while standing doesn't count. The point at exactly 2 yards is taken between frames. **Turns inside the first 2 yards** = the largest angle between any two of its four half-yard stretches (longer than single frames, so wobble hardly counts). Reps under 2 yards are left out of these two measures. In the noisy copies the first direction is found again.
- **Results, part 2 again with the new first direction:** passed. Same or touching group at 0.5x noise, no slow frame: 100.0% (games 100.0, combine 100.0). Same group: 98 and 98% (combine was 81). Forties over 22.5 degrees off: 3.1% (was 63). 24% of reps turn over 22.5 degrees inside the first 2 yards, most in the screen drill (95), fold block pull (86) and hook route (84). Middle angle between the lines over 2 yards and 1 yard: 2.8 degrees. **5.2% of reps are marked uncertain** (screen drill 48, fold block pull 39, slide and shuffle wave 25). 2 reps never travel 2 yards. Old numbers kept in `tables/old_first_direction/`.
- **Results, part 3: v1.0 is saved** in `out/reports/layers/fixed4_v1_final/`, function `cut_and_type` in `p1/layer4v1.py`. Run again on all 22,600 plays and reps it gives exactly the saved pieces in all 35 columns. Types, gaps and features equal rounds 1 and 3, directions equal part 2. The tracking-jump mark is added when saving, because it needs the vendor's speed. Whether it becomes the main vocabulary is decided later.
- **Part 4, all four layers together (layers/together_4): settings, logged before the code was written.** Explore only.
  - **Lineup:** as in `together`: frames since the snap or the rep's start, a border belongs to the piece that starts there. Layer 4 from v1.0. Leftover frames at the end have no layer 4 piece and are left out. The 60 marked plays and LB are left out of all numbers. Games and combine apart, positions equal, every player the same, ranges from 1,000 redraws of players.
  - **A moment** = one layer 4 piece, with the path, speed and angle type at its middle frame. Before the first angle piece: its own group. **Cut-off pieces apart:** main = moments where none of the three pieces ends with the play. The rest is its own row.
  - **Overlap:** two numbers, always for players the guess wasn't learned from (5 folds of players): how often the most likely type is right, and **how much of the uncertainty is gone** (0% = knowing nothing more than how common each type is, 100% = always sure). One layer alone: how often each type goes with each other type. All three: a tree model on the three types. Shuffled: the same after giving the pieces of a play each other's types (inside the play), and after shuffling inside the position.
  - **Added by Claude:** all three types plus how far into each piece he is, because a long piece holds different moments.
  - **The 6 features:** the share of their spread (as scaled for the types) that is left when the average of the type is known, again for other players. Beside it the same for layer 4's own types.
  - **Cuts:** a layer 4 border at frame b has a cut if a cut falls in b - 2 to b + 1, so every frame belongs to one border. Compared inside each player: how often the type changes at borders with and without a cut, and the average gap between the two types. By chance: each layer's cuts moved along the play together. Also one and two borders before and after, because path cuts come late.
  - **Fast turns:** `together`'s finished turns of 30 degrees or more and over 101 deg/s, without start and slow pieces. During = layer 4 pieces with at least half of their moves inside the turn (or the one around its middle). Before and after = the 3 pieces next to them. Random order = the play's own types (exact, no drawing needed).
  - **The three beats:** from the types' middle values: slowing = net speed change of -0.4 yd/s or less, speeding up = +0.4 or more (round 3's line), turning = net turn of 22 degrees or more (analysis 1's drawing groups). Beats = a slowing type in one of the 2 pieces before a turning type (or that piece itself slows), and a speeding-up type in one of the 2 pieces after it (or itself). How often at fast turns, how often elsewhere, and in the same pieces in random order.
  - **Together:** combinations of the four types over frames, plain counts. How many there are, and how many hold half.
  - **Pairs drawn, random with a fixed seed, different players, same side (4 games, 4 combine), no cut-off, slow or jump pieces:** (1) same layer 4 type, all three other types different, and their three gaps together (each divided by its average) in the top tenth of random pairs. (2) the same path, speed and angle type, and a layer 4 gap in the top tenth.
  - **Viewer:** the old page plus a fourth strip. The old file stays. Same 54 plays. Checked in a browser on every frame.
  - **Two comparisons added after seeing the first numbers (Claude):** (1) cuts: real minus moved cuts, with its own range, because in the combine moved cuts also fall where types change more. (2) the three beats: the turn's own pieces stay in place and only the play's other pieces go in random order, because a full random order also takes away the turn. The first versions are kept beside them.
- **Results, part 4 (layers/together_4):** 17,136 plays and 5,307 reps without LB. Path, speed and angle types equal the saved ones on all of them.
  - **Overlap:** all three types take away 41% (games) and 45% (combine) of the uncertainty about the layer 4 type. Speed alone 24 and 28, angle 21 and 21, path 4 and 8. With how far into each piece he is: 58 and 64%. Shuffled inside the play: 3 and 5%. The other way: layer 4 takes away 25 and 27% for angle, 15 and 18% for speed, 3 and 5% for path.
  - **Features:** 49 and 46% of the spread of the 6 is left inside the three layers' types (layer 4's own types: 20 and 16%). Most is left in speed range (74 and 71) and speed variation (72 and 60), least in net speed change (17 and 20).
  - **Cuts, beyond the same cuts moved:** speed +20.1 and +16.3 points, angle +16.7 and +15.7, path +3.2 and +1.2.
  - **Fast turns** (6,021 and 2,650): all three beats in order in 88 and 88%. Full random order 20 and 28%, with the turn kept 73 and 76%. So the order adds 15 and 13 points, and most of it sits in the turn's own types. Before: types 12, 14, 11, 9. During: 16, 17, 18, 13, 10, 15. After: 1, 2, 10 (5 in games).
  - **Combinations of the four types:** 90,281 (games) and 35,524 (combine). 3,707 and 854 hold half of the frames.
  - **Viewer:** four strips, 54 plays, 3,633 frames checked in a browser, no problems. The old viewer is unchanged.
  - A second calculation from the saved files matches (cuts and beats exactly, overlap 0.3 to 2.4 points higher because it scores the players it learned from).
- **Full test suite after all four parts:** 757 passed.

## 2026-12-23: layer 4, combine to games: does a player move in the combine the way he moves in games? (layers/fixed4_combine_to_games), logged before the code was written or run
- **User's request:** test only, no types changed, nothing locked, no commit. Same players, rules and score as question 5 of angle/turns/useful: development players, LB out, same position, at least 20 game plays, two players compared only on drills both ran (at least 3), the 60 marked plays out. Score = how often his combine profile is closer to his own game profile than to another's (50% is chance), positions equal, 95% ranges from 1,000 redraws of players. Beside it: right pairing against swapped, and closest match at his position. Saved v1.0 pieces, no direction, no tracking jumps. **Main answer = only rows 1 and 2.** "It doesn't work" is a fine answer.
- **Rows:** (1) share of each of the 18 types and still, MAIN. (2) inside each type, the 6 features and average speed against what is usual for that type, types with at least 10 of his pieces on both sides, MAIN. (3) 1 and 2 together. (4) which type follows which. (5) top speed, average speed, highest speed-up and slow-down. (6) the 6 features without types. (7) 2 without average speed; 2 plus 5. (8) path and speed from the earlier test, expected near 52.7%, stop if not. (9) players shuffled inside position, expected 50%.
- **Settings (Claude), before running:**
  1. **Minus the usual, per piece, always without himself,** averages over the pieces of all other development players at his position (not only the test players). Combine: same drill and year group (2023-24 or 2025) if at least 8 others have it there, else all years (marked). Row 2 the same per type and drill; all years needs at least 3 others, else those pieces are left out.
  2. **Games, same moment:** piece number (0.4 s steps, 6 s and later together), before or after the throw (before = the piece ends by the throw), and route for WR. A cell needs 8 other players. If not: without the route, then only before or after, then only the position. Row 2 the same inside a type.
  3. **Profile:** games = average over his pieces. Combine: average per drill, then drills equal (rows 1, 5, 6). For rows 2 and 4 the pieces of the shared drills are pooled, because one drill has few pieces of a type. The 10-piece rule is applied to the shared drills, so for each pair separately.
  4. **Scale and weights:** each number divided by its spread between players on that side, then weighted by how steady it is between his own GAME plays (share of the spread between players that isn't play-to-play luck), as in the earlier test. Inside games: steadiness from the two halves, averaged. Inside the combine: from the reps of the two halves, averaged.
  5. **Putting blocks together (rows 3 and 7):** every block's distance is divided by its total weight first, so blocks count the same.
  6. **Row 2 uses the features as scaled for the types** (skewed ones on a ratio scale, capped), average speed in yd/s.
  7. **Row 4, groups:** the types' middle values with the lines used before: net speed change -0.4 or less / between / +0.4 or more, and net turn under 22 or 22 and more degrees. That gives 6 groups and still = 7, so 49 pairs. The number is how often group b comes next after group a, minus what is usual after a at that moment (drill). Both pieces must be there and next to each other. At least 10 pieces of group a on both sides.
  8. **Row 5, per play or rep, from the kept pieces' frames:** highest speed, average speed, highest and lowest acceleration, minus the usual for his position at the same play length (whole seconds) and WR route, or the same drill. Then averaged.
  9. **Row 6:** still pieces are left out, their features mean nothing.
  10. **Halves:** games: whole games dealt into two halves with even plays, 10 times. Combine: drills at a position ordered by how many players ran them, taken two by two, one of each to each half at random, 20 times. Two players need at least 2 shared drills in each half. Both directions are averaged. The 10-piece rule holds in each half.
  11. **Shuffled (row 9):** 300 shuffles of who owns which game profile, inside position.
  12. **How small an effect could show, worked out before any score is printed:** the spread of the score over those 300 shuffles. An effect of 2.8 times that spread is found 80% of the time. The number is written here before the scores are looked at.
  13. **Clearly beats 50%** = the 95% range is above 50. Because there are two main rows, the 97.5% range is reported beside it.
  14. **Closest match:** his own game profile is closer than that of every player he is compared with. Luck = 1 / (number of others + 1).
  15. **Checks** use the same players and the same steps, worked out again from the start (usual values and weights too). Moved start: 2 frames later on both sides, types given with v1.0. Noise: the saved seeds. The tracking-jump rule is applied again to moved pieces. Year groups: only pairs from the same group.
  16. **If a main row clearly beats 50%:** each type (row 1) or feature and type (row 2) alone and left out, and the score in two random halves of the players, 20 times.
  - Code `p1/fixed4match.py`, `p1/fixed4match_run.py`, `_plots.py`, `_report.py`, tests `tests/test_fixed4match.py`. The sample run prints counts only, no scores.
- **Before looking at the scores:** 301 players (WR 64, TE 23, DB 70, EDGE 19, DL 56, OL 69), 8,733 pairs, the same as in the earlier test. Shuffled players: 50.2% (row 1), 49.8% (row 2), 50.0% (row 3), with a spread of 1.4, 1.3 and 1.3 points. **So a true score of about 54% would be found 80% of the time (53.9 and 53.7), and about 52.7% is the smallest that would look clear.** A smaller match could be missed. Row 8 gives 52.68%, exactly the earlier number.
- **Added after seeing the scores (Claude), only to explain where it breaks, main rows unchanged:** (a) inside the combine and inside games with at least 3 pieces of a type instead of 10, because half of a player's drills leaves only 0 to 1.4 types with 10. (b) inside games with as few pieces as half a combine: whole plays at random until each half has as many pieces as half of his combine pieces, again with at least 3.
- **Also added after seeing the scores (Claude):** DL and OL again with only pairs of the same listed position (DT, DE, NT; T, G, C), because DL is the only position that seems to match and it mixes kinds of linemen.
- **Results (2026-12-23), `out/reports/layers/fixed4_combine_to_games/report.md`. It doesn't work. Not judged by the user yet.**
  - Closer to himself than to another player: how often each type 50.9% (47.8 to 54.1), how inside each type 52.0% (49.2 to 55.1). Closest at his position 2.7 and 2.0% (luck 2.7).
  - Both together 50.7, which type follows which 51.6, simple baseline (speeds) 53.2 (49.8 to 56.6), 6 features without types 53.3 (49.9 to 56.7), how without average speed 51.9, how plus baseline 53.3, path and speed 52.7, shuffled 50.
  - Inside games: 65.7 and 74.1% (baseline 71.9). Inside the combine: 53.9 and 53.0% (baseline 68.0).
  - With at least 3 pieces of a type and as few pieces as half a combine, games give 56.2 and 60.7%, the combine 53.9 and 55.9%. So part of the break is too few pieces, and the rest is the step to games: the baseline matches on both sides but not across.
  - By position only DL stands out (60.1 and 60.9%). Against the same listed position (DT, DE, NT) it isn't clear: 57.4 (49.0 to 66.3) and 55.0 (49.3 to 60.7).
  - Checks: row 1 is never above chance. Row 2 is just above it until the throw (53.3), without slow frames (53.0) and 2 frames later (53.7), not with noise (52.4). A small match of 1 to 4 points can't be ruled out.
  - No main row clearly beats 50%, so which types carry it is not reported as a result.
  - A second calculation with separate code gives the same rows 1 and 2 at all six positions.
- **Full test suite:** 766 passed. Not committed.

## 2026-12-23: phase 2, the two tables (phase2/tables), logged before the code was written
- **The user approved** the two tables, then B5, B6, B7 and T2, with a stop after each part. The rest of `PHASE2.md` is a draft. No layer changed, nothing locked, no commit.
- **User's decisions:** O2 = path length and position in both frames and yards. A past-only row is added (E15 reads only that one, A1 and A2 run on both rows), and it uses his max speed so far, not his max on the play. D13: path cuts at their corner, speed and angle count, layer 4 doesn't, agreement = 2 of 3 layers and every table says so, the saved path cut beside it, the corner rule logged and tested first. D11 and T7 are allowed.
- **Corner rule, for D13 later:** a path cut between two pieces moves back to the point inside the piece before it where two straight lines recover the most path (`corner` in `p1/together.py`), then to the first frame at which he has traveled that far.
- **Settings (Claude), before running:**
  1. **Plays:** `together_run.allowed`: development players, the 60 marked plays out, LB in and marked. 17,256 plays and 5,344 reps.
  2. **Lineup:** a border belongs to the piece that starts there. So a layer 4 piece owns 4 frames (place 1 to 4, not 1 to 5), and the last frame and leftover moves have no layer 4 piece. This gives the known 90,281 and 35,524 combinations.
  3. **Fill A** is saved once per type in `fill_a.npz`.
  4. **Fill B, path:** his piece from its start to this frame, 20 points, turned by the current rule, divided by the yards so far (the same scale as the types), mirrored if the whole piece was mirrored for its type. All zeros and a mark under 1 yd so far. Points of the path are 0.1 yd apart, the nearest one is used.
  5. **Fill B, speed:** % of his max on the play and acceleration at this frame, and the piece so far as 20 points of speed. **Angle:** net degrees turned so far in the piece (size, no side) and that divided by the time so far. Blank before the first angle piece.
  6. **Direction:** 0 to 180 degrees. Games: from his own way. Combine: from layer 4's first direction (line over his first 2 yards), not the older one in `frames_placed`. Separate columns.
  7. **Past-only:** the layers' own functions run on the play cut at that frame, once for every frame. Speed, max speed so far, % of it (0 if he hasn't moved at all yet), acceleration (one-sided, so noisier), yards so far (standing still adds none), net degrees turned since the snap hold, direction (games only). Frames before the snap help the smoothing, as in the layers.
  8. **Cut off:** path and speed = the last piece of the play (also when it is the only one), angle = `cut_off_by_the_end`. Too short: path under 16 frames, speed under 31, angle under 3, only for cut-off pieces. The length is the whole piece as far as it was seen, as in frame map round 2 (first written here as "so far", corrected on the sample before the full run was used).
  9. **Phase:** games with a throw: before the throw, in the air, after arrival. Arrival = the first event after the throw among pass_arrived and the pass outcomes. No throw = its own value. A piece gets the phase of its middle frame, and `before_throw` = it ends by the throw.
  10. **Scaling (S1):** spread over building frames (no cut-off piece, a layer 4 piece, not still, not LB), positions equal inside each side, sides half each. In each layer's block: type numbers, position and length count a third each. Position = share of the piece in frames, length = log frames. Yards are saved beside them with weight 0. Layer 4's length is always the same, so its third is dropped and the rest scaled up. Past-only columns: every column the same.
  - Code `p1/phase2_tables.py`, `p1/phase2_check.py`, tests `tests/test_phase2_tables.py`.
- **Results (2026-12-23), the two tables, `out/reports/phase2/tables/report.md`. Not judged by the user yet.** 555,171 pieces and 1,331,302 frames, 688,034 of them build. Every cut, type and cut-off mark equals the saved layers, 90,281 and 35,524 combinations come out again, and random frames from the raw csv with separate code match.
  - **Time:** estimates from the sample were 14.5 minutes for the past-only columns and 1.9 for the rest. The past-only code was then rewritten to be faster (0.5 and 2.8 minutes estimated). The full run took 1.2 minutes. The slow version stays as the reference, same numbers on 90 plays.
  - **Fixed on the way:** the too-short mark first used frames so far instead of the whole seen piece. % of max so far was 0 / 0 for players who hadn't moved, now 0.
  - **Correction:** the outcome counts first written in `PHASE2.md` came from all charted development plays, not from the 17,256 plays used. Now counted on those.
  - **Not done yet:** the corner rule's test on the hand-worked paths belongs to D13 and runs before it.
  - **Full test suite:** 780 passed.

## 2026-12-23: phase 2, B5, B6, B7 and T2, logged before the code was written
- **User's request:** go on with B5, B6, B7 and T2 on the saved tables. In B5 and B6, NO_ASSIGNMENT is its own level, and coverage assignment is also reported without it. Nothing else changes. No commit, nothing locked, no winner picked.
- **All four:** LB out. Games and combine apart. Positions equal, unseen players = the layers' 5 folds, ranges = 95% from 1,000 redraws of players inside their position.
- **Factors (B5, B6), Claude's reading of the draft.** Games: position, lined_up_position, route_ran, coverage assignment (with, and without NO_ASSIGNMENT), blitzing, offense_formation, team_coverage_type, pass_rushers_encountered (2 = 2 or more), moment (a piece starts in the first second, the second one, later), before or after the throw. Combine: position, drill (FS4b's names), moment.
  - A level needs 10 players at a position, and a position needs 2 such levels. Otherwise it isn't used for that factor (so blitzing is defense only).
  - Route: only pieces that end by the throw. Before or after the throw: only plays with a throw; a piece that is still going at the throw counts as after.
- **B5:**
  1. Ratio = share of pieces with this type at this level / share over all levels, itself included. Both are worked out inside each position first and then averaged over the positions that have the level, so a level doesn't look special only because of who plays there. For the factor position itself: against the average of the six positions.
  2. Main = finished pieces, cut-off pieces beside them. A ratio is reported if at least 10 pieces are expected. A high one also needs 10 players. **Clear** = the range doesn't include 1. The 10 largest each way = the most extreme clear ratios.
  3. **Shuffled:** every player gets the levels of random plays of another player at his position (position: players trade positions; moment and throw: the types trade places inside the play). 5 times. The share of clear ratios there is luck.
- **B6:** uncertainty gone (0% = nothing more than how common each type is), `lookup` from `p1/together4.py`, averaged inside players, players equal inside positions, positions equal.
  1. Each factor is scored on the pieces where it is filled. Beside it: what position alone gives on the same pieces.
  2. All together: a multinomial logistic regression on all factors as labels (C = 0.3), at most 60,000 pieces per layer and side. An additive model, because a tree model on 181 types takes too long.
  3. Player: his games dealt into two halves, 5 times. Types learned from one half, scored on the other: position alone, and position plus player (his own shares lean on his position's with the weight of 20 pieces).
  4. Shuffled as in B5, once.
- **B7:**
  1. Frames after the snap hold that have a layer 4 piece, so all four layers exist. Main = neither of the two pieces is cut off. All frames beside it.
  2. Ratio = share of frames with the pair / product of the two shares, both inside each position, then added over positions. Pairs with 20 players. The strongest = furthest from 1 by the nearer end of the range, so rare lucky pairs don't lead.
  3. Slid: the layers move around each play by a quarter, a half and three quarters of its frames, in random order over the layers, 5 times.
- **T2:**
  1. Unit = the four types at a frame, all frames with a layer 4 piece (the known 90,281 and 35,524). Held before the first angle piece is its own label, close only to itself, and still only to itself. Without cut-off frames beside it.
  2. **Version 1:** in order of share (positions equal, ties by type numbers), a combination joins the first type it is close to in all four layers, or starts a new one. A type is its first combination. A new combination joins the same way. If it is close to none, it gets the nearest and doesn't fit.
  3. **Version 2:** gap = path / 4 + the larger of speed / 12.5 and acceleration / 1.25 + angle / 1 + layer 4 / 0.75. Held against any angle type = the average gap between two frames' types. Average linkage on the most common combinations that hold half of the frames (plain counts, 3,707 and 854). **"As many types as version 1" = as many as version 1 makes from these same combinations,** because version 1 can make more types from all of them than there are base combinations. Also half and twice as many. The others go to the type with the smallest average gap to its members. Fits = that gap is at most the cut height.
  4. Made on games, on combine, and on both (each half of the weight; base = both base sets together).
  5. **Checks:** player halves (5 halvings, agreement 0 = luck, 1 = the same, over all frames); 0.5x and 1x noise with luck; fit on the other half's frames; second type: within 1.25 times the gap, and for version 1 also close to 2 or more types; slid layers (3 times).
  6. **Knows more:** 3 random frames per play, logistic regression on labels, the same model for every set: the new types, the four labels as four inputs, the combination as one label. C is 0.1 or 1, picked on the first fold for each set. Guessing position, moment, route (WR and TE, before the throw) and drill. Reported: uncertainty gone, guessed right, and the new types minus the four labels with a range.
  - Code `p1/phase2_frequency.py`, `p1/phase2_combinations.py`, `p1/phase2_freq_plots.py`, `p1/phase2_freq_report.py`, tests `tests/test_phase2_frequency.py`, `tests/test_phase2_combinations.py`.
- **Changed after seeing the first B6 numbers (Claude):** some were far under 0 (path types from coverage assignment without NO_ASSIGNMENT: -15%). With positions equal, a few pieces can carry a whole position, and leaning on the plain shares with a fixed weight of 20 was too little. The weight is now picked from 20, 100, 500, 2,500 and 1 million, inside the players it learns from. All factors got the same change, before any result was reported. The player rows got it too (tried inside the half he is learned from).
- **Changed after seeing the first T2 numbers (Claude):** "same or close type after noise" is always equal to "same" in version 1, because close first combinations never start two types. Instead: is the noisy combination close to the clean one in all four layers, with luck.
- **Changed after seeing the first B5 pages (Claude):** "at least 10 pieces expected" is now worked out as (sum of the positions' shares)^2 / sum of (share / pieces at the level). Before, 70 DB plays with no assignment counted as much as 3,200 DL plays but the rule didn't see it: a ratio of 5.7 came with 20 pieces where 22 were expected, and shuffled labels were clear in up to 33% of ratios. The ratios themselves are the same, fewer are reported.
- **Results (2026-12-23), `report.md` in `B5/`, `B6/`, `B7/` and `T2/` of `out/reports/phase2/`. Not judged by the user yet.**
  - **B5:** combine drills have 70 to 82% clear ratios (luck 7 to 8%). Games: position 52 to 78%, route 46 to 67%. Coverage assignment, layer 4: 27% with NO_ASSIGNMENT and 23% without (luck 7%). Speed: 38 and 32% (luck 18 and 9%). Cut-off pieces point the same way only 54 to 61% of the time.
  - **B6:** all factors together take away 4, 15, 5 and 8% of the uncertainty in games (path, speed, angle, layer 4) and 21, 34, 12 and 19% in the combine, mostly the drill. Coverage assignment without NO_ASSIGNMENT: 0.0% in all four. Player beyond his position: 0.0%.
  - **B7:** 592 pairs in games and 473 in the combine happen at least twice as often as their shares give (slid: 4 and 39). Angle with layer 4 is the closest, partly because both measure turning.
  - **T2:** version 1 makes 9,192 types in games (31 hold half of the frames) and 4,908 in the combine (24). In all 6 guessing tests every new set does worse than the four labels as four inputs. 83 and 70% of frames are close to 2 or more types.
  - **Checks:** 12 comparisons of B5, B6, B7 and T2 numbers with separate code (`p1/phase2_freq_check.py`), 0 wrong. **Full test suite:** 800 passed.
- **User's decision (2026-12-23), after B5, B6, B7 and T2:** the four labels stay separate. T2's types are saved for reference and not used by any later experiment.

## 2026-12-23: phase 2, A4, A1 and A2, logged before the code was written
- **User's request:** A4, A1, A2, in that order, then stop. A4 predicts every column of the frame row from time since snap, position and side, on unseen players (5 folds), per column and per block, and again with route or drill. Columns above 50% are flagged, and every table in A1 and A2 marks them. A1 and A2 on the full row (fill A, fill B, both) and the past-only row. Frames with any cut-off layer apart, A2 also with all frames. Time A1 and A2 on 1 play in 40 first, stop if the full run looks longer than 3 hours. Nothing committed, no winner, no pass marks.
- **Frames:** those with a layer 4 piece, LB and the 60 marked plays out. Three sets: **no cut-off layer** (main), **any cut-off layer**, **all**. `PHASE2.md` also asks for all frames in A1, so A1 has all three too. Still and held frames stay in.
- **The rows:** each fill = its numbers + position in the piece and log length of each layer, as in `scaling.json`. Held angle = 0 turned, 0 slope. Still in layer 4 has no average, so fill A gets 0 for its 6 numbers. Other blanks: left blank in A1, the average in A2, left out in A4. Columns that never change are left out.
- **A4:**
  1. Prediction = the average of the learning players at the same frame, position and side. It leans on the same average smoothed over 5 frames, and that on the average over all times. How strongly is picked from 5, 20, 100, 500 and 2,500 frames inside the learning players. Not only smoothed, because layer 4's place repeats every 4 frames.
  2. Share explained = 1 - squared error / squared distance to the learning players' average. Positions equal, sides half each, 95% range from 1,000 redraws of players. Also inside games and inside the combine alone, because A1 and A2 run per side, and position and side without time beside it.
  3. Per block: the average over its columns with the weights of `scaling.json`.
  4. **Flag:** above 50% over both sides, or inside the side the table is about, for the same set of frames.
  5. Route (WR and TE) or drill added: same position, time and label, leaning on the prediction without the label. Compared with that prediction on the same frames.
- **A1:**
  1. Rows: fill A, fill B, both, past-only. For comparison: only positions and lengths (they are in all full rows), and time since snap alone.
  2. Model: gradient boosted trees, the same for every row (learning rate 0.1, 31 leaves, at least 40 frames per leaf, up to 200 rounds, stopped on a fifth of the players that is neither learned from nor scored). A model that adds columns up can't see slid layers, because each layer alone looks the same.
  3. 5 random frames per play and set. Guessed: position, moment, route (WR and TE, before the throw), drill, with the levels of T2.
  4. **Real or slid:** after the hold, layers moved by 0, 1/4, 1/2 and 3/4 of the stretch in random order, inside the stretch without cut-off layers (or inside the cut-off stretch, or the whole play), so every layer alone has exactly the same frames. Stretches of 8 frames or more. As many slid as real frames, 50% is chance. In the past-only row: speeds move with speed, yards with path, turn and direction with angle.
  5. The same without layer 4, because layer 4 and the other layers measure some of the same things (speed, direction), and matching those gives real frames away.
  6. Scores as in B6 and T2: uncertainty gone and guessed right, players equal inside positions, positions equal, 95% from 1,000 redraws, and per position.
- **A2:**
  1. 2,000 frames per position, side and set. For each, the 20 nearest frames of other players, never from the same play (teammates share the play's outcome). Distance on the scaled row (S1). Ties broken at random. Rows: fill A, fill B, both (each half of the squared distance), past-only, and each block alone in fill A, B and both.
  2. Agreement on position, moment, drill (among all frames), route (among WR and TE frames before the throw), and outcomes. O1 is not decided, so these are only for this table: target and separation at the throw (WR and TE, before the throw), pressure allowed (OL, before the throw or no throw), expected points added (everyone, belongs to the play). Yes/no outcomes: share agreeing, and for plays with a yes, the share of neighbors with a yes. Numbers: average difference. Sacks and tackles for loss are too rare.
  3. Luck: (a) 20 random frames, (b) 20 random frames within 0.3 s of the same time, (c, Claude's addition) the same at his position too. Same frames to choose from as the neighbors, also other players and plays.
  4. How many different plays the 20 come from is reported.
  5. Drawings: 6 moments per position and side with their nearest frames from 5 different plays, with fill A and B together, and with the past-only row.
- Code `p1/phase2_rows.py`, `p1/phase2_clock.py` (A4), `p1/phase2_own.py` (A1), `p1/phase2_near.py` (A2), plots and report beside them, tests `tests/test_phase2_rows.py`.
- **Timing on 1 play in 40 (2026-12-23):** A2 took 9 s, about 10 minutes for the full run. A1 took 12 s, under an hour for the full run (drills had too few players in the sample to be timed, so that part is a guess). Under 3 hours, so both run in full.
- **Changed after seeing the first A1 numbers (Claude):** with 48 drills, the trees made a few wildly sure and wrong guesses, learned for only about 15 to 45 rounds and got worse with more columns (fill A and B together: 1.8% of the uncertainty gone at frames with a cut-off layer, with 56% guessed right). A penalty on extreme leaf values fixes it. 0, 10 and 50 were tried (and 50 with half the learning rate), looking only at the players that decide when to stop. **10 for every row and question.** All of A1 was run again.
- **Bug fixed in A1's score file:** the number of frames overwrote the name of the frame set. The scores were right.
- **Added to A2 after the first run (Claude):** the difference between the neighbors and frames of the same time (and the same time and position), with ranges from the same asked frames and the same redraws.
- **Known in A4:** at late frames that almost nobody reaches, the prediction leans on the average over all times. Yards so far in games come out 2 points low (84.2, plain averages give 86.3). At most 0.3 points for the other 15 numbers checked. No flag changes.
- **Added to A1 after seeing the results (Claude):** fill B without its direction columns, on the same frames and with the same model. Fill A has no direction, so fill B minus fill A mixes "how he did the type" with "which way he ran". Position, moment, route and drill only.
- **Results (2026-12-24), `report.md` in `A4/`, `A1/` and `A2/` of `out/reports/phase2/`. Not judged by the user yet.** Frames with no cut-off layer:
  - **A4:** time, position and side explain 30% of the row with fill A, 36% with fill B, 51% of the past-only row. Yards so far 83%, max speed so far 71%. Direction in games is flagged because of position (52% of its 60%).
  - **A1, guessed right, fill A / fill B without direction / fill B / both / past-only:** position in games 46.2 / 51.8 / 61.8 / 63.2 / 55.0, route 36.3 / 35.7 / 42.2 / 41.5 / 25.4, position in the combine 58.2 / 58.3 / 60.3 / 62.1 / 45.4, drill 66.1 / 65.2 / 67.6 / 72.2 / 40.0. Most of fill B's lead is direction. Real from slid: 91 to 92% (fill A), 97% (fill B).
  - **A2, nearest 20 that agree, fill A and B / past-only / same time:** drill 53.7 / 37.4 / 6.4, route 26.8 / 21.4 / 11.3, position in games 42.9 / 46.1 / 16.5. Targeted plays 20.2 against 17.2%, pressure allowed 16.4 against 12.4%.
  - **Time:** A4 5 minutes, A2 6, A1 15 (plus 5 for the added row).
  - **Checks:** a selection of numbers from A4, A1 and A2 worked out again with separate code agrees (`checks_step3.csv`). **Full test suite:** 809 passed.

## 2026-12-24: phase 2, C8, C9, D11 and D13, logged before the code was written
- **User's request:** C8, C9, D11, D13, then stop. C8 reports the between-player share with its range, and lists the types where it is highest and lowest per layer and position. D11 shuffles rising and falling speed pieces separately. D13 uses the corner version of path cuts, tested on the hand-worked paths first, with the saved version beside it, and says 2 of 3 layers everywhere. Time D13 and C9 on 1 play in 40 first, stop if over 3 hours. Nothing committed, no winner, no pass marks, development players only, LB and the 60 marked plays out.
- **Direction (user):** "option 3 from the thread", for every later experiment that compares fill A with fill B. **Claude Code doesn't have that thread, so the content is still open** (noted in `PHASE2.md`). None of these four compares the fills.
- **Everywhere:** finished pieces, games and combine apart, by position, positions equal in "all". Ranges: 1,000 redraws of players inside positions.
- **C8:**
  1. A type counts at a position with at least 20 players and 100 finished pieces there (S4).
  2. Between-player share = how much of the spread from piece to piece goes along with the player. A player's games are dealt into two halves, 10 times. What the two halves have in common across players (their covariance, players weighted by pieces) is the between-player part. Total = between + the spread inside players. 0% = knowing the player says nothing. Because the halves are separate games, luck gives 0 on average and it can come out below 0.
  3. Combine: no games, so whole reps are dealt into halves, and each number is first taken minus the average of its drill at his position (10 players or more), because which drill he runs isn't how he does it.
  4. A type's share = the average over its numbers. "Highest and lowest" = by that average, 3 each per layer and position. The highest of many is partly luck, so the range is beside it.
  5. Luck: whole games (combine: reps) handed to random players at the same position.
  6. Beside it (Claude's addition): games minus the average of his lined-up position, because a position group mixes roles (for example a tackle and a center).
- **C9:**
  1. Same size rule as C8. Two sets of frames: no cut-off layer (main) and all frames.
  2. Per type: the 5 most common types of each other layer with their shares, and 5 numbers: speed kept (average end speed / average start speed of the speed pieces he is in at that time, so pieces that start near 0 don't blow it up), frames per piece, share of frames in a layer 4 dip, the same for rise and fall, and layer 4 direction (games: own way, combine: first direction. Never mixed).
  3. Luck = the other layers' frames shuffled inside the play, worked out exactly: every frame gets the average of its own play. It says what goes with the type beyond which play it is. It doesn't take away the time in the play.
- **D11:**
  1. Pairs of neighboring finished pieces in the same play. 200 shuffles of the order inside the play. Speed: rising (ends faster than it starts) and falling pieces shuffled separately, each staying in its own places. Path: beside it, with last pieces.
  2. Per position, over all positions, and by moment: the pair's border in the 1st second, the 2nd second, or later (B5's levels) (in a shuffled play the borders move with the lengths).
  3. A pair is reported if 10 or more players have it and it comes more often than in 97.5% of the shuffles. Luck: how many pairs would pass if one of the shuffles were the real order. Pairs that come less often are only in the csv.
  4. Gap level: average gap between neighbors, real against shuffled.
  5. Beside it (Claude's addition): the first piece stays first and only the rest is shuffled, because every play starts from almost standing still, and that alone gives an order.
  6. Drawn: 20 pairs per layer, by the low end of the range of real / shuffled.
- **D13:**
  1. **Corner rule:** a path cut between two pieces moves back to the point inside the piece before it where two straight lines recover the most path (`corner` in `p1/together.py`), then to the first frame at which he has traveled that far. Tested on the hand-worked paths before anything runs.
  2. Path (corner), speed and angle count. Layer 4 doesn't. **Agreed = 2 of 3 layers**, all 3 beside it. Cuts within 1 frame, or within 2 frames, of the first cut of a moment belong to it (the rule behind the 2.1 and 3.7%). The saved path cut beside it.
  3. Luck a: each layer slid around the play by at least a quarter from the others (S10), 50 times. Luck b (Claude's addition): path, speed and angle from three different players at the same position (combine: same drill) with plays of nearly the same length, on the same clock, 20 times, because cuts also share the time since the snap.
  4. A boundary's frame = the average frame of its cuts, rounded. Boundaries per play and per 10 s.
  5. Move = the stretch between two agreed boundaries, from the snap to the end. The last one ends because the play did, so it is kept apart. Pieces inside = those with at least half of their frames in the move, or else the one at its middle.
  6. Drawn: 6 random plays per position and side as pictures with the four strips. The viewer itself isn't changed.
- Code `p1/phase2_inside.py` (C8, C9), `p1/phase2_follow.py` (D11), `p1/phase2_agree.py` (D13), plots, report and check beside them, tests `tests/test_phase2_moves.py`.
- **Added to D13 after seeing the drawings (Claude):** the two kinds of luck also per pair of layers (path and speed, path and angle, speed and angle; a moment with all 3 counts for each). Angle cuts at the start and end of a turn and the corner is in the middle, so one pair can meet more often than the clock gives while another meets less often, and the total hides both.
- **Results (2026-12-24), `report.md` in `C8/`, `C9/`, `D11/` and `D13/` of `out/reports/phase2/`. Not judged by the user yet.**
  - **C8, average between-player share inside a type, games / combine:** path 1.2 / -0.5%, speed 6.0 / 10.1%, angle -0.6 / 2.2%, layer 4 1.5 / 2.0%. Minus his lined-up position, speed 2.9% and layer 4 0.8% in games.
  - **C9:** the most common other type, real against shuffled inside the play, games: angle to layer 4 28 and 9%, speed to layer 4 27 and 15%, path to layer 4 17 and 15%, path to speed 7 and 6%.
  - **D11, pairs more often than shuffled in games (by luck):** path 36 of 144 (4.4), speed 202 of 280 (5.5), angle 262 of 757 (23.7), layer 4 540 of 1,167 (44.1). With the first piece kept in place: 5 (2.5), 70 (1.9), 221 (24.3), 536 (45.2).
  - **D13, agreed (2 of 3 layers, path at its corner, within 2 frames), real / same clock / slid:** games 1.36 / 1.35 / 1.13 per play, combine 1.85 / 1.88 / 1.70. All 3 layers 0.11 / 0.10 / 0.05 and 0.25 / 0.23 / 0.11. Within 1 frame, path corner and speed 0.28 against 0.20 on the same clock in games, path corner and angle 0.25 against 0.33. 2.4 and 2.7 moves per play.
  - **Time:** seconds each (D13 34 s, C8 and C9 10 s, D11 8 s). The samples on 1 play in 40 took 2 to 3 s.
  - **Checks:** a selection of numbers from all four worked out again with separate code agrees (`checks_step4.csv`). **Full test suite:** 828 passed.

## 2026-12-24: phase 2, D12, logged before the code was written
- **User's decisions:** direction is its own block beside the four layers, neither fill contains it, and every table comparing fills reports fill A, fill B, direction alone, and all three. T4: the line still held both choices, so it is open. D12 only, then stop. Stop too if the full run looks longer than 15 minutes.
- **Unit:** a cut where the type changes (all four layers, saved path cut). Left out and counted: a cut-off piece on either side, and cuts without the whole window (0.5 s before to 1 s after) inside the play. Layer 4's still = type 0.
- **Numbers per cut, at frame c:**
  1. Speed lost = speed at c - 5 minus the lowest from c to c + 10. Below 0 = he only got faster.
  2. Frames to recover = from the cut to the first frame back at 90% of the speed at c - 5, after falling under it within 1 s. 0 = never fell under it. Capped at 20 frames. Never recovers = not within 20 frames. If the play ends before that is known, blank and counted.
  3. Different layer 4 types from c - 5 to c + 10, and whether one of those pieces has the dip mark.
  4. Amount turned = all turning of the angle pieces inside the window, both ways added up. Direction change = the net change from start to end of the window, 0 to 180.
- **A layer's own numbers are marked with \* and kept out of the plain answer's comparisons:** speed cuts: speed lost, recover, never. Layer 4 cuts: types passed and dip. Angle cuts: both turning numbers.
- **Pairs:** at least 20 players and 100 cuts on that side, all positions together. The usual cost (average, middle, 10 and 90%) is given per position where 10 players have it. At one position alone, path and speed would keep only 1 or 2 pairs. "All" = the average of those positions.
- **Costliest and cheapest:** by average speed lost. Speed cuts by frames to recover, because speed lost is how they are cut. 10 each, or half of the pairs if there are fewer than 20.
- **Per player:** cost minus the average for that pair at his position (10 players or more), averaged over his cuts. Between-player share as in C8, positions with 20 players and 100 cuts, positions equal. Halves: whole games (combine: reps) dealt 10 times, 5 cuts or more in each half, correlation inside positions with 10 or more players, positions equal.
- **Luck:** the same cuts at random frames of the play (averages exact, over every frame with a whole window; shares and halves from 5 draws), and games (reps) handed to random players at the same position.
- **Beside it (Claude's additions):** the same clock time in another player's play at the same position (combine: same drill), because D13 showed how much the clock does. Shares minus his speed going in (a straight line per pair and position), because who runs faster has more to lose. Minus his lined-up position (games) and minus the drill (combine, 10 players), as in C8.
- **Pairs with a between-player share above luck:** share above 97.5% of 200 shuffles of the players. 2.5% pass by luck.
- **Games against combine:** per player the pairs he has at least 5 cuts of on both sides, his cost minus the usual on each side, averaged over those pairs, correlation inside positions. Beside it: pairs with fewer cuts, if all his shared pairs together have 5 on both sides.
- Code `p1/phase2_cost.py`, tests in `tests/test_phase2_cost.py`.
- **Added after seeing the results (Claude):** pairs with *any* number above luck need their own luck, because each pair has up to 7 tries. It is the share of shuffles in which any number of the pair passes (the two groups of numbers put together as if independent, so about right).
- **Mistake found by the separate check and fixed (Claude):** amount turned first came from the angle pieces' fitted slope. The slope and the layer's own amount turned differ by up to 25 degrees per piece. It now uses the amount turned, spread evenly over the piece. All of D12 was run again.
- **Results (`out/reports/phase2/D12/report.md`), 1.5 minutes, all 11 separate checks pass, 836 tests pass:**
  - The cost depends on the pair: angle in games from 3.0 yd/s lost (1 to 7) to 1.1 gained (7 to 1), 0.4 at random frames. For layer 4 part of this is built in, because its types use speed change.
  - Between players: under 1% in games for angle and layer 4, about the same at random frames. Steadiest is never recovering: halves 0.26 (layer 4) and 0.21 (angle), at random frames 0.24 and 0.15.
  - Combine: almost nothing. Minus the drill, layer 4 speed lost 0.10 and never recovering 0.09 between halves.
  - Pairs above luck, layer 4 in games: 56 of 152, 21 expected. Angle 10 of 64, 9 expected.
  - Games against combine on the same pairs: nothing with 5 cuts on both sides. Path and speed have 2 to 4 cuts per player in large pairs, too few.
  - Not judged by the user yet.

## 2026-12-24: phase 1 check, step 0 (the shared setup), logged before the code was written
- **User's request:** test path, speed, angle and layer 4 one at a time with the same tests (`CLAUDE_phase1_check.md`, saved word for word from the user's paste). Step 0 only: build and check the shared setup, report, stop. No pass marks, no winner, no layer changed, nothing committed.
- **User's additions at approval** (also in the spec, marked): (1) `others()` knows the moment being compared, only plays still running then count, and it returns how many other plays each play has. In the report by position and drill, fewer than 5 marked. (2) Every later noise test reports the 2023-24 and 2025 combine apart.
- **Plays:** `together_run.allowed` and `tracking`: 17,256 game plays, 5,344 reps, the 60 marked plays out. LB kept, marked, in no total.
- **Settings:** a cut comes back within 2 frames, one to one, closest first (S1). 18 average speed groups (S7), the borders of `fixed4_sequences`. Tiny types: under 10 players, as saved with each layer. Ranges: 1,000 redraws of players inside positions.
- **Claude's choices:**
  1. 0.5x and 1x noise use the same random draw per play, so 1x is the same wobble at twice the size. Seed: 20261226, side, id.
  2. The combine gets the same noise as games, rounded to 0.01 yd, not put back on its 1/30 yd grid.
  3. Beside it, a small table of how much still players wobble in games, 2023-24 and 2025. The noise model was measured on games only.
  4. Still pieces (layer 4 type 0) have direction group 0.
  5. Other plays: another player, same position (combine: same drill too), and the shorter play has at least 80% of the frames of the longer one. The drill or the position is let go when it is what is tested. Still running at a moment = has a frame there.
  6. How many other plays there are is counted at 0, 1, 2, ... seconds, for as long as the play itself runs.
- **Checks:** every cut and type made again equals the saved one, on all plays. 200 random plays (100 games, 100 combine) worked out from the raw csv with separate code. Angle cuts get a weaker check there: adding, removing or moving a cut by up to 3 frames may not fit better.
- Code `p1/check1_setup.py`, `p1/check1_setup_check.py`, `p1/check1_setup_report.py`, tests `tests/test_check1_setup.py`. Output `out/reports/phase1_check/setup/`.
- **Mistakes in the separate check, found and fixed (Claude):** a loose tie rule for speed, and the combine's ball rows weren't left out (8 reps couldn't be rebuilt). One run of the check left out the whole combine without failing, so it now stops if any play is missing.
- **Found on the way:** saved positions are rounded to about 0.000004 yd. In the 2023-24 combine (1/30 yd grid) two frames can be exactly equally fast, and that rounding decides which one gets the speed cut. The other frame is 1 to 3 frames away. 9 of 300 combine reps and 1 of 300 game plays. Counted as ties. Nothing was changed.
- **Results (2026-12-24), `out/reports/phase1_check/setup/report.md`. Not judged by the user yet.**
  - All cuts and types of the four layers made again equal the saved ones, on 17,256 game plays and 5,344 reps.
  - Fewer than 5 other plays at the start: 17 of 17,136 game plays, 100 of 5,307 reps (LB out). At 8 s in the combine 6.9%, at 14 s in games 51.5%. 18 of 92 pairs of position and drill have fewer than 5 for the middle rep.
  - Still players wobble 0.040 yd in games, 0.052 in the 2023-24 combine (41 stretches) and 0.040 in 2025 (39). The noise model comes from games only.
  - Separate code on three sets of 200 plays: 0 wrong. Angle cuts only by the weaker check.
  - **Time:** 1 minute 45 s. **Full test suite:** 844 passed.

## 2026-12-24: phase 1 check, step 1 (do the pieces hold up?), logged before the code was written
- **User's decisions:** step 0 approved. O1: no extra split of players, the 75 locked players are used once, at the very end, all four layers together. O2: the 60 plays are not marked by hand and stay out. O3: made-up plays for path, speed and angle. All in `CLAUDE_phase1_check.md`.
- **Real plays:** noise 0.5x and 1x (step 0's copies), first 5 and 10, last 5 and 10 frames and the last third removed. Every changed play goes through the whole layer again. Layer 4, average speed and direction have no cuts.
- **A cut comes back** within 0.2 s, one to one, closest first, 0.1 and 0.3 s beside it. Path at the saved cut (main) and at its corner. Path's old 0.5 yd rule beside it, for noise in games.
- **Main chance:** per cut, 20 random other plays (`others()`, moment = the cut's time) that got the same change and still run at that time after it. Fewer than 5 = the cut is left out on both sides and counted, and shown in a second table. **Older chance:** the same number of random cuts in the changed play, 20 draws, each layer's smallest piece kept.
- **Splits:** position, speed at the cut (2, 4, 6 yd/s), and size: path corner (30, 60, 90, 135 degrees), speed's smaller change beside the cut (0.8, 1.6, 3 yd/s), angle's change of slope (30, 60, 120 deg/s). Games, combine 2023-24 and combine 2025 apart in noise. Games and combine apart in removed frames.
- **User's addition:** for removed frames, the share that came back by distance from the removed edge: under 0.5 s, 0.5 to 1 s, over 1 s, the same groups for all layers.
- **Made-up plays,** 6,000 per set, at no noise, 0.5x and 1x (one draw per play, the same at every level), new seeds.
  - **Set A (path, angle):** `plan`, `lay`, `positions`, 0 to 4 turns, speed curve from a random real game play (positions drawn evenly, LB and the 60 plays out), half with a turn over the slowest moment.
  - **Set B (speed):** 0 to 5 changes, sizes 0.1, 0.2, 0.3, 0.5, 0.8, 1.5, 3, 5 yd/s (each up to 10% off), 3, 5, 8, 12, 20, 30 frames, at most 7 yd/s2 on average, even or slow-fast-slow, level for 0, 5, 10 or 20 frames, speed between 1 and 9.5 yd/s, 1 to 3 turns in half of them. No changes: 30 to 80 frames at one speed. At least 30 frames.
  - **Right, angle:** start and end of every turn. **Path:** one cut per turn, its corner inside the turn or within 0.2 s. **Speed (user):** highs and lows between changes of 0.4 yd/s or more on the planned curve, before noise or smoothing. A small dip inside a bigger rise doesn't end it. Anywhere in a level stretch is right.
  - Set B is shown with and without turns apart (user).
  - Invented angle and path cuts split in inside a turn and outside. A turn's start or end where the slope doesn't change is left out and counted.
- **Claude's settings:** (1) removing the first frames also removes everything before the snap. (2) "Could still be there": the layer's own rule allows a piece that short: path 1 yd from a new start and any length before a new end (its last piece has no minimum), speed 3 frames, angle 1 frame. (3) Other plays in the combine can be from either draft year. (4) "No noise" is still rounded to 0.01 yd. (5) Ranges on made-up plays redraw plays. (6) A play needs 6 frames left after a change.
- **No ranking of the layers by the made-up plays, and no setting changes because of any result.**
- Code `p1/check1_pieces.py`, `p1/check1_made.py`, `p1/check1_pieces_report.py`, `p1/check1_pieces_check.py`, tests `tests/test_check1_pieces.py`. Output `out/reports/phase1_check/step1/`. Stop and ask if the full run looks longer than 15 minutes.
- **Results (2026-12-24, `out/reports/phase1_check/step1/report.md`).** All 22,600 plays, 1,284,100 cut comparisons, made-up plays 6,000 per set. About 6 minutes in all.
  - Came back within 0.2 s, games / combine. 0.5x noise: path 98.2 / 98.3, path corner 91.8 / 89.0, speed 95.2 / 95.7, angle 92.5 / 92.2%. 1x: 96.0 / 96.3, 88.1 / 85.4, 90.4 / 91.7, 85.9 / 87.2%. Other plays (chance): 18 to 46%.
  - Without the first 10 frames: path 74.5 / 84.3, speed 93.7 / 98.6, angle 90.8 / 92.2%. Over 1 s from the edge: path 77 / 88%, speed and angle 98% or more. Without the end: path 99.6% or more, speed 91 to 97%, angle 87 to 94%.
  - Made-up plays at 0.5x: path finds 66.2% of turns (random cuts 36.9%), 5 to 15% of the 15-degree ones. Angle finds 67.8% of starts and ends (28.5%). Speed finds 91.2% without turns and 87.6% with turns (23.3 and 30.2%).
  - One constant speed, no noise: speed cuts in 57% of the plays with turns, in 0% of the straight ones.
  - The two combine groups are close in every row. Leaving out plays with fewer than 5 others changes nothing by more than 0.2 points.
- **What went wrong on the way:** the full run stopped while making the tables, because `ranges` leaves LB out and the LB table was only LB. LB now has plain shares, and the tables were made again from the saved cuts (counts equal the sample run). The separate check first counted angle's chance without one-to-one matching (40.6 against 37.2%), and was corrected (36.7%).
- **Checks:** all OK. Full test suite 852 passed, before the fix to the tables. This step's 8 tests were run again after it.
- Nothing committed. Stopped here for the user.

## 2026-12-24: phase 1 check, can the path layer be dropped? (logged before the code was written)
- **User:** step 1 is judged. Plan approved with the three extra rows and 2 s as the main look-back. The line, path at half weight and the difference 1 - 4 are the user's, word for word in `CLAUDE_phase1_check.md` section 5a. Nothing is remade or deleted.
- **How I read the line where it left room (set before the run):**
  - It is read at start 0, the main start. The other three starts are shown beside it.
  - "Drills" = the six positions averaged, "position" = the first random pick of plays.
  - "Both weights" also counts for 3 - 2: look-back has to pass against row 2 at full and at half weight.
- **Look-back:** layer 4's smoothed frames, from the window's last frame back 10, 15 or 20 frames, never before frame 0. Net turn = turns between frames added up with their sign, then without sign, as in layer 4. Prepared like layer 4's features (log, cut off at 0.1 and 99.9%, divided by the spread; positions equal, games and combine half each), both numbers the same weight. Under 1 yd traveled = no look-back, treated like still: its gap to any look-back is the average gap.
- **16 groups:** each number in 4 groups of equal weight. Gap = distance between the group averages.
- **Weights:** every part is divided by its average over the compared pairs and counts the same, path half in "row 2, half". With direction = direction is half of the total.
- **Plays:** routes = the 3,217 WR plays of `fixed4_direction`, ended at the throw. Drills = the 5,277 reps of `fixed4_sequences`. Position = games with a throw and at least 11 frames after the snap, LB out, up to 10 random plays per player, ended at the throw, three picks. Same rules for partners (other player, 80% of the length, 20 partners, 5 players with the same label) and 300 redraws of players (position: inside each position, six positions equal).
- **Also:** noise 0.5x and 1x from step 0's copies, everything cut again, 2023-24 and 2025 apart. Windows with a full 2 s only. Shuffled labels.
- Code `p1/pathneeded.py`, `p1/pathneeded_run.py`, `p1/pathneeded_check.py`, `p1/pathneeded_report.py`, tests `tests/test_pathneeded.py`. Stop and ask if the full run looks longer than 15 minutes.
- **Results (2026-12-24, `out/reports/phase1_check/path_needed/report.md`), 11 minutes:**
  - **The line:** path can go: yes. Look-back can replace path: yes. Look-back earns its place: no.
  - 2 - 1 (full / half weight): routes -0.1 / +0.2, with direction -0.1 / 0.0. Drills 0.0 / +0.4, with direction -0.3 / -0.1. Position -1.5 / -0.7. Highest top of a range +0.6. Over all starts, noise levels, years, picks and the slip +0.95.
  - 3 - 1: routes 0.0, with direction -0.2 (-0.3 to -0.0). Drills +2.6, with direction +0.7. Position -0.3 (-0.6 to -0.1).
  - 1 - 4 (angle): routes -0.2 and -0.2, drills -0.1 and -0.3, position -1.8.
  - Path helps DB drills without direction (+1.5 and +1.2), TE and OL get worse.
- **Weak spot of look-back:** net turn follows layer 4's rule, so wobble while standing counts. About 34% of look-backs in games start while he still stands (400 plays). Not changed after the run.
- **Checks:** all OK, 28 known numbers exactly the same, 857 tests passed. The look-back check first used the angle layer's rule for standing still (928 of 12,375 differed). The check was corrected, not the run. 5 of 4,125 are exact half turns.
- Nothing committed. Stopped here for the user.

## 2026-12-24: v3.0 features, step 0 (build the features), logged before the code was written
- **User:** a new phase 1 with 4 layers of 4 moves (speed and angle, back to back and sliding) and 45 features. The request is saved as `CLAUDE_v3.0_features.md`. Only step 0 now, then stop. Nothing is dropped, compared or ranked.
- **User's changes to the request:**
  - Feature 7 = average speed ÷ his top speed **in that play**, not over all his plays. Blank when that top speed is under 0.5 yd/s. Report how many windows, by position and side.
  - The 200 windows worked out again: 100 games and 100 combine, 25 from each of the four starts in both.
- **Plays:** the 17,256 game plays and 5,344 reps of `phase1_check/setup`, smoothed as in layer 4. Windows start at every frame. `shift` = first frame's remainder by 4: shift 0 = back to back, all four = sliding.
- **Claude's small choices:**
  1. 41: speed = the average speed of that move. The move with the largest size counts, with its sign.
  2. 42, 43, 44: the first one if two are equal. Moves are numbered 1 to 4, frames 1 to 5.
  3. 25: turns under 2 degrees are skipped, then changes of side are counted in what is left.
  4. 32: the point is one of the 5 frames, so only 3 places are possible. Also blank where 27 bulge is blank.
  5. 53, 59, 60: the start is the snap frame (combine: first frame), on the smoothed path.
  6. 66: the same 5 frames as the window, raw to smoothed.
  7. 7 and 10 are saved in %.
  8. Body weight = `combine_weight` in pounds x 0.45359237. All 433 players have one.
  9. 41 has two columns (41a without weight, 41b with), and 58 is saved but is not one of the 45: 47 columns.
  10. Saved with 7 digits (float32). The checks run before that rounding.
- Code `p1/feat3_setup.py`, `p1/feat3_setup_check.py`, `p1/feat3_setup_report.py`, tests `tests/test_feat3_setup.py`. Output `out/reports/v3/features/setup/`. Stop and ask if the full run looks longer than 15 minutes.
- **Results (2026-12-24), `out/reports/v3/features/setup/report.md`. Not judged by the user yet.**
  - 318,655 windows back to back and 1,240,902 sliding, on all 22,600 plays, 47 columns.
  - Feature 7 is blank in 4 sliding windows (1 back to back), all from one OL game play, all still. 0 everywhere else.
  - Blank a lot (back to back, still and LB out): 42 73%, 43 38%, 32, 26 and 39 36%, 44 17%, 38 12%, 10 5%, 23, 27, 29 and 53 2%.
  - 6 distance run and 1 average speed: correlation 0.9999. In the first window of a play (6%) 53 equals 29, and 58, 59 and 60 are 0.
- **Went wrong and fixed:** (1) in 3 windows two turns were equally sharp and rounding in the 13th decimal picked one. "The first one counts" now holds there too, also for 32, 41, 42 and 44. (2) An exact half turn (739 windows) has no left or right, so 214 mirrored windows can't change the side of 19. Counted as ties. (3) The separate check stopped on a window with an exactly still frame. The check was corrected, not the features.
- **Checks:** all OK. Separate code on three sets of 200 windows: 0 wrong. Full run 51 s. Full test suite 866 passed.
- Nothing committed. Stopped here for the user.

## 2026-12-24: v3.0 features, step 1 (broken, flat or noisy?), logged before the code was written
- **User:** go ahead with step 1 of `CLAUDE_v3.0_features.md` (section 5). Nothing is dropped. Stop after the report.
- **Windows:** back to back is the main run, the same tables once on sliding. Still windows and LB out (still = in the clean play). Positions equal, games and combine half each. In the three year groups positions are made equal again. Speed groups (clean average speed, 2, 4, 6 yd/s) keep the main weights.
- **Noisy versions:** step 0's features built again from the saved copies at 0.5x and 1x, and for games from raw x, y on the 1/30 yd grid at a random offset (seed 20261231 with the play's number). Every version is smoothed again, the same frames are compared, and 7 gets its top speed from the noisy play.
- **Claude's settings:**
  1. Wild = 99.9% value ÷ 99% value of the sizes (without plus or minus).
  2. Most common value = exactly the same number (to 1 in 100,000 of the spread). "How many values hold 90%": the 1% to 99% range is cut in 100 steps. Features with only a few possible values (8, 25, 42, 43, 44) are counted as they are.
  3. Order kept = weighted rank correlation, on windows where both versions have a value. How often a blank appears or disappears is given beside it.
  4. Size = middle change ÷ the feature's standard deviation, clean, over games and combine together. The same ruler in every group.
  5. For the features with a few values also: how often noise gives another value.
- **Marks, only to point things out, not pass marks, set before the run:** blank = 20% or more. Wild = over 5 times. Flat = the most common value holds 50% or more, or 5 or fewer values hold 90%. Noisy = order kept under 0.90 at 0.5x in games, combine 2023-24 or combine 2025. Slow = the same under 2 yd/s. Grid = order kept under 0.90 on the grid.
- **Worst first** = most marks, then lowest order kept at 0.5x.
- Code `p1/feat3_trust.py`, `p1/feat3_trust_check.py`, `p1/feat3_trust_report.py`, tests `tests/test_feat3_trust.py`. Output `out/reports/v3/features/step1/`.
- **Results (2026-12-24), `out/reports/v3/features/step1/report.md`. Not judged by the user yet.**
  - Nothing is wild (largest jump 2.5x, 16 dip or burst). 17 of 47 columns stand out, 30 don't.
  - Order kept at 0.5x, both sides together: 25 0.42, 26 0.64, 66 0.70, 16 and 32 0.71, 18 0.73, 43 0.76, 42 0.78, 24 0.79, 17 0.86. 27 0.92 and 29 0.93 dip under 0.90 in games (rounded 0.89 and 0.90). All others 0.94 or more.
  - Grid: games on the 1/30 yd grid get the middle wobble (0.0097, was 0.0033) and jerk (6.1, was 3.7) of the 2023-24 combine (0.0095 and 6.0). 2025: 0.0014 and 2.9.
  - One value: 25 98%, 8 92%, 26 91%, 16 80% of windows. Blanks of 26, 32, 39 and 43 are mostly fast, straight running.
  - Sliding: the same order of features (rank correlation 0.998).
- **The separate check first differed in 1 of 8,460 numbers:** it rounded the noisy x and y to float32, and they are saved in full. The check was corrected (`again` in `p1/feat3_setup_check.py` got a setting for it), not the features. Step 0's check was run again after it: 0 wrong.
- **Checks:** all OK. Full run 91 s. Full test suite 870 passed.
- Nothing committed. Stopped here for the user: which features go on to step 2?

## 2026-12-24: v3.0 features, step 2 (how related are they?), logged before the code was written
- **User, step 1 is judged:** 8 features stop: 16, 18, 25, 26, 32, 42, 43, 66. The other 37 go on, including 17, 24 and 39. 58 keeps its own row. Nothing saved is deleted.
- **User, O1:** the split into speed and angle happens after step 2 and before step 3. Step 2 runs on all 37 together. Step 3 tests a feature only against its own layer. A feature can be in both. `CLAUDE_v3.0_features.md` is updated (status, sections 1, 6, 7, 8, O1).
- **User, added to the report:** order kept and % blank next to each family. A table of what each feature is worked out from, facts only. "Could be a copy" for pairs just under 0.9 where one has order kept under 0.95.
- **Windows:** back to back, the same once on sliding. Still windows and LB out. Positions equal, games and combine half each. Each pair uses the windows where both have a value.
- **Claude's settings:**
  1. Close = the larger of the two rank correlations, plus or minus ignored (one up and one down is also a copy).
  2. Families: the two closest groups are joined first, as long as every pair in the new family is at or over the line. A feature can be close to a family it isn't in. That is listed.
  3. A tells about B: A in 20 groups of equal weight (equal values stay together), the average rank of B per group from 4 of the 5 player folds, scored on the fifth. Under 0 is shown as 0.
  4. A covers B one way = A tells 81% or more about B (what a rank correlation of 0.9 would give), and B tells less than 81% about A.
  5. "Just under 0.9" = 0.80 to 0.90. Order kept = 0.5x, games and combine together.
  6. 58 is in the grid and the covers, but in no family.
  7. The top 30 pairs by speed group: the closest 30 without 58. Ranks are made again inside each speed group.
- Code `p1/feat3_related.py`, `p1/feat3_related_check.py`, `p1/feat3_related_report.py`, tests `tests/test_feat3_related.py`. Output `out/reports/v3/features/step2/`.
- **Results (2026-12-24), `out/reports/v3/features/step2/report.md`. Not judged by the user yet.**
  - At 0.9, 28 of the 38 columns are in 8 families: 1, 2, 3, 4, 5, 6, 28, 40 / 9, 11, 13 / 10, 12 / 19, 20, 21, 22, 23, 27, 29 / 34, 35 / 36, 37 / 39, 44 / 41a, 41b. In none: 7, 8, 14, 15, 17, 24, 38, 53, 59, 60. 14 is 0.94 close to 9, 15 is 0.93 close to 44.
  - One way: 9 tells 96% about 11, 11 tells 21% about 9. 10 against 12: 95 and 12%. 19 against the other turning features: 87 to 99%, the other way 0%.
  - Could be a copy: 27 / 34, 27 / 35, 20 / 34, 20 / 35 (0.80 to 0.81).
  - Start, end, highest and lowest speed are much less close at about the same speed (4 and 5: 0.97 over all, 0.48 under 2 yd/s).
  - Sliding: the same families at 0.9 and 0.95. At 0.8, 10 and 12 join 9, 11 and 13, and 7 leaves the speeds.
- **Checks:** all OK. 87 pairs worked out again with separate code: 0 wrong. Full run 93 s. Full test suite 875 passed.
- Nothing committed. Stopped here for the user: who stays from each family, and which features go in the speed and the angle layer?

## 2026-12-24: v3.0 features, step 3 (what does each feature add that the others don't?), logged before the code was written
- **User, step 2 is judged:** 13 features go on. Speed: 1, 7, 9, 10, 15, 17, 36, 41a. Angle: 20, 24, 34, 36, 38, 53. 36 is tested in both. 19 (only its side), 59 and 60 are saved beside each window, in no layer. Body weight is not used (O4). 58 stays open, in no layer. Everything else stops, nothing saved is deleted.
- **User:** one run per layer. "What is lost" = rebuild all 37 features of step 2 at every point, from the speed list, the angle list, and both full lists together, split by what a feature is worked out from. 19 only its size, 59 and 60 out of the averages. Say which dropped features both lists can't rebuild well. `CLAUDE_v3.0_features.md` is updated (status, sections 1, 7, 8, O2, O4).
- **Claude's settings:**
  1. What is guessed = the feature's rank, as in step 2's "A tells about B". Replaceable = 1 - squared misses ÷ squared spread, over windows of players the model hasn't seen. Under 0 is shown as 0.
  2. Boosted trees: scikit-learn's `HistGradientBoostingRegressor`, 200 rounds, learning rate 0.1, 31 leaves, at least 50 windows in a leaf. Blank inputs stay blank, the model can use that. Windows where the guessed feature is blank are left out.
  3. Straight line: ordinary least squares on the ranks. A blank input gets the average and an extra column that says it was blank.
  4. Learning: 40,000 windows per seed, the same number for each of the 12 pairs of position and side. For each fold the windows of the other four are used (about 32,000). One model for games and combine, scored together and apart.
  5. Scored on all back-to-back windows, usual weights. Ranges: 1,000 redraws of players inside positions.
  6. Seeds 20261231 (the 5 saved folds) and 20261232 (players dealt again inside each position).
  7. Order: the most replaceable one, games and combine together, goes out first, for each seed by itself. Both orders are followed if they differ, each with both seeds.
  8. Noise share = 1 - (order kept)² from step 1 at 0.5x: the part of a noisy version's spread that the clean one doesn't explain. **Mark "could be noise"** if it is half or more of what is the feature's own.
  9. **Can't be rebuilt well** = under 80% from both lists together, in either seed. Set before the run.
  10. A feature that is still in the list counts as 100% rebuilt. 19's size is exactly 20, so it counts twice in the averages.
  11. Sliding: the main table and the order once more, not the curve.
- Code `p1/feat3_adds.py`, `p1/feat3_adds_check.py`, `p1/feat3_adds_report.py`, tests `tests/test_feat3_adds.py`. Output `out/reports/v3/features/step3/`. Stop and ask if the full run looks longer than 15 minutes.
- **Results (2026-12-24), `out/reports/v3/features/step3/report.md`. Not judged by the user yet.**
  - **Its own, speed:** 17 37%, 36 34%, 7 18%, 15 2.7%, 41a 1.2%, 1 1.1%, 9 0.1%, 10 0.0%. **Angle:** 24 79%, 53 66%, 20 13%, 34 0.7%, 36 0.5%, 38 0.4%. Noise could explain most of what is its own for 17 and 20 (and for 9, 10, 15, 34, 36 in angle, 38 and 41a, where little is left to explain).
  - **Order, both seeds the same.** Speed: 10, 9, 15, 1, 36 (left: 7, 17, 41a). Angle: 38, 34, 20 (left: 24, 36, 53). Sliding: the same.
  - **Rebuilt on average, 36 columns.** Speed list with 8, 7, 6, 5, 4, 3 features: 94, 94, 92, 91, 85, 71%. Angle list with 6, 5, 4, 3: 83, 83, 73, 60%. Both full lists: 99%.
  - **Under 80% from both lists:** only 60 (79%). 59 is at 81%. Both are saved beside. The other dropped columns: 94% or better, lowest 40 (needs body weight).
- **Checks:** all OK. Models fitted again with separate code and other learning windows: at most 0.35 points apart. The check first differed on the straight line for 38 and 10, because it ranked the inputs only on windows where the guessed feature has a value. Fixed in the check, the results were right. Full run 499 s. Full test suite 881 passed.
- Nothing dropped, nothing committed. Stopped here for the user: the list for each layer.

## 2026-12-24: v3.0 features, step 4 (is the list useful?), logged before the code was written
- **User, step 3 is judged:** Speed: 1, 7, 9, 17, 36. Angle: 20, 24, 34, 36, 53. 10, 15, 38 and 41a stop. Nothing saved is deleted. 19's side, 59 and 60 only saved beside, 58 still open. 9 stays instead of 41a (nearly the same, simpler, less noise).
- **User:** first "what is lost" once for these two lists, alone and together, both seeds. Then step 4 as in section 8, with: 7's top speed only from the scored frames in routes and position (whole play beside it); both lists together (36 once); 41a in place of 9; each list and both together without 36; layer 4's way of scaling; blanks left out, never 0; still windows, plays, partners and rules as before. The plain answer says what happens without 17, 24 and 36. No new list from these scores.
- **Claude's settings:**
  1. **Plays:** routes = the WR plays of `fixed4_sequences` up to the throw. Drills = its reps, by position, then the 6 positions averaged. Position = `path_needed`'s first random pick, up to 10 game plays per player. Same rules: partners from other players, at least 80% of the length, at least 20 partners and 5 players with the same label. Same 300 redraws of players.
  2. **Frames:** as each old test had them. Routes are smoothed on the whole play and scored up to the throw (`fixed4_sequences`), position is cut at the throw before smoothing (`path_needed`). Routes cut before smoothing are a check.
  3. **Gap between two windows:** root of the average squared difference over the features that aren't blank in either. Both still = 0, one still = the average gap between two random moving windows with the same features. A window where no feature is left (only with 53 alone) is skipped. Main result: window 1 with window 1, and so on.
  4. **Scaling,** from the back-to-back windows without still and LB, usual weights, cut off at 0.1 and 99.9%, divided by the spread:
     - log(value + floor): 15, 20, 34, 36
     - with a sign, sign x log(1 + size / floor), 0 stays 0: 9, 10, 17, 24, 41a
     - as they are, because they have limits and no long tail: 1, 7, 38, 53
     - floor = middle size that 0.5x noise gives on straight steady runs, as in layer 4. 7 up to the throw uses the scale of 7 on the whole play.
  5. **Two seeds:** routes and drills used every play before, so there is nothing to pick. The main number uses all plays as before, and seeds 1 and 2 (20261231, 20261232) each use a random two thirds of the plays. For position they are `path_needed`'s picks 2 and 3 beside pick 1. Ranges only for the main number.
  6. **"Added back"** = the features taken out of that layer after step 3: 10, 15, 41a in speed, 38 in angle. For angle that is the same as the full list after step 2, so one row.
  7. **"Both together without 36":** 36 counts once in both together, so taking it out of only one list changes nothing there. The row takes it out of both. Also both together without 17 and without 24, because the plain answer asks about them.
  8. **Rows from before,** made again and compared with the saved numbers: layer 4's 6 features, average speed in 18 groups, layer 4 types.
  9. **Checks on the main rows:** no logs, window start moved 2 frames, windows may slip by one, routes cut before smoothing, labels shuffled (should give 50%).
  10. **Luck:** count the differences whose range leaves out 0, next to the 5% expected if nothing was real.
- Code `p1/feat3_useful.py`, `p1/feat3_useful_run.py`, `p1/feat3_useful_check.py`, `p1/feat3_useful_report.py`, tests `tests/test_feat3_useful.py`. Output `out/reports/v3/features/step4/`. Stop and ask if the full run looks longer than 15 minutes.
- **Added after the first full run, before the report:** the check without logs also gets the rows without 17, 24 and 36. Both 17 and 24 are often near 0, and the log makes small values count more, so a gain without them could come from the log. The main rows don't change.
- **Results (2026-12-24), `out/reports/v3/features/step4/report.md`. Not judged by the user yet.** Same label closer, %, 50 is chance:

  | Row | Routes | Drills | Position |
  |:--|--:|--:|--:|
  | Speed list | 57.8 | 88.2 | 67.9 |
  | Angle list | 56.5 | 88.5 | 59.9 |
  | Both lists | 58.1 | 89.4 | 65.0 |
  | Layer 4's 6 features | 58.7 | 88.7 | 62.3 |
  | Average speed, 18 groups | 57.0 | 90.3 | 68.0 |

  - **Taken out, points (routes, drills, position):** 17 from speed +0.8, +2.2, +0.6. 24 from angle +0.6, +2.1, +1.9 (without logs +0.2, +2.0, +0.5). 36 from speed -0.5, -2.8, -1.8, from angle -0.9, -1.2, -5.4, from both -0.2, -0.6, -1.9.
  - 41a in place of 9: +0.3, +0.2, +0.5. 7 from the whole play instead of up to the throw: at most 0.1 in the lists, unclear.
  - **What is lost with these lists:** speed 94%, angle 83%, both 99%, the same as the full lists after step 2. Under 80% from both: only 60.
  - 71 of 87 differences leave out 0 (about 4 expected by luck), 42 of them under 1 point.
- **Checks:** all OK. The old rows come out again exactly. 200 windows from the raw csv files and 146 scores with separate code: 0 wrong. Shuffled labels 49.3 to 50.2%. Full run 107 s, "what is lost" 105 s. Full test suite 887 passed.
- Nothing dropped, no new list suggested, nothing committed. Stopped here for the user.

## 2026-12-24: v3.0 features, the final set and one last check, logged before the code was written
- **User, step 4 is judged. The features are chosen:** speed 1, 7, 9, 36. Angle 20, 34, 36, 53. 17 and 24 stop. Nothing saved is deleted. Back to back and sliding use the same features (section 9, O3), no separate step for sliding. 58 is saved beside each window, like 19's side, 59 and 60 (O2).
- **User:** (1) one last check of these exact lists, because 17 and 24 were only taken out one at a time: step 4's setup and seeds, routes, drills, position and the 10 closest, next to the old lists of 5, layer 4's 6 features and average speed, "what is lost", and sliding windows. (2) Save the final set in `out/reports/v3/features/final/`. No types, and no suggestions for them.
- **Claude's settings:**
  1. **Scores:** the same code, plays, partners, redraws, scaling and seeds as step 4. 7 only up to the throw in routes and position.
  2. **Sliding works with this scoring:** window 1 meets window 1 at every frame instead of every fourth. Same plays, partners, scaling and gap for one still window. The ranges redraw players, so windows that share moves don't make them too narrow. So the four start frames aren't needed.
  3. **What is lost:** step 3's models and seeds. Under 80% in either seed = can't be rebuilt well, as before.
  4. **Final table:** every window of step 0 (also still windows and LB, marked). Prepared = step 4's scaling (log or not, floor, cut off at 0.1 and 99.9%, divided by the spread), set on back-to-back windows without still and LB, and used for sliding too. Blank stays blank. Still windows have numbers too, to be left out with their mark.
  5. **19's side:** "right" (clockwise), "left", or "none" if the net turn is exactly 0.
  6. `new_play` in `p1/feat3_final.py` gives the same columns for a new play. Checked against the saved table.
- Code `p1/feat3_final.py`, `p1/feat3_final_check.py`, `p1/feat3_final_report.py`, tests `tests/test_feat3_final.py`. Stop and ask if the full run looks longer than 15 minutes.
- **Results (2026-12-24), `out/reports/v3/features/final/report.md`. Not judged by the user yet.** Same label closer, %, 50 is chance:

  | Row | Routes | Drills | Position |
  |:--|--:|--:|--:|
  | Speed: 1, 7, 9, 36 | 58.6 | 90.5 | 68.5 |
  | Angle: 20, 34, 36, 53 | 57.1 | 90.6 | 61.7 |
  | Both together | 59.0 | 91.9 | 66.0 |
  | Both, step 4's lists | 58.1 | 89.4 | 65.0 |
  | Layer 4's 6 features | 58.7 | 88.7 | 62.3 |
  | Average speed, 18 groups | 57.0 | 90.3 | 68.0 |

  - Both together against step 4's lists: +0.9, +2.6, +1.1. A gain was expected, because 17 and 24 stopped after their scores on the same plays.
  - **Sliding** works with this scoring: at most 0.5 points different.
  - **What is lost:** both lists rebuild 96% (99% before), speed 92% (94%), angle 76% (83%). Under 80% from both: 24 (48%), 17 (52%), 60 (75%), 59 (78%). 59 and 60 are saved beside.
- **The final set:** `windows.parquet` (1,240,902 windows, 27 columns), `scaling.json`, `README.md`. `load` and `new_play` in `p1/feat3_final.py`.
- **Checks:** all OK. The table equals step 0, the prepared values come out again with separate code, `new_play` gives the same on the raw csv tracks of 60 plays, 80 scores worked out from the saved table: 0 wrong. Step 4's rows come out again exactly. Full runs: "what is lost" 98 s, scores 63 s. Full test suite: 892 passed.
- `CLAUDE.md` and `PHASE2.md` not changed. No types made, nothing committed. Stopped here for the user.

## 2026-12-24: v3.0 analyses, setup and analysis 1 (do fixed and sliding windows make different types?), logged before the code was written
- **User:** `CLAUDE_v3.0_analyses.md` (saved word for word, it says 2026-12-25). Splitting is an experiment here. Main goal: sliding against fixed. Each layer has its own types, the number of layers isn't fixed. One analysis at a time, then stop. No winner, no chosen limit, types get numbers only, nothing committed. This run: section 4 (setup) and section 5 (analysis 1).
- **User, added to the plan:** sliding without the fixed windows, compared with fixed. Sliding includes every fixed window, a quarter of its data, which could make the two look more alike than they are. The user doesn't expect it to change the answer.
- **From the draft, Claude's starting choices, not approved one by one:** limits 0.5, 0.75 and 1.0 (S1), 5% outside (S2), features the same weight (S3), windows with 53 blank don't help make types and get the closest one by the other 3 (S4), close = averages within the limit (S8), seeds 20261233 and 20261234 (S12).
- **Claude's settings:**
  1. **29 sets per layer:** fixed, fixed 1, 2 and 3 frames later, sliding, a random quarter of sliding, sliding without fixed, fixed and sliding again with another random start of the splitting, and 10 halves of the players (5 times two) each for fixed and sliding.
  2. Seeds: 20261233 deals the players into halves (inside positions, a player's games and combine together, game position first), 20261234 picks the quarter. The splitting starts from seed 0, "again" from seed 1, halves from 1 + their number.
  3. Weights are worked out again for the windows of each set: positions equal, games and combine half each. Prepared features of the final set, as saved.
  4. Every set sorts the same windows: all sliding windows without still and LB, and once only the fixed ones.
  5. **Agreement** = adjusted Rand index, every window the same, as in the v1.0 layers. Beside it once with the usual weights.
  6. **Ranges:** 300 redraws of players inside positions. They don't make the types again. The halves show that part.
  7. **Halves are a harsher test** (other players and half the data), so fixed and sliding are also compared on the same half, 10 times.
  8. **Partners:** also at half the limit, because a set that covers 95% of windows within the limit nearly always has a close type.
  9. Fit on unseen players = the types of one half, on the players of the other half.
- Code `p1/types3_make.py`, `p1/types3_same.py`, `p1/types3_check.py`, `p1/types3_report.py`, tests `tests/test_types3.py`. Output `out/reports/v3/analyses/`. A tenth of the players first. Stop and ask if the full run looks longer than 15 minutes.
- **Added after the first results:** `p1/types3_line.py`, how near the 5% line the groups are at limit 1.0, to explain speed at 1.0.
- **Results (2026-12-24), `out/reports/v3/analyses/1_same_types/report.md`. Not judged by the user yet.** Agreement (1 = the same, 0 = chance), all sliding windows:

  | Two sets | Speed 0.5, 0.75, 1.0 | Angle 0.5, 0.75, 1.0 |
  |:--|:--|:--|
  | Fixed and sliding | 0.83, 0.93, 0.81 | 0.94, 0.99, 0.99 |
  | Fixed and sliding without fixed | 0.80, 0.91, 0.80 | 0.86, 0.98, 0.98 |
  | Fixed, other start frame (6 pairs) | 0.78, 0.88, 0.88 | 0.86, 0.98, 0.98 |
  | Other players, fixed | 0.84, 0.89, 0.83 | 0.78, 0.93, 0.78 |
  | Other players, sliding | 0.86, 0.90, 0.95 | 0.86, 0.94, 0.79 |
  | Fixed and sliding, same half | 0.81, 0.90, 0.86 | 0.87, 0.96, 0.98 |

  - Angle at every limit and speed at 0.75: no more different than from another start frame or other players. Speed at 0.5: no more than another start frame, a bit more than other players.
  - Speed at 1.0: fixed has 6 types, sliding 5. One group has 5.06% outside in fixed (split) and 4.85% in sliding (not split). Fixed from frame 0 also disagrees with the later starts (0.78 to 0.81). Half sets with 6 or more types: 8 of 10 fixed, 1 of 10 sliding.
  - The shared windows raised the agreement (speed 0.5 by 0.035, angle 0.5 by 0.079, else at most 0.023). The answer stays.
  - Number of types, fixed and sliding: speed 47 and 46, 13 and 13, 6 and 5. Angle 67 and 69, 13 and 13, 7 and 7. Fit 97 to 99.5% in both. Every type has a partner within the limit.
- **Checks:** all 16 OK. Full runs: types 145 s, tables 77 s, check 38 s. Full test suite: 899 passed. Nothing saved before has changed.
- `CLAUDE.md` and `PHASE2.md` not changed. Nothing picked, nothing committed. Stopped here for the user.

## 2026-12-24: v3.0 analyses, analysis 2 (what do fixed windows miss?), logged before the code was written
- **User:** go on with analysis 2. O2: yes, 30° and 1.5 yd/s stay. Yes, a fixed window only counts for a turn if it turns the same way.
- **From the draft:** sections 6.1 to 6.3 of `CLAUDE_v3.0_analyses.md`. Both readings use the same types, once the fixed types and once the sliding types of the setup, at all three limits. S5 to S8 as in the draft. Sliding can't lose here, so the question is how much fixed loses.
- **Claude's settings:**
  1. **Event** = a window (4 moves) whose net turn, speed lost or speed gained is the largest of all windows of that kind that start up to 3 frames before or after it (the first one if equal), and at least 30° or 1.5 yd/s. So two events of a kind are always 4 or more frames apart. Turns of both sides compete with each other. From the saved features 20, 19's side and 9, which are measured on the smoothed track. Still windows and LB out.
  2. **Fixed windows of an event** = those that share at least one move with the full window (one or two). For turns only those that turn the same way count, for speed those that change the same way. If none does, nothing is left (0%).
  3. **Off** = first frame of the full window modulo 4.
  4. **Shown apart, not in the main numbers:** full window starts in the first 0.5 s (frames 0 to 4). Turns at under 2 yd/s (average of the full window). Events with under 3 frames after them, because the last moves of a play may have no fixed window at all. The order: start, end, slow.
  5. **Type changed** = the fixed window with the most left has another type than the full window. Given twice: any other type, and a type that isn't close either (averages within the limit). A still fixed window has type 0, which is close to nothing. If no window counts, the one that shares the most moves is used.
  6. **Never seen** = none of the event's fixed windows has the type of the full window. Also given as "nor a close one".
  7. **Next to ordinary moments (added):** never seen, for all other windows, not within 3 frames of an event of that kind, by the same rules. Types change between neighboring windows anyway, so this shows what is special about events.
  8. **Numbers:** players the same inside positions, positions the same, games and combine half each. 1,000 redraws of players.
  9. **How often it matters** = share of plays with at least one main event that is cut in two, players weighted as above.
  10. **Made-up plays:** 2 s straight at 3, 5 or 7 yd/s, then the movement spread evenly over 4 moves, then 2 s straight on. Turns 30, 60, 90 and 135°, brakes and speed-ups of 1.5, 2 and 2.5 yd/s. **The track stays the same and the fixed windows move** by 0 to 3 frames, because moving the movement would also change feature 53. 0.5x noise, 100 draws. "The right type" = the type of the window right on the movement, without noise.
  11. **Pictures:** 12 events, 12 players, 4 per kind, half at random, half from those cut in two, seed 20261234. Main events only. Types shown = the sliding types, at all three limits.
- Code `p1/types3_miss.py`, `p1/types3_miss_check.py`, `p1/types3_miss_report.py`, tests `tests/test_types3_miss.py`. Output `out/reports/v3/analyses/2_what_fixed_misses/`.
- **Changed after the first run, before the report:** a still window now counts as having no turn and no speed change. Its direction is only wobble, and in the first 0.5 s it sometimes showed "more than all" of a turn.
- **Seen in the first run:** three times as many sharp turns happen at under 2 yd/s as in the main group, and those are sharper. They stay apart, as logged, but get their own row next to the main one.
- **Added before the report was done:** ordinary moments under 2 yd/s, because slow turns were compared with ordinary moments that left slow windows out.
- **Results (2026-12-24), `out/reports/v3/analyses/2_what_fixed_misses/report.md`. Not judged by the user yet.**
  - Main events cut in two: sharp turns 0.6% (of 5,691), hard brakes 8.4% (6,970), hard speed-ups 3.7% (12,296). Left on average 92 to 95%. Exactly halfway (2 off) 83 to 89% is still left, because the movements last longer than one window. Games 0.4, 3.8 and 2.1%, combine 0.8, 13.0 and 5.4%.
  - Turns at under 2 yd/s (16,546, 74% of the sharp turns after 0.5 s): 14.9% cut in two. End of the play: 33% of turns, 12% of brakes, 35% of speed-ups.
  - Type of the full window never seen in the fixed reading, sliding types, limits 0.5 / 0.75 / 1.0: turns 20 / 1.5 / 0.3%, brakes 15 / 0.7 / 0.1%, speed-ups 24 / 1.3 / 0.0%. Ordinary moments: angle 25 / 8 / 4%, speed 16 / 6 / 2.5%. Slow turns 47 / 18 / 12%, ordinary slow moments 34 / 15 / 9%. The fixed types give nearly the same.
  - Plays with a main event cut in two: 5.7% (games 1.6%, combine 9.8%). With a slow turn cut in two: 9%.
  - Made-up movements of exactly 4 moves: 64 to 65% left at 2 off, 1.3 to 2.4 different types from the four starts.
- **Checks:** all 7 OK (events of 800 plays found again from the tracks). Full run 25 s. Full test suite 905 passed. Nothing saved before has changed.
- Nothing picked, nothing committed. Stopped here for the user.

## 2026-12-24: v3.0 analyses, analysis 3 (what does a play look like when sliding reads it?), logged before the code was written
- **User:** go on to analysis 3, and run the "same type later" test also without features 7 and 53. Reason: 7 uses the top speed of the whole play and 53 his start point, so windows of one play share something even when they share no tracking.
- **From the draft:** section 7 of `CLAUDE_v3.0_analyses.md`. Sliding windows with the sliding types, next to fixed windows with the fixed types, at all three limits. S9 as in the draft: flicker and passing through are runs of 1 or 2 frames. Nothing is cleaned up.
- **Claude's settings:**
  1. **Run** = the same type in windows that follow each other. Still (type 0) counts as a type. Length = how many frames its windows start at. A fixed window counts as 4 frames. LB out.
  2. **Flicker** and **passing through** need a run on both sides, so the first and the last run of a play are neither.
  3. **Border** = halfway between the middles of the two windows (window start + 2.5 frames, for fixed windows + 4).
  4. **The same type later:** 1 to 15 frames, all windows that have one so much later. **Luck** = the type of other players' plays that much later: same side, same position, combine also the same drill, 80% of the length, still running, at least 5 plays (`check1_setup.others`). At most 100 of them per play, picked at random.
  5. **Without 7 and 53:** types made again from sliding windows with 1, 9, 36 (speed) and 20, 34, 36 (angle), the same rule, limits and weights. Only for this test, saved with this analysis.
  6. **Do borders come back:** saved 0.5x noisy copy, features and types worked out again with the same types. One to one, within 0.2 s (`check1_setup.came_back`). Luck = as many borders as the noisy copy has, at random places, 20 draws.
  7. **Where something happens:** share of borders within 0.2 s of a v1.0 speed cut (speed) or angle cut (angle), and the other way round. Luck = all borders of the play moved by the same random number of frames, around the end back to the start, 20 draws.
  8. **How many runs would be left:** the shortest run first (the earliest if equal) takes the type of the neighbor whose average is closer, then equal neighbors become one run, until no run of 1 (or of 1 and 2) frames is left. Still is farther than any type. Only counted, not saved.
  9. **Numbers:** players the same inside positions, positions the same, games and combine half each, 1,000 redraws of players. Lengths of runs: every play has the weight that follows from that.
  10. **Pictures:** 12 plays, 2 per position, 12 players, at random (seed 20261234). Shade = the type's average speed or its net turn, numbers = the type.
- Code `p1/types3_runs.py`, `p1/types3_runs_check.py`, `p1/types3_runs_report.py`, tests `tests/test_types3_runs.py`. Output `out/reports/v3/analyses/3_reading_a_play/`.
- **Results (2026-12-24), `out/reports/v3/analyses/3_reading_a_play/report.md`. Not judged by the user yet.** Limits 0.5 / 0.75 / 1.0:

  | | Speed | Angle |
  |:--|:--|:--|
  | Sliding runs per play | 18.5 / 11.7 / 7.5 | 25.0 / 13.4 / 9.8 |
  | Fixed runs per play (15.1 windows) | 12.2 / 9.2 / 6.6 | 12.4 / 9.2 / 7.3 |
  | Middle length of a sliding run, frames | 3 / 4 / 6 | 2 / 3 / 4 |
  | Flicker, % of runs | 2.6 / 3.0 / 3.2 | 6.1 / 6.6 / 7.8 |
  | Passing through, % of runs | 39 / 21 / 10 | 59 / 29 / 18 |
  | Same type 4 frames later, points over luck | 7 / 15 / 16 | 7 / 13 / 15 |
  | Same type 12 frames later, points over luck | -1.2 / -2.7 / -1.3 | 0.3 / -0.1 / 0.3 |
  | Borders back after 0.5x noise, % (luck) | 92 (70) / 93 (58) / 95 (45) | 90 (75) / 91 (61) / 91 (51) |
  | v1.0 cuts near a border, % (luck) | 99 (85) / 96 (64) / 70 (45) | 97 (86) / 86 (65) / 70 (51) |

  - From 9 frames later on, the same type is no more common than in other players' plays (-2.8 to +1.9 points). **Without 7 and 53 the same** (-2.4 to +1.4). They only seem to help a little for angle at 1.0, 5 to 11 frames later. Types without them: speed 48, 13, 6, angle 29, 8, 4.
- **Tests:** two of the new tests failed at first, because the expected numbers were added up wrong by hand. The code was right and wasn't changed.
- **Checks:** all 9 OK. Full run 78 s. Full test suite 912 passed. Nothing saved before has changed.
- Nothing picked, nothing committed. Stopped here for the user: the limit for analysis 4 (O1).

## 2026-12-24: v3.0 analyses, analysis 4 (what are the sliding window's types?), logged before the code was written
- **User:** limit 0.75 for speed and for angle (O1). Go on with analysis 4. 13 speed and 13 angle types, still trial types.
- **From the draft:** section 8 of `CLAUDE_v3.0_analyses.md`, S9 to S11. Only the sliding types on sliding windows, still and LB out. Types get numbers only. Nothing is compared for better or worse.
- **Claude's settings:**
  1. **Usual weights:** windows of a play together, players the same inside positions, positions the same, games and combine half each. Middle, 10 and 90% of the features with these weights, in real units.
  2. **Average path:** every window turned so that it starts upward, and flipped so that its net turn is to the right. The average of the 5 points in yards. Average speed curve with its 10 to 90% band. 12 random windows from 12 players, seed 20261234, not flipped.
  3. **Position more or less than usual:** a position's share of time in the type ÷ the average of the six positions, games and combine apart. It only counts outside the middle 99% of 1,000 shuffles of the position labels between players. 312 numbers are tested, so about 3 would pass by luck.
  4. **Stronger type** = its middle turn (angle) or speed change without its sign (speed) is at least 1.5 times as large (S11). **Second version:** and at least 10° or 0.5 yd/s more, because 3° is also 1.5 times 2°. The second one is used for the plain answer, the first one stands beside it.
  5. **The same way (added):** a stronger window only counts if it turns to the same side, or also speeds up or also slows down. The same idea as the user's rule in analysis 2.
  6. **For runs:** passed through = 1 or 2 frames. **On its own** = 4 frames or more, and no stronger window the same way within 3 frames before or after the run. **Half-view (added, to have both sides)** = 1 or 2 frames and a stronger one within 3 frames. The rest is neither. No line is drawn between types.
  7. **Next to a stronger one:** share of its windows with one within 3 frames, next to luck: the same for the windows of other players at the same moment (at most 100 plays, as in analysis 3), the same way too. **Changed after the first run:** luck first counted a stronger one either way, which made it far too high, because the real count needs the same way.
  8. **Steady:** keeps the type after 0.5x noise (the saved noisy copy). Second type = the second closest average, "almost as close" = within 1.25 times the gap.
  9. **What follows what:** from one run to the next, still counts as a type. Luck = the runs of the same play in random order, 100 times, equal neighbors skipped.
  10. **Map:** the averages of the 4 prepared features on 2 axes that keep the gaps as well as possible (metric scaling). How well it keeps them is reported.
- Code `p1/types3_what.py`, `p1/types3_what_check.py`, `p1/types3_what_report.py`, tests `tests/test_types3_what.py`. Output `out/reports/v3/analyses/4_the_types/`.
- **Results (2026-12-24), `out/reports/v3/analyses/4_the_types/report.md`, with a page per type. Not judged by the user yet.**
  - No type exists only because the window slides: all 26 have a fixed type within 0.08 (the limit is 0.75).
  - Speed types 1 to 4 hold 52% of the time, angle types 1 to 5 hold 81%.
  - More often a half-view than on their own with both rules: speed 6, 10, 11 and angle 8, 9, 11, 12, 13. Clearest: angle 12 (68% of its windows next to a stronger turn, luck 28%, 3% of runs on their own). Speed 10 is not above luck.
  - More often on their own with both rules: speed 8, angle 3. Speed 1, 3, 4 and angle 6 have no stronger type, so they can't be half-views by the rule.
  - Both ways: angle 1 (21% on its own, 27% half-view) and 7, speed 2. The other nine depend on which rule for "stronger" is used.
  - From one run to the next he moves to a closer type than in random order (gap 0.85 and 0.83 against 1.20 and 1.20).
- **Checks:** 15 checks OK. One first failed (luck for one speed type 3.4 points off, line 3), because the check only used a third of the plays. On all plays the largest difference is 0.1, and the line is now 1. Another first left out still windows, a mistake in the check. Full test suite 919 passed. Nothing saved before has changed.
- All four analyses are run. No winner, no types saved as a version, nothing committed.

## 2026-12-25: v3.0 analyses, analysis 5 (do milder squeezes keep sharp and mild apart?), logged before the code was written
- **User's request, before any types become a version:** the types mix sharp and mild movements. Test other ways to prepare 20 (net turn size) and 9 (net speed change): as now, a larger floor from the noise test, square root, no squeeze. Everything else the same. Also at about the same number of types. No winner, no version. The plan is section 12 of `CLAUDE_v3.0_analyses.md`, approved the same day.
- **Checked first, on the saved types:** the numbers are right. The squeeze explains the wide angle types (but 48% of angle type 6 is under 2 yd/s), and only part of the wide speed types (15% of speed type 4's spread is the speed change). **User:** go on with both, and don't expect much for speed.
- **Floors (user):** 8.6° and 0.17 yd/s = what 0.5x noise changes in 95% of all fixed windows.
- **Claude's settings, next to the plan:**
  1. Fixed types are measured on fixed windows, sliding types on sliding ones. Weights as in analysis 4. Still and LB out.
  2. Sharp bands: 30 up to 60°, 60 up to 90°, 90° and more. 1.5 yd/s or more lost, or gained.
  3. A type is mild if more than half of its windows (by weight, all speeds) are under the line: 30° or 15° for turn. For speed lost: lost less than 1.5 or 0.75 yd/s, so gaining counts as mild. The same the other way around for speed gained.
  4. **Added:** the average width (10 to 90%) of the types that sharp windows land in. It is over the same windows in every version. The average over types with a middle above 30° isn't, because each version has other types above that line.
  5. Same number of types = the numbers of version 1, for fixed and sliding each their own, with that limit's order of splitting.
  6. Keeps its type: from the saved noisy copy. Luck = a random window's type. Gain = (real - luck) / (100 - luck).
  7. Scores: the main check of the final features only, 300 redraws, differences from version 1 on the same draws.
  8. Ranges (1,000 redraws of players) for shares. Not for widths of single types.
- Code `p1/types3_squeeze.py`, `_check.py`, `_report.py`, tests `tests/test_types3_squeeze.py`. Output `out/reports/v3/analyses/5_squeeze/`.
- **A mistake of mine, found by the check on version 1 before any table was made:** version 1 had the right number of angle types, but not the saved ones. The weights have to be worked out after the windows with a blank 53 are left out, as in the setup, and mine were worked out before. Fixed. Version 1 now gives the saved types exactly. (I first blamed rounding. Tested apart, that moves nothing by more than 0.00000001.)
- **Added:** a fifth row, version 1 made with another random start. That small mistake in the weights already gave other angle types at limit 0.5, so this row shows how much every number moves by chance.
- **Results (2026-12-25), `out/reports/v3/analyses/5_squeeze/report.md`. Not judged by the user yet.** Sliding, limit 0.75, the same number of types (13 and 13):

  | | As now | Larger floor | Square root | No squeeze |
  |:--|:--|:--|:--|:--|
  | Width of the type a 30 to 60° turn is in | 62° | 38° | 31° | 28° |
  | The same for 60 to 90° | 74° | 77° | 63° | 35° |
  | 60 to 90° in a mild type (under 30°) | 73% | 7% | 4% | 4% |
  | 90° and more in a mild type | 49% | 0% | 0% | 0% |
  | Hardest braking type, 10 to 90%, yd/s | -2.1 to -0.2 | -2.0 to -0.2 | -2.1 to -0.2 | -2.4 to -1.2 |
  | Keeps its type at 0.5x noise, angle / speed | 86 / 90% | 87 / 91% | 86 / 91% | 88 / 92% |
  | Largest angle type | 22% | 19% | 19% | 30% |
  | Angle list on drills / position, against now | | -0.3 / +0.2 | -0.4 / +0.3 | -1.1 / +0.5 |

  - The squeeze was the main reason for the wide angle types. For speed only no squeeze changes much at 0.75. At 0.5 the other two help as well.
  - No squeeze is coarser at the mild end (largest angle type 1 to 12°), and 3 of its 13 angle types are more than 90% windows under 2 yd/s.
  - From 2 yd/s up, the type of a 30 to 60° turn was 27° wide and becomes 23°. Most of the extra width came from slow windows.
- **Checks:** all 9 OK. The score check first differed by 0.17 points, because it also counted plays without enough partners. With the score's own rule it is the same. Types and tables about 80 s, scores 35 s. Full test suite 926 passed. Nothing saved before has changed.
- No winner, no version saved, nothing committed. Stopped here for the user.
- **User's decisions after analysis 5 (2026-12-25):** 9 without a squeeze (version 4), 20 with a floor of 8.6° (version 2), the other five as before. Windows under 2 yd/s keep helping to make the angle types. Fixed and sliding are both used, each in its own layers. Written in section 1 of `CLAUDE_v3.0_analyses.md` and `CLAUDE_v3.0_features.md`.
- Saved in a new file, `out/reports/v3/features/final/scaling_milder_squeeze.json`. `scaling.json` wasn't touched. Prepared values from the new file equal analysis 5's exactly.
- Next, asked by the user: analysis 6, the earlier answers with the new types. Planned in section 13, not approved and not run.

## 2026-12-25: v3.0 analyses, analysis 6 (do the earlier answers still hold with the new types?), logged before the code was written
- **User:** run it as planned (section 13 of `CLAUDE_v3.0_analyses.md`), with 1x noise next to 0.5x for the slow types.
- **Claude's settings, next to the plan:**
  1. Switch: `V3_PREP=new` uses `scaling_milder_squeeze.json` and always writes to `out/reports/v3/analyses/6_new_types/`. `V3_OUT=folder` sends the output somewhere else. That is used to run the old analyses again in a temporary folder and compare them with the saved ones.
  2. The code of analysis 3 also works out the test without 7 and 53 and the match with v1.0 cuts. They stay in the tables but not in the report.
  3. Slow type = more than half of its windows (by weight) under 2 yd/s. Luck for keeping a type = the share of all noisy windows in that type.
  4. Turn change = the difference between the turns with their side, never more than 180. A flip = the side changes.
  5. Compared windows: from 2 yd/s up, weighted so that their turn (or speed change) is spread like the type's, in bins (0, 2, 5, 10, 20, 30, 45, 60, 90, 120° and 0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2 yd/s with plus or minus). Bins with fewer than 30 fast windows are left out, and the share of the type that is covered is reported.
  6. Yards = average speed x 0.4 s.
  7. The same numbers for the old types stand beside them.
- Code `p1/types3_new.py`, `_check.py`, `_report.py`, tests `tests/test_types3_new.py`. Small changes: the switch in `feat3_final.py` and `types3_make.py`, the folders in the check files, the number of types in the title of the maps, and `types3_squeeze.scores` can take another version.
- **Run (2026-12-25).** Report: `out/reports/v3/analyses/6_new_types/report.md`. Results, old → new:
  - Agreement of fixed and sliding at 0.5 / 0.75 / 1.0: speed 0.83 → 0.76, 0.93 → 0.80, 0.81 → 0.96. Angle 0.94 → 0.88, 0.99 → 0.98, 0.99 → 0.99. Speed at 0.75 fell because a group with 18% of the time is on the 5% line (5.1% outside in fixed, 4.7% in sliding). Another start frame does the same (0.88 → 0.82).
  - Type lost in the best fixed window at 0.75, fixed types: turns 8 → 16%, brakes 9 → 18%, speed-ups 10 → 26%.
  - Reading a play: mostly the same. From 9 frames on, the same type is -0.7 to +2.5 points from luck.
  - Sliding types at 0.75: 11 speed, 17 angle. All have a fixed type close by (largest gap 0.25).
  - Slow types at 0.75 keep their type at 0.5x / 1x noise: speed 4 96 / 93%, speed 7 92 / 84%, angle 6 91 / 84%, angle 15 91 / 84%, angle 17 87 / 78%. Angle 17 is the weakest: 10% of its windows change by more than 23 / 44°, and the side flips in 7 / 12%. Four types with small turns (10 to 13) are shakier: 64 to 73% and 36 to 52%.
  - Both lists together, sliding: routes -0.1, drills -0.5, position +0.7 points.
- **Checks:** 52 with separate code, all right. The old analyses run again without the switch equal the saved tables (only the run times differ). Fixed and sliding types equal analysis 5's. 930 tests pass. Nothing saved before has changed.
- **Corrected on the way:** the separate check handled turns more than 360° apart badly (2 of 80 numbers, up to 0.14° off). The mistake was in the check, not the results.
- **Added after the settings were logged:** `1_same_types/near_the_line_0.75.csv`, to see why speed at 0.75 fell.
- The user has not judged it yet. No limit picked, no version saved, nothing committed.

## 2026-12-25: v3.0 types saved (logged before the code was written)
- **User, after reading analysis 6:** the types are made with the splitting rule at 0.75 for speed and angle, with the new preparation, for fixed and sliding windows, each in its own layers. They are no longer trial types. Make them again and save them as v3.0 in `out/reports/v3/final/`: speed fixed (13), speed sliding (11), angle fixed (18), angle sliding (17). They must equal analysis 6 exactly, with the same numbers, or nothing is saved. No runs, no phase 2, no commit. Small unclear things: the simplest way, written in the report.
- **Claude's settings:**
  1. One folder per set, each with `windows.parquet`, `types.csv`, `averages.npz`, `gaps_between_types.csv`. The preparation is one file for all sets. Every windows file has the 4 features of its own layer.
  2. Before anything is written: averages and the type and second type of every window equal analysis 6's.
  3. 0.5x noise = the saved noisy copies. Shares are weighted as in analyses 4 to 6.
  4. Rule for the marks, set after seeing analysis 6's numbers so that it gives the user's sliding types: keeps its type in under 75% of windows at 0.5x noise, or a middle turn of 60° or more with a side that swaps in 5% or more. The same rule for the fixed angle types.
  5. 53 is also marked blank in still windows. "Under 2 yd/s" also counts still windows.
- Code `p1/v3final.py` (the function), `v3final_save.py`, `v3final_check.py`, `v3final_report.py`, tests `tests/test_v3final.py`.
- **Saved (2026-12-25)** in `out/reports/v3/final/`, report `report.md`. 13, 11, 18 and 17 types. Averages and the type, gap and second type of every window equal analysis 6, checked before anything was written.
- **Marked "careful":** angle sliding 10, 11, 12, 13 (often change type) and 17 (side can swap), as the user said. By the same rule angle fixed 9, 11, 12, 13, 14 (keep their type in 62 to 72%) and 18 (side swaps in 9%).
- **Checks:** 49, all right. The function gives the saved windows exactly on all 22,600 plays and reps, in every column it makes, for all four sets. No test players, none of the 60 plays. 938 tests pass. Size and time of every file under `out/reports` outside `v3/final` are the same as before, and the contents of layer 4 v1.0, analysis 6 and the final features too (md5).
- **Found on the way:** a play can have moving windows without ever holding 0.5 yd/s for 3 frames. Then 7 is blank and the type comes from the other 3 features, as in analysis 6. It only happens in noisy copies, never in the saved windows.
- Nothing committed. No runs made, phase 2 not started. `CLAUDE.md` and `PHASE2.md` are not changed.

## 2027-01-01: trial sequences, the shared setup and M1 (hold), logged before the code was written
- **User:** types become sequences of variable length, built from the v3.0 types. Try different ways, one at a time, and pick none. The draft is `CLAUDE_sequences.md`. This entry: the setup and M1 only, then stop.
- **User's answers:** all three readings (5 runs: speed fixed, angle fixed, speed sliding, angle sliding, speed + angle pairs). Length in own time (fixed window 4 frames, sliding 1), frames touched beside it. Far apart becomes its own test, and pairs only is added as luck.
- **Corrected in the draft, after checking it against the saved data:** passing through is 19 and 35% and flicker 3 and 5% with the v3.0 types (the draft had 21, 29, 3 and 7%, from the old preparation). The half-view types named in analysis 4 are old types. The last 1 to 4 frames of a play start no window, so they are left over. Lengths 1 to 4 get a group.
- **Why far apart changed:** overlap makes neighbors alike, so a list that is only there because of overlap beats its far-apart count easily. **Why pairs only:** of the speed lists of 5 with 10 or more players, 98% are above the shuffle but 57% above what their pairs give (quick unweighted count while planning).
- **Claude's settings:**
  1. **Plays:** as in v3.0, LB out: 22,443 plays and reps. Still (0) is an item like the others. A pair is still when the window is still.
  2. **Hold** = the same item in windows that follow each other. Its number is its type. Type with length is counted beside it. Nothing is cleaned up.
  3. **Own time:** window j of a fixed reading owns frames 4j to 4j + 3, a sliding window its first frame. The rest is left over.
  4. **Still in it:** the share of windows whose item goes on without a break for so many frames more. The same for three kinds of luck. **Shuffled:** the play's windows in random order, worked out exactly (for the length groups: 20 shuffles). Windows and not runs, because shuffling runs keeps every length. **Other players:** the share of other plays that are in that same item from that moment on for as long, at least 5 plays, at most 100 picked at random, as in analysis 3. **Pairs only:** every item has one chance to go on, games and combine apart, and it is used again at every step.
  5. **Far apart:** the same item 12 frames later, next to two random windows of the same play.
  6. **Borders with noise:** saved 0.5x noisy copy, typed again with `windows_and_types`. One to one within 0.2 s, luck = as many borders at random places, 20 draws. **Keeps its number:** at least half of its frames have the same number in the other copy, over the frames that are in a sequence in both.
  7. **Later starts:** the saved sliding windows typed with the fixed averages, and then every fourth one from frame 1, 2 or 3. Same two measures.
  8. **Runs of 1 or 2 frames joined:** as in analysis 3, sliding only, counted only.
  9. **Half-view:** the rule of analysis 4 on the v3.0 types (1 or 2 frames, a stronger type the same way within 3 frames). Only sliding, because a fixed hold is at least 4 frames.
  10. **Not for M1:** the other half and players it wasn't made from (nothing is learned), half-views on both sides (a hold has one type).
  11. **Numbers:** players the same inside positions, positions the same, games and combine half each, 1,000 redraws of players.
  12. **Pictures:** the 12 plays of analysis 3 (the same seed and rule), saved for all methods.
- Code `p1/seq_setup.py`, `seq_hold.py`, `seq_hold_check.py`, `seq_hold_report.py`, tests `tests/test_seq_setup.py`, `tests/test_seq_hold.py`. Output `out/reports/seq/setup/`, `out/reports/seq/1_hold/`.
- **Run (2027-01-01).** Sample 8 s, full run 51 s. Report: `out/reports/seq/1_hold/report.md`. **Not judged by the user yet.** Results:

  | | Speed fixed | Angle fixed | Speed sliding | Angle sliding | Pairs fixed |
  |:--|:--|:--|:--|:--|:--|
  | Trial sequences per play (shuffled) | 9.1 (12.9) | 9.5 (12.6) | 10.9 (46.7) | 14.2 (46.3) | 11.8 (14.1) |
  | Middle length (10 to 90%), frames | 4 (4 to 12) | 4 (4 to 12) | 4 (1 to 10) | 3 (1 to 9) | 4 (4 to 8) |
  | Time in holds of 15 frames or more | 19% | 19% | 19% | 16% | 9% |
  | Goes on for 8 frames more / pairs only / other players | 19 / 20 / 9% | 19 / 19 / 10% | 20 / 25 / 10% | 18 / 18 / 10% | 9 / 9 / 5% |
  | Same item 12 frames apart, points over its own shuffle | 0.0 | +0.7 | -3.3 | -2.4 | +0.6 |
  | Borders back after 0.5x noise (luck) | 93 (63)% | 90 (67)% | 95 (56)% | 92 (62)% | 95 (82)% |
  | Keep their number: noise / start 1 to 3 later | 94 / 81 to 84% | 86 / 68 to 73% | 94% | 87% | 80 / 54 to 61% |

  - **A hold has no length of its own:** one chance to go on per type gives nearly the same lengths. Averaged over types, not tested per type.
  - Other players come close for long holds in the combine (same drill), not in games.
  - Half-views are 14% of the speed and 19% of the angle sequences (sliding). More often a half-view than on their own: speed 1, 7, 8 and angle 6, 7, 8, 9, 11, 12, 14, 16.
- **Checks:** 11, all right, with separate code. The four single readings equal analysis 6 exactly. A second full run gives the same tables. 950 tests pass (12 new). One new test failed at first, because I had counted the expected number wrong by hand. The code was right.
- **Corrected before this was logged:** the first version of the report said long holds are largely the usual shape of a play. That is only true for the combine.
- Nothing picked, nothing committed. Stopped here for the user. M2 is next if the user says so.

## 2027-01-01: state models with durations, E0 (made-up plays), logged before the code was written
- **User:** find out what state models with durations give on the frames of WRs and DBs, with the phase 1 outputs as input. The draft is `CLAUDE_state_models.md`. One experiment at a time, nothing is picked. This entry: E0 only, then stop.
- **User's answers:** try `ssm` in the current `.venv`. A small add-on around it is fine, the fitting stays in the package. Duration models with 8 and 16 states, 1,000 made-up plays per kind. The plan with the settings below was approved.
- **Found in the source of `ssm` (commit eb6c8aa) before running anything:**
  1. No longest stay. Its length curve is 1 + a negative binomial with a shape number of at most 20. The tightest spread for an average of 8 frames is 3.1 (a coin: 7.5), for 20 frames 6.1 (19.5).
  2. No weights per play, and no model that sets its own number of states.
  3. In the duration model the start chances add up to more than 1, so its score is too high. A state without stays crashes it. It copies its matrix for every frame.
  4. Plain numbers and labels can't go into one model.
- **The add-on** (`p1/state_ssm.py`) fixes 3 and 4 and nothing else.
- **Corrected in the draft:** WR and DB have 7,574 plays and 2,679 reps (190 players, 605,525 frames), not about 11,000 plays.
- **Claude's settings:**
  1. **Made-up plays:** speed and turn per frame, to x and y, 0.5x tracking noise, then the same smoothing and windows as real plays. Lengths of plays from real WR and DB plays. 1,000 per kind, 200 of them never fitted. One made-up play = one player.
  2. **States with lengths:** 8 states, each its own speed (0.2 to 8 yd/s) and turn (0 to 200 deg/s), usual lengths of 5 to 25 frames with a spread of 20%. Tighter than the package's own curve, on purpose. Speed moves to the new level at a limited rate.
  3. **States, coin lengths:** the same states and average lengths, every stay ends by a coin.
  4. **No states:** one smooth wander with the spread of speed, the turn at that speed, and how slowly both change, all from real WR and DB plays (positions the same, games and combine half each).
  5. **Inputs:** all on the same frames, a window's values at its middle frame, so 2 frames at each end are left over. D: speed, speed change, size of turn (log), turn 0 under 0.5 yd/s, scaled on real frames. C: the 7 prepared features, a blank 53 gets the average. AB: closeness to the 11 speed and 17 angle sliding types as numbers, and the two labels. A random shift of 0.05 of the spread on every number, so a state can't lock on to exact repeats.
  6. **Fits:** plain and duration, 8 and 16 states, 50 rounds, 5 starts from k-means, the one that fits the fitted plays best is read. The plain model also with 4, 32 and 64 states (minutes only).
  7. **Halves:** 5 splits of the fitted plays, one start each, compared on the 200 new plays. **Every 4th frame:** one fit.
  8. **A length of its own:** how often a stay goes on, next to one fixed chance. Stays cut off by the end count up to the cut. Luck = simulated coin stays.
  9. No pass mark.
- Code `p1/state_ssm.py`, `state_setup.py`, `state_made.py`, `state_made_check.py`, `state_made_report.py`, tests `tests/test_state_*.py`. Output `out/reports/state/0_made_up/`.
- **Installed (2027-01-01):** `ssm` builds and runs on Python 3.14. Added to `.venv`: ssm 0.0.1 (commit eb6c8aa), autograd 1.9.1, Cython 3.3.2, setuptools 84.2.1. Nothing that was there changed. All 950 old tests pass afterward.
- **Changed after the sample (60 plays per kind), before the full run:**
  1. The full run would have taken about 2.8 hours. The add-on now also counts the steps between states as a matrix product and works out the fit of all frames at once. Same math: tests compare it with the untouched package.
  2. The "no states" plays changed speed too jerkily. How slowly speed and turn change is now worked out from differences between frames.
  3. States whose stays all last 1 frame have no spread to compare and are left out of "a length of its own".
- **Added after the sample:** the 8-state fits started from the true states (`p1/state_made_truth.py`), to tell a stuck search from a model that likes other states better. It was not in the plan.
- **Run (2027-01-01).** Sample 38 s, full run 28 minutes (711 fits). Report: `out/reports/state/0_made_up/report.md`. **Not judged by the user yet.** Results, 8 states with durations unless it says otherwise. Three numbers = states with lengths / coin lengths / no states:

  | | D. Plain frame | C. Features | AB. Labels and closeness |
  |:--|:--|:--|:--|
  | Frames in the right state | 74 / 77% | 70 / 71% | 64 / 64% |
  | True borders found (luck) | 93 (54) / 82 (44)% | 87 (53) / 58 (41)% | 90 (66) / 80 (55)% |
  | Found borders that are true | 44 / 51% | 42 / 39% | 31 / 33% |
  | Spread of stays against a coin (1 = coin) | 0.58 / 0.90 / 0.78 | 0.64 / 0.86 / 0.72 | 0.80 / 0.98 / 0.87 |
  | Time in states that look like they have a length | 85 / 22 / 82% | 88 / 33 / 84% | 85 / 41 / 83% |
  | Other half, 16 states (1 = the same) | 0.92 / 0.92 / 0.41 | 0.73 / 0.70 / 0.43 | 0.63 / 0.69 / 0.58 |
  | Fit on new plays, durations minus plain | +0.030 / +0.002 / +0.011 | -0.054 / +0.116 / -0.022 | +0.017 / +0.004 / +0.032 |

  - **States are found partly.** D is right 91 to 93% of the time away from borders, 43 to 48% within 0.3 s of one. Lengths come out too short (16 frames as 9).
  - **With no states the models still use every state,** and they look nearly as steady with noise and about as ordered as true ones. Smooth movement alone gives stays that look like they have a length.
  - **The duration model adds almost nothing,** also where lengths are real.
  - **The fit never flattens** (plain model, 4 to 64 states), also with 8 true states.
  - **The other half tells states from no states best,** most clearly D with 16 states.
  - **Started from the true states,** 11 of 12 fits end with a worse fit than the usual starts. So it is mostly not a stuck search.
- **Checks:** 12 with separate code, all right. 977 tests pass (27 new). None of the 2,766 files that were under `out/` before has changed.
- Nothing picked, nothing committed. `out/reports/state/0_made_up/work/` holds 600 MB of fits and is not in `.gitignore` yet. Stopped here for the user.

## 2027-01-01: type lengths, step 1 (dial against motion rule on made-up plays), logged before the code was written
- **User:** `docs/Phase 2 - Type lengths.md`. Test the dial and the motion rule against each other, alone and together, first on the made-up plays. This entry: step 1 only, then stop.
- **User's answers:** lengths next to both targets (whole stay and settled part). Fit many types and report all keeping rules, pick none. The best run that fits in about 45 minutes. The plan with the settings below was approved.
- **Correction to E0 (Claude's mistake).** "Lengths come out too short" was judged against the whole stay. In a made-up stay the speed first moves to its new level:

  | All stays that aren't cut off, frames | Whole | Settled | Found, D | Found, C | Found, AB |
  |:--|:--|:--|:--|:--|:--|
  | States with lengths, 8 states, plain / durations | 14.3 | 10.2 | 10.0 / 10.1 | 10.1 / 9.9 | 9.0 / 9.1 |
  | The 16-frame state | 16.0 | 10.0 | 9.4 / 9.4 | 9.0 / 9.1 | 6.0 / 6.0 |
  | States with lengths, 16 states | 14.3 | 10.2 | 9.3 / 9.5 | 8.9 / 8.4 | 6.1 / 6.4 |

  - Found = the found stay at the middle of the settled part. With D and C it is about as long as the settled part. With AB and 16 states it is still too short.
  - **Not explained by this:** the low score near borders. With D and 8 states, settled frames within 0.3 s of a border are right 43 to 45% of the time, the ones still changing 46 to 47%. The plan guessed otherwise. With D and 16 states it does matter (69 to 78% against 51 to 57%).
  - The rest of E0 stands. Its report gets this correction, its fits don't change.
- **Found in `ssm`:** it has the dial (`StickyTransitions`) and the motion rule (`AutoRegressiveObservations`). It has no version that grows on its own, so "many" is 64. Labels can't follow a motion rule, so AB is left out.
- **Claude's settings:**
  1. **Four fits:** values or motion rule, each with the dial off or on. Plain state model, no duration model.
  2. **Dial:** extra "stay" counts per type, as a multiple of the fitted frames: 0, 0.1, 1, 10, 100. Halves use their own frame count.
  3. **Motion rule:** a frame = a rule of the type x the frame before + a fixed step + noise. 1 frame back. A play's first frame tells nothing about its type.
  4. **Types** 16 and 64. **Inputs** D and C. **Plays:** the saved ones of E0, 800 fitted, 200 new, all three kinds.
  5. **Fits:** 50 rounds, 3 starts, 3 splits into halves, with the seeds of E0, so that values with the dial off are E0's own fits again. Read: the start with the best score on the fitted plays, with the dial's own part of the score in it.
  6. **If the sample says it is too slow:** first 2 starts, then 4 dial settings. The splits stay. Over 60 minutes: stop and ask.
  7. **Settled:** a frame into which the speed didn't change. **Length found:** the found stay at the middle of the settled part of every true stay that isn't cut off. Also the middle miss in frames, because a mix of very short and very long stays can have the right average.
  8. **Too long:** a found stay that holds at least half of the settled frames of two or more true stays. As share of stays and of time.
  9. **Borders, halves, noise:** as in E0. Near a border = within 0.3 s, also on settled frames only.
  10. **Keeping rules, limits are starting choices:** at least 1% of the time. At least 10 plays. Found in both halves in most splits: at least half of its frames on new plays are one type there. At least 75% of its frames the same at 0.5x noise. **Added to the plan:** a stricter form of the third, where the frames of the two types together must overlap by half, because one very large type would pass everything in the looser form.
  11. No pass mark, no winner.
- Code `p1/state_dial.py`, `state_dial_check.py`, `state_dial_report.py`, additions to `state_ssm.py` and `state_made.py`, tests `tests/test_state_dial.py`. Output `out/reports/state/1_dial/`.
- **Changed after the sample (60 plays per kind, 55 s), before the full run:** 5 starts and 5 splits, as in E0, instead of 3 and 3. Full-size fits took 8 to 33 s, so this should take about 36 minutes and stays within the user's 45.
- **Run (2027-01-01).** Full run 38 minutes (1,800 fits). Report: `out/reports/state/1_dial/report.md`. **Not judged by the user yet.** Results, plain frame, 16 types, states with lengths unless it says otherwise (true: 14.3 whole, 10.2 settled):

  | | Values, off (E0) | Values, 1x | Values, 100x | Rule, off | Rule, 1x | Rule, 10x | Rule, 100x |
  |:--|:--|:--|:--|:--|:--|:--|:--|
  | Found length, frames | 9.3 | 9.7 | 10.7 | 8.8 | 11.1 | 13.6 | 17.1 |
  | Time in stays that hold 2 or more true ones | 0% | 1% | 2% | 1% | 5% | 10% | 18% |
  | Right near borders / away | 63 / 98% | 62 / 99% | 63 / 99% | 46 / 92% | 59 / 97% | 52 / 95% | 46 / 90% |
  | True borders found | 99% | 98% | 91% | 98% | 85% | 71% | 59% |
  | Found borders that are true | 35% | 40% | 48% | 25% | 44% | 56% | 55% |
  | Two halves agree, with states / without | 0.90 / 0.44 | 0.86 / 0.49 | 0.83 / 0.48 | 0.81 / 0.34 | 0.77 / 0.32 | 0.80 / 0.34 | 0.79 / 0.23 |
  | Stays per play, no states | 9.9 | 7.3 | 5.5 | 28.2 | 2.9 | 2.0 | 1.7 |

  - **No setting finds the whole stay without gluing stays together.** The dial on values gets close to the settled part. The motion rule with a strong dial reaches the whole length, but states of 5 to 8 frames then come out at 12 to 15 (10x).
  - **Nothing clearly improves frames near borders** (at best 5 points). The gap between halves with and without states stays, and no fix clearly widens it.
  - **Motion rule with the dial, plain frame:** plays with no states fall to 2 to 3 stays, plays with states keep 5 to 9. Not with the features.
  - **Keeping rules, 64 types:** "other half" separates states from no states, the strict form most clearly (values: 17 to 35 types against 1 to 4), but it also drops 39 to 72% of the time in plays with states. "1% of the time" works the wrong way around with values.
  - **Limit of the test:** the made-up states hold one speed and turn, which is hard on a motion rule.
- **Checks:** 10 with separate code, all right. Values with the dial off are exactly E0's fits (120 compared). 992 tests pass (15 new). Two new tests and one check failed at first: a stay I had counted wrong by hand, an empty motion rule that `ssm` moves to a random place, and the score `ssm` records, which mixes two rounds when the dial is on. The fits were right.
- Nothing picked, nothing committed. Stopped here for the user.
- **Afterward:** the user asked for the repo to be updated. The `work/` folders under `out/reports/state/` (saved fits, about 880 MB) are now in `.gitignore`.

## 2027-01-02: type lengths, step 1b (a fair test for the motion rule, made-up plays), logged before the code was written
- **User's answers to step 1:**
  1. The change into a movement is its own type, not part of the movement and not thrown away. A stay is scored against its settled part. Changes are scored as stays of their own: are they found, how long are they, do the same kinds of change get the same type?
  2. Before real plays the motion rule gets a fair test: made-up plays whose movements are steady changes, next to the three old kinds. The same four fits, dial settings and table.
  3. The keeping rule is "found in the other half", the strict version beside it. "1% of the time" is dropped. The halves will be split many times. **Not decided:** how many splits, and in what share of them a type has to be found. Claude times it and doesn't pick.
- **Still in force:** no fixed number of types, the data isn't changed, one model for WRs and DBs, feature 7 stays in (it is in input C).
- **Claude's settings (plan approved):**
  1. **Steady changes:** 1,000 plays, 800 fitted, 200 new, lengths of plays, noise, smoothing and windows as before. 8 movements, spread of a length 20%: speeds up by 5 (usual length 8 frames) or 2 yd/s per second (14), slows by 5 (8) or 2 (14), a bend that tightens from 20 to 180 deg/s by a fixed factor per frame (12), one that opens (12), steady straight (16), steady bend of 60 deg/s (10). The rate varies by 10% from stay to stay.
  2. Speed carries on from the movement before and stays between 1 and 9 yd/s. The next movement is picked among those whose usual length fits. If a long stay would leave the range, its rate is lowered, not its length. Two bends in a row keep their side. Every movement gets at least 5% of the time.
  3. Here the change is the movement, so the whole stay is the target. Steady changes (1 to 6) and steady stretches (7, 8) are shown apart.
  4. **Fits:** as in step 1 (values or motion rule, dial 0, 0.1, 1, 10, 100, 16 and 64 types, D and C, 5 starts, 5 splits, the same seeds). 600 fits. The three old kinds are not fitted again, their saved fits are scored again.
  5. **Fresh no-states plays** with new random numbers, D only, 3 starts, no halves (60 fits). The old fits would give "2 to 3 stays" again by construction.
  6. **Changes in the old plays:** the frames at the start of a stay in which speed is still on its way, 3 or more. Shorter ones stay with the settled part after them. Kind of change = from which speed level to which.
  7. **Found:** one found stay covers at least half of the change, and at least half of that stay is the change. Luck: the same windows at random places in their play, 20 draws. The same for settled parts and steady stretches.
  8. **Same kind, same type:** pairs of changes from different plays, by the type at their middle. Same kind, another kind in the same direction, opposite direction.
  9. **Borders** also with changes as stays of their own.
  10. **Keeping:** in how many of the 5 splits a type is found in both halves, loosely and strictly as in step 1. All counts shown, no cut-off.
  11. **Times of splits:** two full fits of 50 rounds at 64 types, at made-up size and at real size (302,763 frames in a half of the WR and DB plays). The real-size set is made-up plays repeated, only for timing.
  12. Sample first. Over 15 minutes: stop and ask. No winner.
- Code `p1/state_steady.py`, `state_steady_check.py`, `state_steady_report.py`, a small change to `state_dial.py`, tests `tests/test_state_steady.py`. Output `out/reports/state/2_steady/`.
- **After the sample (60 plays, 37 s), before the full run:** every movement gets 8 to 16% of the time. The fits should take about 14 minutes with 10 workers, so the run uses 12 to stay under the user's 15. Nothing else changed.
- **Run (2027-01-01, evening).** 660 fits. **It took 32 minutes, over the user's limit of 15.** The estimate was wrong: it used the speed of step 1, but the computer was short on memory and busy, and 12 workers made that worse. Claude told the user only when asked, after 20 minutes. Report: `out/reports/state/2_steady/report.md`. **Not judged by the user yet.**
- **Results, steady changes, D, 16 types** (true: changes 10.5 frames, rest 12.3, 6.3 stays per play):

  | | Values, off | Values, 0.1x | Values, 1x | Values, 10x | Rule, off | Rule, 0.1x | Rule, 1x | Rule, 10x |
  |:--|:--|:--|:--|:--|:--|:--|:--|:--|
  | Changes found as own stay (luck) | 83 (59)% | 87 (65)% | 90 (66)% | 90 (68)% | 85 (62)% | 94 (75)% | 73 (65)% | 55 (48)% |
  | Found length of changes | 9.3 | 9.1 | 10.5 | 11.1 | 7.2 | 9.5 | 15.6 | 21.0 |
  | Time in stays that hold 2 or more true ones | 13% | 13% | 17% | 18% | 2% | 7% | 28% | 57% |
  | Same as the truth | 0.36 | 0.33 | 0.35 | 0.37 | 0.54 | 0.43 | 0.38 | 0.20 |
  | Two halves agree | 0.66 | 0.60 | 0.60 | 0.56 | 0.56 | 0.58 | 0.51 | 0.50 |
  | Stays per play | 13.1 | 10.0 | 8.1 | 6.9 | 18.4 | 8.7 | 5.9 | 4.4 |
  | Stays per play, fresh no states | 9.7 | 8.7 | 7.2 | 6.1 | 28.2 | 8.1 | 3.1 | 2.2 |

  - **The motion rule does better than values on steady changes with a light dial** (0.1x), mostly in bends, and worse with a strong one. With 64 types and 0.1x: 0.48 against 0.16 like the truth. Two halves don't agree more.
  - **Plays with no states still become 2 to 3 stays** with D, the rule and the dial at 1x or more, also fresh ones. A strong dial shrinks plays with real movements too (3.3 stays at 100x), so few stays alone proves nothing.
  - **Changes in the old plays:** values find 76 to 94% (luck 44 to 49%). Two changes of the same kind get the same type in 52 to 71% of pairs, another kind in the same direction 13 to 22%, the opposite direction 0 to 2%.
  - **Found in the other half:** with values it separates plays with and without states. With the motion rule and D, 64 types, it doesn't (17 to 24 types against 6 to 23 in 3 or more of 5 splits). With C it does.
- **Times of splits, 64 types, one dial setting:** one split (two full fits) is about 1 minute of fitting at made-up size. At real size 2.5 minutes per half-fit when run in full (motion rule, D), 2 to 5 for the other fits. 10 / 20 / 50 / 100 splits of one fit at real size: 14 / 28 / 69 minutes / 2.3 hours, 5 fits side by side. All four fits on both inputs: 1.8 / 3.7 / 9.2 / 18.5 hours. **Nothing picked.**
  - A half of the real plays has about 282,000 frames for the model, not 302,763 as in setting 11: the first and last 2 frames of a play are left over. The timing used the right number.
- **Checks:** 10 with separate code, all right (5,180 numbers counted again). One check was wrong at first: it paired borders in order, the project's rule is closest first. 1,001 tests pass (9 new). None of the 2,802 earlier files under `out/` changed.
- Nothing picked, nothing committed. Stopped here for the user.

## 2027-01-01: state models, a small first test on real plays, logged before the code was written
- **User:** no more made-up data for now. 40 WR and 40 DB development players at random, up to 20 game plays each and all their combine reps. Two fits, dial at 0.1x, 32 types, WRs and DBs, games and combine in one model: (1) plain values on the plain frame (D), (2) motion rule on the 7 phase 1 features (C). 5 splits of the players into halves. No cut-off for keeping a type, shown at "3 of 5" and "5 of 5". It picks nothing. Limit 30 minutes.
- **Claude's settings:**
  1. **Players:** seed 20270102, 40 of 90 WR and 40 of 100 DB, all equally likely. Some have only games or only the combine. Game plays: 20 at random, or all if there are fewer. The plays of `state_setup.real()`, so no test players and none of the 60 plays to mark.
  2. **Inputs** as on the made-up plays: frames 2 to n - 3, E0's scale and cut-offs, random shift of 0.05. No play is weighted or copied.
  3. **Fits:** 50 rounds, 5 starts, the best on the fitted plays is read. A half: 1 start. The dial is 0.1 x the frames that are fitted.
  4. **Halves:** 20 WR and 20 DB each. Both halves read all plays of the 80 players. There are no plays outside both halves, as there were in step 1b.
  5. **Found again:** as before: in both halves of a split, at least half of the type's frames are one type there. Strict beside it: the two types overlap by half of all frames in either.
  6. **Made-up numbers next to it:** step 1b with 16 and 64 types, the same dial and fit. It had no 32.
  7. **Where something happens:** the saved events of analysis 2. Main ones first (1.5 yd/s or 30 deg in 0.4 s, not in the first 0.5 s, not at the very end, turns at 2 yd/s or more), all of them beside it. A border lands on one if it is within 0.2 s of the middle of the event's 0.4 s. Luck: all borders of a play moved by the same random number of frames, around the end back to the start, 200 draws. Also the other way round: events with a border.
  8. **Each type:** share of game and combine time, share WR and DB (of its frames, next to the share of all frames), how many players have it, average speed, speed change and size of turn in real units.
  9. **Short stays between longer ones:** 5 frames or fewer, shorter than the stay before and the one after, not the first or last of a play. Also with limits of 3 and 8 frames.
  10. **Pictures:** 12 plays of 12 players, 6 WR and 6 DB, at random among all plays used, seed 20270103.
- Code `p1/state_real.py`, `state_real_check.py`, `state_real_report.py`, tests `tests/test_state_real.py`. Output `out/reports/state/3_real_small/`.
- **Time:** one fit 45 to 56 s, so the whole run was expected to take about 4 minutes. It took 3 min 14 s (30 fits; this line first said 40).
- **Results, `out/reports/state/3_real_small/report.md`. Not judged by the user yet.** 1,198 game plays, 1,116 reps. Values on D / motion rule on C:
  - Stays per play 9.5 / 8.5, length 5 / 5 frames (10% 2 / 2, 90% 11 / 13). All 32 types used, 28 / 24 hold 90% of the time.
  - Two halves agree 0.49 / 0.39. Made-up with 16 / 64 types: steady changes 0.60 / 0.50 and 0.72 / 0.45, no states 0.44 / 0.34 and 0.45 / 0.21. Another start on the same players: 0.51 / 0.53, so much of it is the start and not the players.
  - Found again in 3 of 5 splits 18 / 12 types, in 5 of 5 11 / 6. Strict 5 / 4 and 4 / 0.
  - Borders on a main event 15% (luck 12) / 13% (11). Events with a border 80% (63) / 61% (54). The test uses the middle of an event, so a stay that is the whole speed-up counts as a miss.
  - Short stays (5 frames or fewer) between longer ones: 8.0 / 7.6% of the time.
- **Fixed before the report was done:** in the pictures, types over 9 yd/s got the palest color instead of the darkest. The numbers were not touched.
- **Checks:** 9 with separate code, all right (598 numbers counted again, 4 fits made again the same). 1,005 tests pass (4 new). None of the 2,816 earlier files under `out/` changed.
- Nothing picked, nothing committed. Stopped here for the user.

## 2027-01-01: state models on the same real plays, more starts and more fits, logged before the code was written
- **User:** "lets try more starts and more fits. rerun". Claude read this as: more random starts for every fit, also for the halves, and the two missing combinations. Fewer types was Claude's suggestion, the user didn't take it up, so 32 stays.
- **Claude's settings:**
  1. **The same** 80 players, plays, inputs, 32 types, dial 0.1x, 50 rounds and 5 splits as `3_real_small`.
  2. **Four fits:** values and motion rule, each on the plain frame and on the 7 features. So the rule and the inputs can be told apart.
  3. **Starts:** 20 on all players (was 5), 4 per half (was 1). The best on the fitted plays is read. The 30 fits of the last run are used again, the same seeds would give the same fits.
  4. **Do more starts help?** Two separate groups of n starts, the best of each, how much they agree: n = 1, 2, 5, 10, 200 random draws. The same for halves with n = 1, 2, 3, 4.
  5. **Made-up numbers** had 1 start per half, so they are put next to the real number with 1 start, not with 4.
  6. Everything else as in `3_real_small`, the same 12 plays in the pictures.
  7. **Time:** expected about 24 minutes, limit 30. Fits go in rounds and are saved one by one. If the run is heading past 30 minutes it stops itself and the user is asked.
- Code `p1/state_more.py`, `state_more_report.py`, `state_more_words.md`, tests `tests/test_state_more.py`. `state_real_check.py` also checks this run. Output `out/reports/state/4_real_more/`.
- **Time:** 210 new fits in 24 minutes, 30 taken from the last run.
- **Results, `out/reports/state/4_real_more/report.md`. Not judged by the user yet.** In the order values D / rule C / values C / rule D:
  - **More starts don't make the types steady.** Same players, best of 1: 0.53 / 0.51 / 0.58 / 0.41, best of 10: 0.51 / 0.57 / 0.63 / 0.49. Two halves, best of 1: 0.47 / 0.38 / 0.51 / 0.35, best of 4: 0.47 / 0.43 / 0.50 / 0.37. Claude had suggested that more starts would help. They mostly don't.
  - Values come back more than the motion rule with both inputs. Features a little more than the plain frame with both rules.
  - Found again in 5 of 5: 11 / 5 / 14 / 8 types, strict 2 / 1 / 4 / 3. In 3 of 5: 21 / 14 / 22 / 9.
  - Borders at events change with the start: values D 88% of hard brakes in `3_real_small` (luck 68), 67% here (luck 67).
  - Fits still gained 17 to 66 in log score in round 50, the middle start is 400 to 2,300 behind the best. More rounds not tested.
- **Checks:** 11 with separate code, all right (1,196 numbers counted again, 8 fits made again the same). 1,008 tests pass (3 new). No earlier file under `out/` changed.
- Nothing picked, nothing committed. Stopped here for the user.
