Phase 1: a universal movement language. The spec is `phase1_spec.md`, and the decisions and results so far are in `LOG.md`.

Raw files the code reads (read-only):
/Users/spencerthompson/Desktop/Projects/01.core/BigDataBowl/raw/{game_tracking_2023..2025,player_play,games,players,combine_tracking}.csv
V3 reference units (read-only, used only for the regression check): bdb-27-passing/codebase_v2/out/v3/data

Run from this folder with `.venv/bin/python -m ...`:

| Step | Command | Output |
|---|---|---|
| M1 units | `p1.units` | out/data/game_*.parquet, drill_*.parquet, regression_v3.json |
| M1 split | `p1.splits` (draws once, then verifies the lock) | out/data/splits.parquet, splits_lock.json, out/reports/inventory.md |
| M2 pilot | `p1.pilot_smoothing` (~5 min) | out/reports/pilot_smoothing/ |
| Fixed-length rows | `p1.fixedlen_an run` (~6 min; `time --plays N` for a subset) | out/data/fixedlen_*.parquet, out/reports/fixedlen/ (the summary at the top of report.md is written by hand; a rerun replaces it) |
| Window alignment | `p1.fixedlen_align run` (~3 min; `--plays N` for a subset) | out/reports/fixedlen/align/ (hand-written summary, as above) |
| Noise and cross-player check | `p1.fixedlen_check run` (~2 min; `--plays N` for a subset) | out/reports/fixedlen/check/ (hand-written summary, as above) |
| Noise limit from sprints, turning Ks | `p1.fixedlen_limit run` (~40 s) | out/reports/fixedlen/limit/ (hand-written summary, as above) |
| Path strategy, step 1 | `p1.pathcut_step1` (~1 min; `--plays N` for a subset) | out/data/path_*.parquet, out/reports/path/step1/ (hand-written summary, as above) |
| Path strategy, step 2 | `p1.pathcut_step2` (~2 min; `--plays N` for a subset; needs step 1) | out/reports/path/step2/ (hand-written summary, as above) |
| Path strategy, step 3 | `p1.pathcut_step3` (~3 min; `--plays N` for a subset; needs step 1) | out/reports/path/step3/ (hand-written summary, as above) |
| Path strategy, step 4 | `p1.pathcut_step4` (~5 min; `--plays N --halvings 5` for a pilot; needs steps 1 and 3, and the pilots in step4/pilot/) | out/reports/path/step4/ (hand-written summary, as above) |
| Path strategy, step 5 | `p1.pathcut_step5` (~2 min; needs step 4) | out/reports/path/step5/ (hand-written summary, as above) |
| Path strategy, step 5, plays section | `p1.pathcut_step5_plays` (~15 s; run after step 5, whose rerun rewrites the report) | section 5 of the step 5 report |
| Path strategy, step 6 | `p1.pathcut_step6` (~50 s; needs steps 4 and 5) | out/reports/path/step6/ (hand-written summary; a rerun rewrites the report) |
| Path strategy, turning rule test | `p1.pathcut_turning` (~4 min; needs steps 4 to 6) | out/reports/path/turning/ (hand-written summary; a rerun rewrites the report) |
| Path strategy, 181, 112 and 124 types compared | `p1.pathcut_overlap_run` (~3 min; ~1 min more if half_and_start_types.npz is missing; needs steps 4 to 6 and the turning test) | out/reports/path/overlap/ (hand-written summary; a rerun rewrites the report) |
| Path strategy, the 181 or the 124 on whole paths | `p1.pathcut_choose_run` (~2 min; ~3 min more if types_without_players.npz is missing; needs step 4, the turning test and the overlap comparison) | out/reports/path/choose/ (hand-written summary; a rerun rewrites the report without it) |
| Path strategy, side analysis | `p1.pathcompare_run` (~1.5 min; `--plays N --pairs N` for a subset; needs step 1) | out/reports/path/compare/ (hand-written summary, as above) |
| Tests | `-m pytest tests` | |

Code: `p1/common.py` (config, helpers), `p1/data.py` (loaders; test players filtered unless allow_test),
`p1/preprocess.py` (§4: smoothing, still spans, direction mask, progress steps, step weights, time warp, noise).
