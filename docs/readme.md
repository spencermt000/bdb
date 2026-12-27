# A universal movement language for football

This project describes how any player moves, in NFL games and at the combine, in one shared language. It's built on the 2027 Big Data Bowl data: 10 Hz tracking of about 510 rookies from the 2023 to 2025 drafts.

- **It's learned from everybody,** not from one position or one drill.
- **No movement categories are picked in advance.** Nothing starts out as a "cut" or a "break".
- **Each play is split into short pieces, and similar pieces get the same type.** A play can then be read as a sequence of types.

**Where it is now:** phase 1 is done and its types are saved as v3.0. Phase 2, which reads the layers together, is in progress.

## Where to start

| Read this | For |
|---|---|
| [MAIN DOC](MAIN%20DOC.md) | The goal, the data, the cleaning and a summary of every layer |
| [Phase 1 - Features](Phase%201%20-%20Features.md) | How 45 features became 7 |
| [Phase 1 - Types](Phase%201%20-%20Types.md) | How the v3.0 types were made, what was tested, and which types to be careful with |
| [Phase 2 - MAIN](Phase%202%20-%20MAIN.md) | The phase 2 problem |
| [Phase 2 - Results](Phase%202%20-%20Results.md) | What phase 2 has found so far |
| [LOG](LOG.md) | Every decision and result, by date |

The phase 2 notes above were written about the v1.0 layers.

## Phase 1: the current layers (v3.0)

Every piece is a window of 4 moves (5 frames, 0.4 s). **Fixed** windows are back to back. **Sliding** windows start at every frame. There is no path layer.

| Layer | Made from | Fixed | Sliding |
|---|---|---:|---:|
| Speed | Average speed, % of his top speed in that play, net speed change, total acceleration | 13 types | 11 types |
| Angle | Net turn, sideways acceleration, total acceleration, away from or back toward his start | 18 types | 17 types |

- Each of the four sets has its own type numbers. Type 0 means he's standing still.
- Left or right, time since the start, distance already run and distance from the start are saved beside the types, not in them.
- 75 test players are locked until the end. The types were made without them.

The sets are in [`out/reports/v3/final/`](../out/reports/v3/final). Each folder has `types.csv` (what each type looks like), `gaps_between_types.csv` (how far apart they are) and `averages.npz`.

### Get the types of a play

```python
import numpy as np
from p1.v3final import windows_and_types, distance

k = np.arange(30)                  # frames since the snap, 10 per second
x = 20 + 0.6 * k                   # position in yards, not smoothed
y = np.full(30, 25.0)

sets = windows_and_types(k, x, y)  # give it the whole play
sets["speed sliding"]              # one row per window
distance("angle fixed", 3, 12)     # how far apart two types are
```

This works without the raw data. Run it from the main folder of the repo.

### The code behind v3.0

| Step | Code (in `p1/`) | Output (in `out/reports/`) |
|---|---|---|
| Setup: the plays that are used | `check1_setup` | `phase1_check/setup/` |
| Features, step 0: build them | `feat3_setup` | `v3/features/setup/` |
| Step 1: broken, flat or noisy? | `feat3_trust` | `v3/features/step1/` |
| Step 2: how related are they? | `feat3_related` | `v3/features/step2/` |
| Step 3: what does each one add? | `feat3_adds` | `v3/features/step3/` |
| Step 4: are the lists useful? | `feat3_useful_run` | `v3/features/step4/` |
| The final features | `feat3_final` | `v3/features/final/` |
| Analyses 1 to 6: choosing the types | `types3_make`, `types3_same`, `types3_miss`, `types3_runs`, `types3_what`, `types3_squeeze`, `types3_new` | `v3/analyses/` |
| **The saved types** | `v3final_save`, `v3final_check`, `v3final_report` | `v3/final/` |

Each file says at the top how to run it, like `.venv/bin/python -m p1.v3final_check`. Most steps have a `_check` file that works the numbers out again with separate code.

## The first version (v1.0)

Four layers, kept as they were. Phase 2 started from these.

| Layer | Types | Saved in `out/reports/` |
|---|---:|---|
| Path | 181 | `path/step5/all_types.csv` |
| Speed | 156 | `speed/types_shared/types_plain.csv` |
| Angle | 48 | `angle/v1_final/` |
| Fixed length (0.4 s) | 18 | `layers/fixed4_v1_final/` |

## Running it

- **Python:** made with 3.14. The main packages are numpy, pandas, pyarrow, numba, scipy, scikit-learn, umap-learn, matplotlib, PyYAML, tabulate and pytest.
- **Raw data:** not in this repo. To rebuild anything, set `paths` in `config.yaml` to your own copy. The code reads `game_tracking_2023` to `2025`, `player_play`, `games`, `players`, `combine_tracking` and `combine_results` (all `.csv`).
- **Base data:** `p1.units` cleans the plays, and `p1.splits` sets the player split. Later steps also need files from the v1.0 layers, so the v3.0 table above isn't enough for a full rebuild from raw data.
- **Tests:** `.venv/bin/python -m pytest tests`. Many need the raw data or files that aren't in the repo.
- **Not on GitHub:** pictures, large files and the `report.md` files that the docs and the log mention.
