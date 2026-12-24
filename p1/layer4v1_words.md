# Layer 4 v1.0: fixed pieces, 18 types, with direction

318,655 pieces of 17,256 game plays and 5,344 combine reps, development players only. The 60 plays to mark are left out. **Whether this becomes the main vocabulary is decided later.**

## Plain answer

**v1.0 is saved, and everything matches.** The 18 types are round 3's set E at 0.75, unchanged. Each moving piece also has a direction.

- **One function:** `cut_and_type` in `p1/layer4v1.py` takes one play's frames, x and y and gives its pieces and types. Run again on all 22,600 plays and reps, it gives exactly the saved pieces, in all 35 columns.
- Types, gaps, second types and features equal rounds 1 and 3. Directions equal `../fixed4_direction/`.

![](types.png)

## How to use it

```python
from p1.layer4v1 import cut_and_type, distance
cut_and_type(k, x, y, left=True, defense=False)   # a game play: left = the play goes left, defense = he is on defense
cut_and_type(k, x, y)                             # a combine rep
distance(3, 12)                                   # gap between two types, 0 = still
```

| What | File |
|:--|:--|
| The 18 types: size, players, middle of each feature, closest type | `types.csv` |
| Averages, scaling, gaps, direction borders (what the function reads) | `types.npz` |
| Gaps between all types, still included | `gaps_between_types.csv` |
| The 5 direction groups | `direction_groups.csv` |
| How often each type with direction appears | `types_with_direction.csv` |
| Every piece | `pieces.parquet` |
| Average path and speed of each type, only for drawing | `usual_shapes.npz` |
| The checks | `checks/checks.csv` |

**Columns of `pieces.parquet`**
- **Type:** `type` (0 = still), `gap_to_type`, `fits` (gap up to 0.75), `second_type`, `gap_to_second_type`.
- **Direction:** separate columns for games (`games_direction_from_his_own_way`, `games_direction_group`, `games_type_with_direction`) and the combine (`combine_direction_from_his_first_direction`, `combine_direction_group`, `combine_type_with_direction`). **Never mix them.** The other side's columns are blank or 0.
- **The 6 features,** `average_speed`, `distance_yd`, `signed_net_turn`, and the order in the play (`piece`, `pieces`, `first_frame`, `seconds`).
- **Marks:** `is_still`, `is_slow_piece` (1 to 4 slow frames), `is_rise_and_fall`, `is_dip`, `is_last_piece`, `first_direction_to_farthest_point`, `first_direction_uncertain`.
- **Added when saving,** because x and y don't say it: player, position, `is_LB`, route, drill, throw, and **`tracking_jump`, which needs the vendor's speed.** The function doesn't give these.

## The 18 types

{types}

## What is shaky

- **On WR routes, average speed with direction does as well as these types with direction** (61.3 and 61.4%, 50% is chance). **Direction alone gets 60.0%.**
- **The exact type depends on the starting frame:** moved by 1 frame, 70% keep it. After 0.5x noise, 77% do. Use the gaps between types.
- **The types are slices of a smooth spread.** 30% of pieces are almost as close to a second type.
- **Combine direction:** {uncertain}% of reps have an uncertain first direction, mostly in drills that start with a turn. They are marked.
- **Types 15, 17 and 18 are 42 to 51% slow pieces.** Their turns can be partly tracking wobble.
- **A bit of the combine's position rounding is still in the types** (5.9% of combine pieces, round 3).

## Choices that were not in the request

- **Slow** means 1 to 4 frames under 0.5 yd/s here. Rounds 1 to 3 said slow from 2. The number of slow frames is saved too.
- **Rise and fall or dip** uses round 3's line of 0.1 yd/s.
- **The direction group is saved beside the exact angle,** and the type with direction as text (3.1).
- **Still** has the gap 1.29 to every type, as in `../fixed4_sequences/`.
- **Added:** the average path and speed of each type, for drawings and the viewer.
