"""The report of the v3.0 types (LOG.md, 2026-12-25).

    .venv/bin/python -m p1.v3final_report"""
import pandas as pd

from . import v3final as V
from .feat3_setup import COL

HEAD = {"1": ("average speed, yd/s", 1), "7": ("% of his top speed", 0), "9": ("net speed change, yd/s", 1), "36": ("total acc., yd/s²", 1), "20": ("net turn, °", 0), "34": ("sideways acc., yd/s²", 1), "53": ("away (+1) or back (-1)", 2)}


def main():
    T, still, n, one = {}, {}, {}, None
    for s in V.SETS:
        f = V.folder(s.replace(" ", "_")); T[s] = pd.read_csv(f / "types.csv", keep_default_na=False); D = pd.read_parquet(f / "windows.parquet", columns=["data", "play", "player", "is_LB", "is_still", "is_53_blank", "fits"]); m = D[~D.is_LB]; still[s] = 100 * m.is_still.mean(); go = m[~m.is_still]; n[s] = {"all": len(D), "LB": int(D.is_LB.sum()), "fits": 100 * go.fits.mean(), "blank": 100 * go.is_53_blank.mean(), "plays": D[["data", "play"]].drop_duplicates().data.value_counts(), "players": D.player.nunique()}
    ck = pd.read_csv(V.folder("checks") / "checks.csv"); assert not ck.wrong.any(); num = lambda x, d: f"{float(x) + 0:.{d}f}".replace("-0.00", "0.00") if round(float(x), d) else f"{0:.{d}f}"
    def tab(s):
        l = V.SETS[s][0]; O = []
        for r in T[s].to_dict("records"): O.append({"type": f"**{r['type']}** ⚠" if str(r["careful"]) == "True" else str(r["type"]), "time": f"{r['share_of_time_pct']:.1f}%", "players": r["players"], **{HEAD[c][0]: f"{num(r[f'{COL[c]}, 50%'], HEAD[c][1])} ({num(r[f'{COL[c]}, 10%'], HEAD[c][1])} to {num(r[f'{COL[c]}, 90%'], HEAD[c][1])})" for c in V.LAYERS[l]}, "under 2 yd/s": f"{r['under_2_yds_pct']:.0f}%", "keeps type, 0.5x noise": f"{r['keeps_type_noise_pct']:.0f}%", "closest type (gap)": f"{r['closest_type']} ({r['gap_to_closest']:.2f})"})
        return pd.DataFrame(O).to_markdown(index=False, disable_numparse=True)
    marks = pd.DataFrame([{"set": s, "type": r["type"], "why": r["careful_reason"]} for s in V.SETS for r in T[s].to_dict("records") if r["careful_reason"]]).to_markdown(index=False); rg = lambda s, c: f"{T[s][c].min():.0f} to {T[s][c].max():.0f}%"; at = lambda s, j, c: T[s].set_index("type").at[j, c]; p = n["speed sliding"]["plays"]; near = pd.DataFrame([{"set": s, "types": len(T[s]), "windows": f"{n[s]['all']:,}", "inside the limit": f"{n[s]['fits']:.1f}%", "almost as close to a second type": f"{(T[s].almost_as_close_to_a_second_pct * T[s].share_of_time_pct).sum() / 100:.0f}%", "keeps its type, 0.5x noise": f"{(T[s].keeps_type_noise_pct * T[s].share_of_time_pct).sum() / 100:.0f}% ({rg(s, 'keeps_type_noise_pct')})"} for s in V.SETS]).to_markdown(index=False)
    (V.folder() / "report.md").write_text(f"""# v3.0 types: speed and angle, fixed and sliding windows

**v3.0 is saved, and everything matches.** The four sets are exactly the types of analysis 6 at limit 0.75, with the same type numbers. {p['games']:,} game plays and {p['combine']:,} combine reps, development players only. The 60 plays to mark are left out.

{near}

Each set has its own type numbers. Type 3 of one set has nothing to do with type 3 of another. Type 0 = still in every set.

## How to use it

```python
from p1.v3final import windows_and_types, distance
sets = windows_and_types(k, x, y)     # one whole play or rep. k = frames since the snap (or the start of the rep), 10 per second
sets["angle sliding"]                 # one row per window, the same columns as windows.parquet
distance("angle sliding", 3, 12)      # gap between two types of a set
```

- x and y are the tracked positions in yards, not smoothed. Works for games and the combine.
- **Give the whole play, not a part.** "% of his top speed" needs the top speed of the play, and three other columns count from its start.
- The function doesn't know the player, so it doesn't give player, position or LB.
- A window is 5 frames (0.4 s). **Fixed** = windows back to back, from frame 0. **Sliding** = one from every frame.

## Files

| File | What |
|:--|:--|
| `preparation.json` | How every feature is prepared, and the limit. The function reads this |
| `speed_fixed/`, `speed_sliding/`, `angle_fixed/`, `angle_sliding/` | One folder per set, each with the 4 files below |
| `windows.parquet` | Every window |
| `types.csv` | One row per type |
| `averages.npz` | `averages` (types x 4 prepared features; row 1 = type 1), `gaps` (types x types), `features` (their names) |
| `gaps_between_types.csv` | The same gaps as a table |
| `checks/checks.csv` | The {len(ck)} checks |

**Columns of `windows.parquet`**

| Column | What |
|:--|:--|
| `data`, `play`, `player`, `position`, `year_group` | `data` = games or combine. A play number is only unique inside one of them |
| `is_LB` | LB. They have types, but didn't help make them |
| `made_the_types` | This window helped make the types: not still, not LB, and for angle 53 isn't blank |
| `first_frame` | First of its 5 frames |
| `type`, `gap_to_type` | Closest type and its gap. Still: type 0, no gap |
| `fits` | The gap is 0.75 or less |
| `second_type`, `gap_to_second_type` | The second closest |
| `19 side` | He turned left or right. Not used for the type |
| `58 time since the start` | Seconds, at the first frame |
| `59 distance already run`, `60 distance from where he started` | Yards, at the first frame |
| `is_still` | All 5 frames under 0.5 yd/s |
| `is_under_2_yds` | Average speed under 2 yd/s (still windows too) |
| `is_53_blank` | He ran less than 0.2 yd, so 53 has no value (still windows too). The angle type then comes from the other 3 features |
| 4 features | As they are, in real units |
| the same 4 with `(prepared, new)` | With the new preparation. **The "(prepared)" columns in `features/final/windows.parquet` are the old one. Don't mix them** |

**Columns of `types.csv`:** `share_of_time_pct` (also for games and the combine apart), `windows`, `players`, the 10, 50 and 90% of each feature, `under_2_yds_pct`, `keeps_type_noise_pct` (0.5x noise), `closest_type`, `gap_to_closest`, `fits_pct`, `almost_as_close_to_a_second_pct` (second gap up to 1.25 times the first), `side_swaps_noise_pct` (angle only), `careful`, `careful_reason`.

## The types

Middle value, with 10 to 90% in brackets. Time = share of the time he isn't standing still ({min(still.values()):.1f} to {max(still.values()):.1f}% of windows are still). ⚠ = be careful, see below.

### Speed, fixed: {len(T['speed fixed'])} types

{tab('speed fixed')}

### Speed, sliding: {len(T['speed sliding'])} types

{tab('speed sliding')}

### Angle, fixed: {len(T['angle fixed'])} types

{tab('angle fixed')}

### Angle, sliding: {len(T['angle sliding'])} types

{tab('angle sliding')}

## What is shaky

**Types to be careful with**

{marks}

- The sliding ones are the user's. **The fixed ones have the same two problems:** type 18 like sliding 17, and types 9, 11, 12, 13 and 14 like sliding 10 to 13. Fixed 11 turns a bit more than the others ({at('angle fixed', 11, COL['20'] + ', 50%'):.0f}° in the middle), but changes type as often.
- **The rule:** it keeps its type in under 75% of windows, or its middle turn is 60° or more and its side swaps in 5% or more. I set it so that it gives exactly the user's sliding types, then used it on the fixed ones. There is a clear gap in the fixed set (72% and under, then 80% and up). In the sliding set type 16 is just above the line ({at('angle sliding', 16, 'keeps_type_noise_pct'):.0f}%).
- **In types with almost no turn, the side means little.** At 1 to 4° left and right swap easily. The side isn't part of the type.

**All types**
- **They are slices of a smooth cloud,** not separate groups. Use the gaps, not only same or different.
- **The numbers of types aren't fixed facts.** Two speed groups, with 18 and 5% of the time, are close to the 5% line: 5.1 and 5.5% outside in fixed (split), 4.7 and 4.9% in sliding (kept). That is why there are 13 and 11.
- **Angle fixed 18 and sliding 17 are wide:** only {at('angle fixed', 18, 'fits_pct'):.0f} and {at('angle sliding', 17, 'fits_pct'):.0f}% of their windows are inside the limit. Nearly all of them are under 2 yd/s.
- **Noise is a lower limit on doubt,** because the saved track already has its own noise in it.
- Whether these make good words for phase 2 is not tested.

## Small choices

- **Weights:** every player counts the same inside his position, positions the same, games and combine half each, as in analyses 4 to 6. For the middle values and the share under 2 yd/s, every play of a player also counts the same.
- **Each file has the 4 features of its own layer.** The other layer's are in its own file, on the same windows.
- **Still has no gap to other types,** because it has no average.
- **7 could be blank in a new play** where he never holds 0.5 yd/s for 3 frames but isn't still in every window. The type then comes from the other 3. It never happens in the saved windows.
- The careful marks are in `types.csv`, not beside every window.

## Checks

{len(ck)} checks, all right (`checks/checks.csv`):
- The function, run on all {p.sum():,} plays and reps, gives exactly the saved windows in every column it makes, for all four sets.
- Averages and the type of every window equal analysis 6. So do the shares that keep their type.
- No test players, none of the 60 plays to mark.
- Nothing saved before has changed, v1.0 included, and all tests pass (checked apart from the {len(ck)}, see `LOG.md`).

Code: `p1/v3final.py` (the function), `v3final_save.py`, `v3final_check.py`, `v3final_report.py`.
""")


if __name__ == "__main__":
    main()
