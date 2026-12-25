"""v3.0 features, step 1: the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.feat3_trust_report     -> out/reports/v3/features/step1/report.md"""
import pandas as pd

from .check1_setup_report import md, n
from .common import load_config, out_dir
from .feat3_setup import COL
from .feat3_trust import FEW, SPEEDS, YEARS

BACK = "back to back"


def main():
    od = out_dir(load_config(), "reports", "v3", "features", "step1"); A, B, O, K = (pd.read_csv(od / f"{f}.csv") for f in ("features", "blanks", "noise", "checks")); assert not K.wrong.any(); A["what"] = A.what.fillna(""); a = A[A.kind == BACK]; s = A[A.kind != BACK].set_index("feature"); o = O[O.kind == BACK].set_index(["feature", "version", "group"]); b = B[B.kind == BACK].set_index(["feature", "group"]).blank; at = a.set_index("feature")
    p = lambda v: "" if pd.isna(v) else f"{v:.0f}%"; r2 = lambda v: "" if pd.isna(v) else f"{v:.2f}"; r3 = lambda v: f"{v:.4f}"; f = lambda k: at.loc[COL[k]]
    main_ = md(pd.DataFrame([{"Feature": r.feature, "Stands out": r.what, "Blank": p(r.blank), "Wild": f"{r.wild:.1f}x", "Most common value": p(r.most_common), "Values for 90%": n(r.values_90), "Order kept, 0.5x": r2(r.order_05), "Lowest of the 3 groups": r2(r.order_05_lowest), "Under 2 yd/s": r2(r.order_05_slow), "1x": r2(r.order_1), "Grid (games)": r2(r.order_grid), "Size, 0.5x": r2(o.at[(r.feature, "0.5x", "both"), "size"])} for r in a.itertuples()]))
    noisy = [r.feature for r in a.itertuples() if r.what]; groups = md(pd.DataFrame([{"Feature": c, **{g[0].upper() + g[1:]: r2(o.at[(c, "0.5x", g), "order"]) for g in (*YEARS, *SPEEDS)}} for c in noisy])); size = md(pd.DataFrame([{"Feature": c, **{g[0].upper() + g[1:]: r2(o.at[(c, "0.5x", g), "size"]) for g in (*YEARS, *SPEEDS)}, "1x": r2(o.at[(c, "1x", "both"), "size"]), "Grid (games)": r2(o.at[(c, "grid", "games"), "size"])} for c in noisy if c not in FEW]))
    holes = md(pd.DataFrame([{"Feature": r.feature, **{g[0].upper() + g[1:]: p(b[r.feature, g]) for g in ("games", "combine", *SPEEDS)}} for r in a.sort_values("blank", ascending=False).itertuples() if r.blank > 0])); pos = md(pd.DataFrame([{"Feature": r.feature, **{f"{d.capitalize()}: {q}": p(b[r.feature, f"{d} {q}"]) for d in ("games", "combine") for q in ("WR", "TE", "DB", "EDGE", "DL", "OL")}} for r in a.sort_values("blank", ascending=False).itertuples() if r.blank >= 5]))
    few = md(pd.DataFrame([{"Feature": c, "0.5x": p(o.at[(c, "0.5x", "both"), "another_value"]), "1x": p(o.at[(c, "1x", "both"), "another_value"]), "Grid (games)": p(o.at[(c, "grid", "games"), "another_value"])} for c in at.index if c in FEW])); m = lambda k, v, g, w="middle_clean": o.at[(COL[k], v, g), w]
    grid = md(pd.DataFrame([{"Feature": COL[k], "Games": fm(m(k, "grid", "games")), "Games on the grid": fm(m(k, "grid", "games", "middle_version")), "Combine 2023-24": fm(m(k, "0.5x", YEARS[1])), "Combine 2025": fm(m(k, "0.5x", YEARS[2])), "Order kept on the grid": r2(f(k).order_grid)} for k, fm in (("66", r3), ("18", r2))])); other = [(c, at.what[c], s.what[c]) for c in at.index if at.what[c] != s.what[c]]
    (od / "report.md").write_text(f"""# v3.0 features, step 1: is anything broken, flat or noisy?

## Plain answer

- **Nothing is broken.** No feature has wild values: the largest jump from the 99% to the 99.9% value is {a.wild.max():.1f} times ({a.loc[a.wild.idxmax(), 'feature']}), and the line was 5.
- **{(a.what != '').sum()} of the 47 columns stand out, {len(a) - (a.what != '').sum()} don't.** Those that don't are nearly all the speeds, distances, speed changes, accelerations, and the plain amounts of turning.
- **Ten features change order a lot under light noise (0.5x, under 0.90 for both sides together):** 25, 26, 66, 32, 16, 18, 43, 42, 24 and 17. What most of them have in common: they describe *when* or *how* something happens inside 0.4 s, not how much.
- **66 wobble and 18 jerk partly measure the tracking, not the player.** Putting games on the combine's grid makes them look like the 2023-24 combine (table below).
- **16, 25 and 26 also hardly vary:** 80, 98 and 91% of windows have the same value.
- Nothing was dropped. **You say which features go on.**

## All features, worst first

{main_}

**Reading it**
- **Order kept** = rank correlation between the clean and the changed play. 1 = noise doesn't change which window has more, 0 = it's random.
- **Size** = the middle change from noise ÷ the feature's normal spread. It can be 0 when more than half of the windows don't change at all, so read it with the order.
- **Values for 90%** = how many values (8, 25, 42, 43, 44) or how many hundredths of the 1 to 99% range hold 90% of windows. 90 = evenly spread.
- **What stands out** (lines set before the run, not pass marks): blank = 20% or more. Flat = one value in 50% or more, or 5 or fewer values for 90%. Noisy = order kept under 0.90 at 0.5x in games, combine 2023-24 or combine 2025. Slow = the same under 2 yd/s. Grid = the same for games on the 1/30 yd grid. Wild = over 5x, which none is.

## The position grid: 66 and 18

Middle value of all windows. The 2023-24 combine was recorded on a 1/30 yd grid. Games and 2025 were not.

{grid}

- On the grid, game windows get the same wobble as the 2023-24 combine. So 66 says a lot about **which system recorded the play**, and that makes it risky when games and combine are used together.
- Jerk does the same, less strongly.
- 66 always goes up with added noise, because wobble is what it measures. So "noisy" means something different for it than for the others.

## Where the noise hurts

Only the features that stand out. Order kept at 0.5x:

{groups}

Size at 0.5x (1x and grid beside it):

{size}

- Blank cell = too few windows or only one value.
- **Turning features get shaky when he is slow:** 27 and 29 go from about 0.92 to 0.86, 22 from 0.95 to 0.89.
- **Speed features go the other way.** 16, 17, 18 and 42 are worst over 6 yd/s, where speed changes less.

**How often noise gives another value,** features with only a few values:

{few}

- 44 when he's slowest is steady, 42 and 43 are not. The slowest frame is nearly always the first or the last one, so 44 mostly says if he sped up or slowed down.

## Blanks

{holes}

By position (features blank in 5% or more):

{pos}

- **Blanks aren't random.** 26, 32, 39 and 43 are blank most when he runs fast and straight (59 to 68% over 6 yd/s), and more for WR, TE and DB in the combine. Dropping blank windows in the next steps means looking at slower, more bent movement.
- With 0.5x noise, a blank appears or disappears in {o.at[(COL['32'], '0.5x', 'both'), 'blank_changes']:.0f}% of windows for 32, {o.at[(COL['43'], '0.5x', 'both'), 'blank_changes']:.0f}% for 43, {o.at[(COL['26'], '0.5x', 'both'), 'blank_changes']:.0f}% for 26, 39 and 44.

## Sliding windows

The order of the features stays the same (rank correlation {a.set_index('feature').order_05.corr(s.order_05.reindex(at.index), 'spearman'):.3f}). No feature's order kept moves by more than {(at.order_05 - s.order_05.reindex(at.index)).abs().max():.2f}. The marks change for {len(other)}, both close to a line: {'; '.join(f'{c}: {x or "none"} → {y or "none"}' for c, x, y in other)}.

## What this step can't tell

- **The "clean" plays have tracking noise too.** This measures what extra noise does, so the real reliability is somewhat different.
- The noise model comes from still players in games. For fast running 1x is probably too much, so 0.5x is the main one.
- A steady feature isn't automatically useful, and a noisy one can still say something. That's for steps 3 and 4.
- **Blank and flat depend on lines we set.** 42 is mostly blank because most windows have no real braking.
- 59, 60, 58 and 40 are steady partly because they carry the whole play or his body weight.

## Choices that weren't in the request

1. The lines for "stands out", listed above.
2. Size uses the standard deviation over games and combine together, the same ruler in every group.
3. "Same value" = equal to 1 in 100,000 of the spread.
4. Order kept uses only windows where both versions have a value.
5. Windows are compared if they weren't still in the clean play. Positions count equally in each year group.
6. For the grid, each play gets a random offset, as in layer 4's check.

## Checks

{md(pd.DataFrame({"Check": K.check, "Wrong": K.wrong.map(n), "Of": K.of.map(n)}))}

All numbers, also for sliding: `features.csv`, `noise.csv`, `blanks.csv`. The noisy features (back to back) are in `noisy_back.parquet` for step 3.
""")
    print("report written")


if __name__ == "__main__":
    main()
