"""Drawings, a look at why there are so many types, and the report of p1.angle_types_run (from its saved numbers).

    .venv/bin/python -m p1.angle_types_plots [report]       report = only the text
"""
import sys
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import angle_types as A
from .angle_types_run import KINDS, NAMES
from .common import load_config, out_dir
from .fixedlen_an import group_weights
from .speed_explore import BLUE, INK, INK2, ORANGE, md, plt, save

N, SHOWN, EACH = A.N, 20, 15
TAG = ["_".join(f"{x:g}" for x in p) for p in A.PAIRS]
COLOR = dict(zip(KINDS, (BLUE, ORANGE, "#1b7f79")))
PEAK = ([-1, 45, 90, 180, 360, 1e9], ["up to 45", "45 to 90", "90 to 180", "180 to 360", "over 360"])


def draw(a):
    od, k = a; tag = TAG[k]; P = pd.read_parquet(od / "pieces.parquet"); W = np.load(od / "work_curves.npz"); Z = W["Z"].astype(float); ids = np.unique(P.play); turn = dict(zip(ids, W["turn"])); Y = pd.read_csv(od / f"types_{tag}.csv"); C = np.load(od / f"types_{tag}.npz")["average_curves"]; perm = np.random.default_rng(0).permutation(len(P)); u = np.linspace(0, 100, N); pick = []
    for t in range(1, SHOWN + 1):
        i = perm[(P[f"type_{tag}"].to_numpy()[perm] == t) & P.used_to_make_types.to_numpy()[perm]]; i = i[np.sort(np.unique(P.nfl_id.to_numpy()[i], return_index=True)[1])][:EACH]; pick.append(i)
    F = pd.read_parquet(od.parent / "part1/curves_games.parquet", columns=["play", "frame", "x", "y"], filters=[("play", "in", P.play.iloc[np.concatenate(pick)].unique().tolist())]); F = {i: (z.x.to_numpy(), z.y.to_numpy()) for i, z in F.groupby("play")}
    fig, ax = plt.subplots(12, 5, figsize=(20, 35), layout="constrained", height_ratios=(1, 1, 1.25) * 4)
    for t, i in enumerate(pick):
        r, c = 3 * (t // 5), t % 5; avg = np.r_[0, np.cumsum(A.wrap(np.diff(C[t, :N])))] + C[t, 0]; y = Y.iloc[t]
        for j in i:
            q = P.iloc[j]; col = COLOR[q.kind]; s = -1 if q[f"mirrored_{tag}"] else 1; ax[r, c].plot(u, avg + A.wrap(s * Z[j, :N] - avg), color=col, lw=.9, alpha=.6); ax[r + 1, c].plot(u, Z[j, N:], color=col, lw=.9, alpha=.6)
            x, v = (w[q.start_frame:q.end_frame + 1] for w in F[q.play]); g = -1 if turn[q.play] else 1; x, v = g * (x - x[0]), g * s * (v - v[0]); ax[r + 2, c].plot(x, v, color=col, lw=1.1, alpha=.7); ax[r + 2, c].plot(x[-1], v[-1], "x", ms=4, color=col)
        ax[r, c].plot(u, avg, color=INK, lw=2.6); ax[r + 1, c].plot(u, C[t, N:], color=INK, lw=2.6); lo, hi = min(-45, avg.min() - 40), max(45, avg.max() + 40); ax[r, c].set(ylim=(lo, hi), yticks=np.arange(np.ceil(lo / 45) * 45, hi, 45)); ax[r + 1, c].set_ylim(0, max(60, C[t, N:].max() * 1.8)); ax[r + 2, c].plot(0, 0, "s", ms=6, mfc="none", mec=INK); ax[r + 2, c].set_aspect("equal", "datalim")
        ax[r, c].set_title(f"type {t + 1}: {y.share_pct:.1f}% of pieces, {y.frames_middle:.0f} frames\nfinished {y.finished_pct:.0f}%, last {y['last_pct']:.0f}%, no cuts {y['no cuts_pct']:.0f}%", fontsize=10)
        for m, n in enumerate(("angle, °", "rate, deg/s", "path, yd")):
            if c == 0: ax[r + m, c].set_ylabel(n)
    fig.suptitle(f"The {SHOWN} most common of {len(Y):,} types, limits {NAMES[k]} ({Y.share_pct[:SHOWN].sum():.0f}% of pieces). Up to {EACH} random pieces of each, from different players, turned to the same side.\nBlack = the type's average. Blue = finished, orange = last, green = no cuts. Angle 0 = the way his side goes. Along the piece in % of its time. Paths: his own way is to the right, square = start, x = end.", x=.01, ha="left", fontsize=12); save(fig, od / f"types_{tag}.png", 62)


def count(a):
    od, k, what, only, size = a; P = pd.read_parquet(od / "pieces.parquet", columns=["position", "kind", "used_to_make_types"]); m = P.used_to_make_types.to_numpy() & ((P.kind == KINDS[0]).to_numpy() | (what != "finished pieces only")); i = np.flatnonzero(m)
    if size: i = np.sort(np.random.default_rng(0).choice(i, size, False))
    p = [(1, 1), (1, 1e6), (1e6, 1)][("both", "angle", "rate").index(only)]; p = tuple(np.array(A.PAIRS[k]) * p); Z = np.load(od / "work_curves.npz")["Z"].astype(float)[i]; return {"limits": NAMES[k], "made from": what, "pieces": len(i), "has to fit": {"both": "angle and rate", "angle": "angle only", "rate": "rate only"}[only], "types": len(A.Slicer(A.scale(Z, p), group_weights(P.position.to_numpy()[i]), 180 / p[0]).types(1.0))}


def why(od, pool):
    P = pd.read_parquet(od / "pieces.parquet"); Z = np.load(od / "work_curves.npz")["Z"].astype(float); P["peak"] = pd.cut(P.highest_rate, PEAK[0], labels=PEAK[1]).astype(str); m = P.used_to_make_types.to_numpy(); V, S = [], []; d = np.sqrt((np.diff(Z[:, N:], axis=1) ** 2).mean(1))
    for z in PEAK[1]:
        q = P[m & (P.peak == z).to_numpy()]; r = {"highest rate in the piece, deg/s": z, "pieces": len(q), "pieces, %": 100 * len(q) / m.sum(), **{f"{k}, %": 100 * (q.kind == k).mean() for k in KINDS}, "with a later stop, %": 100 * (q.later_still_frames > 0).mean()}
        for t, n in zip(TAG, NAMES): size = P[m].groupby(f"type_{t}").size(); r[f"types they are in, {n}"] = q[f"type_{t}"].nunique(); r[f"in types under 5 pieces, %, {n}"] = 100 * (q[f"type_{t}"].map(size) < 5).mean()
        V.append(r); S.append({"highest rate in the piece, deg/s": z, "rate gap after moving the curve by 1 of 20 points: middle, deg/s": np.median(d[q.index])} | {f"over {b:g} deg/s, %": 100 * (d[q.index] > b).mean() for _, b in A.PAIRS})
    pd.DataFrame(V).to_csv(od / "why_by_highest_rate.csv", index=False, float_format="%.4f"); pd.DataFrame(S).to_csv(od / "why_moved_by_one_point.csv", index=False, float_format="%.4f")
    return pool.map_async(count, [(od, k, "all pieces", o, 0) for k in range(3) for o in ("angle", "rate")] + [(od, k, "finished pieces only", "both", 0) for k in range(3)] + [(od, 2, "random pieces", "both", n) for n in (2000, 4000, 8000, 16000)], chunksize=1)


SUMMARY = """## What it shows

**None of the three pairs of limits gives a small set of types.** With 34,046 pieces, the types hold about 4, 7 and 16 pieces each on average.

| Limits | Types | Hold 90% of pieces | Under 10 players | Pieces in those | Fit, other players' types | Same type after 0.5x noise | Match between halves |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 15° and 20 deg/s | 8,695 | 4,730 | 8,281 | 48% | 69% | 80% | 0.44 |
| 20° and 30 deg/s | 4,983 | 2,290 | 4,587 | 35% | 84% | 84% | 0.53 |
| 30° and 45 deg/s | 2,079 | 736 | 1,647 | 17% | 94% | 89% | 0.64 |

- **Fast turns make most of the types.** At 30° and 45 deg/s, the 28% of pieces that never turn faster than 45 deg/s use 41 types. The 25% that pass 180 deg/s are spread over more than 1,400.
- **Why: a fast turn is a short, high hump in the rate.** Two pieces with the same hump at slightly different moments don't fit each other. Moving a piece's own rate curve by 1 of its 20 points already goes over 45 deg/s in 37% of pieces that peak at 180 to 360, and in 93% of those that pass 360.
- **Standing still is part of it.** 90% of the pieces that pass 360 deg/s have a later standing-still stretch, where direction is mostly wobble.
- **It takes both limits.** At 30° and 45 deg/s, 359 types are enough if only the angle has to fit, and 467 if only the rate does. Together it is 2,079.
- **Using last and no-cut pieces roughly doubles the number.** From finished pieces alone it is 3,483, 2,079 and 1,003.
- **The number doesn't settle.** At the widest limits, 2,000, 4,000, 8,000, 16,000 and all pieces give 339, 521, 842, 1,323 and 2,079 types.
- **The common types do look alike when drawn.** At the widest limits, the 20 most common hold 50% of pieces. They are slow, even turns or nearly straight pieces, sorted mostly by which way he goes. Their average rate looks smooth, but single pieces have humps at different moments.

**Finished, last and no-cut pieces**

| Limits | Pieces | Fit, other players' types | Same type after 0.5x noise | After 1x | Match between halves | Second type within 1.1x |
|:--|:--|--:|--:|--:|--:|--:|
| 15° and 20 deg/s | finished | 78% | 75% | 56% | 0.45 | 18% |
| | last | 64% | 86% | 72% | 0.47 | 13% |
| | no cuts | 53% | 87% | 74% | 0.31 | 13% |
| 20° and 30 deg/s | finished | 88% | 79% | 64% | 0.55 | 18% |
| | last | 81% | 88% | 76% | 0.51 | 17% |
| | no cuts | 78% | 88% | 76% | 0.33 | 19% |
| 30° and 45 deg/s | finished | 95% | 89% | 78% | 0.68 | 19% |
| | last | 93% | 88% | 79% | 0.57 | 20% |
| | no cuts | 93% | 91% | 82% | 0.40 | 26% |

- No-cut plays fit least well and match least between halves. They are the longest pieces (47 frames in the middle, against 19 for finished ones).

**Types made up mostly of last or no-cut pieces**

| Limits | Over half last or no cuts | Same, labels shuffled | Of these, 20 or more pieces | Shuffled | Over 80%, 20 or more pieces | Shuffled |
|:--|--:|--:|--:|--:|--:|--:|
| 15° and 20 deg/s | 5,202 of 8,695 | 3,763 | 73 of 202 | 100 | 21 | 0.2 |
| 20° and 30 deg/s | 3,036 of 4,983 | 2,142 | 102 of 206 | 106 | 42 | 0.1 |
| 30° and 45 deg/s | 1,301 of 2,079 | 908 | 136 of 194 | 100 | 66 | 0.2 |

- 51% of all pieces are last or no-cut, so about half the types would pass 50% by chance. The over-80% columns say more: a real part of the bigger types is nearly all last or no-cut pieces.

**WR routes:** how much more often two pieces of the same type share a route than chance, in points (95% range):

| Limits | Finished, ending by the throw | Last | No cuts |
|:--|--:|--:|--:|
| 15° and 20 deg/s | +7.1 (5.9 to 8.3) | +12.9 (11.3 to 14.6) | +25.2 (23.3 to 27.1) |
| 20° and 30 deg/s | +6.2 (5.3 to 7.2) | +11.0 (9.7 to 12.2) | +23.2 (21.8 to 24.7) |
| 30° and 45 deg/s | +3.8 (3.0 to 4.7) | +8.7 (7.7 to 9.7) | +17.0 (15.7 to 18.4) |

- Every last and no-cut WR piece runs past the throw, so those two columns include movement after the ball is in the air. A no-cut piece is also his whole play. Don't compare them with the first column.

**Overlap: how much is left inside the other layers' types?** Share of the variation left, finished pieces, shuffled types in brackets. 100% = the types say nothing about it.

| Inside | Angle | Rate | Total turning |
|:--|--:|--:|--:|
| 181 path types | 93% (99) | 65% (99) | 67% (99) |
| 156 speed types | 83% (99) | 45% (99) | 64% (99) |

- **The angle is mostly new.** Path and speed types say little about which way he goes.
- **The rate is partly known already,** most of all from the speed types: he turns fast when he is slow. The rate is also the part that makes the types explode.

The reverse, finished pieces at 30° and 45 deg/s:

| Inside the 2,079 angle types | Left (shuffled) |
|:--|--:|
| Path shape at the same size | 16% (91) |
| Length lost to bending | 10% (91) |
| Length in yards | 67% (91) |
| Speed, % of his max | 70% (91) |
| Acceleration | 60% (90) |

- **The angle types already hold most of the path's shape.** Length and speed are mostly still open.

## What's shaky

- **Small types look good by themselves.** A type with one piece always fits its own piece (4,263, 1,792 and 416 types have just one). That is why the fit above uses types made by other players, and why the shuffled numbers in the reverse overlap are far below 100%.
- **The three pairs can't be ranked by one row.** Wider limits make fit and noise look better, narrower ones make routes look better.
- **Halves make fewer types** (4,933, 2,923 and 1,362 on average), so the match between halves is partly about that too.
- **Fast turns at low speed are partly wobble.** Later standing-still stretches are unchanged, as you decided. 19% of pieces have one.
- **Finished pieces ending by the throw are few** for WRs (1,284 of 3,089).
- **Overlap uses each layer's own pieces.** Path, speed and angle cut in different places, so it compares what the types say about a stretch of play, not the same pieces.
- **Path measures leave out pieces under 1 yd** (2,163, 6%).
- **LB has 2 players.** They were given a type afterward: 64, 80 and 93% of their 238 pieces fit.

## Settings marked (P), used as you wrote them

- 20 points per piece, with the angle and the topped-out rate at each.
- One of two pieces mirrored if that is closer. A test checks that mirrored pieces always get the same type.
- The three pairs of limits.
- Splitting while over 5% of a group doesn't fit, positions counted equally.
- Leaving LB out when making the types.
- Not used: "leave out last pieces", which you changed.

## Other small choices I made

- **Average gap = root mean square** over the 20 points, as for the speed types. With a plain average, 82, 93 and 98% of pieces fit other players' types, instead of 69, 84 and 94%. The types themselves were not remade that way.
- **The closest type** is the one with the smallest gap when angle and rate are each divided by their limit and put together. After that, 98, 130 and 183 types have over 5% of their own pieces outside.
- Neighboring pieces share their border frame, as in the speed layer.
- Between two frames the angle goes the way he turned, so it can pass through straight back.
- Halves: 5 random halvings, both directions. Noise: same start and end frames as without noise.
- "Mostly" = over 50%, and over 80% beside it. "Bigger" types there = 20 or more pieces.
- The tables on why there are so many types were added after I saw the numbers. They change nothing."""


def report(od):
    r = lambda n: pd.read_csv(od / f"{n}.csv"); f = lambda n: md(r(n).astype(object).fillna("-"), ".1f"); w = r("why_by_highest_rate")
    X = ["# Angle layer v1.0, part 2: making the types", "", "Way 3 (turning one way) at 11.26 degrees. 17,316 game plays, development players only. Made from finished, last and no-cut pieces, without LB. The combine is not used. Nothing is picked. Settings: LOG.md, 2026-12-23.", "", SUMMARY, "", "## Drawings of the 20 most common types", "", *[f"- [{n}](types_{t}.png)" for n, t in zip(NAMES, TAG)], "",
         "## Files", "", "- `pieces.parquet`: one row per piece, with length in frames and yards, start and end angle, total turning, highest rate before topping out, marked frames, kind, and for each pair of limits the type, gaps, second closest type and gap to it", "- `types_*.csv`: one row per type. `types_*.npz`: the average curves (first 20 numbers = angle with its side, last 20 = rate)", "",
         "## Tables", "", "**Pieces**", "", f("pieces_by_kind"), "", "**Types**", "", f("overview"), "", "**Checks**", "", md(r("checks").astype(object).fillna("-"), ".2f"), "", "**Types made up mostly of one kind of piece**", "", f("mostly_last_or_no_cut"), "", "**WR routes**", "", f("routes"), "", "**Overlap, both ways**", "", f("overlap"), "",
         "**Why so many: by the piece's highest rate**", "", md(w, ".1f"), "", "**Why so many: other counts**", "", f("why_counts"), "", "**Why so many: the same rate curve moved by 1 of 20 points**", "", f("why_moved_by_one_point"), ""]
    (od / "report.md").write_text("\n".join(X))


def main():
    od = out_dir(load_config(), "reports", "angle", "v1", "part2")
    if "report" not in sys.argv:
        with Pool(9) as pool:
            a, b = pool.map_async(draw, [(od, k) for k in range(3)], chunksize=1), why(od, pool); a.get(); pd.DataFrame(b.get()).to_csv(od / "why_counts.csv", index=False)
    report(od)


if __name__ == "__main__":
    main()
