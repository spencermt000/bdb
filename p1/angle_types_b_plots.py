"""Drawings and report of p1.angle_types_b_run, from its saved numbers.

    .venv/bin/python -m p1.angle_types_b_plots [report]       report = only the text
"""
import sys
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import angle_types_b as B
from .angle_types import wrap
from .angle_types_run import KINDS
from .angle_types_b_run import NAME, SETS
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, md, plt, save

N, SHOWN, EACH, SUDDEN = B.N, 20, 15, (180.0, 45.0)
COLOR, PINK, LIGHT = dict(zip(KINDS, (BLUE, ORANGE, "#1b7f79"))), "#c2185b", "#a9a8a2"
TAGS = [f"{v}_{s}" for v in NAME for s in ("finished", "all")]
u = np.linspace(0, 100, N)


def load(od, tag):
    c = [f"type_{tag}", f"mirrored_{tag}"]; P = pd.read_parquet(od / "pieces.parquet", columns=["play", "nfl_id", "position", "kind", "start_frame", "end_frame", "frames", "start_with_side", "turn_with_side", "highest_rate", "fastest_at_pct", "has_later_stop", *c]).rename(columns=dict(zip(c, ("type", "mirrored")))); W = np.load(od.parent / "part2/work_curves.npz"); keep = pd.read_parquet(od.parent / "part2/pieces.parquet", columns=["used_to_make_types"]).used_to_make_types.to_numpy(); return P, W["Z"][keep].astype(float), W["turn"], (P.kind == KINDS[0]).to_numpy() if tag.endswith("finished") else np.ones(len(P), bool)


def paths(od, plays):
    F = pd.read_parquet(od.parent / "part1/curves_games.parquet", columns=["play", "frame", "x", "y"], filters=[("play", "in", sorted({int(i) for i in plays}))]); return {i: (z.x.to_numpy(), z.y.to_numpy()) for i, z in F.groupby("play")}


def others(P, used, t, perm, n, without=None):
    i = perm[(P.type.to_numpy()[perm] == t) & used[perm]]; i = i[P.nfl_id.to_numpy()[i] != without] if without is not None else i; return i[np.sort(np.unique(P.nfl_id.to_numpy()[i], return_index=True)[1])][:n]


def one(ax, P, Z, F, turn, j, side, near, col, **k):
    """One piece in three panels: angle (drawn next to the curve `near`), rate, path."""
    q = P.iloc[j]; z = side * Z[j, :N]; run = np.r_[0, np.cumsum(wrap(np.diff(z)))] + z[0]; run = run + 360 * np.round((near - run).mean() / 360); ax[0].plot(u, run, color=col, **k); ax[1].plot(u, Z[j, N:], color=col, **k)
    x, y = (w[q.start_frame:q.end_frame + 1] for w in F[q.play]); g = -1 if turn[q.play] else 1; x, y = g * (x - x[0]), g * side * (y - y[0]); ax[2].plot(x, y, color=col, **k); ax[2].plot(x[-1], y[-1], "x", ms=4, color=col)


def look(ax, near, top, first):
    lo, hi = min(-45, near.min() - 50), max(45, near.max() + 50); ax[0].set(ylim=(lo, hi), yticks=np.arange(np.ceil(lo / 45) * 45, hi, 45 if hi - lo < 330 else 90)); ax[1].set_ylim(0, top); ax[2].plot(0, 0, "s", ms=6, mfc="none", mec=INK); ax[2].set_aspect("equal", "datalim")
    if first: [a.set_ylabel(n) for a, n in zip(ax, ("angle, °", "rate, deg/s", "path, yd"))]


def common(a):
    od, tag = a; P, Z, tn, used = load(od, tag); v, s = tag.split("_"); Y = pd.read_csv(od / f"types_{tag}.csv"); C = np.load(od / "averages.npz")[tag]; ids = np.unique(pd.read_parquet(od.parent / "part2/pieces.parquet", columns=["play"]).play); turn = dict(zip(ids, tn)); perm = np.random.default_rng(0).permutation(len(P)); pick = [others(P, used, t, perm, EACH) for t in range(1, SHOWN + 1)]; F = paths(od, P.play.iloc[np.concatenate(pick)]); fig, ax = plt.subplots(12, 5, figsize=(20, 35), layout="constrained", height_ratios=(1, 1, 1.25) * 4)
    for t, i in enumerate(pick):
        r, c = 3 * (t // 5), t % 5; b = ax[r:r + 3, c]; y = Y.iloc[t]
        if v[0] == "A": m = P[(P.type == t + 1).to_numpy() & used]; avg = B.rebuild([C[t, 0]], [C[t, 1]], [np.exp(C[t, 2])], [m.fastest_at_pct.median() / 100], [m.frames.median()])[0]; text = f"start {C[t, 0]:.0f}°, turns {C[t, 1]:+.0f}°, highest {'15 or less' if np.exp(C[t, 2]) < 15.5 else f'{np.exp(C[t, 2]):.0f}'} deg/s"
        else: avg = np.r_[0, np.cumsum(wrap(np.diff(C[t])))] + C[t, 0]; text = f"highest rate, middle: {y.highest_rate_middle:.0f} deg/s"
        for j in i: one(b, P, Z, F, turn, j, -1 if P.mirrored.iloc[j] else 1, avg, COLOR[P.kind.iloc[j]], lw=.9, alpha=.6)
        b[0].plot(u, avg, color=INK, lw=2.6); look(b, avg, max(60, np.quantile(Z[i, N:].max(1), .8) * 1.15), c == 0)
        if v[0] == "A" and np.exp(C[t, 2]) >= 15.5: b[1].axhline(np.exp(C[t, 2]), color=INK, lw=1.4, ls="--")
        b[0].set_title(f"type {t + 1}: {y.share_pct:.1f}% of pieces, {y.frames_middle:.0f} frames\n{text}" + (f"\nfinished {y.finished_pct:.0f}%, last {y['last_pct']:.0f}%, no cuts {y['no cuts_pct']:.0f}%" if s == "all" else ""), fontsize=10)
    black = "Black = rebuilt from the type's three average numbers, dashed = its average highest rate." if v[0] == "A" else "Black = the type's average angle."; fig.suptitle(f"The {SHOWN} most common of {len(Y):,} types, {NAME[v]}, made from {SETS[s == 'all']} ({Y.share_pct[:SHOWN].sum():.0f}% of pieces). Up to {EACH} random pieces of each, from different players, turned to the same side.\n{black} Blue = finished, orange = last, green = no cuts. Along the piece in % of its time. Paths: his own way is to the right, square = start, x = end.", x=.01, ha="left", fontsize=12); save(fig, od / f"types_{tag}.png", 60)


def sudden(a):
    od, tag = a; P, Z, tn, used = load(od, tag); v, s = tag.split("_"); Y = pd.read_csv(od / f"types_{tag}.csv"); ids = np.unique(pd.read_parquet(od.parent / "part2/pieces.parquet", columns=["play"]).play); turn = dict(zip(ids, tn)); m = (P.kind == KINDS[0]) & (P.highest_rate >= SUDDEN[0]) & (P.turn_with_side.abs() >= SUDDEN[1]); ten = np.random.default_rng(0).choice(np.flatnonzero(m), 10, False); perm = np.random.default_rng(1).permutation(len(P)); pick = [others(P, used, P.type.iloc[j], perm, EACH, P.nfl_id.iloc[j]) for j in ten]; F = paths(od, P.play.iloc[np.concatenate([ten, *pick])]); fig, ax = plt.subplots(6, 5, figsize=(20, 18.5), layout="constrained", height_ratios=(1, 1, 1.25) * 2)
    for k, (j, i) in enumerate(zip(ten, pick)):
        b, q = ax[3 * (k // 5):3 * (k // 5) + 3, k % 5], P.iloc[j]; me = -1 if q.start_with_side < 0 else 1; z = me * Z[j, :N]; near = np.r_[0, np.cumsum(wrap(np.diff(z)))] + z[0]; n = int(Y.pieces[q.type - 1])
        for o in i: one(b, P, Z, F, turn, o, me * (1 if P.mirrored.iloc[o] == q.mirrored else -1), near, LIGHT, lw=1, alpha=.8)
        one(b, P, Z, F, turn, j, me, near, PINK, lw=2.6); look(b, near, 380, k % 5 == 0); b[0].set_title(f"{q.position}, play {q.play}, frames {q.start_frame} to {q.end_frame}{', later stop' if q.has_later_stop else ''}\ntype {q.type}: {n} piece{'s' if n > 1 else ''}, {int(Y.players[q.type - 1])} player{'s' if Y.players[q.type - 1] > 1 else ''}", fontsize=10)
    fig.suptitle(f"10 random finished pieces with a sudden turn (highest rate {SUDDEN[0]:g} deg/s or more, turned {SUDDEN[1]:g}° or more), next to other pieces of the same type. {NAME[v]}, made from {SETS[s == 'all']}.\nPink = the piece, gray = up to {EACH} others of its type, from different players. The same 10 pieces are used for every set.", x=.01, ha="left", fontsize=12); save(fig, od / f"sudden_{tag}.png", 62)


def growth(od):
    T = pd.read_csv(od / "types_by_number_of_pieces.csv"); D = pd.read_csv(od / "types_by_number_of_pieces_every_draw.csv"); fig, ax = plt.subplots(2, 3, figsize=(17, 9), layout="constrained")
    for a, v in zip(ax.ravel(), NAME):
        for s, col in zip(SETS, (BLUE, ORANGE)):
            t, d = [x[(x.set == v) & (x["made from"] == s)].sort_values("pieces") for x in (T, D)]; a.plot(d.pieces, d.types, ".", color=col, alpha=.5); a.plot(t.pieces, t.types, "-", color=col, lw=2, label=f"all types, {s}"); a.plot(t.pieces, t["of 10 or more players"], "--", color=col, lw=1.6, label="types of 10 or more players"); a.annotate(f"{t.types.iloc[-1]:.0f}", (t.pieces.iloc[-1], t.types.iloc[-1]), xytext=(5, 0), textcoords="offset points", color=INK2)
        a.set_title(NAME[v]); a.set_ylim(0, None); a.set_xlabel("pieces")
    ax[0, 0].legend(frameon=False, fontsize=9); ax[0, 0].set_ylabel("types"); ax[1, 0].set_ylabel("types"); save(fig, od / "types_by_number_of_pieces.png", 80)


def draw_rebuilt(od):
    P, Z, _, _ = load(od, "A1_all"); g = pd.read_parquet(od / "pieces.parquet", columns=["rebuilt_gap"]).rebuilt_gap.to_numpy(); hi = P.highest_rate.to_numpy(); rng = np.random.default_rng(0); rows = [("highest rate up to 90", hi <= 90), ("90 to 180", (hi > 90) & (hi <= 180)), ("over 180", hi > 180)]; fig, ax = plt.subplots(3, 6, figsize=(20, 9.5), layout="constrained", sharex=True)
    for r, (n, m) in enumerate(rows):
        for a, j in zip(ax[r], rng.choice(np.flatnonzero(m), 6, False)):
            q = P.iloc[j]; me = -1 if q.start_with_side < 0 else 1; z = me * Z[j, :N]; run = np.r_[0, np.cumsum(wrap(np.diff(z)))] + z[0]; k = ([me * q.start_with_side], [me * q.turn_with_side]); a.plot(u, run, color=BLUE, lw=2.6, label="real"); a.plot(u, B.rebuild(*k, [np.clip(q.highest_rate, 15, 360)], [q.fastest_at_pct / 100], [q.frames])[0], color=ORANGE, lw=2, label="rebuilt"); a.plot(u, B.even(*k)[0], color=INK2, lw=1, ls=":", label="even turn"); a.set_title(f"{q.position}, play {q.play}, {q.kind}\ngap {g[j]:.0f}°, highest rate {q.highest_rate:.0f}", fontsize=10); mid = (run.min() + run.max()) / 2; w = max(50, np.ptp(run) * .65); a.set_ylim(mid - w, mid + w)
        ax[r, 0].set_ylabel(f"{n} deg/s\nangle, °")
    ax[0, 0].legend(frameon=False, fontsize=9); fig.suptitle("Angle curves rebuilt from three numbers and the saved time, 6 random pieces per row. Along the piece in % of its time."); save(fig, od / "rebuilt_examples.png", 75)


def go(a):
    return a[0](*a[1:])


SUMMARY = """## What it shows

**Both ways give far fewer types than part 2** (79 to 1,229, against 2,079 to 8,695), and most sets have few tiny types.

| Set | Made from | Types | Hold 90% of pieces | Under 10 players (pieces in them) | Fit, other players' types | Same type after 0.5x noise | Match between halves |
|:--|:--|--:|--:|--:|--:|--:|--:|
| A: 20°, 20°, 1.35x | finished | 703 | 363 | 322 (9.2%) | 97% | 54% | 0.45 |
| | all | 927 | 506 | 270 (3.8%) | 99% | 57% | 0.41 |
| A: 30°, 30°, 1.5x | finished | 306 | 147 | 80 (2.2%) | 99% | 61% | 0.54 |
| | all | 354 | 174 | 70 (1.0%) | 99% | 65% | 0.51 |
| A: 40°, 40°, 1.75x | finished | 148 | 69 | 27 (0.7%) | 99% | 68% | 0.64 |
| | all | 169 | 78 | 29 (0.4%) | 99% | 73% | 0.61 |
| B: 20° | finished | 654 | 163 | 487 (10.0%) | 96% | 93% | 0.62 |
| | all | 1,229 | 393 | 823 (9.9%) | 96% | 92% | 0.71 |
| B: 30° | finished | 234 | 56 | 114 (3.1%) | 98% | 95% | 0.77 |
| | all | 357 | 113 | 114 (1.7%) | 98% | 94% | 0.73 |
| B: 40° | finished | 79 | 24 | 10 (0.3%) | 99% | 96% | 0.75 |
| | all | 101 | 38 | 1 (0.02%) | 99% | 96% | 0.74 |

(The numbers in each row are for the pieces the types were made from.)

**What A and B each miss**

- **A mixes early and late turns.** Pieces of one type start, turn and peak alike, but the turn can come anywhere in the piece. The "sudden turn" drawings show it.
- **B mixes fast and slow turns.** The turn comes at the same time, but the highest rate varies a lot. In the middle type of 20 or more pieces, the 90% point is 2.6 to 3.4 times the 10% point (types from finished pieces, or finished pieces in types from all).
- **The rate inside B's types:** 32, 35 and 40% of its variation is left (20, 30 and 40°, finished pieces, shuffled 96 to 99%). 45, 44 and 43% of pieces are within 1.35x of their type's average, and 74, 73 and 70% within 1.75x.

**Does the number of types level off?** No set stops growing, but some slow down a lot. How much the number grows when the pieces about double:

| Set | Finished, 8,000 to 16,000 | All, 16,000 to 34,046 | Types holding 90%, all pieces, 16,000 to 34,046 |
|:--|--:|--:|--:|
| A: 20°, 20°, 1.35x | +22% | +16% | 464 to 506 |
| A: 30°, 30°, 1.5x | +13% | +10% | 170 to 174 |
| A: 40°, 40°, 1.75x | +5% | +5% | 81 to 78 |
| B: 20° | +46% | +41% | 320 to 393 |
| B: 30° | +35% | +26% | 101 to 113 |
| B: 40° | +15% | +16% | 36 to 38 |

**Why A's types change under noise.** It is mostly the highest rate. With only that number noisy (0.5x), 66, 72 and 78% keep their type. With only the start angle noisy it is 87 to 93%, with only the amount turned 84 to 91%.

- It is worst for pieces that never turn fast: those up to 45 deg/s keep their type 48, 58 and 69% of the time. There, small wobble changes a small rate by a big ratio.
- A also spreads its pieces over more types of similar size, so there are more borders to cross.

**How well do A's three numbers describe a piece?** Gap between the real angle curve and the one rebuilt from them, with the turn at its saved time:

| Pieces | Middle gap | 90% are under | Within 30° | Within 30°, even turn instead |
|:--|--:|--:|--:|--:|
| all | 6° | 31° | 89% | 78% |
| finished | 4° | 23° | 93% | 86% |
| last | 6° | 30° | 90% | 74% |
| no cuts | 16° | 46° | 76% | 59% |
| sudden turns | 18° | 51° | 73% | 27% |

- **The saved time matters.** With the turn always in the middle, 74% of all pieces are within 30°, less than an even turn (78%). For sudden turns it is 27%. The time is not one of the three numbers, so A's types don't hold it.
- It fails mostly where a piece has two turns the same way, or a long slow turn beside a fast one.

**Fast turns and later standing-still stretches**

- Under B, pieces over 360 deg/s fit other players' types least: 70, 84 and 91% (finished). Under A it is 95 to 98%, because the timing doesn't count.
- Pieces with a later standing-still stretch fit B's types 83, 91 and 95% of the time, against 99 to 100% without one. For A the difference is 0 to 2 points.

**Finished, last and no-cut pieces**

| Set | Made from | Fit, other players' types: finished / last / no cuts | Same type after 0.5x noise | Match between halves |
|:--|:--|--:|--:|--:|
| A: 20°, 20°, 1.35x | finished | 97 / 94* / 91*% | 54 / 65* / 55*% | 0.45 / 0.39* / 0.36* |
| | all | 99 / 98 / 98% | 52 / 65 / 58% | 0.43 / 0.41 / 0.38 |
| A: 30°, 30°, 1.5x | finished | 99 / 97* / 95*% | 61 / 73* / 65*% | 0.54 / 0.45* / 0.41* |
| | all | 99 / 99 / 98% | 60 / 73 / 65% | 0.54 / 0.49 / 0.43 |
| A: 40°, 40°, 1.75x | finished | 99 / 98* / 96*% | 68 / 79* / 71*% | 0.64 / 0.54* / 0.46* |
| | all | 100 / 99 / 99% | 68 / 79 / 73% | 0.64 / 0.59 / 0.52 |
| B: 20° | finished | 96 / 90* / 87*% | 93 / 93* / 93*% | 0.62 / 0.51* / 0.38* |
| | all | 98 / 96 / 93% | 92 / 92 / 94% | 0.74 / 0.62 / 0.44 |
| B: 30° | finished | 98 / 96* / 95*% | 95 / 94* / 95*% | 0.77 / 0.61* / 0.46* |
| | all | 99 / 98 / 97% | 94 / 94 / 95% | 0.77 / 0.67 / 0.49 |
| B: 40° | finished | 99 / 97* / 97*% | 96 / 95* / 97*% | 0.75 / 0.60* / 0.54* |
| | all | 99 / 99 / 98% | 96 / 95 / 96% | 0.80 / 0.62 / 0.52 |

\\* Not used to make these types; they got one afterward.

- Types made from finished pieces alone still fit 87 to 98% of the last and no-cut pieces.
- **Types over 80% last or no-cut pieces, among those with 20 or more pieces** (sets from all pieces): 62 of 505, 38 of 249 and 17 of 128 for A; 49 of 225, 47 of 180 and 19 of 93 for B. With labels shuffled it is almost none.
- **Over half last or no-cut:** 583, 226 and 110 types for A (shuffled 438, 176, 87), and 886, 287 and 88 for B (shuffled 546, 170, 54).

**WR routes,** finished pieces ending by the throw: same type means same route 3.0 to 5.9 points more often than chance, for every set. The 95% ranges of most sets overlap.

**Overlap with the other layers,** finished pieces, share of the variation left (shuffled about 99%):

| Inside | Start angle | Amount turned | Highest rate |
|:--|--:|--:|--:|
| 181 path types | 94% | 77% | 69% |
| 156 speed types | 85% | 76% | 54% |

- The reverse: path shape is 41 to 47% left inside A's types and 22 to 38% inside B's. Speed is 72 to 81% and 83 to 90% (types from finished pieces, shuffled 95 to 99%).

## What's shaky

- **Rows of A and B can't be ranked against each other by the limits.** 30° means the start and the turn in A, but the average gap over the whole curve in B.
- **Noise and number of types pull against each other.** Fewer, bigger types keep more pieces under noise by themselves. B's types are also less even in size (the largest holds up to 23% of pieces, A's up to 8%), which helps the same way.
- **The match between halves** is 0.4 to 0.8 everywhere. The borders between types still depend on which players are used.
- **13 to 17% of pieces** are almost as close to a second type (within 1.1x), in every set.
- **Fast turns near a stop are partly wobble,** in the highest rate as well as in its time.
- **The rebuilt curve** uses a hump shape I chose, and the piece's length. Another shape would give other gaps.
- **2,000 to 16,000 pieces** are averages of only 3 draws, and single draws differ by up to 14% either way. Finished pieces stop at 16,850, so their last step says little.
- **Last and no-cut WR pieces** run past the throw, so their route numbers can't be compared with the finished ones.

## Settings

- As you wrote them: the three numbers, the ratio with a floor of 15 deg/s, both sets of limits, the 5% rule with positions counted equally, and mirrored pieces getting the same type. Tests check the last one.
- LB and the combine are not in any table or type.

## Small choices I made

- The amount turned is not on a circle: 350° is not the same as -10°.
- B's gap is the root mean square over the 20 points, as in part 2.
- A's closest type: the three gaps, each divided by its limit, squared and added. Rates are averaged as ratios.
- "Sudden turn" = highest rate of 180 deg/s or more, and 45° or more turned. The same 10 finished pieces are drawn for every set.
- The fastest moment uses the rate before topping out.
- Last and no-cut pieces got a type from the finished-only sets afterward.
- Added after I saw the numbers: which of A's three numbers moves under noise. It changes no type."""


def report(od):
    r = lambda n: pd.read_csv(od / f"{n}.csv"); short = lambda t: t.drop(columns=[c for c in ("set", "type") if c in t]).astype(object).where(t.notna(), "-"); f = lambda n, d=".1f": md(short(r(n)), d); pics = lambda k: [f"- **{NAME[v]}:** made from " + ", ".join(f"[{n}]({k}_{v}_{t}.png)" for n, t in (("finished pieces", "finished"), ("all pieces", "all"))) for v in NAME]
    X = ["# Angle layer v1.0, part 2b: simpler types", "", "A = three numbers per piece. B = the angle curve only. The same 34,046 pieces as part 2 (16,850 finished, 11,087 last, 6,109 no cuts), development players only. Nothing is picked and nothing earlier is changed. Settings: LOG.md, 2026-12-23.", "", SUMMARY, "", "## Drawings", "", "**The 20 most common types**", "", *pics("types"), "", "**10 random pieces with a sudden turn, next to their type's other pieces**", "", *pics("sudden"), "", "**Others:** [number of types by number of pieces](types_by_number_of_pieces.png), [curves rebuilt from three numbers](rebuilt_examples.png)", "",
         "## Files", "", "- `pieces.parquet`: one row per piece, with length in frames and yards, `fastest_at_pct` (when the turn is fastest), `speed_at_fastest`, `has_later_stop`, highest rate, and its type, fit and second type in all 12 sets", "- `types_*.csv`: one row per type. `averages.npz`: the types' averages (A: start angle, turn, log of the rate; B: 20 angles)", "", "## Tables", ""]
    for t, n in (("Types", "overview"), ("Checks", "checks"), ("Types by number of pieces", "types_by_number_of_pieces"), ("A: curves rebuilt from three numbers", "rebuilt_from_three_numbers"), ("B: highest rate inside a type", "rate_inside"), ("By the piece's highest rate", "by_highest_rate"), ("With and without a later standing-still stretch", "by_later_stop"), ("Types made up mostly of one kind of piece", "mostly"), ("WR routes", "routes"), ("Left inside the path and speed types", "left_inside_path_and_speed_types"), ("Path and speed left inside the angle types", "left_inside")): X += [f"**{t}**", "", f(n, ".2f" if n in ("checks", "rate_inside", "left_inside_path_and_speed_types") else ".1f"), ""]
    z = r("noise_on_three_numbers"); X += ["**A: which number moves under noise** (0.5x, types from all pieces; the rest is in `noise_on_three_numbers.csv`)", "", md(z[(z["made from"] == SETS[1]) & (z.noise == "0.5x")].drop(columns=["set", "made from", "noise"]), ".1f"), ""]; (od / "report.md").write_text("\n".join(X))


def main():
    od = out_dir(load_config(), "reports", "angle", "v1", "part2b")
    if "report" not in sys.argv:
        with Pool(8) as pool: pool.map(go, [(f, (od, t)) for t in TAGS for f in (common, sudden)] + [(growth, od), (draw_rebuilt, od)], chunksize=1)
    report(od)


if __name__ == "__main__":
    main()
