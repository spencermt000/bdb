"""Drawings and report of p1.pieces_run, from its saved numbers.

    .venv/bin/python -m p1.pieces_plots [report]       report = only the text
"""
import json
import sys
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, POS, md, plt, save
from .turncut_run import SIXN
from .turning_run import even

GREEN = "#2a7f62"; COL = (BLUE, ORANGE, GREEN, "#8a4fbf"); RED = "#b3261e"


def play(a):
    od, i, g = a; J = json.loads((od / "drawn.json").read_text()); W = J["plays"][str(i)]; D = pd.read_parquet(od.parent / "cutting/drawn.parquet", filters=[("play", "==", i)]).drop_duplicates("frame").sort_values("frame"); f = D.frame.to_numpy(); h = W["hold"]; r = D.turned.to_numpy(float) - D.turned.iloc[h]; r[:h] = 0; x, y = D.x.to_numpy(), D.y.to_numpy()
    fig, ax = plt.subplots(3, 2, figsize=(16, 15), layout="constrained", gridspec_kw={"width_ratios": (1.5, 1)})
    for (q, p), c, name, (k, v, s) in zip(ax, J["costs"], ("low", "picked", "high"), W["lines"]):
        q.plot(f, r, color=INK2, lw=3.5, alpha=.45); p.plot(x[:h + 1], y[:h + 1], color=INK2, lw=1, ls=":"); lo, hi = min(r.min(), min(v)), max(r.max(), max(v)); pad = max(hi - lo, 40) * .16; q.set_ylim((lo + hi) / 2 - max(hi - lo, 40) / 2 - pad, (lo + hi) / 2 + max(hi - lo, 40) / 2 + pad); few = len(s) <= 16
        for j in range(len(s)):
            col = COL[j % 4]; a_, b_ = k[j], k[j + 1]; q.plot([a_, b_], v[j:j + 2], color=col, lw=2.2, marker="o", ms=4); q.axvspan(a_, b_, color=col, alpha=.07, lw=0); p.plot(x[a_:b_ + 1], y[a_:b_ + 1], color=col, lw=2.6, marker="o", ms=3.4, solid_capstyle="round"); t = f"{abs(s[j]):.0f}"; m = (a_ + b_) // 2
            q.annotate(t, ((a_ + b_) / 2, (v[j] + v[j + 1]) / 2), textcoords="offset points", xytext=(0, 9 if j % 2 else -17), ha="center", fontsize=10 if few else 8, color=col, fontweight="bold")
            if few or b_ - a_ >= 8: p.annotate(t, (x[m], y[m]), textcoords="offset points", xytext=(7, 5 if j % 2 else -11), fontsize=9.5, color=col, fontweight="bold")
        if h: q.axvspan(-.5, h - .5, facecolor="none", edgecolor=INK2, hatch="///", lw=0, alpha=.35)
        p.plot(x[0], y[0], "s", ms=11, mfc="none", mec=INK, mew=1.5); p.set_aspect("equal", "datalim"); q.set_ylabel("running total, °"); q.set_title(f"{name} cost ({c:g}): {len(s)} pieces", loc="left"); p.set(xlabel="yards", ylabel="yards"); q.set_xlabel("frames since the snap (0.1 s each)")
    fig.suptitle(f"{g}, play {i}{' (LB: only 2 players)' if g == 'LB' else ''}. A color = a piece (colors repeat). Numbers = slope in deg/s. Gray = the running total itself. Square = snap." + (" Striped = held at the snap." if h else "")); save(fig, od / f"plays/{g}_{i}.png", 62)


def cost(od):
    C = pd.read_csv(od / "cost.csv"); C = C[C.half == "scoring"]; X = pd.read_csv(od / "made_turn_pieces.csv"); X = X[X.by.isin(["all"]) | (X.by == "shape")]; Q = pd.read_csv(od / "cost_real.csv"); Q = Q[Q.position == SIXN]; pk = C[C.picked].cost.iloc[0]; fig, ax = plt.subplots(2, 3, figsize=(17, 9), layout="constrained"); ax = ax.ravel()
    for n, col in (("0.5x", BLUE), ("1x", ORANGE), ("both", INK)):
        z = C[C.noise == n]; [ax[k].plot(z.cost, z[c], color=col, marker="o", ms=4, label={"both": "both together"}.get(n, n + " noise")) for k, c in enumerate(("score", "found, %", "invented per play"))]
    ax[0].set(ylim=(0, 100), title="Made-up plays: score"); ax[1].set(ylim=(0, 100), title="Real cuts found, %"); ax[2].set(ylim=(0, None), title="Cuts invented per play (4.3 real ones)"); [a.legend(frameon=False) for a in ax[:3]]
    for n, col in zip(("even", "humped", "bend then snap"), COL): z = X[X.group == n]; ax[3].plot(z.cost, z["2 or more, %"], color=col, marker="o", ms=4, label=n)
    ax[3].set(ylim=(0, 100), title="One made-up turn becomes 2 or more pieces, %"); ax[3].legend(frameon=False)
    for w, col in (("games", BLUE), ("combine", ORANGE)): z = Q[Q.data == w]; ax[4].plot(z.cost, z["pieces per play"], color=col, marker="o", ms=4, label=w); [ax[5].plot(z.cost, z[c], color=col, ls=l, marker="o", ms=4, label=f"{w}, {n}") for c, l, n in (("cuts back within 0.2 s, 0.5x, %", "-", "0.5x noise"), ("1x, %", "--", "1x noise"))]
    ax[4].set(ylim=(0, None), title="Real plays: pieces per play or rep"); ax[5].set(ylim=(50, 100), title="Real plays: cuts back within 0.2 s after noise, %"); [a.legend(frameon=False) for a in ax[4:]]
    for a in ax: a.set_xscale("log"); a.set_xticks([10, 30, 100, 300, 1000, 3000], ["10", "30", "100", "300", "1000", "3000"]); a.minorticks_off(); a.axvline(pk, color=RED, lw=1); a.set_xlabel("cost per cut")
    fig.suptitle(f"What the cost changes. Vertical line = picked ({pk:g})."); save(fig, od / "1_cost.png", 75)


def clouds(od):
    U = pd.read_parquet(od / "pieces.parquet", columns=["data", "position", "start", "slope", "frames", "amount"]).query("position != 'LB'"); fig, ax = plt.subplots(3, 4, figsize=(20, 14), layout="constrained"); xb = np.logspace(0, np.log10(3000), 46); fb = np.r_[np.arange(.5, 12), np.arange(13.5, 30, 2), 34.5, 39.5, 49.5, 69.5, 99.5]; ab = np.logspace(0, np.log10(300), 40)
    for j, (w, st) in enumerate((w, st) for w in ("games", "combine") for st in ("all pieces", "without start pieces")):
        z = U[(U.data == w) & (~U.start | (st == "all pieces"))]; q = even(z.position.to_numpy().astype(str)); q = q / q.sum() * 100; s = z.slope.clip(1, 2999)
        for i, (v, b, t) in enumerate(((z.frames / 10, fb / 10, "length, s"), (z.amount.clip(1, 299), ab, "amount turned, °"))):
            H = np.histogram2d(s, v, bins=(xb, b), weights=q)[0] / np.log(b[1:] / b[:-1])[None]; H[H == 0] = np.nan; ax[i, j].pcolormesh(xb, b, H.T, cmap="Blues", vmin=0, vmax=np.nanquantile(H, .995)); ax[i, j].set(xscale="log", yscale="log", ylabel=t, xlabel="slope, deg/s"); ax[i, j].grid(False)
            ax[i, j].set_yticks([.1, .3, 1, 3, 10] if i == 0 else [1, 10, 100], ["0.1", "0.3", "1", "3", "10"] if i == 0 else ["1 or less", "10", "100"]); ax[i, j].set_xticks([1, 10, 100, 1000], ["1 or less", "10", "100", "1000"])
        ax[0, j].set_title(f"{w}, {st} ({len(z):,})", loc="left"); a = ax[2, j]; a.hist(s, bins=xb, weights=q, color=BLUE); a.set(xscale="log", xlabel="slope, deg/s", ylabel="% of pieces"); a.set_xticks([1, 10, 100, 1000], ["1 or less", "10", "100", "1000"]); a.yaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
    fig.suptitle("Slope against length, slope against amount turned, and slope alone. Darker = more pieces. Positions count equally, LB out. Log scales. Slope x length is about the amount turned, so the shapes are tied together."); save(fig, od / "2_slope_length_amount.png", 70)


def slow(od):
    """How slow he was during the pieces. Only to describe them."""
    v1 = od.parents[1] / "v1/part1"; U = pd.read_parquet(od / "pieces.parquet"); U = U[U.position != "LB"]; O = []; U["slope, deg/s"] = pd.cut(U.slope, [0, 10, 30, 90, 300, 1e9], include_lowest=True, labels=["0 to 10", "10 to 30", "30 to 90", "90 to 300", "over 300"])
    for w, key in (("games", "play"), ("combine", "rep_id")):
        C = pd.read_parquet(v1 / f"curves_{w}.parquet", columns=[key, "speed"]); k = C[key].to_numpy(); s = C.speed.to_numpy(); off = pd.Series(np.arange(len(k))).groupby(k).min(); z = U[U.data == w].copy(); a = off.reindex(z.id).to_numpy(); z["low"] = [s[o + p:o + q + 1].min() for o, p, q in zip(a.astype(int), z.first_frame, z.last_frame)]
        for g, x in z.groupby("slope, deg/s", observed=True):
            q = even(x.position.to_numpy().astype(str)); pc = lambda v: 100 * np.average(v, weights=q); O.append({"data": w, "slope, deg/s": g, "pieces": len(x), "share of pieces, %": 100 * len(x) / len(z), "with a frame under 0.5 yd/s, %": pc(x.low < .5), "under 1 yd/s, %": pc(x.low < 1), "length, s: middle": x.frames.median() / 10, "turned, °: middle": x.amount.median(), "variance, °²: middle": x.variance.median(), "goes the other way with 0.5x noise, %": pc(x["n_slope_0.5x"] < 0)})
    pd.DataFrame(O).to_csv(od / "slope_and_low_speed.csv", index=False, float_format="%.4f"); return U


SUMMARY = """# Angle layer: every fitted line is its own piece

A test only. No types, nothing is locked, no settled data changed. 6,000 made-up plays (the same as last time), 17,256 game plays and 5,344 combine reps, development players only. The 60 plays to mark are out of everything. Positions count equally, LB apart (2 players in games). The picked cost is 200.

## Plain answer

**Do the pieces hold up? Mostly yes. The cuts come back well after added noise. The slopes hold for gentle and medium pieces, but not for the fastest ones, which are mostly very slow players.**

**Do they hold anything path and speed don't? More than the type numbers say, yes. Clearly new, not shown.** Most of what a piece is can't be told from its path type and speed type. But part of that is only because pieces and segments start and end in different places. Where a piece nearly matches a path segment, the path type already gives most of how much he turned.

**Do they hold up?**
- **Cuts in real plays:** 92% come back within 0.2 s after 0.5x noise and 86% after 1x. Random places would give about 32 to 34%. OL: 89 and 81%. Combine: 92 and 87%.
- **Slopes in real plays:** the typical change after noise is 3 deg/s at 0.5x and 6 at 1x, on a typical slope of 31. That is 11 and 21% of the slope. Over 300 deg/s it is 16 and 30%.
- **Made-up plays:** 68% of real cuts are found within 0.2 s. A play has 4.3 real cuts and gets 1.2 invented ones, half of them inside turns. Cuts of 15° turns are found 23% of the time, and of 90° or more 83 to 90%.
- **Turns come out too gentle:** typically by 25%, and by 51% for turns of 0.2 s, because the smoothing spreads them out. Slopes of holds are off by 3 deg/s.
- **One turn becomes 2 or more pieces 18% of the time.** Even turns 3%, turns that speed up and slow down 13%, and slow bends that end in a snap 69% (those really have two parts). For the ones that speed up and slow down, the largest extra piece is typically 19°, and the extra pieces hold 18% of the turning.
- **The cost matters little for the score, but a lot for how many pieces there are.** Costs of 100 to 300 score 69 to 70. They find 76 to 64% of cuts, invent 1.9 to 0.9 per play, and give 5.3 to 4.2 pieces per game play.

**What are the pieces like?**
- **Per game play:** 4.6 pieces, or 3.1 without "start". The typical piece is 1.0 s long, turns 31° and has a slope of 31 deg/s. OL: 5.0 pieces, 0.9 s, 35° and 37 deg/s. Combine: 5.8 pieces, or 4.1 without "start".
- **Slope is one smooth spread, in games and in the combine.** There are no natural flat, gentle and steep groups. The splitting test found no gap in any of 6 tries. In games, that also holds for slope with length and slope with amount turned.
- **One exception, in the combine without "start" pieces:** slope with length, and slope with amount turned, do show a gap in all 6 tries. It splits short, fast pieces (typically 0.2 s at 375 deg/s) from longer, gentler ones (1.1 s at 24 deg/s). It is weaker in 2025 alone (0 and 3 of 6 tries), so I wouldn't lean on it.
- **Forties:** 2.1 pieces per rep, typically 7 deg/s. Without "start" pieces only 0.2 per rep are left, typically 0.3 deg/s, and 83% of reps have none. The straight run is usually part of a long piece that began in the first second.

**What path and speed don't explain** (players not used; 100% = the types tell nothing)

| Left unexplained, games | Path type | Speed type | Both | Only noise |
|:--|--:|--:|--:|--:|
| Slope | 91% | 84% | 77% | 19% |
| Amount turned | 92% | 92% | 82% | 17% |
| Length | 89% | 81% | 76% | 20% |
| Variance | 94% | 86% | 85% | 59% |

- **Combine:** 72, 76, 68 and 81% are left with both. Shuffled types leave about 100 to 104%, so both types do say something.
- **Only noise** = what is left when a piece is guessed from its own copy with 0.5x noise. Variance is mostly noise.
- **Pieces that nearly match a path segment** (14% of pieces in games, 16% in the combine): the path type leaves only 25 and 20% of the amount turned, close to the noise (14 and 10%). It leaves 40 and 22% of the slope, and 94 and 78% of the length.
- **Angle cuts land near speed cuts more than near path cuts.** In games, 32% are within 0.2 s of a speed cut (22% by chance) and 16% of a path cut (11%). 57% are near neither. In the combine: 38% (26%) and 16% (15%). Combine OL: 56% near a speed cut, against 33% by chance.

## What is shaky

- **"Unexplained" is not the same as "new".** The angle comes from the same positions as path and speed. A whole path with its speed gives the angle exactly. The types are a rough summary, and a piece is often only a part of a segment.
- **The fastest pieces are mostly slow players.** Of pieces over 300 deg/s, 82% in games and 79% in the combine touch a frame under 0.5 yd/s. They are 7 and 12% of all pieces. Some are likely wobble, or the direction flipping when he stops.
- **The method limits how much one piece can turn.** A smooth turn doesn't fit one line, so big ones are split. For pieces of 0.4 s or more at 90 to 300 deg/s, the typical amount turned is 76, 91 and 103° at a cost of 50, 200 and 800. The edge at about 100° in the drawing is partly the cost, not only the players.
- **Slope, length and amount turned are tied together.** Slope x length is about the amount turned, so patterns between them are partly arithmetic.
- **A smooth spread can hide groups that overlap.** With half of the middle fifth of slopes taken out, the test noticed in all 6 tries in games, but only in 2 of 6 in the combine without "start" pieces.
- **"Start" holds every first piece,** even one that lasts the whole play. Start pieces are 31% of all pieces in games. Leaving them out leaves some plays with nothing.
- **Flat pieces have no steady side.** Under 10 deg/s, 15 and 22% turn the other way after 0.5x and 1x noise.
- **Pairs of types are thin.** 59% of pairs in games have under 5 pieces, and they hold 7% of the pieces. For players not used, 10% of pieces in games and 16% in the combine fell back to a simpler label. Adding path and speed up instead of pairing them gives nearly the same answer.
- **The path and speed types were made from all players,** so they have a small edge here.
- **The cost was picked on made-up plays,** where every size and length is equally common. The best cost is 100 at 0.5x noise and 300 at 1x. If cuts inside turns are forgiven it is 100.
"""

CHOICES = """**Picking the cost**
- Real cuts are the start and end of each made-up turn, and the corner inside a bend that ends in a snap. Places where the true slope doesn't change are left out. Every other cut counts as invented.
- Found = one to one, closest first, within 2 frames.
- 12 costs from 10 to 3,000. Picked by 2 x found / (real + given), both noise levels together, on the picking half.
- A turn "becomes 2 or more pieces" when at least 2 pieces have over half of themselves inside it. Extra pieces = all but the one that turns the most.
- Slope error compares the piece that covers most of a real turn or hold with its average true slope.
- Low and high in the drawings are the costs nearest a tenth and ten times the picked one (20 and 2,000).

**Pieces**
- First movement = the first frame after the snap hold. A "start" piece begins at most 10 frames later.
- Amount turned = the running total at the end minus the start. The line's own amount is saved too (`amount_line`).
- Variance = the average squared miss of the running total from the line, in degrees squared.
- 3 game plays have only one frame after the snap hold, so they have no pieces.
- Slope and amount are without side. The side is saved in its own column.
- The combine has no "own way", so its angle is measured from his first direction.
- Pieces that end because the play ended are kept and marked `last` (22% in games, 18% in the combine).

**Real plays**
- Noise uses the settled random draws. A piece's new slope is that of the noisy piece covering most of it. Beside it: the noisy lines read at the piece's own start and end.
- Chance for cuts = the same number of cuts at random places in the same play.
- Natural groups: the project's splitting test, 3 splits of the players, both ways. I also took out part of the middle slopes to see if the test would notice.

**Path and speed**
- The last path and speed segments are used too, or the ends of plays would have no type. LB is out.
- Unexplained = the squared miss of predictions for players not used (5 groups of players), as a share of the variation. The main result is on a ratio scale (log of slope + 15 deg/s, amount + 15°, length, and typical miss + 1°), because a few values are huge. Plain units are beside it.
- Too small = under 5 pieces from the other players. Then the path type is used, and last the average of all.
- Shuffled types are dealt out at random inside each position, 20 times.
- "Nearly match" = piece and segment share at least 70% of their joint length.
- Chance for path and speed cuts = random places in the same play. Beside it: the cuts of another play at that position.

**Added after the first full run:** the splitting test without forties, the pieces that nearly match a segment, how slow he was in each slope group, the splitting test by year group, and the amount turned at other costs. No setting changed.
"""


def report(od):
    t = lambda n: pd.read_csv(od / f"{n}.csv"); m = lambda d, f=".1f": md(d, f); pk = lambda d: d[d.picked].drop(columns=["picked", "cost"]); D = json.loads((od.parent / "cutting/drawn_plays.json").read_text()); C, P_, NC_, NS, E, NE, X = (t(n) for n in ("cost", "pieces_by_position", "noise_cuts", "noise_slopes", "explained", "near_cuts", "made_turn_pieces")); main = [SIXN, "OL"]; P_ = P_.drop(columns="number of pieces"); col = {"left when guessed from its own 0.5x noise copy, %": "left from its 0.5x noise copy, %", "from its 1x copy, %": "from its 1x copy, %"}
    pos = lambda w: "\n".join(f"\n**{w}, {st}**\n\n" + m(P_[(P_.data == w) & (P_.pieces == st) & P_.position.isin(sel)].drop(columns=["data", "pieces"])) for st in ("all pieces", "without start pieces") for sel in (main, [p for p in POS if p != "OL"]))
    ex = lambda k, sc: E[E.pieces.isin(k) & (E.scale == sc)].drop(columns=["scale", "labels", "number of pieces"]).rename(columns=col); near = [k for k in E.pieces.unique() if "nearly" in k]; both = E.pieces.isin(["all pieces", "without start pieces"])
    T_ = [SUMMARY, "## Choices that weren't in the request\n", CHOICES, "\n## 1. The cost\n\n![](1_cost.png)\n\n**Scoring half, both noise levels**\n", m(C[(C.half == "scoring") & (C.noise == "both")].drop(columns=["half", "noise"]), ".2f"), "\nPicking half and single noise levels: `cost.csv`.\n\n**How steady is the pick?** The same picking half, players drawn again 1,000 times.\n", m(t("cost_draws"), ".0f"), "\n**On real plays**\n", m(t("cost_real")),
          "\n**Real cuts found, picked cost**\n", m(pk(t("made_cuts")), ".2f"), "\n**Error in slope, picked cost** (deg/s; minus = too gentle)\n", m(pk(t("made_slopes"))), "\n**The piece's slope against the true slope over exactly the same frames**\n", m(t("made_same_frames")), "\n**How many pieces does one made-up turn become? Picked cost**\n\n\"0 pieces\" = the turn sits inside pieces that are mostly something else. That is common for very short turns, because the smoothing makes them longer.\n", m(pk(X), ".2f"), "\n**The same for every cost**\n", m(X[X.by == "all"].drop(columns=["by", "group", "picked"]), ".2f"), "\nEvery cost by size, length and shape: `made_cuts.csv`, `made_slopes.csv`, `made_turn_pieces.csv`.\n",
          "\n## 2. Real plays\n\nEach value: 5%, middle and 95%.\n", pos("games"), pos("combine"), "\nHow many plays have 1, 2, 3 ... pieces: `pieces_per_play.csv`.\n\n### Natural groups?\n\n![](2_slope_length_amount.png)\n\nThe first bar gathers everything at 1 deg/s or less. The stripes at the fast end are pieces of 0.1, 0.2 and 0.3 s.\n", m(t("groups"), ".4f"), "\n**Slope and low speed**\n", m(t("slope_and_low_speed")),
          "\n### Added noise\n\n**Cuts**\n", m(NC_[NC_.position.isin(main)]), "\n**Slopes**\n", m(NS[NS.position.isin(main)]), "\nEvery position: `noise_cuts.csv`, `noise_slopes.csv`.\n\n### Forties\n", m(t("forties"), ".2f"),
          "\n## 3. Path and speed\n\n**Which types cover the pieces**\n", m(t("labels")), "\n**Left unexplained, ratio scale**\n", m(ex(["all pieces", "without start pieces"], "ratio")), "\n**Only pieces that nearly match a segment, ratio scale**\n", m(E[E.pieces.isin(near)].groupby(["data", "pieces"], sort=False)["number of pieces"].first().reset_index()), "", m(ex(near, "ratio")), "\n**Left unexplained, plain units**\n", m(ex(["all pieces"], "plain")), "\nThe rest: `explained.csv`.\n\n**Angle cuts near path and speed cuts**\n", m(NE[NE.position.isin(main)]), "\nEvery position: `near_cuts.csv`.\n",
          "\n## 4. Drawings\n\nThe same plays as last time, at a cost of 20, 200 and 2,000.\n\n**Named plays:** " + ", ".join(f"[{p} {i}](plays/{p}_{i}.png)" for p, i in zip(("OL", "WR", "WR"), D["named"])) + "\n", "\n".join(f"- {p}: " + ", ".join(f"[{i}](plays/{p}_{i}.png)" for i in D[p]) for p in POS), "\nEvery piece with its values: `pieces.parquet`. Every cut: `cuts.parquet`."]
    (od / "report.md").write_text("\n".join(T_) + "\n")


def go(a):
    return a[0](a[1])


def main():
    od = out_dir(load_config(), "reports", "angle", "turns", "pieces")
    if "report" not in sys.argv:
        (od / "plays").mkdir(exist_ok=True); D = json.loads((od.parent / "cutting/drawn_plays.json").read_text()); D["named"] = dict(zip(D["named"], ("OL", "WR", "WR"))); J = [(play, (od, i, g)) for g in POS for i in D[g]] + [(play, (od, i, g)) for i, g in D["named"].items()]
        with Pool(9) as pool: pool.map(go, [(cost, od), (clouds, od), (slow, od)] + J, chunksize=1)
    report(od)


if __name__ == "__main__":
    main()
