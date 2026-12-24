"""Drawings and report of p1.angle_path_run, from its saved numbers.

    .venv/bin/python -m p1.angle_path_plots [report]       report = only the text
"""
import json
import sys
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd


from .angle_path_run import KINDS, SETS  # noqa: F401
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, md, plt, save

FILE, N = ("b", "path"), 20


def pairs(a):
    od, s, k = a; J = json.loads((od / "drawn.json").read_text()); ij, why = J["pairs"][f"{s} {k}"], J["why"].get(f"{s} {k}"); S = pd.read_parquet(od / f"stretches_{FILE[s]}.parquet"); W = np.load(od / f"work_{FILE[s]}.npz"); W = {n: W[n].astype(float) for n in W}; plays = sorted({int(S.play[i]) for p in ij for i in p}); F = pd.read_parquet(od.parent / "part1/curves_games.parquet", columns=["play", "frame", "x", "y", "speed", "held", "still"], filters=[("play", "in", plays)]); F = {i: z.sort_values("frame") for i, z in F.groupby("play")}
    T = np.load(od.parent / "part2/work_curves.npz")["turn"]; allp = pd.read_parquet(od.parent / "part1/curves_games.parquet", columns=["play"]).play.unique(); turn = dict(zip(allp, T)); fig, ax = plt.subplots(12, 5, figsize=(21, 37), layout="constrained", width_ratios=(1.1, 1.1, 1, 1, 1))
    for r, p in enumerate(ij):
        base = None; text = []
        for i, col in zip(p, (BLUE, ORANGE)):
            q = S.iloc[i]; f = F[q.play]; t = np.r_[q.start_frame, np.arange(np.floor(q.start_frame) + 1, np.ceil(q.end_frame)), q.end_frame]; x, y, v = (np.interp(t, f.frame, f[c]) for c in ("x", "y", "speed")); g = -1 if turn[q.play] else 1; x, y = g * (x - x[0]), g * (y - y[0]); b = ax[r]; b[0].plot(x, y, color=col, lw=2.2); b[0].plot(x[-1], y[-1], "x", color=col, ms=7, mew=2)
            m = -1 if (q.path_mirrored if k == "path" else q.B_mirrored) else 1; X = W["shape"][i] * q.yards; up = (-1 if q.path_mirrored else 1) if k == "path" else m; b[1].plot(X[:N], up * X[N:], color=col, lw=2.2); b[1].plot(X[N - 1], up * X[-1], "x", color=col, ms=7, mew=2)
            a, c = m * W["curve"][i], m * W["yards"][i]; sh = 0 if base is None else 360 * np.round((base - a).mean() / 360); base = a if base is None else base; u = np.linspace(0, 100, N); b[2].plot(u, a + sh, color=col, lw=2.2); b[3].plot(u, c + sh + 360 * np.round((a - c).mean() / 360), color=col, lw=2.2); b[4].plot(t - t[0], v, color=col, lw=2.2)
            still = np.interp(t, f.frame, (f.held | f.still).astype(float)) > .5; b[4].plot((t - t[0])[still], v[still], "o", color=col, ms=4); text.append(f"{q.position} {q.play}, path {q.path_type}, B {q.B_type}, speed {q.speed_type}, {q.yards:.1f} yd")
        ax[r, 0].plot(0, 0, "s", ms=7, mfc="none", mec=INK); ax[r, 1].plot(0, 0, "s", ms=7, mfc="none", mec=INK); [z.set_aspect("equal", "datalim") for z in ax[r, :2]]; lo, hi = ax[r, 2].get_ylim(); l2, h2 = ax[r, 3].get_ylim(); lo, hi = min(lo, l2), max(hi, h2); mid, h = (lo + hi) / 2, max(hi - lo, 90) / 2
        for z in ax[r, 2:4]: z.set_ylim(mid - h, mid + h); z.set_yticks(np.arange(np.ceil((mid - h) / 45) * 45, mid + h, 45 if h < 170 else 90))
        ax[r, 4].set_ylim(0, None); ax[r, 0].set_title(f"blue: {text[0]}\norange: {text[1]}", loc="left", fontsize=9.5)
        if why: ax[r, 2].set_title(f"the B types match after giving:\n{why[r]}" if why[r] != "neither" else "direction and timing don't make\nthe B types match", loc="left", fontsize=9.5)
        for c, n in enumerate(("yards", "yards", "angle, °", "angle, °", "speed, yd/s")): ax[r, c].set_ylabel(n)
    for c, n in enumerate(("as run on the field, his own way to the right", "turned the path layer's way", "% of the time", "% of the yards", "frames; dots = standing still")): ax[-1, c].set_xlabel(n)
    side = "path type's" if k == "path" else "B type's"; fig.suptitle(f"12 random pairs with the {'same path type and different B types' if k == 'path' else 'same B type and different path types'}, from {SETS[s]}. Different players, same position.\nColumns: path on the field (both started at the same spot), path turned the path layer's way, angle over time, angle over yards, speed. All but the first and last are on the {side} side. Square = start, x = end.", x=.01, ha="left", fontsize=12); save(fig, od / f"pairs_same_{k}_{FILE[s]}.png", 55)


def gap_plot(od):
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), layout="constrained"); T = pd.read_csv(od / "time_against_yards.csv"); order = {"stop and amount turned": [f"{a}, {b}" for a in ("no stop", "stop") for b in ("under 45°", "45 to 90°", "over 90°")], "slow frames": ["none", "up to 10%", "10 to 25%", "25 to 50%", "over 50%"]}
    for s in (0, 1):
        S = pd.read_parquet(od / f"stretches_{FILE[s]}.parquet"); b = np.arange(0, 121, 4)
        for m, col, n in ((~S.stop_inside, BLUE, "no stop inside"), (S.stop_inside, ORANGE, "a stop inside")): ax[s, 0].hist(np.minimum(S.time_against_yards_gap[m], 119), b, weights=np.full(m.sum(), 100 / len(S)), color=col, alpha=.6, label=n)
        ax[s, 0].set_xlabel("gap between turning by time and by yards, ° (last bar: 116 or more)"); ax[s, 0].set_ylabel(f"{SETS[s]}\n% of stretches"); ax[s, 0].legend(frameon=False)
        for a, (by, o) in zip(ax[s, 1:], order.items()): t = T[(T.stretches == SETS[s]) & (T.by == by)].set_index("group").loc[o]; y = np.arange(len(o))[::-1]; a.barh(y, t["gap, °: middle"], color=BLUE, height=.6); a.plot(t["90% under"], y, "|", color=INK2, ms=16, mew=2); a.set_yticks(y, o); a.set_xlabel("gap, °: bar = middle, line = 90% are under"); a.set_title(by)
    fig.suptitle("How far apart are the turning by time and the turning by yards?"); save(fig, od / "time_against_yards.png", 80)


SUMMARY = """# Angle layer: is B just path?

B = the 357 angle types. Path = the 181. Speed = the 156. Development game plays, LB out. Two sets of stretches: **B's pieces** (31,883, each given its closest path type) and **path's segments** (24,042, each given its closest B type). Where two numbers are given, B's pieces come first. Nothing was locked, changed or remade.

## Plain answer: what does B hold that path, direction and speed don't?

**Mostly B is path type plus direction. What is left over is when he turns, and it matters in stretches with a stop or a big turn.**

- **Direction is the biggest part.** For two stretches with the same path type but different B types, giving one the other's direction makes the B types match in 66 and 47% of pairs. The path types leave out direction on purpose, so this part is new next to path, but one number holds it.
- **Path type + direction gets most of the way.** For players not used, it lands within 30° of the real angle curve 70 and 68% of the time. If direction also says which side he bends to, that is 83 and 83%. B gets 98 and 97%.
- **Without a stop, little is left.** With the side known, path type + direction gets 92 and 95% there, against 100 and 99% for B.
- **Where he stops or turns a lot, B holds something extra.** With a stop inside: 66 and 66% for path type + direction with the side, against 95 and 93% for B. Over 180° of turning: 34 and 9%, against 89 and 80%.
- **That extra is partly timing.** By yards, a sharp turn at a stop takes no room. By time, it can take half the stretch. Path type with his exact direction gets 89 and 89%. Adding his real timing makes it 94 and 96%.
- **The speed types hold some of that timing, but not enough to replace B.** Once direction is taken out, path type leaves 31 and 64% of the turning by time for players not used. Adding speed type brings that to 27 and 48% (B: 35 and 46%). But in the prediction of the whole angle curve, speed adds only 0 to 1 point to the share within 30°. There, 39 to 64% of stretches had too few examples and fell back to a simpler label, so it is a weak test of speed.
- **His highest rate:** B leaves 34 and 34% of the differences for players not used. Path type + speed type leaves 43 and 43%, path type + direction 51 and 69%.
- **Football:** for WR routes, B and path type + direction can't be told apart. For position, B is right 40.3 and 40.3% of the time, path type + direction 35.7 and 36.9% (always the most common: 14%). Adding his highest rate to path type + direction gives 36.8 and 39.8%.

**The other way round, path holds shape that B doesn't.** Two stretches with the same B type and different path types are 4.4 and 4.8% of their length apart in shape (middle), over the path layer's 4% limit. With the same path type too, it is 1.6 and 1.8%. Any two stretches: 11.7 and 6.0%.

## What is shaky

- **B has an edge in question 3.** Its label is picked by looking at the same angle curve it then predicts, and the 357 were made from all players. Path, direction and speed never see the angle curve that way. So B's 98 and 97% is close to a ceiling, not a fair score.
- **The simple labels aren't small.** Path type + direction is 808 and 671 labels (269 and 98 hold 90% of stretches). With the side: 1,446 and 1,037. B: 357 and 233 (115 and 39 hold 90%).
- **"With the side" is my addition.** You asked for 30° steps with left and right the same. That version can't tell a player going out and bending in from one going out and bending further out, and that costs 13 and 15 points.
- **Each set suits its own layer.** Only 88% of B's pieces are within 4% of their path type, against 99% of path's segments. 96% of path's segments are within 30° of their B type, against 99% of B's pieces.
- **Path type + speed type makes thousands of small groups,** so "left inside" looks low even with shuffled labels (85 to 90%, not 100%). Read the column for players not used.
- **Routes are a small test:** 1,216 and 1,221 stretches from 67 WRs. On B's pieces nothing is clearly better than always guessing the most common route.
- **Turning at very low speed is hard to measure.** Part of what B holds at stops could be tracking wobble. This analysis doesn't separate the two.
- **"Neither" in question 4 includes shape.** Two paths of the same type still differ a little, and a small bend at a slow moment can be a large angle.
- Question 3's table by stop and amount turned, and the two rows with exact direction, were added after I saw the first results.
"""


def report(od):
    t = lambda n: pd.read_csv(od / f"{n}.csv"); one = lambda d: d.drop(columns=[c for c in d if c in ("kind", "stretches") and d[c].nunique() == 1]); f = lambda d: md(one(d)); L = t("predict_labels"); K = t("curves"); W = t("where_it_misses"); G = t("time_against_yards"); W = W.pivot(index=["stretches", "group"], columns="predicted from", values="within 30°, %").reset_index(); G = G[~G.by.isin(["length, frames"])]
    out = [SUMMARY, """## Settings and small choices

- **Check:** the same code gives back 100% of the saved path types, B types and speed types on their own pieces.
- **Angle:** 0 = the way his own side goes, 180 = straight back. Defense is turned around. Left and right are the same everywhere, so a mirrored stretch always gets the same answer (tested).
- **Overall direction:** the straight line from start to end, or to the farthest point if he ends within 0.5 yd of his start, as in the path layer.
- **Turning by yards:** the angle at the moment he first reaches each yard, so standing still takes no room.
- **Prediction:** 5 groups of players, each predicted from the other four. Under 5 examples = use the next simpler label. Question 5 repeats this with 10 different splits.
- **Positions count equally.** Pairs are always from different players at the same position.
- **"Corrected"** = the share of the uncertainty about one label that the other takes away, after removing what shuffled labels take away.
- **Slow** = under 1 yd/s. **Stop** = standing still by the path layer's rule.

## The stretches
""", md(t("stretches")), "\n## 1. How much do the labels overlap?\n\nShare of pairs. Shuffled = labels shuffled inside each position.\n", md(t("pairs")), "\nHow well one label predicts the other, all kinds together (by kind in `predict_labels.csv`):\n", f(L[L.kind == "all"].drop(columns="kind")),
        "\n## 2. What part of B is new?\n\nVariation left inside each label. 100% = the label says nothing. B type is shown beside the ones you asked for.\n", md(t("split")), "\n**Turning by time against by yards.** The gap is big when he turns a lot around a stop. With under 45° of turning it stays small even with a stop. Length matters much less.\n\n![](time_against_yards.png)\n", md(G),
        "\n## 3. Can something simpler replace B?\n\nPredicting the angle curve for players not used.\n", md(K[K.kind == "all"].drop(columns="kind")), "\nFinished, last and no-cut pieces apart are in `curves.csv`. Where the simple labels miss, share within 30° (added afterward; \"exact direction\" and \"real timing\" are taken from the stretch itself, so they aren't labels):\n", md(W),
        "\n## 4. Where do they disagree?\n\n", md(t("how_often")), "\n**Same path type, different B type.** One stretch gets the other's direction, or the other's timing, or both. Does it then get the same B type?\n", md(t("why_b_differs")), "\n**Same B type, different path type.** Path layer's gap, as % of length (its limit is 4%). \"With the best turn\" = turned freely, because the path layer's turning rule can split nearly equal shapes.\n", md(t("shapes_apart")), "\nDrawings, 12 random pairs each:\n\n- Same path type, different B type: `pairs_same_path_b.png` (B's pieces), `pairs_same_path_path.png` (path's segments)\n- Same B type, different path type: `pairs_same_b_b.png`, `pairs_same_b_path.png`",
        "\n## 5. Does it help with football?\n\nRight guesses for players not used, routes and positions counted with positions equal. The range comes from redrawing players 1,000 times.\n", md(t("football")), "\nDifferences in points, same redrawn players:\n", md(t("football_differences")), "\n## 6. His highest rate\n\nTopped out at 360 deg/s. \"Ratio\" = the same on a scale where 20 to 40 counts as much as 100 to 200.\n", md(t("rate")), "\nCode: `p1/angle_path.py`, `p1/angle_path_run.py`, `p1/angle_path_plots.py`. Tests: `tests/test_angle_path.py`."]
    (od / "report.md").write_text("\n".join(out) + "\n")


def go(a):
    return a[0](a[1])


def main():
    od = out_dir(load_config(), "reports", "angle", "v1", "against_path")
    if "report" not in sys.argv:
        with Pool(5) as pool: pool.map(go, [(pairs, (od, s, k)) for s in (0, 1) for k in ("path", "b")] + [(gap_plot, od)], chunksize=1)
    report(od)


if __name__ == "__main__":
    main()
