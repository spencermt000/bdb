"""Drawings and report of p1.turncut_run, from its saved numbers.

    .venv/bin/python -m p1.turncut_plots [report]       report = only the text
"""
import json
import sys
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import turncut as T
from .angle import angle
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, POS, md, plt, save
from .turncut_run import SIXN

GREEN = "#2a7f62"; COL = (BLUE, ORANGE, GREEN)


def play(a):
    od, what, i, cuts = a; F = pd.read_parquet(od / ("drawn.parquet" if cuts else "to_mark.parquet"), filters=[("play", "==", i)]); D = F.drop_duplicates("frame").sort_values("frame"); f = D.frame.to_numpy(); h = int(D.held.sum()); r = D.turned.to_numpy(float) - D.turned.iloc[h]; r[:h] = 0; ch = np.r_[np.nan, np.diff(r)]; ch[:h + 1] = np.nan
    J = json.loads((od / "drawn" / f"{i}.json").read_text()) if cuts else None; n = 4 if cuts else 3; fig = plt.figure(figsize=(16, 9.5), layout="constrained"); gs = fig.add_gridspec(n, 2, width_ratios=(1.4, 1), height_ratios=(3, 3, 4, 2)[:n]); ax = [fig.add_subplot(gs[0, 0])]; ax += [fig.add_subplot(gs[k, 0], sharex=ax[0]) for k in range(1, n)]; p = fig.add_subplot(gs[:, 1])
    ax[0].plot(f, angle(D.direction), color=INK, lw=1.8); ax[0].set(ylim=(0, 180), yticks=range(0, 181, 45), ylabel="angle, °\n(0 = his own way)"); ax[1].plot(f, ch * 10, color=INK, lw=1.8); ax[1].axhline(0, color=INK2, lw=.8); ax[1].set_ylabel("change of angle, deg/s\n(plus = clockwise)"); ax[2].plot(f, r, color=INK, lw=1.8); ax[2].set_ylabel("running total, °")
    for q in ax[1:3]:
        lo, hi = q.get_ylim(); m = (lo + hi) / 2; w = 60 if q is ax[1] else 20; q.set_ylim(min(lo, m - w), max(hi, m + w))
    for q in ax:
        if h: q.axvspan(-.5, h - .5, facecolor="none", edgecolor=INK2, hatch="///", lw=0, alpha=.35)
        q.set_xticks(np.arange(0, f[-1] + 1, 10 if len(f) < 120 else 20)); q.set_xticks(np.arange(0, f[-1] + 1, 1 if len(f) < 120 else 5), minor=True); q.grid(True, axis="x", which="major")
    p.plot(D.x, D.y, color=INK2, lw=1, alpha=.7); p.plot(D.x, D.y, "o", ms=3.2, color=INK)
    if cuts:
        ax[2].plot(J["cuts"], J["values"], color=BLUE, lw=1.6, marker="o", ms=4.5, label="fitted lines (method 1)"); ax[2].legend(frameon=False, loc="best")
        for m, t in enumerate(J["turns"]):
            y = 2 - m
            for a_, b_ in t: ax[3].axvspan(a_, b_, y / 3 + .04, (y + 1) / 3 - .04, color=COL[m], alpha=.75, lw=0); [q.axvspan(a_, b_, y / 3, (y + 1) / 3, color=COL[m], alpha=.13, lw=0) for q in ax[:3]]
        ax[3].set(ylim=(0, 3), yticks=(.5, 1.5, 2.5)); ax[3].set_yticklabels([f"{m[3:]}" for m in T.METHODS[2::-1]]); ax[3].set_ylabel("turns found"); ax[3].grid(False, axis="y")
    for k in range(0, len(f), 10): p.annotate(str(f[k]), (D.x.iloc[k], D.y.iloc[k]), textcoords="offset points", xytext=(5, 5), fontsize=9, color="#b3261e"); p.plot(D.x.iloc[k], D.y.iloc[k], "o", ms=5.5, color="#b3261e")
    p.plot(D.x.iloc[0], D.y.iloc[0], "s", ms=12, mfc="none", mec=INK, mew=1.5); p.set_aspect("equal", "datalim"); p.set(xlabel="yards", ylabel="yards", title="path: a dot per frame, every 10th numbered, square = snap"); ax[-1].set_xlabel("frames since the snap (0.1 s each)")
    g = D.position.iloc[0]; fig.suptitle(f"{g}, play {i}{' (LB: only 2 players)' if g == 'LB' else ''}." + (" Shaded = a turn: top third slope changes, middle third rate peaks, bottom third variance spikes." if cuts else " No cuts shown.") + (" Striped = held at the snap." if h else "")); save(fig, od / (f"plays/{g}_{i}.png" if cuts else f"to_mark/{g}_{i}.png"), 65)


def settings(od):
    S = pd.read_csv(od / "settings.csv"); S = S[(S.half == "scoring") & (S.noise == "both")]; F = pd.read_csv(od / "forties_by_setting.csv"); S = S.merge(F[["setting", "method", "turns per rep"]], on=["method", "setting"]); M = [("score", "score"), ("found, %", "found, %"), ("invented per play", "invented per play"), ("invented per play with no turns", "invented per play\nwith no turns"), ("turns per rep", "turns per forty rep")]; fig, ax = plt.subplots(3, 5, figsize=(21, 12.5), layout="constrained"); lab = (("cost per cut", "turn line, deg/s"), ("high line, deg/s", "low line, deg/s"), ("window, frames", "line, ° of spread"))
    for r, m in enumerate(T.METHODS[:3]):
        z = S[S.method == m]; A, B = sorted(z.a.unique()), sorted(z.b.unique()); B = B[1:] + B[:1] if B[0] < 0 else B
        for c, (k, t) in enumerate(M):
            G = z.pivot(index="b", columns="a", values=k).loc[B, A].to_numpy(); hi = {"score": 100, "found, %": 100}.get(k, 3); a = ax[r, c]; a.imshow(G, origin="lower", aspect="auto", cmap="Blues" if c < 2 else "Oranges", vmin=0, vmax=hi)
            for y in range(len(B)):
                for x in range(len(A)):
                    if np.isfinite(G[y, x]): a.text(x, y, f"{G[y, x]:.0f}" if hi == 100 else f"{G[y, x]:.1f}", ha="center", va="center", fontsize=9, color="white" if G[y, x] > .6 * hi else INK)
            q = z[z.picked].iloc[0]; a.add_patch(plt.Rectangle((A.index(q.a) - .5, B.index(q.b) - .5), 1, 1, fill=False, ec="#b3261e", lw=2.4)); a.set_xticks(range(len(A)), [f"{v:g}" for v in A]); a.set_yticks(range(len(B)), ["play's average" if v < 0 else f"{v:g}" for v in B]); a.grid(False); a.set_xlabel(lab[r][0]); a.set_title((f"{m}: " if c == 0 else "") + t, loc="left", fontsize=10.5)
            if c == 0: a.set_ylabel(lab[r][1])
    fig.suptitle("How the scores change across settings. Made-up plays, scoring half, 0.5x and 1x noise together; last column = real forty reps. Red box = picked on the other half."); save(fig, od / "1_settings.png", 75)


def found(od):
    Z = pd.read_csv(od / "made_size_length.csv"); fig, ax = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for a, m in zip(ax, T.METHODS):
        G = Z[Z.method == m].pivot(index="size", columns="length", values="found, %"); a.imshow(G, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=100); [a.text(x, y, f"{G.iloc[y, x]:.0f}", ha="center", va="center", color="white" if G.iloc[y, x] > 60 else INK) for y in range(6) for x in range(6)]; a.set_xticks(range(6), [f"{v:g}" for v in G.columns]); a.set_yticks(range(6), [f"{v:g}" for v in G.index]); a.grid(False); a.set(title=m, xlabel="length of the turn, s", ylabel="size of the turn, °")
    fig.suptitle("Made-up turns found, %, by size and length. Scoring half, both noise levels."); save(fig, od / "2_found_by_size_and_length.png", 80)


def examples(od):
    E = json.loads((od / "made_examples.json").read_text()); fig, ax = plt.subplots(4, 3, figsize=(18, 14), layout="constrained")
    for a, e in zip(ax.ravel(), E):
        v = np.array(e["speed"]); a.plot(v, color=INK2, lw=1.4); a.set_ylim(-1.0 * max(v.max(), 2), v.max() * 1.15 + .2); top = -max(v.max(), 2) / 4.6
        for k, (t, c, n) in enumerate(zip([e["real"], *e["turns"]], (INK, *COL), ("real", "slope", "rate", "variance"))):
            for x, y in t: a.add_patch(plt.Rectangle((x, top * (k + 1.0)), y - x, -top * .75, color=c, lw=0))
            a.text(-1, top * (k + .65), n, ha="right", va="center", fontsize=8.5, color=c)
        for (x, y), s in zip(e["real"], e["sizes"]): a.text((x + y) / 2, .1, f"{s:+.0f}°", ha="center", fontsize=9)
        a.axhline(0, color=INK2, lw=.6); a.set_xlim(-8, len(v)); a.set_yticks([0, 2, 4, 6, 8][: int(v.max() // 2) + 1]); a.set_title(f"made-up play {e['id']}", loc="left"); a.grid(False)
    fig.supxlabel("frames (0.1 s each)"); fig.suptitle("The first 12 made-up plays with turns from the scoring half, 1x noise. Gray line = speed, yd/s. Bars = the real turns and what each method gave."); save(fig, od / "3_made_up_examples.png", 65)


SUMMARY = """# Angle layer: ways to split a play into turns and holds

A test only. No types, no method or setting is locked, and no settled data changed. 6,000 made-up plays, each at 0.5x and 1x tracking noise, plus 17,256 game plays and 5,344 combine reps (development players only). Positions count equally, LB apart (2 players in games). Settings were picked on half the players and scored on the other half.

## Plain answer

**Slope changes and variance spikes find the turns about equally well. Rate peaks finds as many but invents 2 to 4 times more. None of the three passes the forty check as you set it.**

| Made-up plays | Score | Turns found | Invented per play | Split | Joined |
|:--|--:|--:|--:|--:|--:|
| 1. Slope changes | 77.0 | 74% | 0.30 | 1% | 6% |
| 2. Rate peaks | 67.0 | 73% | 0.71 | 4% | 1% |
| 3. Variance spikes | 77.3 | 72% | 0.19 | 3% | 4% |
| 4. No turns | 0 | 0% | 0 | 0% | 0% |

The score counts found turns against real and given turns together (100 = perfect). The gap between 1 and 3 is 0.2 points (95% range -0.5 to +1.0), so it is a tie. A play has 2 real turns on average.

**What all three miss**
- **Small turns.** 15° turns are found 6 to 14% of the time, 30° turns 58 to 66%, and 90° or more 90 to 99%.
- **Slow bends.** Turns of 10 to 30 deg/s are found 55% of the time by slope changes, 36% by rate peaks and 38% by variance spikes.

**What each one gets wrong**
- **Slope changes** joins turns that are close together: 22% of turns within 0.5 s of another one. On real plays it also makes long turns. A quarter of the variance spikes turns in games sit inside a longer slope changes turn. OL 58005 shows it: one turn from frame 21 to the end. Rate peaks stops at frame 30, and variance spikes gives two shorter turns.
- **Rate peaks** invents the most, and noise adds the most to it: from 1.3 to 2.2 turns per game play at 1x. It cuts 26% of turns that go under 0.5 yd/s into pieces.
- **Variance spikes** finds only the sharp part of a long turn. For 2 and 3 s turns, it is typically 1.0 and 2.2 s too short and 23 and 31° too small. In a bend that ends in a snap, it typically starts 1.5 s late.

**On real plays**
- **Forties: 0.7, 0.8 and 0.6 turns per rep** (slope, rate, variance), not close to none. About 99% start in the first second, and about 90% have a frame under 1 yd/s. After the first second there is less than 1 turn per 100 reps. I can't tell if the early ones are a real first step or wobble.
- **After added noise,** turns that come back with both ends within 0.2 s: 81, 78 and 92% at 0.5x, and 67, 60 and 83% at 1x. OL is lowest: 73, 68 and 88%, then 55, 44 and 74%. Another play's turns match about 2 to 3% of the time. Most of the rest are still found, with an end that moved: 92 to 96% are found at all.
- **Turns per game play:** 1.7, 1.3 and 1.5. OL: 1.9, 1.6 and 1.8. Combine: 2.1, 2.0 and 2.0.
- **Agreement in games:** 91 to 92% of rate peaks turns are also in the other two. 80% of slope changes turns are in variance spikes, and 74% the other way. They agree on big turns. Of slope changes turns under 30°, about a quarter or less are in either of the others.

## What is shaky

- **Low speed is where most turns are invented.** 48 to 81% of invented turns touch a frame under 0.5 yd/s, though only 3% of the hold time is that slow. No method can see this, because speed isn't allowed to affect a cut.
- **Fewer turns in the forties costs found turns.** No setting of slope changes gets under 0.2 per rep, and none of rate peaks under 0.37. At 0.3 or less, the best settings of slope changes and variance spikes find only 50% of made-up turns.
- **The settings depend on the noise level.** Picking on 0.5x or 1x alone gives different settings (cost 100 or 300, high line 60 or 90, spread line 5 or 8°). Nearby settings mostly score within a few points, so the exact numbers mean little.
- **The scores depend on the made-up mix.** Every size and length is equally common there. Real plays aren't like that, so 74% is not the share found on real plays.
- **A 15° turn over 2 or 3 s is no faster than the drift in a hold.** No method can tell them apart. Without turns of 10 deg/s or less, the found shares are 79, 78 and 77%.
- **In the made-up plays, turning has nothing to do with speed,** except for the turn placed on the slowest moment. Real players slow down to turn.
- **Turns under 0.5 yd/s are found more often, not less** (80 to 90%). Part of that may be luck, because wobble there gives many turns that can match. They are also split more.
- **On real plays there is no right answer to check against.** Coming back after noise shows a method is steady, not that it is right. The real tracks also already have noise in them. Your marks on the 60 plays would be the first real check.
"""

CHOICES = """**Made-up plays**
- 6,000 plays, with 0 to 4 turns equally often. Sizes, lengths, holds and drift are drawn evenly from your lists, and the side is random.
- Speed curves come from random plays long enough for the plan, with the six positions equally often. The 60 plays to mark and LB aren't used.
- In half the plays with turns, one turn sits on the slowest moment.
- Three shapes: even, slow-fast-slow, and for turns of 1 s or more a slow bend with 60% of the size in the last 0.2 s. Each counts as one turn.
- The two halves are split by the player the speed curve comes from.
- Turns that end inside the hold at the snap are left out (19 in all).

**Settings tried**
- Slope changes: cost 10 to 3,000, turn line 10 to 90 deg/s. The cost is in squared degrees of misfit.
- Rate peaks: high line 15 to 180, low line 5 to 45 deg/s.
- Variance spikes: window 3 to 15 frames, line 2 to 35° of spread, or the play's own average.
- Picked by the highest score, with both noise levels together. The score is 2 x found / (real + given).

**Scoring**
- Found: same side, overlapping, middles within 0.3 s or half the turn's length, and at most 3 times its length plus 0.5 s. One given turn per real turn.
- Invented: not matched, and less than half of it inside real turns.
- Split: two or more given turns at least half inside one real turn. Joined: one given turn covers at least half of two or more.
- "Under 1 yd/s" uses the lowest true speed during the turn.

**Methods**
- Rate peaks: a change of side also ends a turn.
- Variance spikes: spread is the squared circular standard deviation, as in Potts 2018. Windows are cut short at the ends of a play. A one-frame spike gets one frame on each side. Potts also drops turns under 30°. That is only in the paper version below, because the smallest size would be a second setting.
- Paper settings: El-Gohary's 15 deg/s line is confirmed. I used 5 deg/s for the low line from memory and couldn't confirm it.

**Real plays**
- "Come back within 0.2 s" needs the same side, and both start and end within 2 frames. Beside it: found at all, and matches with another random play's noisy turns at the same position.
- The holds table uses the time between turns, and turning inside a hold is its end minus its start.
- The 60 plays to mark are left out of every number (seed 60).
- Added after the first full run: invented turns by speed, found turns by speed at the same mix, and the range on the score gaps. No setting changed.
"""


def report(od):
    t = lambda n: pd.read_csv(od / f"{n}.csv"); D = json.loads((od / "drawn_plays.json").read_text()); S = t("settings"); K, E, Q, N, A, B, G = (t(n) for n in ("made_by_kind", "made_errors", "real_turns_and_holds", "noise", "agreement", "agreement_by_kind", "forties")); m = lambda d, f=".1f": md(d, f)
    wide = lambda c: K.pivot_table(index=["by", "group"], columns="method", values=c, sort=False).reset_index()
    sz = lambda z: z[["method", "group", "found turns", *[c for c in z if ":" in c]]]
    X = [SUMMARY, "## Choices that weren't in the request\n", CHOICES, "\n## 1. Made-up plays\n\n**Picked settings, by half and noise**\n", m(S[S.picked].drop(columns=["a", "b", "picked", "given turns per play", "real turns per play"])), "\n**Gaps between the scores**\n", m(t("made_score_ranges")), "\n**The papers' own settings**\n", m(t("made_paper_settings"), ".2f"),
         "\n### How scores change across settings\n\n![](1_settings.png)\n\nEvery setting: `settings.csv` and `forties_by_setting.csv`.\n\n### Which turns are found?\n\n![](2_found_by_size_and_length.png)\n\n**Found, %**\n", m(wide("found, %")), "\n**Split, %**\n", m(wide("split, %")), "\n**Joined, %**\n", m(wide("joined, %")),
         "\n**Found by speed, at the same mix of sizes and lengths, %**\n", m(t("made_speed_same_mix")), "\n### How far off are the found turns?\n\nPlus = too late, too long or too big. Size is without its side.\n", m(sz(E[E.by == "all"]), ".2f"), "\n**By length, s**\n", m(sz(E[E.by == "length"]), ".2f"), "\n**By lowest speed**\n", m(sz(E[E.by == "kind of speed"]), ".2f"), "\nBy size and shape: `made_errors.csv`.\n\n### Where are turns invented?\n", m(t("made_invented"), ".2f"), "\n![](3_made_up_examples.png)\n",
         "\n## 2. Real plays\n\n**Forties**\n", m(G, ".2f"), "\n**After added noise**\n", m(N[N.position.isin([SIXN, "OL"])]), "\nEvery position: `noise.csv`.\n\n**Turns and holds, OL on its own**\n", m(Q[Q.position.isin([SIXN, "OL"])]), "\n**Turns and holds by position**\n", m(Q[~Q.position.isin([SIXN, "OL"])]),
         "\n**Do two methods agree?** Share of one method's turns that another also has, and what happens to the rest.\n", m(A), "\n**By size, length and speed, games**\n", m(B[B.data == "games"].drop(columns="data")), "\nCombine: `agreement_by_kind.csv`.\n",
         "\n## 3. Drawings\n\n**Named plays:** " + ", ".join(f"[{p} {i}](plays/{p}_{i}.png)" for p, i in zip(("OL", "WR", "WR"), D["named"])) + "\n\n**4 random plays per position**\n", "\n".join(f"- {p}: " + ", ".join(f"[{i}](plays/{p}_{i}.png)" for i in D[p]) for p in POS), "\n**60 plays to mark by hand,** with no cuts shown: `to_mark/`, list in `plays_to_mark.csv`."]
    (od / "report.md").write_text("\n".join(X) + "\n")


def go(a):
    return a[0](a[1])


def main():
    od = out_dir(load_config(), "reports", "angle", "turns", "cutting")
    if "report" not in sys.argv:
        [(od / d).mkdir(exist_ok=True) for d in ("plays", "to_mark")]; D = json.loads((od / "drawn_plays.json").read_text()); K = pd.read_csv(od / "plays_to_mark.csv").play.tolist()
        with Pool(9) as pool: pool.map(go, [(settings, od), (found, od), (examples, od)] + [(play, (od, w, i, True)) for w, v in D.items() for i in v] + [(play, (od, "", i, False)) for i in K], chunksize=1)
    report(od)


if __name__ == "__main__":
    main()
