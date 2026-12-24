"""Drawings and report of p1.useful_run, from its saved numbers.

    .venv/bin/python -m p1.useful_plots [report]       report = only the text
"""
import json
import sys

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import useful as U
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, md, plt, save
from .useful_run import BOTH, FAIR, FIVE, FOUR, GAIN, NUM, ONE, QUESTIONS, THREE, TWO

GREEN, RED = "#2a7f62", "#b3261e"
ends = lambda s: [float(v) for v in str(s).split(" to ")]


def scores(od):
    S = pd.read_csv(od / "scores.csv"); S = S[(S.pieces == U.VERSIONS[0]) & (S.model == "main")]; fig, ax = plt.subplots(1, 5, figsize=(19, 5), layout="constrained", sharey=True); order = [ONE, TWO, THREE, FOUR, FAIR, FIVE]
    for a, q in zip(ax, QUESTIONS):
        z = S[S.question == q].set_index("set")
        for y, s in enumerate(order[::-1]):
            if s not in z.index: a.text(.02, y, "same as set 4", transform=a.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2); continue
            v = z.loc[s]; lo, hi = ends(v["95% range"]); a.barh(y, v["score, %"], color=ORANGE if s == THREE else BLUE, height=.62, alpha=.9); a.plot([lo, hi], [y, y], color=INK, lw=1.4); a.text(hi + 1.2, y, f"{v['score, %']:.1f}", va="center", fontsize=9.5)
        g = z["guessing, %"].iloc[0]; a.axvline(g, color=RED, lw=1.3, ls="--"); a.set_title(q, loc="left"); a.set_yticks(range(6), order[::-1]); a.set_xlabel("score, %"); a.grid(False, axis="y"); a.set_xlim(0, min(max(z["score, %"]) * 1.25, 112))
    fig.suptitle("Scores of every set, all pieces. Orange = with angle. Red dashes = guessing. Black line = 95% range from redrawing players (the gaps between sets are much surer than these ranges)."); save(fig, od / "1_scores.png", 80)


def gaps(od):
    G = pd.read_csv(od / "gaps.csv"); G = G[(G.model == "main") & (G.measure == "main")]; fig, ax = plt.subplots(1, 5, figsize=(19, 5.2), layout="constrained")
    for a, q in zip(ax, QUESTIONS):
        z = G[G.question == q].set_index("pieces"); y = 0; tick = []
        for v in U.VERSIONS:
            r = z.loc[v]; L = [("3 minus 2", "its range", BLUE), ("3 minus 4", "range", GREEN)] + ([("3 minus 4, fair", "range, fair", ORANGE)] if q in QUESTIONS[1:3] else [])
            for c, k, col in L: lo, hi = ends(r[k]); a.plot([lo, hi], [-y, -y], color=col, lw=2.2); a.plot(r[c], -y, "o", color=col, ms=6, label=c if v == U.VERSIONS[0] else None); y += 1
            tick.append((-(y - (len(L) + 1) / 2), v)); y += .8
        a.axvline(0, color=INK, lw=1); a.axvline(GAIN[q], color=INK2, lw=1, ls=":"); a.set_yticks([t[0] for t in tick], [t[1].replace("without ", "without\n") for t in tick] if q == QUESTIONS[0] else [""] * 3); a.set_title(q, loc="left"); a.set_xlabel("points"); a.grid(False, axis="y")
    h, l = ax[1].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncols=3, frameon=False); fig.suptitle("What angle adds, in points, with 95% ranges. Right of the black line = angle is ahead. Dotted = the smallest gain worth having."); save(fig, od / "2_gaps.png", 80)


def helps(od):
    N = pd.read_csv(od / "numbers_that_help.csv"); N = N[(N.position == "all") & ~((N.question == QUESTIONS[2]) & N.number.str.contains("angle"))]; fig, ax = plt.subplots(1, 5, figsize=(19, 5), layout="constrained", sharey=True); names = [*NUM, BOTH][::-1]
    for a, q in zip(ax, QUESTIONS):
        z = N[N.question == q].set_index("number")
        for y, n in enumerate(names):
            if n not in z.index: a.text(.03, y, "not used", transform=a.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2); continue
            for c, k, col, d in (("added alone to set 2", "range", BLUE, .14), ("lost when taken from set 3", "its range", ORANGE, -.14)): lo, hi = ends(z.loc[n, k]); a.plot([lo, hi], [y + d] * 2, color=col, lw=1.8); a.plot(z.loc[n, c], y + d, "o", color=col, ms=5, label=c if y == 0 or (n == names[1]) else None)
        a.axvline(0, color=INK, lw=1); a.set_yticks(range(len(names)), names); a.set_title(q, loc="left"); a.set_xlabel("points"); a.grid(False, axis="y")
    h, l = ax[0].get_legend_handles_labels(); u = dict(zip(l, h)); fig.legend(u.values(), u.keys(), loc="outside lower center", ncols=2, frameon=False); fig.suptitle("Which angle numbers help? All pieces, 95% ranges."); save(fig, od / "3_numbers_that_help.png", 80)


SUMMARY = """# Angle layer: do the pieces add anything useful to path and speed?

A test only. No types, nothing is locked, no settled data changed. 17,136 game plays and 5,307 combine reps, development players only, LB out. The 60 plays to mark are out of everything. Angle pieces at cost 200.

## Plain answer

**Yes for WR routes and position in games. No for drills, telling players apart (at most a small gain) and matching combine to field. Most of the gain is simply which way he runs, not how he turns.**

| Question | Path and speed (set 2) | With angle (set 3) | Guessing | Angle adds | Answer |
|:--|--:|--:|--:|--:|:--|
| 1. WR route, up to the throw | 41.9% | 53.3% | 21.5% | +11.4 (9.8 to 13.0) | **Helps.** Very sure |
| 2. Position | 53.8% | 67.2% | 16.7% | +13.4 (12.5 to 14.3) | **Helps**, with the fair shuffle (see below). Very sure |
| 3. Drill, within position | 94.4% | 94.5% | 16.4% | +0.1 (-0.4 to +0.5) | **Doesn't help.** Little room left |
| 4. Own other half is the top match | 11.7% | 12.2% | 3.2% | +0.5 (-0.8 to +1.7) | **Doesn't help** by 3 points or more. A small gain is possible |
| 5. Combine to field | 52.7% | 52.4% | 50% | -0.3 (-1.4 to +0.9) | **Doesn't help.** But path and speed barely work here either |

**Most of it is direction.** Path and speed types say nothing about which way he runs. The angle at the start and end of a piece does. So I gave the path segments a plain direction too, and then added angle on top (added after I saw the results, same model):

| | Path and speed | + direction of the path segments | + angle pieces on top | Angle after direction |
|:--|--:|--:|--:|--:|
| WR route | 41.9% | 49.7% | 53.3% | +3.6 (2.5 to 4.6) |
| Position | 53.8% | 66.6% | 67.7% | +1.1 (0.6 to 1.6) |

So angle pieces still add something after direction, clearly for routes and a little for position. The turning numbers alone (no start and end angle) add 2.1 points for routes after direction, and nothing for position.

**Which angle numbers help most?**
- **Routes:** the angle at the end (+8.3 points added alone), then the angle at the start (+3.4). Amount turned, slope and length add 1.0 to 1.4 each. Variance and the number of pieces add nothing clear.
- **Position:** the angle at the start (+12.2) or at the end (+11.7). Either one alone is nearly enough. No turning number adds anything clear alone.
- **By position:** angle helps most to spot DL (+25 points), TE (+19), OL (+15) and DB (+13), and less for WR and EDGE (+4 each). In all six it comes from the start and end angle.
- **By route:** most for CROSS (31 to 66%), FLAT (16 to 44%), SCREEN (59 to 79%) and POST (11 to 28%). Nothing for HITCH (73 and 72%).
- **Questions 3, 4 and 5:** no single number has a clear gain. In question 4, angle does help for WR: 7.9 to 9.9% top match (+2.0 points, 0.8 to 3.2). The start and end angle together give most of it (+1.7).

**Without some pieces**
- **Without "start" pieces:** routes still gain 6.0 points and position 10.9. The gain drops because the first direction is gone.
- **Without pieces that touch a frame under 0.5 yd/s:** almost the same (10.3 and 11.9). So the gain doesn't come from wobble at low speed.
- **Drill, without "start" pieces:** by the verdict rule, angle does help here with the fair shuffle: it beats set 2 (+0.5) and the fair shuffle (+1.2). But half a point is very little, and it fails with your set 4.

**Set 4 gives the answer away in questions 2 and 3.** Angle shuffled inside one position still belongs to that position, so it helps guess it. Shuffled that way, set 4 beats set 3 by 1.1 points for position and 1.2 for drill. By your rule as written, angle fails both. The fair version shuffles between all positions (question 2), or between drills at the same position (question 3). For position, angle then wins by 13.6 points. For drill it wins by 1.0, but not over set 2.

## What is shaky

- **Question 4 depends on how you score it.** By top match, no clear gain. By a gentler score (how often is his own half closer than another player's?), angle adds 2.5 points (1.9 to 3.2), from 69.1 to 71.6%. After plain direction it is 1.6. So there may be a small gain, but not one that finds the right player much more often.
- **Question 5 can't say much about angle.** With path and speed alone, the right match is barely better than guessing (52.7%, range 50.2 to 55.7). Where nothing matches, angle can't show much. Of the five answers, this one is the weakest. By the second score, one version is "can't tell".
- **Small groups:** in question 4, EDGE (15 players) and OL (57) are "can't tell", and in question 5 TE (23). Some position results may be luck, because there are many of them.
- **Question 3 has almost no room.** Path and speed already get 94.4% right. Angle alone gets 81%, so it does know the drill, but nothing new.
- **The start and end angle are measured against his own way (0 = forward).** That is partly the job itself: a DL runs toward the backfield, an OL often moves back. It tells position, not skill.
- **Question 4 may partly show his team or role,** not only how he moves. Halves are split by game, but his team is the same in both.
- **The path and speed types were made from all players,** also the ones being predicted. Those sets have a small edge.
- **The ranges only redraw players.** They don't cover other models. A second model (300 random trees) gives the same answers for questions 1 to 3: +8.9, +12.3 and +0.3 points. With it, set 3 also beats set 4 as written in question 2 (+0.9).
- **Players in the sample that picked the model are also in the full test.** The pick used only sets 1 and 2, so it can't favor angle.
"""

CHOICES = """**Verdicts, set before the results**
- Helps = the 95% ranges of set 3 minus 2 and 3 minus 4 are both above 0. Doesn't help = one of them rules out the smallest gain worth having: 1 point in questions 1 to 3, 3 points in 4 and 5. Otherwise can't tell.
- The fair shuffle in questions 2 and 3.

**Summaries, the same for every layer**
- Per play: how many pieces, is there a 1st, 2nd and 3rd, and for every value the middle, the highest and the first three.
- Types: how often each one occurs, and which is 1st, 2nd and 3rd. Types in under 20 plays of a question are put together.
- Speed change = speed at the end minus at the start of a segment. Slope, amount, lengths, variance, yards and seconds are on a ratio scale. A missing value counts as the average.

**Model**
- Questions 1 to 3: logistic regression, strength 0.3. Players are split in 5 groups, 3 times. In question 2 positions count equally.
- Questions 4 and 5: a player's profile is the average over his plays, compared with the players at his position. Steadier numbers count more.
- Both were picked on a third of the players with sets 1 and 2 only, and not changed afterward. The strength was the same for every set. Shuffles were done 3 times (10 in question 5) and averaged.

**Questions**
- 1: tracking is cut at the throw first. Then path, speed and angle are cut and typed again. Nothing after the throw is used, not even for smoothing. ANGLE and WHEEL routes are left out (4 and 5 plays). Guessing = always GO.
- 3: drills with at least 30 reps and 10 at that position, one model per position. Drill names are merged as before. The start and end angle are left out.
- 4: games are dealt at random into two halves with even plays, 10 times. Players need 20 plays in both halves every time.
- 5: combine numbers minus the average of that drill at his position. Two players are compared only on drills both ran, at least 3. At least 20 game plays. Score = how often his combine profile is closer to his own game profile than to another player's. Start and end angle are left out on both sides. Beside it: does the right pairing beat the swapped one?

**Plays**
- The settled plays only, at most 60 per player. More tracked plays exist (about 135,000), and weren't used.

**Added after the full results:** the direction of the path segments, and the turning numbers alone.
"""


def report(od):
    t = lambda n: pd.read_csv(od / f"{n}.csv"); m = lambda d, f=".1f": md(d, f); S, G, P_, N = (t(n) for n in ("scores", "gaps", "by_position", "numbers_that_help")); N = N[~((N.question == QUESTIONS[2]) & N.number.str.contains("angle"))]; Z = t("sizes"); Z.loc[Z.question == QUESTIONS[2], "angle"] -= 10; pick = json.loads((od / "picked.json").read_text())
    X = [SUMMARY, "## Choices that weren't in the request\n", CHOICES, "\n## Scores\n\n![](1_scores.png)\n", *[f"\n**{q}, all pieces**\n\n" + m(S[(S.question == q) & (S.pieces == U.VERSIONS[0]) & (S.model == "main")].drop(columns=["question", "pieces", "model"])) for q in QUESTIONS], "\nOther versions, the second scores and the second model: `scores.csv`.\n",
         "\n## What angle adds\n\n![](2_gaps.png)\n\nIn questions 1, 4 and 5 set 4 is already fair.\n", m(G.fillna("-")), "\n**Is it more than direction?** (added after the results)\n", m(t("direction_gains").fillna("-")), "", m(t("direction_scores")), "\n## Which angle numbers help?\n\n![](3_numbers_that_help.png)\n", m(N[N.position == "all"].drop(columns="position")), "\nBy position: `numbers_that_help.csv`.\n",
         "\n## By position\n", m(P_.fillna("-")), "\n**By route, share right, %**\n", m(t("routes")), "\n## How many players\n\n**Question 4** (20 plays in both halves) **and players also in the combine**\n", m(t("players")), "\n**Question 5, pairs to compare**\n", m(t("players_question_5")), "\n**Questions 1 to 3, and columns per layer**\n", m(Z), f"\n## Picking the model\n\nA third of the players, sets 1 and 2 only. Picked: strength {pick['strength']:g}, steadier numbers count more.\n", m(t("sample_models").pivot_table(index=["question", "set"], columns="strength", values="score").reset_index()), "", m(t("sample_profiles"))]
    (od / "report.md").write_text("\n".join(X) + "\n")


def main():
    od = out_dir(load_config(), "reports", "angle", "turns", "useful")
    if "report" not in sys.argv: scores(od); gaps(od); helps(od)
    report(od)


if __name__ == "__main__":
    main()
