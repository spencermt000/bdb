"""Plots and report of p1.sudden_run, from its saved numbers.

    .venv/bin/python -m p1.sudden_plots [report]       report = only the text
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from .angle import WIDTH
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, LEAST, ORANGE, POS, RAMP, md, name, plt, save
from .sudden import ALL, C_WAYS, OWN, TOPS, VERSIONS
from .sudden_run import EXTRA, SIXN, STATES, TWO
from .turning_run import YEARS

DARK, LIGHT, PINK = "#8d8b84", "#dddbd3", "#f3b9cf"         # under 0.5 yd/s, 0.5 to 1 yd/s, standing still
WAY_COL = dict(zip(C_WAYS, (ORANGE, BLUE, INK))); D_COL = {OWN: ORANGE, ALL: BLUE}
MARKS = "Dark gray = under 0.5 yd/s, light gray = 0.5 to 1 yd/s, pink = standing still (path layer's rule)."
F_ = {"as is": "as_is", "filled": "filled"}
MID = ("A", "B, top 360", *C_WAYS, OWN, ALL)
root = (lambda v: np.sqrt(np.maximum(v, 0)), lambda v: np.asarray(v) ** 2)


def path(a, d, ms=4.5):
    a.plot(d.x, d.y, color=BLUE, lw=1.6)
    for q, c in ((d.still, PINK), (~d.still & (d.speed >= .5) & (d.speed < 1), LIGHT), (~d.still & (d.speed < .5), DARK)): a.plot(d.x[q], d.y[q], "o", ms=ms, mfc=c, mec=INK2, mew=.5)
    a.plot(d.x.iloc[0], d.y.iloc[0], "s", ms=ms + 3, mfc="none", mec=INK, mew=1.4); a.plot(d.x.iloc[-1], d.y.iloc[-1], "x", ms=ms + 2, color=INK, mew=1.8); cx, cy = (d.x.min() + d.x.max()) / 2, (d.y.min() + d.y.max()) / 2; h = max(np.ptp(d.x), np.ptp(d.y), 6) / 2 * 1.12
    a.set(xlim=(cx - h, cx + h), ylim=(cy - h, cy + h), xticks=np.arange(np.ceil((cx - h) / 5) * 5, cx + h, 5), yticks=np.arange(np.ceil((cy - h) / 5) * 5, cy + h, 5)); a.set_aspect("equal"); a.tick_params(labelbottom=False, labelleft=False, length=0)
    for s in (0, WIDTH):
        if cy - h < s < cy + h: a.axhline(s, color=INK2, lw=2)


def rate_scale(a, top=1800):
    a.set_yscale("function", functions=root); a.set_ylim(0, top); a.set_yticks([0, 45, 180, 360, 720, 1800] if top > 900 else [0, 45, 180, 360, 720])


def single(od, tag, title, ids, s):
    Z = pd.read_parquet(od / "drawn_frames.parquet", filters=[("play", "in", ids)]); last = Z.frame.max(); n = len(ids); fig, ax = plt.subplots(6, n, figsize=(3.5 * n, 19), layout="constrained", height_ratios=(3, 1.3, 2, 1.7, 1.5, 1.2), squeeze=False)
    for j, i in enumerate(ids):
        d = Z[Z.play == i]; path(ax[0, j], d); ax[0, j].set_title(f"play {i}, player {d.player.iloc[0]}\nlines every 5 yd"); a = ax[:, j]; a[1].plot(d.frame, d.angle, color=BLUE, lw=1.6); a[1].set(ylim=(0, 180), yticks=range(0, 181, 45)); a[2].plot(d.frame, d[f"A|{s}"], color=BLUE, lw=1.8); rate_scale(a[2])
        for t in TOPS: a[2].axhline(t, color=ORANGE, lw=1, ls="--")
        for k in C_WAYS: v = d[f"{k}|{s}"]; a[3].plot(d.frame, v, color=WAY_COL[k], lw={C_WAYS[0]: 2.6, C_WAYS[1]: 1.8, C_WAYS[2]: 1.0}[k], label=k); a[3].plot(d.frame[v > 200], np.full((v > 200).sum(), 196), "^", ms=4, color=WAY_COL[k])
        a[3].set(ylim=(0, 200), yticks=(0, 50, 100, 150, 200))
        for k in (OWN, ALL): a[4].plot(d.frame, d[f"{k}|{s}"], color=D_COL[k], lw=1.6, label=k)
        a[4].set(ylim=(0, 100), yticks=(0, 25, 50, 75, 100)); a[5].plot(d.frame, d.speed, color=BLUE, lw=1.6); a[5].set(ylim=(0, np.ceil(Z.speed.max())), xlabel="frames since the snap")
        for b in a[1:]:
            b.set_xlim(-1, last + 1); b.tick_params(labelleft=j == 0, labelbottom=b is a[5])
            for k, v, q in zip(d.frame, d.speed, d.still):
                if q: b.axvspan(k - .5, k + .5, color=PINK, alpha=.6, lw=0)
                elif v < 1: b.axvspan(k - .5, k + .5, color=DARK if v < .5 else LIGHT, alpha=.55, lw=0)
    for r, t in enumerate(("path (his own way is to the right)\nsquare = snap, x = end", "angle, °", "A, deg/s (square-root scale)\ndashed = B's tops", "C, % of his own highest\ntriangle = over 200", "D, rank", "speed, yd/s")): ax[r, 0].set_ylabel(t)
    h, l = ax[3, 0].get_legend_handles_labels(); h2, l2 = ax[4, 0].get_legend_handles_labels(); fig.legend(h + h2, l + l2, loc="outside lower center", ncols=5, frameon=False); fig.suptitle(f"{title}. Rate: {s}{', standing still filled in' if s == 'filled' else ''}.\n{MARKS}", x=.01, ha="left"); save(fig, od / f"1_{tag}_{F_[s]}.png", 75)


def made(od):
    L = pd.read_csv(od / "made_up_lines.csv"); T = sorted(L.seconds.unique()); col = dict(zip(T, ("#0d366b", "#2a78d6", ORANGE, INK2))); rows = ("A", *(f"B, top {t}" for t in TOPS), "C, every frame", ALL); fig, ax = plt.subplots(len(rows) + 1, 2, figsize=(13, 19), layout="constrained", height_ratios=(2, *[1.3] * len(rows)))
    for j, v in enumerate((3, 6)):
        for T_, d in L[L.speed_ == v].groupby("seconds"):
            ax[0, j].plot(d.x, d.y, ".-", color=col[T_], lw=1.4, ms=5, label=f"90° in {T_:g} s")
            for i, k in enumerate(rows, 1): ax[i, j].plot(d.t, d[k], ".-", color=col[T_], lw=1.6)
            ax[1, j].plot(d.t, d["true"], color=col[T_], lw=.9, ls=":")
        ax[0, j].set_aspect("equal"); ax[0, j].set_title(f"steady {v} yd/s: the paths, yd")
        for i, k in enumerate(rows, 1): ax[i, j].set_ylabel(k + (", deg/s" if k[0] in "AB" else ", %" if k[0] == "C" else "")); ax[i, j].set_ylim(0, 320 if k[0] in "AB" else 105)
        ax[-1, j].set_xlabel("seconds since the turn started")
    ax[0, 0].legend(frameon=False); fig.suptitle("Made-up 90° turns. Dotted = the true rate. The other two ways of C look the same here, because he never goes under 1 yd/s or over 360 deg/s."); save(fig, od / "2_made_up_turns.png", 85)


def disagree(od, g, s):
    E = pd.read_csv(od / "disagree.csv").query("position == @g and filling == @s"); G = pd.read_csv(od / "disagree_groups.csv").query("position == @g and filling == @s"); Z = pd.read_parquet(od / "drawn_frames.parquet", filters=[("play", "in", E.play.tolist())]); fig, ax = plt.subplots(2, 6, figsize=(21, 9.6), layout="constrained")
    for i, k in enumerate(TWO):
        for b, n in enumerate((OWN, ALL)):
            c = G[(G.D == n) & (G.group == k)].iloc[0]; ids = E[(E.D == n) & (E.group == k)].play.tolist()
            for j in range(3):
                a = ax[i, 3 * b + j]
                if j >= len(ids): a.axis("off"); continue
                d = Z[Z.play == ids[j]].reset_index(drop=True); path(a, d); t = []
                for v, col, m in ((f"A|{s}", ORANGE, "o"), (f"{n}|{s}", INK, "D")): h = int(d[v].idxmax()); a.plot(d.x[h], d.y[h], m, ms=15 if m == "o" else 11, mfc="none", mec=col, mew=2.2); t.append((d[v][h], d.speed[h]))
                a.set_title((f"{n.upper()}: {k} ({c.plays} plays)\n" if j == 0 else "\n") + f"play {ids[j]}\nA {t[0][0]:.0f} deg/s at {t[0][1]:.1f} yd/s\nD {t[1][0]:.1f} at {t[1][1]:.1f} yd/s", fontsize=8.5, loc="left")
    fig.suptitle(f"{name(g)}, rate {s}: random plays where A and D disagree (seed 0). Orange ring = his highest A, black diamond = his highest D. Lines every 5 yd. {MARKS}"); save(fig, od / f"3_disagree_{g}_{F_[s]}.png", 75)


def against_speed(od, s):
    F = pd.read_parquet(od / "game_frames.parquet", columns=["play", "speed", *[f"{n}|{s}" for n in MID]]); P = pd.read_parquet(od / "plays.parquet", columns=["play", "position"]).set_index("play").position; g = P.reindex(F.play).to_numpy().astype(str); B = pd.read_csv(od / "by_speed.csv").query("filling == @s"); norm = LogNorm(1e-3, 5); fig, ax = plt.subplots(8, len(MID), figsize=(3.3 * len(MID), 24), sharex=True, sharey="col", layout="constrained"); v = F.speed.to_numpy(); xe = np.arange(0, 11.1, .25)
    for j, n in enumerate(MID):
        y = F[f"{n}|{s}"].to_numpy(float); ye = np.linspace(0, np.sqrt(900 if n == "A" else 380), 40) ** 2 if n[0] in "AB" else np.linspace(0, 200 if n == C_WAYS[1] else 100, 41)
        for i, p in enumerate((SIXN, *POS)):
            q = ((g != "LB") if i == 0 else g == p) & np.isfinite(y); w = pd.Series(g[q]).map(1 / pd.Series(g[q]).value_counts()).to_numpy(float); w = w / w.sum() * 100; h = np.histogram2d(v[q], np.minimum(y[q], ye[-1] + 1), (xe, ye), weights=w)[0]; a = ax[i, j]; m = a.pcolormesh(xe, ye, np.where(h > 0, np.clip(h, *(norm.vmin, norm.vmax)), np.nan).T, cmap=RAMP, norm=norm, rasterized=True)
            if n[0] in "AB": rate_scale(a, 900 if n == "A" else 380)
            b = B[(B.version == n) & (B.position == p)]
            for c, k in (("middle", "-"), ("75%", "--"), ("95%", ":")): a.plot(b["speed from, yd/s"] + .25, np.minimum(b[c], ye[-1]), k, color=ORANGE, lw=1.6, label=c)
            a.set_title((f"{n}\n" if i == 0 else "") + (name(p) if p in POS else "Six positions equally") + f", {max(0, 100 - h.sum()):.1f}% outside", fontsize=9)
    ax[0, 0].legend(frameon=False, loc="upper right"); fig.supxlabel("speed, yd/s", color=INK2); fig.colorbar(m, ax=ax, label="% of frames in each box (log scale)", shrink=.4); fig.suptitle(f"Each version against speed, all frames, {s}. A and B on a square-root scale. B at 180 and 720 are in by_speed.csv. D is flat against its own reference because of how it is made."); save(fig, od / f"4_against_speed_{F_[s]}.png", 65)


def by_frame(od, s):
    B = pd.read_csv(od / "by_frame.csv").query("filling == @s"); B = B[B["plays with a value"] >= LEAST]; V = ("B, top 360", OWN, ALL); fig, ax = plt.subplots(4, 7, figsize=(22, 12), sharex=True, sharey="row", layout="constrained", height_ratios=(3, 3, 3, 1.3))
    for j, p in enumerate(POS):
        for i, k in enumerate(V):
            d = B[(B.position == p) & (B.version == k)]; a = ax[i, j]; a.fill_between(d.frame, d["5%"], d["95%"], color="#cde2fb", lw=0, label="middle 90%"); a.fill_between(d.frame, d["25%"], d["75%"], color="#86b6ef", lw=0, label="middle 50%"); a.plot(d.frame, d["middle"], color="#0d366b", lw=2, label="middle value")
            if j == 0: a.set_ylabel(k + (", deg/s" if i == 0 else ", rank"))
        d = B[(B.position == p) & (B.version == V[0])]; ax[3, j].plot(d.frame, d["plays with a value"], color=INK2, lw=1.8); ax[3, j].set(yscale="log", xlabel="frames since the snap"); ax[0, j].set_title(name(p))
    ax[3, 0].set_ylabel("plays with a value"); ax[0, 6].legend(frameon=False); [ax[i, 0].set_ylim(0, 360 if i == 0 else 100) for i in range(3)]; fig.suptitle(f"By frame since the snap, {s}. Drawn while {LEAST} or more plays have a value"); save(fig, od / f"5_by_frame_{F_[s]}.png", 80)


def bars(a, y, t, col, label=None):
    a.hlines(y, t["5%"], t["95%"], color=col, lw=1.4, alpha=.6); a.hlines(y, t["25%"], t["75%"], color=col, lw=5, alpha=.75); a.plot(t["middle"], y, "o", color=INK, ms=4.5, zorder=3); a.plot([], [], color=col, lw=5, label=label)


def highest_games(od):
    H = pd.read_csv(od / "highest_games.csv"); V = ("A", *(f"B, top {t}" for t in TOPS), OWN, ALL); fig, ax = plt.subplots(1, 6, figsize=(24, 5.5), sharey=True, layout="constrained")
    for a, n in zip(ax, V):
        for k, (s, c) in enumerate(zip(STATES, (ORANGE, BLUE))): bars(a, np.arange(7) + (-.17, .17)[k], H[(H.version == n) & (H.filling == s)].set_index("position").loc[list(POS)], c, s)
        a.set_title(n); a.set(yticks=range(7)); a.set_yticklabels([name(p) for p in POS]); a.set_xlabel("deg/s (square-root scale)" if n[0] in "AB" else "rank")
        if n[0] in "AB": a.set_xscale("function", functions=root); a.set_xlim(0, 1000); a.set_xticks([0, 45, 180, 360, 720])
        else: a.set_xlim(60, 100.5)
    ax[0].invert_yaxis(); ax[0].legend(frameon=False, loc="upper left", fontsize=8); fig.suptitle("Each game play's highest value. Dot = middle, thick = middle 50%, thin = middle 90%"); save(fig, od / "6_highest_games.png", 85)


def highest_combine(od, s):
    H = pd.read_csv(od / "highest_combine.csv").query("filling == @s"); k = H[(H.version == "A") & (H.years == "all")].set_index("drill"); D = ["all reps", *k.drop("all reps").query("number >= 10").sort_values("middle").index]; V = ("A", *(f"B, top {t}" for t in TOPS), ALL); fig, ax = plt.subplots(1, 5, figsize=(25, 17), sharey=True, layout="constrained")
    for a, n in zip(ax, V):
        for j, (y, c) in enumerate(zip(YEARS, (BLUE, ORANGE))): t = H[(H.version == n) & (H.years == y) & (H.number >= 5)].set_index("drill").reindex(D); bars(a, np.arange(len(D)) + (-.17, .17)[j], t, c, y)
        a.set_title(n); a.set_xlabel("deg/s (square-root scale)" if n[0] in "AB" else "rank"); a.set(yticks=range(len(D)))
        if n[0] in "AB": a.set_xscale("function", functions=root); a.set_xlim(0, 1000); a.set_xticks([0, 45, 180, 360, 720])
        else: a.set_xlim(20, 101)
    ax[0].set_yticklabels([f"{d.replace('_', ' ').lower()} ({k.number[d]:,})" for d in D], fontsize=8); ax[0].set_ylim(len(D) - .4, -.6); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False); fig.suptitle(f"Each combine rep's highest value by drill, {s}. Drills with 10 or more reps, a year group drawn from 5 reps. D uses the game ranks for all positions"); save(fig, od / f"6_highest_combine_{F_[s]}.png", 70)


def fills(od):
    """Every filled stretch: how long, where in the play, and the turn it spreads out."""
    out = []
    for w, k in (("game", "play"), ("combine", "rep_id")):
        F = pd.read_parquet(od / f"{w}_frames.parquet", columns=[k, "frame", "speed", "standing_still", "A|as is", "A|filled"]); i = F[k].to_numpy(); q = F.standing_still.to_numpy(); new = np.r_[True, i[1:] != i[:-1]]; a = np.flatnonzero(q & (new | ~np.r_[False, q[:-1]])); b = np.flatnonzero(q & np.r_[new[1:] | ~q[1:], True]); n = b - a + 1; start, end = new[a], np.r_[new[1:], True][b]; mid = ~start & ~end; turn = np.where(n > 2, F["A|filled"].to_numpy()[(a + b) // 2] * (n + 1) / 10, np.nan)
        out.append({"data": w, "stretches": len(a), "middle length, frames": np.median(n), "longest": n.max(), "at the start, %": 100 * start.mean(), "at the end, %": 100 * (end & ~start).mean(), "in between": int(mid.sum()), "in between, turning over 90°": int((turn[mid] > 90).sum()), "in between, turning over 150°": int((turn[mid] > 150).sum()), "plays or reps with one over 90°": len(np.unique(i[a[mid & (turn > 90)]]))})
    pd.DataFrame(out).to_csv(od / "filled_stretches.csv", index=False, float_format="%.2f")


def draw(od):
    D = json.loads((od.parent / "turning/drawn_plays.json").read_text()); T = {"random": "6 random plays", "slow and go": "6 plays that slow down and go again"}
    jobs = [(against_speed, (od, s)) for s in STATES] + [(highest_combine, (od, s)) for s in STATES] + [(by_frame, (od, s)) for s in STATES] + [(made, (od,)), (highest_games, (od,))] + [(single, (od, f"{k.replace(' ', '_')}_{g}", f"{name(g)}: {T[k]}", D[k][g], s)) for k in D for g in POS for s in STATES] + [(single, (od, "extra_WR", "WR: plays 283 and 156309 (small hook at the end) and 90332 (long bend)", EXTRA, s)) for s in STATES] + [(disagree, (od, g, s)) for g in POS for s in STATES]
    with Pool(8) as pool:
        [j.get() for j in [pool.apply_async(f, a) for f, a in jobs]]


SUMMARY = """## What the plots show

**1. Do gradual and sudden come apart?** Made-up 90 degree turns, highest reading:

| Turn lasts | True rate | A | B, top 180 | C | D at 3 yd/s | D at 6 yd/s |
|:--|--:|--:|--:|--:|--:|--:|
| 0.3 s | 300 | 229 | 180 | 100 | 100 | 100 |
| 0.5 s | 180 | 174 | 174 | 100 | 100 | 100 |
| 1.0 s | 90 | 90 | 90 | 100 | 96 | 100 |
| 2.0 s | 45 | 45 | 45 | 100 | 77 | 92 |

- **In A they come apart,** and it reads the same at 3 and 6 yd/s. The 0.3 s turn loses 24% of its true rate (300 to 229). Using raw positions gives 275, so most of the loss is the smoothing. The 0.5 s turn loses 3%, the longer ones nothing.
- **B at 360 and 720 read the same as A here.** B at 180 almost can't tell 0.3 s from 0.5 s.
- **C can't tell them apart by its highest value.** Every turn is 100% of itself. Only how long it stays high differs.
- **D barely tells 0.3, 0.5 and 1.0 s apart.** They all sit near the top of the ranks. It does change with speed: the same 2 s turn reads 77 at 3 yd/s and 92 at 6 yd/s.

**On the three WR plays you named,** at the hook or the bend:

| Play | Speed there | A | D, own position | D, all positions |
|:--|--:|--:|--:|--:|
| 283, hook | 2.8 | 119 | 98 | 99 |
| 156309, hook | 1.2 | 102 | 83 | 80 |
| 90332, long bend | 7.0 | 44 | 92 | 95 |

- A puts both hooks well above the long bend. D puts the bend above one of the hooks, because 44 deg/s is unusual at 7 yd/s and 102 is less unusual at 1.2 yd/s.
- In C over every frame, the hooks read 84 and 14% and the bend 29%. The highest rate of all three plays is near the start, while he is standing still. With standing still filled in, all three read 100%.

**2. What sets a play's highest rate?** Mostly slow frames.

- As is, 45% of plays have their highest rate under 0.5 yd/s, 63% under 1 and 81% under 2 (six positions equally). 46% have it on a standing-still frame.
- With standing still filled in: 8, 34 and 67%. The middle highest falls from 200 to 134 deg/s.
- Middle highest by position, as is: WR 134, TE 138, DL 222, OL 232, DB 234, EDGE 245. Filled: 80, 94, 160, 147, 128, 163.
- The highest passes 360 in 28% of plays as is, and in 3% filled.

**3. Nearly straight plays still read high in most versions.**

- A and B at 360: middle highest 104, against 200 for all plays. Filled: 66 against 133.
- C over every frame: always 100, straight or not. Its average over the play is even higher on nearly straight plays (26 against 20%).
- D: middle highest 90, against 96. So a nearly straight play still has a moment that ranks near the top for its speed.

**4. How each version depends on speed**

- **A and B fall as speed goes up:** the middle goes from 80 deg/s under 0.5 yd/s to 14 at 6 yd/s, the 95% value from 652 to 48. B only cuts the top off, and at 360 that is almost all under 1 yd/s.
- **C falls less, but still falls:** 33% under 0.5 yd/s, 8% from 4 yd/s up (every frame). With the highest taken at 1 yd/s or faster, 5% of frames are over 100%, in 66% of plays, all of them slower frames.
- **D is flat against its own reference. That is how it is made, not a finding.** Against all positions it is not flat for single positions: OL goes from 57 when almost still to 31 at 6 yd/s, WR from 41 to 55.

**5. How steady is each version?** (0.5x noise, games)

- Per frame, the middle change is 3 to 6% of each version's own range: A and B 3%, C 3 to 5%, D 6%. Filling makes it a little smaller.
- Highest per play: A moves by 25 deg/s in the middle play, but by over 376 in the worst 5%. Filled: 7 and 101. B at 360: 8 and 209, filled 7 and 93. D: 1 rank and 6 to 8 ranks.
- C's highest is always 100, so what can move is the number it divides by. Over every frame, that is as shaky as A's highest. Over frames at 1 yd/s or faster it moves by 7 in the middle and 35 in the worst 5%.

**6. How much is already in path and speed?** Spread left inside a type, as is and filled:

| | Path, highest | Path, average | Speed, highest | Speed, average |
|:--|--:|--:|--:|--:|
| A | 70 / 81% | 46 / 52% | 61 / 61% | 55 / 56% |
| B, top 360 | 72 / 79% | 46 / 51% | 57 / 59% | 57 / 56% |
| C, every frame | 92 / 92% | 84 / 78% | 77 / 70% | 79 / 70% |
| D, own position | 97 / 95% | 68 / 71% | 70 / 71% | 70 / 69% |
| D, all positions | 96 / 94% | 69 / 73% | 68 / 70% | 68 / 67% |

- Shuffled types leave 98 to 99% everywhere. The average rate is the part the path types already hold the most of. All versions are in the last table.

**Other things in the plots**

- **Where A and D disagree (plot 3), as is:** high in A but not in D is mostly wobble or a turn on a very slow frame, often right at the snap. High in D but not in A is mostly a turn he makes while still moving, at about 2 to 7 yd/s in the plays I looked at.
- **By frame:** B peaks at about 3 s for EDGE, DL and OL. D peaks between about 2.5 and 3.5 s at every position except LB, which has no clear peak.
- **Combine:** with every frame, over half of all reps have a D of 99 or more somewhere, so its highest hardly separates the drills. A does: the middle highest goes from 72 (go route) to 868 deg/s (pass pro mirror).

## Read these with care

- **Filling in standing still also removes real stop-and-turns.** Of the 4,874 filled stretches in the middle of a game play, 4,130 hold a turn of over 90 degrees and 2,186 one of over 150. After filling, that turn is spread evenly over at least 0.6 s, so it can never read over 300 deg/s. Play 72982 goes from over 720 to about 260.
- **The path layer's rule catches frames where he is moving.** 49% of filled frames are at 0.5 yd/s or faster, and 12% at 1 or faster. Five frames within 0.25 yd also fits arriving at a spot and leaving it again. It touches 9.8% of game frames and 62% of plays (combine 8.2% and 45%). Most stretches (58%) are at the snap, where filling mainly removes wobble.
- **As is, wobble and real stop-and-turns look the same.** Both are fast changes of direction on very slow frames. No version here separates them.
- **D says "unusual at this speed", not "sudden".** A gentle bend at high speed can rank as high as a sharp turn.
- **D's highest is squeezed at the top.** Half of all plays lie between about 91 and 99, so small differences there decide the order.
- **C depends on one frame.** If that frame is wobble, every other value in the play is wrong by the same factor.
- **The top speed band is wide.** Everything from 9.5 yd/s up is one band (1,444 frames), so D is not flat inside it. No combine frame is faster than the fastest game frame (12.5 yd/s), but 4.5% are in that band, in 14.5% of reps.
- **Very fast turns are always read too low.** At 10 frames per second with this smoothing, nothing shorter than about 0.5 s keeps its true rate.
- **The last frame uses one step instead of two,** so it can read up to 1,800 deg/s, against 900 elsewhere. It sets the highest in 5% of plays.
- **2023-24 against 2025:** over all reps the highest A is close (middle 285 and 270), but single drills differ a lot (plot 6). I don't know why.
- **The made-up turns have a steady speed and an even rate.** Real turns usually slow down first.
- **LB has 2 players.** LB's own D ranks one player largely against himself.

## Small choices I made

- Standing still is found on smoothed positions since the snap, as in the path layer. If he is still at the snap, frames before it are not used and the first good direction is held. Two still stretches in a row are filled as one.
- Every position has the same total weight in D against all positions, not the same weight inside each speed band.
- Equal rates share the middle rank. Filled rates are ranked against filled rates, noisy ones against the reference without noise.
- C is blank if a play never turns. C at 1 yd/s or faster is blank in 12 games (six positions) and 2 reps that never get that fast.
- The made-up turns were started at 10 places between two frames. The table shows the average.
- In question 3, "nearly straight" uses total turning at 0.5 yd/s or faster, and the quarter is taken inside each position.
- Plot 3 is drawn for both D references, as is and filled, so no version is picked for you. Seed 0, different players where possible.
- A and B are drawn on a square-root scale, so slow and fast turns both show."""


def report(od):
    R = lambda n: pd.read_csv(od / f"{n}.csv"); pics = lambda n, s: ", ".join(f"[{g}]({n}_{g}_{F_[s]}.png)" for g in POS); two = lambda n: ", ".join(f"[{s}]({n}_{F_[s]}.png)" for s in STATES); pct = ["5%", "25%", "middle", "75%", "95%"]
    S, W, T, N, O, C, B, Z, L, G, H, K, D = [R(n) for n in ("standing_still", "filled_stretches", "made_up_turns", "what_sets_the_highest", "over_100", "combine_speeds", "by_speed", "noise", "overlap_types", "disagree_groups", "highest_games", "highest_combine", "nearly_straight")]; six = lambda t: t[t.position == SIXN].drop(columns="position")
    b = B[(B.position == SIXN) & B["speed from, yd/s"].isin([0, .5, 1, 2, 3, 4, 6, 8])]; b = pd.DataFrame([{"filling": s, "version": v} | {f"{x:g}": " / ".join(f"{t[c].iloc[0]:.0f}" for c in ("middle", "75%", "95%")) for x, t in q.groupby("speed from, yd/s")} for s in STATES for v in VERSIONS for q in [b[(b.filling == s) & (b.version == v)]]])
    d = K[(K.years != "all") & K.version.isin(["A", ALL])].pivot_table(index="drill", columns=["version", "filling", "years"], values="middle"); n = K[(K.version == "A") & (K.filling == "as is") & (K.years != "all")].pivot_table(index="drill", columns="years", values="number").reindex(columns=YEARS).fillna(0).astype(int); f = lambda i, *k: " / ".join("-" if (*k, y) not in d or pd.isna(d.loc[i, (*k, y)]) else f"{d.loc[i, (*k, y)]:.0f}" for y in YEARS)
    drill = pd.DataFrame([{"drill": i.replace("_", " ").lower(), "reps": f"{n.loc[i, YEARS[0]]} / {n.loc[i, YEARS[1]]}"} | {f"{v}, {s}": f(i, v, s) for v in ("A", ALL) for s in STATES} for i in n.sum(axis=1).sort_values(ascending=False).index])
    X = ["# Angle layer: a third look, at how sudden his turns are", "", "17,316 game plays and 5,307 combine reps, development players only. Look only: nothing was cut, typed, scored or removed. Settings: LOG.md, 2026-12-23. **LB has only 2 players.**", "",
         "- **A:** how fast his direction changes, in deg/s, left and right the same.", "- **B:** the same, but nothing goes over a top (180, 360 or 720).", "- **C:** % of his own highest on that play, with the highest found three ways: every frame, only frames at 1 yd/s or faster, and after topping out at 360.", "- **D:** where his rate ranks (0 to 100) among game frames at about the same speed, against his own position or all positions.", "- **As is / filled:** without and with direction filled in evenly where the path layer says he is standing still.", "", SUMMARY, "",
         "## Plots", "", *[f"1. Single plays, {s}: random {pics('1_random', s)}. Slow and go {pics('1_slow_and_go', s)}. [WR 283, 156309 and 90332](1_extra_WR_{F_[s]}.png)" for s in STATES], "2. [Made-up turns](2_made_up_turns.png)", *[f"3. Where A and D disagree, {s}: {pics('3_disagree', s)}" for s in STATES], f"4. Against speed: {two('4_against_speed')}", f"5. By frame since the snap: {two('5_by_frame')}", f"6. Highest per play: [games](6_highest_games.png). Combine by drill: {two('6_highest_combine')}", "",
         "## Tables", "", "**Standing still filled in**", "", md(S.drop(columns=["still, but no good frame", "no rate, as is", "no rate, filled"]), ".1f"), "", "**The filled stretches**", "", md(W, ".1f"), "", "**Made-up 90 degree turns** (average over 10 starting places)", "", md(T, ".1f"), "", "**What sets a play's highest rate** (A)", "", md(N, ".0f"), "",
         "**Nearly straight plays, middle values, six positions equally** (by position: `nearly_straight.csv`)", "", md(six(D)[["filling", "version", "what", "plays", "middle", "all: middle", "nearly straight plays above the middle of all, %"]].rename(columns={"middle": "nearly straight", "all: middle": "all plays"}), ".1f"), "", "**C over 100%** (highest taken at 1 yd/s or faster)", "", md(O, ".1f"), "",
         "**By speed, middle / 75% / 95%, six positions equally** (columns = from this speed, yd/s, 0.5 wide; by position: `by_speed.csv`)", "", md(b), "", "**Combine speeds against games**", "", md(C, ".1f"), "", "**Noise, six positions equally** (by position: `noise.csv`)", "", md(six(Z).drop(columns="number"), ".2f"), "", "**Highest per game play**", "", md(H[["filling", "version", "position", "number", *pct]], ".0f"), "",
         "**Highest per combine rep by drill, middle value, 2023-24 / 2025** (all versions and percentiles: `highest_combine.csv`)", "", md(drill), "", "**How many plays disagree** (plot 3)", "", md(G[["filling", "D", "position", "group", "plays", "of"]]), "", "**Inside the finished game segments: spread left inside a type**", "", md(L, ".1f"), ""]
    (od / "report.md").write_text("\n".join(X))


def main():
    od = out_dir(load_config(), "reports", "angle", "sudden"); fills(od)
    if "report" not in sys.argv: draw(od)
    report(od)


if __name__ == "__main__":
    main()
