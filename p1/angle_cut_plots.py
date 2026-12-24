"""Drawings and report of p1.angle_cut_run, from its saved numbers.

    .venv/bin/python -m p1.angle_cut_plots [report]       report = only the text
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from .angle import WIDTH
from .angle_cut import LEVELS, UNIT, WAYS
from .angle_cut_run import FOUR, NAMED
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, POS, md, name, plt, save
from .turning_run import YEARS

PINK, LIGHT = "#f3b9cf", "#dddbd3"
root = (lambda v: np.sqrt(np.maximum(v, 0)), lambda v: np.asarray(v) ** 2)
KIND = {"random": "random play", "slow and go": "slows down and goes again", "named": "named by the user"}


def box(a, x, y, least=6):
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2; h = max(np.ptp(x), np.ptp(y), least) / 2 * 1.12; step = 5 if h < 25 else 10
    a.set(xlim=(cx - h, cx + h), ylim=(cy - h, cy + h), xticks=np.arange(np.ceil((cx - h) / step) * step, cx + h, step), yticks=np.arange(np.ceil((cy - h) / step) * step, cy + h, step)); a.set_aspect("equal"); a.tick_params(labelbottom=False, labelleft=False, length=0)
    for s in (0, WIDTH):
        if cy - h < s < cy + h: a.axhline(s, color=INK2, lw=2)


def page(d, cuts, lines, level, title, game):
    """One play or rep: a row per way; path, angle (or direction), rate, speed."""
    fig, ax = plt.subplots(3, 4, figsize=(17, 11), layout="constrained", width_ratios=(1.15, 1.4, 1.4, 1.4)); f = d.frame.to_numpy(); n = len(d); side = np.sign(np.r_[0, np.diff(d.turned)])
    for w in range(3):
        c = cuts[w]; e = np.r_[0, c, n - 1].astype(int); a = ax[w]
        for i, (p, q) in enumerate(zip(e, e[1:])): a[0].plot(d.x[p:q + 1], d.y[p:q + 1], color=(BLUE, ORANGE)[i % 2], lw=2.4)
        a[0].plot(d.x.iloc[c], d.y.iloc[c], "o", ms=8, mfc="white", mec=INK, mew=1.6); a[0].plot(d.x.iloc[0], d.y.iloc[0], "s", ms=8, mfc="none", mec=INK, mew=1.5); a[0].plot(d.x.iloc[-1], d.y.iloc[-1], "x", ms=8, color=INK, mew=2); box(a[0], d.x, d.y)
        v = d.angle if game else d.direction.mask(d.direction.diff().abs() > 180); a[1].plot(f, v, color=BLUE, lw=1.6, marker="." if not game else None, ms=3); a[1].set(ylim=(0, 180 if game else 360), yticks=range(0, 181, 45) if game else range(0, 361, 90))
        for s, col, t in ((1, "#1b7f79", "turning clockwise"), (-1, "#8a4fa3", "turning the other way")): a[2].plot(f, np.where((side == s) | (np.r_[side[1:], 0] == s), d.rate, np.nan), color=col, lw=1.8, label=t)
        a[2].set_yscale("function", functions=root); a[2].set(ylim=(0, 380), yticks=[0, 15, 45, 90, 180, 360])
        if w == 1: a[2].axhline(lines[w], color=INK2, lw=1, ls="--")
        a[3].plot(f, d.speed, color=BLUE, lw=1.6); a[3].set_ylim(0, max(4, np.ceil(d.speed.max())))
        for b in a[1:]:
            b.set_xlim(-1, n)
            for q, col in ((d.held, LIGHT), (d.still, PINK)):
                for k in f[q]: b.axvspan(k - .5, k + .5, color=col, alpha=.7, lw=0)
            for k in c: b.axvline(k, color=INK, lw=1.4)
        a[0].set_ylabel(f"{WAYS[w]}\nline {lines[w]:g} {UNIT[w]}, {len(c)} cut{'s' if len(c) != 1 else ''}", fontsize=11)
    for b, t in zip(ax[0], ("path (his own way is to the right)" if game else "path on the field (x to the right, y up)", "angle, ° (0 = the way his side goes)" if game else "direction, ° (0 = +y, 90 = +x)", "rate, deg/s (square-root scale)", "speed, yd/s")): b.set_title(t)
    ax[0, 2].legend(frameon=False, fontsize=8, loc="upper right"); [b.set_xlabel("frames since the snap" if game else "frames since the rep's first frame") for b in ax[2, 1:]]
    fig.suptitle(f"{title}\nLines average {level} cut{'s' if level > 1 else ''} per game play. Circles and black lines = cuts, square = start, x = end. Gray = standing still at the start (direction held), pink = later standing still.", x=.01, ha="left", fontsize=11); return fig


def pages(a):
    od, what, tag, L, items = a; key = "play" if what == "games" else "rep_id"; ids = [i for i, _ in items]; Z = pd.read_parquet(od / f"curves_{what}.parquet", filters=[(key, "in", ids)]); C = pd.read_parquet(od / f"cuts_{what}.parquet", filters=[("id", "in", ids)]); lines = [json.loads((od / "lines.json").read_text())[f"{w}, {L}"] for w in WAYS]
    xy = pd.read_parquet(od / "drawn_xy.parquet", filters=[("play", "in", ids)]) if what == "games" else None
    with PdfPages(od / f"{tag}_{L}.pdf") as pdf:
        for i, t in items:
            d = Z[Z[key] == i].reset_index(drop=True)
            if xy is not None: q = xy[xy.play == i]; assert len(q) == len(d); d["x"], d["y"] = q.x.to_numpy(), q.y.to_numpy()
            fig = page(d, [np.sort(C[(C.id == i) & (C.way == w + 1) & (C.level == L)].cut_frame.to_numpy()) for w in range(3)], lines, L, t, what == "games"); pdf.savefig(fig, dpi=80)
            if i in NAMED and what == "games": fig.savefig(od / f"play_{i}_{L}.png", dpi=75)
            plt.close(fig)


def by_line(od):
    T, S = pd.read_csv(od / "cuts_by_line.csv"), json.loads((od / "lines.json").read_text()); fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True, layout="constrained")
    for a, w, u in zip(ax, WAYS, UNIT):
        t = T[T.way == w]; a.plot(t.line, t["cuts per play"], ".-", color=BLUE); a.set_title(w); a.set_xlabel(f"line, {u}"); a.set_xscale("log")
        for l in LEVELS: a.axhline(l, color=INK2, lw=.8, ls=":"); a.plot(S[f"{w}, {l}"], l, "o", ms=9, mfc="none", mec=ORANGE, mew=2.2); a.annotate(f"{S[f'{w}, {l}']:g}", (S[f"{w}, {l}"], l), xytext=(8, 6), textcoords="offset points", color=INK)
    ax[0].set_ylabel("cuts per game play\n(six positions equally)"); ax[0].set_ylim(0, None); save(fig, od / "cuts_by_line.png", 90)


def recorded(a):
    od, k, D = a; T = json.loads((od / "drawn.json").read_text())["recorded"]; W = pd.read_csv(od / "recorded.csv").set_index(["drill", "years"]); ids = sum((T.get(f"{d}|{y}", []) for d in D for y in YEARS), []); Z = pd.read_parquet(od / "curves_combine.parquet", columns=["rep_id", "x", "y"], filters=[("rep_id", "in", ids)]); fig, ax = plt.subplots(3, 4, figsize=(20, 15.5), layout="constrained")
    for j, d in enumerate(D):
        q = Z[Z.rep_id.isin(sum((T.get(f"{d}|{y}", []) for y in YEARS), []))]
        for m, y in enumerate(YEARS):
            a = ax[j // 2, 2 * (j % 2) + m]
            if (d, y) not in W.index: a.axis("off"); a.set_title(f"{d.replace('_', ' ').lower()}\n{y}: no reps", fontsize=9); continue
            for n, i in enumerate(T[f"{d}|{y}"]):
                z = q[q.rep_id == i]; col = plt.cm.tab10(n); a.plot(z.x, z.y, color=col, lw=1.3); a.plot(z.x.iloc[0], z.y.iloc[0], "s", ms=6, color=col); a.plot(z.x.iloc[-1], z.y.iloc[-1], "x", ms=6, color=col)
            box(a, q.x, q.y); a.tick_params(labelbottom=True, labelleft=True, labelsize=7); w = W.loc[(d, y)]; g = lambda t: ", ".join(f"{c} {int(w[f'{t}, {c}'])}" for c in FOUR if w[f"{t}, {c}"]); a.set_title(f"{d.replace('_', ' ').lower()}\n{y}: {int(w.reps)} reps. First yard: {g('first 1 yd')}\nFarthest: {g('farthest')}", fontsize=8.5)
    for a in ax.ravel()[2 * len(D):]: a.axis("off")
    fig.suptitle("10 random reps per drill and year group, as recorded: x to the right, y up, in yards. Square = start, x = end. Thick lines = sidelines. Numbers = how many of all reps go each way."); save(fig, od / f"recorded_{k:02d}.png", 65)


def drills(od):
    return np.array_split(sorted(pd.read_csv(od / "recorded.csv").drill.unique()), 10)


def draw(od):
    D = json.loads((od / "drawn.json").read_text()); jobs = []
    for L in LEVELS:
        for g in POS: jobs.append((od, "games", f"plays_{g}", L, [(i, f"{name(g)}, play {i}: {KIND[k]}") for k in KIND for i in D[k].get(g, [])]))
        jobs.append((od, "combine", "drills", L, [(i, f"{d.replace('_', ' ').lower()}, rep {i}") for d, v in D["reps"].items() for i in v]))
    with Pool(9) as pool:
        a, b = pool.map_async(pages, jobs, chunksize=1), pool.map_async(recorded, [(od, k + 1, list(d)) for k, d in enumerate(drills(od))], chunksize=1); a.get(); b.get()
    by_line(od)


SUMMARY = """## What it shows

The lines that came out, set on game plays with six positions counted equally:

| Way | 1 cut per play | 2 cuts per play | What the line means |
|:--|--:|--:|:--|
| 1. one turn per piece | 32.6 deg/s | 13.2 deg/s | how far the rate has to rise on both sides of the low point |
| 2. straight and turning apart | 134 deg/s | 62.7 deg/s | the rate that counts as turning |
| 3. turning one way | 11.26 degrees | 0.65 degrees | how far he has to turn back before it counts |

- **They cut in different places.** Ways 1 and 3 mostly cut where he is moving and hardly turning (middle speed 3.1 to 3.5 yd/s, middle rate about 2 deg/s). Way 2 cuts on the edges of fast turns, which are mostly slow moments: at 1 cut per play, 45% of its cuts are on a standing-still frame, against 9% for the other two.
- **Way 2 spreads its cuts unevenly.** At 1 cut per play, 54% of plays get none (WR 74%, OL 39%). For ways 1 and 3 it is 35%. At 2 cuts: 23% for way 2, 9% for way 1 and 11% for way 3.
- **Way 2 makes many very short pieces.** At 1 cut per play, 40% of its finished pieces are 3 or 4 frames long, because a fast turn is over quickly. Ways 1 and 3: 4% and 1%. At 2 cuts: 13, 5 and 9%.
- **Middle finished piece, in frames:** 19, 7 and 19 for ways 1, 2 and 3 at 1 cut, and 15, 10 and 13 at 2 cuts.
- **Way 3 at 2 cuts per play sits almost at its limit.** With no line at all it would make about 2.1. The forty, a straight run, gets 1.9 cuts per rep there, and none at the coarser line. Ways 1 and 2 give it 0.1 and 0.3.
- **The three WR plays you named.** Hook in 283: way 3 cuts just before it at both levels, way 1 only at 2 cuts per play, way 2 cuts inside it at 2. Hook in 156309: at 1 cut per play only way 3 cuts at all, well before the hook. At 2, way 2 cuts on both sides of it and way 3 just before it. Long bend in 90332: no way cuts the bend. Way 3 at 2 makes two cuts near the start, for a turn back of about a degree.

**Does noise move the cuts?** Games, share of cuts that come back within 2 frames, random cuts in brackets:

| Way | Cuts per play | 0.5x noise | 1x noise | Cuts per play with 0.5x / 1x |
|:--|--:|--:|--:|--:|
| 1 | 1 | 75% (19) | 70% (25) | 1.3 / 2.0 |
| 2 | 1 | 94% (19) | 89% (19) | 1.0 / 1.0 |
| 3 | 1 | 92% (17) | 85% (19) | 1.1 / 1.3 |
| 1 | 2 | 82% (30) | 81% (42) | 2.8 / 4.2 |
| 2 | 2 | 94% (27) | 90% (28) | 2.1 / 2.2 |
| 3 | 2 | 89% (27) | 83% (31) | 2.3 / 2.9 |

- Noise adds many new cuts in way 1 (twice as many at 1x), some in way 3 and almost none in way 2.
- The combine gives about the same picture. With the same lines it has more cuts per rep than games in every case (1.2 to 3.0).

**Are the cuts new, next to speed and path?** Share within 2 frames, random cuts in brackets:

| Way | Cuts per play | Near a speed cut | Near a path cut |
|:--|--:|--:|--:|
| 1 | 1 | 25% (23) | 12% (12) |
| 2 | 1 | 68% (26) | 31% (12) |
| 3 | 1 | 23% (22) | 11% (10) |
| 1 | 2 | 22% (22) | 10% (11) |
| 2 | 2 | 22% (24) | 23% (12) |
| 3 | 2 | 20% (21) | 8% (10) |

- Ways 1 and 3 land near speed and path cuts about as often as random cuts do.
- Way 2 at 1 cut per play often lands where speed is cut: he slows down, turns fast and goes again. At 2 cuts per play that is gone, because the cuts move out to the edges of the turn, more than 2 frames from the slowest point.

**Which way were the drills recorded?** (drills under their original names, 2023-24 and 2025 apart: 99 groups)

- **In 69 of the 99 groups, 90% or more of the reps have their farthest point the same way** (nearest of +x, -x, +y, -y). Most routes go toward +x.
- **Some drills clearly run both ways:** gauntlet (221 reps toward +y, 117 toward -y), pass rush (95 and 97), line drill (80 toward +x, 95 toward -x, both names together), back pedal and 90 degree break (47 and 53), front start wave (50 and 43).
- **Out-and-back drills can't be read from the farthest point.** The short shuttle has 100 reps toward +x and 81 toward -x, but it goes both ways inside every rep, so the farthest point only says which side went a bit farther. The three cone splits between +x and -y because its farthest point is a corner. The first yard may say more there: 121 of 183 shuttle reps start toward +x and 44 toward -x.
- **Starting toward one side is not the same as facing it.** Drills called back pedal start toward +x and mostly end there too. Direction from x and y can't show whether he is facing forward or backward.
- **2025 mostly matches 2023-24.** The usual starting spot moved by over 3 yd in 6 drills: line drill (34 yd), over shoulder adjust (16), wheel route, corner route, run and club, and gauntlet (4.7 to 5.8 each).

## What's shaky

- **Turns near half a circle can go either way.** The shortest way around then has no clear side, and way 3 depends on the side. In the short shuttle, two such turns in opposite directions give one cut somewhere between them, and two the same way give none, so the same drill can be cut differently.
- **Way 1's cut can sit anywhere on a long straight stretch.** Between two turns the rate is low for many frames, and noise decides which one is lowest. That is a likely reason fewer of its cuts come back.
- **Way 2 has two possible lines for each level** (about 2 or 134 deg/s for 1 cut, about 5 or 62.7 for 2). I used the high one, see the choices below. At 134 deg/s, "straight" includes every normal bend.
- **Averages are the same, plays are not.** At the same average, way 2 gives many plays nothing and others several cuts.
- **Random cuts are spread evenly over the play.** Real cuts are not, so part of any difference from random is only about when in the play cuts happen.
- **The rate as cut is topped out at 360.** Two very fast turns next to each other can look like one (8,000 game frames, 0.8%).
- **Later standing-still stretches are unchanged,** as you decided, so wobble there can still make cuts. 30% of game plays have one.
- **The 2023-24 combine positions look rounded.** Way 3 at 2 cuts per play gives 2.7 cuts per rep there and 2.3 in 2025. The noise model doesn't include that rounding.
- **LB has 2 players.**

## Settings marked (P), used as you wrote them

- The three ways of cutting.
- Lines set to average 1, then 2, cuts per game play, positions counted equally, and the same lines for the combine.
- Pieces of at least 3 frames.
- Frames with no direction are filled in evenly and marked (9 in games, 104 in the combine, outside the stretches held at the snap).

## Other small choices I made

- **Way 2's high line.** The low ones call nearly everything turning and let small wiggles make cuts.
- **Too close:** ways 2 and 3 drop both cuts, smallest change first, as the speed cuts do. Way 1 keeps the lower low point. A cut under 3 frames from the start or end goes.
- Way 2 cuts at the first frame on the new side of the line.
- An exact half turn takes the side he was last turning to, else the side he turns to next, so a mirrored path gets the same cuts.
- For combine reps, the first frame counts as the snap for the standing-still hold.
- Drill drawings show direction on the field, because angle isn't settled there. The 5 random drills came from those with 3 or more reps, seed 0.
- The recording check uses the original drill names, because the merged ones join left and right versions. The first yard uses the path layer's yards, so standing still adds nothing.
- Random cuts: 200 draws per play, 3 frames apart. For noise, as many as the noisy play has. 37 LB combine reps are not in the 5,307."""


def report(od):
    R = lambda n: pd.read_csv(od / f"{n}.csv"); A, N, O, M, W = [R(n) for n in ("cuts_per_play", "noise", "near_speed_and_path_cuts", "marked_frames", "recorded")]; short = lambda t: t.assign(way=t.way.str[0]); A, N, O = short(A), short(N), short(O); p = A[A.by != "drill"].drop(columns="by")
    d = A[A.by == "drill"].assign(k=lambda t: "way " + t.way + ", " + t.level.astype(str)); n = d.groupby("group")["plays or reps"].first(); c = d.pivot(index="group", columns="k", values="cuts each"); z = d.pivot(index="group", columns="k", values="no cuts, %"); c = pd.DataFrame({"drill": [i.replace("_", " ").lower() for i in c.index], "reps": n.to_numpy()} | {k: [f"{a:.1f} ({b:.0f}%)" for a, b in zip(c[k], z[k])] for k in c}).sort_values("reps", ascending=False)
    w = W.assign(drill=W.drill.str.replace("_", " ").str.lower()); g = lambda t: [", ".join(f"{x} {int(r[f'{t}, {x}'])}" for x in (*FOUR, "none") if r[f"{t}, {x}"]) for _, r in w.iterrows()]; w = pd.DataFrame({"drill": w.drill, "years": w.years, "reps": w.reps, "start x (5 to 95%)": [f"{a:.0f} ({b:.0f} to {e:.0f})" for a, b, e in zip(w["start x: middle"], w["start x: 5%"], w["start x: 95%"])], "start y (5 to 95%)": [f"{a:.0f} ({b:.0f} to {e:.0f})" for a, b, e in zip(w["start y: middle"], w["start y: 5%"], w["start y: 95%"])], "first yard goes": g("first 1 yd"), "farthest point is": g("farthest")})
    pdf = lambda t: ", ".join(f"[{x}]({t}_{x}_{{}}.pdf)" for x in POS)
    X = ["# Angle layer v1.0, part 1: where to cut", "", "17,316 game plays and 5,307 combine reps, development players only. Three ways of cutting, each at two levels. Nothing is picked, no types are made. Settings: LOG.md, 2026-12-23.", "", SUMMARY, "",
         "## Drawings", "", "One page per play: a row per way, with path, angle, rate and speed, and the cuts marked.", "", *[f"- **{l} cut{'s' if l > 1 else ''} per play:** {pdf('plays').replace('{}', str(l))}, [drills](drills_{l}.pdf). WR " + ", ".join(f"[{i}](play_{i}_{l}.png)" for i in NAMED) for l in LEVELS], "- [Cuts per play for every line](cuts_by_line.png)", "- Drills as recorded, 10 random reps each, in alphabetical order: " + ", ".join(f"[{k}](recorded_{k:02d}.png)" for k in range(1, 11)), "",
         "## Tables", "", "**Cuts and pieces** (lengths in frames, finished pieces only, last pieces beside them)", "", md(p, ".1f"), "", "**Cuts per rep by drill, and share of reps with none** (columns: way, then cuts per game play; piece lengths by drill: `cuts_per_play.csv`)", "", md(c), "", "**Noise**", "", md(N, ".1f"), "", "**Within 2 frames of a speed cut or a path cut**", "", md(O, ".1f"), "", "**Marked frames**", "", md(M, ".1f"), "",
         "**How each drill was recorded** (yards; directions = nearest of four ways on the field; averages in `recorded.csv`, every rep in `recorded.parquet`)", "", md(w), ""]
    (od / "report.md").write_text("\n".join(X))


def main():
    od = out_dir(load_config(), "reports", "angle", "v1", "part1")
    if "report" not in sys.argv: draw(od)
    report(od)


if __name__ == "__main__":
    main()
