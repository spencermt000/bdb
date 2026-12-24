"""Drawings and report of p1.wobble_run, from its saved numbers.

    .venv/bin/python -m p1.wobble_plots [report]       report = only the text
"""
import json
import sys
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from .angle import angle
from .angle_explore import past_north
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, POS, md, plt, save
from .turning_run import SIX, even
from .wobble import EDGES
from .wobble_run import ANGLES, DATA, SIXN, STEP

LEFT = dict(zip(STEP, np.r_[(EDGES[:-2] + EDGES[1:-1]) / 2, 10.25])); TOP, LOW = 180, .03
name = lambda p: f"{p} (2 players)" if p == "LB" else p


def by_speed(a, F, T, col, title):
    x, y = F.speed.to_numpy(float), np.clip(F[col].to_numpy(float), LOW, TOP); w = even(F.position.to_numpy().astype(str)); xb, yb = np.arange(0, 10.51, .125), np.geomspace(LOW, TOP, 90); H = np.histogram2d(np.minimum(x, 10.49), y, (xb, yb), weights=w)[0]; H = 100 * H / H.sum(); a.pcolormesh(xb, yb, np.where(H > 0, H, np.nan).T, cmap="Greys", norm=LogNorm(1e-4, .3), rasterized=True)
    t = T.assign(x=T["speed, yd/s"].map(LEFT))
    for q, s in (("middle", "-"), ("75%", "--"), ("95%", ":")): a.plot(t.x, np.maximum(t[f"{col}: {q}"], LOW), s, color=BLUE, lw=2.2, label=f"{col}: {q}")
    for m, c in (("0.5x", ORANGE), ("1x", "#b3261e")):
        for q, s in (("middle", "-"), ("95%", ":")): a.plot(t.x, np.maximum(t[f"wobble {m}: {q}"], LOW), s, color=c, lw=1.7, label=f"wobble alone, {m}: {q}")
    a.set(yscale="log", xlim=(0, 10.5), ylim=(LOW, TOP), title=title.replace("ours angle", "our angle")); a.set_yticks([.1, .3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"]); a.minorticks_off(); a.axvline(1, color=INK2, lw=.8)


def speed_page(a):
    od, w, page = a; F = pd.read_parquet(od / f"frames_{w}.parquet").dropna(subset=["ours"]); T = pd.read_csv(od / "change_by_speed.csv"); T = T[T.data == w]
    if page == "all": fig, ax = plt.subplots(1, 2, figsize=(15, 6.6), sharex=True, sharey=True, layout="constrained"); [by_speed(x, F[F.position != "LB"], T[T.position == SIXN], c, f"{c} angle") for x, c in zip(ax, ANGLES)]; ax = ax[None]
    else:
        fig, ax = plt.subplots(7, 2, figsize=(14, 30), sharex=True, sharey=True, layout="constrained")
        for r, p in enumerate(POS): [by_speed(ax[r, k], F[F.position == p], T[T.position == p], c, f"{name(p)}, {c} angle") for k, c in enumerate(ANGLES)]
    for x in ax[:, 0]: x.set_ylabel("change per frame, ° (x 10 = deg/s)")
    for x in ax[-1]: x.set_xlabel("speed at that frame, yd/s")
    h, l = ax[0, 0].get_legend_handles_labels(); l = [t.replace("ours: ", "real: ") for t in l]; fig.legend(h, l, loc="outside lower center", ncols=4, frameon=False); fig.suptitle(f"{w.capitalize()}, {'six positions equally' if page == 'all' else 'by position'}: size of the change of angle per frame, against speed. Darker = more frames. Log scale on y. Thin line = 1 yd/s."); save(fig, od / f"1_change_by_speed_{w}{'' if page == 'all' else '_positions'}.png", 75)


def gaps(od):
    T = pd.read_csv(od / "against_vendor.csv"); fig, ax = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for w, c in zip(DATA, (BLUE, ORANGE)):
        t = T[(T.data == w) & (T.position == SIXN)]; x = t["speed, yd/s"].map(LEFT)
        for a, k in zip(ax, ("angle", "change")): a.plot(x, t[f"{k} gap: middle"], color=c, lw=2, label=f"{w}: middle"); a.plot(x, t[f"{k} gap: 95%"], ":", color=c, lw=2, label=f"{w}: 95%")
        for y, s in ((15, "-"), (30, "--"), (90, ":")): ax[2].plot(x, t[f"angle gap: over {y}°, %"], s, color=c, lw=2, label=f"{w}: over {y}°")
    for a, t in zip(ax, ("gap between the two angles, °", "gap between their changes per frame, °", "% of frames where the angles are further apart than")): a.set(title=t, xlabel="speed, yd/s", xlim=(0, 6)); a.legend(frameon=False); a.set_ylim(0)
    save(fig, od / "2_against_vendor.png", 80)


def swings(a):
    od, k = a; fig, ax = plt.subplots(3, 4, figsize=(19, 14.5), layout="constrained", sharex=True, sharey=True); kinds = [(k, "real"), ("0.5x", "one clean turn, 0.5x noise")]
    for c, (w, (n, t)) in enumerate([(w, q) for w in DATA for q in kinds]):
        S = pd.read_parquet(od / f"slow_stretches_{w}.parquet"); S = S[S.before & S.after & (S.position != "LB")]
        for r, l in enumerate((.5, 1., 1.5)):
            s = S[(S.line == l)].dropna(subset=[f"inside {n}"]); x, y = s[f"lasting {n}"], s[f"inside {n}"]; b = ax[r, c]; b.fill_between([0, 180], [0, 180], [90, 270], color=INK2, alpha=.08, lw=0); b.plot([0, 180], [0, 180], color=INK, lw=1); b.plot([0, 180], [90, 270], "--", color=INK2, lw=1); o = y - x >= 90; b.plot(x, np.minimum(y, 540), "o", ms=2.6, color=BLUE, alpha=.35, mec="none"); b.plot(x[o], np.minimum(y[o], 540), "o", ms=3.6, color=ORANGE, mec="none"); b.set(xlim=(0, 181), ylim=(0, 545), xticks=range(0, 181, 30), yticks=range(0, 541, 90)); b.set_title(f"{w}, {t}\nunder {l:g} yd/s: {len(s):,} stretches, {o.sum()} over 90° extra", loc="left")
    for b in ax[:, 0]: b.set_ylabel("total turning inside, °")
    for b in ax[-1]: b.set_xlabel("lasting change, °")
    fig.suptitle(f"Slow stretches, {"our" if k == "ours" else k} angle: total turning inside against the lasting change. Solid line = he turned once. Orange, over the dashed line = over 90° extra.\nUnder the line = part of the turn was made just before or after the slow frames. Every stretch counts once here; totals over 540° are drawn at 540. LB left out."); save(fig, od / f"3_turning_against_lasting_{'ours' if k == 'ours' else 'vendor'}.png", 70)


def one_play(a):
    od, n, i = a; D = pd.read_parquet(od / "drawn.parquet", filters=[("what", "==", n), ("id", "==", i)]).sort_values("frame"); f, forty = D.frame.to_numpy(), n == "forty"; fig = plt.figure(figsize=(15, 9.5), layout="constrained"); gs = fig.add_gridspec(4, 2, width_ratios=(1.35, 1)); ax = [fig.add_subplot(gs[0, 0])]; ax += [fig.add_subplot(gs[r, 0], sharex=ax[0]) for r in (1, 2, 3)]; p = fig.add_subplot(gs[:, 1]); slow = D.speed.to_numpy() < 1
    for q in ax:
        q.fill_between(f, 0, 1, where=slow, step="mid", transform=q.get_xaxis_transform(), color=INK2, alpha=.16, lw=0); h = D.held.to_numpy()
        if h.any(): q.axvspan(-.5, h.nonzero()[0].max() + .5, facecolor="none", edgecolor=INK2, hatch="///", lw=0, alpha=.35)
    for d, c, t, l in (("vendor_", ORANGE, "vendor's", 1.6), ("", BLUE, "ours", 2.0)):
        z = D[f"{d}direction"]; ax[0].plot(*(past_north(f, z) if forty else (f, angle(z))), color=c, lw=l, label=t); ax[1].plot(f, D[f"{d}change"], color=c, lw=l); ax[2].plot(f, D[f"{d}total"], color=c, lw=l)
    ax[3].plot(f, D.speed, color=INK, lw=2); ax[3].axhline(1, color=INK2, lw=.8); ax[0].legend(frameon=False, loc="upper right", ncols=2)
    ax[0].set_ylabel("direction on the field, °" if forty else "angle, °\n(0 = his own way)"); ax[0].set_ylim((0, 360) if forty else (0, 180)); ax[0].set_yticks(range(0, 361, 90) if forty else range(0, 181, 45)); ax[1].set_ylabel("change per frame, °\n(plus = clockwise)"); ax[2].set_ylabel("running total, °"); ax[3].set_ylabel("speed, yd/s"); ax[3].set_ylim(0); ax[3].set_xlabel("frames since the first frame of the rep (0.1 s each)" if forty else "frames since the snap (0.1 s each)")
    for q in (ax[1], ax[2]):
        lo, hi = q.get_ylim(); m = (lo + hi) / 2; q.set_ylim(min(lo, m - 10), max(hi, m + 10)); q.axhline(0, color=INK2, lw=.8)
    p.plot(D.x, D.y, color=INK2, lw=.8, alpha=.6); s = p.scatter(D.x, D.y, c=D.speed, cmap="viridis", s=26, vmin=0, vmax=max(D.speed.max(), 2), zorder=3); lo = D[slow]; p.scatter(lo.x, lo.y, s=60, facecolor="none", edgecolor="#b3261e", lw=.9, zorder=2); p.plot(D.x.iloc[0], D.y.iloc[0], "s", ms=11, mfc="none", mec=INK, mew=1.6); p.set_aspect("equal", "datalim"); p.set(xlabel="yards", ylabel="yards", title="path, a dot per frame, ringed under 1 yd/s, square = start"); fig.colorbar(s, ax=p, orientation="horizontal", label="speed, yd/s", shrink=.7)
    k = "random forty rep" if forty else "random play" if n.endswith("random") else "random play with over 90° extra turning in a slow stretch"; fig.suptitle(f"{D.position.iloc[0]}, {'rep' if forty else 'play'} {i}: {k}. Shaded = under 1 yd/s. Striped = held at the snap, not counted."); save(fig, od / f"plays/{n.replace(' ', '_')}_{i}.png", 60)


SUMMARY = """# Angle layer: is wobble at low speed a real problem?

17,316 game plays and 5,344 combine reps, development players only. Frames held at the snap are out of every count. Positions count equally, LB apart (2 players in games). Nothing was cut, typed, fixed or changed. Where two numbers are given, games come first, then the combine.

## Plain answer

**For most plays, no. Under about 0.5 yd/s, yes: the angle of a single frame isn't reliable there, and it can go the wrong way around, which shifts the running total for the rest of the play. Our running total and the vendor's end far apart in about 1% of game plays and 3% of combine reps.**

- **Swinging around and coming back is rare.** I looked at slow stretches (under 1 yd/s) with fast running on both sides. Extra turning is over 90° in 4.4 and 1.3% of them. That is 127 game plays (0.8%) and 26 combine reps (0.5%).
- **Many of those aren't wobble.** In 69 of the 127 in games, he turned over 180° one way, like a small loop or going the long way around. The vendor's angle also shows over 90° extra in 98% of them (82% in the combine). The same stretches rebuilt with one clean turn and 0.5x noise give 0.3 and 0.4%, and with 1x noise 2.4 and 0.9%.
- **The bigger risk is which way around he turned.** When he stops and goes back, a tiny sideways drift decides between clockwise and counterclockwise. Our running total and the vendor's end over 180° apart in 0.9% of game plays (179) and 3.1% of combine reps (147; OL 6.1%). In all 179 game plays he dropped under 0.5 yd/s. WR play 12098 shows it.
- **By speed:** under 0.25 yd/s, our angle and the vendor's are over 30° apart in 27 and 36% of frames. From 0.25 to 0.5: 7 and 12%. From 0.5 to 0.75: 2 and 3%. Over 1 yd/s: at most 0.3%.
- **In games, real turning sits above the wobble lines at every speed.** From 0.25 to 0.5 yd/s, the middle change per frame is 13° in games. Wobble alone gives 4° at 0.5x and 8° at 1x. Under 0.25 yd/s it is 31° against 13 and 21°. In the combine it is the same up to about 8.5 yd/s. Above that, straight sprints turn no more than the noise lines, so 1x noise is too strong there.
- **Slow frames weigh a lot in the running total.** Under 1 yd/s are 8.5 and 6.3% of frames, but 28 and 32% of all turning. For OL it is 43 and 55%. Wobble alone would make about 27 and 18% of that slow turning at 0.5x noise, and 49 and 31% at 1x.

## What is shaky

- **The check for swings covers only some of the slow frames.** 17% of slow stretches in games and 28% in the combine have fast running on both sides. They hold 38 and 51% of the turning under 1 yd/s. The rest, like slow starts, ends of plays and long slow blocking, can't be checked this way.
- **The vendor's angle isn't an independent check.** It comes from the same tracking. Where both show a swing, the tracked position moved that way. It doesn't prove his body did.
- **When the two disagree, I can't tell which one is right.** The 0.9 and 3.1% count disagreements, not known mistakes. If both go the wrong way around, it isn't counted.
- **Small real steps and wobble look the same.** Shifting weight or getting pushed moves the tracked position. The noise model only has tracking noise.
- **The noise model is a guess at low speed.** Earlier, standing still showed wobble at 0.73x of it. That is between the two lines drawn here.
- **The wobble share of slow turning is rough.** It comes from straight runs at a steady speed. Wobble and real turning don't simply add up.
- **"Inside" leaves out part of the turn.** Many turns start or end at 1 to 2 yd/s, just outside the slow frames, so many points sit under the line. Counted from before to after, over 90° extra is 7.8 and 1.9%, against 0.5 and 0.5% for the rebuilt stretches at 0.5x and 3.9 and 1.1% at 1x.
- **The answer moves with the slow line.** Over 90° extra in games: 2.7% under 0.5 yd/s, 4.4% under 1, 5.8% under 1.5. In the combine: 1.1, 1.3 and 2.5%.
"""

SOURCE = """**What the data shows**

- **It matches neither exactly.** In games, the raw step from the frame before to the frame after, and our smoothing, are equally close (middle gap 0.4° over 4 yd/s, about 7° under 0.5). In the combine our smoothing is closer. Longer windows are not better in games.
- **Rounding the positions to 0.01 yd doesn't explain the gap.** It would give about 0.15° over 4 yd/s and 2.7° under 0.5.
- **In games it seems to look back in time a little.** It is closer to our angle one frame earlier than to one frame later. In the 2023-24 and 2025 combine together, that difference is small.
- **It is never blank, and it isn't held when he's still.** While he stands at the snap, it still changes by 6 and 8° per frame (middle), and it is exactly the same as the frame before in only 0.1% of frames. Even where the vendor's own speed is 0, it keeps changing.

**What I can't tell:** which positions the vendor used (perhaps finer ones than we have), how it smooths them, and why the direction still changes at speed 0.
"""

CHOICES = """- **Combine angle:** a drill has no own way, so drawings show direction on the field. Changes, gaps and totals are the same either way.
- **37 LB combine reps** aren't in the settled file. They went through the same code and are shown apart.
- **Change per frame** = the step from the frame before into this one, against this frame's speed. Steps that touch the snap hold are left out. So are steps that touch the few frames with no direction, in sections 1, 2 and 5.
- **Before and after** = the 3 frames in a row over 2 yd/s nearest to the slow stretch, averaged on the circle. Using the whole fast run inside that second changes the 4.4 and 1.3% to 4.5 and 1.4%.
- **Total inside** = the steps into, inside and out of the slow stretch.
- **Two slow stretches close together** each count, and can share the same fast frames.
- **Wobble alone:** straight runs from 0 to 12 yd/s, 40 per speed, random directions, grouped by the speed measured after noise and smoothing. Those with no direction are left out (36 and 20 frames).
- **Rebuilt stretches (added):** same speeds, straight in and straight out, with one turn of the real lasting size at the slowest frame.
- **"Swings around and comes back"** = over 90° extra. Also shown with a lasting change under 30°.
- **Log scale** for the size of change in the density plots. The last speed step is 10 and over.
- **Vendor when still:** nearly all standing still is in the snap hold, so that check uses those frames, in their own rows. They are in no other number.
- **Added after the first results:** the combine by year group, how much slow turning the swing check covers, the rounding row, where the running totals end, and how many swings went one way.
- **Drawn plays:** seed 0. LB has no play with over 90° extra, so 56 figures: 52 game plays and 4 forties."""


def report(od):
    t = lambda n: pd.read_csv(od / f"{n}.csv"); six = lambda d: d[d.position == SIXN].drop(columns="position"); m = lambda d, f=".1f": md(d, f); C, V, G, S, Y, H, U = (t(n) for n in ("change_by_speed", "against_vendor", "groups", "slow_stretches", "same_group", "how_common", "share_of_turning")); D = json.loads((od / "drawn_plays.json").read_text()); c1 = six(C)[[c for c in C if "75%" not in c and c != "position"]]
    main = G[(G.position == SIXN) & G.angle.isin([*ANGLES, "one clean turn, 0.5x noise", "one clean turn, 1x noise"])].drop(columns="position"); ex = [c for c in G if c.startswith("extra ") and c.endswith("°, %") and "turned" not in c]; la = [c for c in G if c.startswith("lasting ") and "extra" not in c]; ins = main[main["turning counted"] == "inside the slow stretch"].drop(columns="turning counted"); thr = main[main["turning counted"] != "inside the slow stretch"]; both = [c for c in G if c.startswith("lasting ") and "extra" in c]; g1 = G[(G["line, yd/s"] == 1) & (G.angle == "ours") & (G["turning counted"] == "inside the slow stretch") & (G.position != SIXN)]
    pics = lambda k: "\n".join(f"- {p}: " + ", ".join(f"[{i}](plays/{p}_{k}_{i}.png)" for i in D[f"{p} {k}"]) for p in POS if D[f"{p} {k}"])
    X = [SUMMARY, "## Choices that weren't in the request\n", CHOICES, "\n## Frames\n", m(t("counts")),
         "\n## 1. Change of angle against speed\n\n![](1_change_by_speed_games.png)\n\n![](1_change_by_speed_combine.png)\n\nBy position: [games](1_change_by_speed_games_positions.png), [combine](1_change_by_speed_combine_positions.png). Table in degrees per frame, times 10 for deg/s. All positions and the combine by year group: `change_by_speed.csv`. The two year groups give about the same numbers, so the rounded 2023-24 positions don't explain why the combine changes more.\n", m(c1),
         "\n## 2. Ours against the vendor's\n\n![](2_against_vendor.png)\n\nBy position: `against_vendor.csv`.\n", m(six(V)), "\n### Where does the vendor's dir come from?\n", SOURCE, m(t("vendor_source").query("data in ('games', 'combine')").drop(columns="frames"), ".2f"), "", m(t("vendor_still"), ".2f"),
         "\n### Where the running totals end\n\nGap between ours and the vendor's at the end of the play or rep. Lowest speed doesn't count the snap hold.\n", m(t("running_total_end")),
         "\n## 3. Does the change last?\n\n**How many slow stretches qualify**\n", m(S[S.position.isin([SIXN, "LB"])]), "\n![](3_turning_against_lasting_ours.png)\n\n[The same with the vendor's angle](3_turning_against_lasting_vendor.png)\n\n**Turning inside the slow stretch**\n", m(ins[["data", "line, yd/s", "angle", "stretches", *la, *ex]]), "\n**Both groups together,** under 1 yd/s, % of stretches\n", m(ins[(ins["line, yd/s"] == 1)][["data", "angle", *both]]), "\n**By position,** ours, under 1 yd/s\n", m(g1[["data", "position", "stretches", *la, *ex]]), "\n**Turning from before to after,** the slow stretch and the frames beside it\n", m(thr[["data", "line, yd/s", "angle", "stretches", *ex]]), "\n**Stretches with over 90° extra, under 1 yd/s:** loop or back and forth?\n", m(t("one_way")), "\n**Do ours and the vendor's give the same group?** All pairs of groups: `same_group.csv`.\n", m(Y[Y.position.isin([SIXN, "LB"])][[c for c in Y if "vendor's under" not in c and "vendor's 30" not in c and not c.startswith("ours ")]]),
         "\n## 4. Single plays\n\n**4 random plays**\n", pics("random"), "\n**4 random plays with over 90° extra turning in a slow stretch** (LB has none)\n", pics("swing"), "\n**4 random forties:** " + ", ".join(f"[{i}](plays/forty_{i}.png)" for i in D["forty"]) + "\n\nThe forties barely turn once he is moving. In three of the four, most of the turning is in the first 10 frames. In rep 2160 ours turns 79° in all and the vendor's 26°.",
         "\n## 5. How big is it?\n\n**Frames and plays with each kind of slow stretch**\n", m(H[H.position == SIXN].drop(columns="position"), ".2f"), "\n**Over 90° extra under 1 yd/s, by position**\n", m(H[(H["line, yd/s"] == 1) & (H["slow stretches with"] == "extra over 90°")].drop(columns=["line, yd/s", "slow stretches with"]), ".2f"), "\n**Share of all turning, without sign, by speed**\n", m(U[[c for c in U if "wobble" not in c and "same" not in c]]), "\n**What wobble alone would make,** as % of our turning at the same speeds\n", m(U[["data", "position", *[c for c in U if "wobble" in c or "same" in c]]]), "\nCode: `p1/wobble.py`, `p1/wobble_run.py`, `p1/wobble_plots.py`. Tests: `tests/test_wobble.py`."]
    (od / "report.md").write_text("\n".join(X) + "\n")


def go(a):
    return a[0](a[1])


def main():
    od = out_dir(load_config(), "reports", "angle", "turns", "wobble")
    if "report" not in sys.argv:
        (od / "plays").mkdir(exist_ok=True); D = json.loads((od / "drawn_plays.json").read_text())
        with Pool(8) as pool: pool.map(go, [(speed_page, (od, w, p)) for w in DATA for p in ("all", "positions")] + [(gaps, od)] + [(swings, (od, k)) for k in ANGLES] + [(one_play, (od, n, i)) for n, v in D.items() for i in v], chunksize=1)
    report(od)


if __name__ == "__main__":
    main()
