"""Plots and report of p1.turning_run, from its saved numbers.

    .venv/bin/python -m p1.turning_plots [report]       report = only the text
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
from .turning import VERSIONS
from .turning_run import BAND_NAMES, FILE, GROUPS, SIX, YEARS

COL = {"every frame": ORANGE, "0.5 yd/s or faster": BLUE, "1 yd/s or faster": INK}
LW = {"every frame": 2.6, "0.5 yd/s or faster": 1.8, "1 yd/s or faster": 1.0}
DARK, LIGHT = "#8d8b84", "#dddbd3"                          # under 0.5 yd/s, 0.5 to 1 yd/s
SLOW_TEXT = "Dark gray = under 0.5 yd/s, light gray = 0.5 to 1 yd/s."


def path(a, d, ms=5):
    a.plot(d.x, d.y, color=BLUE, lw=1.6)
    for q, c in (((d.speed >= .5) & (d.speed < 1), LIGHT), (d.speed < .5, DARK)): a.plot(d.x[q], d.y[q], "o", ms=ms, mfc=c, mec=INK2, mew=.5)
    a.plot(d.x.iloc[0], d.y.iloc[0], "s", ms=ms + 3, mfc="none", mec=INK, mew=1.4); a.plot(d.x.iloc[-1], d.y.iloc[-1], "x", ms=ms + 2, color=INK, mew=1.8)
    cx, cy = (d.x.min() + d.x.max()) / 2, (d.y.min() + d.y.max()) / 2; h = max(np.ptp(d.x), np.ptp(d.y), 6) / 2 * 1.12
    a.set(xlim=(cx - h, cx + h), ylim=(cy - h, cy + h), xticks=np.arange(np.ceil((cx - h) / 5) * 5, cx + h, 5), yticks=np.arange(np.ceil((cy - h) / 5) * 5, cy + h, 5)); a.set_aspect("equal"); a.tick_params(labelbottom=False, labelleft=False, length=0)
    for s in (0, WIDTH):
        if cy - h < s < cy + h: a.axhline(s, color=INK2, lw=2)


def single(od, kind, g, ids):
    Z = pd.read_parquet(od / "drawn_frames.parquet", filters=[("play", "in", ids)]); rows = (("total_running", "running total, °"), ("net_running", "running net, °"), ("total_last_0.5_s", "total, last 0.5 s, °"), ("net_last_0.5_s", "net, last 0.5 s, °")); last = Z.frame.max()
    fig, ax = plt.subplots(7, 6, figsize=(21, 21), layout="constrained", height_ratios=(3, 1.5, 1.5, 1.5, 1.3, 1.3, 1.3)); top = {c: max(Z[f"{c}|{n}"].max() for n in VERSIONS) for c, _ in rows}
    for j, i in enumerate(ids):
        d = Z[Z.play == i]; path(ax[0, j], d); ax[0, j].set_title(f"play {i}, player {d.player.iloc[0]}\nlines every 5 yd"); ax[1, j].plot(d.frame, d.angle, color=BLUE, lw=1.6); ax[1, j].set(ylim=(0, 180), yticks=range(0, 181, 45)); ax[6, j].plot(d.frame, d.speed, color=BLUE, lw=1.6); ax[6, j].set(ylim=(0, np.ceil(Z.speed.max())), xlabel="frames since the snap")
        for r, (c, _) in enumerate(rows, 2):
            for n in VERSIONS: ax[r, j].plot(d.frame, d[f"{c}|{n}"], color=COL[n], lw=LW[n], label=n)
            m = max(top[c] if r > 3 else max(top["total_running"], 1), 1); ax[r, j].set_ylim(0, m * 1.05)
        for a in ax[1:, j]:
            a.set_xlim(-1, last + 1); a.tick_params(labelleft=j == 0, labelbottom=a is ax[6, j])
            for k, s in zip(d.frame, d.speed):
                if s < 1: a.axvspan(k - .5, k + .5, color=DARK if s < .5 else LIGHT, alpha=.55, lw=0)
    for r, t in enumerate(("path (his own way is to the right)\nsquare = snap, x = end", "angle, °\n(0 = the way his side goes)", *[t for _, t in rows], "speed, yd/s")): ax[r, 0].set_ylabel(t)
    fig.legend(*ax[2, 0].get_legend_handles_labels(), loc="outside upper right", ncols=3, frameon=False); fig.suptitle(f"{name(g)}: 6 {'random plays' if kind == 'random' else 'plays that slow down and go again'}. {SLOW_TEXT}\nRunning total and net share one scale.", x=.01, ha="left"); save(fig, od / f"1_{kind.replace(' ', '_')}_{g}.png", 80)


def box(a, x, y, xe, ye, norm, w=None):
    """Share of values per box, log color; writes nothing about values outside, but returns their share in %."""
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]; w = np.ones(len(x)) if w is None else w[ok]; w = w / w.sum() * 100; h = np.histogram2d(x, y, (xe, ye), weights=w)[0]
    m = a.pcolormesh(xe, ye, np.where(h > 0, np.clip(h, norm.vmin, norm.vmax), np.nan).T, cmap=RAMP, norm=norm, rasterized=True); return m, max(0.0, 100 - h.sum())


def even6(g):
    n = {p: max((g == p).sum(), 1) for p in SIX}; return np.array([1 / n[p] if p in n else 0. for p in POS])[pd.Categorical(g, categories=POS).codes]


def games_total_net(od):
    P = pd.read_parquet(od / "plays.parquet"); g = P.position.to_numpy().astype(str); xe, ye = np.arange(0, 721, 15), np.arange(0, 541, 15); norm = LogNorm(1e-2, 5); fig, ax = plt.subplots(3, 8, figsize=(27, 9.6), sharex=True, sharey=True, layout="constrained")
    for i, n in enumerate(VERSIONS):
        t, m = P[f"total, {n}"].to_numpy(), P[f"net, {n}"].to_numpy()
        for j, p in enumerate(("everyone", *POS)):
            q = g != "LB" if j == 0 else g == p; h, o = box(ax[i, j], t[q], m[q], xe, ye, norm, even6(g)[q] if j == 0 else None); ax[i, j].plot([0, 540], [0, 540], color=INK2, lw=.8); ax[i, j].set(xticks=range(0, 721, 180), yticks=range(0, 541, 90)); ax[i, j].set_title(f"{'Six positions equally' if j == 0 else name(p)}\n{o:.1f}% outside the plot")
        ax[i, 0].set_ylabel(f"{n}\n\nnet turning, °")
    fig.supxlabel("total turning, °", color=INK2); fig.colorbar(h, ax=ax, label="% of plays in each 15° by 15° box (log scale)", shrink=.7); fig.suptitle("Total against net for whole game plays. On the line: he only turned one way."); save(fig, od / "2_total_net_games.png", 80)


def combine_total_net(od, n):
    K = pd.read_parquet(od / "reps.parquet"); c = K.drill.value_counts(); D = ["all reps", *c.index]; t, m = f"total, {n}", f"net, {n}"; fig, ax = plt.subplots(6, 9, figsize=(27, 19), layout="constrained")
    for a, b in zip(ax.ravel(), D):
        z = K if b == "all reps" else K[K.drill == b]; top = max(z[t].quantile(.98) * 1.1, 45); o = 100 * ((z[t] > top) | (z[m] > top)).mean()
        for y, col in zip(YEARS, (BLUE, ORANGE)): a.plot(z[t][z.years == y], z[m][z.years == y], "o", ms=2 if b == "all reps" else 3.5, color=col, alpha=.45, mec="none", label=y)
        a.plot([0, top], [0, top], color=INK2, lw=.8); a.set(xlim=(0, top), ylim=(0, top)); a.set_title(f"{b.replace('_', ' ').lower()[:42]}\n{len(z)} reps, {o:.0f}% outside", fontsize=8); a.locator_params(nbins=4)
    for a in ax.ravel()[len(D):]: a.axis("off")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False, markerscale=4); fig.supxlabel("total turning, °", color=INK2); fig.supylabel("net turning, °", color=INK2); fig.suptitle(f"Combine reps, total against net by drill: {n}. Each drill has its own scale. Line = he only turned one way."); save(fig, od / f"2_total_net_combine_{FILE[n]}.png", 75)


def by_frame(od, n):
    B = pd.read_csv(od / "by_frame.csv"); B = B[(B["slow frames"] == n) & (B["plays with a value"] >= LEAST)]; W = ("total, running", "net, running", "total, last 0.5 s", "net, last 0.5 s"); fig, ax = plt.subplots(5, 7, figsize=(22, 14), sharex=True, sharey="row", layout="constrained", height_ratios=(3, 3, 3, 3, 1.4))
    for j, p in enumerate(POS):
        for i, k in enumerate(W):
            d = B[(B.position == p) & (B.what == k)]; a = ax[i, j]; a.fill_between(d.frame, d["5%"], d["95%"], color="#cde2fb", lw=0, label="middle 90%"); a.fill_between(d.frame, d["25%"], d["75%"], color="#86b6ef", lw=0, label="middle 50%"); a.plot(d.frame, d["middle"], color="#0d366b", lw=2, label="middle value")
            if j == 0: a.set_ylabel(f"{k}, °")
        d = B[(B.position == p) & (B.what == W[0])]; ax[4, j].plot(d.frame, d["plays with a value"], color=INK2, lw=1.8); ax[4, j].set(yscale="log", xlabel="frames since the snap"); ax[0, j].set_title(name(p))
    ax[4, 0].set_ylabel("plays with a value"); ax[0, 0].legend(frameon=False, loc="upper left"); [ax[i, 0].set_ylim(0, None) for i in range(4)]; fig.suptitle(f"By frame since the snap: {n}. Drawn while {LEAST} or more plays have a value"); save(fig, od / f"3_by_frame_{FILE[n]}.png", 80)


def frames(od, n, cols):
    return pd.read_parquet(od / f"game_frames_{FILE[n]}.parquet", columns=["used", *cols])


def against_speed(od):
    V = pd.read_parquet(od.parent / "explore_v2/vectors.parquet", columns=["position", "speed", "rate_of_turn_unsigned"]); g = V.position.to_numpy().astype(str); s, r = V.speed.to_numpy(), V.rate_of_turn_unsigned.to_numpy(); w = even6(g); xe, ye = np.arange(0, 11.1, .25), np.arange(0, 721, 20); norm = LogNorm(1e-4, 5)
    N = {n: frames(od, n, ["net_last_0.5_s"]) for n in VERSIONS}; val = {n: np.where(t.used & np.isfinite(r), t["net_last_0.5_s"].to_numpy(float) * 2, np.nan) for n, t in N.items()}; cols = [("rate of turn, frame by frame\n(frames of the next column)", np.where(np.isfinite(val["every frame"]), r, np.nan))] + [(f"net over the last 0.5 s, / 0.5 s\n{n}", v) for n, v in val.items()]
    fig, ax = plt.subplots(8, 4, figsize=(17, 27), sharex=True, sharey=True, layout="constrained")
    for i, p in enumerate(("everyone", *POS)):
        q = g != "LB" if i == 0 else g == p
        for j, (t, v) in enumerate(cols):
            m, o = box(ax[i, j], s[q], v[q], xe, ye, norm, w[q] if i == 0 else None); ax[i, j].set_title((t + "\n" if i == 0 else "") + f"{'Six positions equally' if i == 0 else name(p)}, {o:.1f}% outside"); ax[i, j].set_yticks(range(0, 721, 180))
    fig.supxlabel("speed, yd/s", color=INK2); fig.supylabel("deg/s, sign ignored", color=INK2); fig.colorbar(m, ax=ax, label="% of frames in each 0.25 yd/s by 20 deg/s box (log scale)", shrink=.4); save(fig, od / "4_against_speed.png", 75)
    B = pd.read_csv(od / "by_speed.csv"); fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, sharey="row", layout="constrained"); x = np.arange(len(BAND_NAMES))
    for j, n in enumerate(VERSIONS):
        for i, c in enumerate(("middle", "95%")):
            for k, col in (("rate of turn, frame by frame", ORANGE), ("net over 0.5 s", BLUE)):
                z = B[(B["slow frames"] == n) & (B.position == "six positions equally") & (B.measure == k)].set_index("speed, yd/s")[c].reindex(BAND_NAMES); ax[i, j].plot(x, z, "o-", color=col, lw=2, ms=6, label=k); ax[i, j].set(yscale="log", xticks=x); ax[i, j].set_xticklabels(BAND_NAMES, rotation=30)
        ax[0, j].set_title(n); ax[1, j].set_xlabel("speed, yd/s")
    ax[0, 0].set_ylabel("middle value, deg/s (log)"); ax[1, 0].set_ylabel("95% of frames are under, deg/s (log)"); ax[0, 2].legend(frameon=False); fig.suptitle("The same frames measured both ways. Six positions equally"); save(fig, od / "4_by_speed_band.png", 90)


def against_angle(od):
    V = pd.read_parquet(od.parent / "explore_v2/vectors.parquet", columns=["position", "angle"]); g = V.position.to_numpy().astype(str); a = V.angle.to_numpy(); norm = LogNorm(1e-3, 6); xe, ye = np.arange(0, 181, 5), np.arange(0, 181, 5); fig, ax = plt.subplots(3, 7, figsize=(24, 10.5), sharex=True, sharey=True, layout="constrained")
    for i, n in enumerate(VERSIONS):
        t = frames(od, n, ["net_last_0.5_s"]); v = np.where(t.used, t["net_last_0.5_s"].to_numpy(float), np.nan)
        for j, p in enumerate(POS):
            q = g == p; m, o = box(ax[i, j], a[q], v[q], xe, ye, norm); ax[i, j].set_title(f"{name(p)}, {o:.1f}% outside"); ax[i, j].set(xticks=range(0, 181, 45), yticks=range(0, 181, 45))
        ax[i, 0].set_ylabel(f"{n}\n\nnet, last 0.5 s, °")
    fig.supxlabel("angle, ° (0 = the way his side goes)", color=INK2); fig.colorbar(m, ax=ax, label="% of frames in each 5° by 5° box (log scale)", shrink=.7); save(fig, od / "5_angle_against_net.png", 80)


def examples(od, g):
    E = pd.read_csv(od / "examples.csv").query("position == @g"); Z = pd.read_parquet(od / "drawn_frames.parquet", filters=[("play", "in", E.play.tolist())]); P = pd.read_parquet(od / "plays.parquet").set_index("play"); L = pd.read_csv(od / "example_groups.csv").query("position == @g"); fig, ax = plt.subplots(3, 9, figsize=(27, 10.5), layout="constrained")
    for i, k in enumerate(GROUPS):
        for b, n in enumerate(VERSIONS):
            c = L[(L["slow frames"] == n) & (L.group == k)].iloc[0]; lim = f"total ≤ {c['total limit']:.0f}" if i == 0 else f"total ≥ {c['total limit']:.0f}, net {'≥' if i == 1 else '≤'} {c['net limit']:.0f}"; ids = E[(E["slow frames"] == n) & (E.group == k)].play.tolist()
            for j in range(3):
                a = ax[i, 3 * b + j]
                if j >= len(ids): a.axis("off"); continue
                path(a, Z[Z.play == ids[j]], 4); a.set_title((f"{n.upper()}\n" if i == 0 and j == 0 else "\n" if i == 0 else "") + (f"{lim} ({c.plays} plays)\n" if j == 0 else "\n") + f"play {ids[j]}: total {P[f'total, {n}'][ids[j]]:.0f}, net {P[f'net, {n}'][ids[j]]:.0f}", fontsize=8.5, loc="left")
        ax[i, 0].set_ylabel(k, fontsize=11)
    fig.suptitle(f"{name(g)}: random examples (seed 0). His own way is to the right, lines every 5 yd, square = snap, x = end. {SLOW_TEXT}"); save(fig, od / f"6_examples_{g}.png", 75)


def draw(od):
    D = json.loads((od / "drawn_plays.json").read_text()); jobs = [(against_speed, (od,)), (against_angle, (od,)), (games_total_net, (od,))] + [(combine_total_net, (od, n)) for n in VERSIONS] + [(by_frame, (od, n)) for n in VERSIONS] + [(single, (od, k, g, D[k][g])) for k in D for g in POS] + [(examples, (od, g)) for g in POS]
    with Pool(8) as pool:
        [j.get() for j in [pool.apply_async(f, a) for f, a in jobs]]


def near_half(od):
    """How many plays and reps have a single step near half a turn, where a tiny change picks the other side and moves net by up to 360."""
    R = []
    for what, f, k in (("games", "game", "play"), ("combine", "combine", "rep_id")):
        for n in VERSIONS:
            t = pd.read_parquet(od / f"{f}_frames_{FILE[n]}.parquet", columns=[k, "total_running"]); v, i = t.total_running.to_numpy(float), t[k].to_numpy(); d = np.diff(v); d[i[1:] != i[:-1]] = np.nan; m = pd.Series(np.nan_to_num(d)).groupby(i[1:]).max(); R.append({"data": what, "slow frames": n, "plays or reps": len(m)} | {f"biggest step over {c}°, %": 100 * (m > c).mean() for c in (90, 120, 150, 170)})
    pd.DataFrame(R).to_csv(od / "near_half_turns.csv", index=False, float_format="%.3f")


SUMMARY = """## What the plots show

- **Total and net do say different things.** In about a third of plays (34, 31 and 28% for the three slow-frame versions, in the order every frame, 0.5 yd/s or faster, 1 yd/s or faster) net is under half of total, so he turned both ways. In 13, 17 and 20% net is within 5% of total, so he turned almost only one way.
- **A normal play has a lot of turning.** Middle total is 215, 197 and 182 degrees, middle net 126, 121 and 115 (six positions equally).
- **WR and TE turn the least, EDGE, DL and OL the most.** With every frame, middle total is 150 for WR and 173 for TE, against 228 to 243 for EDGE, DL and OL. Middle net is 80 and 85, against 153 to 155. DB is between on net (114), but its total (226) is close to the linemen's.
- **EDGE, DL and OL do most of their turning at the same time in the play.** Turning over the last 0.5 s is highest at about 3 to 3.5 s (middle about 24 degrees with every frame). At 1 yd/s or faster it is still there for EDGE and DL (20 and 19), but for OL it only shows in the high values. After about 5 s their net levels off near 150 to 180, while total keeps growing. WR, TE and DB have no clear peak like that.
- **DB has a burst of turning in the first second with every frame.** It is gone when slow frames are left out, so it comes from frames where he is barely moving.
- **Net over 0.5 s is calmer only when he is almost still.** On the same frames, under 0.5 yd/s, the middle is 119 deg/s against 206 for the frame-by-frame rate, and the 95% value 341 against 787. From 0.5 to 1 yd/s they are close (77 and 81). **From 1 to 4 yd/s the high values are not calmer but higher:** the 95% value from 1 to 2 yd/s is 226 against 172, because the window still holds the turn he made while slower. Both measures still rise steeply as he slows down.
- **Where the big turns end up.** For DL and EDGE, high net over 0.5 s is mostly at angles over 90 (away from the way their side goes). For OL it is mostly at angles under 90. For WR, TE and DB it is spread over all angles.
- **In the combine, drills differ far more than positions do in games.** With every frame, middle total goes from 40 (forty yard dash) to 1,111 (five yard wave drill).
- **Short shuttle and three cone split into two clumps on net, about 360 degrees apart, with almost the same total.** Shuttle: total about 400 in both, net about 30 in 108 reps and about 360 in 75. Three cone: total about 725 in both, net about 180 in 63 reps and about 545 in 109. This happens in all three versions. The first caution below says why.

## Overlap with path and speed

- **Whole plays:** total goes up with how much longer the path is than its straight line (rank correlation 0.54, 0.65, 0.73), with play length in frames (0.56, 0.59, 0.60) and with speed cuts (0.54, 0.60, 0.60). It has little to do with path length (0.16, 0.22, 0.29). Net is lower on all four: 0.46 to 0.63, 0.24 to 0.29, 0.26 to 0.32 and 0.06 to 0.13.
- **Inside the 181 path types,** 92% of the spread in average angle is left, 66 to 73% of the spread in total, and 76 to 83% in net.
- **Inside the 156 speed types,** 83% of the spread in average angle is left, 63 to 71% in total, and 79 to 82% in net.
- **Shuffled types** (same sizes, segments mixed inside each position) leave about 97% (path) and 93% (speed) for average angle, and 98 to 99% for total and net. So both sets of types say something about turning, and most of the spread is not in them. The path types were made after turning every segment to the same direction, so they were never expected to hold angle.

## Read these with care

- **Net is shaky when a single step is near 180 degrees.** The shortest way around can then go either way, and a tiny change moves net by up to 360. Total barely changes. In the shuttle and the three cone this is a likely reason for the two clumps, but some players may also really turn to the other side. These numbers can't tell the two apart.
- **Leaving out slow frames makes that more common, not less.** A slow stretch becomes one big step. Games with a step over 150 degrees: 2.4, 8.3 and 11.2% of plays. Combine: 9.0, 14.1 and 16.4% of reps.
- **But added noise moves the slow-frame versions much less.** With 0.5x noise, net changes by over 30 degrees in 14.8, 1.6 and 1.4% of plays, and total in 19.5, 2.4 and 1.5%. With 1x: net 28.3, 5.2 and 3.0%, total 51.3, 23.2 and 11.5%.
- **Noise only adds to total.** Middle change with 0.5x noise: +9.8, +5.0 and +3.2 degrees, with 1x: +30.5, +16.6 and +11.0. The real tracking already has some noise in it, so every total here is probably a bit too high.
- **The slow-frame version matters a lot for single plays.** From every frame to 1 yd/s or faster, total changes by over 30 degrees in 31% of plays and net in 24%. For DB it is 52 and 40%. Part of that is real turning done slowly, which the faster versions leave out or squeeze into one step.
- **Net is not the same as "how far from where he started".** They differ by over 5 degrees in 10 to 37% of plays, depending on position and version, most often for EDGE, DL and OL. It happens when he turns past half a circle.
- **Total grows with play length.** Long and short plays are not directly comparable, and by-frame plots late in the play hold only long plays.
- **2023-24 against 2025:** with every frame, 2025 has a lower middle total in 27 of the 43 drills with enough reps in both (middle difference 15 degrees). With the two faster versions it is 30 and 27 of 43, by 6 and 5 degrees. The rounded older positions may be one reason. Some drills differ far more (back pedal and transition 45: middle net 73 and 179 at 0.5 yd/s), more than rounding is likely to explain. I don't know why.
- **The noise model rounds to 0.01 yd,** not to the coarser steps the 2023-24 combine positions seem to have.
- **LB has 2 players,** and its "high total, low net" group has only 2 to 4 plays, so one example is missing.
- **The types leave less than 100% even when shuffled,** because positions differ and many types are small. Compare with the shuffled number, not with 100.

## Small choices I made

- A step of exactly half a turn (30 in games) takes the side he has turned to so far, or else the side he turns to next. That way a mirrored path gives the same numbers.
- During a slow stretch the values stay where they were, and the one step across it lands on the first fast frame after it. By-frame plots use these held values. Trailing tables and the speed and angle plots use only frames that are fast enough.
- A play needs 2 usable frames to have a value.
- Path segments start and end between frames, so the nearest frame is used.
- Low and high quarters are taken inside each position and slow-frame version, so plot 6 shows all three versions. Seed 0.
- Averages over positions count WR, TE, DB, EDGE, DL and OL the same. LB is apart. In combine tables by drill, every rep counts the same.
- Spread left inside a type uses squared differences. A version with plain distances, which a few huge values move less, is in `overlap_types.csv`.
- By speed, net over 0.5 s is divided by 0.5 s, so both measures are in deg/s."""


def report(od):
    R = lambda n: pd.read_csv(od / f"{n}.csv"); pics = lambda n: ", ".join(f"[{g}]({n}_{g}.png)" for g in POS); V = list(VERSIONS); pct = ["5%", "25%", "middle", "75%", "95%"]; ver = lambda n: ", ".join(f"[{v}]({n}_{FILE[v]}.png)" for v in V)
    A, B, U, N, S, O, T, M, H, Q, C = [R(n) for n in ("spread_games", "spread_combine", "no_usable_value", "net_against_start_to_now", "slow_frame_versions", "overlap_whole_plays", "overlap_types", "noise", "near_half_turns", "spread_trailing_games", "by_speed")]
    d = B[B.years != "all"].pivot_table(index="drill", columns=["what", "slow frames", "years"], values="middle"); k = B[(B.what == "net") & (B["slow frames"] == V[0]) & (B.years != "all")].pivot_table(index="drill", columns="years", values="number").reindex(columns=YEARS).fillna(0).astype(int)
    f = lambda i, w, v: " / ".join("-" if (w, v, y) not in d or pd.isna(d.loc[i, (w, v, y)]) else f"{d.loc[i, (w, v, y)]:.0f}" for y in YEARS); order = k.sum(axis=1).sort_values(ascending=False).index
    D = pd.DataFrame([{"drill": i.replace("_", " ").lower(), "reps": f"{k.loc[i, YEARS[0]]} / {k.loc[i, YEARS[1]]}"} | {f"{w}, {v}": f(i, w, v) for w in ("total", "net") for v in V} for i in order])
    u = U[U.position == "all"][["data", "slow frames", "plays or reps", "no usable value", "frames used, %"]]; n = N.pivot(index="position", columns="slow frames", values="whole plays, %").reindex(index=POS, columns=V).reset_index(); six = "six positions equally"
    L = ["# Angle layer: a second look, at how much he turns", "", "17,316 game plays and 5,307 combine reps, development players only. Look only: nothing was cut, typed, scored or removed. Settings: LOG.md, 2026-12-23. **LB has only 2 players.**", "",
         "- **Total turning:** every change of direction from one frame to the next, added up, ignoring the side.", "- **Net turning:** the same, but left and right cancel. A full loop is 360.", "- **Trailing:** the same two numbers over only the last 0.3, 0.5 or 1.0 s.", "- **Three slow-frame versions:** every frame, only frames at 0.5 yd/s or faster, only frames at 1 yd/s or faster. Three numbers in a row below are always in that order.", "", SUMMARY, "",
         "## Plots", "", f"1. Single plays, random: {pics('1_random')}. Slow and go: {pics('1_slow_and_go')}. Plays 22147, 74873, 72982, 138778 and 126411 are in them.", f"2. Total against net: [games](2_total_net_games.png). Combine by drill: {ver('2_total_net_combine')}", f"3. By frame since the snap: {ver('3_by_frame')}", "4. [Against speed](4_against_speed.png), and [the same frames measured both ways](4_by_speed_band.png)", "5. [Angle against net over the last 0.5 s](5_angle_against_net.png)", f"6. Examples: {pics('6_examples')}", "",
         "## Tables", "", "**No usable value**", "", md(u, ".1f"), "", "**Whole game plays, degrees**", "", md(A[["slow frames", "what", "position", "number", *pct, "highest"]], ".0f"), "",
         "**Combine by drill, middle value in degrees, 2023-24 / 2025** (all percentiles: `spread_combine.csv`)", "", md(D), "", "**Trailing, games, six positions equally, degrees** (by position: `spread_trailing_games.csv`, combine by drill and year: `spread_trailing_combine.csv`)", "", md(Q[Q.position == six][["slow frames", "what", "over the last", "number", *pct]], ".1f"), "",
         "**Plays where net and the start-to-now difference are over 5 degrees apart, %** (by frame: `net_against_start_to_now.csv`)", "", md(n, ".1f"), "", "**From every frame to the faster versions** (by position: `slow_frame_versions.csv`)", "", md(S[S.position == six].drop(columns="position"), ".1f"), "",
         "**Added noise** (by position: `noise.csv`)", "", md(M[M.position == six].drop(columns="position"), ".2f"), "", "**Biggest single step in a play or rep**", "", md(H, ".1f"), "", "**By speed, deg/s, the same frames measured both ways, six positions equally**", "", md(C[C.position == six].drop(columns="position"), ".0f"), "",
         "**Whole game plays, rank correlation**", "", md(O, ".2f"), "", "**Inside the finished game segments: spread left inside a type**", "", md(T, ".1f"), ""]
    (od / "report.md").write_text("\n".join(L))


def main():
    od = out_dir(load_config(), "reports", "angle", "turning")
    if "report" not in sys.argv: draw(od)
    near_half(od); report(od)


if __name__ == "__main__":
    main()
