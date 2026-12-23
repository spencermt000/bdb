"""Speed layer, first look at the numbers (LOG.md, 2026-12-22): vectors, plots and tables. No segments, types or scoring.

    .venv/bin/python -m p1.speed_explore          -> out/reports/speed/explore/
"""
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from . import data  # noqa: E402
from .common import load_config, out_dir  # noqa: E402
from .fixedlen import assert_dev  # noqa: E402
from .speed import speed_accel, vectors  # noqa: E402

POS = ("WR", "TE", "DB", "EDGE", "DL", "OL", "LB")
BLUE, ORANGE, INK, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
RAMP = LinearSegmentedColormap.from_list("b", ["#cde2fb", "#86b6ef", "#2a78d6", "#0d366b"])
Q = (5, 25, 50, 75, 95)
S_BIN, A_BIN = 0.25, 0.5
S_FAST, A_BIG, A_HUGE = 12.0, 12.0, 20.0
LEAST = 50                                                  # plays left for a frame to be drawn
name = lambda g: "LB (only 2 players)" if g == "LB" else g
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 9})


def save(fig, f, dpi=110):
    fig.savefig(f, dpi=dpi); plt.close(fig)


def pick(u, rng, n=6):
    """n plays per position from different players; with too few players, the same number from each."""
    out = {}
    for g in POS:
        v = u[u.pos_group == g]; p = rng.permutation(np.sort(v.nfl_id.unique()))[:n]; each = n // len(p)
        out[g] = [int(i) for q in p for i in rng.choice(np.sort(v.unit_id[v.nfl_id == q]), each, replace=False)]
    return out


def lims(v, step, pad=0.0):
    return np.floor((np.min(v) - pad) / step) * step, np.ceil((np.max(v) + pad) / step) * step


# ---------------------------------------------------------------- plots
def plot_single(P, shown, od):
    z = pd.concat([P[i] for v in shown.values() for i in v]); yl = (0, lims(z.speed, 1)[1]), lims(z.acceleration, 2); xl = (0, z.frame.max())
    for g, ids in shown.items():
        fig, ax = plt.subplots(2, 6, figsize=(17, 5.6), sharex=True, sharey="row", layout="constrained")
        for j, i in enumerate(ids):
            d = P[i]
            for r, c in enumerate(("speed", "acceleration")):
                ax[r, j].plot(d.frame, d[c], color=BLUE, lw=1.6); ax[r, j].set(xlim=xl, ylim=yl[r])
            ax[1, j].axhline(0, color=INK2, lw=0.8); ax[0, j].set_title(f"play {i}\nplayer {d.player.iloc[0]}"); ax[1, j].set_xlabel("frames since the snap (0.1 s each)")
        ax[0, 0].set_ylabel("speed, yd/s"); ax[1, 0].set_ylabel("acceleration, yd/s²"); fig.suptitle(f"{name(g)}: 6 random plays, speed above and acceleration below. Same scales for every position."); save(fig, od / f"1_single_plays_{g}.png")


def plot_lines(P, shown, od):
    z = pd.concat([P[i] for v in shown.values() for i in v]); xl, yl = (0, lims(z.speed, 1)[1]), lims(z.acceleration, 2, .3)
    for g, ids in shown.items():
        fig, ax = plt.subplots(2, 3, figsize=(13, 8.4), sharex=True, sharey=True, layout="constrained")
        for a, i in zip(ax.ravel(), ids):
            d = P[i]; q = d[["speed", "acceleration"]].to_numpy(); a.axhline(0, color=INK2, lw=0.8)
            lc = a.add_collection(LineCollection(np.stack([q[:-1], q[1:]], 1), array=d.frame.to_numpy()[1:] / d.frame.max() * 100, cmap=RAMP, norm=plt.Normalize(0, 100), lw=1.8)); a.plot(*q[0], "o", ms=9, mfc=ORANGE, mec=SURF, mew=1.5, zorder=5, label="first frame (the snap)")
            a.set(xlim=xl, ylim=yl, title=f"play {i}, player {d.player.iloc[0]}, {len(d)} frames")
        ax[0, 0].legend(frameon=False, loc="upper right"); fig.colorbar(lc, ax=ax, label="how far into the play, % of its frames", shrink=.6); fig.supxlabel("speed, yd/s", color=INK2); fig.supylabel("acceleration, yd/s²", color=INK2)
        fig.suptitle(f"{name(g)}: the same 6 plays, frames joined in order"); save(fig, od / f"3_plays_as_lines_{g}.png")


def plot_density(F, od):
    sl, al = lims(F.speed, S_BIN), lims(F.acceleration, A_BIN); se, ae = np.arange(0, sl[1] + S_BIN / 2, S_BIN), np.arange(al[0], al[1] + A_BIN / 2, A_BIN)
    H = {g: np.histogram2d(d.speed, d.acceleration, (se, ae))[0] / len(d) * 100 for g, d in F.groupby("position")}
    assert all(np.isclose(h.sum(), 100) for h in H.values()); H7, H6 = np.mean([H[g] for g in POS], 0), np.mean([H[g] for g in POS if g != "LB"], 0)
    norm = LogNorm(1e-4, max(h.max() for h in (*H.values(), H7)))
    def one(a, h, t):
        m = a.pcolormesh(se, ae, np.where(h > 0, np.maximum(h, 1e-4), np.nan).T, cmap=RAMP, norm=norm, rasterized=True); a.axhline(0, color=INK2, lw=0.7); a.set_title(t); return m
    lab = f"% of frames in each {S_BIN} yd/s by {A_BIN} yd/s² box (log scale)"
    fig, a = plt.subplots(figsize=(8.5, 6.5), layout="constrained"); fig.colorbar(one(a, H7, "Everyone, the 7 positions counted equally (LB, 1/7 of the plot, has only 2 players)"), label=lab); a.set(xlabel="speed, yd/s", ylabel="acceleration, yd/s²"); save(fig, od / "2_all_frames_everyone.png")
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.4), sharex=True, sharey=True, layout="constrained")
    for a, g in zip(ax.ravel(), POS):
        m = one(a, H[g], f"{name(g)}: {(F.position == g).sum():,} frames")
    ax[1, 3].axis("off"); ax[0, 3].tick_params(labelbottom=True); fig.colorbar(m, ax=ax, label=lab, shrink=.7); fig.supxlabel("speed, yd/s", color=INK2); fig.supylabel("acceleration, yd/s²", color=INK2); save(fig, od / "2_all_frames_positions.png")
    return 0.5 * np.abs(H7 - H6).sum()


def by_frame(F):
    r = []
    for (g, k), d in F.groupby(["position", "frame"]):
        r.append({"position": g, "frame": k, "plays left": len(d)} | {f"{c} {q}%": v for c in ("speed", "acceleration") for q, v in zip(Q, np.percentile(d[c], Q))})
    return pd.DataFrame(r)


def plot_by_frame(B, od):
    fig, ax = plt.subplots(3, 7, figsize=(22, 9.5), sharex=True, sharey="row", layout="constrained", height_ratios=(3, 3, 1.5))
    for j, g in enumerate(POS):
        d = B[(B.position == g) & (B["plays left"] >= LEAST)]
        for r, c in enumerate(("speed", "acceleration")):
            a = ax[r, j]; a.fill_between(d.frame, d[f"{c} 5%"], d[f"{c} 95%"], color="#cde2fb", lw=0, label="middle 90%"); a.fill_between(d.frame, d[f"{c} 25%"], d[f"{c} 75%"], color="#86b6ef", lw=0, label="middle 50%"); a.plot(d.frame, d[f"{c} 50%"], color="#0d366b", lw=2, label="middle value")
        ax[1, j].axhline(0, color=INK2, lw=0.8); ax[2, j].plot(d.frame, d["plays left"], color=INK2, lw=1.8); ax[2, j].set_yscale("log"); ax[2, j].set_xlabel("frames since the snap"); ax[0, j].set_title(name(g))
        ax[2, j].annotate(f"{d['plays left'].iloc[0]:,} at the snap", (.03, .08), xycoords="axes fraction", color=INK2)
    ax[1, 6].legend(frameon=False, loc="upper right"); ax[0, 0].set_ylabel("speed, yd/s"); ax[1, 0].set_ylabel("acceleration, yd/s²"); ax[2, 0].set_ylabel("plays left (log)")
    fig.suptitle(f"By frame since the snap, drawn while {LEAST} or more plays are left"); save(fig, od / "4_by_frame.png")


def plot_smoothing(R, shown, od):
    ids = [(g, shown[g][0]) for g in POS if g != "LB"]; fig, ax = plt.subplots(2, 6, figsize=(21, 7.5), sharex=True, sharey="row", layout="constrained")
    for j, (g, i) in enumerate(ids):
        d = R[R.play == i]
        for r, c in enumerate(("speed", "acceleration")):
            ax[r, j].plot(d.frame, d[f"raw_{c}"], color=ORANGE, lw=1.3, label="raw x and y"); ax[r, j].plot(d.frame, d[c], color=BLUE, lw=1.7, label="smoothed (S1)")
        ax[1, j].axhline(0, color=INK2, lw=0.8); ax[0, j].set_title(f"{g}, play {i}"); ax[1, j].set_xlabel("frames since the snap")
    ax[0, 0].legend(frameon=False); ax[0, 0].set_ylabel("speed, yd/s"); ax[1, 0].set_ylabel("acceleration, yd/s²"); fig.suptitle("Smoothing check: the same plays from raw and from smoothed x and y"); save(fig, od / "5_smoothing_check.png")


def plot_odd(F, rows, od):
    fig, ax = plt.subplots(2, len(rows), figsize=(3.5 * len(rows), 6), sharey="row", layout="constrained", squeeze=False)
    for j, w in enumerate(rows.itertuples()):
        d = F[F.play == w.play]
        for r, c in enumerate(("speed", "acceleration")):
            ax[r, j].plot(d.frame, d[f"raw_{c}"], color=ORANGE, lw=1.2, label="raw x and y"); ax[r, j].plot(d.frame, d[c], color=BLUE, lw=1.7, label="smoothed (S1)"); ax[r, j].plot(w.frame, getattr(w, c), "o", ms=9, mfc="none", mec=INK, mew=1.5)
        ax[1, j].axhline(0, color=INK2, lw=0.8); ax[0, j].set_title(f"{w.position}, play {w.play}\nframe {w.frame}: {w.speed:.1f} yd/s, {w.acceleration:+.1f} yd/s²"); ax[1, j].set_xlabel("frames since the snap")
    ax[0, 0].legend(frameon=False); ax[0, 0].set_ylabel("speed, yd/s"); ax[1, 0].set_ylabel("acceleration, yd/s²"); fig.suptitle("The largest accelerations in either direction, one per play (circled)"); save(fig, od / "6_impossible_looking.png")


SUMMARY = """## What the plots show

- **Most plays start slow and speed up right away.** At the snap the middle speed is 0.2 to 0.4 yd/s at every position. The middle acceleration then peaks 3 to 10 frames after the snap: 4.8 yd/s² for WR, 4.0 for TE and EDGE, 3.1 for DL, 2.4 for DB and 2.2 for OL.
- **After that, positions differ.** WR and TE reach their highest middle speed at about 2 to 3 s (6.8 and 5.6 yd/s), then it falls. EDGE, DL and OL rise, dip at about 3 s, and rise again. DB rises more slowly and then stays near 4.8 yd/s.
- **Not everyone is slow at the snap.** 8% of WR, 7% of DB and 5% of TE plays are already over 2 yd/s.
- **High speed and large acceleration rarely come together.** At 1 to 4 yd/s, WR acceleration runs from about -5 to +6 yd/s² (middle 90%). Over 8 yd/s it runs from about -2 to +1.5. Every position narrows in a similar way.
- **The all-frames plots look like one connected cloud** at every position, with its darkest parts in different places. No test for separate groups was run.
- **Single plays drawn as lines make loops.** Speed rises above the zero line and falls below it, so a line always runs to the right above zero and to the left below it. That follows from what acceleration is, so the loops alone are not a finding.
- **Smoothing barely changes speed, but it does change acceleration.** The middle difference is 0.02 yd/s for speed and 0.14 to 0.18 yd/s² for acceleration. Short acceleration peaks get lower.
- **Impossible-looking values are very rare:** 1 frame over 12 yd/s and 24 over 12 yd/s², out of 969,417. Nearly all are next to a jump in the tracked position."""


# ---------------------------------------------------------------- run
def spread(F):
    T = []
    w = 1 / F.groupby("position").position.transform("size").to_numpy(); sets = [(name(g), F[F.position == g], None) for g in POS] + [("all 7, counted equally", F, w), ("all without LB, counted equally", F[F.position != "LB"], w[(F.position != "LB").to_numpy()])]
    for n, d, v in sets:
        r = {"position": n, "players": d.player.nunique(), "plays": d.play.nunique(), "frames": len(d)}
        for c in ("speed", "acceleration"):
            x = d[c].to_numpy(); p = np.percentile(x, Q) if v is None else np.quantile(x, np.array(Q) / 100, weights=v, method="inverted_cdf")
            T.append(r | {"what": c, "lowest": x.min()} | {("middle" if q == 50 else f"{q}%"): y for q, y in zip(Q, p)} | {"highest": x.max()})
    return pd.DataFrame(T)


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "speed", "explore"); ids = np.sort(pd.read_parquet(cfg["paths"]["out"] / "reports/path/step4/segment_types.parquet", columns=["id"]).id.unique()); assert len(ids) == 17316
    u = data.game_units(cfg).query("unit_id in @ids"); assert len(u) == len(ids), "a play is not a development play"
    trs = data.game_trajectories(u, cfg, pre_snap=True); assert_dev(trs); more = {t["id"]: t for t in data.game_trajectories(u, cfg, pre_snap=True, clip_end=False)}; R, E = [], []
    for t in trs:
        k, s, a = vectors(t["k"], t["x"], t["y"]); _, rs, ra = vectors(t["k"], t["x"], t["y"], "R1"); n = len(k); assert np.array_equal(k, np.arange(n))
        R.append(pd.DataFrame({"player": t["nfl_id"], "play": t["id"], "position": t["pos_group"], "frame": k, "speed": s, "acceleration": a, "raw_speed": rs, "raw_acceleration": ra}))
        m = more[t["id"]]
        if len(m["k"]) >= len(t["k"]) + 3:                                              # enough later frames for the last 3 to be fully two-sided
            fs, fa = speed_accel(m["x"], m["y"]); j = np.searchsorted(m["k"], k[-4:]); E.append(np.c_[np.arange(len(j))[::-1], np.abs(fs[j] - s[-4:]), np.abs(fa[j] - a[-4:])])
    F = pd.concat(R, ignore_index=True); assert np.isfinite(F[["speed", "acceleration", "raw_speed", "raw_acceleration"]]).all().all() and set(F.position) == set(POS)
    F[["player", "play", "position", "frame", "speed", "acceleration"]].to_parquet(od / "vectors.parquet", index=False)
    shown = pick(u, np.random.default_rng(0)); P = {i: d for i, d in F[F.play.isin([i for v in shown.values() for i in v])].groupby("play")}; B = by_frame(F); B.to_csv(od / "by_frame.csv", index=False, float_format="%.3f")
    # ---- impossible-looking values
    A = F.acceleration.abs(); F["frames to the end"] = F.groupby("play").frame.transform("max") - F.frame; last = F["frames to the end"]; C = []
    for n, q, raw in ((f"speed over {S_FAST:g}", F.speed > S_FAST, F.raw_speed > S_FAST), (f"acceleration over +{A_BIG:g}", F.acceleration > A_BIG, F.raw_acceleration > A_BIG), (f"acceleration under -{A_BIG:g}", F.acceleration < -A_BIG, F.raw_acceleration < -A_BIG),
                      (f"acceleration over {A_HUGE:g}, either way", A > A_HUGE, F.raw_acceleration.abs() > A_HUGE)):
        C.append({"value": n, "frames": int(q.sum()), "plays": F.play[q].nunique(), "in the last 3 frames": int((q & (last < 3)).sum()), "from raw x and y": int(raw.sum())} | {g: int((q & (F.position == g)).sum()) for g in POS})
    C = pd.DataFrame(C); top = F.assign(size=A).sort_values("size", ascending=False).drop_duplicates("play").head(6)
    # ---- jumps in the raw position. The vendor's speed is used here only as a check, never for a value
    g = pq.read_table(out_dir(cfg, "data") / "game_frames.parquet", columns=["unit_id", "k", "x", "y", "s"], filters=[("unit_id", "in", ids.tolist())]).to_pandas().sort_values(["unit_id", "k"]); g["step"] = np.hypot(g.x.diff(), g.y.diff()).where(g.unit_id == g.unit_id.shift())
    g = F[["play", "frame"]].merge(g, left_on=["play", "frame"], right_on=["unit_id", "k"], how="left"); assert len(g) == len(F) and g.s.notna().all(); jump = (g.step * 10 - g.s).abs() > 3; side = g.y.round(2) == 53.17; near = jump.copy()
    for d in (*range(-4, 0), *range(1, 5)):
        near |= jump.shift(d, fill_value=False) & (g.play == g.play.shift(d))
    big = (A > A_BIG).to_numpy(); J = [int(jump.sum()), g.play[jump].nunique(), int(big.sum()), int((big & near).sum()), int(side.sum()), g.play[side].nunique()]
    # ---- end of the play, raw against smoothed, spread
    E = pd.DataFrame(np.concatenate(E), columns=["before", "s", "a"]); q95 = lambda v: v.quantile(.95); e = E[E.before < 3].groupby("before").agg(plays=("s", "size"), s50=("s", "median"), s95=("s", q95), a50=("a", "median"), a95=("a", q95)).reset_index(); e["before"] = ["last frame", "one before", "two before"]
    e.columns = ["frame", "plays", "speed: middle change", "speed: 95% of frames under", "acceleration: middle change", "acceleration: 95% of frames under"]
    X = F.assign(s=(F.speed - F.raw_speed).abs(), a=(F.acceleration - F.raw_acceleration).abs()).groupby("position")[["s", "a"]]; D = pd.concat([X.median(), X.quantile(.95)], axis=1).loc[list(POS)].reset_index(); D.columns = ["position", "speed: middle difference", "acceleration: middle difference", "speed: 95% of frames under", "acceleration: 95% of frames under"]
    with Pool(6) as pool:                                                               # plots do not depend on each other
        jobs = [pool.apply_async(f, a) for f, a in ((plot_single, (P, shown, od)), (plot_lines, (P, shown, od)), (plot_by_frame, (B, od)), (plot_smoothing, (F[F.play.isin(list(P))], shown, od)), (plot_odd, (F[F.play.isin(top.play)], top, od)))]
        lb = plot_density(F, od); T = spread(F); [j.get() for j in jobs]
    T.to_csv(od / "spread.csv", index=False, float_format="%.3f"); report(od, F, T, C, top, J, e, D, lb, len(E) // 4)


def md(t, f=".2f"):
    return t.to_markdown(index=False, floatfmt=f, intfmt=",")


def report(od, F, T, C, top, J, e, D, lb, n_end):
    c = ["5%", "25%", "middle", "75%", "95%"]; sp = lambda w: md(T[T.what == w][["position", "players", "plays", "frames", "lowest", *c, "highest"]], ".1f"); pics = lambda n: ", ".join(f"[{g}]({n}_{g}.png)" for g in POS)
    L = ["# Speed layer: a first look at speed and acceleration", "", f"{F.play.nunique():,} game plays, {F.player.nunique()} development players, {len(F):,} frames. Look only: nothing was cut, sorted, removed or scored. Settings: LOG.md, 2026-12-22. **LB has only 2 players.**", "", SUMMARY, "",
         "## Spread by position", "", "Every frame counts the same inside a position. 5% to 95% is the middle 90%.", "", "**Speed, yd/s**", "", sp("speed"), "", "**Acceleration, yd/s²** (plus = speed going up, minus = speed going down)", "", sp("acceleration"), "",
         "## Plots", "", f"1. Single plays, 6 per position (LB: 3 from each of its 2 players): {pics('1_single_plays')}", "2. All frames: [everyone](2_all_frames_everyone.png), [each position](2_all_frames_positions.png). " + f"The color is on a log scale, so the pale boxes hold very few frames. LB is 1/7 of the everyone plot; leaving it out moves {lb:.1f}% of the plot's weight.",
         f"3. The same plays as lines: {pics('3_plays_as_lines')}", f"4. [By frame since the snap](4_by_frame.png), drawn while {LEAST} or more plays are left. Every frame is in by_frame.csv. Later frames come only from long plays, so a change late in the plot can also be a change in which plays are left.", "5. [Smoothing check](5_smoothing_check.png)", "6. [Impossible-looking values](6_impossible_looking.png)", "",
         "## Impossible-looking values", "", "Limits set before running: speed over 12 yd/s, acceleration over 12 or 20 yd/s². None was removed.", "", md(C), "", "The largest, one per play:", "", md(top[["position", "play", "player", "frame", "frames to the end", "speed", "acceleration", "raw_speed", "raw_acceleration"]].rename(columns={"raw_speed": "speed, raw", "raw_acceleration": "acceleration, raw"}).astype({"play": str, "player": str}), ".1f"), "",
         f"- **They mostly come from jumps in the tracked position.** {J[3]} of the {J[2]} frames over 12 yd/s² are within 4 frames of a raw step that differs from the vendor's own speed by more than 3 yd/s. (The vendor's speed is used only for this check.) All plays have {J[0]} such steps, in {J[1]} plays.",
         f"- **Some of the jumps are at the sideline.** The raw y stays at exactly 53.17 yd for a few frames, then jumps by up to about 1.4 yd. {J[4]} frames in {J[5]} plays have that value. While y is stuck, speed can read too low without looking impossible.",
         "- **The count is low partly because the worst plays were already gone.** When the plays were first built, any play with a vendor speed over 12 yd/s, a jump in vendor speed over 20 yd/s², or a position step over 1.5 yd was dropped.", "",
         "## Smoothing", "", "Difference between raw and smoothed (S1), all frames:", "", md(D), "", "The raw positions are already smooth when they come from the vendor, so 'raw' here is not unprocessed tracking.", "",
         "**The last two frames of a play are less certain, and the one before them slightly.** The play is cut at its end before smoothing, as in the path layer, so those frames have no later frames to lean on. This is how much they change if the later frames are used " + f"({n_end:,} plays that have them):", "", md(e), "",
         "## How the numbers are made", "", "- **Speed:** from x and y with S1 smoothing (5 frames). **Acceleration:** speed one frame later minus speed one frame before, divided by 0.2 s. On the last frame: the last minus the one before, divided by 0.1 s.",
         "- **Frame 0 is the snap frame,** as in the path layer. Pre-snap frames are used in the smoothing and are not saved.", "- **Speed is never below 0,** so tracking wobble while standing still reads as a small speed, not as 0.", "- **20 plays are not in this set:** step 4 already left out plays where the player never moves or has no usable path.", "",
         "## Files", "", "- vectors.parquet: one row per frame with player, play (the same play number as in the path files), position, frame, speed, acceleration.", "- spread.csv, by_frame.csv.", ""]
    (od / "report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
