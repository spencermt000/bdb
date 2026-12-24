"""Layer 4, round 2: drawings (LOG.md, 2026-12-23). Type pages and plays are drawn with round 1's code.

    .venv/bin/python -m p1.fixed4v2_plots     (sample IN OUT for the small sample)
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import fixed4 as F, fixed4_plots as PL, fixed4_run as R, fixed4v2 as V
from .fixed4v2_run import NEW, where
from .speed_explore import BLUE, INK2, ORANGE, plt, save


def _init(q):
    PL._init(q)


def label(p):
    return f"{p.position}, {p.data if not p.drill else p.drill.lower().replace('_', ' ')[:22]}\n{p.data[0]}{p.id}, piece {p.piece}"


def pages(a):
    """Round 1's type pages, with the features that aren't in the gap marked."""
    v = a[1]; keep = list(PL.AFTER); PL.AFTER[:] = [n if j in V.columns(v) else f"({n})" for j, n in enumerate(keep)]
    try: PL.type_pages(a)
    finally: PL.AFTER[:] = keep


def frames_of(p):
    fr, off = PL._D[1], PL._D[2]; return fr[off[p.play]:off[p.play + 1]]


def moves(ax, y, i, what, color, lim, first):
    ax.axhline(0, color=INK2, lw=.8); ax.bar(range(1, 5), y, width=.6, color=color); ax.set_ylim(-lim, lim); ax.set_xticks(range(1, 5)); ax.set_xlabel("move")
    if first: ax.set_ylabel(what)


def sudden(a):
    """Pairs of pieces of one C type: the calmer one blue, the more sudden one orange. Path, speed, turn and forward acceleration of each move."""
    od, kind, f = a; P = PL._D[0]; T = pd.read_csv(od / "checks/suddenness_drawn.csv"); T = T[T.kind == kind]
    with PdfPages(f) as pdf:
        for s in range(0, len(T), 4):
            fig, ax = plt.subplots(4, 8, figsize=(22, 13), layout="constrained", height_ratios=(1.7, 1, 1, 1)); [x.axis("off") for x in ax.ravel()]
            for c, t in enumerate(T.iloc[s:s + 4].itertuples()):
                two = [P.loc[t.calm], P.loc[t.sudden]]; fs = [frames_of(p) for p in two]; cut = [g[p.first_frame:p.first_frame + 5][None] for g, p in zip(fs, two)]; vals = [F.values(q) for q in cut]; lt = max(max(np.abs(v[0]).max() for v in vals) * 1.15, 2); la = max(max(np.abs(v[1]).max() for v in vals) * 1.15, 1); top = max(q[0, :, 2].max() for q in cut) * 1.15; half = max(max(p.distance for p in two) * .6, .3)
                for k, (p, g, v, col) in enumerate(zip(two, fs, vals, (BLUE, ORANGE))):
                    x = ax[:, 2 * c + k]; [q.axis("on") for q in x]; PL.draw_path(x[0], g, p.first_frame, half, col); x[0].set_title(f"C type {t.type}: {label(p)}\nturn variation {p['turn variation']:.1f}°,\nacceleration range {p['acceleration range']:.1f} yd/s²", fontsize=8.5, loc="left"); n = np.arange(len(g)) - p.first_frame; q = (n >= -4) & (n <= 8); x[1].plot(n[q], g[q, 2], color=PL.PALE, lw=1.4); q = (n >= 0) & (n <= 4); x[1].plot(n[q], g[q, 2], "-o", color=col, lw=2, ms=3.5); x[1].set_ylim(0, top); x[1].set_xlabel("frame of the piece")
                    if k == 0: x[0].set_ylabel("path, yd"); x[1].set_ylabel("speed, yd/s")
                    moves(x[2], v[0][0], k, "turn, degrees", col, lt, k == 0); moves(x[3], v[1][0], k, "forward acceleration, yd/s²", col, la, k == 0)
            fig.suptitle(f"Two pieces of the same type in C at 0.75, {kind} in suddenness (turn variation and acceleration range). Games and 2025 only. Blue = calmer, orange = more sudden. Gray = just before and after"); pdf.savefig(fig); plt.close(fig)


def close_types(a):
    """The 5 closest pairs of types of one set: a page per pair, 8 random pieces each."""
    od, name, f, old = a; P = PL._D[0]; v, l = name.split(); src = od if v in V.IN else old; S = pd.read_parquet(src / "types" / R.tag(v, float(l)) / "piece_types.parquet"); q = P.assign(type=S.type.astype(float))[P.used]; N = pd.read_csv(od / "checks/neighbors.csv"); rng = np.random.default_rng(PL.SEED)
    with PdfPages(f) as pdf:
        for t in N[N.set == name].itertuples():
            fig, ax = plt.subplots(4, 8, figsize=(21, 13), layout="constrained", height_ratios=(1.4, 1) * 2); ab = [PL.others(q[q.type == k], 8, rng) for k in (t[2], t[3])]; both = pd.concat(ab); half = max(both.distance.max() * .6, .3); top = max(frames_of(p)[p.first_frame:p.first_frame + 5, 2].max() for p in both.itertuples()) * 1.1
            for r, (rows, k, col) in enumerate(zip(ab, (t[2], t[3]), (BLUE, ORANGE))):
                [x.axis("off") for x in ax[2 * r:2 * r + 2].ravel()]
                for c, p in enumerate(rows.itertuples()):
                    x, y = ax[2 * r, c], ax[2 * r + 1, c]; x.axis("on"); y.axis("on"); g = frames_of(p); PL.draw_path(x, g, p.first_frame, half, col); x.set_title(f"type {k}: {label(p)}", fontsize=8, loc="left"); n = np.arange(len(g)) - p.first_frame; s = (n >= -4) & (n <= 8); y.plot(n[s], g[s, 2], color=PL.PALE, lw=1.4); s = (n >= 0) & (n <= 4); y.plot(n[s], g[s, 2], "-o", color=col, lw=2, ms=3.5); y.set_ylim(0, top); y.set_xlabel("frame of the piece")
                    if c == 0: x.set_ylabel("path, yd"); y.set_ylabel("speed, yd/s")
            fig.suptitle(f"{name}: types {t[2]} (blue) and {t[3]} (orange), gap {t[4]:.2f}. Typical gap between two pieces of one type {t[5]:.2f}, one from each {t[6]:.2f}. They differ most in {t[7]}"); pdf.savefig(fig); plt.close(fig)


def years_plot(od):
    Y = pd.read_csv(od / "checks/years.csv"); Y = Y[~Y.set.str.contains("like")]; y = np.arange(len(Y)); fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for col, k, m in (("2023-24 against 2025, %", ORANGE, "as tracked"), ("2025 on the grid", BLUE, "2025 put on the 1/30 yd grid"), ("years shuffled", PL.PALE, "years shuffled between players")): ax.plot(Y[col], y, "o", color=k, ms=9, label=m)
    ax.set_yticks(y, [f"{s}  ({n} types)" for s, n in zip(Y.set, Y.types)]); ax.invert_yaxis(); ax.set_xlim(0, None); ax.set_xlabel("% of pieces that would have to change type to make 2023-24 and 2025 equal"); ax.legend(loc="lower right"); ax.set_title("Same drill and position: do 2023-24 and 2025 reps get the same types?", loc="left"); save(fig, od / "checks/years.png")


def main():
    t0 = time.time(); old, od = where(); P, z, sc, _ = R.load(old); plays = pd.read_parquet(old / "work/plays.parquet"); P["play"] = np.repeat(np.arange(len(plays)), plays.pieces); at = PL.pick_plays(plays); years_plot(od); d = R.sub(od, "pairs")
    with Pool(8, initializer=_init, initargs=((P, z["frames"], z["offset"], sc),)) as pool:
        jobs = [pool.apply_async(pages, ((od, v, l),)) for v, l in NEW] + [pool.apply_async(PL.play_pages, ((od, v, .75, at),)) for v in "CD"] + [pool.apply_async(sudden, ((od, k, d / f),)) for k, f in (("most different", "suddenness_most_different.pdf"), ("90 to 95th percentile", "suddenness_large.pdf"))] + [pool.apply_async(close_types, ((od, n, d / f"closest_types_{n.replace(' ', '_')}.pdf", old),)) for n in ("A 0.75", "C 0.75", "D 0.75")]; [j.get() for j in jobs]
    print(f"{time.time() - t0:.0f} s, {len(at)} plays")


if __name__ == "__main__":
    main()
