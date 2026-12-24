"""Layer 4, round 3: drawings (LOG.md, 2026-12-23). Plays and paths are drawn with round 1's code.

    .venv/bin/python -m p1.fixed4v3_plots     (sample IN1 IN2 OUT for the small sample)
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import fixed4 as F, fixed4_plots as PL, fixed4_run as R, fixed4v3 as E
from .fixed4v2_plots import _init, frames_of, label, moves
from .fixed4v3_run import where
from .speed_explore import BLUE, INK2, ORANGE, plt, save

ROWS = [j for j, n in enumerate(E.ALL) if j in E.columns("E")] + [j for j in range(len(E.ALL)) if j not in E.columns("E")]


def speed_line(ax, g, p, col, top):
    n = np.arange(len(g)) - p.first_frame; s = (n >= -4) & (n <= 8); ax.plot(n[s], g[s, 2], color=PL.PALE, lw=1.4); s = (n >= 0) & (n <= 4); ax.plot(n[s], g[s, 2], "-o", color=col, lw=2, ms=3.5); ax.set_ylim(0, top); ax.set_xlabel("frame of the piece")


def top_speed(rows): return max([frames_of(p)[p.first_frame:p.first_frame + 5, 2].max() for p in rows] + [1]) * 1.1


def type_pages(a):
    """As in round 1: average and 8 random pieces. The 6 features of the gap on top, the others in brackets."""
    od, l = a; P = PL._D[0]; d = od / "types" / R.tag("E", l); S = pd.read_parquet(d / "piece_types.parquet"); T = pd.read_csv(d / "types.csv"); A = np.load(d / "averages.npz")["scaled"]; rng = np.random.default_rng(PL.SEED); q = P.assign(type=S.type.astype(float), gap=S.gap, fits=S.fits)[P.used]; names = [(E.ALL[j] if j != F.RATIO else "1 - straight / actual") for j in ROWS]; names = [n if j in E.columns("E") else f"({n})" for n, j in zip(names, ROWS)]; m = max(3.2, np.abs(A).max() * 1.05)
    with PdfPages(d / "types.pdf") as pdf:
        for t in T.head(PL.SHOWN).itertuples():
            rows = PL.others(q[q.type == t.type], PL.EACH, rng); fig = plt.figure(figsize=(21, 6), layout="constrained"); g = fig.add_gridspec(2, PL.EACH + 3); b = fig.add_subplot(g[:, :3]); b.barh(range(12), A[t.type - 1][ROWS], height=.6, color=[BLUE] * 6 + [PL.PALE] * 6); b.axvline(0, color=INK2, lw=1); b.set_yticks(range(12), names); b.invert_yaxis(); b.set_xlim(-m, m * 1.45); b.set_xlabel("SDs from the average piece (net speed change: from 0).\nRight: middle value of its pieces"); half = max(rows.distance.max() * .6, .3) if len(rows) else 1; top = top_speed(rows.itertuples())
            for k, j in enumerate(ROWS): v = T.loc[t.type - 1, "middle " + E.ALL[j]]; v = 1 - v if j == F.RATIO else v; b.text(m * 1.42, k, f"{f'{v:+.2f}' if j == 11 else PL.num(v)} {E.UNITS[j] if E.UNITS[j] != 'share' else ''}", va="center", ha="right", fontsize=9)
            for c, p in enumerate(rows.itertuples()):
                x, y = fig.add_subplot(g[0, 3 + c]), fig.add_subplot(g[1, 3 + c]); f = frames_of(p); PL.draw_path(x, f, p.first_frame, half); x.set_title(f"{label(p)}\ngap {p.gap:.2f}{'' if p.fits else ' (over)'}", fontsize=8, loc="left"); speed_line(y, f, p, BLUE, top)
                if c == 0: x.set_ylabel("path, yd"); y.set_ylabel("speed, yd/s")
            fig.suptitle(f"Set E, limit {l:g}, type {t.type} of {len(T)}: {t.share_pct:.1f}% of pieces, {t.pieces_used:,} pieces, {t.players} players{' (TINY)' if t.tiny else ''}, closest type {t.closest_type} at {t.gap_to_closest:.2f}. Path: he starts out upward at the white dot, gray = just before and after"); pdf.savefig(fig); plt.close(fig)


def close_types(a):
    od, f = a; P = PL._D[0]; S = pd.read_parquet(od / "types/E_0.75/piece_types.parquet"); q = P.assign(type=S.type.astype(float))[P.used]; N = pd.read_csv(od / "checks/neighbors.csv"); rng = np.random.default_rng(PL.SEED)
    with PdfPages(f) as pdf:
        for t in N.itertuples():
            fig, ax = plt.subplots(4, 8, figsize=(21, 13), layout="constrained", height_ratios=(1.4, 1) * 2); ab = [PL.others(q[q.type == k], 8, rng) for k in (t[2], t[3])]; both = pd.concat(ab); half = max(both.distance.max() * .6, .3); top = top_speed(both.itertuples()); [x.axis("off") for x in ax.ravel()]
            for r, (rows, k, col) in enumerate(zip(ab, (t[2], t[3]), (BLUE, ORANGE))):
                for c, p in enumerate(rows.itertuples()):
                    x, y = ax[2 * r, c], ax[2 * r + 1, c]; x.axis("on"); y.axis("on"); g = frames_of(p); PL.draw_path(x, g, p.first_frame, half, col); x.set_title(f"type {k}: {label(p)}", fontsize=8, loc="left"); speed_line(y, g, p, col, top)
                    if c == 0: x.set_ylabel("path, yd"); y.set_ylabel("speed, yd/s")
            fig.suptitle(f"E 0.75: types {t[2]} (blue) and {t[3]} (orange), gap {t[4]:.2f}. Typical gap between two pieces of one type {t[5]:.2f}, one from each {t[6]:.2f}. They differ most in {t[7]}"); pdf.savefig(fig); plt.close(fig)


def old_pairs(a):
    """Round 2's 11 most different pairs, with their types in E."""
    od, f = a; P = PL._D[0]; T = pd.read_csv(od / "checks/round_2_pairs.csv")
    with PdfPages(f) as pdf:
        for s in range(0, len(T), 4):
            fig, ax = plt.subplots(4, 8, figsize=(22, 13), layout="constrained", height_ratios=(1.7, 1, 1, 1)); [x.axis("off") for x in ax.ravel()]
            for c, (_, t) in enumerate(T.iloc[s:s + 4].iterrows()):
                two = [P.loc[t.calm], P.loc[t.sudden]]; fs = [frames_of(p) for p in two]; vals = [F.values(g[p.first_frame:p.first_frame + 5][None]) for g, p in zip(fs, two)]; lt, la = (max(max(np.abs(v[i]).max() for v in vals) * 1.15, m) for i, m in ((0, 2), (1, 1))); top = top_speed(two); half = max(max(p.distance for p in two) * .6, .3); apart = t["E 0.75, calm"] != t["E 0.75, sudden"]
                for k, (p, g, v, col, n) in enumerate(zip(two, fs, vals, (BLUE, ORANGE), ("calm", "sudden"))):
                    x = ax[:, 2 * c + k]; [q.axis("on") for q in x]; PL.draw_path(x[0], g, p.first_frame, half, col); x[0].set_title(f"C type {t['C 0.75']}, now {'APART' if apart else 'TOGETHER'}: E type {t[f'E 0.75, {n}']}\n{label(p)}\nspeed change {t[f'{n} net change']:+.2f} yd/s\n{t[f'{n} shape']}{', TRACKING JUMP' if t[f'{n} position jump'] else ''}", fontsize=8.5, loc="left"); speed_line(x[1], g, p, col, top)
                    if k == 0: x[0].set_ylabel("path, yd"); x[1].set_ylabel("speed, yd/s")
                    moves(x[2], v[0][0], k, "turn, degrees", col, lt, k == 0); moves(x[3], v[1][0], k, "forward acceleration, yd/s²", col, la, k == 0)
            fig.suptitle("Round 2's most different pairs of the same type in C at 0.75, and their types in E at 0.75. Gray = just before and after"); pdf.savefig(fig); plt.close(fig)


def new_feature(od, P):
    """Net speed change before and after scaling."""
    q = P.used.to_numpy(); w = P.weight.to_numpy()[q]; w = 100 * w / w.sum(); v = P.net_speed_change.to_numpy()[q]; s = json.loads((od / "net_speed_change_scaling.json").read_text()); z = np.clip(E.signed_log(v, s["floor"]), s["low"], s["high"]) / s["sd"]; fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained"); lo, hi = (F.quantile(v, w, p) for p in (.005, .995))
    for x, u, b, t, m in ((ax[0], v, np.linspace(lo, hi, 80), "Net speed change as measured (outer 1% not shown), yd/s", s["floor"]), (ax[1], z, 80, "After scaling, SDs. 0 is still 0", np.log(2) / s["sd"])): x.hist(u, b, weights=w, color=BLUE); [x.axvline(k, color=ORANGE, lw=1.6) for k in (-m, m)]; x.set_xlabel(t); x.set_ylabel("% of pieces")
    fig.suptitle("Net speed change: left of 0 = slower at the end. Orange = floor (made-up steady run with 0.5x noise)"); save(fig, od / "features/net_speed_change.png")


def main():
    t0 = time.time(); v1, _, od = where(); P, z, sc, _ = R.load(v1); plays = pd.read_parquet(v1 / "work/plays.parquet"); P["play"] = np.repeat(np.arange(len(plays)), plays.pieces); at = PL.pick_plays(plays); new_feature(od, P); d = R.sub(od, "pairs")
    with Pool(6, initializer=_init, initargs=((P, z["frames"], z["offset"], sc),)) as pool: jobs = [pool.apply_async(f, (a,)) for f, a in (*((type_pages, (od, l)) for l in F.LIMITS), (PL.play_pages, (od, "E", .75, at)), (close_types, (od, d / "closest_types_E_0.75.pdf")), (old_pairs, (od, d / "round_2_pairs.pdf")))]; [j.get() for j in jobs]
    print(f"{time.time() - t0:.0f} s, {len(at)} plays")


if __name__ == "__main__":
    main()
