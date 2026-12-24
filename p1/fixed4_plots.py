"""Layer 4: all drawings (LOG.md, 2026-12-23). Only reads what fixed4_run saved.

    .venv/bin/python -m p1.fixed4_plots features | types     (sample OUT for the small sample)
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import fixed4 as F
from .fixed4_run import SETS, load, sub, tag, where
from .speed_explore import BLUE, INK, INK2, ORANGE, POS, RAMP, name, plt, save

DARK, PALE, SHOWN, EACH, SEED = "#0d366b", "#b5b4ae", 40, 8, 20261227
AFTER = [n if j != F.RATIO else "1 - straight / actual" for j, n in enumerate(F.NAMES)]
num = lambda v: "-" if not np.isfinite(v) else f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}" if abs(v) >= .1 else f"{v:.4f}"


def turned(f, i):
    """x, y of a whole play, moved and turned so that frame i is at 0 and he starts out upward. Never mirrored."""
    a = np.radians(f[i, 3]); x, y = f[:, 0] - f[i, 0], f[:, 1] - f[i, 1]; return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)


def others(t, n, rng):
    """n random rows from different players."""
    return t.iloc[rng.permutation(len(t))].drop_duplicates("player").head(n)


def draw_path(ax, f, i, half, color=BLUE):
    x, y = turned(f, i); a, b = max(i - 4, 0), min(i + 9, len(f)); ax.plot(x[a:b], y[a:b], color=PALE, lw=1.4); ax.plot(x[i:i + 5], y[i:i + 5], "-o", color=color, lw=2, ms=3.5); ax.plot(0, 0, "o", ms=6, mfc="white", mec=INK, zorder=5); q = slice(i, i + 5); cx, cy = (x[q].min() + x[q].max()) / 2, (y[q].min() + y[q].max()) / 2; ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_aspect("equal", "box")


# ---------------------------------------------------------------- features
def before_after(P, sc, fk, f):
    q = P.used.to_numpy(); w = P.weight.to_numpy()[q]; R0 = P[list(F.NAMES)].to_numpy()[q]; S, Z = F.small(R0), F.scaled(R0, sc); fake = F.small(fk); fig, ax = plt.subplots(11, 2, figsize=(12, 25), layout="constrained")
    for j in range(11):
        lo, hi = (F.quantile(S[:, j], w, p) for p in (.0, .98)); mark = sc["floor"][j] if j != F.SPARC else np.median(fake[:, j]); a, b = ax[j]; a.hist(S[:, j], np.linspace(lo, hi, 70), weights=100 * w / w.sum(), color=BLUE); a.axvline(mark, color=ORANGE, lw=2); a.set_title(f"{AFTER[j]}: as measured (top 2% not shown)", loc="left"); a.set_xlabel(F.UNITS[j]); a.set_ylabel("% of pieces")
        b.hist(Z[:, j], 70, weights=100 * w / w.sum(), color=BLUE); b.axvline(F.scaled(R0[:1] * 0 + np.where(np.arange(11) == F.RATIO, 1 - mark, mark), sc)[0, j], color=ORANGE, lw=2); b.set_title("after " + ("" if j == F.SPARC else "log, ") + "caps and scaling", loc="left"); b.set_xlabel("SDs from the average")
    fig.suptitle("The 11 features before and after. Orange = floor (made-up straight, steady run with 0.5x noise; for SPARC its middle value, which is not a floor)"); save(fig, f)


def heat(T, title, f):
    V = T.to_numpy(); fig, ax = plt.subplots(figsize=(9.5, 8), layout="constrained"); im = ax.imshow(np.abs(V), cmap=RAMP, vmin=0, vmax=1); ax.grid(False); ax.set_xticks(range(11), F.NAMES, rotation=45, ha="right"); ax.set_yticks(range(11), AFTER)
    for i in range(11):
        for j in range(11): ax.text(j, i, f"{V[i, j]:.2f}", ha="center", va="center", color="white" if abs(V[i, j]) > .6 else INK, fontsize=8)
    ax.set_xticks(range(11), AFTER, rotation=45, ha="right"); fig.colorbar(im, label="size of the correlation, sign dropped", shrink=.7); ax.set_title(title, loc="left"); save(fig, f)


def noise_plot(N, f):
    G = ("all", *F.SPEEDS); fig, ax = plt.subplots(2, 5, figsize=(18, 9), layout="constrained", sharey=True)
    for c, g in enumerate(G):
        for r, col in enumerate(("rank correlation", "typical change, SD")):
            for m, k in ((.5, BLUE), (1., ORANGE)):
                t = N[(N.noise == str(m)) & (N["average speed"] == g)].set_index("feature").reindex(F.NAMES); ax[r, c].plot(t[col], range(11), "o", color=k, ms=8, label=f"{m:g}x noise")
            ax[r, c].set_xlim(0, 1.02 if r == 0 else max(1.02, N[col].max() * 1.05)); ax[r, c].set_xlabel(col + (" with the clean piece" if r == 0 else "")); ax[r, c].set_title(("all speeds" if c == 0 else g + " yd/s") + f", {int(t.pieces.iloc[0]):,} pieces" if len(t.dropna()) else g, loc="left")
    ax[0, 0].set_yticks(range(11), AFTER); ax[0, 0].invert_yaxis(); ax[0, 0].legend(loc="lower left"); fig.suptitle("How well each feature survives tracking noise. Top: 1 = same order of pieces. Bottom: middle change in SDs, 0 = no change"); save(fig, f)


def disagree(P, fr, off, f, n=4):
    """Bulge, net turn and straight / actual against each other, and the pieces where their ranks differ most."""
    t = P[P.used].reset_index(drop=True); V = F.ranks(F.small(t[list(F.NAMES)].to_numpy())) / len(t) * 100; pairs = ((3, 2), (4, 2), (3, 4)); fig, ax = plt.subplots(3, 1 + 2 * n, figsize=(26, 9.5), layout="constrained", width_ratios=[1.6] + [1] * 2 * n)
    for r, (a, b) in enumerate(pairs):
        x = ax[r, 0]; h = x.hexbin(V[:, a], V[:, b], gridsize=45, cmap=RAMP, bins="log", mincnt=1); x.set_xlabel(f"{AFTER[a]}, rank in %"); x.set_ylabel(f"{AFTER[b]}, rank in %"); fig.colorbar(h, ax=x, label="pieces"); d = V[:, a] - V[:, b]; c = 1
        for sign in (1, -1):
            for i in t.assign(d=sign * d).sort_values("d", ascending=False, kind="stable").drop_duplicates("player").head(n).index:
                p = t.loc[i]; g = fr[off[p.play]:off[p.play + 1]]; draw_path(ax[r, c], g, p.first_frame, max(p.distance * .65, .15), BLUE if sign > 0 else ORANGE); ax[r, c].set_title(f"{AFTER[a]}: rank {V[i, a]:.0f}\n{AFTER[b]}: rank {V[i, b]:.0f}\nbulge {p.bulge:.3f}, net {p['net turn']:.0f}°,\nratio {p['straight / actual']:.3f}, {p.distance:.1f} yd", fontsize=8, loc="left"); c += 1
    fig.suptitle("Bulge, net turn and straight / actual: how much they repeat each other, and the pieces where they disagree most (blue: first one higher, orange: second one higher)\nColored = the piece, gray = just before and after. White dot = start. He starts out upward. Yards, and each drawing has its own scale"); save(fig, f, 90)


# ---------------------------------------------------------------- types
def type_pages(a):
    od, v, l = a; P, fr, off, sc = _D; d = od / "types" / tag(v, l); S = pd.read_parquet(d / "piece_types.parquet"); T = pd.read_csv(d / "types.csv"); A = np.load(d / "averages.npz")["scaled"]; rng = np.random.default_rng(SEED); q = P.assign(type=S.type.astype(float), gap=S.gap, fits=S.fits)[P.used]
    with PdfPages(d / "types.pdf") as pdf:
        for t in T.head(SHOWN).itertuples():
            rows = others(q[q.type == t.type], EACH, rng); fig = plt.figure(figsize=(21, 6), layout="constrained"); g = fig.add_gridspec(2, EACH + 3); b = fig.add_subplot(g[:, :3]); z = A[t.type - 1]; b.barh(range(11), z, height=.6, color=BLUE); b.axvline(0, color=INK2, lw=1); b.set_yticks(range(11), AFTER); b.invert_yaxis(); m = max(3.2, np.abs(A).max() * 1.05); b.set_xlim(-m, m * 1.45); b.set_xlabel("SDs from the average piece. Right: middle value of its pieces")
            mid = T.loc[t.type - 1, ["middle " + n for n in F.NAMES]].to_numpy(float).copy(); mid[F.RATIO] = 1 - mid[F.RATIO]
            for j in range(11): b.text(m * 1.42, j, f"{num(mid[j])} {F.UNITS[j] if F.UNITS[j] != 'share' else ''}", va="center", ha="right", fontsize=9)
            half = max(rows.distance.max() * .6, .3) if len(rows) else 1; top = max([fr[off[p.play]:off[p.play + 1], 2][p.first_frame:p.first_frame + 5].max() for p in rows.itertuples()] + [1]) * 1.1
            for c, p in enumerate(rows.itertuples()):
                f = fr[off[p.play]:off[p.play + 1]]; x, y = fig.add_subplot(g[0, 3 + c]), fig.add_subplot(g[1, 3 + c]); draw_path(x, f, p.first_frame, half); x.set_title(f"{p.position}, {p.data if not p.drill else p.drill.lower().replace('_', ' ')[:22]}\n{p.data[0]}{p.id}, piece {p.piece}\ngap {p.gap:.2f}{'' if p.fits else ' (over)'}", fontsize=8, loc="left"); k = np.arange(len(f)) - p.first_frame; s = (k >= -4) & (k <= 8); y.plot(k[s], f[s, 2], color=PALE, lw=1.4); s = (k >= 0) & (k <= 4); y.plot(k[s], f[s, 2], "-o", color=BLUE, lw=2, ms=3.5); y.set_ylim(0, top); y.set_xlabel("frame of the piece")
                if c == 0: x.set_ylabel("path, yd"); y.set_ylabel("speed, yd/s")
            fig.suptitle(f"Version {v}, limit {l:g}, type {t.type} of {len(T)}: {t.share_pct:.1f}% of pieces, {t.pieces_used:,} pieces, {t.players} players{' (TINY)' if t.tiny else ''}, closest type {t.closest_type} at {t.gap_to_closest:.2f}. Path: he starts out upward at the white dot, gray = just before and after"); pdf.savefig(fig); plt.close(fig)


def pick_plays(pl):
    """3 random plays per position from different players where possible, one rep of each drill."""
    rng = np.random.default_rng(SEED); out = []; pl = pl[pl.pieces > 0]
    for g in POS:
        t = pl[(pl.data == "games") & (pl.position == g)]; t = t.iloc[rng.permutation(len(t))]; o = pd.concat([t.drop_duplicates("player"), t[t.player.duplicated()]]).head(3); out += o.index.tolist()
    c = pl[(pl.data == "combine") & (pl.position != "LB")]
    for _, t in c.groupby("drill"): out.append(int(rng.choice(t.index)))
    return out


def play_pages(a):
    od, v, l, at = a; P, fr, off, _ = _D; S = pd.read_parquet(od / "types" / tag(v, l) / "piece_types.parquet"); q = P.assign(type=S.type.astype(float), fits=S.fits); q = {k: t for k, t in q[q.play.isin(at)].groupby("play")}
    with PdfPages(od / "types" / f"plays_{v}.pdf") as pdf:
        for s in range(0, len(at), 4):
            fig, ax = plt.subplots(2, 4, figsize=(24, 11), layout="constrained", height_ratios=(1.7, 1)); [x.axis("off") for x in ax.ravel()]
            for c, i in enumerate(at[s:s + 4]):
                f, t = fr[off[i]:off[i + 1]], q[i]; x, y = ax[:, c]; x.axis("on"); y.axis("on"); p0 = t.iloc[0]; mid = f[:, :2].mean(0)
                e = t.last_frame.max(); x.plot(f[e:, 0], f[e:, 1], color=PALE, lw=2); y.plot(np.arange(e, len(f)), f[e:, 2], color=PALE, lw=2); size = max(np.ptp(f[:, 0]), np.ptp(f[:, 1]), 2.); high = 0
                for k, p in enumerate(t.itertuples()):
                    z = slice(p.first_frame, p.last_frame + 1); col = PALE if p.is_still else (BLUE, DARK)[k % 2]; lab = "s" if p.is_still else f"{p.type:.0f}" + ("" if p.used else "*") + ("" if p.fits else "x"); x.plot(f[z, 0], f[z, 1], color=col, lw=2.4); x.plot(*f[p.first_frame, :2], "o", ms=3.5, color=col); y.plot(np.arange(p.first_frame, p.last_frame + 1), f[z, 2], color=col, lw=2.4)
                    if not p.is_still or k == 0 or not t.is_still.iloc[k - 1]:
                        w = np.radians(f[p.first_frame + 2, 3]); o = size * .035; x.annotate(lab, (f[p.first_frame + 2, 0] + o * np.cos(w), f[p.first_frame + 2, 1] - o * np.sin(w)), ha="center", va="center", fontsize=7.5, color=INK); y.annotate(lab, ((p.first_frame + p.last_frame) / 2, 1), (0, 3 + 9 * (k % 2)), xycoords=("data", "axes fraction"), textcoords="offset points", ha="center", fontsize=7.5, annotation_clip=False)
                x.plot(*f[0, :2], "o", ms=7, mfc="white", mec=INK, zorder=6); r = size * .58; cx, cy = (f[:, :2].min(0) + f[:, :2].max(0)) / 2; x.set_xlim(cx - r, cx + r); x.set_ylim(cy - r, cy + r); x.set_aspect("equal", "box"); x.set_title(f"{name(p0.position)}, " + (f"play {p0.id} {p0.route}" if p0.data == "games" else f"rep {p0.id}, {p0.drill.lower().replace('_', ' ')}"), loc="left"); y.set_ylim(0, f[:, 2].max() * 1.1 + .1); y.set_ylabel("speed, yd/s"); y.set_xlabel("frames since the start"); x.set_xlabel("yards, as tracked")
            fig.suptitle(f"Version {v}, limit {l:g}. Each color change = a new piece of 4 moves, number = its type. * = typed afterward, x = over the limit, s = still, gray end = moves left over, white dot = start"); pdf.savefig(fig); plt.close(fig)


def _init(q):
    global _D
    _D = q


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); od, _ = where(); P, z, sc, fw = load(od); plays = pd.read_parquet(od / "work/plays.parquet"); fr, off = z["frames"], z["offset"]; P["play"] = np.repeat(np.arange(len(plays)), plays.pieces)
    if "features" in sys.argv:
        d = sub(od, "features"); before_after(P, sc, z["fake"], d / "before_after.png"); heat(pd.read_csv(d / "rank_correlations.csv", index_col=0), "How much the features repeat each other (rank correlation)", d / "rank_correlations.png"); noise_plot(pd.read_csv(d / "noise.csv"), d / "noise.png"); disagree(P, fr, off, d / "bulge_net_turn_ratio.png"); say("features")
    if "types" in sys.argv:
        at = pick_plays(plays); keep = set(at)
        with Pool(8, initializer=_init, initargs=((P, fr, off, sc),)) as pool: a = [pool.apply_async(type_pages, ((od, v, l),)) for v, l in SETS] + [pool.apply_async(play_pages, ((od, v, .75, at),)) for v in "AB"]; [x.get() for x in a]
        say(f"types, {len(keep)} plays")


if __name__ == "__main__":
    main()
