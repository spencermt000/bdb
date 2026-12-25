"""Phase 2: drawings for A4, A1 and A2.    .venv/bin/python -m p1.phase2_rows_plots [A4 A1 A2]"""
from . import speedtypes_run as R0  # noqa: F401

import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import fixed4dir as FD
from .common import load_config, out_dir
from .phase2_freq_plots import C, GRAY, INK, MUTED, NAME
from .phase2_rows import FULL, LAYERS, POSITIONS, SEED, SETS, SIDES, Rows
from .together_run import allowed, tracking

ROWC = {"fill B, no direction": "#f4b08c", "fill A": "#2a78d6", "fill B": "#eb6834", "fill A and B": "#7a5cc0", "past only": "#179f72"}


def root(): return out_dir(load_config(), "reports", "phase2")


def save(fig, f, dpi=120): fig.savefig(f, dpi=dpi, bbox_inches="tight", facecolor="white"); plt.close(fig)


def a4():
    """Every column's explained share, one panel per block, no cut-off layer."""
    q = pd.read_csv(root() / "A4/columns.csv"); q = q[q.frames == SETS[0]]; fig, ax = plt.subplots(3, 3, figsize=(13, 9.5), gridspec_kw={"hspace": .55, "wspace": .18}, sharey=True); fig.suptitle("Share of each column's spread explained by time since the snap, position and side, %", x=.125, ha="left", y=.95, fontsize=12, fontweight="bold"); P = [(f, l) for f in ("fill A", "fill B") for l in LAYERS] + [("past only", "past only")]
    for a, (f, l) in zip(ax.ravel(), P):
        z = q[q["in"].str.contains(f) & (q.block == l)]; x = np.arange(len(z)); a.bar(x, z["explained, both, %"].clip(lower=0), .75, color=C.get(l, MUTED)); a.plot(x, z["position alone, both, %"].clip(lower=0), ".", color=INK, ms=4); a.axhline(50, color=INK, lw=.8, ls=":"); a.set(ylim=(0, 100), title=f"{NAME.get(l, l)}" + ("" if l == f else f", {f}"))
        few = len(z) <= 10; short = [c.replace(f"{l}_", "").replace("past_", "").replace("_from_his_own_way", "").replace("_from_his_first_direction", "").replace("_", " ").replace("position", "place in piece") for c in z.column]
        if few: a.set_xticks(x, short, rotation=35, ha="right", fontsize=6.5)
        else: a.set_xticks([0, len(z) - 1], [short[0], short[-1]], fontsize=6.5); a.set_xlabel(f"{len(z)} columns", color=MUTED, fontsize=7)
    fig.text(.125, .0, "Bars: time, position and side. Black dots: position and side without time. Dotted line: 50%, the flag. Frames with no cut-off layer, players not learned from.", fontsize=7.5, color=MUTED); save(fig, root() / "A4/columns.png")


def a1():
    T = pd.read_csv(root() / "A1/scores.csv"); T = T[(T.position == "all") & (T.frames == SETS[0])]; rows = ["fill A", "fill B, no direction", "fill B", "fill A and B", "past only", "positions and lengths", "time since snap alone"]; qs = [("games", "position"), ("games", "moment"), ("games", "route"), ("combine", "position"), ("combine", "moment"), ("combine", "drill"), ("games", "real or slid"), ("games", "real or slid, without layer 4"), None, ("combine", "real or slid"), ("combine", "real or slid, without layer 4"), None]; fig, ax = plt.subplots(4, 3, figsize=(13, 11), gridspec_kw={"hspace": .5, "wspace": .1}, sharey=True); fig.suptitle("Guessed right from one frame, %, players not learned from", x=.125, ha="left", y=.935, fontsize=12, fontweight="bold")
    for a, k in zip(ax.ravel(), qs):
        if k is None: a.axis("off"); continue
        z = T[(T.data == k[0]) & (T.guessed == k[1])].set_index("row")
        for i, r in enumerate(rows):
            if r not in z.index: a.text(1, i, "not used here", va="center", fontsize=7, color=MUTED); continue
            v = z.loc[r]; a.barh(i, v["guessed right, %"], .55, color=ROWC.get(r, GRAY)); a.plot([v["right, low"], v["right, high"]], [i, i], color=INK, lw=1.2); a.text(v["right, high"] + 1.2, i, f"{v['guessed right, %']:.1f}", va="center", fontsize=7.5)
        a.axvline(z["always the most common, %"].iloc[0], color=INK, lw=.8, ls=":"); a.set_yticks(range(7), [{"positions and lengths": "place in piece and length"}.get(x, x) for x in rows]); a.set(xlim=(0, 108), title=f"{k[1]}, {k[0]}"); a.set_ylim(6.6, -.6); a.tick_params(length=0)
    fig.text(.125, .06, "Dotted line: always guessing the most common answer (50 for real or slid). Black line: 95% range. Moment is time itself, so time alone isn't used there. Frames with no cut-off layer.", fontsize=7.5, color=MUTED); save(fig, root() / "A1/guessed.png")


def a2():
    A = pd.read_csv(root() / "A2/agreement.csv"); A = A[(A.position == "all") & (A.frames == SETS[0])]; fs = [("games", "position"), ("games", "moment"), ("games", "route"), ("games", "target, plays with a yes"), ("games", "pressure allowed, plays with a yes"), ("combine", "position"), ("combine", "moment"), ("combine", "drill")]; rows = [("fill A", "all four"), ("fill B", "all four"), ("fill A and B", "all four"), ("past only", "past only"), *[("fill A and B", l) for l in LAYERS]]; name = ["fill A", "fill B", "fill A and B", "past only", *[f"{NAME[l]} alone, A and B" for l in LAYERS]]; fig, ax = plt.subplots(2, 4, figsize=(14, 6.6), gridspec_kw={"hspace": .35, "wspace": .1}, sharey=True); fig.suptitle("Share of the 20 nearest frames that agree, %", x=.125, ha="left", y=.96, fontsize=12, fontweight="bold")
    for a, (s, f) in zip(ax.ravel(), fs):
        z = A[(A.data == s) & (A.factor == f)].set_index(["row", "block"])
        for i, k in enumerate(rows): v = z.loc[k]; a.barh(i, v.value, .55, color=ROWC[k[0]] if i < 4 else C[k[1]], alpha=1 if i < 4 else .55); a.plot([v.low, v.high], [i, i], color=INK, lw=1.2); a.text(max(v.high, v.value) + 1.2, i, f"{v.value:.1f}", va="center", fontsize=7.5)
        for h, st in (("random", ":"), ("same time", "--"), ("same time and position", "-")):
            if f == "position" and h.endswith("position"): continue
            a.axvline(z.loc[(h, "luck")].value, color=INK, lw=.9, ls=st)
        a.set_yticks(range(8), name); a.set_ylim(7.6, -.6); a.set(xlim=(0, 105), title=f"{f}, {s}"); a.tick_params(length=0)
    fig.text(.125, .03, "Dotted: random frames. Dashed: frames within 0.3 s of the same time. Solid: same time and same position. Black line on a bar: 95% range. Frames with no cut-off layer.", fontsize=7.5, color=MUTED); save(fig, root() / "A2/agreement.png")


def cell(ax, sx, t, pc, fr, title):
    """His path with the frame marked, and the four strips under it."""
    game = t["data"] == "games"; k, x, y = np.asarray(t["k"]), np.asarray(t["x"], float), np.asarray(t["y"], float); h = np.radians(FD.own_way(t["left"], t["defense"]) if game else FD.first_way(k, x, y)); z = k >= 0; X, Y = x[z] - x[z][0], y[z] - y[z][0]; u, v = X * np.cos(h) - Y * np.sin(h), X * np.sin(h) + Y * np.cos(h); u = u * (-1 if u[np.argmax(np.abs(u))] < 0 else 1); ax.plot(u, v, color=GRAY, lw=1.5); ax.plot(u[:fr + 1], v[:fr + 1], color=INK, lw=1.5); ax.plot(u[0], v[0], "o", mfc="white", mec=INK, ms=4); ax.plot(u[fr], v[fr], "o", color="#d03b3b", ms=5); r = max(np.ptp(u), np.ptp(v), 4) * .56; ax.set(xlim=((u.min() + u.max()) / 2 - r, (u.min() + u.max()) / 2 + r), ylim=((v.min() + v.max()) / 2 - r, (v.min() + v.max()) / 2 + r)); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; ax.set_title(f"{title}\n{r / .56:.0f} yd box", fontsize=7); n = len(u) - 1
    for j, l in enumerate(LAYERS):
        for p in pc[pc.layer == l].itertuples():
            on = p.first_frame <= fr < p.last_frame or (fr == p.last_frame == n); sx.barh(j, p.last_frame - p.first_frame, .8, p.first_frame, color=C[l], alpha=.95 if on else .3, edgecolor="white", lw=.6)
            if on: sx.text(1.02, j, str(p.type), transform=sx.get_yaxis_transform(), va="center", fontsize=6.5)
    sx.axvline(fr, color="#d03b3b", lw=1); sx.set(xlim=(0, max(n, 1)), ylim=(3.5, -.5)); sx.set_yticks([]); sx.set_xticks([0, n], ["0", f"{n / 10:.1f} s"], fontsize=6); sx.tick_params(length=0, pad=1); [s.set_visible(False) for s in sx.spines.values()]


def page(a):
    side, pos, row, M = a; fig, ax = plt.subplots(12, 6, figsize=(13, 17), gridspec_kw={"height_ratios": [3, 1] * 6, "hspace": .75, "wspace": .28}); fig.suptitle(f"{pos}, {side}: 6 random moments and their nearest ones from 5 other plays, {row}", x=.125, ha="left", y=.925, fontsize=12, fontweight="bold")
    for i, q in enumerate(M):
        for j, (t, pc, fr, lab) in enumerate(q): cell(ax[2 * i, j], ax[2 * i + 1, j], t, pc, fr, lab)
        for j in range(len(q), 6): ax[2 * i, j].axis("off"); ax[2 * i + 1, j].axis("off")
    fig.text(.125, .085, f"Left column: the moment asked about. Red dot and line: the moment. Black: path up to it, {'his own way' if side == 'games' else 'first direction'} up, turned to the right. Strips from the top: path, speed, angle, layer 4, with the type at the moment.", fontsize=7.5, color=MUTED); save(fig, root() / f"A2/moments_{side}_{pos}_{row.replace(' ', '_')}.png", 85)


def moments():
    N = np.load(root() / "A2/found.npz"); cfg = load_config(); R = Rows(); Z = R.Z; tr = {(t["data"], t["id"]): t for t in tracking(cfg, *allowed(cfg))}; P = pd.read_parquet(root() / "pieces.parquet", columns=["data", "id", "layer", "first_frame", "last_frame", "type"]); P["data"] = P.data.astype(str); W, need = [], set(); ps, di, fr, pl = Z.position.to_numpy(str), list(zip(Z.data, Z.id)), Z.frame.to_numpy(int), Z.play.to_numpy()
    for s in SIDES:
        q = N[f"{s}|{SETS[0]}|asked"]
        for p in POSITIONS:
            pick = np.random.default_rng([SEED, 22, POSITIONS.index(p)]).choice(np.flatnonzero(ps[q] == p), 6, replace=False)
            for row in ("fill A and B", "past only"):
                n = N[f"{s}|{SETS[0]}|{row}"]; M = []
                for a in pick: v = n[a][n[a] >= 0]; v = v[np.sort(np.unique(pl[v], return_index=True)[1])][:5]; M.append([q[a], *v]); need |= {di[i] for i in M[-1]}
                W.append((s, p, row, M))
    P = P[pd.MultiIndex.from_frame(P[["data", "id"]]).isin(need)]; G = dict(list(P.groupby(["data", "id"]))); lab = lambda i: f"{ps[i]}, {fr[i] / 10:.1f} s, {(Z.route.iloc[i] if di[i][0] == 'games' else Z.drill.iloc[i]).lower().replace('_', ' ')[:22] or 'no route'}"; return [(s, p, row, [[(tr[di[i]], G[di[i]], fr[i], lab(i)) for i in m] for m in M]) for s, p, row, M in W]


def main():
    w = sys.argv[1:] or ["A4", "A1", "A2"]
    if "A4" in w: a4()
    if "A1" in w: a1()
    if "A2" in w:
        a2(); J = moments()
        with Pool(4) as p: p.map(page, J, chunksize=1)


if __name__ == "__main__":
    main()
