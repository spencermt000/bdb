"""Phase 2: drawings for B5, B6, B7 and T2.    .venv/bin/python -m p1.phase2_freq_plots [B5 B6 B7 T2]"""
from . import speedtypes_run as R0  # noqa: F401

import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import load_config, out_dir

C = {"path": "#2a78d6", "speed": "#eb6834", "angle": "#179f72", "layer4": "#7a5cc0"}; NAME = {"path": "path", "speed": "speed", "angle": "angle", "layer4": "layer 4"}; GRAY, INK, MUTED = "#c9c9c9", "#1a1a1a", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 8, "axes.titlelocation": "left", "text.color": INK, "axes.titlecolor": INK})
KEY = "Path: shape at the same size, starts at the open dot. Speed: % of his max over the piece. Angle: degrees turned (up to 360) over seconds (up to 4). Layer 4: 0.4 s from the open dot, forward is up, 3 yd high."


def root(): return out_dir(load_config(), "reports", "phase2")


def averages():
    a = np.load(root() / "fill_a.npz"); u = np.load(load_config()["paths"]["out"] / "reports/layers/fixed4_v1_final/usual_shapes.npz"); return {"path": a["path"], "speed": a["speed"], "angle": a["angle"], "layer4": np.stack([u["sideways"], u["forward"]], 2)}


def draw(ax, layer, t, A):
    """The average of one type (0 = none: still or held)."""
    c = C[layer]; ax.set_xticks([]); ax.set_yticks([])
    if t == 0 or (layer == "angle" and t == 49): ax.text(.5, .5, "still" if layer == "layer4" else "held", transform=ax.transAxes, ha="center", va="center", color=MUTED); [s.set_visible(False) for s in ax.spines.values()]; return
    a = A[layer][t - 1]
    if layer == "path": ax.plot(a[:20], a[20:], color=c, lw=2); ax.plot(a[0], a[20], "o", mfc="white", mec=INK, ms=4); ax.set_aspect("equal"); ax.set(xlim=(-.35, 1.08), ylim=(-.5, .5)); [s.set_visible(False) for s in ax.spines.values()]
    elif layer == "speed": ax.plot(np.linspace(0, 1, 20), a[:20], color=c, lw=2); ax.set(ylim=(0, 105), xlim=(0, 1)); ax.set_yticks([0, 50, 100])
    elif layer == "angle": s = a[0] / max(a[1], 1); ax.plot([0, min(s, 4)], [0, a[0] * min(s, 4) / s], color=c, lw=2); ax.set(xlim=(0, 4), ylim=(0, 360)); ax.set_yticks([0, 180, 360]); ax.set_xticks([0, 2, 4])
    else: ax.plot(a[:, 0], a[:, 1], "-o", color=c, lw=2, ms=3); ax.plot(*a[0], "o", mfc="white", mec=INK, ms=4); ax.set_aspect("equal"); ax.set(xlim=(-1.6, 1.6), ylim=(-.3, 2.9)); [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(length=2, labelsize=6.5)


def strongest(R, n=10):
    """The n most extreme clear ratios each way. Ties (never happened): the most expected first."""
    q = R[R.clear.astype(bool)]; return q[q.ratio > 1].sort_values(["ratio", "expected"], ascending=False).head(n), q[q.ratio < 1].sort_values(["ratio", "expected"], ascending=[True, False]).head(n)


def short(v): v = str(v).replace("_", " "); v = v if len(v) < 5 else v.lower(); return v if len(v) <= 27 else v[:26] + "…"


def b5(a):
    layer, side = a; A = averages(); R = pd.read_csv(root() / f"B5/ratios_{layer}.csv", low_memory=False); hi, lo = strongest(R[R.data == side]); fig, ax = plt.subplots(4, 5, figsize=(13, 9.6), gridspec_kw={"hspace": .75, "wspace": .25}); fig.suptitle(f"{NAME[layer].capitalize()} types, {side}: where they are used much more and much less than usual", x=.125, ha="left", y=1.0, fontsize=12, fontweight="bold")
    for r0, q, t in ((0, hi, "More than usual"), (2, lo, "Less than usual")):
        z = ax[r0:r0 + 2].ravel(); z[0].text(0, 1.62, t, transform=z[0].transAxes, fontsize=10, fontweight="bold")
        for x in z[len(q):]: x.axis("off")
        for x, r in zip(z, q.itertuples()): draw(x, layer, int(r.type), A); f = {"coverage assignment, without NO_ASSIGNMENT": "assignment, without none"}.get(r.factor, r.factor); x.set_title(f"{f}: {short(r.level)}\ntype {int(r.type)}: {r.ratio:.1f}x ({r.low:.1f} to {r.high:.1f})\n{int(r.pieces)} pieces, {int(r.players)} players")
    fig.text(.125, .05, KEY, fontsize=7.5, color=MUTED); fig.savefig(root() / f"B5/{layer}_{side}.png", dpi=120, bbox_inches="tight", facecolor="white"); plt.close(fig)


def b6(_=None):
    U = pd.read_csv(root() / "B6/uncertainty.csv"); fig, axs = plt.subplots(2, 4, figsize=(13.5, 8), sharex="row", gridspec_kw={"height_ratios": [11, 4], "hspace": .3, "wspace": .12})
    for r, s in enumerate(("games", "combine")):
        fs = ["all together", "position", "lined up", "route", "coverage assignment", "coverage assignment, without NO_ASSIGNMENT", "blitzing", "formation", "coverage type", "pass rushers", "moment", "throw"] if s == "games" else ["all together", "position", "drill", "moment"]
        for j, l in enumerate(C):
            a = axs[r, j]; q = U[(U.data == s) & (U.layer == l) & (U.way == "type from the factor")].set_index("factor"); m = q["uncertainty gone, %"].max()
            for i, f in enumerate(fs):
                v = q.loc[f]; g = max(v["uncertainty gone, %"], 0); a.barh(i, g, height=.55, color=C[l]); a.text(max(g, v.high) + .012 * 40 * (1 if s == "combine" else .4), i, f"{g:.1f}", va="center", fontsize=7.5)
                if np.isfinite(v["shuffled, %"]): a.plot([max(v["shuffled, %"], 0)] * 2, [i - .38, i + .38], color=INK, lw=1.4)
            a.set_ylim(len(fs) - .4, -.6); a.set_yticks(range(len(fs)), ["assignment, without none" if "without" in f else f for f in fs] if j == 0 else [""] * len(fs)); a.set_title(f"{NAME[l]}, {s}", fontsize=9.5); a.tick_params(length=0)
    axs[0, 0].set_xlim(0, 18); axs[1, 0].set_xlim(0, 40); fig.suptitle("How much of the uncertainty about the type goes away when you know one thing, %", x=.125, ha="left", y=.95, fontsize=12, fontweight="bold"); fig.text(.125, .055, "Black mark: luck (shuffled labels). Each factor is scored on the pieces where it is filled, so bars of small groups (route, assignment) are not on the same pieces as the others.", fontsize=7.5, color=MUTED); fig.savefig(root() / "B6/uncertainty.png", dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig)


def top_pairs(q, n=20):
    """Furthest from 1 by the nearer end of the range."""
    q = q[q.clear.astype(bool)]; return q[q.ratio > 1].sort_values("low", ascending=False).head(n), q[q.ratio < 1].sort_values("high").head(n)


def b7(a):
    side, la, lb = a; A = averages(); R = pd.read_csv(root() / "B7/pairs.csv"); hi, lo = top_pairs(R[(R.data == side) & (R["first"] == la) & (R["second"] == lb)]); fig, ax = plt.subplots(8, 10, figsize=(15, 13.5), gridspec_kw={"hspace": .95, "wspace": .22}); fig.suptitle(f"{NAME[la].capitalize()} and {NAME[lb]}, {side}: types that happen together much more and much less than their own shares give", x=.125, ha="left", y=.945, fontsize=12, fontweight="bold")
    for r0, q, t in ((0, hi, "More together"), (4, lo, "Less together")):
        z = ax[r0:r0 + 4].reshape(-1, 2); z[0, 0].text(0, 1.58, t, transform=z[0, 0].transAxes, fontsize=10, fontweight="bold")
        for x in z[len(q):].ravel(): x.axis("off")
        for (x, y), r in zip(z, q.itertuples()): draw(x, la, int(r.a), A); draw(y, lb, int(r.b), A); x.set_title(f"{NAME[la]} {int(r.a)} + {NAME[lb]} {int(r.b)}\n{r.ratio:.2f}x ({r.low:.2f} to {r.high:.2f})", fontsize=7.5)
    fig.text(.125, .085, KEY, fontsize=7.5, color=MUTED); f = root() / f"B7/{la}_{lb}_{side}.png"; fig.savefig(f, dpi=110, bbox_inches="tight", facecolor="white"); plt.close(fig)


def t2(a):
    s, v = a; A = averages(); E = pd.read_csv(root() / "T2/each_type.csv"); q = E[(E["made on"] == s) & (E.set == v)].head(10); fig, ax = plt.subplots(5, 8, figsize=(15, 10), gridspec_kw={"hspace": .8, "wspace": .25}); fig.suptitle(f"The 10 largest combination types, made on {s}, {v}", x=.125, ha="left", y=.965, fontsize=12, fontweight="bold")
    for i, r in enumerate(q.itertuples()):
        z = ax[i % 5, 4 * (i // 5):4 * (i // 5) + 4]
        for x, l in zip(z, C): t = int(getattr(r, l)); draw(x, l, t, A); x.set_title(f"{NAME[l]} {'held' if l == 'angle' and t == 49 else 'still' if l == 'layer4' and t == 0 else t}")
        z[1].text(-1.25, 1.24, f"Type {int(r.type)}: {r.share:.1f}% of frames, {int(r.players)} players, {int(r.combinations):,} combinations", transform=z[1].transAxes, fontsize=8.5, fontweight="bold")
    fig.text(.125, .06, "Each type is drawn by its most common combination. " + KEY, fontsize=7.5, color=MUTED); fig.savefig(root() / f"T2/largest_{s}_{v.replace(' ', '_')}.png", dpi=110, bbox_inches="tight", facecolor="white"); plt.close(fig)


def knows(_=None):
    K = pd.read_csv(root() / "T2/knows_more.csv"); sets = ["four labels", "version 1", "twice as many", "as many", "half as many", "the combination as one label"]; fig, axs = plt.subplots(2, 4, figsize=(14, 5.6), sharey=True, gridspec_kw={"hspace": .5, "wspace": .1})
    for r, (s, ts) in enumerate((("games", ("position", "moment", "route")), ("combine", ("position", "moment", "drill")))):
        for j, t in enumerate(ts):
            a = axs[r, j]; q = K[(K.data == s) & (K.guessed == t)].set_index("from")
            for i, n in enumerate(sets): v = q.loc[n if n in q.index else f"{n}, made on {s}"]; a.barh(i, v["uncertainty gone, %"], height=.55, color="#2a78d6" if i == 0 else "#a9c7ee"); a.plot([v.low, v.high], [i, i], color=INK, lw=1.2); a.text(v.high + .8, i, f"{v['uncertainty gone, %']:.1f}", va="center", fontsize=7.5)
            a.set(xlim=(0, 58), title=f"{t}, {s}"); a.set_ylim(5.6, -.6); a.set_yticks(range(6), ["the four labels", "version 1", "version 2, twice as many", "version 2, as many", "version 2, half as many", "combination as one label"]); a.tick_params(length=0)
        axs[r, 3].axis("off")
    axs[0, 3].text(0, .5, "Dark: the four layers' types\nas four separate labels.\nLight: one label per frame.\nBlack line: 95% range.", fontsize=8.5, color=MUTED, va="center"); fig.suptitle("What one frame's type says about the play: uncertainty gone, %, players not learned from", x=.125, ha="left", y=.99, fontsize=12, fontweight="bold"); fig.savefig(root() / "T2/knows_more.png", dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig)


def _go(a): a[0](a[1])


def main():
    w = [x for x in sys.argv[1:]] or ["B5", "B6", "B7", "T2"]; L = list(C); J = []
    if "B5" in w: J += [(b5, (l, s)) for l in L for s in ("games", "combine")]
    if "B6" in w: J += [(b6, None)]
    if "B7" in w: J += [(b7, (s, L[i], L[j])) for s in ("games", "combine") for i in range(4) for j in range(i + 1, 4)]
    if "T2" in w: J += [(t2, (s, v)) for s in ("games", "combine", "both") for v in ("version 1", "as many")] + [(knows, None)]
    with Pool(8) as p: p.map(_go, J, chunksize=1)


if __name__ == "__main__":
    main()
