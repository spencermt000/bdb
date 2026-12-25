"""Drawings of combine to games (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.fixed4match_plots"""
from . import speedtypes_run as R0  # noqa: F401

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import fixed4match as G
from .common import load_config, out_dir
from .fixed4match_run import BLOCKS, R1, R2, R8, SEED
from .turning_run import SIX

C = {"across": "#2a78d6", "games": "#eb6834", "combine": "#179f72"}; LAB = {"across": "combine to games", "games": "games to games", "combine": "combine to combine"}; GRAY, INK, MUTED = "#cfcfcf", "#1a1a1a", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "xtick.color": MUTED, "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.grid": False, "axes.facecolor": "white"})
SHORT = ["net turn", "bulge", "speed range", "speed variation", "sideways acc.", "net speed change", "average speed"]


def chart(od):
    S, H, Z = (pd.read_csv(od / f"tables/{n}.csv") for n in ("scores", "inside", "shuffled")); fig, ax = plt.subplots(figsize=(9, 5.6)); rows = [*BLOCKS, R8]; ax.axvline(50, color=INK, lw=1); ax.text(50, -1.0, "50 = chance", ha="center", fontsize=8, color=MUTED)
    for i, r in enumerate(rows):
        for k, dy in (("across", -.22), ("games", 0), ("combine", .22)):
            v = S[S.row == r] if k == "across" else H[(H.row == r) & (H.inside == k)]
            if len(v): v = v.iloc[0]; ax.plot([v.low, v.high], [i + dy] * 2, color=C[k], lw=2, solid_capstyle="round"); ax.plot(v["score, %"], i + dy, "o", color=C[k], ms=7, mec="white", mew=1.2, label=LAB[k] if i == 0 else None); left = k == "combine" and v.high > 60; ax.text(v.low - .5 if left else v.high + .5, i + dy, f"{v['score, %']:.1f}", va="center", ha="right" if left else "left", fontsize=8, color=INK)
    n = len(rows)
    for j, z in enumerate(Z.itertuples()): ax.plot([z[4], z[5]], [n + j * .3] * 2, color="#9a9a9a", lw=2); ax.plot(z[3], n + j * .3, "o", color="#9a9a9a", ms=6, mec="white")
    ax.set(yticks=[*range(n), n + .3], yticklabels=[*[r + (" (MAIN)" if r in (R1, R2) else "") for r in rows], "9. players shuffled (rows 1, 2 and 3)"], xlim=(42, 80), ylim=(n + .9, -.7), xlabel="how often he is closer to himself than to another player at his position, %"); ax.tick_params(length=0); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .2)); fig.savefig(od / "scores.png", dpi=140, bbox_inches="tight", facecolor="white"); plt.close(fig)


def players(od):
    Z = pickle.load(open(od / "work/scores.pkl", "rb")); rng = np.random.default_rng(SEED); fig = plt.figure(figsize=(15, 11.5)); sub = fig.subfigures(3, 2, wspace=.03, hspace=.06); cm = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f1f1f1", "#d6452a"]); fig.suptitle("Six random players, one per position: combine and game profile side by side", x=.015, y=1.045, ha="left", fontsize=13, fontweight="bold"); fig.text(.015, 1.01, "In spreads between players at his position. 0 = usual there. Left: how often he uses each type. Right: how he does them, only types with 10 of his pieces (white = too few). % = how often he was closer to himself.", fontsize=9, color=MUTED)
    for sf, p in zip(sub.ravel(), SIX):
        o = Z["out"]["main", p]; i = rng.integers(o["n"]); s = [100 * np.mean(o["across"][r][0][i][o["across"][r][2][i]]) for r in (R1, R2)]; ax = sf.subplots(1, 3, gridspec_kw={"width_ratios": [1.15, 1, 1], "wspace": .1, "left": .06, "right": .99, "top": .83, "bottom": .22}); a, b = (z[i] for z in o["profiles", R1]); y = np.arange(19); sf.text(.06, .94, f"{p} {Z['who'][p][i]}: row 1 {s[0]:.0f}%, row 2 {s[1]:.0f}%", fontsize=10.5, fontweight="bold"); u = ax[0]; u.axvline(0, color=GRAY, lw=1); u.hlines(y, a, b, color=GRAY, lw=1.2); u.plot(a, y, "o", color=C["combine"], ms=5.5, label="combine"); u.plot(b, y, "o", color=C["games"], ms=5.5, label="games"); m = max(3, np.nanmax(np.abs([a, b])) + .3); u.set(yticks=y, yticklabels=["still", *range(1, 19)], ylim=(18.6, -.6), xlim=(-m, m), title="how often, by type"); u.tick_params(length=0, labelsize=7.5); u.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.06), ncol=2)
        for v, z, t in zip(ax[1:], o["profiles", R2], ("how: combine", "how: games")): v.imshow(z[i].reshape(18, 7), cmap=cm, vmin=-3, vmax=3, aspect="auto"); v.set(xticks=range(7), xticklabels=SHORT, yticks=range(18), yticklabels=range(1, 19), title=t); v.tick_params(length=0, labelsize=7.5); plt.setp(v.get_xticklabels(), rotation=40, ha="right"); [w.set_visible(False) for w in v.spines.values()]
        ax[2].set_yticklabels([])
    fig.savefig(od / "six_players.png", dpi=110, bbox_inches="tight", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    od = out_dir(load_config(), "reports", "layers", "fixed4_combine_to_games"); chart(od); players(od); print("drawn")
