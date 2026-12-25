"""Phase 2, D12: drawings and the viewer.    .venv/bin/python -m p1.phase2_cost_plots"""
from . import speedtypes_run as R0  # noqa: F401

from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import together as G, together4_view as V4, together_view as W
from .phase2_cost import COST, LAYERS, OWN, POSITIONS, SIDES
from .phase2_freq_plots import C, GRAY, INK, MUTED, NAME
from .phase2_moves_plots import head, root
from .phase2_rows_plots import save
from .together_run import allowed, tracking
from .common import load_config


def chosen(U, s, l):
    """The 10 costliest and 10 cheapest pairs (half each if fewer than 20)."""
    q = U[(U.data == s) & (U.layer == l) & (U.position == "all") & (U.number == COST[1 if l == "speed" else 0])].sort_values("average", ascending=False); k = min(10, len(q) // 2); return q[:k].assign(kind="costliest"), q[len(q) - k:][::-1].assign(kind="cheapest")


def page(a):
    s, l, R = a; k = len(R); rows = max(1, int(np.ceil(k / 5))); fig, ax = plt.subplots(rows, 5, figsize=(14, 2.6 * rows + .5), gridspec_kw={"hspace": .6, "wspace": .2}, squeeze=False); head(fig, f"{NAME[l]}, {s}: speed around the costliest and cheapest changes of type", {1: 1.12, 2: 1.0}.get(rows, .95))
    for a_, (w, M, E) in zip(ax.ravel(), R):
        x = np.arange(-10, 21) / 10
        for e in E: a_.plot(x, e, color=C[l], lw=.8, alpha=.45)
        a_.plot(x, M, color=INK, lw=2); a_.axvspan(-.5, 1, color=GRAY, alpha=.2, lw=0); a_.axvline(0, color=INK, lw=.7, ls=":"); a_.set(ylim=(0, None), xlim=(-1, 2)); a_.set_title(f"{w.kind}: {w['from']} → {w.to}\n{w.average:.1f} {'frames to recover' if l == 'speed' else 'yd/s lost'}, {int(w.cuts):,} cuts", fontsize=8)
    for a_ in ax.ravel()[k:]: a_.axis("off")
    fig.text(.125, .02 if rows > 1 else -.12, "yd/s, seconds from the cut. Black: average of all its cuts. Colored: 8 random cuts from different players. Gray: the window. The numbers: average of the positions with 10 or more players.", fontsize=7.5, color=MUTED); save(fig, root() / f"D12/pairs_{s}_{l}.png", 95)


def shares():
    T = pd.read_csv(root() / "D12/players.csv"); fig, ax = plt.subplots(2, 4, figsize=(14, 7), gridspec_kw={"hspace": .4, "wspace": .12}, sharey=True); head(fig, "Is the cost the player's? Top: between-player share, %. Bottom: correlation between two halves of his games or reps", .96); vs = (("main", "#2a78d6", "real"), ("random frames", "#eb6834", "cuts at random frames"), ("players shuffled", GRAY, "players shuffled"))
    for j, (s, l) in enumerate([(s, l) for s in SIDES for l in ("angle", "layer4")]):
        for i, (c, lo, hi) in enumerate((("between players, %", "low", "high"), ("halves, correlation", "halves, low", "halves, high"))):
            a = ax[i, j]
            for d, (v, co, name) in enumerate(vs): z = T[(T.data == s) & (T.layer == l) & (T.position == "all") & (T.version == v)].set_index("number").loc[COST]; y = np.arange(7) + .22 * (d - 1); a.plot(z[c], y, "o", ms=4.5, color=co, label=name); a.hlines(y, z[lo], z[hi], color=co, lw=1.2) if v != "random frames" else None
            a.axvline(0, color=INK, lw=.7); a.set_xlim(*((-3, 3) if i == 0 else (-.3, .5))); a.set_yticks(range(7), COST); a.set_ylim(6.6, -.6); a.tick_params(length=0); a.set_title(f"{NAME[l]} cuts, {s}")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), fontsize=8, frameon=False, loc="lower right", ncol=3, bbox_to_anchor=(.9, .015)); fig.text(.125, .03, "Lines: 95% range. Path and speed cuts have too few cuts per player to draw (see the report). Positions equal.", fontsize=7.5, color=MUTED); save(fig, root() / "D12/players.png")


def main():
    cfg = load_config(); U = pd.read_csv(root() / "D12/usual_cost.csv"); Q = pd.read_parquet(root() / "D12/cuts.parquet"); tr = {(t["data"], t["id"]): t for t in tracking(cfg, *allowed(cfg))}; need = Q[["data", "id"]].drop_duplicates(); keys = list(map(tuple, need.to_numpy())); sp = {}
    for k in keys: t = tr[k]; sp[k] = G.speed_accel(t["x"], t["y"])[0][np.asarray(t["k"]) >= 0]
    J, show = [], {s: [] for s in SIDES}; rng = np.random.default_rng(12)
    for s in SIDES:
        for l in LAYERS:
            R = []
            for part in chosen(U, s, l):
                for _, w in part.iterrows():
                    z = Q[(Q.data == s) & (Q.layer == l) & (Q["from"] == w["from"]) & (Q.to == w.to)]; f = lambda r: (lambda v, i: np.where((i >= 0) & (i < len(v)), v[np.clip(i, 0, len(v) - 1)], np.nan))(sp[s, r.id], r.frame + np.arange(-10, 21)); M = np.nanmean([f(r) for r in z.sample(min(len(z), 1500), random_state=1).itertuples()], 0); e = z.sample(frac=1, random_state=2).drop_duplicates("player"); R.append((w, M, [f(r) for r in e[:8].itertuples()])); c = COST[1 if l == "speed" else 0]; mid = e.iloc[(e[c] - w.average).abs().argsort().to_numpy()[:20]].sample(2, random_state=3)
                    for r in mid.itertuples(): t = tr[s, r.id]; show[s].append((t, f"{NAME[l].capitalize()}, {w.kind}", f"{w['from']} → {w.to}: {W.label(t)}", [int(r.frame) - 5, int(r.frame) + 10, f"{NAME[l]} {w['from']} → {w.to}"]))
            J.append((s, l, R))
    with Pool(6) as p: p.map(page, J, chunksize=1); REC = {s: p.map(V4.w_record, show[s]) for s in SIDES}
    for s in SIDES: f = V4.build(REC[s], root() / f"D12/viewer_{s}.html"); print(f, len(REC[s]), "plays", round(f.stat().st_size / 1e6, 1), "MB")
    shares()


if __name__ == "__main__":
    main()
