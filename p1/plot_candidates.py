"""Milestone 2 (finish): every §5.2 candidate on the same 20 known movements as the smoothing pilot, under S1.

    .venv/bin/python -m p1.plot_candidates

One figure per movement: the path (points coloured by progress) and one panel per candidate base vs progress (yd),
windowed ones with their 1.5 / 3 / 5 yd versions overlaid. F (facing) panels only for the two game plays.
Development players only. -> out/reports/candidates/figs/NN.png
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data, features as F
from .common import load_config, out_dir
from .pilot_smoothing import pick_known
from .preprocess import prep, prep_params

WCOL = {1.5: "#1f77b4", 3.0: "#ff7f0e", 5.0: "#2ca02c"}


def plot_one(tr, P, path, n):
    games = tr["kind"] == "game"
    pr = prep(tr["x"], tr["y"], start="first" if games else "move", p=P, o=tr.get("o") if games else None)
    d = F.compute(pr.steps, games=games, step=P.get("step_yd", 0.5), L=P.get("L", 1.0))
    bases = [b for b in F.BASE if games or not b.startswith("F")]
    nc = 6; nr = int(np.ceil((len(bases) + 1) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4 * nc, 2.6 * nr))
    axes = axes.ravel()
    ax = axes[0]
    sc = ax.scatter(pr.steps.x, pr.steps.y, c=pr.steps.p, s=6, cmap="viridis")
    ax.set_aspect("equal"); ax.set_title("path (colour = progress)", fontsize=8)
    for k, b in enumerate(bases, 1):
        ax = axes[k]
        if F.BASE[b]:
            for w in F.WINDOWS:
                ax.plot(d.p, d[F.wname(b, w)], lw=1, color=WCOL[w], label=f"{w:g} yd")
            if k == 1 or b in ("A3",):
                ax.legend(fontsize=6)
        else:
            ax.plot(d.p, d[b], lw=1, color="k")
        for _, g in d.groupby("piece"):
            ax.axvline(g.p.iloc[0], color="0.8", lw=0.5)
        ax.set_title(f"{b} ({F.GROUPS[b[0]]})" + (" signed" if b in F.SIGNED else ""), fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes[len(bases) + 1:]:
        ax.axis("off")
    name = tr.get("drill_name") or f"game {tr['pos_group']} {tr.get('route_ran', '')}"
    fig.suptitle(f"{n:02d} {name} (id {tr['id']}, {tr['pos_group']}); x axis = progress (yd)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig)
    return len(d)


def main():
    cfg = load_config(); P = prep_params(cfg)
    od = out_dir(cfg, "reports", "candidates", "figs")
    print("loading development drills and game sample (same draw as the pilot) ...", flush=True)
    drills = data.drill_trajectories(data.drill_reps(cfg), cfg)
    games = data.game_trajectories(data.game_sample(cfg, per_group=20, plays=30, seed=0), cfg)
    pick = pick_known(drills, games)
    assert not any(t["split"] == "test" for t in pick)
    t0 = time.time()
    for n, tr in enumerate(pick, 1):
        k = plot_one(tr, P, od / f"{n:02d}.png", n)
        print(f"  {n}/{len(pick)} {tr.get('drill_name') or 'game ' + tr['pos_group']}: {k} steps, "
              f"{time.time() - t0:.0f}s", flush=True)
    print(f"figures in {od}")


if __name__ == "__main__":
    main()
