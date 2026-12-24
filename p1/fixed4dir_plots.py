"""Layer 4 with direction: the two charts of part 1 (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.fixed4dir_plots"""
from . import speedtypes_run as R0  # noqa: F401

import numpy as np
import pandas as pd

from .fixed4an_plots import DIV
from .fixed4dir_run import BASE, DIR, L4, STR, plus, where
from .speed_explore import BLUE, INK, INK2, ORANGE, plt, save


def pair(ax, T, rows, a, b, labels):
    for i, (x, y) in enumerate(rows):
        p, q = T.loc[x], T.loc[y]; ax.plot([p.value, q.value], [i, i], color="#d5d3cb", lw=3, zorder=1)
        for r, c, dy in ((p, INK2, .13), (q, BLUE, -.13)): ax.plot([r.low, r.high], [i + dy] * 2, color=c, lw=1.6, zorder=2); ax.plot(r.value, i, "o", color=c, ms=7, mec="white", mew=1, zorder=3)
    ax.set_yticks(range(len(rows)), labels); ax.set_ylim(len(rows) - .5, -.5); ax.axvline(50, color=INK, lw=1, ls=":")


def main():
    od, _ = where(); R = pd.read_csv(od / "tables/results.csv"); M = pd.read_csv(od / "tables/route_against_route.csv"); q = R[(R.check == "start 0") & (R.how == STR) & (R.what == "closer")]; fig, ax = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    t = q[q.label == "all"].set_index("description"); pair(ax[0], t, [(d, plus(d)) for d in BASE], "", "", BASE); ax[0].axvline(t.loc[DIR].value, color=ORANGE, lw=1.4); ax[0].text(t.loc[DIR].value - .1, 4.42, "direction alone", color=INK2, ha="right", fontsize=9); ax[0].set_title("By description", loc="left"); ax[0].set_xlabel("same route is closer, %")
    r = q[q.label != "all"]; a = r[r.description == L4].set_index("label"); b = r[r.description == plus(L4)].set_index("label"); o = (b.value - a.value).sort_values(ascending=False).index; T = pd.concat([a.rename(index=lambda s: s + "|0"), b.rename(index=lambda s: s + "|1")]); pair(ax[1], T, [(s + "|0", s + "|1") for s in o], "", "", o); ax[1].set_title("By route, layer 4 types", loc="left"); ax[1].set_xlabel("same route is closer, %")
    fig.legend([plt.Line2D([], [], marker="o", color=c, lw=1.6) for c in (INK2, BLUE)], ["without direction", "with direction"], loc="outside lower center", ncols=2, frameon=False); fig.suptitle("Does direction help find the route? Dotted = chance, thin lines = 95% ranges. The two sides have different scales"); save(fig, od / "direction_helps.png", 110)
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.6), layout="constrained")
    for x, d in zip(ax, (L4, plus(L4))):
        t = M[M.description == d]; V, lo, hi = (t.pivot(index="label", columns="other", values=c) for c in ("same is closer", "low", "high")); v = V.to_numpy(float); x.imshow(v - 50, cmap=DIV, vmin=-50, vmax=50, aspect="auto"); x.grid(False); x.set_xticks(range(len(v)), V.columns, rotation=45, ha="right"); x.set_yticks(range(len(v)), V.index); x.set_title(d, loc="left"); x.set_ylabel("route of the play"); x.set_xlabel("the other route"); x.tick_params(length=0)
        for i, j in zip(*np.nonzero(np.isfinite(v))): s = lo.iloc[i, j] > 50 or hi.iloc[i, j] < 50; x.text(j, i, f"{v[i, j]:.0f}", ha="center", va="center", fontsize=9, fontweight="bold" if s else "normal", color="white" if abs(v[i, j] - 50) > 28 else INK if s else "#7d7b75")
    fig.suptitle("How often a play with the same route is closer than one with the other route, %. 50 = mixed up. Bold = the 95% range leaves out 50"); save(fig, od / "route_against_route.png", 95)


if __name__ == "__main__":
    main()
