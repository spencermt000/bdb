"""Frame map, step 4: the pictures (LOG.md, 2026-12-23). Needs p1.framemap_final.

    .venv/bin/python -m p1.framemap_plots [sample]     -> out/reports/layers/frame_map/*.png
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm

from . import framemap as F, together as G
from .common import load_config, out_dir
from .framemap_view import NAME, colors
from .speed_explore import INK, INK2, plt, save
from .together_plots import SHADE
from .together_run import tracking
from .turning_run import SIX

MOMENTS, SEED = 6, 63
BLUE = LinearSegmentedColormap.from_list("blue", ["#e8f0fa", "#8ab8ee", "#257de0", "#0d3f7d"]); BOTH = LinearSegmentedColormap.from_list("both", ["#257de0", "#e9e9e6", "#eb6834"])
ONE = {l: LinearSegmentedColormap.from_list(l, ["#f1f1ee", SHADE[l][0], SHADE[l][1]]) for l in G.LAYERS}


def bare(a, t): a.set_xticks([]); a.set_yticks([]); a.grid(False); a.set_title(t, loc="left", fontsize=10); a.set_aspect("equal", "datalim"); [s.set_visible(False) for s in a.spines.values()]


def colored(a):
    """The map of one run colored by everything the user named. Hexagons: the middle value of the frames in them."""
    q, wk, od = a; d = pd.read_parquet(wk / "frames_placed.parquet", columns=["data", "position", "speed", "turning_rate", "placed_afterward", f"cluster_{q}", f"map_x_{q}", f"map_y_{q}", *[f"{l}_{c}" for l in G.LAYERS for c in ("position", "frames")]]); d = d[~d.placed_afterward & (d.position != "LB")]; x, y = d[f"map_x_{q}"].to_numpy(), d[f"map_y_{q}"].to_numpy(); c = d[f"cluster_{q}"].to_numpy().astype(int); k = c.max(); ext = (x.min(), x.max(), y.min(), y.max()); hexa = lambda ax, v, m, **kw: ax.hexbin(x[m], y[m], v[m], gridsize=75, extent=ext, reduce_C_function=np.median, mincnt=3, linewidths=0, **kw); ok = np.ones(len(d), bool)
    fig, ax = plt.subplots(3, 4, figsize=(17, 12.5), layout="constrained"); ax = ax.ravel(); i = np.random.default_rng(0).permutation(len(d))[:40000]; ax[0].scatter(x[i], y[i], s=2, c=np.array(colors(k))[c[i] - 1], lw=0); bare(ax[0], "clusters (numbers = cluster)")
    for j in range(1, k + 1): m = c[i] == j; H, xe, ye = np.histogram2d(x[i][m], y[i][m], bins=40, range=[ext[:2], ext[2:]]); u, v = np.unravel_index(H.argmax(), H.shape); ax[0].text(xe[u], ye[v], j, fontsize=11, fontweight="bold", ha="center", va="center", bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.8))
    game = (d.data == "games").to_numpy(); wg = np.where(game, .5 / game.sum(), .5 / (~game).sum()); h = ax[1].hexbin(x, y, 100 * (~game) * wg / wg.mean(), gridsize=75, extent=ext, reduce_C_function=np.sum, mincnt=3, linewidths=0); n = ax[1].hexbin(x, y, wg / wg.mean(), gridsize=75, extent=ext, reduce_C_function=np.sum, mincnt=3, linewidths=0); share = h.get_array() / n.get_array(); h.remove(); n.set_array(share); n.set_cmap(BOTH); n.set_norm(TwoSlopeNorm(50, 0, 100)); fig.colorbar(n, ax=ax[1], shrink=.7); bare(ax[1], "combine, % (games and combine count half each)")
    for a_, v, t, mx in ((ax[2], d.speed.to_numpy(), "speed, yd/s", 8), (ax[3], d.turning_rate.to_numpy(), "turning rate, °/s (none when standing at the snap)", 200)): m = np.isfinite(v); fig.colorbar(hexa(a_, v, m, cmap=BLUE, vmin=0, vmax=mx), ax=a_, shrink=.7); bare(a_, t)
    for j, l in enumerate(G.LAYERS):
        v = d[f"{l}_position"].to_numpy(); m = np.isfinite(v); fig.colorbar(hexa(ax[4 + j], v, m, cmap=ONE[l], vmin=0, vmax=1), ax=ax[4 + j], shrink=.7); bare(ax[4 + j], f"{l}: relative position"); v = d[f"{l}_frames"].to_numpy() / 10; m = np.isfinite(v); fig.colorbar(hexa(ax[8 + j], v, m, cmap=ONE[l], norm=LogNorm(.3, 5)), ax=ax[8 + j], shrink=.7, ticks=[.3, .5, 1, 2, 4], format="%g").minorticks_off(); bare(ax[8 + j], f"{l}: piece length, s")
    ax[7].axis("off"); ax[11].axis("off"); ax[7].text(0, .9, f"{q}: {NAME[q].lower()}.\n\nUsable frames, without LB.\nEach hexagon: the middle value of its frames.\nThe map is only for looking. Gaps and\ndistances on it can mislead.\nClusters were made on the full values,\nnot on the map.", va="top", color=INK2); save(fig, od / f"map_{q}.png", 85)
    fig, ax = plt.subplots(2, 6, figsize=(18, 6.6), layout="constrained")
    for r, w in enumerate(("games", "combine")):
        for j, p in enumerate(SIX): m = ((d.data == w) & (d.position == p)).to_numpy(); ax[r, j].hexbin(x, y, gridsize=60, extent=ext, mincnt=3, linewidths=0, cmap=LinearSegmentedColormap.from_list("g", ["#ececea", "#ececea"])); ax[r, j].hexbin(x[m], y[m], gridsize=60, extent=ext, mincnt=2, linewidths=0, cmap=BLUE, bins="log"); bare(ax[r, j], f"{p}, {w}")
    fig.suptitle(f"{q}: where each position is on the map (darker = more of its frames, gray = the whole map)"); save(fig, od / f"map_{q}_positions.png", 80)


def moments(a):
    """6 random moments of every cluster, from different players, on their paths."""
    q, wk, od, K = a; rng = np.random.default_rng(SEED); d = pd.read_parquet(wk / "frames_placed.parquet", columns=["data", "id", "player", "position", "route", "drill", "frame", "speed", "placed_afterward", f"cluster_{q}", *[f"{l}_{c}" for l in G.LAYERS for c in ("type", "position", "frames")]]); d = d[~d.placed_afterward & (d.position != "LB")]; cell = (d.data.astype(str) + d.position.astype(str)); w = 1 / cell.map(cell.value_counts()).to_numpy(); pick = []
    for c in range(1, K + 1):
        i = np.flatnonzero(d[f"cluster_{q}"].to_numpy() == c); seen, got = set(), []
        for j in rng.choice(i, min(len(i), 60), replace=False, p=w[i] / w[i].sum()):
            if d.player.iat[j] not in seen and len(got) < MOMENTS: seen.add(d.player.iat[j]); got.append(d.iloc[j])
        pick.append(got)
    al = [p for g in pick for p in g]; tr = {(t["data"], t["id"]): t for t in a_tracks(al)}; fig, ax = plt.subplots(K, MOMENTS, figsize=(15, 2.5 * K + .6), layout="constrained", squeeze=False)
    for c, g in enumerate(pick):
        for j in range(MOMENTS):
            b = ax[c, j]; b.axis("off")
            if j >= len(g): continue
            p = g[j]; t = tr[p.data, p.id]; x, y, cx, cy, f, P = t["X"], t["Y"], t["X"][p.frame], t["Y"][p.frame], p.frame, t["P"]; b.plot(x, y, color="#d2d2ce", lw=2.4, solid_capstyle="round"); dx, dy = np.gradient(x), np.gradient(y); L = np.maximum(np.hypot(dx, dy), 1e-6); nx, ny = -dy / L, dx / L; w_ = max(np.ptp(x), np.ptp(y), 2) * .56
            for l, o in zip(G.LAYERS, (0, .055, -.055)):
                s = next(((u, v) for u, v in P[l] if u <= f <= v and (f < v or v == len(x) - 1)), None)
                if s: r = np.arange(s[0], s[1] + 1); b.plot(x[r] + o * w_ * nx[r], y[r] + o * w_ * ny[r], color=SHADE[l][0], lw=1.7)
            b.plot(cx, cy, "o", ms=8, mfc=colors(K)[c], mec=INK, mew=1.3, zorder=9); b.plot(x[0], y[0], "o", ms=3.5, mfc="white", mec=INK2); mx, my = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2; b.set_xlim(mx - w_ * 1.25, mx + w_ * 1.25); b.set_ylim(my - w_, my + w_); b.set_aspect("equal", "box"); what = (str(p.route).lower().replace("_", " ") + " route" if p.route and p.route != "NONE" else "") if p.data == "games" else str(p.drill).lower().replace("_", " "); ty = "held" if p.angle_type == F.HELD else p.angle_type; b.set_title(f"{p.position}{', ' + (what if len(what) < 27 else what[:25] + '…') if what else ''}\n{p.speed:.1f} yd/s, {2 * w_:.0f} yd wide\npath {p.path_type}, speed {p.speed_type}, angle {ty}", fontsize=7, loc="left")
            if j == 0: b.text(-.06, .5, f"{c + 1}", transform=b.transAxes, fontsize=17, fontweight="bold", va="center", ha="right")
    fig.suptitle(f"{q}: 6 random moments of every cluster. Dot = where he is. Around it, the piece he is in: path (blue), speed (orange), angle (green). Gray = the whole play"); save(fig, od / f"moments_{q}.png", 80)


def a_tracks(al):
    from . import together_view as W
    cfg = load_config(); out = []
    for t in tracking(cfg, *W.find(cfg, sorted({int(p.id) for p in al if p.data == "games"}), sorted({int(p.id) for p in al if p.data == "combine"}))): D = W.record(t, "", ""); out.append({"data": t["data"], "id": t["id"], "X": np.array(D["x"]), "Y": np.array(D["y"]), "P": {l: [(p["a"], p["b"]) for p in D["speed_" if l == "speed" else l]] for l in G.LAYERS}})
    return out


def numbers(a):
    """How many clusters, PCA, what the clusters hold, real against slid."""
    wk, od, K = a; cu, ex = pd.read_csv(wk / "curves.csv"), pd.read_csv(wk / "explained.csv"); fig, ax = plt.subplots(2, 4, figsize=(16, 7.4), layout="constrained", sharex=True)
    for j, q in enumerate(F.RUNS):
        for r, (t, v) in enumerate(((cu, "agree"), (ex, "explained"))):
            m = t[t.run == q].groupby(["slid", "clusters"])[v].mean().unstack(0); b = ax[r, j]; [b.plot(m.index, m[s], color="#a9a9a5", lw=1.4, label="layers slid (3 draws)" if s == 1 else None) for s in (1, 2, 3)]; b.plot(m.index, m[0], color="#257de0", lw=2.2, marker="o", ms=4, label="real"); b.axvline(K[q], color=INK2, lw=.8, ls=":"); b.set_ylim(0, 1); r == 0 and (b.axhline(.8, color=INK2, lw=.8), b.set_title(f"{q}: {NAME[q].lower()}", loc="left", fontsize=10)); r and b.set_xlabel("number of clusters")
    ax[0, 0].set_ylabel("two halves of the players agree\n(1 = the same clusters)"); ax[1, 0].set_ylabel("share of all differences\nthe clusters explain"); ax[0, 0].legend(frameon=False, fontsize=9); fig.suptitle("How many clusters? Dotted line: the number used"); save(fig, od / "how_many_clusters.png", 90)
    Z = np.load(wk / "pca.npz"); keys = [(q, n) for q in F.RUNS for n in (("plain", "labels") if q[0] == "A" else ("plain",))]; fig, ax = plt.subplots(2, 6, figsize=(21, 8.2), layout="constrained", height_ratios=(1, 1.25)); rows = []
    for j, (q, n) in enumerate(keys):
        e, L, nm = (Z[f"{q}|0|{n}|{w}"] for w in ("share", "loads", "names")); b = ax[0, j]; b.bar(range(1, 11), 100 * e[:10], color="#257de0", width=.7); [b.plot(range(1, 11), 100 * Z[f"{q}|{v}|{n}|share"][:10], "_", color=INK, ms=11, label="slid" if v == 1 else None) for v in (1, 2, 3)]; b.set_title(f"{q}, {'made for labels' if n == 'labels' else 'plain PCA'}", loc="left", fontsize=10); b.set_xlabel("part"); b.set_xticks(range(1, 11)); b = ax[1, j]; b.imshow(100 * L[:, :4], cmap=BLUE, vmin=0, vmax=100, aspect="auto"); b.set_yticks(range(len(nm)), nm); b.set_xticks(range(4), [f"part {i + 1}" for i in range(4)]); b.grid(False)
        for u in range(len(nm)):
            for v in range(4): b.text(v, u, f"{100 * L[u, v]:.0f}", ha="center", va="center", fontsize=9, color="white" if L[u, v] > .55 else INK)
        for i in range(6): rows.append({"run": q, "version": n, "part": i + 1, "holds, %": 100 * e[i], "slid layers, %": 100 * np.mean([Z[f"{q}|{v}|{n}|share"][i] for v in (1, 2, 3)]), **{f"{x}, %": 100 * L[u, i] for u, x in enumerate(nm)}})
    ax[0, 0].set_ylabel("% of all differences it holds"); ax[0, 0].legend(frameon=False); ax[1, 0].set_ylabel("what each part is made of, %"); fig.suptitle("PCA of the four runs. Black dashes: the same with the layers slid"); save(fig, od / "pca.png", 85); pd.DataFrame(rows).to_csv(od / "pca.csv", index=False, float_format="%.3f")
    m = np.load(wk / "maps.npz"); fig, ax = plt.subplots(2, 4, figsize=(16, 8.4), layout="constrained")
    for j, q in enumerate(F.RUNS):
        for r in range(2): xy = m[f"{q}|{r}"]; ax[r, j].scatter(*xy.T, s=1.4, color="#257de0" if r == 0 else "#7d7d79", lw=0, alpha=.45); bare(ax[r, j], f"{q}, {'layers slid' if r else 'real'}")
    fig.suptitle("The 2D map, real and with the layers slid against each other (15,000 frames each)"); save(fig, od / "maps_real_and_slid.png", 85)


def tables(a):
    """Order and where-each-group-is, as tables with color."""
    q, od, K = a; O, W = pd.read_csv(od / "order.csv"), pd.read_csv(od / "where.csv"); m = O[O.run == q]; A, C = (m.pivot(index="cluster", columns="next", values=v).reindex(index=range(1, K + 1), columns=range(1, K + 1)).to_numpy() for v in ("share, %", "slid layers, %")); fig, ax = plt.subplots(1, 2, figsize=(5 + 1.15 * K, 1.8 + .42 * K), layout="constrained")
    for b, M, t in zip(ax, (A, C), ("real", "layers slid")):
        b.imshow(M, cmap=BLUE, vmin=0, vmax=max(np.nanmax(A), 1), aspect="auto"); b.grid(False); b.set_xticks(range(K), range(1, K + 1)); b.set_yticks(range(K), range(1, K + 1)); b.set_xlabel("next cluster"); b.set_ylabel("cluster now"); b.set_title(t, loc="left")
        for u in range(K):
            for v in range(K):
                if np.isfinite(M[u, v]): b.text(v, u, f"{M[u, v]:.0f}", ha="center", va="center", fontsize=8.5, color="white" if M[u, v] > .55 * np.nanmax(A) else INK)
    fig.suptitle(f"{q}: which cluster comes next in the same play, % of the times he leaves a cluster"); save(fig, od / f"order_{q}.png", 90)
    z = W[W.run == q]; fig, ax = plt.subplots(1, 3, figsize=(6 + 1.25 * K, 6), layout="constrained")
    for b, by in zip(ax, ("position", "route", "drill")):
        M = z[z.by == by].pivot(index="group", columns="cluster", values="share of its frames, %").reindex(columns=range(1, K + 1)).fillna(0); b.imshow(M, cmap=BLUE, vmin=0, vmax=max(40, M.to_numpy().max()), aspect="auto"); b.grid(False); b.set_yticks(range(len(M)), [str(s).lower().replace("_", " ") if by != "position" else s for s in M.index], fontsize=8); b.set_xticks(range(K), range(1, K + 1)); b.set_xlabel("cluster"); b.set_title({"position": "position", "route": "WR route, up to the throw", "drill": "combine drill"}[by], loc="left")
        for u in range(len(M)):
            for v in range(K): b.text(v, u, f"{M.iat[u, v]:.0f}", ha="center", va="center", fontsize=8, color="white" if M.iat[u, v] > .55 * max(40, M.to_numpy().max()) else INK)
    fig.suptitle(f"{q}: % of each group's usable frames in each cluster"); save(fig, od / f"where_{q}.png", 90)


def _do(a): a[0](a[1])


def main():
    small = "sample" in sys.argv; od = out_dir(load_config(), "reports", "layers", "frame_map"); wk = od / ("work_sample" if small else "work"); od = wk if small else od; C = pd.read_csv(od / "clusters.csv"); K = {q: int(C[C.run == q].cluster.max()) for q in F.RUNS}
    with Pool(7) as pool: pool.map(_do, [(numbers, (wk, od, K)), *[(moments, (q, wk, od, K[q])) for q in F.RUNS], *[(colored, (q, wk, od)) for q in F.RUNS], *[(tables, (q, od, K[q])) for q in F.RUNS]], chunksize=1)


if __name__ == "__main__":
    main()
