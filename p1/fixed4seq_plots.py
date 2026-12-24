"""Layer 4, analysis 2: drawings from the saved tables (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.fixed4seq_plots       (sample OUT for the small sample)
"""
from . import speedtypes_run as R0  # noqa: F401

import sys

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from .common import load_config
from .fixed4an_plots import DIV, nice
from .fixed4seq_run import ALL3, ALL4, L4, LEN, MIX, MIXG, NO, ORDER, POS, S18, SEED, SH, SIX, SL, STR, where
from .speed_explore import BLUE, INK, INK2, ORANGE, plt, save
from .together_run import allowed, tracking

PALE, SOFT = "#a9a79f", LinearSegmentedColormap.from_list("soft", ["#f0a27f", "#f3f1ec", "#9cc4f2"])


def dots(ax, T, ys, chance=None, names=None):
    """One row per description: strict (filled), slip (open), no order (square)."""
    for i, d in enumerate(ys):
        for how, dy, st in ((STR, -.14, dict(marker="o", color=BLUE)), (SL, .14, dict(marker="o", color=ORANGE)), (NO, 0, dict(marker="s", color=INK2))):
            r = T[(T.description == d) & (T.how == how)]
            if len(r): r = r.iloc[0]; ax.plot([r.low, r.high], [i + dy] * 2, color=st["color"], lw=2); ax.plot(r.value, i + dy, ms=6, **st)
    ax.set_yticks(range(len(ys)), names or ys); ax.set_ylim(len(ys) - .5, -.5)
    if chance is not None: ax.axvline(chance, color=INK, lw=1, ls=":")


def main_chart(od, R):
    q = R[(R.check == "start 0") & (R.label == "all")]; fig, ax = plt.subplots(2, 2, figsize=(14, 12), layout="constrained", sharey=True)
    for j, g in enumerate(("games", "combine")):
        for i, w in enumerate(("closer", "ten")):
            t = q[(q.group == g) & (q.what == w)]; c = 50 if w == "closer" else t[t.description == "chance"].value.iloc[0]; dots(ax[i, j], t, ORDER, c); ax[i, j].set_title(f"{'WR routes, games' if g == 'games' else 'Drills, combine'}: {'how often the same one is closer, %' if w == 'closer' else 'the 10 closest plays with the same one, %'}", loc="left", fontsize=10); [ax[i, j].axhline(y, color="#d8d6ce", lw=.8) for y in (3.5, 5.5, 8.5, 11.5, 13.5)]
    h = [plt.Line2D([], [], marker=m, color=c, lw=2, label=l) for m, c, l in (("o", BLUE, STR), ("o", ORANGE, SL), ("s", INK2, NO))]; fig.legend(handles=h, loc="outside lower center", ncols=3, frameon=False); fig.suptitle("Do two plays with the same route or drill look more alike? Dotted line = chance, line = 95% range. The two sides have different scales"); save(fig, od / "main.png", 90)


def check_chart(od, R):
    ck = [("start 0", "start 0"), ("start 1", "start 1"), ("start 2", "start 2"), ("start 3", "start 3"), ("start 0 against start 2", "0 against 2"), ("0.5x noise", "0.5x noise"), ("length within 90%", "length within 90%"), ("ended at the throw", "ended at the throw")]; ds = ((L4, BLUE, "-"), (S18, INK2, "--"), (SIX, ORANGE, "-"), (ALL3, "#7a5cc0", "--")); q = R[(R.label == "all") & (R.what == "closer") & (R.how == STR)]; fig, ax = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    for a, g in zip(ax, ("games", "combine")):
        c = [x for x in ck if g == "games" or x[0] != "ended at the throw"]
        for k, (d, col, ls) in enumerate(ds): t = q[(q.group == g) & (q.description == d)].set_index("check").reindex([x[0] for x in c]); x = np.arange(len(c)) + (k - 1.5) * .12; a.vlines(x, t.low, t.high, color=col, lw=2); a.plot(x, t.value, "o", color=col, ms=6, label=d)
        a.set_xticks(range(len(c)), [x[1] for x in c], rotation=25, ha="right"); a.set_title(f"{'WR routes, games' if g == 'games' else 'Drills, combine'}: same one is closer, %", loc="left"); a.axhline(50, color=INK, ls=":", lw=1) if g == "games" else None
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False); fig.suptitle("The checks, strictly in time. Lines = 95% ranges. The two sides have different scales"); save(fig, od / "checks.png", 95)


def matrix(ax, M, group, d, how):
    t = M[(M.group == group) & (M.description == d) & (M.how == how)]; V = t.pivot(index="label", columns="other", values="same is closer"); lo = t.pivot(index="label", columns="other", values="low"); hi = t.pivot(index="label", columns="other", values="high"); v = V.to_numpy(float); ax.imshow(v - 50, cmap=DIV, vmin=-50, vmax=50, aspect="auto"); ax.grid(False); ax.set_xticks(range(V.shape[1]), [nice(k)[:34] for k in V.columns], rotation=45, ha="right"); ax.set_yticks(range(V.shape[0]), [nice(k)[:34] for k in V.index]); ax.tick_params(length=0)
    for i in range(len(v)):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]): s = lo.iloc[i, j] > 50 or hi.iloc[i, j] < 50; ax.text(j, i, f"{v[i, j]:.0f}", ha="center", va="center", fontsize=9, fontweight="bold" if s else "normal", color="white" if abs(v[i, j] - 50) > 28 else INK if s else "#7d7b75")


def matrices(od, M):
    fig, ax = plt.subplots(1, 2, figsize=(15, 7), layout="constrained")
    for a, (d, t) in zip(ax, ((L4, "layer 4 types"), (SIX, "the 6 features"))): matrix(a, M, "games", d, STR); a.set_title(t, loc="left"); a.set_ylabel("route of the play"); a.set_xlabel("the other route")
    fig.suptitle("Route against route: how often a play with the same route is closer than one with the other route, %. 50 = mixed up. Bold = the 95% range leaves out 50"); save(fig, od / "routes.png", 95)
    with PdfPages(od / "drills.pdf") as pdf:
        for g in POS:
            if not (M.group == g).any(): continue
            fig, ax = plt.subplots(figsize=(11, 9), layout="constrained"); matrix(ax, M, g, L4, STR); ax.set_ylabel("drill of the rep"); ax.set_xlabel("the other drill"); fig.suptitle(f"{g}, layer 4 types, strictly in time: how often a rep of the same drill is closer than one of the other drill, %.\n50 = mixed up. Bold = the 95% range leaves out 50"); pdf.savefig(fig); plt.close(fig)


def when_chart(od, R):
    w = ("pieces 1 to 3", "pieces 4 to 6", "piece 4 on", "whole shared time"); ds = ((L4, BLUE), (S18, INK2), (SIX, ORANGE)); q = R[(R.label == "all") & (R.what == "closer") & (R.how == STR)]; fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    for a, g in zip(ax, ("games", "combine")):
        for k, (d, col) in enumerate(ds): t = q[(q.group == g) & (q.description == d)].set_index("check").reindex([f"when: {x}" for x in w]); x = np.arange(4) + (k - 1) * .24; a.bar(x, t.value - 50, .2, bottom=50, color=col, label=d); a.vlines(x, t.low, t.high, color=INK, lw=1.2); [a.text(i, h + .3, f"{v:.0f}", ha="center", fontsize=8) for i, v, h in zip(x, t.value, t.high)]
        a.set_xticks(range(4), ["first 1.2 s", "1.2 to 2.4 s", "1.2 s on", "whole shared time"]); a.set_title(f"{'WR routes, games' if g == 'games' else 'Drills, combine'}: same one is closer, % (50 = chance)", loc="left")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False); fig.suptitle("Where in the play the match comes from. Only plays with at least 6 pieces, strictly in time"); save(fig, od / "when.png", 95)


def twelve(od):
    """12 random plays and their 3 closest plays from other players: path, speed, string of types."""
    rng = np.random.default_rng(SEED); cfg = load_config(); L = pd.read_parquet(od / "work/plays.parquet"); z = np.load(od / "work/games.npz"); I, D, ok, use = (z[k] for k in ("I", "D", "ok", "use")); p = np.load(od / "work/pieces.npz"); off, n, ty = (p[f"clean|0|{k}"] for k in ("off", "n", "type")); ar = np.load(cfg["paths"]["out"] / "reports/layers/fixed4/work/arrays.npz"); of, fr = ar["offset"], ar["frames"]; S = L.iloc[I].reset_index(drop=True); ds = pd.read_csv(cfg["paths"]["out"] / "reports/layers/fixed4_v3/types/E_0.75/types.csv").set_index("type")["middle net speed change"]
    q = np.flatnonzero(use); a = [int(rng.choice(q[S.label.to_numpy()[q] == r])) for r in rng.permutation(sorted(S.label[q].unique()))]; a += [int(v) for v in rng.choice(np.setdiff1d(q, a), 12 - len(a), replace=False)]; near = []
    for i in a:                                                                      # 3 different players
        j = np.flatnonzero(ok[i]); o = j[np.lexsort((rng.random(len(j)), D[i, j]))]; pl = S.player.to_numpy()[o]; near.append(o[np.sort(np.unique(pl, return_index=True)[1])][:3])
    u, r = allowed(cfg); left = {t["id"]: t["left"] for t in tracking(cfg, u[u.unit_id.isin(S.id.iloc[np.r_[a, np.concatenate(near)]])], r[:0])}; rec = []
    with PdfPages(od / "twelve_plays.pdf") as pdf:
        for page in range(0, 12, 3):
            fig, ax = plt.subplots(6, 4, figsize=(17, 23), layout="constrained", height_ratios=(1.7, 1) * 3)
            for k, (i, nb) in enumerate(zip(a[page:page + 3], near[page:page + 3])):
                sh = []
                for j in (i, *nb): f = fr[of[S.row[j]]:][:S.use[j] + 1]; s = 1 if left[S.id[j]] else -1; up, side = -s * (f[:, 0] - f[0, 0]), s * (f[:, 1] - f[0, 1]); side = side if side[np.abs(side).argmax()] >= 0 else -side; sh.append((side, up, f[:, 2]))
                h = max(max(np.ptp(x), np.ptp(y)) for x, y, _ in sh) * .56 + .5
                for c, (j, (x, y, v)) in enumerate(zip((i, *nb), sh)):
                    A, B = ax[2 * k, c], ax[2 * k + 1, c]; col = BLUE if c == 0 else ORANGE if S.label[j] == S.label[i] else INK2; A.plot(x, y, color=col, lw=2); b = np.arange(0, S.use[j] + 1, 4); A.plot(x[b], y[b], "o", color=col, ms=4); A.plot(x[0], y[0], "o", mfc="white", mec=INK, ms=7, zorder=5); cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2; A.set_xlim(cx - h, cx + h); A.set_ylim(cy - h, cy + h); A.set_aspect("equal", "box"); t = ty[off[I[j]]:][:n[I[j]]]; m = min(len(t), n[I[i]])
                    A.set_title(f"{'THE PLAY' if c == 0 else f'closest {c}, gap {D[i, j]:.2f}'}: {S.label[j]}\nplay {S.id[j]}, {S.use[j] / 10:.1f} s", loc="left", fontsize=10, fontweight="bold" if c and S.label[j] == S.label[i] else "normal"); B.plot(np.arange(len(v)) / 10, v, color=col, lw=2); B.set_ylim(-2.2, 10.5); B.set_xlim(0, max(len(s[2]) for s in sh) / 10); B.set_xlabel("seconds since the snap")
                    for e, w in enumerate(t): B.add_patch(plt.Rectangle((e * .4 + .01, -2), .38, 1.5, color=SOFT(np.clip(ds[w] / 3 + .5, 0, 1)) if w else "#d9d7d0", alpha=1 if e < m else .35, lw=0)); B.text(e * .4 + .2, -1.25, str(w) if w else "still", ha="center", va="center", fontsize=8.5, color=INK if e < m else "#8b8a84")
                    if c == 0: A.set_ylabel("yards upfield"); B.set_ylabel("speed, yd/s")
                    if c: rec.append({"play": S.id[i], "route": S.label[i], "place": c, "closest play": S.id[j], "its route": S.label[j], "gap": D[i, j], "same route": S.label[i] == S.label[j]})
            fig.suptitle("12 random plays (blue) and their 3 closest plays from other players by layer 4 types, strictly in time. Orange and bold = same route, gray = another route.\nPlays run upfield and are flipped so the longest way sideways is to the right. Dots = piece borders. Numbers = types, orange boxes = slowing down, blue = speeding up, faded = after the shared time"); pdf.savefig(fig); plt.close(fig)
    pd.DataFrame(rec).to_csv(od / "tables/twelve_plays.csv", index=False)


def main():
    od, _ = where(); R = pd.read_csv(od / "tables/results.csv", keep_default_na=False, na_values=["", "nan"]); M = pd.read_csv(od / "tables/label_against_label.csv"); main_chart(od, R); check_chart(od, R); matrices(od, M); when_chart(od, R); twelve(od); print("drawn")


if __name__ == "__main__":
    main()
