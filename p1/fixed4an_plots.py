"""Layer 4, analysis 1: drawings (LOG.md, 2026-12-23). Reads the saved tables.

    .venv/bin/python -m p1.fixed4an_plots     (sample OUT for the small sample)
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from . import fixed4 as F, fixed4_plots as PL, fixed4_run as R, fixed4an as A
from .common import load_config
from .fixed4an_run import AS, BOTH, POS, SEQ, SPEED, STARTS, where
from .speed_explore import BLUE, INK, INK2, ORANGE, RAMP, name, plt, save

DIV = LinearSegmentedColormap.from_list("div", ["#a8430f", ORANGE, "#f3f1ec", BLUE, "#0d366b"]); GROUPS = ("almost straight", "some turn", "more turn", "most turn")
nice = lambda s: str(s).lower().replace("_", " ") if len(str(s)) > 6 else str(s)


def read(od):
    tb = od / "tables"; rd = lambda n, **k: pd.read_csv(tb / f"{n}.csv", keep_default_na=False, na_values=["", "nan", "inf"], **k); O = rd("comparisons"); O["position"] = O.position.fillna(""); O["m"] = O[[f"start {s}" for s in STARTS]].mean(axis=1); FO = rd("follows"); o = rd("order"); return {"O": O, "F": FO, "order": o.type.tolist() + [0], "groups": o.turn_group.tolist(), "types": rd("types"), "time": rd("shares_by_piece_number"), "tb": tb, "luck": pd.read_csv(od / "checks/luck.csv")}


lab = lambda t: "still" if t == 0 else str(t)


def grid(ax, V, rows, cols, title, cmap, lim, stars=None, fmt="{:.0f}", ylab=True, size=7.5, small=None):
    """Numbers in colored squares. lim = (low, high)."""
    im = ax.imshow(np.sqrt(np.maximum(V, 0)) if cmap is RAMP else V, cmap=cmap, vmin=0 if cmap is RAMP else lim[0], vmax=np.sqrt(lim[1]) if cmap is RAMP else lim[1], aspect="auto"); ax.grid(False); ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(V.shape[0]), rows if ylab else [""] * V.shape[0]); ax.set_title(title, loc="left", fontsize=10); ax.tick_params(length=0)
    if size:
        for i in range(V.shape[0]):
            for j in range(V.shape[1]):
                v = V[i, j]
                if not np.isfinite(v) or (small is not None and abs(v) < small): continue
                dark = (v / lim[1] > .45) if cmap is RAMP else abs(v) > .62 * lim[1]; s = stars is not None and stars[i, j]; ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=size, color="white" if dark else INK if (s or stars is None) else "#8b8a84", fontweight="bold" if s else "normal")
    return im


def turn_lines(ax, D, across=False):
    """Thin lines between the four turn groups."""
    g = D["groups"]
    for i in range(1, len(g) + 1):
        if i == len(g) or g[i] != g[i - 1]: (ax.axvline if across else ax.axhline)(i - .5, color=INK2, lw=1)


def table(D, part, scope, how, col="m", position="", cells=None):
    x = D["O"]; x = x[(x.part == part) & (x.scope == scope) & (x.how == how) & (x.position == position)]; t = x.pivot(index="type", columns="cell", values=col).reindex(D["order"]); return t[cells] if cells is not None else t


def positions(od, D):
    S = ("games, by the throw", "games, after the throw", "combine"); fig, ax = plt.subplots(3, 3, figsize=(17, 21), layout="constrained"); y = [lab(t) for t in D["order"]]
    for j, s in enumerate(S):
        grid(ax[0, j], table(D, "positions", s, AS, "share", cells=list(POS)).to_numpy(float), y, POS, f"{s}: share of pieces, %", RAMP, (0, 30), fmt="{:.1f}")
        for i, h in ((1, AS), (2, BOTH)): grid(ax[i, j], table(D, "positions", s, h, cells=list(POS)).to_numpy(float), y, POS, f"{s}: {h}", DIV, (-10, 10), table(D, "positions", s, h, "solid", cells=list(POS)).to_numpy(object) == True, "{:+.1f}")  # noqa: E712
    for a in ax.ravel(): turn_lines(a, D); a.set_ylabel("type")
    fig.suptitle("Types by position. Top: shares. Below: points against the other positions, blue = more, orange = less. Bold = solid at all four starts.\nTypes are ordered by turn (lines split the four groups), inside a group from slowing down to speeding up"); save(fig, od / "positions.png", 90)


def times(od, D):
    T = D["time"]; T = T[T.what == "time"]; fig, ax = plt.subplots(2, 3, figsize=(19, 14), layout="constrained")
    for a, p in zip(ax.ravel(), POS):
        t = T[T.scope == p]; V = t.assign(cell=t.cell.astype(int)).pivot(index="type", columns="cell", values="share").reindex(D["order"]); n = t.drop_duplicates("cell").assign(cell=lambda q: q.cell.astype(int)).set_index("cell"); V = V.loc[:, (n.players.reindex(V.columns) >= A.MIN_PLAYERS).to_numpy()]; grid(a, V.to_numpy(float), [lab(k) for k in D["order"]], [f"{(c - 1) * .4:.1f}" for c in V.columns], f"{name(p)}: {int(n.players.max())} players", RAMP, (0, 50), small=.5); turn_lines(a, D); a.set_xlabel("seconds since the snap at the piece's start"); a.set_ylabel("type")
    fig.suptitle("Games: share of each type by time since the snap, % (under 0.5% not written). Whole plays, before and after the throw"); save(fig, od / "time.png", 90)


def routes(od, D):
    c = sorted(D["O"][(D["O"].part == "routes") & (D["O"].scope == "all")].cell.unique()); y = [lab(t) for t in D["order"]]; fig, ax = plt.subplots(1, 3, figsize=(23, 8.5), layout="constrained"); grid(ax[0], table(D, "routes", "all", AS, "share", cells=c).to_numpy(float), y, c, "share of pieces, %", RAMP, (0, 40), fmt="{:.1f}")
    for a, h in zip(ax[1:], (AS, BOTH)): grid(a, table(D, "routes", "all", h, cells=c).to_numpy(float), y, c, f"against the other routes, {h}, points", DIV, (-12, 12), table(D, "routes", "all", h, "solid", cells=c).to_numpy(object) == True, "{:+.1f}")  # noqa: E712
    for a in ax: turn_lines(a, D); a.set_ylabel("type")
    fig.suptitle("Wide receivers, pieces that end by the throw: types by route. Bold = solid at all four starts"); save(fig, od / "routes.png", 90); T = D["time"]; T = T[T.what == "route by time"]; fig, ax = plt.subplots(2, 5, figsize=(25, 14), layout="constrained")
    for a, r in zip(ax.ravel(), c):
        t = T[T.scope == r].assign(cell=lambda q: q.cell.astype(int)); n = t.drop_duplicates("cell").set_index("cell").players; V = t.pivot(index="type", columns="cell", values="share").reindex(D["order"]); V = V.loc[:, (n.reindex(V.columns) >= A.MIN_PLAYERS).to_numpy()]; grid(a, V.to_numpy(float), y, [f"{(k - 1) * .4:.1f}" for k in V.columns], f"{r}: {n.max()} players", RAMP, (0, 50), small=1); turn_lines(a, D); a.set_xlabel("seconds since the snap")
    fig.suptitle("Wide receivers: share of each type by route and time since the snap, % (up to the throw; at least 10 players)"); save(fig, od / "routes_by_time.png", 90)


def drills(od, D):
    x = D["O"]; x = x[(x.part == "drills") & (x.scope == "all") & (x.position == "all")]; c = sorted(x.cell.unique()); o = [lab(t) for t in D["order"]]; fig, ax = plt.subplots(1, 3, figsize=(28, 17), layout="constrained", width_ratios=(1, 1, 1)); grid(ax[0], table(D, "drills", "all", AS, "share", "all", c).to_numpy(float).T, [nice(k)[:40] for k in c], o, "share of pieces, %", RAMP, (0, 40), small=.5)
    for a, h in zip(ax[1:], (AS, BOTH)): grid(a, table(D, "drills", "all", h, "m", "all", c).to_numpy(float).T, None, o, f"against the other drills of the same positions, {h}, points", DIV, (-20, 20), (table(D, "drills", "all", h, "solid", "all", c).to_numpy(object) == True).T, "{:+.0f}", ylab=False, small=.5)  # noqa: E712
    for a in ax: turn_lines(a, D, True); a.set_xlabel("type")
    fig.suptitle("Combine: types by drill. Bold = solid at all four starts. Under half a point not written"); save(fig, od / "drills.png", 80); T = D["time"]; T = T[T.what == "drill by time"]; ks = [k for k in sorted(T.scope.unique()) if T[T.scope == k].players.max() >= A.MIN_PLAYERS]
    with PdfPages(od / "drills_by_time.pdf") as pdf:
        for s in range(0, len(ks), 6):
            fig, ax = plt.subplots(2, 3, figsize=(23, 14), layout="constrained"); [a.axis("off") for a in ax.ravel()]
            for a, r in zip(ax.ravel(), ks[s:s + 6]):
                a.axis("on"); t = T[T.scope == r].assign(cell=lambda q: q.cell.astype(int)); n = t.drop_duplicates("cell").set_index("cell").players; V = t.pivot(index="type", columns="cell", values="share").reindex(D["order"]); V = V.loc[:, (n.reindex(V.columns) >= A.MIN_PLAYERS).to_numpy()]; grid(a, V.to_numpy(float), o, [f"{(k - 1) * .4:.1f}" for k in V.columns], f"{nice(r)}: {n.max()} players", RAMP, (0, 60), small=2, size=6.5); turn_lines(a, D); a.set_xlabel("seconds since the rep started"); a.set_ylabel("type")
            fig.suptitle("Combine: share of each type by drill and time, % (at least 10 players, under 2% not written)"); pdf.savefig(fig); plt.close(fig)


def follow_grid(ax, D, scope, how, position, title, size=7):
    x = D["F"]; x = x[(x.scope == scope) & (x.how == how) & (x.position == position)]; o = D["order"]; pv = lambda c: x.pivot(index="cell", columns="type", values=c).reindex(index=o, columns=o).to_numpy(object); L = pv("log2").astype(float); thin = pv("thin") == False; L[~thin] = np.nan; left = pv("left") == True; im = grid(ax, L, [lab(t) for t in o], [lab(t) for t in o], title, DIV, (-3, 3), size=0)  # noqa: E712
    for i, j in zip(*np.nonzero(np.isfinite(L))): r = 2 ** L[i, j]; ax.text(j, i, "0" if r < .045 else f"{r:.1f}", ha="center", va="center", fontsize=size, fontweight="bold" if left[i, j] else "normal", color="white" if abs(L[i, j]) > 1.9 else INK if left[i, j] else "#8b8a84")
    turn_lines(ax, D); turn_lines(ax, D, True); ax.set_ylabel("first piece"); ax.set_xlabel("next piece"); return im


def follow(od, D):
    for h, f in ((AS, "follows.png"), (SPEED, "follows_same_speed.png")):
        fig, ax = plt.subplots(1, 3, figsize=(30, 11), layout="constrained")
        for a, s in zip(ax, SEQ): im = follow_grid(a, D, s, h, "all", s)
        cb = fig.colorbar(im, ax=ax, shrink=.6, ticks=[-3, -2, -1, 0, 1, 2, 3]); cb.ax.set_yticklabels(["1/8 or less", "1/4", "1/2", "chance", "2x", "4x", "8x or more"]); fig.suptitle(f"What follows what: times as often as in random order ({'pieces shuffled inside their play' if h == AS else 'shuffled only among pieces of the same speed group'}). Blue = more, orange = less.\nBold = left: solid at all four starts, also with one piece skipped, and not made by steady runs with noise. Empty = too few"); save(fig, od / f, 80)
    with PdfPages(od / "follows_by_position.pdf") as pdf:
        for s in SEQ:
            fig, ax = plt.subplots(2, 3, figsize=(30, 21), layout="constrained")
            for a, p in zip(ax.ravel(), POS): follow_grid(a, D, s, SPEED, p, name(p))
            fig.suptitle(f"What follows what by position: {s}. Shuffled among pieces of the same speed group. Bold = left"); pdf.savefig(fig, dpi=60); plt.close(fig)


# ---------------------------------------------------------------- pieces
def overview(od, D, Q, fr):
    """All 18 types on one page: 40 random pieces each, turned to start upward and flipped so they bend right."""
    o = D["order"][:-1]; g = D["groups"]; T = D["types"]; T = T[T.data == "both"].set_index("type"); wide = max(g.count(k) for k in range(4)); fig, ax = plt.subplots(8, wide, figsize=(3.1 * wide, 27), layout="constrained", height_ratios=(1.5, 1) * 4); [a.axis("off") for a in ax.ravel()]; rng = np.random.default_rng(PL.SEED); q = Q[(Q.position != "LB")]
    for k in range(4):
        for c, t in enumerate([t for t, z in zip(o, g) if z == k]):
            x, y = ax[2 * k, c], ax[2 * k + 1, c]; x.axis("on"); y.axis("on"); rows = PL.others(q[q.type == t], 40, rng); P = np.stack([_flip(fr[p.off + p.first:p.off + p.first + 5]) for p in rows.itertuples()])
            for p in P: x.plot(p[:, 0], p[:, 1], color=PL.PALE, lw=.9); y.plot(range(5), p[:, 2], color=PL.PALE, lw=.9)
            m = np.median(P, 0); x.plot(m[:, 0], m[:, 1], "-o", color=BLUE, lw=2.2, ms=3.5); y.plot(range(5), m[:, 2], "-o", color=BLUE, lw=2.2, ms=3.5); x.set_xlim(-.7, 2.1); x.set_ylim(-.5, 4); x.set_aspect("equal", "box"); y.set_ylim(0, 10.5); y.set_xticks(range(5)); r = T.loc[t]; bent = r["rise and fall"] + r["dip"]; x.set_title(f"type {t}: {r.share:.1f}% of pieces\nturn {r['net_turn 50']:.0f}°, speed change {r['net_speed_change 50']:+.1f}\nspeed {r['speed 50']:.1f} yd/s ({r['speed 10']:.1f} to {r['speed 90']:.1f})\nslow {r.slow:.0f}%, shape mark {bent:.0f}%", fontsize=9.5, loc="left"); y.set_xlabel("frame")
            if c == 0: x.set_ylabel(f"{GROUPS[k].upper()}\nyards"); y.set_ylabel("speed, yd/s")
    fig.suptitle("The 18 types. Gray = 40 random pieces from different players, blue = their middle. He starts upward and every piece is flipped to bend right.\nTop to bottom: more turn. Left to right: from slowing down to speeding up. The words on the left only describe the rows"); save(fig, od / "types_overview.png", 90)


def _flip(f):
    x, y = PL.turned(f, 0); s = -1 if x[-1] < 0 else 1; return np.c_[s * x, y, f[:, 2]]


def strongest(D):
    """The strongest solid finding of each part at the same speed, where something happens more often."""
    O = D["O"]; O = O[(O.how == SPEED) & O.solid.astype(bool) & (O.m > 0) & (O.type > 0) & O.position.isin(["", "all"])]; out = []
    for p, s in (("positions", None), ("when", "time since the snap"), ("routes", "all"), ("drills", "all")): t = O[(O.part == p) & ((O.scope == s) if s else True)]; out.append(t.loc[t["smallest z"].idxmax()].to_dict()) if len(t) else None
    f = D["F"]; f = f[(f.position == "all") & (f.how == SPEED) & f.left.astype(bool) & (f.log2 > 0) & (f.cell > 0) & (f.type > 0)]; out.append(f.loc[f["smallest z"].idxmax()].to_dict()) if len(f) else None; return out


def findings(od, D, Q, fr):
    rng = np.random.default_rng(PL.SEED); q = Q[Q.position != "LB"].reset_index(drop=True); rec = []
    with PdfPages(od / "strongest_findings.pdf") as pdf:
        for f in strongest(D):
            t, two = int(f["type"]), f["part"] == "follows"; dat = q.data == ("combine" if "combine" in str(f["scope"]) or f["part"] == "drills" else "games")
            if two: seq = {SEQ[0]: q.phase == 0, SEQ[1]: q.phase == 2, SEQ[2]: q.data == "combine"}[f["scope"]]; nxt = (q.play.shift(-1) == q.play) & (q.type.shift(-1) == t) & seq & seq.shift(-1, fill_value=False); m = (q.type == int(f["cell"])) & nxt; title = f"{f['scope']}: type {int(f['cell'])} (blue) followed by type {t} (orange) {2 ** f['log2']:.1f} times as often as in random order at the same speed"
            else:
                c = f["cell"]; m = (q.type == t) & dat; m &= {"positions": q.position == c, "routes": (q.route == c) & (q.phase == 0) & (q.position == "WR"), "drills": q.drill == c, "when": (q.tg == A.TIMES.index(c) if c in A.TIMES else False) & (q.phase < 3)}[f["part"]]
                if "throw" in str(f["scope"]) and f["part"] == "positions": m &= q.phase == (0 if "by" in f["scope"] else 2)
                title = f"{f['part']} ({f['scope']}): type {t} in {nice(c)}. {f['share']:.1f}% of pieces, {f['m']:+.1f} points against the others at the same speed"
            rows = PL.others(q[m], 8, rng); rec.append({"finding": title, "smallest z": f["smallest z"]}); fig, ax = plt.subplots(2, 8, figsize=(25, 9), layout="constrained", height_ratios=(1.5, 1)); [a.axis("off") for a in ax.ravel()]
            for c, p in enumerate(rows.itertuples()):
                g = fr[p.off:p.off + p.n]; a, b = max(p.first - 12, 0), min(p.first + (21 if two else 17), p.n); x, y = PL.turned(g, p.first); u, v = ax[:, c]; u.axis("on"); v.axis("on"); u.plot(x, y, color="#dedcd5", lw=1); u.plot(x[a:b], y[a:b], color=PL.PALE, lw=1.8); v.plot(np.arange(p.n) / 10, g[:, 2], color=PL.PALE, lw=1.5)
                for k, col in enumerate((BLUE, ORANGE)[:1 + two]): i = np.arange(p.first + 4 * k, p.first + 4 * k + 5); u.plot(x[i], y[i], "-o", color=col, lw=2.4, ms=3.5); v.plot(i / 10, g[i, 2], "-o", color=col, lw=2.4, ms=3.5)
                u.plot(x[p.first], y[p.first], "o", mfc="white", mec=INK, ms=6, zorder=5); cx, cy = (x[a:b].min() + x[a:b].max()) / 2, (y[a:b].min() + y[a:b].max()) / 2; h = max(np.ptp(x[a:b]), np.ptp(y[a:b]), 2) * .58; u.set_xlim(cx - h, cx + h); u.set_ylim(cy - h, cy + h); u.set_aspect("equal", "box"); u.set_title(f"{p.position}, {nice(p.drill)[:26] if p.data == 'combine' else 'play ' + str(p.id) + ' ' + p.route}\npiece {p.piece}", fontsize=9, loc="left"); v.set_ylim(0, 12.5); v.set_xlabel("seconds since the start")
                if p.data == "games" and np.isfinite(p.throw): v.axvline(p.throw / 10, color=INK2, lw=1, ls=":")
                if c == 0: u.set_ylabel("yards"); v.set_ylabel("speed, yd/s")
            fig.suptitle(title + ".\n8 random pieces from different players. Dark gray = the play around the piece, dotted line = the throw. He starts the piece upward"); pdf.savefig(fig); plt.close(fig)
    pd.DataFrame(rec).to_csv(od / "tables/strongest.csv", index=False)


def _go(a):
    f, *x = a; f(*x)


def main():
    t0 = time.time(); od, _ = where(); D = read(od); M = pd.read_parquet(od / "pieces_with_marks.parquet"); v1 = load_config()["paths"]["out"] / "reports/layers/fixed4"; L = pd.read_parquet(v1 / "work/plays.parquet"); z = np.load(v1 / "work/arrays.npz"); L["off"], L["n"], L["play"] = z["offset"][:-1], L.frames, np.arange(len(L)); fr = z["frames"]; P = pd.read_parquet(v1 / "pieces.parquet", columns=["data", "id", "piece", "first_frame", "is_slow"]).rename(columns={"first_frame": "first"}); Q = M.merge(P, on=["data", "id", "piece"], how="left", validate="1:1").merge(L.drop(columns=["frames", "pieces", "left_over_moves"]), on=["data", "id"], how="left"); assert Q["first"].notna().all()
    from .together_run import allowed
    u, _ = allowed(load_config()); Q["throw"] = np.where(Q.data == "games", Q.id.map(pd.Series((u.pass_fi - u.snap_fi).to_numpy(float), u.unit_id)), np.nan); Q["phase"] = Q.phase.map({**{p: i for i, p in enumerate(A.PHASES)}, "combine": -1}); Q["tg"] = A.time_group(Q["first"])
    with Pool(6) as pool: [j.get() for j in [pool.apply_async(_go, (a,)) for a in ((positions, od, D), (times, od, D), (routes, od, D), (drills, od, D), (follow, od, D), (overview, od, D, Q, fr), (findings, od, D, Q, fr))]]
    print(f"{time.time() - t0:.0f} s"); print(pd.read_csv(od / "tables/strongest.csv").to_string())


if __name__ == "__main__":
    main()
