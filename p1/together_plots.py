"""All three layers together: picks the plays, builds the viewer and draws the pictures (LOG.md, 2026-12-23). Run p1.together_run first.

    .venv/bin/python -m p1.together_plots          -> out/reports/layers/together/ (viewer.html, stills/, figures)
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits


from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import together as G, together_tables as TT, together_view as W
from .common import load_config, out_dir
from .speed_explore import INK, INK2, POS, plt, save
from .together_run import SEED, allowed, tracking

NAMED, DRILLS, EACH = (58005, 1024, 24898, 12098, 95296), ("FORTY_YARD_DASH", "SHORT_SHUTTLE", "THREE_CONE_DRILL", "GAUNTLET_DRILL"), 3
SHADE = {"path": ("#2a78d6", "#123f7c"), "speed": ("#eb6834", "#96320d"), "angle": ("#179f72", "#0a563d")}
NAMES = ("games", "combine")


# ---------------------------------------------------------------- which plays
def pick_plays(u, r, T):
    """-> list of (data, id, menu, turn or None). Fixed seed."""
    rng = np.random.default_rng(SEED); out = [("games", i, "Named plays", None) for i in NAMED]; assert set(NAMED) <= set(u.unit_id)
    for p in POS:
        v = u[(u.pos_group == p) & ~u.unit_id.isin(NAMED)]; who = rng.permutation(np.sort(v.nfl_id.unique())); who = [who[k % len(who)] for k in range(EACH)]; got = []
        for q in who: c = np.setdiff1d(v.unit_id[v.nfl_id == q], got); got.append(int(rng.choice(c)))
        out += [("games", i, "Random plays" + (", LB (only 2 players)" if p == "LB" else f", {p}"), None) for i in got]
    out += [("combine", int(rng.choice(np.sort(r.rep_id[(r.drill == d) & (r.pos_group != "LB")]))), "Combine", None) for d in DRILLS]; M = T[(T.kind == "main") & (T.position != "LB")]; used = set()
    for g in range(4):
        for w in NAMES:
            z = M[(M.group == g) & (M.data == w)].sort_values(["id", "piece"]); n = 0
            for i in rng.permutation(len(z)):
                t = z.iloc[i]
                if t.player in used: continue
                used.add(t.player); out.append((w, int(t.id), f"Turns: {G.GROUPS[g]}", t)); n += 1
                if n == 3: break
    return out


# ---------------------------------------------------------------- one play as a picture
def seg(ax, x, y, P, l, lw=2.2):
    for i, p in enumerate(P):
        a, b = p["a"], p["b"] + 1
        if b - a > 1: ax.plot(x[a:b], y[a:b], color=SHADE[l][i % 2], lw=lw, solid_capstyle="round")


def field(ax, D, l="path"):
    x, y = np.array(D["x"]), np.array(D["y"]); seg(ax, x, y, D[l], l, 2.6); n = len(x)
    for m, off in (("path", 0), ("speed", 1), ("angle", 2)):
        c = [p["a"] for p in D["speed_" if m == "speed" else m][1:]]; ax.plot(x[c], y[c], ls="none", marker=("s", "o", "^")[off], ms=(9, 6, 5)[off], mfc="none" if off == 0 else SHADE[m][0], mec=SHADE[m][0], mew=1.6, label=f"{m} cut", zorder=5 + off)
    ax.plot(x[0], y[0], "o", ms=6, mfc="white", mec=INK, zorder=9); cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2; w = max(np.ptp(x) * .56, np.ptp(y) * .56 * 2.1, 2.); ax.set_xlim(cx - w, cx + w); ax.set_ylim(cy - w / 2.1, cy + w / 2.1); ax.set_aspect("equal", "box"); ax.set_xlabel("yards" + (", his own way to the right" if D["game"] else ", as tracked"))


def numbers(ax, P, l):
    ends = [-9.] * 3
    for i, p in enumerate(P):
        t = p["a"] / 10; r = next((k for k in range(3) if ends[k] <= t), 2); ends[r] = t + .011 * len(str(p["type"])) * ax.get_xlim()[1] + .05; ax.annotate(str(p["type"]), (t, 1), (2, 2 + 9 * r), xycoords=("data", "axes fraction"), textcoords="offset points", fontsize=8, color=SHADE[l][i % 2], fontweight="bold", annotation_clip=False)


def strips(ax, D):
    """ax: three axes on one time axis. Every cut is a line through all three."""
    n = D["n"]; t = np.arange(n) / 10; val = {"path": np.array(D["yards"]), "speed": np.array(D["speed"]), "angle": np.array([np.nan if v is None else v for v in D["total"]], float)}
    for a, l, lab in zip(ax, G.LAYERS, ("yards traveled", "speed, yd/s", "running total, °")):
        P = D["speed_" if l == "speed" else l]; seg(a, t, val[l], P, l); a.set_ylabel(lab); a.set_xlim(0, (n - 1) / 10); a.grid(axis="x", visible=False); numbers(a, P, l)
        for m in G.LAYERS:
            for p in D["speed_" if m == "speed" else m][1:]: a.axvline(p["a"] / 10, color=SHADE[m][0], lw=1.1, ls={"path": "-", "speed": (0, (4, 2)), "angle": (0, (1, 1.5))}[m], zorder=1)
    if D["fit"]: f = np.array(D["fit"]); ax[2].plot(f[:, 0] / 10, f[:, 1], color=INK, lw=.8)
    ax[-1].set_xlabel("seconds since the snap" if D["game"] else "seconds since the first frame")


def mark_turn(a, t):
    a.axvspan(t.first_frame / 10, t.last_frame / 10, color="#00000014", lw=0)


def w_still(a):
    D, f, t = a; fig = plt.figure(figsize=(9, 11), layout="constrained"); gs = fig.add_gridspec(4, 1, height_ratios=(2.3, 1, 1, 1)); ax = [fig.add_subplot(gs[0])]; b = fig.add_subplot(gs[1]); ax += [b, fig.add_subplot(gs[2], sharex=b), fig.add_subplot(gs[3], sharex=b)]; field(ax[0], D); ax[0].legend(loc="best", frameon=False, fontsize=8); strips(ax[1:], D); ax[0].set_title(D["label"] + ("" if t is None else f". Gray: the turn ({G.GROUPS[t.group]})"), loc="left", fontsize=12)
    if t is not None: [mark_turn(x, t) for x in ax[1:]]
    save(fig, f, 90); return f


def w_group(a):
    """Six turns of one group: the path with the turn in black, speed and running total around it."""
    g, S, f = a; fig, ax = plt.subplots(3, 6, figsize=(19, 8.6), layout="constrained", height_ratios=(1.5, 1, 1))
    for j, (D, t) in enumerate(S):
        x, y = np.array(D["x"]), np.array(D["y"]); s = slice(t.first_frame, t.last_frame + 1); a0, a1, a2 = ax[:, j]; a0.plot(x, y, color="#b5b5b1", lw=2); a0.plot(x[s], y[s], color=INK, lw=3.4); a0.plot(x[0], y[0], "o", ms=6, mfc="white", mec=INK); a0.set_aspect("equal", "datalim"); a0.set_title(f"{D['label']}\n{t.amount:.0f}° in {t.frames / 10:.1f} s", fontsize=8.5); time = np.arange(D["n"]) / 10; sp = np.array(D["speed"]); tot = np.array([np.nan if v is None else v for v in D["total"]], float); a1.plot(time, sp, color=SHADE["speed"][0], lw=2); a2.plot(time, tot, color=SHADE["angle"][0], lw=2); a1.set_ylim(0); a2.set_xlabel("seconds")
        for z in (a1, a2): mark_turn(z, t); z.sharex(a1) if z is a2 else None
        if t.group < 2:
            for k, m, lab in ((t.slowing_starts, "v", "starts slowing"), (t.lowest, "o", "lowest"), (t.speeds_up, "^", "speeds up again")):
                if k >= 0: a1.plot(k / 10, sp[k], m, ms=7, color=INK, mfc="white" if m == "^" else INK, label=lab, zorder=6)
        for p in D["path"][1:]: a1.axvline(p["a"] / 10, color=SHADE["path"][0], lw=1); a2.axvline(p["a"] / 10, color=SHADE["path"][0], lw=1)
    ax[0, 0].set_ylabel("yards"); ax[1, 0].set_ylabel("speed, yd/s"); ax[2, 0].set_ylabel("running total, °")
    if g < 2: ax[1, 0].legend(fontsize=7.5, frameon=True, framealpha=.85, edgecolor="none")
    fig.suptitle(f"6 random turns: {G.GROUPS[g]}. Black and gray = the turn, blue line = a path cut. First three games, last three combine."); save(fig, f, 85); return f


# ---------------------------------------------------------------- the numbers
def fig_moments(od):
    B = pd.read_csv(od / "1_shared_moments_ranges.csv"); fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, layout="constrained"); order = ("one layer", "two layers", "all three", "path and speed", "path and angle", "speed and angle")
    for a, w in zip(ax, NAMES):
        z = B[B.data == w].set_index("moments cut by").loc[list(order)]; i = np.array([0, 1, 2, 3.6, 4.6, 5.6]); a.barh(i - .19, z["real, %"], .34, color=SHADE["path"][0], label="real"); a.barh(i + .19, z["chance, %"], .34, color="#b5b5b1", label="chance")
        for k, (r, c) in enumerate(zip(z["real, %"], z["chance, %"])): a.text(r + .8, i[k] - .19, f"{r:.1f}", va="center", fontsize=8); a.text(c + .8, i[k] + .19, f"{c:.1f}", va="center", fontsize=8, color=INK2)
        a.set_yticks(i, order); a.set_title(w, loc="left"); a.set_xlabel("% of moments"); a.grid(axis="y", visible=False); a.set_xlim(0, 90)
    ax[0].invert_yaxis(); ax[1].legend(frameon=False, loc="lower right"); fig.suptitle("How many layers cut at the same moment (within 0.2 s)?"); save(fig, od / "1_moments.png", 120)


def fig_grid(od):
    G_ = pd.read_csv(od / "2_by_size_and_speed.csv"); g = G_[(G_.turns >= TT.JUST[0]) & (G_.players >= TT.JUST[1])]; rows = g.drop_duplicates("row").sort_values("row"); cols = g.drop_duplicates("column").sort_values("column"); fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True, layout="constrained"); C = (SHADE["path"][0], SHADE["speed"][0], "#9a9a96", "#deded9")
    for a, w in zip(ax, NAMES):
        a.set_xlim(-.5, len(cols) - .5); a.set_ylim(len(rows) - .5, -.5)
        for t in g[g.data == w].itertuples(index=False):
            i, j = rows.row.tolist().index(t.row), cols.column.tolist().index(t.column); q = G_[(G_.data == w) & (G_.row == t.row) & (G_.column == t.column)].iloc[0]; x = j - .44
            for k, n in enumerate(TT.KEYS): v = q[f"{n}, %"] / 100 * .88; a.barh(i, v, .34, x, color=C[k], edgecolor="white", lw=.8); x += v
            a.text(j - .44, i - .22, f"{q['before, %']:.0f}% before", fontsize=8, va="bottom"); a.text(j - .44, i + .21, f"chance {q['before, by chance, %']:.0f}% ({t.turns:,})", fontsize=6.8, va="top", color=INK2)
        a.set_xticks(range(len(cols)), cols["speed of turning"], fontsize=8); a.set_yticks(range(len(rows)), rows["amount turned"]); a.grid(False); a.set_title(w, loc="left"); a.set_xlabel("how fast he turned")
    ax[0].set_ylabel("amount turned"); fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in C], G.GROUPS, loc="outside lower center", ncols=4, frameon=False); fig.suptitle("When did he slow down? Finished turns, without start and slow pieces. At least 30 turns and 10 players. In brackets: turns."); save(fig, od / "2_groups.png", 120)


def fig_when(od, T):
    rows, cols = TT.cells(T); val = ("slowing starts, s after the start", "lowest, s after the start", "speeds up, s after the start"); M = T[(T.kind == "main") & (T.position != "LB") & (T.group == G.BEFORE) & (T.speeds_up >= 0)]; fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), sharex=True, layout="constrained")
    for a, w in zip(ax, NAMES):
        z = pd.DataFrame([{"amount turned": rows[r], "speed of turning": cols[c], "turns": len(d), "turn lasts, s: middle": d.frames.median() / 10} | {v: d[v].median() for v in val} | {f"{v}, from": d[v].quantile(.25) for v in val} | {f"{v}, to": d[v].quantile(.75) for v in val} for (r, c), d in M[M.data == w].groupby(["row", "column"]) if len(d) >= 80])
        for i, t in z.iterrows():
            L = t["turn lasts, s: middle"]; a.barh(i, L, .5, 0, color="#e4e4df")
            for c, m, k in (("slowing starts, s after the start", "v", SHADE["speed"][1]), ("lowest, s after the start", "o", INK), ("speeds up, s after the start", "^", SHADE["angle"][0])): a.plot([t[f"{c}, from"], t[f"{c}, to"]], [i + {"v": -.0, "o": -.13, "^": .13}[m]] * 2, color=k, lw=1.3); a.plot(t[c], i + {"v": 0, "o": -.13, "^": .13}[m], m, color=k, ms=6, mec="white", mew=.6)
        a.set_yticks(range(len(z)), [f"{t['amount turned']}, {t['speed of turning']} ({t.turns:,})" for _, t in z.iterrows()], fontsize=8); a.invert_yaxis(); a.axvline(0, color=INK2, lw=1); a.set_title(w, loc="left"); a.set_xlabel("seconds after the turn starts"); a.grid(axis="y", visible=False)
    fig.legend([plt.Line2D([], [], marker=m, color=c, lw=1.3) for m, c in (("v", SHADE["speed"][1]), ("o", INK), ("^", SHADE["angle"][0]))] + [plt.Rectangle((0, 0), 1, 1, color="#e4e4df")], ["starts slowing", "slowest", "starts speeding up again", "the turn (middle length)"], loc="outside lower center", ncols=4, frameon=False); fig.suptitle("Turns he slowed down before, and sped up again after: when? Middle, and the range of the middle half."); save(fig, od / "2_when.png", 120)


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "layers", "together"); st = out_dir(cfg, "reports", "layers", "together", "stills"); u, r = allowed(cfg); T = TT.load_turns(od / "work"); S = pick_plays(u, r, T); ui, ri_ = u.set_index("unit_id"), r.set_index("rep_id")
    gi, ri = (sorted({i for w, i, *_ in S if w == d}) for d in NAMES); tr = {(t["data"], t["id"]): t for t in tracking(cfg, ui.loc[gi].reset_index(), ri_.loc[ri].reset_index())}; P = [W.record(tr[w, i], m, W.label(tr[w, i]), None if t is None else [int(t.first_frame), int(t.last_frame), G.GROUPS[t.group]]) for w, i, m, t in S]
    W.build(P, od / "viewer.html"); pd.DataFrame([{"data": w, "number": i, "in the menu": m, "position": tr[w, i]["position"], "turn from, s": np.nan if t is None else t.first_frame / 10, "to, s": np.nan if t is None else t.last_frame / 10} for w, i, m, t in S]).to_csv(od / "plays_shown.csv", index=False)
    jobs = [(D, st / f"{k + 1:02d}_{w}_{i}.png", t) for k, (D, (w, i, m, t)) in enumerate(zip(P, S))]; groups = [(g, [(D, s[3]) for D, s in zip(P, S) if s[3] is not None and s[3].group == g], od / f"2_turns_{G.GROUPS[g].replace(' ', '_').replace(chr(39), '')}.png") for g in range(4)]
    with Pool(8) as pool: a = pool.map_async(w_still, jobs, chunksize=2); b = pool.map_async(w_group, groups, chunksize=1); fig_moments(od); fig_grid(od); fig_when(od, T); a.get(); b.get()
    print(len(S), "plays,", round((od / "viewer.html").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
