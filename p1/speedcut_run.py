"""Speed layer: draws the three ways of cutting a play, at two levels (LOG.md, 2026-12-22). No types, grouping or scoring.

    .venv/bin/python -m p1.speedcut_run          -> out/reports/speed/cuts/
"""
import itertools
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import data, speedcut as C
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, POS, md, name, pick, plt, save

SIX = POS[:6]                                               # LB has 2 players: shown, never in the tuning or the totals
LEVELS, PLAY_S, PER_POS, DT = (2, 4), 5.6, 16, 0.1
DARK = "#0d366b"


def rates(n, g, sec):
    """Cuts per second by position, and the average of the six."""
    r = {p: n[g == p].sum() / sec[g == p].sum() for p in POS}
    return r, float(np.mean([r[p] for p in SIX]))


def setting(w, v):
    return f"every {v:g} frames" if w == 0 else f"{100 * v:.1f}% of his max"


def disagree(c, n_at, i):
    """Share of cuts without a match, over the three pairs of ways and both levels; and how many."""
    miss = tot = 0
    for l in LEVELS:
        q = [c[w, l][n_at[w, l][i]:n_at[w, l][i + 1]] for w in range(3)]
        for a, b in itertools.combinations(q, 2):
            tot += len(a) + len(b); miss += len(a) + len(b) - 2 * C.matched(a, b)
    return (miss / tot if tot else 0.0), miss


def pick_disagree(t, taken, n=4):
    """Per position the n plays with the highest share, from different players (LB: 2 from each)."""
    out = {}
    for g in POS:
        q = t[(t.g == g) & (t.cuts >= 2) & ~t.play.isin(taken)].sort_values(["share", "missed", "play"], ascending=[False, False, True]); out[g] = q[q.groupby("player").cumcount() < (2 if g == "LB" else 1)].play.head(n).tolist()
    return out


# ---------------------------------------------------------------- drawings
def draw_pages(a):
    pages, f = a
    with PdfPages(f) as pdf:
        for page, (g, play, player, why, s, acc, cuts) in enumerate(pages, 1):
            fig, ax = plt.subplots(2, 3, figsize=(16, 7), sharex=True, sharey="row", layout="constrained"); k = np.arange(len(s))
            for j, (head, c) in enumerate(cuts):
                e = np.r_[0, c, len(s) - 1]
                for r, v in enumerate((s, acc)):
                    for i in range(len(e) - 1):
                        z = slice(e[i], e[i + 1] + 1); ax[r, j].plot(k[z], v[z], color=INK2 if i == len(e) - 2 else (BLUE, DARK)[i % 2], lw=2.2, ls=(0, (4, 1.5)) if i == len(e) - 2 else "-")
                    for q in c:
                        ax[r, j].axvline(q, color=ORANGE, lw=1.6)
                    ax[r, j].plot(c, v[c], "o", ms=8, mfc=ORANGE, mec="white", mew=1.2, zorder=5)
                ax[1, j].axhline(0, color=INK2, lw=.8); ax[0, j].set_title(f"{head}\n{len(c)} cut{'s' * (len(c) != 1)}" + (f" at {', '.join(map(str, c))}" if len(c) else "")); ax[1, j].set_xlabel("frames since the snap (0.1 s each)")
            ax[0, 0].set_ylim(0, s.max() * 1.06 + 1e-6); ax[0, 0].set_ylabel("speed, yd/s"); ax[1, 0].set_ylabel("acceleration, yd/s²")
            fig.suptitle(f"Page {page}.  {name(g)}, play {play}, player {player}: {why}.  His max: {s.max():.1f} yd/s.  Orange = cut, dashed gray = last segment (the play ended)", fontsize=10); pdf.savefig(fig); plt.close(fig)


def draw_segments(a):
    head, cols, f = a; fig, ax = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True, sharey="row", layout="constrained")
    for j, (title, segs) in enumerate(cols):
        for v, top, last in sorted(segs, key=lambda q: q[2]):
            for r, y in enumerate((v, 100 * v / top)):
                ax[r, j].plot(np.arange(len(v)), y, color=ORANGE if last else BLUE, lw=1.1, alpha=.55)
        n = sum(q[2] for q in segs); ax[0, j].set_title(f"{title}\n{len(segs)} segments, {n} of them last"); ax[1, j].set_xlabel("frames since the segment's start")
    ax[0, 0].plot([], [], color=BLUE, label="ends at a cut"); ax[0, 0].plot([], [], color=ORANGE, label="last segment, the play ended"); ax[0, 0].legend(frameon=True, facecolor="white", edgecolor="none", loc="upper right"); ax[0, 0].set_ylim(0, None); ax[1, 0].set_ylim(0, 102); ax[0, 0].set_ylabel("speed, yd/s"); ax[1, 0].set_ylabel("speed, % of his max on the play")
    fig.suptitle(head); save(fig, f)


# ---------------------------------------------------------------- run
def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "speed", "cuts"); F = pd.read_parquet(cfg["paths"]["out"] / "reports/speed/explore/vectors.parquet"); s, acc = F.speed.to_numpy(), F.acceleration.to_numpy()
    start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; H = F.iloc[start]; ids, player, g = H.play.to_numpy(), H.player.to_numpy(), H.position.to_numpy().astype(str); L = np.diff(off); sec = (L - 1) * DT; assert len(ids) == 17316 == len(set(ids))
    u = data.game_units(cfg).query("unit_id in @ids"); assert len(u) == len(ids), "a play is not a development play"
    top = np.maximum.reduceat(s, start); at_top = np.array([s[a:b].argmax() for a, b in zip(off[:-1], off[1:])])
    # ---- tune
    cuts, n, V, R, n_at = {}, {}, {}, {}, {}; rate = lambda w: lambda v: rates(C.cut_all(s, off, w, v)[1], g, sec)[1]
    for l in LEVELS:
        N = min(range(C.MIN_LEN, 60), key=lambda v: abs(rate(0)(v) - l / PLAY_S)); goal = rate(0)(N)
        for w, v in enumerate((N, C.tune(rate(1), goal, lo=0.01), C.tune(rate(2), goal))):
            V[w, l] = v; cuts[w, l], n[w, l] = C.cut_all(s, off, w, v); R[w, l] = rates(n[w, l], g, sec); n_at[w, l] = np.r_[0, np.cumsum(n[w, l])]
    assert all(abs(R[w, l][1] / R[0, l][1] - 1) < .01 or V[w, l] == 0 for w, l in V)
    turn, fits = np.array([(len(q), C.most_turns(q, b - a)) for a, b in zip(off[:-1], off[1:]) for q in [C.turns(s[a:b])[0]]]).T; reach = [rates(q, g, sec)[1] * PLAY_S for q in (turn, fits)]; print({(C.WAYS[w], l): (v, round(R[w, l][1] * PLAY_S, 3)) for (w, l), v in V.items()}, "all turns, and the most that fit:", reach)
    # ---- every segment
    S = {}
    for (w, l), c in cuts.items():
        m = n[w, l] + 1; p = np.repeat(np.arange(len(ids)), m); e = np.cumsum(m); i0 = np.zeros(len(p), int); i1 = np.zeros(len(p), int); last = np.zeros(len(p), bool); last[e - 1] = True; first = np.zeros(len(p), bool); first[e - m] = True
        i0[~first] = c; i1[~last] = c; i1[last] = L - 1; S[w, l] = pd.DataFrame({"way": C.WAYS[w], "level": l, "p": p, "play": ids[p], "player": player[p], "position": g[p], "segment": np.arange(len(p)) - (e - m)[p], "start": i0, "end": i1, "frames": i1 - i0, "last": last})
    short = L - 1 < C.MIN_LEN; assert all((t.frames[~short[t.p]] >= C.MIN_LEN).all() for t in S.values())
    pd.concat(S.values()).drop(columns="p").to_parquet(od / "segments.parquet", index=False); (od / "settings.json").write_text(json.dumps({f"{C.WAYS[w]}, {l}": v for (w, l), v in V.items()}, indent=1))
    # ---- tables
    def table(l):
        T = {}
        for w in range(3):
            t = S[w, l]; r, six = R[w, l]; pp = {p: n[w, l][g == p].mean() for p in POS}; none = {p: 100 * (n[w, l][g == p] == 0).mean() for p in POS}; d = {"setting": setting(w, V[w, l]), f"cuts per {PLAY_S} s, 6 positions": f"{six * PLAY_S:.2f}", "cuts per second, 6 positions": f"{six:.3f}"}
            d |= {f"cuts per second, {name(p)}": f"{r[p]:.3f}" for p in POS} | {"cuts per play, 6 positions": f"{np.mean([pp[p] for p in SIX]):.2f}"} | {f"cuts per play, {name(p)}": f"{pp[p]:.2f}" for p in POS}
            for k, q in (("finished segments", ~t["last"]), ("last segments", t["last"])):
                z = t[q & (t.position != "LB")]; v = 1 / z.groupby("position").position.transform("size"); x = np.quantile(z.frames, [.5, .05, .95], weights=v, method="inverted_cdf"); d[f"frames, {k}: middle (middle 90%)"] = f"{x[0]:.0f} ({x[1]:.0f} to {x[2]:.0f})"
            T[C.WAYS[w]] = d | {"plays with no cuts, 6 positions": f"{np.mean([none[p] for p in SIX]):.1f}%"} | {f"plays with no cuts, {name(p)}": f"{none[p]:.1f}%" for p in POS}
        return pd.DataFrame(T).rename_axis("").reset_index()
    slow, late = top < 2, at_top >= L - 2; Q = pd.DataFrame([{"position": name(p) if p != "all" else "all", "plays": int(q.sum()), "max under 2 yd/s": int((slow & q).sum()), "% ": 100 * slow[q].mean(), "max in the last 2 frames": int((late & q).sum()), "%": 100 * late[q].mean(), "both": int((slow & late & q).sum())} for p in (*POS, "all") for q in [(g == p) | (p == "all")]])
    def inside(l):
        """What speed does inside the finished segments, positions counted equally, LB left out."""
        T = []; path = np.r_[0, np.cumsum(np.abs(np.diff(s)))]
        for w in range(3):
            z = S[w, l]; z = z[~z["last"] & (z.position != "LB")]; o = off[z.p]; a, b = o + z.start.to_numpy(), o + z.end.to_numpy(); v = 1 / z.groupby("position").position.transform("size").to_numpy(); d = np.abs(s[b] - s[a]); x = np.quantile(100 * d / top[z.p], [.5, .05, .95], weights=v, method="inverted_cdf")
            T.append({"way": C.WAYS[w], "speed only rises or only falls": f"{100 * np.average(np.isclose(path[b] - path[a], d, atol=1e-6), weights=v):.0f}%", "speed change from start to end, % of his max: middle (middle 90%)": f"{x[0]:.0f} ({x[1]:.0f} to {x[2]:.0f})"})
        return pd.DataFrame(T)
    # ---- which plays to draw
    shown = pick(u, np.random.default_rng(0)); assert shown["WR"] == [59613, 115167, 55116, 129282, 101834, 58378], "not the plays of plot 1"      # read off the saved plot
    taken = {i for v in shown.values() for i in v}; D = np.array([disagree(cuts, n_at, i) for i in range(len(ids))]); t = pd.DataFrame({"play": ids, "player": player, "g": g, "cuts": np.mean([n[w, 4] for w in range(3)], 0), "share": D[:, 0], "missed": D[:, 1]}); most = pick_disagree(t, taken)
    order = [(i, p, why) for p in POS for why, v in (("random play", shown[p]), ("the three ways disagree most", most[p])) for i in v]; row = {i: j for j, i in enumerate(ids)}; P, jobs, X = {l: [] for l in LEVELS}, [], []
    for page, (i, p, why) in enumerate(order, 1):
        j = row[i]; z = slice(off[j], off[j + 1]); X.append({"page": page, "position": p, "play": str(i), "player": str(player[j]), "why": why, "his max": f"{top[j]:.1f} yd/s"})
        for l in LEVELS:
            c = [cuts[w, l][n_at[w, l][j]:n_at[w, l][j + 1]] for w in range(3)]; P[l].append((p, i, player[j], why, s[z], acc[z], [(f"{w + 1}. {C.WAYS[w]}: {setting(w, V[w, l])}", c[w]) for w in range(3)])); X[-1][f"cuts, {l}-cut level (ways 1 / 2 / 3)"] = " / ".join(str(len(q)) for q in c)
    rng = np.random.default_rng(0); who = [q for p in SIX for q in rng.choice(np.unique(player[g == p]), PER_POS, replace=False)]
    for l in LEVELS:
        cols = []
        for w in range(3):
            t = S[w, l]; r = np.random.default_rng(10 * l + w); seg = []
            for q in who:
                z = t.iloc[r.choice(np.flatnonzero(t.player.to_numpy() == q))]; a = off[z.p]; seg.append((s[a + z.start:a + z.end + 1], top[z.p], z["last"]))
            cols.append((f"{w + 1}. {C.WAYS[w]}: {setting(w, V[w, l])}", seg))
        jobs.append((f"{l}-cut level: one random segment from each of {len(who)} players ({PER_POS} per position, LB left out), all starting at frame 0", cols, od / f"segments_{l}_cuts.png"))
    with Pool(4) as pool:
        a = pool.map_async(draw_pages, [(P[l], od / f"plays_{l}_cuts.pdf") for l in LEVELS], chunksize=1); b = pool.map_async(draw_segments, jobs, chunksize=1); a.get(); b.get()
    # ---- report
    z = ["# Speed layer: three ways of cutting a play", "", f"{len(ids):,} game plays, {len(set(player))} development players. Drawings to pick from: no types, no scoring, no recommendation. Settings: LOG.md, 2026-12-22. **LB has only 2 players,** so it is shown but left out of the tuning and the totals.", "", SUMMARY, "",
         "## The three ways", "", "1. **Set frames:** a cut every N frames from the snap.", "2. **Set change in speed:** a cut at the first frame where speed is X% of his max or more away from the segment's first frame. Then start again from there.",
         "3. **Acceleration crosses 0:** a cut where speed stops rising or stops falling, if speed moves at least Y% of his max between it and the cuts on both sides.", "", "His max is his highest speed on that play. Segments are at least 3 frames long.", ""]
    for l in LEVELS:
        z += [f"## The {l}-cut level", "", *(["**This level is not even:** way 3 is at its most, with Y at 0, and still has fewer cuts than the other two.", "", f"Before the 3-frame minimum there are {reach[0]:.2f} turns per {PLAY_S} s. The minimum brings that to {R[2, l][1] * PLAY_S:.2f}, because a rise and fall under 3 frames apart are removed together. Removing only one of them would keep up to {reach[1]:.2f}, which is still short of the {R[0, l][1] * PLAY_S:.2f} the other two have.", ""] if V[2, l] == 0 else []), md(table(l)), "", "Inside the finished segments:", "", md(inside(l)), ""]
    z += [f"Lengths are in frames (0.1 s each) from one cut to the next, positions counted equally, LB left out. An average play is about {PLAY_S} s.", "", "## Plays where his max is less certain", "", "None was removed. Ways 2 and 3 measure in % of his max, so a small or shaky max moves their cuts.", "", md(Q, ".1f"), "",
          "## Drawings", "", "- Plays, the same page numbers at both levels: " + ", ".join(f"[{l}-cut level](plays_{l}_cuts.pdf)" for l in LEVELS), "- Segments: " + ", ".join(f"[{l}-cut level](segments_{l}_cuts.png)" for l in LEVELS), "",
          "The speed scale changes from page to page. 'Disagree most' = the highest share of cuts with no cut of another way within 3 frames, over both levels. These plays are picked to be unusual, so don't read them as typical.", "", md(pd.DataFrame(X)), "",
          "## Files", "", "- segments.parquet: every segment for each way and level, with its start and end frame, and whether it is the last one.", "- settings.json: the settings used.", ""]
    (od / "report.md").write_text("\n".join(z))


SUMMARY = """## What the drawings show

- **Way 3 can't reach the 4-cut level.** Even with Y at 0 it makes 2.9 cuts per 5.6 s, and the other two make 3.9. So compare way 3 with the others at the 2-cut level, where all three make 2.0.
- **Set frames cuts without looking at speed.** A cut can fall anywhere on the curve, and many segments hold both a rise and a fall. Its segments are all the same length, except the last.
- **Set change in speed cuts partway up or down.** The highest speed often sits inside a segment instead of at a cut (pages 2, 3 and 6). Cuts bunch up where speed changes fast. Where speed stays level there are none, so one segment can run most of the play (page 35).
- **Acceleration crosses 0 cuts at the tops and bottoms of the curve.** Each segment is mostly one rise or one fall. When speed rises, levels off and rises again without dropping, it makes no cut there (page 17). When speed rises for nearly the whole play, it can make no cut at all (pages 10 and 11, 2-cut level).
- **At the 4-cut level, way 3 also cuts at tiny changes** (page 7), because Y is 0.
- **The segment drawings look different.** Set frames fills its whole length with curves going every way. Set change in speed makes many short, steep segments and a few very long ones. Acceleration crosses 0 makes an X: rises starting low and falls starting high.
- **Positions get different numbers of cuts from ways 2 and 3.** At the 2-cut level, WR has the most cuts per play with way 2 (2.3) and the fewest with way 3 (1.5). DL has the most with way 3 (2.4)."""

if __name__ == "__main__":
    main()
