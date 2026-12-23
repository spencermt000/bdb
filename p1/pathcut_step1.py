"""Path strategy step 1 (CLAUDE.md): the same number of cuts, different places. Tables and drawings only; no choices."""
import argparse
import itertools
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from numba import njit

from . import cutnoise, data, pathcut as C
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import INK, INK2, ORANGE, SURF, _plt, md

ST = C.Settings()
MATCH_YD, PER_GROUP = 1.0, 3
GROUPS = ["WR", "TE", "DB", "LB", "EDGE", "DL", "OL"]
PAIR = ("#2a78d6", "#0d366b")            # neighboring segments alternate


def w_path(tr):
    r = C.path(tr, ST)
    return None if r is None else dict(r, id=tr["id"], nfl_id=tr["nfl_id"], g=tr["pos_group"])


def cut_all(paths, m, lev):
    v, _ = C.tune(paths, m, C.LEVELS[lev], ST)
    cuts = [C.cut(p["P"], p["h"], m, v, ST) for p in paths]
    seg = pd.DataFrame([dict(s, n=i) for i, (p, c) in enumerate(zip(paths, cuts)) for s in C.segments(p["P"], p["h"], c, m, ST)])
    seg.insert(0, "method", m); seg.insert(1, "level", lev)
    return m, lev, v, cuts, seg


@njit(cache=True)
def unmatched(a, b):
    """Share of all cuts of a and b (yards) with no cut of the other within MATCH_YD."""
    if len(a) + len(b) == 0:
        return 0.0
    c = 0
    for u, w in ((a, b), (b, a)):
        for p in u:
            hit = False
            for q in w:
                if abs(p - q) <= MATCH_YD:
                    hit = True; break
            c += not hit
    return c / (len(a) + len(b))


def pick(paths, cuts, seed=0):
    ms = [m for m in C.METHODS if m != "A"]; rows = []
    for i, p in enumerate(paths):
        y = [cuts[m, "medium"][i] * p["h"] for m in ms]
        rows.append((i, p["g"], p["nfl_id"], np.mean([len(q) for q in y]),
                     np.mean([unmatched(a, b) for a, b in itertools.combinations(y, 2)])))
    t = pd.DataFrame(rows, columns=["n", "g", "nfl_id", "cuts", "dis"]); out = []
    for g in GROUPS:
        q = t[t.g == g]; r = q.sample(frac=1, random_state=seed).drop_duplicates("nfl_id").head(PER_GROUP)
        out.append(r.assign(why="random"))
        s = q[(q.cuts >= 2) & ~q.nfl_id.isin(r.nfl_id)].sort_values("dis", ascending=False).drop_duplicates("nfl_id").head(PER_GROUP)
        out.append(s.assign(why="most disagreement"))
    return pd.concat(out, ignore_index=True), t


def draw_plays(a):
    lev, picks, paths, cuts, V, f = a
    plt, _ = _plt(); from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(f) as pdf:
        for q, r in enumerate(picks.itertuples()):
            p = paths[r.n]; P = p["P"]; c0 = (P.min(0) + P.max(0)) / 2; half = max(np.ptp(P, axis=0).max() / 2 * 1.12, 1.5)
            fig, axs = plt.subplots(2, 4, figsize=(16, 8.6)); ax = axs.ravel()
            for a_, m in zip(ax, C.METHODS):
                cc = cuts[r.n][m]; b = np.r_[0, cc, len(P) - 1]
                for j, (u, w) in enumerate(zip(b[:-1], b[1:])):
                    a_.plot(*P[u:w + 1].T, color=PAIR[j % 2], lw=2.4, solid_capstyle="butt")
                a_.plot(*P[cc].T, "o", color=ORANGE, ms=7, mec=SURF, zorder=4)
                a_.plot(*P[0], "o", mfc=SURF, mec=INK, ms=9, zorder=5); a_.plot(*P[-1], "s", color=INK, ms=6, zorder=5)
                a_.set_xlim(c0[0] - half, c0[0] + half); a_.set_ylim(c0[1] - half, c0[1] + half); a_.set_aspect("equal"); a_.grid(color="#e1e0d9", lw=0.6)
                a_.set_title(f"{m}: {len(cc)} cut{'s' * (len(cc) != 1)}", fontsize=12)
            ax[7].axis("off")
            ax[7].text(0, 1, f"{r.g}, play {q + 1} of {len(picks)}\n{r.why}\n{(len(P) - 1) * p['h']:.1f} yd traveled\nid {p['id']}\n\nwhite dot = start\nblack square = end\n"
                             f"orange dot = cut\nblue / dark blue = neighboring segments\n\nLevel: {lev}, {C.LEVELS[lev]} cuts per 10 yd\non average over all plays", va="top", fontsize=12, color=INK2, transform=ax[7].transAxes)
            fig.tight_layout(); pdf.savefig(fig)
            if q in (0, 3):
                fig.savefig(f.with_name(f"{f.stem}_example{q // 3 + 1}.png"), dpi=75)
            plt.close(fig)
    return f.name


def draw_overlay(a):
    lev, rows, f, closed = a
    plt, _ = _plt(); fig, axs = plt.subplots(4, 2, figsize=(17, 17)); ax = axs.ravel()
    top = np.quantile([np.abs(q).max() for v in rows.values() for q, _ in v] or [1.0], 0.97) * 1.05
    side = min(max(np.quantile([np.abs(q[:, 1]).max() for v in rows.values() for q, _ in v] or [1.0], 0.99) * 1.15, top * 0.2), top * 0.45)
    for a_, m in zip(ax, C.METHODS):
        for q, nx in rows[m]:
            a_.plot(*q.T, color=PAIR[0], lw=0.8, alpha=0.35)
            if nx is not None:
                d = nx - q[-1]; L = np.hypot(*d)
                if L > 1e-9:
                    e = q[-1] + d / L * top * 0.06; a_.plot([q[-1, 0], e[0]], [q[-1, 1], e[1]], color=ORANGE, lw=0.8, alpha=0.6)
        a_.plot(0, 0, "o", mfc=SURF, mec=INK, ms=8, zorder=5); a_.set_xlim(-top * 0.35, top); a_.set_ylim(-side, side); a_.set_aspect("equal")
        a_.set_title(f"{m}: {len(rows[m])} segments", fontsize=12); a_.set_xlabel("yd")
    ax[7].axis("off")
    ax[7].text(0, 1, f"Level: {lev}, {C.LEVELS[lev]} cuts per 10 yd\n\nOne random segment per player\nStart = white dot\n" +
               ("Ends where it started (under 0.5 yd),\nturned by its farthest point\n" if closed else "Turned so the end is to the right\n") +
               "Orange = where the next segment heads\n\nSegments cut off by the end of the play\nare left out. The largest may run off the edge.", va="top", fontsize=12, color=INK2, transform=ax[7].transAxes)
    fig.tight_layout(); fig.savefig(f, dpi=80); plt.close(fig)
    return f.name


def unit_shape(Q, n=20):
    i = np.linspace(0, len(Q) - 1, n); R = C.turned(Q, st=ST); k = np.arange(len(Q))
    return np.c_[np.interp(i, k, R[:, 0]), np.interp(i, k, R[:, 1])]


def variety(seg, paths, seed=0, n_pairs=4000):
    rows = []
    for (m, lev), s in seg.groupby(["method", "level"], sort=False):
        s = s[~s.unfinished]; rng = np.random.default_rng(seed)
        t = s.iloc[rng.integers(len(s), size=2 * n_pairs)]
        sh = np.stack([unit_shape(paths[n]["P"][i:j + 1]) / y for n, i, j, y in zip(t.n, t.i0, t.i1, t.yd)])
        pl = np.array([paths[n]["nfl_id"] for n in t.n]); a, b = np.arange(n_pairs), np.arange(n_pairs, 2 * n_pairs); ok = pl[a] != pl[b]
        gap = np.sqrt(((sh[a] - sh[b]) ** 2).sum(2).mean(1))[ok].mean()
        e = s.both_line / (s.line + s.next_line)
        rows.append({"level": lev, "method": m, "segments": len(s), "length p10": s.yd.quantile(.1), "median": s.yd.median(), "p90": s.yd.quantile(.9),
                     "stray median, yd": s.stray.median(), "stray p90, yd": s.stray.quantile(.9), "% with path within 2% of straight": 100 * (s.yd <= 1.02 * s.line).mean(),
                     "avg gap, % of length": 100 * gap, "% end where started": 100 * s.closed.mean(), "corner: median": e.median(), "corner: p10": e.quantile(.1)})
    return pd.DataFrame(rows)


def run(cfg, plays, workers):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True)
    od = out_dir(cfg, "reports", "path", "step1", *(["pilot"] if plays else []))
    units = cutnoise.real_units(cfg, cutnoise.N_REAL_PER_PLAYER)
    if plays:
        units = units[units.unit_id.isin(np.random.default_rng(0).permutation(np.sort(units.unit_id))[:plays])]
    trs = data.game_trajectories(units, cfg, pre_snap=True); assert_dev(trs); say(f"{len(trs)} plays loaded")
    with Pool(workers) as pool:
        paths = [r for r in pool.map(w_path, trs, chunksize=100) if r is not None]
    say(f"{len(paths)} paths")
    jobs = [(m, l) for l in C.LEVELS for m in C.METHODS]
    res = [cut_all(paths, m, l) for m, l in jobs]             # compiled and quick; a pool only adds start-up time
    V = {(m, l): v for m, l, v, _, _ in res}; cuts = {(m, l): c for m, l, _, c, _ in res}; seg = pd.concat([r[4] for r in res], ignore_index=True); say("tuned and cut")
    g = np.array([p["g"] for p in paths]); yd = np.array([(len(p["P"]) - 1) * p["h"] for p in paths])
    rate = pd.DataFrame([{"level": l, "method": m, "setting": V[m, l], "all": 10 * (n := np.array([len(c) for c in cuts[m, l]])).sum() / yd.sum(),
                          **{k: 10 * n[g == k].sum() / yd[g == k].sum() for k in GROUPS if (g == k).any()}} for m, l in jobs])
    still = pd.DataFrame([{"position": k, "plays": int(q.sum()), "yd per play": yd[q].mean(), "yd removed per play": np.mean([p["raw_yd"] for p, z in zip(paths, q) if z]) - yd[q].mean(),
                           "% of yards removed": 100 * (1 - yd[q].sum() / sum(p["raw_yd"] for p, z in zip(paths, q) if z)),
                           "% of frames standing still": 100 * sum(p["still_frames"] for p, z in zip(paths, q) if z) / sum(p["frames"] for p, z in zip(paths, q) if z)}
                          for k in [*GROUPS, "all"] for q in [(g == k) if k != "all" else np.ones(len(g), bool)] if q.any()])
    picks, dis = pick(paths, cuts); var = variety(seg, paths); say("tables")
    ag = pd.DataFrame(np.nan, index=C.METHODS, columns=C.METHODS)
    for a, b in itertools.combinations(C.METHODS, 2):
        ag.loc[a, b] = ag.loc[b, a] = 100 * (1 - _pool_unmatched(paths, cuts, a, b))
    agree = ag.rename_axis("method").reset_index(); say("agreement")
    pid = np.array([p["nfl_id"] for p in paths]); ov = []
    for l in C.LEVELS:
        for closed in (False, True):
            rows = {}
            for m in C.METHODS:
                s = seg[(seg.method == m) & (seg.level == l) & ~seg.unfinished & (seg.closed == closed)]
                s = s.assign(pid=pid[s.n]).sample(frac=1, random_state=0).drop_duplicates("pid"); rows[m] = []
                for z in s.itertuples():
                    P = paths[z.n]["P"]; c = cuts[m, l][z.n]; b = np.r_[0, c, len(P) - 1]
                    if z.seg + 2 < len(b):
                        rows[m].append(C.turned(P[z.i0:z.i1 + 1], P[b[z.seg + 2]], ST))
                    else:
                        rows[m].append((C.turned(P[z.i0:z.i1 + 1], st=ST), None))
            ov.append((l, rows, od / f"segments_{l}{'_closed' if closed else ''}.png", closed))
    sub = {i: {m: None for m in C.METHODS} for i in picks.n}; pl = []
    for l in C.LEVELS:
        pl.append((l, picks, {i: paths[i] for i in sub}, {i: {m: cuts[m, l][i] for m in C.METHODS} for i in sub}, V, od / f"plays_{l}.pdf"))
    with Pool(min(workers, 9)) as pool:
        a = pool.map_async(draw_plays, pl, chunksize=1); b = pool.map_async(draw_overlay, ov, chunksize=1); a.get(); b.get()
    say("drawings")
    dd = od if plays else out_dir(cfg, "data"); ids = np.array([p["id"] for p in paths])
    seg.assign(id=ids[seg.n], nfl_id=pid[seg.n], pos_group=g[seg.n]).drop(columns="n").to_parquet(dd / "path_segments.parquet", index=False)
    pd.concat([pd.DataFrame({"id": p["id"], "i": np.arange(len(p["P"])), "x": p["P"][:, 0], "y": p["P"][:, 1]}) for p in paths]).to_parquet(dd / "path_points.parquet", index=False)
    L = ["# Path strategy, step 1: same number of cuts, different places", "", f"{len(paths):,} game plays, {len(set(pid))} development players. Settings: LOG.md, 2026-12-22. LB has very few players.", "", "<!-- SUMMARY -->", "",
         "## Settings found and cuts per 10 yd, by position", "", "Setting: yards for A, B, C yards, D yards and E; path / straight line for the ratio versions.", "", md(rate, ".3f", False), "",
         "## How varied the segments are (last unfinished segments left out)", "",
         "- Stray = farthest point from the straight stretch between start and end.", "- Avg gap = average distance between two random segments from different players after stretching to the same path length.",
         "- Corner = straight line over both segments / sum of the two straight lines. 1 = carries straight on, 0 = comes back to where the first one started.", "", md(var, ".2f", False), "",
         "## How often two methods cut in the same place, medium level", "", f"% of the two methods' cuts that have a cut of the other within {MATCH_YD:g} yd along the path.", "", md(agree, ".0f", False), "",
         "## Standing still", "", md(still, ".2f", False), "", "## Plays drawn", "", md(picks.assign(id=ids[picks.n])[["g", "why", "id", "cuts", "dis"]], ".2f", False), ""]
    (od / "report.md").write_text("\n".join(L)); say("done")


def _pool_unmatched(paths, cuts, a, b):
    u = n = 0
    for p, x, y in zip(paths, cuts[a, "medium"], cuts[b, "medium"]):
        k = len(x) + len(y); n += k; u += k * unmatched(x * p["h"], y * p["h"])
    return u / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plays", type=int); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    run(load_config(), a.plays, a.workers)
