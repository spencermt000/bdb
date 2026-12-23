"""Path strategy step 2 (CLAUDE.md): do the cuts hold up when the play is changed a little? Reports only; no choices."""
import argparse
import json
import re
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import cutnoise, data, pathcut as C, pathcut_step1 as S1
from .common import load_config, out_dir
from .fixedlen import assert_dev, warp
from .fixedlen_an import BLUE, INK, INK2, ORANGE, SURF, _plt, md

ST = C.Settings()
METHODS, LEVELS = ("E", "D yards", "C yards"), ("few", "medium")
CHANGES = ("noise 0.5x", "noise 1x", "first 0-2 yd removed", "last 0-2 yd removed", "last third removed", "20% faster", "20% slower")
REMOVALS = CHANGES[2:5]
TOL, DRAWS, BW, BOOT = 0.5, 20, 8.0, 1000
TURNS = (10, 30, 60, 90, 120, 150)
COLOR = {"E": BLUE, "D yards": ORANGE, "C yards": "#1baf7a"}


# ---------------------------------------------------------------- changing a play
def changed(tr, base, rng, nm):
    """-> {change: (P, h, to_original, lo, hi)} or None if nothing is left. to_original: yards on the changed path ->
    yards on the original path. lo, hi: the part of the original path that is still there. base = C.frame_yards(tr)."""
    k0, s0, knots = base; L = s0[-1]; seed = int(rng.integers(2 ** 31)); u, w = rng.uniform(0, 2, 2); out = {}

    def redo(t, factor=1.0):
        k, s, q = C.frame_yards(t, ST); r = C.even_points(q[1], q[2], ST)     # = C.path, smoothed once
        if r is None:
            return None
        on = lambda f: np.interp(f / factor, k0, s0)
        return r[0], r[1], lambda y: on(np.interp(y, s, k)), float(on(k[0])), float(on(k[-1]))

    def part(a, b):
        r = C.crop(knots, a, b, ST)
        return None if r is None else (r[0], r[1], lambda y: np.asarray(y) + a, a, b)
    for c, m in zip(CHANGES, (0.5, 1.0)):
        x, y = cutnoise.add_tracking_noise(np.asarray(tr["x"]), np.asarray(tr["y"]), nm, m, np.random.default_rng(seed))
        out[c] = redo(dict(tr, x=x, y=y))
    out[CHANGES[2]] = part(u, L); out[CHANGES[3]] = part(0.0, L - w); out[CHANGES[4]] = part(0.0, 2 * L / 3)
    out[CHANGES[5]] = redo(warp(tr, 0.8), 0.8); out[CHANGES[6]] = redo(warp(tr, 1.2), 1.2)
    return out


def random_cuts(n, L, method, rng, draws=DRAWS):
    """(draws, n) yards: n cuts anywhere on a path of L yards that keep every segment >= min_seg (C: not the last)."""
    m = ST.min_seg; room = max(L - m * (n + (method not in C.FORWARD)), 0.0)
    return np.sort(rng.uniform(0, room, (draws, n)), axis=1) + m * np.arange(1, n + 1)


def nearest(a, b):
    """Distance from each of a to the closest of b (inf if b is empty). b may have leading axes."""
    b = np.asarray(b, float)
    if b.shape[-1] == 0:
        return np.full((*b.shape[:-1], len(a)), np.inf)
    return np.abs(np.asarray(a)[:, None] - b[..., None, :]).min(-1)


def score(orig, new, rnd, lo, hi):
    """orig, new: cut yards on the original path. rnd: (draws, n) random cuts, same scale."""
    keep = (orig >= lo - 1e-9) & (orig <= hi + 1e-9); a = orig[keep]; r = nearest(a, rnd)
    return {"keep": keep, "dist": nearest(a, new), "rand_hit": (r <= TOL).mean(0), "rand_dist": r[0] if len(r) else np.full(len(a), np.inf),
            "new": int((nearest(new, orig) > TOL).sum()), "rand_new": float((np.stack([nearest(q, orig) for q in rnd]) > TOL).sum(1).mean()) if len(new) else 0.0}


def _init(V, nm, show):
    global _V, _NM, _SHOW
    _V, _NM, _SHOW = V, nm, show


def w_play(tr):
    if (np.asarray(tr["k"]) >= 0).sum() < 2:
        return None
    fy = C.frame_yards(tr, ST); r = C.even_points(fy[2][1], fy[2][2], ST)
    if r is None:
        return None
    base = {"P": r[0], "h": r[1]}; rng = np.random.default_rng([20261222, int(tr["id"])]); ch = changed(tr, fy, rng, _NM)
    cuts, plays, pic = [], [], {}
    for (m, l), v in _V.items():
        c0 = C.cut(base["P"], base["h"], m, v, ST); y0 = c0 * base["h"]; seg = C.segments(base["P"], base["h"], c0, m, ST)[:-1]
        turn = C.turn_deg(*[[s[k] for s in seg] for k in ("line", "next_line", "both_line")]); pic[m, l, "original"] = (base["P"], c0, y0)
        for c, r in ch.items():
            if r is None:
                plays.append((m, l, c, 0, 0, np.nan, np.nan, np.nan, 0.0, True)); continue
            P, h, back, lo, hi = r; q = C.cut(P, h, m, v, ST); y = back(q * h); R = back(random_cuts(len(q), (len(P) - 1) * h, m, rng))
            z = score(y0, y, R, lo, hi); a = y0[z["keep"]]
            edge = (a - lo if c == CHANGES[2] else hi - a) if c in REMOVALS else np.full(len(a), np.inf)
            cuts += [(m, l, c, *t) for t in zip(a, turn[z["keep"]], z["dist"], z["rand_hit"], z["rand_dist"], edge)]
            plays.append((m, l, c, len(a), len(q), z["new"], z["rand_new"], (len(P) - 1) * h, hi - lo, False))
            pic[m, l, c] = (P, q, y)
    return tr["id"], tr["nfl_id"], tr["pos_group"], cuts, plays, pic if tr["id"] in _SHOW else None


# ---------------------------------------------------------------- tables
def intervals(K, seed=0):
    """Share found, random share and their difference with 95% intervals, resampling players."""
    t = K.assign(hit=K.dist <= TOL).groupby("nfl_id")[["hit", "rand_hit"]].sum().join(K.groupby("nfl_id").size().rename("n"))
    A = t.to_numpy(float); w = np.random.default_rng(seed).multinomial(len(A), np.full(len(A), 1 / len(A)), BOOT) @ A
    f, r = A[:, 0].sum() / A[:, 2].sum(), A[:, 1].sum() / A[:, 2].sum(); q = lambda v: np.quantile(v, [.025, .975])
    w = w[w[:, 2] > 0]; return f, q(w[:, 0] / w[:, 2]), r, f - r, q((w[:, 0] - w[:, 1]) / w[:, 2])


def order(t, extra=()):
    for c, v in (("level", LEVELS), ("method", METHODS), ("change", CHANGES)):
        t[c] = pd.Categorical(t[c], v)
    return t.sort_values(["level", "method", "change", *extra]).reset_index(drop=True)


def main_table(K, Q):
    rows = []
    for (m, l, c), k in K.groupby(["method", "level", "change"], observed=True):
        q = Q[(Q.method == m) & (Q.level == l) & (Q.change == c) & ~Q.gone]; f, fi, r, d, di = intervals(k)
        rows.append({"level": l, "method": m, "change": c, "cuts scored": len(k), "found %": 100 * f, "95%": f"{100 * fi[0]:.1f} to {100 * fi[1]:.1f}", "random %": 100 * r,
                     "found - random": 100 * d, "95% ": f"{100 * di[0]:.1f} to {100 * di[1]:.1f}", "cuts per 10 yd before": 10 * q.scored.sum() / q.orig_yd.sum(),
                     "after": 10 * q.cuts.sum() / q.yd.sum(), "new cuts per 10 yd": 10 * q.new.sum() / q.yd.sum(), "new, % of cuts": 100 * q.new.sum() / max(q.cuts.sum(), 1),
                     "random new, % of cuts": 100 * q.rand_new.sum() / max(q.cuts.sum(), 1)})
    return order(pd.DataFrame(rows))


def move_table(K):
    rows = []
    for (m, l, c), k in K.groupby(["method", "level", "change"], observed=True):
        d = k.dist.to_numpy(); r = k.rand_dist.to_numpy(); q = lambda v, p: np.quantile(v, p, method="higher")
        rows.append({"level": l, "method": m, "change": c, **{f"within {x:g} yd %": 100 * (d <= x + 1e-9).mean() for x in (0.1, 0.25, 0.5, 1, 2)},
                     "median yd": q(d, .5), "75%": q(d, .75), "90%": q(d, .9), "random median yd": q(r, .5), "no cut left on play %": 100 * np.isinf(d).mean()})
    return order(pd.DataFrame(rows))


def position_table(K):
    k = K.assign(hit=K.dist <= TOL); a = k.groupby(["level", "method", "change", "g"], observed=True)[["hit", "rand_hit"]].mean() * 100
    t = (a.hit.map("{:.0f}".format) + " (" + a.rand_hit.map("{:.0f}".format) + ")").unstack("g"); return order(t[[g for g in S1.GROUPS if g in t]].reset_index())


def smooth_rate(x, y, at, bw=BW):
    """Gaussian-weighted average of y at each value, and the weight behind it in cuts."""
    # counts on a 0.5-degree grid first, so the curve costs the same for any number of cuts
    e = np.arange(-0.25, 180.5, 0.5); mid = (e[:-1] + e[1:]) / 2; n = np.histogram(x, e)[0]; s = np.histogram(x, e, weights=np.asarray(y, float))[0]
    w = np.exp(-0.5 * ((np.asarray(at, float)[:, None] - mid) / bw) ** 2); den = w @ n
    return np.divide(w @ s, den, out=np.full(len(den), np.nan), where=den > 0), den


def turn_table(K):
    rows = []
    for (m, l, c), k in K[K.turn.notna()].groupby(["method", "level", "change"], observed=True):
        hit = (k.dist <= TOL).to_numpy(float); f, n = smooth_rate(k.turn, hit, TURNS); r, _ = smooth_rate(k.turn, k.rand_hit, TURNS)
        rows.append({"level": l, "method": m, "change": c, **{f"{t}°": f"{100 * a:.0f} ({100 * b:.0f})" if z >= 50 else "-" for t, a, b, z in zip(TURNS, f, r, n)},
                     "rank corr., turn and found": spearmanr(k.turn, hit)[0] if hit.std() > 0 else np.nan})
    return order(pd.DataFrame(rows))


# ---------------------------------------------------------------- drawings
def fig_curves(K, path, kind):
    plt, _ = _plt(); fig, axs = plt.subplots(2, 7, figsize=(23, 7.4), sharex=True, sharey=True)
    for i, l in enumerate(LEVELS):
        for j, c in enumerate(CHANGES):
            ax = axs[i, j]; ax.grid(color="#e1e0d9", lw=0.6)
            for m in METHODS:
                k = K[(K.method == m) & (K.level == l) & (K.change == c)]
                if kind == "turn":
                    k = k[k.turn.notna()]; x = np.arange(0, 181, 2); f, n = smooth_rate(k.turn, k.dist <= TOL, x); r, _ = smooth_rate(k.turn, k.rand_hit, x); f[n < 50] = r[n < 50] = np.nan
                else:
                    x = np.arange(0, 3.01, 0.05); f = np.searchsorted(np.sort(k.dist), x + 1e-9, side="right") / len(k); r = np.searchsorted(np.sort(k.rand_dist), x + 1e-9, side="right") / len(k)
                ax.plot(x, 100 * f, color=COLOR[m], lw=2, label=m); ax.plot(x, 100 * r, color=COLOR[m], lw=1.2, ls=":")
            ax.set_ylim(0, 102); ax.set_title(f"{l}: {c}", fontsize=10)
            if i:
                ax.set_xlabel("turn at the cut, degrees" if kind == "turn" else "yards")
        axs[i, 0].set_ylabel("% of cuts found within 0.5 yd" if kind == "turn" else "% with a cut within this distance")
    axs[0, 0].legend(frameon=False, loc="lower right" if kind == "move" else "best"); fig.suptitle("Solid = the method, dotted = the same number of random cuts", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=75); plt.close(fig)


def draw_changes(a):
    m, l, picks, pics, f = a
    plt, _ = _plt(); from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(f) as pdf:
        for q, r in enumerate(picks.itertuples()):
            pic = pics[r.id]; P0, c0, y0 = pic[m, l, "original"]; mid = (P0.min(0) + P0.max(0)) / 2; half = max(np.ptp(P0, axis=0).max() / 2 * 1.12, 1.5)
            fig, axs = plt.subplots(2, 4, figsize=(16, 9))
            for ax, c in zip(axs.ravel(), ("original", *CHANGES)):
                ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_aspect("equal"); ax.grid(color="#e1e0d9", lw=0.6)
                ax.plot(*P0.T, color="#c3c2b7", lw=5, solid_capstyle="round")
                if (m, l, c) in pic:
                    P, cc, y = pic[m, l, c]; ax.plot(*P.T, color=BLUE, lw=1.8); ax.plot(*P[cc].T, "o", color=ORANGE, ms=6, mec=SURF, zorder=5)
                    ax.set_title(f"{c}: {len(cc)} cut{'s' * (len(cc) != 1)}", fontsize=11)
                else:
                    ax.set_title(f"{c}: nothing left", fontsize=11)
                ax.plot(*P0[c0].T, "o", mfc="none", mec=INK, ms=13, mew=1.4, zorder=4); ax.plot(*P0[0], "s", mfc=SURF, mec=INK, ms=7, zorder=3)
            fig.suptitle(f"{m}, {l}. {r.g}, play {q + 1} of {len(picks)} ({r.why}), id {r.id}, {y_len(P0):.1f} yd.   Black ring = original cut, orange dot = cut on this version, "
                         "grey = original path, blue = this version, white square = start", fontsize=10, color=INK2)
            fig.tight_layout(); pdf.savefig(fig)
            if q == 1:
                fig.savefig(f.with_name(f.stem + "_example.png"), dpi=75)
            plt.close(fig)


def y_len(P):
    return float(np.hypot(*np.diff(P, axis=0).T).sum())


# ---------------------------------------------------------------- run
def step1_again(paths, full, cfg):
    """Step 1 settings and its drawn plays, found again on the unchanged plays. The full run must match what step 1 saved."""
    V, cuts = {}, {}
    for m, l in [*((m, "medium") for m in C.METHODS), *((m, "few") for m in METHODS)]:
        V[m, l], _ = C.tune(paths, m, C.LEVELS[l], ST); cuts[m, l] = [C.cut(p["P"], p["h"], m, V[m, l], ST) for p in paths]
    picks, _ = S1.pick(paths, cuts); picks["id"] = [paths[n]["id"] for n in picks.n]; V = {(m, l): V[m, l] for l in LEVELS for m in METHODS}
    if full:
        t = pd.read_parquet(out_dir(cfg, "data") / "path_segments.parquet", columns=["method", "level", "id", "seg", "i0"], filters=[("method", "in", METHODS), ("level", "in", LEVELS)])
        for (m, l) in V:
            s = t[(t.method == m) & (t.level == l) & (t.seg > 0)].sort_values(["id", "seg"]); o = np.argsort([p["id"] for p in paths], kind="stable")
            ids = np.concatenate([np.full(len(cuts[m, l][i]), paths[i]["id"]) for i in o]); pos = np.concatenate([cuts[m, l][i] for i in o])
            assert np.array_equal(ids, s.id) and np.array_equal(pos, s.i0), f"{m} {l}: cuts differ from step 1"
        txt = (out_dir(cfg, "reports", "path", "step1") / "report.md").read_text().split("## Plays drawn")[1]
        old = [int(z.split("|")[3].replace(",", "")) for z in txt.splitlines() if re.match(r"\| [A-Z]+ ", z)]
        assert old == picks.id.tolist(), "drawn plays differ from step 1"
    return V, picks


def run(cfg, plays, workers):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); od = out_dir(cfg, "reports", "path", "step2", *(["pilot"] if plays else []))
    units = cutnoise.real_units(cfg, cutnoise.N_REAL_PER_PLAYER)
    if plays:
        units = units[units.unit_id.isin(np.random.default_rng(0).permutation(np.sort(units.unit_id))[:plays])]
    trs = data.game_trajectories(units, cfg, pre_snap=True); assert_dev(trs); say(f"{len(trs)} plays loaded")
    with Pool(workers) as pool:
        paths = [r for r in pool.map(S1.w_path, trs, chunksize=100) if r is not None]
    V, picks = step1_again(paths, not plays, cfg); say("step 1 settings and cuts found again" + ("" if plays else ", identical"))
    with Pool(workers, initializer=_init, initargs=(V, cutnoise.noise_model(cfg), set(picks.id))) as pool:
        res = [r for r in pool.imap(w_play, trs, chunksize=50) if r is not None]
    say("changed, cut and scored"); pics = {r[0]: r[5] for r in res if r[5] is not None}
    K = pd.DataFrame([(r[0], r[1], r[2], *c) for r in res for c in r[3]], columns=["id", "nfl_id", "g", "method", "level", "change", "yd", "turn", "dist", "rand_hit", "rand_dist", "edge"])
    Q = pd.DataFrame([(r[0], r[1], r[2], *c) for r in res for c in r[4]], columns=["id", "nfl_id", "g", "method", "level", "change", "scored", "cuts", "new", "rand_new", "yd", "orig_yd", "gone"])
    K.to_parquet(od / "cuts.parquet", index=False); Q.to_parquet(od / "plays.parquet", index=False); (od / "settings.json").write_text(json.dumps({f"{m}, {l}": v for (m, l), v in V.items()}, indent=1))
    main = main_table(K, Q); far = main_table(K[(K.edge >= ST.min_seg) & K.change.isin(REMOVALS)], Q)[["level", "method", "change", "cuts scored", "found %", "95%", "random %"]]
    far["left out"] = K[K.change.isin(REMOVALS) & (K.edge < ST.min_seg)].groupby(["level", "method", "change"]).size().reindex(pd.MultiIndex.from_frame(far[["level", "method", "change"]].astype(str)), fill_value=0).to_numpy()
    mv, pos, tu = move_table(K), position_table(K), turn_table(K); gone = Q[Q.gone].groupby("change").id.nunique(); say("tables")
    with Pool(min(workers, 8)) as pool:
        a = pool.map_async(draw_changes, [(m, l, picks, pics, od / f"plays_{l}_{m.replace(' ', '_')}.pdf") for m, l in V], chunksize=1)
        b = [pool.apply_async(fig_curves, (K, od / f"{n}.png", n)) for n in ("move", "turn")]; a.get(); [z.get() for z in b]
    say("drawings"); num = K.groupby("g").nfl_id.nunique()
    L = ["# Path strategy, step 2: do the cuts hold up?", "", f"{len(res):,} game plays, {len({r[1] for r in res})} development players. Settings: LOG.md, 2026-12-22. No pass mark and no winner.", "", "<!-- SUMMARY -->", "",
         "## 1. Main table", "", "- Found = an original cut has a cut on the changed play within 0.5 yd of the same place on the original path. Only cuts on the part still there are scored.",
         "- Random = the same score for the same number of random cuts on the same plays. 95% intervals resample players.", "- New = a cut on the changed play with no original cut within 0.5 yd. A cut that moves farther counts as not found and as new.", "", md(main, ".2f", False), "",
         "### Removals, without original cuts under 1 yd from the new end", "", "The 1-yd minimum segment usually makes those cuts impossible.", "", md(far, ".1f", False), "",
         "## 2. How far the cuts move", "", "Distance along the original path from an original cut to the nearest cut on the changed play.", "", "![move](move.png)", "", md(mv, ".2f", False), "",
         "## 3. By position", "", f"Found %, random % in brackets. LB has only {int(num.get('LB', 0))} players.", "", md(pos, ".0f", False), "",
         "## 4. By how sharp the corner is", "", "Turn in degrees from the three saved distances: 0 = carries straight on, 180 = comes straight back. Found %, random % in brackets, smoothed over about 8 degrees; - = too few cuts.", "",
         "![turn](turn.png)", "", md(tu, ".2f", False), "", "## 5. Drawings", "", "The 38 step 1 plays: " + ", ".join(f"`plays_{l}_{m.replace(' ', '_')}.pdf`" for m, l in V) + ".", "",
         "## 6. Plays with nothing left after a change", "", ", ".join(f"{c}: {n}" for c, n in gone.items()) or "None.", ""]
    (od / "report.md").write_text("\n".join(L)); say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plays", type=int); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    run(load_config(), a.plays, a.workers)
