"""Path strategy step 6 (CLAUDE.md, LOG.md 2026-12-22): cut combine paths like game paths and see how well the 181 game types
fit them. Types stay as saved. Drill names only check results; frames only find standing still and describe segments.

    .venv/bin/python -m p1.pathcut_step6 [--workers N]"""
import argparse
import json
import time

from . import pathcut_step5 as S5  # first: it limits BLAS threads
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd
from numba import njit
from scipy import sparse

from . import data, pathcut as C, pathcut_step3 as S3, typesplit as TS
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import BLUE, INK, INK2, ORANGE, SURF, _plt
from .fs4b import MERGE
from .pathcut_frames import GROUPS as FRAMES, frame_group
from .pathcut_step4 import md
from .pathcut_step5_plays import times
from .preprocess import smooth

M, L, LIMIT, ST, N_PT = S5.M, S5.L, S5.LIMIT, S5.ST, S5.N_PT
POS = [p for p in S3.POS if p != "LB"]
BOOT, SAME_YD, SAME_BEND, SAME10, MIN_REPS, MIN_POS, SEED = 300, 0.05, 0.05, 1.1, 30, 10, 0
METRICS = ("same type", "distance between types, %", "same type, closest match", "distance, closest match, %")


# ---------------------------------------------------------------- paths
def w_cut(a):
    """A drill rep -> path points, spacing, cut borders (first, cuts, last) as point numbers. None if he never moves."""
    tr, v = a; p = C.path(tr, ST)
    return None if p is None else (p["P"], p["h"], np.r_[0, C.cut(p["P"], p["h"], M, v, ST), len(p["P"]) - 1].astype(int))


def w_facts(a):
    """Per segment (y0 to y1 yards): moving frames, still frames, largest raw to smoothed distance; and does it begin still?"""
    tr, y0, y1 = a; k, s, _ = C.frame_yards(tr, ST); q = np.asarray(tr["k"]) >= 0; X, Y = np.asarray(tr["x"], float), np.asarray(tr["y"], float); xs, ys = smooth(X, Y)[:2]
    runs = C.still_runs(xs[q], ys[q], ST); f0, f1, still = times(k, s, runs, y0, y1); off = np.hypot(X - xs, Y - ys)[q]
    top = [off[max(np.searchsorted(s, u + 1e-9, "right") - 1, 0): np.searchsorted(s, w - 1e-9) + 1].max() for u, w in zip(y0, y1)]
    return np.c_[f1 - f0 - still, still, top, np.full(len(y0), float(bool(runs) and runs[0][0] == 0))]


# ---------------------------------------------------------------- fit
def fit_types(X, shapes, chunk=4000):
    """-> closest type (current rule), its gap, closest type with the best turn, its gap."""
    out = []
    for s in range(0, len(X), chunk):
        a, b = S5.gaps(X[s:s + chunk], shapes), S5.gaps(X[s:s + chunk], shapes, True); r = np.arange(len(a)); i, j = a.argmin(1), b.argmin(1); out.append(np.c_[i, a[r, i], j, b[r, j]])
    q = np.concatenate(out); return q[:, 0].astype(int), q[:, 1], q[:, 2].astype(int), q[:, 3]


def fit_halves(X, nfl, sets):
    """sets: (average shapes, players who made them, players per type). Averages over the sets a segment's player had no part in."""
    keys = ("in", "in_best", "gap", "gap_best", "tiny5", "tiny10", "other"); S = {k: np.zeros(len(X)) for k in keys}; n = np.zeros(len(X), int)
    for shapes, made, npl in sets:
        ok = ~np.isin(nfl, made); t, g, tb, gb = fit_types(X[ok], shapes); n[ok] += 1
        for k, v in zip(keys, (g <= LIMIT, gb <= LIMIT, g, gb, npl[t] < 5, npl[t] < 10, t != tb)):
            S[k][ok] += v
    assert (n > 0).all(); return {k: v / n for k, v in S.items()} | {"sets": n}


# ---------------------------------------------------------------- matching with games
def match(a, b, bend=False):
    """Sparse rows of a x rows of b: same position, length within 5%, and bend within 0.05 if asked."""
    R, K = [], []
    for g in np.unique(a.g):
        i, j = np.flatnonzero(a.g == g), np.flatnonzero(b.g == g); j = j[np.argsort(b.yd.to_numpy()[j], kind="stable")]; y, v = b.yd.to_numpy()[j], a.yd.to_numpy()[i]
        lo, hi = np.searchsorted(y, v * (1 - SAME_YD) - 1e-9), np.searchsorted(y, v * (1 + SAME_YD) + 1e-9, "right"); n = hi - lo; r = np.repeat(i, n); c = j[np.concatenate([np.arange(p, q) for p, q in zip(lo, hi)] or [np.zeros(0, int)]).astype(int)]
        if bend:
            k = np.abs(a.bend.to_numpy()[r] - b.bend.to_numpy()[c]) <= SAME_BEND + 1e-9; r, c = r[k], c[k]
        R.append(r); K.append(c)
    R, K = np.concatenate(R), np.concatenate(K); return sparse.csr_matrix((np.ones(len(R)), (R, K)), shape=(len(a), len(b)))


def matched(W, vals, player, cnt):
    """Average of each row's matches under every resampling of players: {name: rows x draws}, NaN with no match."""
    c = cnt[:, player].T.astype(float)
    with ThreadPool(6) as tp:
        r = tp.map(lambda v: W @ (c if v is None else c * v[:, None]), [None, *vals.values()])
    with np.errstate(invalid="ignore", divide="ignore"):
        return {k: np.where(r[0] > 0, x / r[0], np.nan) for k, x in zip(vals, r[1:])}


def mean_ci(v, player, cnt):
    """Average under every resampling of players."""
    n = np.bincount(player, minlength=cnt.shape[1]); s = np.bincount(player, v, minlength=cnt.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (cnt @ s) / (cnt @ n)


def against(v, E, player, cnt):
    """Rows with a match: their average, their matches' average, the difference (all draws), rows used."""
    c = cnt[:, player].T * np.isfinite(E); n = c.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        a, b = (c * v[:, None]).sum(0) / n, (c * np.nan_to_num(E)).sum(0) / n
    return a[0], b[0], a - b, int(np.isfinite(E[:, 0]).sum())


def ci(d, f="+.1f"):
    return f"{d[0]:{f}} ({np.nanquantile(d[1:], .025):{f}} to {np.nanquantile(d[1:], .975):{f}})" if np.isfinite(d[0]) else "-"


# ---------------------------------------------------------------- same drill, same types
@njit(cache=True)
def pair_scores(off, typ, yd, D, player, ratio):
    """Every two reps of different players: METRICS (reps x reps x 4), NaN with nothing to compare. ratio 0: any length."""
    n = len(off) - 1; S = np.full((n, n, 4), np.nan)
    for a in range(n):
        for b in range(a):
            if player[a] == player[b]:
                continue
            na, nb = off[a + 1] - off[a], off[b + 1] - off[b]; e = d = 0.0; c = 0
            for k in range(min(na, nb)):
                i, j = off[a] + k, off[b] + k
                if ratio == 0 or max(yd[i], yd[j]) <= ratio * min(yd[i], yd[j]) + 1e-9:
                    e += typ[i] == typ[j]; d += D[typ[i], typ[j]]; c += 1
            if c:
                S[a, b, 0] = S[b, a, 0] = 100 * e / c; S[a, b, 1] = S[b, a, 1] = 100 * d / c
            e = d = 0.0; c = 0
            for u, w in ((a, b), (b, a)):
                for i in range(off[u], off[u + 1]):
                    best = np.inf; same = False
                    for j in range(off[w], off[w + 1]):
                        if ratio == 0 or max(yd[i], yd[j]) <= ratio * min(yd[i], yd[j]) + 1e-9:
                            best = min(best, D[typ[i], typ[j]]); same = same or typ[i] == typ[j]
                    if best < np.inf:
                        d += best; e += same; c += 1
            if c:
                S[a, b, 2] = S[b, a, 2] = 100 * e / c; S[a, b, 3] = S[b, a, 3] = 100 * d / c
    return S


def pair_mean(S, a, b, w):
    """Average of S over pairs a x b under every resampling (w: draws x reps), and the number of pairs."""
    Q = S[np.ix_(a, b)]; ok = np.isfinite(Q); f = lambda Z: ((w[:, a] @ Z) * w[:, b]).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return f(np.where(ok, Q, 0.0)) / f(ok.astype(float)), int(ok.sum()) // (2 if a is b else 1)


# ---------------------------------------------------------------- drawings
def draw_drills(a):
    f, pages, example = a; plt, _ = _plt(); from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(f) as pdf:
        for q, (head, reps) in enumerate(pages):
            fig, axs = plt.subplots(2, 3, figsize=(14, 9)); [ax.axis("off") for ax in axs.ravel()]
            for ax, (P, segs, t) in zip(axs.ravel(), reps):
                ax.axis("on"); ax.plot(*P[0], "o", ms=7, mfc=SURF, mec=INK, zorder=4)
                for k, (i, j, lab, last) in enumerate(segs):
                    ax.plot(*P[i:j + 1].T, color="#8a897f" if last else (BLUE, ORANGE)[k % 2], lw=2.4); m = P[(i + j) // 2]; ax.annotate(lab, m, fontsize=9, color=INK, ha="center", va="center", bbox=dict(boxstyle="round,pad=.15", fc=SURF, ec="none", alpha=.85), zorder=5)
                    if not last:
                        ax.plot(*P[j], "o", ms=4, color=INK, zorder=4)
                ax.set_aspect("equal", adjustable="datalim"); ax.set_title(t, fontsize=9, color=INK2); ax.grid(color="#e1e0d9", lw=.5)
            fig.suptitle(head + "\nNumbers = type, t = tiny. Gray = last segment. Black dots = cuts, white dot = start. Yards", fontsize=11); fig.tight_layout(); pdf.savefig(fig)
            if q == example:
                fig.savefig(f.with_name("drills_example.png"), dpi=70)
            plt.close(fig)


def draw_far(a):
    f, head, items = a; plt, _ = _plt(); fig, axs = plt.subplots(6, 8, figsize=(19, 15)); n = N_PT
    for k, (x, c, t, P, i, j) in enumerate(items):
        r, q = divmod(k, 4); ax = axs[r, 2 * q]; ax.plot(c[:n], c[n:], color=ORANGE, lw=2); ax.plot(x[:n], x[n:], color=BLUE, lw=1.7); ax.plot(0, 0, "o", ms=4, mfc=SURF, mec=INK); ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=7)
        ax = axs[r, 2 * q + 1]; ax.plot(*P.T, color="#8a897f", lw=1.2); ax.plot(*P[i:j + 1].T, color=BLUE, lw=2.6); ax.plot(*P[0], "o", ms=5, mfc=SURF, mec=INK); ax.set_aspect("equal", adjustable="datalim"); ax.tick_params(labelsize=6)
    fig.suptitle(head, fontsize=12); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(f, dpi=65); plt.close(fig)


def draw_fit(f, F):
    plt, _ = _plt(); F = F.sort_values("c"); y = np.arange(len(F)); fig, ax = plt.subplots(figsize=(10, .27 * len(F) + 1.6))
    ax.hlines(y, F.lo, F.hi, color=BLUE, lw=1.2); ax.plot(F.c, y, "o", color=BLUE, label="combine (95%)"); ax.plot(F.game, y, "D", ms=5, color=ORANGE, label="game segments, same length and position"); ax.set_yticks(y, [f"{a}  ({n})" for a, n in zip(F.drill, F.n)], fontsize=8); ax.set_ylim(-1, len(F))
    ax.set_xlabel("finished segments within 4% of a type, %  (half-player types, current turning rule)"); ax.grid(axis="x", color="#e1e0d9", lw=.6); ax.legend(frameon=False, loc="upper left"); ax.set_title("How well game types fit each drill (number of segments)"); fig.tight_layout(); fig.savefig(f, dpi=85); plt.close(fig)


# ---------------------------------------------------------------- run
def table(F, off, play, i0, i1, h, **kw):
    """One row per segment, and its shape at the same size."""
    X, line, st = S3.shapes(F, off, play, i0, i1, N_PT, ST.closed_yd); yd = (i1 - i0) * h[play]
    return pd.DataFrame({"play": play, "i0": i0, "i1": i1, "yd": yd, "line": line, "stray": st, "bend": 1 - line / yd, "closed": line < ST.closed_yd, "first": i0 == 0, "last": np.r_[play[1:] != play[:-1], True], **kw}), X / yd[:, None]


def run(cfg, workers):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); od = out_dir(cfg, "reports", "path", "step6"); s4, s5 = od.parent / "step4", od.parent / "step5"
    v = json.loads((od.parent / "step2" / "settings.json").read_text())[f"{M}, {L}"]; reps = data.drill_reps(cfg); reps["drill"] = reps.drill_name.replace(MERGE); trs = data.drill_trajectories(reps, cfg); assert_dev(trs); trs = {t["id"]: dict(t, k=np.arange(len(t["x"]))) for t in trs}; ids = reps.rep_id.to_numpy()
    D = S3.Data(cfg); u = data.game_units(cfg).set_index("unit_id").reindex(D.ids); gt = {t["id"]: t for t in data.game_trajectories(u.reset_index(), cfg, pre_snap=True)}; assert_dev(gt.values()); say(f"{len(reps):,} reps and {len(gt):,} game paths loaded")
    G0 = D.cuts[M, L]
    with Pool(workers) as pool:
        cut = pool.map(w_cut, [(trs[i], v) for i in ids], chunksize=50); assert all(c is not None for c in cut)
        n = np.array([len(c[2]) - 1 for c in cut]); play = np.repeat(np.arange(len(cut)), n); Fc = np.concatenate([c[0] for c in cut]); offc = np.r_[0, np.cumsum([len(c[0]) for c in cut])]; hc = np.array([c[1] for c in cut])
        c, Xc = table(Fc, offc, play, np.concatenate([q[2][:-1] for q in cut]), np.concatenate([q[2][1:] for q in cut]), hc); r = reps.iloc[play].reset_index(drop=True); c = c.assign(id=r.rep_id, nfl=r.nfl_id, g=r.pos_group, drill=r.drill, drill_type=r.drill_type, seg=c.groupby("play").cumcount())
        g, Xg = table(D.F, D.off, G0.play.to_numpy(), G0.i0.to_numpy(), G0.i1.to_numpy(), D.h); q = g.play.to_numpy(); g = g.assign(id=D.ids[q], nfl=u.nfl_id.to_numpy()[q].astype(int), g=D.g[q], seg=g.groupby("play").cumcount())
        for t, tr, h in ((c, trs, hc), (g, gt, D.h)):
            p = t.play.to_numpy(); w = np.flatnonzero(np.r_[True, p[1:] != p[:-1]]); e = np.r_[w[1:], len(p)]; y0, y1 = t.i0.to_numpy() * h[p], t.i1.to_numpy() * h[p]
            z = np.concatenate(pool.map(w_facts, [(tr[t.id.iat[a]], y0[a:b], y1[a:b]) for a, b in zip(w, e)], chunksize=100)); t["moving"], t["still"], t["raw_max"], t["starts_still"] = z[:, 0], z[:, 1], z[:, 2], z[:, 3] > 0
        say(f"cut: {(~c['last']).sum():,} finished combine segments; frames and raw points")
        # ---- the two kinds of types
        C0 = np.load(s4 / "average_shapes.npz")[f"{M}|{L}|4%"]; info = pd.read_csv(s5 / "all_types.csv", usecols=["type", "tiny"]); tiny = info.sort_values("type").tiny.to_numpy(bool); assert len(C0) == 181 and tiny.sum() == 114
        Z = pd.read_parquet(s4 / "segment_types.parquet"); Z = Z[(Z.method == M) & (Z.level == L) & np.isclose(Z.limit, LIMIT)].reset_index(drop=True)
        up, first = np.unique(D.player, return_index=True); ug = D.g[first]; ok = ug != "LB"; rng = np.random.default_rng(4); half = [up[ok][TS.halves(up[ok], ug[ok], rng)] for _ in range(S5.REPS)]; nfl_of = u.nfl_id.to_numpy()[first].astype(int)
        make = np.flatnonzero(~g["last"] & (g.g != "LB")); mp, jobs, made = D.player[g.play.to_numpy()[make]], [], []
        for k, hp in enumerate(half):
            for m in (np.isin(mp, hp), ~np.isin(mp, hp)):
                jobs.append((Xg[make[m]], g.g.to_numpy()[make[m]], 1 + k)); made.append(mp[m])
        H = pool.map(S5.w_half, jobs, chunksize=1)
    sets = [(h, nfl_of[np.unique(m)], np.array([len(np.unique(m[S5.gaps(x, h).argmin(1) == k])) for k in range(len(h))])) for h, m, (x, _, _) in zip(H, made, jobs)]; say(f"half-player types: {np.mean([len(h) for h in H]):.1f} per set")
    for t, X in ((c, Xc), (g, Xg)):
        a, ga, b, gb = fit_types(X, C0); t["type"], t["gap181"], t["type_best"], t["gap181_best"], t["tiny"] = a + 1, ga, b + 1, gb, tiny[a]
        for k, x in fit_halves(X, t.nfl.to_numpy(), sets).items():
            t[k] = x
    assert (g.type.to_numpy() == Z.type.to_numpy()).all() and (g.id.to_numpy() == Z.id.to_numpy()).all() and np.allclose(g.gap181, Z.gap), "games do not match step 4"
    pu = np.unique(np.r_[c.nfl, g.nfl]); c["p"], g["p"] = np.searchsorted(pu, c.nfl), np.searchsorted(pu, g.nfl); c["in_games"] = c.nfl.isin(set(g.nfl)); rng = np.random.default_rng(SEED); cnt = np.vstack([np.ones(len(pu), int), [np.bincount(rng.integers(len(pu), size=len(pu)), minlength=len(pu)) for _ in range(BOOT)]])
    for t in (c, g):
        t["len_group"], t["frame_group"] = pd.cut(t.yd, S5.BINS, labels=S5.BIN_NAMES, right=False).astype(str), frame_group(t.moving); t["in181"], t["in181_best"] = t.gap181 <= LIMIT, t.gap181_best <= LIMIT
    c.drop(columns=["play", "p"]).to_parquet(od / "combine_segments.parquet", index=False); say("fit")
    # ---- finished and last segments, LB apart, and their matches in games
    sub = lambda t, last: t[(t["last"] == last) & (t.g != "LB")].reset_index(drop=True); cf, cl, gf, gl = sub(c, False), sub(c, True), sub(g, False), sub(g, True)
    val = lambda t, ks: {k: t[k].to_numpy(float) for k in ks}; KS = ("in", "in_best", "tiny", "tiny5", "tiny10"); W, Wb, Wl = match(cf, gf), match(cf, gf, True), match(cl, gl); E, Eb, El = matched(W, val(gf, KS), gf.p.to_numpy(), cnt), matched(Wb, val(gf, ("in", "in_best", "raw_max")), gf.p.to_numpy(), cnt), matched(Wl, val(gl, ("in", "in_best")), gl.p.to_numpy(), cnt); say("matched with games")
    sh = lambda t, k: ci(100 * mean_ci(t[k].to_numpy(float), t.p.to_numpy(), cnt), ".1f"); mid = lambda x: float(np.median(x)) if len(x) else np.nan
    pct = lambda t, k: 100 * t[k].mean() if len(t) else np.nan
    def fitrow(name, a, b):
        return {"": name, "combine segments": len(a), "combine within 4%": sh(a, "in") if len(a) else "-", "games within 4%": pct(b, "in"), "combine, best turn": pct(a, "in_best"), "games, best turn": pct(b, "in_best"), "combine middle gap %": 100 * mid(a.gap), "games middle gap %": 100 * mid(b.gap), "combine middle yd": mid(a.yd), "games middle yd": mid(b.yd), "game segments": len(b)}
    def vs(m, t, E):
        o = {"with a game match": 0, "their fit %": np.nan, "matched games %": np.nan, "difference (95%)": "-", "best turn: difference (95%)": "-"}
        if m.any():
            p = t.p.to_numpy()[m]; a, b, d, k = against(t["in"].to_numpy(float)[m], E["in"][m], p, cnt); d2 = against(t["in_best"].to_numpy(float)[m], E["in_best"][m], p, cnt)[2]; o = {"with a game match": k, "their fit %": 100 * a, "matched games %": 100 * b, "difference (95%)": ci(100 * d), "best turn: difference (95%)": ci(100 * d2)}
        return o
    al = lambda t: np.ones(len(t), bool); T = {}
    T["overall"] = pd.DataFrame([fitrow("finished segments", cf, gf), fitrow("last segments", cl, gl), *(fitrow(f"LB, {n}", c[(c.g == "LB") & (c["last"] == k)], g[(g.g == "LB") & (g["last"] == k)]) for n, k in (("finished", False), ("last", True)))])
    T["181"] = pd.DataFrame([{"": n, "combine segments": len(a), "combine within 4%": pct(a, "in181"), "games within 4% (made the types)": pct(b, "in181"), "combine, best turn": pct(a, "in181_best"), "games, best turn": pct(b, "in181_best")} for n, a, b in (("finished", cf, gf), ("last", cl, gl))])
    T["matched"] = pd.DataFrame([{"": n, "combine segments": len(t), **vs(al(t), t, e)} for n, t, e in (("finished: same length, same position", cf, E), ("finished: same length and bend, same position", cf, Eb), ("last with last: same length, same position", cl, El))])
    T["position"] = pd.DataFrame([{**fitrow(p, cf[cf.g == p], gf[gf.g == p]), **vs((cf.g == p).to_numpy(), cf, E)} for p in POS]).drop(columns=["game segments", "combine middle gap %", "games middle gap %", "their fit %"])
    T["length"] = pd.DataFrame([fitrow(b, cf[cf.len_group == b], gf[gf.len_group == b]) for b in S5.BIN_NAMES]); T["frames"] = pd.DataFrame([fitrow(b, cf[cf.frame_group == b], gf[gf.frame_group == b]) for b in FRAMES])
    T["both"] = pd.DataFrame([{"length, yd": a, "moving frames": b, "combine segments": len(x), "combine within 4%": pct(x, "in"), "combine, best turn": pct(x, "in_best"), "game segments": len(y), "games within 4%": pct(y, "in"), "games, best turn": pct(y, "in_best")} for a in S5.BIN_NAMES for b in FRAMES for x, y in [(cf[(cf.len_group == a) & (cf.frame_group == b)], gf[(gf.len_group == a) & (gf.frame_group == b)])] if len(x) + len(y)])
    dr = lambda t, E, by: pd.DataFrame([{**dict(zip(by, k)), "reps": int(((reps.pos_group != "LB") & np.logical_and.reduce([reps[{"g": "pos_group"}.get(b, b)] == q for b, q in zip(by, k)])).sum()), "segments": int(m.sum()), "players": t.nfl[m].nunique(), "middle yd": mid(t.yd[m]), "middle share lost to bending %": 100 * mid(t.bend[m]), "within 4% (95%)": sh(t[m], "in"), "best turn %": pct(t[m], "in_best"), **vs(m, t, E)} for k in t[by].drop_duplicates().sort_values(by).itertuples(index=False, name=None) for m in [np.logical_and.reduce([(t[b] == q).to_numpy() for b, q in zip(by, k)])]])
    T["drill"], T["drill_last"], T["drill_pos"] = dr(cf, E, ["drill"]), dr(cl, El, ["drill"]), dr(cf, E, ["drill", "g"]); key = lambda s: s.str.split(" ").str[0].astype(float)
    for k in ("drill", "drill_last"):
        T[k] = T[k].iloc[np.argsort(key(T[k]["within 4% (95%)"]), kind="stable")]
    T["drill_pos"].to_csv(od / "fit_by_drill_and_position.csv", index=False); say("fit tables")
    # ---- what does not fit
    far = lambda t: t["in"] < .5; look = lambda n, t: {"": n, "segments": len(t), "yd: 10%": t.yd.quantile(.1), "middle": mid(t.yd), "90%": t.yd.quantile(.9), "share lost to bending, middle %": 100 * mid(t.bend), "moving frames, middle": mid(t.moving), "ends within 0.5 yd of its start %": pct(t, "closed"), "has standing still %": 100 * (t.still > 0).mean(), "first segment %": pct(t, "first"), "gap, middle %": 100 * mid(t.gap), "gap, best turn, middle %": 100 * mid(t.gap_best), "within 4% with the best turn %": pct(t, "in_best")}
    T["not"] = pd.DataFrame([look(f"{n}, {w}", t[far(t) == b]) for n, t in (("combine", cf), ("games", gf), ("combine last", cl), ("games last", gl)) for w, b in (("fits", False), ("does not fit", True))])
    T["not_len"] = pd.DataFrame([{"length, yd": b, "combine: do not fit": int(far(x).sum()), "share of all that do not fit %": 100 * far(x).sum() / far(cf).sum(), "games: do not fit": int(far(y).sum()), "share of all that do not fit % ": 100 * far(y).sum() / far(gf).sum()} for b in S5.BIN_NAMES for x, y in [(cf[cf.len_group == b], gf[gf.len_group == b])]])
    bb = [-1, .02, .05, .1, .2, .4, 1.01]; T["bend"] = pd.DataFrame([{**fitrow(f"{max(100 * lo, 0):.0f} to {min(100 * hi, 100):.0f}%", cf[(cf.bend >= lo) & (cf.bend < hi)], gf[(gf.bend >= lo) & (gf.bend < hi)])} for lo, hi in zip(bb[:-1], bb[1:])])
    # ---- starts, players, raw points, best turn type
    st = lambda t, s: t[t["first"] & (t.starts_still == s)]; T["first"] = pd.DataFrame([fitrow("first segment, begins standing still", st(cf, True), st(gf, True)), fitrow("first segment, begins moving", st(cf, False), st(gf, False)), fitrow("later segments", cf[~cf["first"]], gf[~gf["first"]])])
    m = {b: (cf.in_games == b).to_numpy() for b in (True, False)}; T["players"] = pd.DataFrame([{"players": n, "players ": cf.nfl[m[b]].nunique(), "segments": int(m[b].sum()), "within 4% (95%)": sh(cf[m[b]], "in"), "best turn %": pct(cf[m[b]], "in_best"), "within 4% of the 181 %": pct(cf[m[b]], "in181"), **vs(m[b], cf, E)} for n, b in (("also in the games", True), ("combine only", False))])
    a, b, d, k = against(cf.raw_max.to_numpy(), Eb["raw_max"], cf.p.to_numpy(), cnt); raw_line = f"Largest raw-to-smoothed distance in a segment, average: combine {a:.4f} yd, matched games {b:.4f} yd, difference {ci(d, '+.4f')}. {k:,} of {len(cf):,} segments have a match."
    T["turn"] = pd.DataFrame([{"": n, "181 types: another type is closest with the best turn %": 100 * (t.type != t.type_best).mean(), "half-player types %": pct(t, "other"), "only the segments that end within 0.5 yd of their start, 181 types %": 100 * (t.type != t.type_best)[t.closed].mean(), "how many of those": int(t.closed.sum())} for n, t in (("combine finished", cf), ("games finished", gf), ("combine last", cl), ("games last", gl))])
    # ---- types used
    one = lambda n, k, e: {"tiny means": n, "combine %": sh(cf, k), "games %": pct(gf, k), "games, same length and position %": 100 * against(cf[k].to_numpy(float), e[k], cf.p.to_numpy(), cnt)[1], "difference (95%)": ci(100 * against(cf[k].to_numpy(float), e[k], cf.p.to_numpy(), cnt)[2]), "last: combine %": pct(cl, k), "last: games %": pct(gl, k)}
    T["tiny"] = pd.DataFrame([one("the 114 tiny of the 181", "tiny", E), one("half-player types, under 5 players", "tiny5", E), one("half-player types, under 10 players", "tiny10", E)])
    mix = cf.g.value_counts(normalize=True); wt = (gf.g.map(mix) / gf.g.map(gf.g.value_counts())).to_numpy(); nW = np.asarray(W.sum(1)).ravel(); ok = nW > 0; wl = np.asarray((sparse.diags(np.where(ok, 1 / np.maximum(nW, 1), 0)) @ W).sum(0)).ravel() / ok.sum(); bc = lambda t, w=None: np.bincount(t.type.to_numpy() - 1, w, minlength=181)
    cp = np.array([np.bincount(cf.p, cf.type == t, minlength=len(pu)) for t in range(1, 182)]); dr_n = cnt @ np.bincount(cf.p, minlength=len(pu)); gp = np.array([np.bincount(gf.p, wt * (gf.type == t), minlength=len(pu)) for t in range(1, 182)]); share = 100 * (cnt @ cp.T) / dr_n[:, None]; gs = cnt @ gp.T; gs = 100 * gs / gs.sum(1)[:, None]; dif = share - gs
    top = lambda t: "; ".join(f"{k} {n}" for k, n in cf.drill[cf.type == t].value_counts().head(3).items()); U = pd.DataFrame({"type": np.arange(1, 182), "tiny": tiny, "combine segments": bc(cf), "game segments": bc(gf), "combine %": share[0], "games, same positions %": 100 * bc(gf, wt), "games, same positions and lengths %": 100 * bc(gf, wl), "difference (95%)": [ci(dif[:, k], "+.2f") for k in range(181)], "combine players": cf.groupby("type").nfl.nunique().reindex(range(1, 182), fill_value=0).to_numpy(), "middle yd, combine": cf.groupby("type").yd.median().reindex(range(1, 182)).to_numpy(), "middle yd, games": gf.groupby("type").yd.median().reindex(range(1, 182)).to_numpy(), "most common drills": [top(t) for t in range(1, 182)]})
    U.to_csv(od / "types_used.csv", index=False); T["more"], T["less"] = U.assign(o=dif[0]).sort_values("o", ascending=False).drop(columns="o").head(12), U.assign(o=dif[0]).sort_values("o").drop(columns=["o", "most common drills"]).head(12); rng = np.random.default_rng(SEED); un = [181 - len(np.unique(rng.choice(gf.type, len(cf), p=wt / wt.sum()))) for _ in range(200)]
    never = f"Types with no finished combine segment: {int((bc(cf) == 0).sum())} of 181 ({int(((bc(cf) == 0) & tiny).sum())} of them tiny). As many game segments drawn at random with the same positions would leave {np.mean(un):.0f} ({np.quantile(un, .025):.0f} to {np.quantile(un, .975):.0f}). Types holding 90% of segments: combine {int(np.searchsorted(np.cumsum(np.sort(bc(cf))[::-1]) / len(cf), .9)) + 1}, games {int(np.searchsorted(np.cumsum(np.sort(bc(gf))[::-1]) / len(gf), .9)) + 1}."; say("types used")
    # ---- same drill, same types
    B = S5.gaps(C0, C0, True); saved = pd.read_csv(s5 / "gaps_between_types_best_turn.csv", index_col=0).to_numpy() / 100; assert np.allclose(B, saved, atol=2e-5); np.fill_diagonal(B, 0); R, cnt2 = [], cnt[:201]; nrep = reps[reps.pos_group != "LB"].drill.value_counts(); sizes = []
    for p in POS:
        rg = reps[reps.pos_group == p]; vc = rg.drill.value_counts(); keep = sorted(x for x in vc.index if vc[x] >= MIN_POS and nrep[x] >= MIN_REPS); ix = np.flatnonzero((reps.pos_group == p) & reps.drill.isin(keep)); dn = reps.drill.to_numpy()[ix]; pl = np.searchsorted(pu, reps.nfl_id.to_numpy()[ix]); w = cnt2[:, pl].astype(float); res = {}
        for ver, tab in (("finished", c[~c["last"]]), ("with last", c)):
            t = tab[tab.play.isin(ix)]; off = np.r_[0, np.cumsum(t.groupby("play").size().reindex(ix, fill_value=0).to_numpy())]
            for ln, ra in (("any length", 0.0), ("within 10% length", SAME10)):
                S = pair_scores(off, t.type.to_numpy() - 1, t.yd.to_numpy(), B, pl, ra); res |= {(ver, ln, mm): S[..., k] for k, mm in enumerate(METRICS)}
        k = n[ix] - 1; same = np.where(pl[:, None] == pl[None], np.nan, 100.0 * (k[:, None] == k[None])); res["finished", "any length", "same number of segments"] = same
        for (ver, ln, mm), S in res.items():
            a, b = [], []; has = np.isfinite(S).any(1)
            for x in keep:
                i, o = np.flatnonzero(dn == x), np.flatnonzero(dn != x); s1, n1 = pair_mean(S, i, i, w); s2, n2 = pair_mean(S, i, o, w); enough = int((has & (dn == x)).sum() >= MIN_POS); a += [s1] * enough; b += [s2] * enough; R.append({"position": p, "drill": x, "segments used": ver, "length rule": ln, "measure": mm, "in the average": bool(enough), "reps": len(i), "pairs, same drill": n1, "same drill": s1[0], "pairs, other drills": n2, "other drills": s2[0], "d": s1 - s2})
            R.append({"position": p, "drill": "ALL (drills equal)", "segments used": ver, "length rule": ln, "measure": mm, "reps": len(ix), "pairs, same drill": 0, "same drill": np.nanmean([x[0] for x in a]), "pairs, other drills": 0, "other drills": np.nanmean([x[0] for x in b]), "d": np.nanmean([x - y for x, y in zip(a, b)], 0)})
    R = pd.DataFrame(R); al_ = R[R.drill.str.startswith("ALL")]; key = ["segments used", "length rule", "measure"]
    T["same"] = pd.DataFrame([{**dict(zip(key, k)), "same drill": q["same drill"].mean(), "other drills": q["other drills"].mean(), "difference (95%)": ci(np.mean(np.stack(q.d), 0)), **{r.position: f"{r['same drill']:.1f} / {r['other drills']:.1f}" for _, r in q.iterrows()}} for k, q in al_.groupby(key, sort=False)])
    R["difference (95%)"] = R.d.map(ci); R = R.drop(columns="d"); R.to_csv(od / "same_drill.csv", index=False); f = R[(R.measure.isin([METRICS[0], METRICS[2], METRICS[3], "same number of segments"])) & (R["segments used"] == "finished") & (R["length rule"] == "any length") & ~R.drill.str.startswith("ALL")]
    P = f.assign(v=f["same drill"].map("{:.1f}".format) + " / " + f["other drills"].map("{:.1f}".format)).pivot(index=["position", "drill", "reps"], columns="measure", values="v").reset_index(); P = P.merge(f[f.measure == METRICS[3]][["position", "drill", "pairs, same drill", "difference (95%)"]].rename(columns={"difference (95%)": "closest match distance: difference (95%)"}), on=["position", "drill"]); P["o"] = P["closest match distance: difference (95%)"].str.split(" ").str[0].replace("-", "nan").astype(float); T["same_drill"] = P.sort_values(["position", "o"]).drop(columns="o")[["position", "drill", "reps", "pairs, same drill", "same number of segments", METRICS[0], METRICS[2], METRICS[3], "closest match distance: difference (95%)"]]; say("same drill")
    # ---- drawings
    rng = np.random.default_rng(SEED); lab = lambda t: f"{t.type}{'t' if t.tiny else ''}"; pages = []
    for x in sorted(reps.drill[reps.pos_group != "LB"].unique()):
        q = reps[(reps.drill == x) & (reps.pos_group != "LB")]; q = q.iloc[rng.permutation(len(q))].drop_duplicates("nfl_id").head(6); pages.append((f"{x}: {len(q)} random reps", [(cut[i][0] - cut[i][0][0], [(s.i0, s.i1, lab(s), s.last) for s in c[c.play == i].itertuples()], f"rep {ids[i]}, {reps.pos_group.iat[i]}") for i in q.index]))
    draw_drills((od / "drills.pdf", pages, next(k for k, p in enumerate(pages) if p[0].startswith("W_DRILL"))))
    X = Xc[np.flatnonzero(~c["last"] & (c.g != "LB"))]
    for nm, score, un_ in (("percent", cf.gap181_best, "% of length"), ("yards", cf.gap181_best * cf.yd, "yards")):
        o = cf.assign(s=score).sort_values("s", ascending=False).drop_duplicates("id").head(24); it = []
        for i, s in o.iterrows():
            a = C0[s.type_best - 1]; n_ = N_PT; z1, z2, zx = a[:n_] + 1j * a[n_:], a[:n_] - 1j * a[n_:], X[i][:n_] + 1j * X[i][n_:]; z = z1 if abs(np.vdot(z1, zx)) >= abs(np.vdot(z2, zx)) else z2; q = z * np.exp(1j * np.angle(np.vdot(z, zx))); it.append((X[i], np.r_[q.real, q.imag], f"{s.g} {s.drill[:26]}\n{s.yd:.1f} yd, gap {100 * s.gap181_best:.1f}% = {s.gap181_best * s.yd:.2f} yd, type {s.type_best}", cut[s.play][0], s.i0, s.i1))
        draw_far((od / f"farthest_{nm}.png", f"Finished combine segments farthest from every type, in {un_} (best turn). Blue = the segment, orange = the closest type's average. Right: the whole rep", it)); T[f"far_{nm}"] = o.assign(**{"gap %": 100 * o.gap181_best, "gap yd": o.gap181_best * o.yd, "bend %": 100 * o.bend})[["g", "drill", "yd", "bend %", "gap %", "gap yd", "moving"]]
    q = T["drill"]; q = q[q.segments >= 20]; w = q["within 4% (95%)"].str.extract(r"([\d.]+) \(([\d.]+) to ([\d.]+)\)").astype(float); draw_fit(od / "fit_by_drill.png", pd.DataFrame({"drill": q.drill, "n": q.segments, "c": w[0], "lo": w[1], "hi": w[2], "game": q["matched games %"]})); say("drawings")
    # ---- report
    nocut = int((n == 1).sum()); y = c[c.g != "LB"]; S = lambda k, f=".1f": md(T[k], f)
    out = ["# Step 6: do the 181 game types fit the combine?", "", "<!-- SUMMARY -->", "", "## How to read this", "",
        f"{len(reps):,} reps of {reps.nfl_id.nunique()} development players (LB: 3 players, shown apart), cut like the game paths (C yards, few, {v:.4f} yd). {len(cf):,} finished and {len(cl):,} last segments without LB. {nocut:,} reps have no cut. Last segments hold {100 * y.yd[y['last']].sum() / y.yd.sum():.0f}% of the combine yards.", "",
        "Fit = share of segments within 4% of the closest type. Unless it says 181, it uses step 4's half-player types, and only sets the segment's own player did not help make. Same length = game segments within 5% of the length at the same position. 95% intervals resample players. No pass mark.", "",
        "## 1. Fit", "", S("overall"), "", "With the 181 types (games made them, so only read the combine column):", "", S("181"), "", "Against matched game segments:", "", S("matched"), "",
        "### By position", "", S("position"), "", "### By drill", "", "Finished segments, worst fit first. Drills with few segments say little. ![fit](fit_by_drill.png)", "", S("drill"), "", "By drill and position: fit_by_drill_and_position.csv.", "",
        "### By length", "", S("length"), "", "### By moving frames", "", S("frames"), "", "### By length and moving frames", "", S("both"), "", "### By share of length lost to bending", "", S("bend"), "",
        "## 2. What doesn't fit", "", "Fits = within 4% in at least half of the sets used.", "", S("not"), "", S("not_len"), "", "Farthest in % of length (farthest_percent.png):", "", S("far_percent", ".2f"), "", "Farthest in yards (farthest_yards.png):", "", S("far_yards", ".2f"), "",
        "## 3. Which types are used", "", "181 types, finished segments.", "", never, "", "Tiny types:", "", S("tiny"), "", "Used more in the combine than at the same positions in games:", "", S("more", ".2f"), "", "Used less:", "", S("less", ".2f"), "", "All types: types_used.csv.", "",
        "## 4. Same drill, same types?", "", f"Same drill / other drills at the same position, averages over pairs of reps from different players. Positions and drills count equally. Drills with at least {MIN_REPS} reps and {MIN_POS} at the position; the averages also need {MIN_POS} reps with a segment to compare, which leaves out drills that are hardly ever cut (still in the drill table). For same type and same number, higher means more alike; for distance, lower does. Closest match = the closest segment anywhere in the other rep.", "", S("same"), "", "By drill (finished segments, any length; same drill / other drills):", "", S("same_drill"), "", "Everything: same_drill.csv.", "",
        "## 5. Last segments", "", "Compared with game last segments. In the combine the recording stops while he is still running.", "", S("drill_last"), "",
        "## 6. Checks", "", "### Starts", "", S("first"), "", "### Players who are not in the games", "", S("players"), "", "### Is another type closest with the best turn?", "", S("turn"), "", "### Raw to smoothed distance, same length and bend", "", raw_line + " A bigger distance is not proof of more noise.", "",
        "## Files", "", "- combine_segments.parquet: every combine segment with its type, gaps, frames and drill", "- drills.pdf: 6 random reps per drill with type numbers (drills_example.png is one page)", "- farthest_percent.png, farthest_yards.png, fit_by_drill.png", "- types_used.csv, same_drill.csv, fit_by_drill_and_position.csv", ""]
    (od / "report.md").write_text("\n".join(out)); say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); run(load_config(), ap.parse_args().workers)
