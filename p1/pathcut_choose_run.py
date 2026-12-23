"""The 181 or the 124 types: do paths with the same route or drill look more alike? (CLAUDE.md, LOG.md 2026-12-22, "choose"). Reports
only; no type is changed. Everything goes to out/reports/path/choose/.      .venv/bin/python -m p1.pathcut_choose_run [--workers N]"""
import argparse
import json
import pickle
import time
from pathlib import Path

from . import pathcut_step5 as S5  # first: it limits BLAS threads
from multiprocessing import Pool

import numba
import numpy as np
import pandas as pd

from . import data, pathcut_choose as C, pathcut_rotate as R, pathcut_step3 as S3, pathcut_step5_plays as PL, pathcut_step6 as S6, pathcut_turning as U, pathcut_types as T
from .common import load_config, out_dir, raw
from .fixedlen import assert_dev
from .fixedlen_an import BLUE, INK, INK2, ORANGE, SURF, _plt, group_weights
from .pathcut_step4 import md
from .units import KEYS

M, L, LIMIT, ST, POS = S5.M, S5.L, S5.LIMIT, S5.ST, S6.POS
A, B = "181", "124"
DRAWS, SHUF, N_RANDOM, FEW_PATHS, FEW_PLAYERS = 300, 5, 200000, 50, 10
REPEAT = ("GAUNTLET_DRILL", "PASS_RUSH_DROP", "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION", "PASS_RUSH_DRILL", "POST_CORNER_ROUTE", "SHORT_SHUTTLE", "THREE_CONE_DRILL", "SHORT_ZONE_BREAKS", "CORNER_ROUTE", "SPEED_OUT_ROUTE_LEFT")
CAUGHT, PICKED = ("pass_outcome_caught", "pass_outcome_touchdown"), "pass_outcome_interception"
FLAGS = ("before the catch", "the catch falls inside it", "after the catch")
MAIN = [f"{A} type", f"{A} distance", f"{A} first type", f"{A} first distance", f"{B} type", f"{B} distance", f"{B} first type", f"{B} first distance", "shape", "length"]
ORD = [f"{A} type", f"{A} distance", f"{B} type", f"{B} distance", "shape", "length"]
NAME = {"type": "share with the same type", "distance": "distance between types", "first type": "first segment's type only", "first distance": "first segment's distance only"}


def _init(G):
    global _G
    _G = G


def w_version(out):
    """Both sets made without the players of these groups -> 181 method, 124 method, players used."""
    X, g, grp = _G["make"]; m = ~np.isin(grp, out); X, g = X[m], g[m]; w = group_weights(g); a = T.Slicer(X, w).types(LIMIT); need = U.holding(T.nearest(X, a)[0], w, len(a)); S = R.Slicer(X, w); b = S.types(LIMIT)
    for n in range(len(b), len(b) + 120):
        b = S.types(LIMIT, n)
        if U.holding(R.nearest(X, b)[0], w, len(b)) >= need:
            return a, b, need
    raise ValueError("detail not reached")


def w_sort(a):
    s, C_ = a; return [(T.nearest if s == A else R.nearest)(X, C_)[0].astype(np.int16) for X in _G["X"]]


def catches(cfg, u):
    """Frame after the snap of the catch and of an interception for every path (first event in the player's own frames)."""
    out = []
    for yr in sorted(u.season.unique()):
        t = pd.read_csv(raw(cfg, f"game_tracking_{yr}.csv"), usecols=KEYS + ["time", "event"]).merge(u[KEYS + ["unit_id", "snap_fi"]], on=KEYS); t = t.sort_values(KEYS + ["time"]); t["k"] = t.groupby(KEYS, sort=False).cumcount() - t.snap_fi; t = t[t.k >= 0]
        out.append(pd.concat([t[t.event.isin(CAUGHT)].groupby("unit_id").k.min().rename("catch_k"), t[t.event == PICKED].groupby("unit_id").k.min().rename("picked_k")], axis=1))
    return pd.concat(out).reindex(u.unit_id)


# ---------------------------------------------------------------- one position
def score(d, ver, lab, dist, say):
    """All checks of steps 2 to 4 for one position. -> {(block, measure): results}, scores needed for drawings, per-path results."""
    res = {}; n = np.diff(d["off"]); cnt = d["cnt"]; far = d["pl"][:, None] != d["pl"]; other = d["play"][:, None] != d["play"]; W = cnt[d["pl"]].astype(np.float32); per = {}
    def sub(ix):
        s = np.concatenate([np.arange(d["off"][i], d["off"][i + 1]) for i in ix]) if len(ix) else np.zeros(0, int); return np.r_[0, np.cumsum(n[ix])], d["Z"][s], d["yd"][s], d["grp"][ix], s
    def put(block, name, S, ok, ix, by=None):
        """by: also apart for these groups of paths."""
        A_ = [C.checks(x, d["label"][ix], ok, d["pl"][ix], cnt) for x in S]; A_ = A_[0] if len(A_) == 1 else np.mean(A_, 0); w = W[ix]
        for b, m in [(block, np.ones(len(ix), bool))] + ([((*block, k), g) for k, g in by] if by else []):
            q = [C.average(x[m], w[m]) for x in A_]; f = [np.isfinite(x[m][:, 0]) for x in A_]; res[(b, name)] = {"check 1": q[0], "check 2": q[1], "chance": q[2], "paths 1": int(f[0].sum()), "paths 2": int(f[1].sum()), "players 1": len(np.unique(d["pl"][ix][m][f[0]])), "players 2": len(np.unique(d["pl"][ix][m][f[1]]))}
        return A_
    two = np.flatnonzero(n >= 2); off, Z, yd, g, s = sub(two); f = far[np.ix_(two, two)]; pal = other[np.ix_(two, two)] & ~np.eye(len(two), dtype=bool); ok = f & pal; S = C.path_scores(off, Z, yd, g, ver, lab[:, :, s], dist, pal); eq = n[two][:, None] == n[two]; same = d["label"][two][:, None] == d["label"][two]; up = np.triu(ok, 1)
    for k, m in enumerate(MAIN):
        per[m] = put(("all",), m, [S[k]], ok, two)[:, :, 0]; put(("same number",), m, [S[k]], ok & eq, two, [("2", n[two] == 2), ("3", n[two] == 3), ("4 or more", n[two] > 3)])
    zero = np.zeros_like(ver); Q = C.path_scores(off, Z, yd, g, zero, lab[:, :, s], dist, ok)
    for k in (0, 1, 4, 5):
        put(("all, saved",), MAIN[k], [Q[k]], ok, two); put(("same number, saved",), MAIN[k], [Q[k]], ok & eq, two)
    mean = lambda X, m: float(np.nanmean(X[m], dtype=np.float64)) if m.any() else np.nan; info = {"pairs same": int((up & same).sum()), "pairs different": int((up & ~same).sum()), "mean": {(m, w): (mean(X[k], up & same), mean(X[k], up & ~same)) for w, X in (("unseen", S), ("saved", Q)) for k, m in enumerate(MAIN) if w == "unseen" or k in (0, 1, 4, 5)}}; del Q
    one = np.flatnonzero(n == 1)
    if len(one) > 1:
        o1, z1, y1, g1, s1 = sub(one); k1 = far[np.ix_(one, one)] & other[np.ix_(one, one)]; S1 = C.path_scores(o1, z1, y1, g1, ver, lab[:, :, s1], dist, k1)
        for k in (0, 1, 4, 5, 8, 9):
            put(("one segment",), MAIN[k], [S1[k]], k1, one)
    say("step 2")
    # order
    for how, least in ((1, 2), (2, 3)):
        ix = np.flatnonzero(n >= least)
        if len(ix) < 3:
            continue
        o, z, y, g_, s_ = sub(ix); k_ = far[np.ix_(ix, ix)] & other[np.ix_(ix, ix)] & (n[ix][:, None] == n[ix]); by = [(str(v), n[ix] == v) for v in (2, 3) if v >= least] + [("4 or more", n[ix] > 3)]
        X = [C.ordered_scores(o, z, y, g_, ver, lab[:, :, s_], dist, k_, 0, 0)] + [C.ordered_scores(o, z, y, g_, ver, lab[:, :, s_], dist, k_, how, 1 + r) for r in range(SHUF)]
        for k, m in enumerate(ORD):
            put(("order", how, "real"), m, [X[0][k]], k_, ix, by); put(("order", how, "shuffled"), m, [x[k] for x in X[1:]], k_, ix, by)
        del X
    # repeats
    rep = {}; lb = d["label"][two]
    for l in np.unique(lb):
        if d["repeat"] is None or d["names"][l] in d["repeat"]:
            r = (~f) & pal & same & (lb == l)[:, None]; i = np.flatnonzero(lb == l)
            if r.any():
                rep[d["names"][l]] = {m: C.one_vote(S[k][np.ix_(i, i)], lb[i], d["pl"][two][i], cnt, r[np.ix_(i, i)]) for k, m in enumerate(MAIN) if k in (0, 1, 4, 5, 8)} | {"number": C.one_vote((~eq[np.ix_(i, i)]).astype(float), lb[i], d["pl"][two][i], cnt, r[np.ix_(i, i)])}
    say("steps 3 and 4"); return res, info, rep, {"two": two, A: np.where(ok, S[1], np.nan), B: np.where(ok, S[5], np.nan)}, per


def by_version(d, dist, step=5):
    """Added after seeing results: both checks when every pair uses one and the same remade version. -> versions x (type, distance) x sets x checks."""
    n = np.diff(d["off"]); two = np.flatnonzero(n >= 2); s = np.concatenate([np.arange(d["off"][i], d["off"][i + 1]) for i in two]); off = np.r_[0, np.cumsum(n[two])]; pl = d["pl"][two]; ok = (pl[:, None] != pl) & (d["play"][two][:, None] != d["play"][two]); one = np.ones((len(d["cnt"]), 1)); nv = dist.shape[1]; out = np.empty((nv, 2, 2, 2)); z = np.zeros(len(two), np.int64)
    for a in range(0, nv, step):
        v = np.arange(a, min(a + step, nv)); q = C.path_scores(off, d["Z"][s], d["yd"][s], z, np.zeros((1, 1), np.int64), np.concatenate([d["lab"][k][v][:, None][:, :, s] for k in (0, 1)]), np.concatenate([dist[k][v][:, None] for k in (0, 1)]), ok)
        for k in (0, 1):
            for j, i in enumerate(v):
                for m in (0, 1):
                    x = C.checks(q[4 * (k * len(v) + j) + m], d["label"][two], ok, pl, one); out[i, m, k] = [100 * np.nanmean(x[h]) for h in (0, 1)]
    return out


def closest(X, rng, k=3):
    """The k closest per row; ties in random order."""
    return np.lexsort((rng.random(X.shape), np.where(np.isfinite(X), X, np.inf)), axis=1)[:, :k]


# ---------------------------------------------------------------- drawings
def draw_path(ax, P, segs, title, box=None):
    ax.plot(*P[0], "o", ms=6, mfc=SURF, mec=INK, zorder=4)
    for k, (i, j, last) in enumerate(segs):
        ax.plot(*P[i:j + 1].T, color="#8a897f" if last else (BLUE, ORANGE)[k % 2], lw=2.2); ax.annotate(str(k + 1), P[(i + j) // 2], xytext=(7 if k % 2 else -7, 0), textcoords="offset points", ha="center", va="center", fontsize=7, bbox=dict(boxstyle="round,pad=.12", fc=SURF, ec="none", alpha=.85), zorder=5)
        if not last:
            ax.plot(*P[j], "o", ms=3.5, color=INK, zorder=4)
    m = (P.min(0) + P.max(0)) / 2; h = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), 2) * .58; ax.set_xlim(m[0] - h, m[0] + h); ax.set_ylim(m[1] - h, m[1] + h); ax.set_aspect("equal"); ax.tick_params(labelsize=6); ax.grid(color="#e1e0d9", lw=.5); ax.set_title(title, fontsize=7.5, color=INK2)
    if box:
        ax.set_xlabel(box, fontsize=7)


def draw_grid(f, head, rows, cols, size=2.9):
    plt, _ = _plt(); fig, axs = plt.subplots(len(rows), cols, figsize=(size * cols, (size + .55) * len(rows) + .7), squeeze=False)
    for r, row in enumerate(rows):
        for c in range(cols):
            draw_path(axs[r, c], *row[c]) if c < len(row) else axs[r, c].axis("off")
    fig.suptitle(head, fontsize=10); fig.tight_layout(rect=(0, 0, 1, 1 - .5 / ((size + .55) * len(rows) + .7))); fig.savefig(f, dpi=65); plt.close(fig)


def draw_checks(f, X):
    """X: (row name, [181 (value, low, high), 124 ...])."""
    plt, _ = _plt(); fig, ax = plt.subplots(figsize=(9, .42 * len(X) + 1.5)); y = np.arange(len(X))[::-1]
    for k, (c, n) in enumerate(((BLUE, A), (ORANGE, B))):
        v = 100 * np.array([r[1][k] for r in X]); ax.hlines(y + .12 - .24 * k, v[:, 1], v[:, 2], color=c, lw=1.6); ax.plot(v[:, 0], y + .12 - .24 * k, "o", color=c, ms=5, label=f"the {n}")
    ax.axvline(50, color=INK, lw=.8); ax.set_yticks(y, [r[0] for r in X], fontsize=8); ax.grid(axis="x", color="#e1e0d9", lw=.6); ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.04)); fig.suptitle("How often is a path with the same label closer than one with a different label? (50% = chance)", fontsize=9); fig.tight_layout(); fig.savefig(f, dpi=85); plt.close(fig)


# ---------------------------------------------------------------- run
def run(cfg, workers, reuse=None):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); od = out_dir(cfg, "reports", "path", "choose"); s4, tu = od.parent / "step4", od.parent / "turning"; checks = []; numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
    def same(name, ok):
        checks.append(name); assert ok, f"not reproduced: {name}"
    # ---- segments, as in the earlier steps
    D = S3.Data(cfg); G0 = D.cuts[M, L]; q = G0.play.to_numpy(); u = data.game_units(cfg).set_index("unit_id").reindex(D.ids); g, Xg = S6.table(D.F, D.off, q, G0.i0.to_numpy(), G0.i1.to_numpy(), D.h); g = g.assign(id=D.ids[q], g=D.g[q])
    v = json.loads((od.parent / "step2" / "settings.json").read_text())[f"{M}, {L}"]; reps = data.drill_reps(cfg); reps["drill"] = reps.drill_name.replace(S6.MERGE); dt = data.drill_trajectories(reps, cfg); assert_dev(dt); dt = {x["id"]: dict(x, k=np.arange(len(x["x"]))) for x in dt}; gt = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); assert_dev(gt); gt = {x["id"]: x for x in gt}
    p0 = np.searchsorted(q, np.arange(len(D.ids) + 1)); y0, y1 = g.i0.to_numpy() * D.h[q], g.i1.to_numpy() * D.h[q]
    with Pool(workers) as pool:
        cut = pool.map(S6.w_cut, [(dt[i], v) for i in reps.rep_id], chunksize=50); tm = np.concatenate(pool.map(PL.w_times, [(gt[i], y0[p0[k]:p0[k + 1]], y1[p0[k]:p0[k + 1]]) for k, i in enumerate(D.ids)], chunksize=100))
    n = np.array([len(c[2]) - 1 for c in cut]); play = np.repeat(np.arange(len(cut)), n); hc = np.array([c[1] for c in cut]); Fc, offc = np.concatenate([c[0] for c in cut]), np.r_[0, np.cumsum([len(c[0]) for c in cut])]; c, Xc = S6.table(Fc, offc, play, np.concatenate([c[2][:-1] for c in cut]), np.concatenate([c[2][1:] for c in cut]), hc); c = c.assign(id=reps.rep_id.to_numpy()[play], g=reps.pos_group.to_numpy()[play])
    fin = np.flatnonzero(~g["last"] & (g.g != "LB")); gg = g.g.to_numpy()[fin].astype(str); nfl_g = u.nfl_id.to_numpy().astype(int); mk = nfl_g[q[fin]]; say("segments")
    # ---- catch flags: saved and counted, used for nothing else
    ev = od / "catch_events.parquet"
    if not ev.exists():
        catches(cfg, u.reset_index()).reset_index().to_parquet(ev, index=False)
    ev = pd.read_parquet(ev).set_index("unit_id").reindex(D.ids); ck, pk = ev.catch_k.to_numpy(float), ev.picked_k.to_numpy(float); ck = np.where(np.isfinite(pk), np.nan, ck); a_, b_, k_ = tm[:, 0], tm[:, 1], ck[q]; flag = np.select([~np.isfinite(k_), b_ <= k_ + 1e-9, a_ >= k_ - 1e-9], ["", FLAGS[0], FLAGS[2]], FLAGS[1]); nolb = (g.g != "LB").to_numpy()
    pd.DataFrame({"id": g.id, "segment": g.groupby("play").cumcount() + 1, "g": g.g, "yd": g.yd, "last": g["last"], "start_frame": a_, "end_frame": b_, "catch_frame": k_, "flag": np.where(flag == "", None, flag), "interception": np.isfinite(pk[q])})[nolb].to_parquet(od / "segment_catch.parquet", index=False); has = np.isfinite(ck); CT = pd.DataFrame([{"position": p, "paths": int(m.sum()), "with a catch": int((m & has).sum()), "with an interception": int((m & np.isfinite(pk)).sum()), "neither": int((m & ~has & ~np.isfinite(pk)).sum()), **{f"segments {f}": int(((flag == f) & m[q]).sum()) for f in FLAGS}, "segments on interceptions": int((np.isfinite(pk[q]) & m[q]).sum())} for p, m in [(p, D.g == p) for p in POS] + [("all", D.g != "LB")]]); say("catch flags")
    # ---- types made without each group
    pl_, i_ = np.unique(mk, return_index=True); grp = C.player_groups(gg[i_], np.random.default_rng([20261222, 10])); of = dict(zip(pl_, grp)); vers, ver = C.versions(); keep = od / "types_without_players.npz"; saved = {A: np.load(s4 / "average_shapes.npz")[f"{M}|{L}|4%"], B: np.load(tu / "average_shapes.npz")["version_3_at_1s_detail"]}
    if not keep.exists():
        with Pool(workers, initializer=_init, initargs=({"make": (Xg[fin], gg, np.array([of[x] for x in mk]))},)) as pool:
            o = pool.map(w_version, vers, chunksize=1)
        np.savez_compressed(keep, need=np.array([x[2] for x in o]), players=pl_, group=grp, **{f"{s}|{i}": x[k] for i, x in enumerate(o) for k, s in enumerate((A, B))}); say("56 versions of both sets made")
    z = np.load(keep); assert (z["players"] == pl_).all() and (z["group"] == grp).all(); TY = {s: [z[f"{s}|{i}"] for i in range(len(vers))] for s in (A, B)}; same("the saved 181 and 124 types, made again", all(TY[s][0].shape == saved[s].shape and np.allclose(TY[s][0], saved[s]) for s in (A, B)))
    with Pool(workers, initializer=_init, initargs=({"X": (Xg, Xc)},)) as pool:
        o = pool.map(w_sort, [(s, x) for s in (A, B) for x in TY[s]], chunksize=2)
    nv = len(vers); LG, LC = (np.array([[o[k * nv + i][h] for i in range(nv)] for k in range(2)]).astype(np.int64) for h in (0, 1)); K = max(len(x) for s in (A, B) for x in TY[s]); dist = np.zeros((2, nv, K, K))
    for k, s in enumerate((A, B)):
        for i, x in enumerate(TY[s]):
            d = S5.gaps(x, x, True); np.fill_diagonal(d, 0); dist[k, i, :len(x), :len(x)] = (d + d.T) / 2
    t1 = pd.read_parquet(tu / "game_segments.parquet"); t2 = pd.read_parquet(od.parent / "overlap" / "game_segments.parquet"); c1 = pd.read_parquet(tu / "combine_segments.parquet"); fk = np.flatnonzero(~c["last"] & (c.g != "LB")); same("every game segment's type in the 181 and the 124", (LG[0, 0][fin] + 1 == t1.t1).all() and (LG[0, 0][fin] + 1 == t2["type 181"]).all() and (LG[1, 0][fin] + 1 == t2["type 124"]).all()); same("every combine segment's type in the 181", (LC[0, 0][fk] + 1 == c1.t1).all())
    VT = pd.DataFrame([{"left out": " and ".join(str(x + 1) for x in w) or "none (saved)", "groups left out": len(w), "types holding 90%, 181 method": int(z["need"][i]), **{f"types, {s} method": len(TY[s][i]) for s in (A, B)}, **{f"match with the saved {s}": U.alike(LG[k, 0][fin], LG[k, i][fin], gg)[0] for k, s in enumerate((A, B))}} for i, w in enumerate(vers)]); VT.to_csv(od / "versions.csv", index=False); say("sorted with every version")
    # ---- step 1
    N1 = []
    for dom, t in (("games", g), ("combine", c)):
        e = t.groupby("play").agg(g=("g", "first"), n=("last", "size"))
        for p in (*POS, "all"):
            m = (e.g != "LB") if p == "all" else e.g == p; x = e.n[m]; f = lambda y: f"{int(y.sum()):,} ({100 * y.mean():.0f}%)"; N1.append({"": dom, "position": p, "paths": int(m.sum()), "one segment": f(x == 1), "two": f(x == 2), "three or more": f(x >= 3), "no finished segment": f(x == 1), "one finished": f(x == 2), "two finished": f(x == 3), "three or more finished": f(x >= 4)})
    # ---- one block per position with labels
    rt = D.route; nrep = reps[reps.pos_group != "LB"].drill.value_counts(); reps["segs"] = n; npos = reps.groupby(["pos_group", "drill"]).agg(n=("segs", "size"), two=("segs", lambda x: (x > 1).sum())); BL = {}
    for dom, ps in (("games", ("WR", "TE")), ("combine", POS)):
        for p in ps:
            if dom == "games":
                ix = np.flatnonzero((D.g == p) & pd.notna(rt)); lb = rt[ix].astype(str); nfl = nfl_g[ix]; pal, t, X, lab, F, off, ids = D.game[ix], g, Xg, LG, D.F, D.off, D.ids[ix]
            else:
                good = [d for d in reps.drill[reps.pos_group == p].unique() if nrep[d] >= S6.MIN_REPS and npos.n[p, d] >= S6.MIN_POS and npos.two[p, d] >= S6.MIN_POS]; ix = np.flatnonzero((reps.pos_group == p) & reps.drill.isin(good)); lb = reps.drill.to_numpy()[ix].astype(str); nfl = reps.nfl_id.to_numpy()[ix].astype(int); pal, t, X, lab, F, off, ids = ix, c, Xc, LC, Fc, offc, reps.rep_id.to_numpy()[ix]
            m = np.flatnonzero(np.isin(t.play.to_numpy(), ix)); cn = np.bincount(np.searchsorted(ix, t.play.to_numpy()[m]), minlength=len(ix)); names, l_ = np.unique(lb, return_inverse=True); pu, pp = np.unique(nfl, return_inverse=True); rng = np.random.default_rng([20261222, 7, POS.index(p), dom == "combine"]); cnt = np.ones((len(pu), DRAWS + 1)); cnt[:, 1:] = np.array([np.bincount(rng.integers(len(pu), size=len(pu)), minlength=len(pu)) for _ in range(DRAWS)]).T
            BL[dom, p] = {"off": np.r_[0, np.cumsum(cn)], "Z": R.cx(X[m]), "yd": t.yd.to_numpy()[m], "lab": lab[:, :, m], "grp": np.array([of.get(x, C.GROUPS) for x in nfl]), "label": l_.ravel(), "names": names, "pl": pp.ravel(), "play": pal, "cnt": cnt, "repeat": REPEAT if dom == "combine" else None, "ids": ids, "ix": ix, "seg": m, "nfl": nfl}
    say("ready"); old = pickle.loads(Path(reuse).read_bytes()) if reuse and Path(reuse).exists() else None
    if old is None:
        old = {}
        for (dom, p), d in BL.items():
            r = score(d, ver, d["lab"], dist, lambda s: say(f"{dom} {p}: {s}")); near = {}
            for s in (A, B):
                near[s] = closest(r[3][s], np.random.default_rng([20261222, 11, POS.index(p)]))
            rng = np.random.default_rng([20261222, 9, POS.index(p), dom == "combine"]); sp = np.repeat(np.arange(len(d["ix"])), np.diff(d["off"])); i, j = rng.integers(len(sp), size=(2, 2 * N_RANDOM)); w = d["pl"][sp[i]] != d["pl"][sp[j]]; i, j = i[w][:N_RANDOM], j[w][:N_RANDOM]; ve = ver[d["grp"][sp[i]], d["grp"][sp[j]]]; rnd = {(s, w_): float(dist[k, e_, d["lab"][k, e_, i], d["lab"][k, e_, j]].mean()) for k, s in enumerate((A, B)) for w_, e_ in (("unseen", ve), ("saved", np.zeros(len(i), int)))}
            old[dom, p] = {"res": r[0], "info": r[1], "rep": r[2], "two": r[3]["two"], "near": near, "near_d": {s: np.take_along_axis(r[3][s], near[s], 1) for s in (A, B)}, "random": rnd, "per": r[4], "versions": by_version(d, dist)}; del r; say(f"{dom} {p}: every version")
        if reuse:
            Path(reuse).write_bytes(pickle.dumps(old))
    # ---- matches
    if not (od / "matches.parquet").exists():
        out = []
        for (dom, p), d in BL.items():
            n_ = np.diff(d["off"]); tw = np.flatnonzero(n_ >= 2); I, J = np.triu_indices(len(tw), 1); I, J = tw[I], tw[J]; w = (d["pl"][I] != d["pl"][J]) & (d["play"][I] != d["play"][J]); I, J = I[w], J[w]; sm = d["label"][I] == d["label"][J]
            if dom == "games":
                rng = np.random.default_rng(3); o_ = np.flatnonzero(~sm); w = np.sort(np.r_[np.flatnonzero(sm), rng.choice(o_, min(sm.sum(), len(o_)), replace=False)]); I, J, sm = I[w], J[w], sm[w]
            a, f = C.match_rows(I, J, d["off"], d["Z"], d["yd"], d["grp"], ver, d["lab"], dist); fr = np.where(a[:, 1] == 0, I[a[:, 0]], J[a[:, 0]]); to = np.where(a[:, 1] == 0, J[a[:, 0]], I[a[:, 0]])
            out.append(pd.DataFrame({"kind": dom, "g": p, "path": d["ids"][fr].astype(np.int32), "segment": (a[:, 2] + 1).astype(np.int8), "of": n_[fr].astype(np.int8), "other path": d["ids"][to].astype(np.int32), "matched segment": (a[:, 3] + 1).astype(np.int8), "of ": n_[to].astype(np.int8), "same label": sm[a[:, 0]], "shape gap": f[:, 0], "length difference, yd": f[:, 1], "same type 181": f[:, 2] > 0, "distance 181": f[:, 3], "same type 124": f[:, 4] > 0, "distance 124": f[:, 5]}).astype({"kind": "category", "g": "category"}))
        out = pd.concat(out, ignore_index=True).astype({"kind": "category", "g": "category"}); out.to_parquet(od / "matches.parquet", index=False, compression="zstd"); say(f"{len(out):,} matches saved"); del out
    MT = pd.read_parquet(od / "matches.parquet"); MT["place"] = MT.segment == MT["matched segment"]; MT["end"] = (MT.segment == MT["of"]) & (MT["matched segment"] == MT["of "]); PLC = MT.groupby(["kind", "same label"], observed=True).agg(**{"matches": ("place", "size"), "same place from the start %": ("place", "mean"), "both last %": ("end", "mean"), "shape gap %": ("shape gap", "mean"), "length difference, yd": ("length difference, yd", "mean"), "same type 181 %": ("same type 181", "mean"), "same type 124 %": ("same type 124", "mean")}).reset_index(); PLC[[x for x in PLC if x.endswith("%")]] *= 100; PLC["same label"] = np.where(PLC["same label"], "same", "different"); del MT; say("matches")
    # ---- tables
    ci = lambda x, f="+.1f", k=100: S6.ci(k * np.asarray(x), f); val = lambda x, k=100: k * x[0]; RES = {k: v["res"] for k, v in old.items()}; sides = {"games": ("WR", "TE"), "combine": tuple(POS)}
    def get(dom, p, block, m, ch):
        """Draws of a check for one position, or for 'all' = the positions that have it, equal. -> draws, positions in it."""
        if p != "all":
            r = RES[dom, p].get((block, m)); return (None, ()) if r is None or not np.isfinite(r[ch][0]) else (r[ch], (p,))
        x = [(get(dom, q_, block, m, ch)[0], q_) for q_ in sides[dom]]; x = [(a, b) for a, b in x if a is not None]; return (np.nanmean([a for a, _ in x], 0), tuple(b for _, b in x)) if x else (None, ())
    def cmp(block, ch, ms, doms=("games", "combine"), sv=None, only_all=False):
        out = []
        for dom in doms:
            for m in ms:
                for p in (("all",) if only_all else ("all", *sides[dom])):
                    (a, pa), (b, _) = get(dom, p, block, f"{A} {m}", ch), get(dom, p, block, f"{B} {m}", ch)
                    if a is None:
                        continue
                    r = {"": dom, "score": NAME[m], "position": ("all: " + ", ".join(pa)) if p == "all" else p, A: val(a), B: val(b), f"{B} minus {A} (95%)": ci(b - a)}
                    if ch == "check 2":
                        r["chance"] = val(get(dom, p, block, f"{A} {m}", "chance")[0])
                    if sv:
                        r |= {f"saved {A}": val(get(dom, p, sv, f"{A} {m}", ch)[0]), f"saved {B}": val(get(dom, p, sv, f"{B} {m}", ch)[0])}
                    x = [RES[dom, w][block, f"{A} {m}"] for w in pa]; k_ = "1" if ch == "check 1" else "2"; out.append(r | {"paths": sum(y[f"paths {k_}"] for y in x), "players": sum(y[f"players {k_}"] for y in x)})
        return pd.DataFrame(out)
    def scale(block, ch, ms=("shape", "length")):
        out = []
        for dom in sides:
            for m, nm in (("shape", "shape gap, no types"), ("length", "number and lengths only"), *[(f"{s} {w}", f"{NAME[w]}, {s}") for w in ("first type", "first distance") for s in (A, B)]):
                r = {"": dom, "score": nm}; q_ = [(p, get(dom, p, block, m, ch)[0]) for p in ("all", *sides[dom])]
                if q_[0][1] is not None:
                    out.append(r | {p: "-" if x is None else (ci(x, ".1f") if p == "all" else f"{val(x):.1f}") for p, x in q_})
        return pd.DataFrame(out)
    def order(how, ch, ms=("type", "distance"), sub_=()):
        out = []
        for dom in sides:
            for m, nm in [(w, NAME[w]) for w in ms]:
                for p in ("all", *sides[dom]):
                    x = {(s, r): get(dom, p, ("order", how, r, *sub_), f"{s} {m}", ch) for s in (A, B) for r in ("real", "shuffled")}
                    if x[A, "real"][0] is None:
                        continue
                    ga, gb = (x[s, "real"][0] - x[s, "shuffled"][0] for s in (A, B)); pa = x[A, "real"][1]; y = [RES[dom, w][("order", how, "real", *sub_), f"{A} {m}"] for w in pa]; k_ = "1" if ch == "check 1" else "2"
                    out.append({"": dom, "score": nm, "position": ("all: " + ", ".join(pa)) if p == "all" else p, **{f"{s}: real / shuffled": f"{val(x[s, 'real'][0]):.1f} / {val(x[s, 'shuffled'][0]):.1f}" for s in (A, B)}, f"{A}: real minus shuffled": ci(ga), f"{B}: real minus shuffled": ci(gb), f"{B} minus {A}": ci(gb - ga), "paths": sum(w[f"paths {k_}"] for w in y), "players": sum(w[f"players {k_}"] for w in y)})
        return pd.DataFrame(out)
    def order_scale(how, ch):
        out = []
        for dom in sides:
            for m, nm in (("shape", "shape gap, no types"), ("length", "lengths only")):
                a, b = (get(dom, "all", ("order", how, r), m, ch)[0] for r in ("real", "shuffled"))
                if a is not None:
                    out.append({"": dom, "score": nm, "real": val(a), "shuffled": val(b), "real minus shuffled (95%)": ci(a - b)})
        return pd.DataFrame(out)
    DS = []
    for (dom, p), o in old.items():
        for s in (A, B):
            r = {"": dom, "position": p, "set": s}
            for w, h in (("unseen", ""), ("saved", " (saved)")):
                a, b = o["info"]["mean"][f"{s} distance", w]; k_ = o["random"][s, w]; r |= {f"same label{h}": f"{100 * a:.2f} ({100 * a / k_:.0f}%)", f"different label{h}": f"{100 * b:.2f} ({100 * b / k_:.0f}%)", f"random pairs{h}": f"{100 * k_:.2f}"}
            DS.append(r | {"same type, same label %": 100 * (1 - o["info"]["mean"][f"{s} type", "unseen"][0]), "same type, different label %": 100 * (1 - o["info"]["mean"][f"{s} type", "unseen"][1])})
    LB_ = []
    for (dom, p), d in BL.items():
        n_ = np.diff(d["off"]); x = old[dom, p]["res"][("all",), f"{A} type"]; LB_.append({"": dom, "position": p, "labels": len(d["names"]), "paths": len(n_), "players": len(np.unique(d["pl"])), "one segment": int((n_ == 1).sum()), "two": int((n_ == 2).sum()), "three or more": int((n_ >= 3).sum()), "pairs, same label": old[dom, p]["info"]["pairs same"], "pairs, different label": old[dom, p]["info"]["pairs different"], "paths in check 1": x["paths 1"], "paths in check 2": x["paths 2"]})
    small = []
    for (dom, p), d in BL.items():
        n_ = np.diff(d["off"])
        for nm, m in (("one segment", n_ == 1), ("two", n_ == 2), ("three", n_ == 3), ("four or more", n_ > 3)):
            if m.sum() < FEW_PATHS or len(np.unique(d["pl"][m])) < FEW_PLAYERS:
                small.append(f"{dom} {p}, {nm} ({int(m.sum())} paths, {len(np.unique(d['pl'][m]))} players)")
    PT = []                                                 # by route or drill, and one row per path
    for (dom, p), o in old.items():
        d = BL[dom, p]; tw = o["two"]; f = pd.DataFrame({"kind": dom, "g": p, "id": d["ids"][tw], "label": d["names"][d["label"][tw]], "segments": np.diff(d["off"])[tw], **{f"{m}, {ch}": 100 * o["per"][m][k] for m in MAIN for k, ch in enumerate(("check 1", "check 2"))}, "chance, check 2": 100 * o["per"][f"{A} type"][2]}); PT.append(f)
    PT = pd.concat(PT, ignore_index=True); PT.to_csv(od / "paths.csv", index=False); by = PT.groupby(["kind", "g", "label"]).agg(paths=("id", "size"), **{f"{s}, {w}": (f"{s} {m}, check 1", "mean") for m, w in (("type", "same type"), ("distance", "distance")) for s in (A, B)}, **{"shape, no types": ("shape, check 1", "mean")}).reset_index().rename(columns={"kind": "", "g": "position"})
    # repeats
    RP = []; tot = {}
    def reprow(head, items):
        r = dict(head)
        for m in (f"{A} type", f"{B} type", f"{A} distance", f"{B} distance", "shape", "number"):
            s_ = sum(x[m][0] for x in items); a, b = s_[0] / s_[1], np.divide(s_[2], s_[3], out=np.full(s_.shape[1], np.nan), where=s_[3] > 0)
            r[m] = (1 - a, 1 - b) if m.endswith("type") or m == "number" else (a, b)
        r["votes"], r["pairs"] = (sum(x["shape"][k] for x in items) for k in (1, 2)); return r
    alld = [(p, nm, x) for p in POS for nm, x in old["combine", p]["rep"].items()]
    REPS = [reprow({"": "combine, all 10 drills"}, [x for _, _, x in alld]), reprow({"": "combine, without SHORT_ZONE_BREAKS"}, [x for _, nm, x in alld if nm != "SHORT_ZONE_BREAKS"]), *[reprow({"": f"games, {p} routes"}, list(old["games", p]["rep"].values())) for p in ("WR", "TE")]] + [reprow({"": nm}, [x for _, k_, x in alld if k_ == nm]) for nm in REPEAT if any(k_ == nm for _, k_, _ in alld)]
    pc = lambda x, k=100: f"{k * x[0][0]:.1f} / {k * x[1][0]:.1f}"; RT = pd.DataFrame([{"": r[""], "votes (player and drill or route)": r["votes"], "pairs": r["pairs"], f"same type %, {A}": pc(r[f"{A} type"]), f"same type %, {B}": pc(r[f"{B} type"]), f"distance %, {A}": pc(r[f"{A} distance"]), f"distance %, {B}": pc(r[f"{B} distance"]), "shape gap %, no types": pc(r["shape"]), "same number of segments %": pc(r["number"])} for r in REPS]); gain = lambda r, m, s=1: s * (r[m][0] - r[m][1])
    RD = pd.DataFrame([{"": r[""], **{f"same type, more for repeats, {s}": ci(gain(r, f"{s} type")) for s in (A, B)}, f"{B} minus {A}": ci(gain(r, f"{B} type") - gain(r, f"{A} type")), **{f"distance, less for repeats, {s}": ci(-gain(r, f"{s} distance"), "+.2f") for s in (A, B)}, f"{B} minus {A} ": ci(gain(r, f"{A} distance") - gain(r, f"{B} distance"), "+.2f")} for r in REPS[:4]])
    BV = []; one_ = {(dom, p): o["versions"] for (dom, p), o in old.items()}
    for dom in sides:
        for h, ch in enumerate(("check 1", "check 2")):
            for m, nm in enumerate(("type", "distance")):
                for p in ("all", *sides[dom]):
                    x = np.mean([one_[dom, w][:, m, :, h] for w in (sides[dom] if p == "all" else (p,))], 0); r = lambda y, f=".1f": f"{y.mean():{f}} ({y.min():{f}} to {y.max():{f}})"; e = x[1:, 1] - x[1:, 0]; BV.append({"": dom, "check": ch, "score": NAME[nm], "position": p, A: r(x[1:, 0]), B: r(x[1:, 1]), f"{B} minus {A}": r(e, "+.1f"), f"versions where the {B} is higher": f"{int((e > 0).sum())} of {len(e)}", f"saved: {B} minus {A}": f"{x[0, 1] - x[0, 0]:+.1f}"})
    BV = pd.DataFrame(BV); BV.to_csv(od / "by_version.csv", index=False)
    # the one table
    ONE_ = []
    def row(what, dom, a, b, sa=None, sb=None, f=".1f"):
        ONE_.append({"": what, "where": dom, A: "-" if a is None else f"{100 * a[0]:{f}}", B: "-" if b is None else f"{100 * b[0]:{f}}", f"{B} minus {A} (95%)": "-" if a is None else ci(b - a, "+" + f), f"saved {A}": "-" if sa is None else f"{100 * sa[0]:{f}}", f"saved {B}": "-" if sb is None else f"{100 * sb[0]:{f}}"})
    for ch, nm in (("check 1", "same label is closer, % (chance 50)"), ("check 2", "10 closest with the same label, %")):
        for m in ("type", "distance"):
            for dom in sides:
                x = [get(dom, "all", b_, f"{s} {m}", ch)[0] for b_ in (("all",), ("all, saved",)) for s in (A, B)]; cw = f" (chance {val(get(dom, 'all', ('all',), f'{A} {m}', 'chance')[0]):.0f})" if ch == "check 2" else ""; row(f"{nm}{cw}: {NAME[m]}", dom, *x)
    for m in ("type", "distance"):
        for dom in sides:
            row(f"same number of segments, same label is closer, %: {NAME[m]}", dom, *[get(dom, "all", b_, f"{s} {m}", "check 1")[0] for b_ in (("same number",), ("same number, saved",)) for s in (A, B)])
    for how, nm in ((1, "all shuffled"), (2, "last kept in place")):
        for m in ("type", "distance"):
            for dom in sides:
                x = [get(dom, "all", ("order", how, r), f"{s} {m}", "check 1")[0] for s in (A, B) for r in ("real", "shuffled")]
                if x[0] is not None:
                    row(f"what the real order adds to that, points, {nm}: {NAME[m]}", dom, x[0] - x[1], x[2] - x[3])
    for r in REPS[:4]:
        row("repeats: same type more often than with other players, points", r[""], gain(r, f"{A} type"), gain(r, f"{B} type"))
    ONE_ = pd.DataFrame(ONE_); ONE_.to_csv(od / "side_by_side.csv", index=False)
    # ---- drawings
    iv = lambda x: (x[0], np.nanquantile(x[1:], .025), np.nanquantile(x[1:], .975)); X = [(f"{dom}, {p if p != 'all' else 'all positions'}: {NAME[m]}", [iv(get(dom, p, ("all",), f"{s} {m}", "check 1")[0]) for s in (A, B)]) for m in ("type", "distance") for dom in sides for p in ("all", *sides[dom])]; draw_checks(od / "same_label_closer.png", X)
    def one(dom, p, i, title, types=None):
        d = BL[dom, p]; sg = d["seg"][d["off"][i]:d["off"][i + 1]]; t, F, off = (g, D.F, D.off) if dom == "games" else (c, Fc, offc); j = d["ix"][i]; return F[off[j]:off[j + 1]], [(int(t.i0.iat[k]), int(t.i1.iat[k]), bool(t["last"].iat[k])) for k in sg], title, types
    rng = np.random.default_rng(5); rows = []
    for dom, p in (("games", "WR"), ("games", "TE"), ("combine", str(rng.choice(["DB", "WR", "TE"]))), ("combine", str(rng.choice(["DL", "EDGE", "OL"])))):
        o, d = old[dom, p], BL[dom, p]; i = int(rng.choice(np.flatnonzero(np.isfinite(o["per"][f"{A} type"][1])))); lb = lambda k: d["names"][d["label"][o["two"][k]]]; rows.append([one(dom, p, o["two"][i], f"PATH: {p}, {lb(i)}")] + [one(dom, p, o["two"][k], f"{s}, closest {r + 1}: {lb(k)}", f"distance {100 * o['near_d'][s][i, r]:.2f}%") for s in (A, B) for r, k in enumerate(o["near"][s][i])])
    draw_grid(od / "closest_paths.png", "4 random paths and their 3 closest paths under each set (distance between types, types the players did not help make). Only the shape of matched segments counts, not their order or length. Gray = last segment. Yards", rows, 7)
    rows = []; pr = {"games": [], "combine": []}
    for (dom, p), d in BL.items():
        n_ = np.diff(d["off"]); nm = d["names"][d["label"]]; fr = pd.DataFrame({"i": np.arange(len(n_)), "pl": d["pl"], "nm": nm})[(n_ >= 2) & (np.isin(nm, REPEAT) if dom == "combine" else True)]; pr[dom] += [(p, x.i.to_numpy()) for _, x in fr.groupby(["pl", "nm"]) if len(x) > 1]
    for dom in ("combine", "games"):
        for k in rng.choice(len(pr[dom]), 3, replace=False):
            p, i = pr[dom][k]; d = BL[dom, p]; i = rng.choice(i, 2, replace=False); w = lambda x: "\n".join(f"the {s}: " + ", ".join(str(y + 1) for y in d["lab"][h, 0, d["off"][x]:d["off"][x + 1]]) for h, s in enumerate((A, B))); rows.append([one(dom, p, x, f"{p}, {d['names'][d['label'][x]][:34]}, {'rep' if dom == 'combine' else 'play'} {d['ids'][x]}", w(x)) for x in i])
    draw_grid(od / "repeats.png", "6 random repeats by the same player (left and right). Types of segments 1, 2, ...\nfrom the saved sets. Gray = last segment. Yards", [a + b for a, b in zip(rows[:3], rows[3:])], 4, 3.3); say("drawings")
    # ---- report
    t_ = md; v1, v2 = VT[VT["groups left out"] == 1], VT[VT["groups left out"] == 2]; sp = lambda x, f: f"{x.mean():{f}} ({x.min():{f}} to {x.max():{f}})"; VS = pd.DataFrame([{"versions": n_, "types holding 90%, 181 method": sp(x["types holding 90%, 181 method"], ".1f"), **{f"types, {s} method": sp(x[f"types, {s} method"], ".1f") for s in (A, B)}, **{f"match with the saved {s}": sp(x[f"match with the saved {s}"], ".2f") for s in (A, B)}} for n_, x in (("10 with one group left out", v1), ("45 with two left out", v2))])
    lean = "**The type distances lean toward the 124,** because it was made to keep best-rotation gaps small, and these distances are best-rotation gaps."
    out = ["# The 181 or the 124 types: tests on whole paths", "", "<!-- SUMMARY -->", "", "## The two sets side by side", "", "Main columns: types the players did not help make. Saved columns: the saved sets, **which have seen the players**. Overall numbers count positions equally: WR and TE for games (routes), all six for the combine (drills) unless a table below lists fewer. " + lean, "", t_(ONE_), "",
           "## Step 1. How much order is there?", "", "Whole paths. The last segment is unfinished, so a path with two segments has one finished one.", "", t_(pd.DataFrame(N1)), "", f"Paths with a label that is used in the tests. Only WR and TE have routes, so **no other position can be tested in games.** Drills need {S6.MIN_REPS} reps, {S6.MIN_POS} at that position, and {S6.MIN_POS} of those with two or more segments. Pairs are of paths with two or more segments.", "", t_(pd.DataFrame(LB_)), "", f"**Too small to read** (under {FEW_PATHS} paths or {FEW_PLAYERS} players): " + ("; ".join(small) or "none") + ".", "", "### Catches", "", "Only saved and counted, used for nothing. Every player on the play is flagged. Interception plays are not flagged.", "", t_(CT), "",
           "## Step 2. Do paths with the same route or drill look more alike?", "", "Each segment is matched with the most similar one in the other path, by shape and without types, in both directions. The matches are the same for both sets.", "", "### Check 1: how often is a path with the same label closer than one with a different label?", "", "50% = chance. " + lean, "", t_(cmp(("all",), "check 1", ("type", "distance"), sv=("all, saved",))), "", "![check 1](same_label_closer.png)", "", "### Check 2: how many of the 10 closest paths have the same label?", "", "In %. Only paths with at least 50 candidates, 5 of them with the same label. " + lean, "", t_(cmp(("all",), "check 2", ("type", "distance"), sv=("all, saved",))), "",
           "### For scale: the same checks without types, or with the first segment only", "", "Check 1:", "", t_(scale(("all",), "check 1")), "", "Check 2:", "", t_(scale(("all",), "check 2")), "", "### Only pairs with the same number of segments", "", "Check 1:", "", t_(cmp(("same number",), "check 1", ("type", "distance"), sv=("same number, saved",))), "", "Check 2:", "", t_(cmp(("same number",), "check 2", ("type", "distance"), sv=("same number, saved",))), "", "For scale, check 1:", "", t_(scale(("same number",), "check 1")), ""]
    for v_ in ("2", "3", "4 or more"):
        out += [f"Check 1, paths with {v_} segments:", "", t_(cmp(("same number", v_), "check 1", ("type", "distance"), only_all=True)), ""]
    out += ["### Paths with one segment, compared among themselves", "", t_(cmp(("one segment",), "check 1", ("type", "distance"))), "", "The combine TE row is too small to read, and it counts in the overall row.", "", "Without types:", "", t_(scale(("one segment",), "check 1")), "", "### The scores themselves", "", "Average distance between matched types, in % of length. In brackets: as a share of that set's distance between random pairs of segments. " + lean, "", t_(pd.DataFrame(DS)), "", "### Check 1 by route and drill", "", "Average over paths, no ranges. Small groups jump around.", "", t_(by), "", "### Where do the matches sit?", "", "From matches.parquet (combine: all pairs; games: all same-route pairs and as many random others).", "", t_(PLC), "",
            "## Step 3. Does order matter?", "", f"Paths with the same number of segments, first with first and so on. Shuffled = {SHUF} other orders, never the real one, the same for both sets. Above 0 = the real order separates labels better. " + lean, ""]
    for how, nm in ((1, "All segments shuffled (two or more segments)"), (2, "Only the finished ones shuffled, the last kept in place (three or more segments)")):
        out += [f"### {nm}", "", "Check 1:", "", t_(order(how, "check 1")), "", "Check 2:", "", t_(order(how, "check 2")), "", "Without types, check 1:", "", t_(order_scale(how, "check 1")), "", *sum([[f"Check 1, paths with {v_} segments:", "", t_(order(how, "check 1", sub_=(v_,)).pipe(lambda x: x[x.position.str.startswith("all")])), ""] for v_ in (("2", "3", "4 or more") if how == 1 else ("3", "4 or more"))], [])]
    out += ["## Step 4. Side check: the same player repeating something", "", "Same player / other players on the same drill or route at the same position. Every player has one vote per drill or route. " + lean, "", t_(RT), "", "Repeats against other players, in points (same type) and % of length (distance). Above 0 = repeats are more alike:", "", t_(RD), "", "## The types made without players", "", "Average (lowest to highest). Match: 1 = the same as the saved set. Every version: versions.csv.", "", t_(VS), "", "### Does the difference depend on which remade version is used?", "", "**Added after seeing the results.** The 95% ranges keep the types fixed. Here every pair is scored with one and the same version, for each of the 55 versions in turn: average (lowest to highest). Most players here helped make the types, and the versions share most of their players, so this shows only how much remaking the types moves the result. Positions apart: by_version.csv.", "", t_(BV[BV.position == "all"].drop(columns="position")), "",
            "## How to read the numbers", "", "- **Best-rotation gap:** two shapes at the same size, one rotated about its start (and flipped if that helps) until it fits best. In % of length.", "- **95% ranges** come from drawing players 300 times, with the types fixed, so they are a little too narrow.", "- **Players** in an overall row are added over positions.", "- Types do not hold the angle between one segment and the next, or its length, so none of the type scores see them.", "", "## Checks that had to pass", "", *(f"- {x}: yes" for x in checks), "", "## Files", "", "- same_label_closer.png, closest_paths.png, repeats.png", "- side_by_side.csv, paths.csv (both checks for every path), matches.parquet, versions.csv, by_version.csv", "- segment_catch.parquet (every segment's catch flag), catch_events.parquet", "- types_without_players.npz (both sets for all 56 versions, and the player groups)", ""]
    (od / "report.md").write_text("\n".join(out)); say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--reuse", help="file with the scores: written if missing, else read"); a = ap.parse_args(); run(load_config(), a.workers, a.reuse)
