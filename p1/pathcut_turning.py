"""Test of the turning rule (CLAUDE.md, LOG.md 2026-12-22): the current rule against the best rotation. Informs a decision; no saved
type is replaced. Everything goes to out/reports/path/turning/.      .venv/bin/python -m p1.pathcut_turning [--workers N]"""
import argparse
import json
import pickle
import time
from pathlib import Path

from . import pathcut_step5 as S5  # first: it limits BLAS threads
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, data, pathcut_rotate as R, pathcut_step3 as S3, pathcut_step4 as S4, pathcut_step6 as S6, pathcut_types as T, typesplit as TS
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import BLUE, INK, INK2, ORANGE, SURF, _plt, group_weights
from .pathcut_step4 import md

M, L, LIMIT, ST, N_PT, POS, REPS = S5.M, S5.L, S5.LIMIT, S5.ST, S5.N_PT, S6.POS, S5.REPS
STARTS, DRAWS, BAG = (101, 102, 103, 104, 105), 50, "FOUR_BAG_AGILITY_DRILL"
KINDS = {"cur": (T.Slicer, T.nearest), "rot": (R.Slicer, R.nearest)}
V = ("1 current", "2 re-sorted", "3 remade", "1 at 3's number", "3 at 1's number", "3 at 1's detail"); ROT = dict(zip(V, (False, True, True, False, True, True)))
PAIRS = (("2 - 1", V[1], V[0]), ("3 - 1", V[2], V[0]), ("3 - 1, both at 3's number", V[2], V[3]), ("3 - 1, both at 1's number", V[4], V[0]), ("3 - 1, same detail", V[5], V[0]))


# ---------------------------------------------------------------- workers
def _init(G):
    global _G
    _G = G


def w_make(a):
    """kind, which segments ('real', 'shuffled'), rows or None, seed, number -> average shapes."""
    kind, which, rows, seed, number = a; X, g = _G[which]; X, g = (X, g) if rows is None else (X[rows], g[rows]); w = group_weights(g); S, near = KINDS[kind]; S = S(X, w, seed=seed)
    if isinstance(number, tuple):                          # (n, first number to try): stop where n types hold 90%
        for m in range(number[1], number[1] + 120):
            C = S.types(LIMIT, m)
            if holding(near(X, C)[0], w, len(C)) >= number[0]:
                return C
        raise ValueError("detail not reached")
    return S.types(LIMIT, number)


def holding(lab, w, n):
    """How many of the largest types hold 90% of the weight."""
    return int(np.searchsorted(np.cumsum(np.sort(np.bincount(lab, w, minlength=n))[::-1]) / np.sum(w), .9) + 1)


def counts(lab, n_types, player, g, reps=None):
    """Types, types holding 90% (positions equal), tiny types (under 10 different players), % of segments in those, one-segment types."""
    w = group_weights(g) if reps is None else np.sum([reps * (g == k) / max((reps * (g == k)).sum(), 1) for k in POS], 0); w = w / w.sum(); q = np.ones(len(g)) if reps is None else reps
    sh = np.bincount(lab, w, minlength=n_types); pl = np.bincount(np.unique(np.c_[lab, player], axis=0)[:, 0], minlength=n_types); tiny = pl < S5.TINY
    return {"types": n_types, "types holding 90%": holding(lab, w, n_types), "tiny types": int(tiny.sum()), "segments in tiny types %": 100 * (q * tiny[lab]).sum() / q.sum()}


def w_resample(d):
    """One draw of players (within position), versions 1 and 3 made from it."""
    X, g = _G["real"]; p = _G["player"]; rng = np.random.default_rng([20261222, d]); n = np.zeros(p.max() + 1)
    for k in POS:
        u = np.unique(p[g == k]); n += np.bincount(rng.choice(u, len(u)), minlength=len(n))
    r = n[p]; m = r > 0; X, g, p, r = X[m], g[m], p[m], r[m]; w = np.sum([r * (g == k) / (r * (g == k)).sum() for k in POS], 0); out = []
    for kind, (S, near) in KINDS.items():
        C = S(X, w).types(LIMIT); out.append(counts(near(X, C)[0], len(C), p, g, r))
    return {k: out[1][k] - out[0][k] for k in out[0]}


# ---------------------------------------------------------------- pieces
def fit_sets(X, nfl, sets, rot, rule=None, closed=None):
    """Average over the half-player types a segment's player had no part in: within the limit and gap, by the version's own gap and by the
    best rotation onto the type it was given."""
    S = np.zeros((4, len(X))); n = np.zeros(len(X)); Y = X if rule is None else R.by_rule(X, rule, closed)
    for C, made in sets:
        ok = ~np.isin(nfl, made); A = C if rule is None else R.by_rule(C, rule, None); lab, _, gap, _ = (R.nearest if rot else T.nearest)(Y[ok], A); own = R.to_own(X[ok], C, lab)[0]; n[ok] += 1; S[:, ok] += np.array([gap <= LIMIT, gap, own <= LIMIT, own])
    assert (n > 0).all(); return dict(zip(("in", "gap", "in_rot", "gap_rot"), S / n))


def alike(a, b, g):
    """How far two sortings put the same segments together: ARI and % of pairs kept together, within position, averaged (step 4)."""
    return np.mean([T.together(a[g == k], b[g == k]) for k in POS if (g == k).sum() > 1], 0)


def same_drill(reps, tab, lab, B, pu, cnt):
    """Step 6's same-drill comparison on finished segments. -> one row per position, drill and measure, with all draws."""
    out = []; nrep = reps[reps.pos_group != "LB"].drill.value_counts()
    for p in POS:
        rg = reps[reps.pos_group == p]; vc = rg.drill.value_counts(); keep = sorted(x for x in vc.index if vc[x] >= S6.MIN_POS and nrep[x] >= S6.MIN_REPS); ix = np.flatnonzero((reps.pos_group == p) & reps.drill.isin(keep)); dn = reps.drill.to_numpy()[ix]; pl = np.searchsorted(pu, reps.nfl_id.to_numpy()[ix]); w = cnt[:, pl].astype(float)
        m = tab.play.isin(ix).to_numpy(); off = np.r_[0, np.cumsum(tab[m].groupby("play").size().reindex(ix, fill_value=0).to_numpy())]
        for ln, ra in (("any length", 0.0), ("within 10% length", S6.SAME10)):
            Q = S6.pair_scores(off, lab[m], tab.yd.to_numpy()[m], B, pl, ra)
            for k, mm in enumerate(S6.METRICS):
                S = Q[..., k]; has = np.isfinite(S).any(1); a, b = [], []
                for x in keep:
                    if (has & (dn == x)).sum() >= S6.MIN_POS:
                        i, o = np.flatnonzero(dn == x), np.flatnonzero(dn != x); a.append(S6.pair_mean(S, i, i, w)[0]); b.append(S6.pair_mean(S, i, o, w)[0])
                out.append({"position": p, "length rule": ln, "measure": mm, "same": np.nanmean(a, 0), "other": np.nanmean(b, 0)})
    return pd.DataFrame(out)


def show(C, yd):
    """Averages rotated for drawings only: end to the right, or the farthest point if the end is within 0.5 yd at the type's middle length."""
    return R.by_rule(C, "current", np.abs(R.cx(C)[:, -1]) * yd < ST.closed_yd)


# ---------------------------------------------------------------- drawings
def draw_changes(a):
    f, head, items = a; plt, _ = _plt(); n = N_PT; rows = int(np.ceil(len(items) / 3)); fig, axs = plt.subplots(rows, 9, figsize=(21, 2.5 * rows + .8), squeeze=False); [ax.axis("off") for ax in axs.ravel()]
    for k, (x, old, xr, new, t1, t2, P, i, j) in enumerate(items):
        r, q = divmod(k, 3)
        for ax, s, c, t in ((axs[r, 3 * q], x, old, t1), (axs[r, 3 * q + 1], xr, new, t2)):
            ax.axis("on"); ax.plot(c[:n], c[n:], color=ORANGE, lw=2.2); ax.plot(s[:n], s[n:], color=BLUE, lw=1.7); ax.plot(0, 0, "o", ms=4, mfc=SURF, mec=INK); ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=7)
        ax = axs[r, 3 * q + 2]; ax.axis("on"); ax.plot(*P.T, color="#8a897f", lw=1.2); ax.plot(*P[i:j + 1].T, color=BLUE, lw=2.6); ax.plot(*P[0], "o", ms=5, mfc=SURF, mec=INK); ax.set_aspect("equal", adjustable="datalim"); ax.tick_params(labelsize=6)
    fig.suptitle(head + "\nBlue = the segment, orange = the type's average. Left: old type, as the current rule places it. Middle: new type, best rotation. Right: the whole path in yards", fontsize=11); fig.tight_layout(rect=(0, 0, 1, 1 - .6 / (2.5 * rows + .8))); fig.savefig(f, dpi=62); plt.close(fig)


def draw_reps(a):
    f, pages = a; plt, _ = _plt()
    for name, reps in pages:
        fig, axs = plt.subplots(2, 3, figsize=(15, 9.5)); [ax.axis("off") for ax in axs.ravel()]
        for ax, (P, segs, t) in zip(axs.ravel(), reps):
            ax.axis("on"); ax.plot(*P[0], "o", ms=7, mfc=SURF, mec=INK, zorder=4)
            for k, (i, j, lab, last) in enumerate(segs):
                ax.plot(*P[i:j + 1].T, color="#8a897f" if last else (BLUE, ORANGE)[k % 2], lw=2.4); ax.annotate(str(k + 1), P[(i + j) // 2], xytext=(7 if k % 2 else -7, 0), textcoords="offset points", ha="center", va="center", fontsize=8, color=INK, bbox=dict(boxstyle="round,pad=.15", fc=SURF, ec="none", alpha=.85), zorder=5)
                if not last:
                    ax.plot(*P[j], "o", ms=4, color=INK, zorder=4)
            ax.text(1.0, 0.0, "\n".join(f"segment {k + 1}: {q[2]}" + (" (last)" if q[3] else "") for k, q in enumerate(segs)), transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK, bbox=dict(boxstyle="round,pad=.3", fc=SURF, ec="#c3c2b7"), zorder=6)
            ax.set_aspect("equal", adjustable="datalim"); ax.set_title(t, fontsize=9, color=INK2); ax.grid(color="#e1e0d9", lw=.5)
        fig.suptitle(f"{name}: the 6 reps of step 6. Boxes: type in version 1 / 2 / 3 (version 3 has its own numbers). Gray = last segment", fontsize=11); fig.tight_layout(); fig.savefig(f / f"reps_{name}.png", dpi=75); plt.close(fig)


def draw_loss(f, G, K):
    plt, _ = _plt(); fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, col, bins, lb in ((axs[0], "line", [0, .25, .5, .75, 1, 1.5, 2, 3, 4, 6, 8, 12, 20], "start to end, yd"), (axs[1], "rel", np.linspace(0, 1, 11), "start to end, share of length"), (axs[2], "bend", [0, .02, .05, .1, .15, .2, .3, .4, .6, 1], "share of length lost to bending")):
        for t, c, n in ((G, BLUE, "games"), (K, ORANGE, "combine")):
            q = t.groupby(pd.cut(t[col], bins, include_lowest=True), observed=True).lost; e = q.quantile([.5, .9]).unstack()[q.size() >= 20]; x = np.array([i.mid for i in e.index]); ax.plot(x, 100 * e[.5], "-o", ms=4, color=c, label=f"{n}, middle"); ax.plot(x, 100 * e[.9], "--", color=c, label=f"{n}, 90%")
        ax.set_xlabel(lb); ax.grid(color="#e1e0d9", lw=.6)
    axs[0].axvline(.5, color=INK2, lw=1, ls=":"); axs[0].set_ylabel("gap lost to the rotation, % of length"); axs[0].legend(frameon=False, fontsize=8); fig.suptitle("Gap to the segment's own type: current rotation minus best rotation (dotted: the 0.5-yd switch)"); fig.tight_layout(); fig.savefig(f, dpi=80); plt.close(fig)


def draw_spread(f, G, K):
    plt, _ = _plt(); fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    for ax, t, n in zip(axs, (G, K), ("games", "combine")):
        q = t[t.changed]; ax.plot(100 * q.between, 100 * q.closer, ".", ms=4, alpha=.35, color=BLUE); ax.axvline(4, color=ORANGE, lw=1.2); ax.set_title(f"{n}: {len(q):,} segments that change type"); ax.set_xlabel("gap between old and new type, % (best rotation)"); ax.grid(color="#e1e0d9", lw=.6)
    axs[0].set_ylabel("how much closer the new type is, % of length"); axs[1].text(4.1, axs[1].get_ylim()[1] * .95, "4% limit", color=ORANGE, va="top"); fig.tight_layout(); fig.savefig(f, dpi=80); plt.close(fig)


# ---------------------------------------------------------------- run
def run(cfg, workers, reuse=None):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); od = out_dir(cfg, "reports", "path", "turning"); s4, s5, s6 = (od.parent / f"step{i}" for i in (4, 5, 6)); checks = []
    def same(name, ok):
        checks.append((name, bool(ok))); assert ok, f"version 1 does not reproduce: {name}"
    # ---- segments
    D = S3.Data(cfg); G0 = D.cuts[M, L]; q = G0.play.to_numpy(); g, Xg = S6.table(D.F, D.off, q, G0.i0.to_numpy(), G0.i1.to_numpy(), D.h); u = data.game_units(cfg).set_index("unit_id").reindex(D.ids); g = g.assign(id=D.ids[q], nfl=u.nfl_id.to_numpy()[q].astype(int), g=D.g[q], player=D.player[q])
    C0 = np.load(s4 / "average_shapes.npz")[f"{M}|{L}|4%"]; Z = pd.read_parquet(s4 / "segment_types.parquet"); Z = Z[(Z.method == M) & (Z.level == L) & np.isclose(Z.limit, LIMIT)].reset_index(drop=True); a = T.nearest(Xg, C0); same("game segments, their types and gaps (step 4)", (a[0] + 1 == Z.type.to_numpy()).all() and (g.id.to_numpy() == Z.id.to_numpy()).all() and np.allclose(a[2], Z.gap))
    tiny1 = pd.read_csv(s5 / "all_types.csv", usecols=["type", "tiny"]).sort_values("type").tiny.to_numpy(bool)
    v = json.loads((od.parent / "step2" / "settings.json").read_text())[f"{M}, {L}"]; reps = data.drill_reps(cfg); reps["drill"] = reps.drill_name.replace(S6.MERGE); dt = data.drill_trajectories(reps, cfg); assert_dev(dt); dt = {x["id"]: dict(x, k=np.arange(len(x["x"]))) for x in dt}; ids = reps.rep_id.to_numpy()
    gt = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); assert_dev(gt); gt = {x["id"]: x for x in gt}; fin = np.flatnonzero(~g["last"] & (g.g != "LB")); gp, gg = g.player.to_numpy()[fin], g.g.to_numpy()[fin].astype(str)
    seed = 100                                              # step 4's shuffle of these lengths
    for l in S3.LEVELS:
        for m in (*S3.METHODS, "A"):
            if m != "A":
                if (m, l) == (M, L):
                    shuf = S3.shuffle(D.cuts[m, l], np.random.default_rng(seed + 1))
                seed += S3.N_SHUF + 1
    ts, x = D.segs(shuf); Xs = x["same size"]; fs = np.flatnonzero(~ts["last"] & (ts.g != "LB")); say("segments")
    with Pool(workers) as pool:
        cut = pool.map(S6.w_cut, [(dt[i], v) for i in ids], chunksize=50)
    n = np.array([len(c[2]) - 1 for c in cut]); play = np.repeat(np.arange(len(cut)), n); hc = np.array([c[1] for c in cut]); c, Xc = S6.table(np.concatenate([q[0] for q in cut]), np.r_[0, np.cumsum([len(q[0]) for q in cut])], play, np.concatenate([q[2][:-1] for q in cut]), np.concatenate([q[2][1:] for q in cut]), hc)
    c6 = pd.read_parquet(s6 / "combine_segments.parquet"); same("combine segments (step 6)", len(c6) == len(c) and (c6.i0.to_numpy() == c.i0.to_numpy()).all() and (c6.i1.to_numpy() == c.i1.to_numpy()).all()); r = reps.iloc[play].reset_index(drop=True); c = c.assign(id=r.rep_id, nfl=r.nfl_id, g=r.pos_group, drill=r.drill)
    p0 = np.searchsorted(q, np.arange(len(D.ids) + 1)); y0, y1 = g.i0.to_numpy() * D.h[q], g.i1.to_numpy() * D.h[q]
    with Pool(workers, initializer=S3._init, initargs=(cutnoise.noise_model(cfg),)) as pool:
        z = pool.map(S3.w_noise, [(gt[i], y0[p0[k]:p0[k + 1]], y1[p0[k]:p0[k + 1]], D.throw[k]) for k, i in enumerate(D.ids)], chunksize=50)
    N = np.concatenate([x for x, _ in z]); thr = np.array([y for _, y in z]); N = (N[:, :-1] / N[:, -1:])[fin]; say("combine cut, noise")
    # ---- types
    up, first = np.unique(D.player, return_index=True); ug = D.g[first]; ok = ug != "LB"; rng = np.random.default_rng(4); half = [up[ok][TS.halves(up[ok], ug[ok], rng)] for _ in range(REPS)]; rows = [m for h in half for m in (np.isin(gp, h), ~np.isin(gp, h))]; nfl_of = u.nfl_id.to_numpy()[first].astype(int); made = [nfl_of[np.unique(gp[m])] for m in rows]
    kept = pickle.loads(Path(reuse).read_bytes()) if reuse and Path(reuse).exists() else None
    with Pool(workers, initializer=_init, initargs=({"real": (Xg[fin], gg), "shuffled": (Xs[fs], ts.g.to_numpy()[fs].astype(str)), "player": gp},)) as pool:
        mk = lambda jobs: pool.map(w_make, jobs, chunksize=1)
        j1 = [(k, "real", None, s, None) for k in KINDS for s in (0, *STARTS)] + [(k, "shuffled", None, 0, None) for k in KINDS] + [(k, "real", m, 1 + i // 2, None) for k in KINDS for i, m in enumerate(rows)]; o = kept["o"] if kept else mk(j1); ns = len(STARTS) + 1; full = {"cur": o[:ns], "rot": o[ns:2 * ns]}; sh = {"cur": o[2 * ns], "rot": o[2 * ns + 1]}; hv = {"cur": o[2 * ns + 2:2 * ns + 12], "rot": o[2 * ns + 12:]}
        same("the 181 types, made again", len(full["cur"][0]) == 181 and np.allclose(full["cur"][0], C0)); C3 = full["rot"][0]; K1, K3 = 181, len(C3); say(f"version 3: {K3} types")
        if kept:
            ha, C13, C31, sn, rs = (kept[k] for k in ("ha", "C13", "C31", "sn", "rs"))
        else:
            w = pool.apply_async(w_make, (("cur", "real", None, 0, K3),)), pool.apply_async(w_make, (("rot", "real", None, 0, K1),)); sn = {(k, m): pool.apply_async(w_make, ((k, "shuffled", None, 0, m),)) for k in KINDS for m in (K1, K3)}
            ha = mk([(k, "real", m, 1 + i // 2, len(hv[k2][i])) for k, k2 in (("cur", "rot"), ("rot", "cur")) for i, m in enumerate(rows)]); C13, C31 = (x.get() for x in w); sn = {k: x.get() for k, x in sn.items()}; say("types at the same number")
            rs = pd.DataFrame(pool.map(w_resample, range(DRAWS), chunksize=1))
        rng = np.random.default_rng(7); spin = R.flat(np.where((rng.random(len(fin)) < .5)[:, None], R.cx(Xg[fin]).conj(), R.cx(Xg[fin])) * np.exp(2j * np.pi * rng.random(len(fin)))[:, None])
        if kept and "C3d" in kept:
            C3d, hd, sd = kept["C3d"], kept["hd"], kept["sd"]
        else:
            want = [(18, "real", None, 0, K3)] + [(holding(T.nearest(Xg[fin][m], C)[0], group_weights(gg[m]), len(C)), "real", m, 1 + i // 2, len(hv["rot"][i])) for i, (m, C) in enumerate(zip(rows, hv["cur"]))]
            C3d, *hd = mk([("rot", b, m, e, (n_, k)) for n_, b, m, e, k in want]); sd, = mk([("rot", "shuffled", None, 0, len(C3d))])
    if reuse and "C3d" not in (kept or {}):
        Path(reuse).write_bytes(pickle.dumps({"o": o, "ha": ha, "C13": C13, "C31": C31, "sn": sn, "rs": rs, "C3d": C3d, "hd": hd, "sd": sd}))
    say("player resamples"); Cs = R.Slicer(spin, group_weights(gg)).types(LIMIT); la, lb = R.nearest(Xg[fin], C3)[0], R.nearest(spin, Cs)[0]; same("version 3 is the same after rotating and flipping every input at random", len(Cs) == K3 and (la == lb).all() and np.diag(S5.gaps(C3, Cs, True)).max() < 1e-6)
    TY = dict(zip(V, (C0, C0, C3, C13, C31, C3d))); HV = dict(zip(V, (hv["cur"], hv["cur"], hv["rot"], ha[:10], ha[10:], hd))); SAME = dict(zip(V, (sh["cur"], sh["cur"], sh["rot"], sh["cur"], sh["rot"], sh["rot"]))); NUM = dict(zip(V, (sn["cur", K1], sn["cur", K1], sn["rot", K3], sn["cur", K3], sn["rot", K1], sd)))
    # ---- sort everything
    near = {x: R.nearest if ROT[x] else T.nearest for x in V}; sg = {x: near[x](Xg, TY[x]) for x in V}; sc = {x: near[x](Xc, TY[x]) for x in V}; fg = {x: fit_sets(Xg, g.nfl.to_numpy(), list(zip(HV[x], made)), ROT[x]) for x in V}; fc = {x: fit_sets(Xc, c.nfl.to_numpy(), list(zip(HV[x], made)), ROT[x]) for x in V}
    same("combine types, gaps and fit (step 6)", (sc[V[0]][0] + 1 == c6.type).all() and np.allclose(sc[V[0]][2], c6.gap181) and np.allclose(fc[V[0]]["in"], c6["in"]) and np.allclose(fc[V[1]]["in"], c6.in_best) and np.allclose(fc[V[0]]["gap"], c6.gap)); say("sorted")
    pu = np.unique(np.r_[c.nfl, g.nfl]); g["p"], c["p"] = np.searchsorted(pu, g.nfl), np.searchsorted(pu, c.nfl); rng = np.random.default_rng(S6.SEED); cnt = np.vstack([np.ones(len(pu), int), [np.bincount(rng.integers(len(pu), size=len(pu)), minlength=len(pu)) for _ in range(S6.BOOT)]]); B = S3.Boot(D.player, D.g); fk = np.flatnonzero(~c["last"] & (c.g != "LB"))
    gf, cf = g.iloc[fin].reset_index(drop=True), c.iloc[fk].reset_index(drop=True)
    for t in (gf, cf):
        t["rel"], t["len_group"] = t.line / t.yd, pd.cut(t.yd, S5.BINS, labels=S5.BIN_NAMES, right=False).astype(str)
    ci = lambda d, f="+.1f": S6.ci(np.asarray(d), f); mean = lambda t, x: 100 * S6.mean_ci(np.asarray(x, float), t.p.to_numpy(), cnt)
    # ---- the numbers of part C: every one a value and its draws
    E = gf[["player", "g"]]; Q = {x: {} for x in V}; TT = {}
    w0 = np.flatnonzero((D.g == "WR") & pd.notna(D.route)); wi = np.full(len(D.ids), -1); wi[w0] = np.arange(len(w0)); route = pd.factorize(D.route)[0]; memo = {}
    def routes(which, t, lab):
        pl = t.play.to_numpy(); m = (wi[pl] >= 0) & ~t["last"].to_numpy() & (t.i1.to_numpy() * D.h[pl] <= thr[pl] + 1e-6); uu = np.unique(wi[pl[m]]); at = np.searchsorted(uu, wi[pl[m]])
        if which not in memo:
            a, b = D.player[w0[uu]], D.game[w0[uu]]; memo[which] = (a[:, None] != a) & (b[:, None] != b)
        x, k = T.same_route(lab[m], at, memo[which], route[w0[uu]]); return B.mean(pd.DataFrame({"player": D.player[w0[uu]][at], "g": "WR", "gain": 100 * (x - k)}), "gain")["WR"]
    for x in V:
        o = sg[x]; lab, g1, g2 = o[0][fin], o[2][fin], o[3][fin]; fine = np.isfinite(N).all(1); nz = np.full(len(fin), -1); nz[fine] = near[x](N[fine], TY[x])[0]; st4 = E.assign(keep=np.where(nz >= 0, 100.0 * (nz == lab), np.nan), n1=100.0 * (g2 <= 1.25 * g1), n2=100.0 * (g2 <= 1.1 * g1), fit4=100 * fg[x]["in"][fin]); W = Q[x]
        W["fit, games %"], W["fit, games, measured with the best rotation %"], W["fit, combine %"], W["fit, combine, measured with the best rotation %"] = mean(gf, fg[x]["in"][fin]), mean(gf, fg[x]["in_rot"][fin]), mean(cf, fc[x]["in"][fk]), mean(cf, fc[x]["in_rot"][fk])
        W["keep their type after noise %"], W["almost as close to a second type %"], W["(within 1.1 times) %"] = (B.mean(st4, k)["all"] for k in ("keep", "n1", "n2")); W["_fit4"] = B.mean(st4, "fit4")["all"]
        W["WR route match above chance"] = routes("real", g, o[0]); W["shuffled lengths, same limit"], W["shuffled lengths, same number"] = (routes("shuffled", ts, near[x](Xs, C)[0]) for C in (SAME[x], NUM[x])); W["WR route match minus shuffled, same limit"], W["WR route match minus shuffled, same number"] = W["WR route match above chance"] - W["shuffled lengths, same limit"], W["WR route match above chance"] - W["shuffled lengths, same number"]
        TT[x] = counts(lab, len(TY[x]), gp, gg); TT[x]["halves"] = [alike(near[x](Xg[fin], HV[x][2 * r])[0], near[x](Xg[fin], HV[x][2 * r + 1])[0], gg) for r in range(REPS)]; TT[x]["types per half"] = np.mean([len(h) for h in HV[x]])
    say("game checks"); K4 = pd.read_csv(s4 / "checks.csv"); K4 = K4[(K4.level == L) & (K4.method == M) & (K4.limit == "4%")].set_index("types of"); k4, one = K4.loc["method"], Q[V[0]]; f1 = lambda s: float(str(s).split(" ")[0])
    same("types, types holding 90%, tiny types and their share (steps 4 and 5)", [TT[V[0]][k] for k in ("types", "types holding 90%", "tiny types")] == [181, 18, 114] and abs(TT[V[0]]["segments in tiny types %"] * len(fin) / 100 - 398) < 1e-6)
    same("fit, noise and second type (step 4)", all(abs(one[a][0] - float(k4[b])) < 1e-6 for a, b in (("_fit4", "other half within limit %"), ("keep their type after noise %", "same type after noise %"), ("almost as close to a second type %", "second type within 1.25x %"))))
    same("halves match (step 4)", round(np.mean(TT[V[0]]["halves"], 0)[0], 2) == float(k4["ARI"]) and abs(np.mean(TT[V[0]]["halves"], 0)[1] - float(k4["pairs kept together %"])) < 1e-6)
    same("WR routes and shuffled lengths (step 4)", abs(one["WR route match above chance"][0] - f1(k4["above chance"])) < .0501 and abs(one["shuffled lengths, same limit"][0] - f1(K4.loc["shuffled, same limit", "above chance"])) < .0501 and abs(one["shuffled lengths, same number"][0] - f1(K4.loc["shuffled, same number", "above chance"])) < .0501)
    # ---- same drill
    SD = {}
    for x in V:
        BB = S5.gaps(TY[x], TY[x], True); np.fill_diagonal(BB, 0); SD[x] = same_drill(reps, cf, sc[x][0][fk], BB, pu, cnt[:201])
        for ln, m, lb in (("any length", 0, "same drill, same type"), ("any length", 2, "same drill, closest match, same type"), ("any length", 1, "same drill, distance between types"), ("within 10% length", 0, "same drill, same length, same type")):
            s = SD[x][(SD[x]["length rule"] == ln) & (SD[x].measure == S6.METRICS[m])]; a, b = np.mean(np.stack(s.same), 0), np.mean(np.stack(s.other), 0); Q[x][f"{lb}: minus other drills"] = a - b; Q[x][f"_{lb}"] = a, b
    o6 = pd.read_csv(s6 / "same_drill.csv"); o6 = o6[(o6["segments used"] == "finished") & o6.drill.str.startswith("ALL") & (o6.measure != "same number of segments")]; s = SD[V[0]].merge(o6, on=["position", "length rule", "measure"]); same("same drill, same types (step 6)", len(s) == len(SD[V[0]]) and np.allclose(s.same.map(lambda z: z[0]), s["same drill"]) and np.allclose(s.other.map(lambda z: z[0]), s["other drills"])); say("same drill")
    # ---- part A
    for t, X, S, F, i in ((gf, Xg[fin], sg, fg, fin), (cf, Xc[fk], sc, fc, fk)):
        t["t1"], t["t2"], t["t3"] = (S[x][0][i] + 1 for x in V[:3]); own, ang = R.to_own(X, C0, t.t1.to_numpy() - 1); t["gap1"], t["own_rot"], t["angle"], t["gap2"], t["gap3"] = S[V[0]][2][i], own, ang, S[V[1]][2][i], S[V[2]][2][i]; t["lost"] = t.gap1 - t.own_rot
        t["in1"], t["in2"], t["in3"], t["hgap1"], t["hgap2"] = F[V[0]]["in"][i], F[V[1]]["in"][i], F[V[2]]["in"][i], F[V[0]]["gap"][i], F[V[1]]["gap"][i]; t["changed"] = t.t1 != t.t2; BT = S5.gaps(C0, C0, True); np.fill_diagonal(BT, 0); t["between"] = BT[t.t1 - 1, t.t2 - 1]; t["closer"] = t.own_rot - t.gap2; t["tiny1"], t["tiny2"] = tiny1[t.t1 - 1], tiny1[t.t2 - 1]
    bag = cf[cf.drill == BAG]; sets3 = (("games", gf), ("combine", cf), (BAG, bag)); A = {}
    def cut_by(col, bins, f):
        out = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            r = {"": f(lo, hi)}
            for n_, t in sets3:
                s = t[(t[col] >= lo) & (t[col] < hi)]; k = "4-bag" if n_ == BAG else n_; r |= {f"{k}: segments": len(s), f"{k}: lost, middle / 90%": f"{100 * s.lost.median():.2f} / {100 * s.lost.quantile(.9):.2f}" if len(s) else "-", f"{k}: fit now %": 100 * s.in1.mean() if len(s) else np.nan, f"{k}: fit, best rotation %": 100 * s.in2.mean() if len(s) else np.nan}
            out.append(r)
        return pd.DataFrame(out)
    num = lambda lo, hi: f"{lo:g} to {hi:g}" if np.isfinite(hi) else f"over {lo:g}"; pc = lambda lo, hi: f"{100 * lo:.0f} to {min(100 * hi, 100):.0f}%"
    A["yd"], A["rel"], A["bend"] = cut_by("line", [0, .25, .4, .5, .6, .75, 1, 2, 3, 4, 6, np.inf], num), cut_by("rel", [0, .1, .25, .5, .6, .7, .8, .9, .95, 1.01], pc), cut_by("bend", [-1e-9, .02, .05, .1, .2, .3, .4, .6, 1.01], lambda lo, hi: pc(max(lo, 0), hi))
    rule = []
    for lb, rl, rot in (("current rule", None, False), ("always the end point", "end", False), ("always the farthest point", "far", False), ("best rotation (version 2)", None, True)):
        r = {"rotated by": lb}
        for n_, X, t in (("games", Xg[fin], gf), ("combine", Xc[fk], cf)):
            f = fit_sets(X, t.nfl.to_numpy(), list(zip(hv["cur"], made)), rot, rl); r |= {f"{n_}: within 4% %": 100 * f["in"].mean(), f"{n_}: middle gap %": 100 * np.median(f["gap"])}
            if n_ == "combine":
                m = (t.drill == BAG).to_numpy(); r |= {"4-bag: within 4% %": 100 * f["in"][m].mean(), "4-bag: middle gap %": 100 * np.median(f["gap"][m])}
        rule.append(r)
    A["rules"] = pd.DataFrame(rule); A["angle"] = pd.DataFrame([{"": n_, "segments": len(s), "current to best rotation, degrees: middle": s.angle.median(), "90%": s.angle.quantile(.9), "ends within 0.5 yd of its start": int(s.closed.sum()), "start to end, middle yd": s.line.median(), "start to end, middle % of length": 100 * s.rel.median()} for k, t in sets3 for n_, s in ((f"{k}, fits now", t[t.in1 >= .5]), (f"{k}, misfit the best rotation fixes", t[(t.in1 < .5) & (t.in2 >= .5)]), (f"{k}, misfit it does not fix", t[(t.in1 < .5) & (t.in2 < .5)])) if len(s)])
    mis = lambda s: {"misfits": len(s), **{f"before: {k}": 100 * s.hgap1.quantile(z) if len(s) else np.nan for k, z in (("10%", .1), ("middle", .5), ("90%", .9))}, **{f"after: {k}": 100 * s.hgap2.quantile(z) if len(s) else np.nan for k, z in (("10%", .1), ("middle", .5), ("90%", .9))}, **{f"before {lb}": int(((s.hgap1 >= lo) & (s.hgap1 < hi)).sum()) for lb, lo, hi in (("under 4.25%", 0, .0425), ("4.25 to 4.5", .0425, .045), ("4.5 to 5", .045, .05), ("over 5", .05, 9))}}
    A["misfits"] = pd.DataFrame([{"": f"{k}, {n_}", **mis(s)} for k, t in sets3 for m in [t[t.in1 < .5]] for n_, s in (("all", m), ("fixed by the best rotation", m[m.in2 >= .5]), ("not fixed", m[m.in2 < .5]))]); sw = []
    for y in (.4, .6):
        r = {"switch at": f"{y} yd"}
        for n_, F, off, t, X, h in (("games", D.F, D.off, gf, Xg[fin], D.h), ("combine", np.concatenate([q[0] for q in cut]), np.r_[0, np.cumsum([len(q[0]) for q in cut])], cf, Xc[fk], hc)):
            X2 = S3.shapes(F, off, t.play.to_numpy(), t.i0.to_numpy(), t.i1.to_numpy(), N_PT, y)[0] / t.yd.to_numpy()[:, None]; o = T.nearest(X2, C0)[0] + 1; m = np.abs(X2 - X).max(1) > 1e-9; ch = o != t.t1.to_numpy(); r |= {f"{n_}: rotated differently": int(m.sum()), f"{n_}: change type": int(ch.sum()), f"{n_}: % of all": 100 * ch.mean()}
        sw.append(r)
    A["switch"] = pd.DataFrame(sw); say("part A")
    # ---- part B
    P = {}; ch = lambda t, m: {"segments": int(m.sum()), "change type": int(t.changed[m].sum()), "%": 100 * t.changed[m].mean() if m.any() else np.nan}; grp = [("length, yd", k, lambda t, k=k: t.len_group == k) for k in S5.BIN_NAMES] + [("lost to bending", pc(max(lo, 0), hi), lambda t, lo=lo, hi=hi: (t.bend >= lo) & (t.bend < hi)) for lo, hi in ((-1e-9, .02), (.02, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 1.01))] + [("position", k, lambda t, k=k: t.g == k) for k in POS] + [("old type", "tiny", lambda t: t.tiny1), ("old type", "bigger", lambda t: ~t.tiny1), ("all", "", lambda t: t.tiny1 | True)]
    P["who"] = pd.DataFrame([{"by": a, "group": b, **{f"games: {k}": z for k, z in ch(gf, f(gf)).items()}, **{f"combine: {k}": z for k, z in ch(cf, f(cf)).items()}} for a, b, f in grp]); qs = (.05, .1, .25, .5, .75, .9, .95, .99, 1)
    P["spread"] = pd.DataFrame([{"": f"{n_}: {lb}", **{f"{100 * z:g}%" if z < 1 else "largest": 100 * t[t.changed][k].quantile(z) for z in qs}} for n_, t in sets3[:2] for lb, k in (("gap between old and new type", "between"), ("how much closer the new type is", "closer"), ("gap to the old type, best rotation", "own_rot"), ("gap to the new type", "gap2"))])
    bb, bc = [0, .02, .025, .03, .035, .04, .05, .06, 9], [0, .001, .0025, .005, .01, 9]; nm = lambda b, i: f"over {100 * b[i]:g}" if b[i + 1] == 9 else f"{100 * b[i]:g} to {100 * b[i + 1]:g}"
    for k, t in sets3[:2]:
        s = t[t.changed]; H = np.histogram2d(s.between, s.closer, [bb, bc])[0].astype(int); P[f"two_{k}"] = pd.DataFrame([{"gap between the types, %": nm(bb, i), **{f"closer by {nm(bc, j)}": int(H[i, j]) for j in range(len(bc) - 1)}, "all": int(H[i].sum())} for i in range(len(bb) - 1)])
    P["tiny"] = pd.DataFrame([{"": n_, **{f"{'tiny' if a else 'bigger'} to {'tiny' if b else 'bigger'}": int(((t.tiny1 == a) & (t.tiny2 == b) & t.changed).sum()) for a in (0, 1) for b in (0, 1)}, "in a tiny type before": int(t.tiny1.sum()), "after": int(t.tiny2.sum())} for n_, t in sets3[:2]])
    apart = pd.DataFrame([{"": n_, "segments": int(m.sum()), "change type": int((S[V[0]][0][m] != S[V[1]][0][m]).sum()), "%": 100 * np.mean(S[V[0]][0][m] != S[V[1]][0][m])} for n_, t, S, m in (("games, last", g, sg, (g["last"] & (g.g != "LB")).to_numpy()), ("combine, last", c, sc, (c["last"] & (c.g != "LB")).to_numpy()), ("games, LB", g, sg, (g.g == "LB").to_numpy()), ("combine, LB", c, sc, (c.g == "LB").to_numpy()))])
    LB = {k: [KINDS[k][1](Xg[fin], C)[0] for C in full[k]] for k in KINDS}; al = {"version 1 and version 2": [alike(gf.t1.to_numpy() - 1, gf.t2.to_numpy() - 1, gg)], "version 1 and version 3": [alike(LB["cur"][0], LB["rot"][0], gg)], "version 1 and 3, both with other random starts": [alike(a, b, gg) for i, a in enumerate(LB["cur"]) for j, b in enumerate(LB["rot"]) if i or j], "version 1 and itself with other random starts": [alike(LB["cur"][i], LB["cur"][j], gg) for i in range(ns) for j in range(i)], "version 3 and itself with other random starts": [alike(LB["rot"][i], LB["rot"][j], gg) for i in range(ns) for j in range(i)]}
    al |= {"version 1 and 3, both at version 3's number": [alike(sg[V[3]][0][fin], sg[V[2]][0][fin], gg)], "version 1 and 3, both at 181": [alike(sg[V[0]][0][fin], sg[V[4]][0][fin], gg)]}
    P["alike"] = pd.DataFrame([{"": k, "comparisons": len(z), "match (1 = the same)": np.mean([x[0] for x in z]), "lowest": min(x[0] for x in z), "highest": max(x[0] for x in z), "pairs kept together %": np.mean([x[1] for x in z]), "by chance %": np.mean([x[2] for x in z])} for k, z in al.items()]); P["starts"] = pd.DataFrame([{"": f"version {n_}", "types, each random start (the first is the one used)": ", ".join(str(len(C)) for C in full[k])} for n_, k in ((1, "cur"), (3, "rot"))]); say("part B")
    # ---- part C tables
    f1_ = lambda x: f"{x:.1f}"; big = [{"": k, **{x: (f"{TT[x][k]:.2f}" if "%" in k and "holding" not in k else str(TT[x][k])) for x in V}} for k in ("types", "types holding 90%", "tiny types", "segments in tiny types %")] + [{"": "two halves of the players match (average of 5)", **{x: f"{np.mean([z[0] for z in TT[x]['halves']]):.2f}" for x in V}}]
    for k in (k for k in Q[V[0]] if not k.startswith("_")):
        big.append({"": k, **{x: f1_(Q[x][k][0]) + (f" ({Q[x]['_' + k.split(':')[0]][0][0]:.1f} / {Q[x]['_' + k.split(':')[0]][1][0]:.1f})" if "minus other drills" in k else "") for x in V}})
    CC = {"side": pd.DataFrame(big), "diff": pd.DataFrame([{"": k, **{n_: ci(Q[a][k] - Q[b][k], "+.2f") for n_, a, b in PAIRS}} for k in Q[V[0]] if not k.startswith("_")])}
    CC["halves"] = pd.DataFrame([{"split": r + 1, **{x: TT[x]["halves"][r][0] for x in V}} for r in range(REPS)] + [{"split": "average", **{x: np.mean([z[0] for z in TT[x]["halves"]]) for x in V}}, {"split": "pairs kept together % (by chance %)", **{x: "{:.1f} ({:.1f})".format(*np.mean([z[1:] for z in TT[x]["halves"]], 0)) for x in V}}, {"split": "types per half", **{x: TT[x]["types per half"] for x in V}}]).map(lambda z: f"{z:.2f}" if isinstance(z, float) else str(z))
    CC["draws"] = pd.DataFrame([{"": k, "version 3 minus version 1 here": TT[V[2]][k] - TT[V[0]][k], "middle of the 50 draws": rs[k].median(), "95% of the draws": f"{rs[k].quantile(.025):.1f} to {rs[k].quantile(.975):.1f}"} for k in rs.columns])
    def fit_by(t, F, i, by, keys):
        out = []
        for k in keys:
            m = (t[by] == k).to_numpy()
            if m.any():
                h = {(x, z): S6.mean_ci(100 * F[x][z][i][m], t.p.to_numpy()[m], cnt) for x in V for z in ("in", "in_rot")}; out.append({"": k, "segments": int(m.sum()), **{x: h[x, "in"][0] for x in V}, "1, measured with best rotation": h[V[0], "in_rot"][0], "3 - 1 (95%)": ci(h[V[2], "in"] - h[V[0], "in"]), "3 - 1, both measured with best rotation": ci(h[V[2], "in_rot"] - h[V[0], "in_rot"]), "same, both at 3's number": ci(h[V[2], "in_rot"] - h[V[3], "in_rot"]), "same, both at 1's number": ci(h[V[4], "in_rot"] - h[V[0], "in_rot"]), "same, same detail": ci(h[V[5], "in_rot"] - h[V[0], "in_rot"])})
        return pd.DataFrame(out)
    CC["g_pos"], CC["g_len"], CC["c_pos"], CC["c_len"] = fit_by(gf, fg, fin, "g", POS), fit_by(gf, fg, fin, "len_group", S5.BIN_NAMES), fit_by(cf, fc, fk, "g", POS), fit_by(cf, fc, fk, "len_group", S5.BIN_NAMES); d = fit_by(cf, fc, fk, "drill", sorted(cf.drill.unique())); d = d[d.segments >= 20]; CC["drill"] = d.sort_values(V[0])
    CC["same"] = pd.DataFrame([{"length rule": ln, "measure": mm, "position": p, **{x: "{:.1f} / {:.1f}".format(*[SD[x][(SD[x].position == p) & (SD[x]["length rule"] == ln) & (SD[x].measure == mm)][k].iloc[0][0] for k in ("same", "other")]) for x in V}} for ln in ("any length", "within 10% length") for mm in S6.METRICS for p in POS]); say("part C")
    # ---- saved
    np.savez_compressed(od / "average_shapes.npz", version_3=C3, version_1_at_3s_number=C13, version_3_at_181=C31, version_3_at_1s_detail=C3d); keep = ["id", "i0", "i1", "nfl", "g", "yd", "line", "bend", "closed", "t1", "t2", "t3", "gap1", "own_rot", "gap2", "gap3", "lost", "angle", "between", "closer", "in1", "in2", "in3", "hgap1", "hgap2"]; gf[keep].to_parquet(od / "game_segments.parquet", index=False); cf[["drill", *keep]].to_parquet(od / "combine_segments.parquet", index=False); CC["same"].to_csv(od / "same_drill.csv", index=False); rs.to_csv(od / "player_resamples.csv", index=False)
    yd3 = gf.groupby("t3").yd.median().reindex(range(1, K3 + 1)).to_numpy(); S = show(C3, np.nan_to_num(yd3, nan=1.0)); pl3 = gf.groupby("t3").nfl.nunique().reindex(range(1, K3 + 1), fill_value=0); n3 = gf.t3.value_counts().reindex(range(1, K3 + 1), fill_value=0); t3 = pd.DataFrame({"type": range(1, K3 + 1), "segments": n3.to_numpy(), "players": pl3.to_numpy(), "tiny": pl3.to_numpy() < S5.TINY, "yd middle": yd3, "bend % middle": 100 * gf.groupby("t3").bend.median().reindex(range(1, K3 + 1)).to_numpy()}); BC = S5.gaps(C3, C0, True); t3["closest version 1 type"], t3["gap to it %"] = BC.argmin(1) + 1, 100 * BC.min(1); t3.to_csv(od / "types_version_3.csv", index=False)
    # ---- drawings
    F_g = lambda s: (D.F[D.off[s.play]:D.off[s.play + 1]] - D.F[D.off[s.play]], s.i0, s.i1); F_c = lambda s: (cut[s.play][0] - cut[s.play][0][0], s.i0, s.i1); C0c = R.cx(C0)
    def item(t, X, F, i):
        s = t.loc[i]; x = X[i]; old = C0[s.t1 - 1].copy(); old[N_PT:] *= np.sign(x[N_PT:] @ old[N_PT:]) or 1; z = R.cx(x)[None]; f = R.compare(z, C0c[s.t2 - 1][None])[1][0]; q = C0[s.t2 - 1]; xr = R.flat(R.onto(z, C0c[s.t2 - 1], f))[0]; w = s.drill[:22] if "drill" in s else "game"
        return x, old, xr, q, f"{w}, {s.g}, {s.yd:.1f} yd\nold type {s.t1}, gap {100 * s.gap1:.1f}%", f"new type {s.t2}, gap {100 * s.gap2:.1f}%\ntypes {100 * s['between']:.1f}% apart", *F(s)
    rng = np.random.default_rng(0); draws = []
    for k, t, X, F in (("games", gf, Xg[fin], F_g), ("combine", cf, Xc[fk], F_c)):
        s = t[t.changed].sort_values("between", ascending=False, kind="stable").drop_duplicates("nfl").head(24); draw_changes((od / f"largest_changes_{k}.png", f"The {len(s)} largest changes from version 1 to 2, {k}, at most one per player", [item(t, X, F, i) for i in s.index])); s = t[t.changed]; s = s.iloc[rng.permutation(len(s))].drop_duplicates("nfl").head(12); draws += [item(t, X, F, i) for i in s.index]
    draw_changes((od / "random_changes.png", "24 random segments that change type from version 1 to 2: 12 from games, then 12 from combine", draws)); b = cf[(cf.drill == BAG) & (cf.in1 < .5)]; b = b.iloc[rng.permutation(len(b))].drop_duplicates("nfl").head(12); draw_changes((od / "four_bag_misfits.png", f"{BAG}: 12 random misfits of the current rule", [item(cf, Xc[fk], F_c, i) for i in b.index]))
    rng = np.random.default_rng(S6.SEED); pages = []                                                 # step 6's draw of reps
    for x in sorted(reps.drill[reps.pos_group != "LB"].unique()):
        q = reps[(reps.drill == x) & (reps.pos_group != "LB")]; q = q.iloc[rng.permutation(len(q))].drop_duplicates("nfl_id").head(6)
        if x == "W_DRILL":
            same("the reps drawn in step 6 (its example page)", q.rep_id.tolist() == [2769, 4932, 878, 592, 589, 573])
        if x in (BAG, "SPEED_OUT_ROUTE_LEFT"):
            pages.append((x, [(cut[i][0] - cut[i][0][0], [(c.i0.iat[k], c.i1.iat[k], " / ".join(str(sc[y][0][k] + 1) for y in V[:3]), c["last"].iat[k]) for k in np.flatnonzero(c.play == i)], f"rep {ids[i]}, {reps.pos_group.iat[i]}") for i in q.index]))
    draw_reps((od, pages)); draw_loss(od / "lost_to_rotation.png", gf, cf); draw_spread(od / "changes_spread.png", gf, cf); rows_ = []; Zf = R.cx(Xg[fin])
    for k in range(K3):
        i = np.flatnonzero(gf.t3 == k + 1); i = i[rng.permutation(len(i))]; i = i[np.unique(gf.nfl.to_numpy()[i], return_index=True)[1]]; i = i[rng.permutation(len(i))][:3]; A3 = R.cx(S[k]); ex = [(R.flat(R.onto(Zf[[j]], A3, R.compare(Zf[[j]], A3[None])[1][0]))[0], f"{gf.yd.iat[j]:.1f} yd") for j in i]; rows_.append((f"{k + 1}: {n3.iat[k]:,}, {pl3.iat[k]} pl", S[k], ex))
    for q in range(0, K3, 60):
        S5.draw_rows((od / f"types_version_3_{q // 60 + 1}.png", f"Version 3, types {q + 1} to {min(q + 60, K3)}: average shape (orange), then segments of up to 3 players, same size. Title: type: segments, players", rows_[q:q + 60], 3, 4))
    say("drawings")
    # ---- report
    t_ = lambda d, f=".1f": md(d, f); out = ["# How to rotate a segment: the current rule against the best rotation", "", "<!-- SUMMARY -->", "", "## The three versions side by side", "", f"In brackets for the drill rows: same drill / other drills. The next two columns hold the number of types equal: version 1 stopped at {K3}, version 3 stopped at 181. **Extra column, added after the first results:** the same number of types is not the same detail, because version 1 spends its extra types on tiny ones and version 3 on splitting big ones. So in the last column version 3 stops at {len(C3d)} types, the first number where as many types hold 90% as in version 1.", "", t_(CC["side"]), "", "Differences between versions, with 95% intervals (players resampled, types kept fixed):", "", t_(CC["diff"]), "",
        "## How to read this", "", "- **Rotate** means rotating a segment about its start so it can be compared with a type's average. It has nothing to do with the player turning. Both rules also flip left and right if that is closer.", "- **Current rule:** rotate so the end of the segment points right (the farthest point, if the end is within 0.5 yd of the start). **Best rotation:** the rotation with the smallest average squared gap.", "- **Fit** = finished segments within 4% of a half-player type the player did not help make. Every segment counts equally. Best rotation always gives a smaller gap, so better fit alone is no evidence for it. \"Measured with the best rotation\" puts all versions on the same measure: for version 1 it is the gap to the type the segment already has.", "- Halves, noise and second type weigh positions equally, as in step 4.", "",
        "## Part A. What is wrong with the current rule?", "", "### Rotating by the end point, tested directly", "", "The same half-player types. Segment and average rotated by the same rule.", "", t_(A["rules"], ".2f"), "", "![lost](lost_to_rotation.png)", "", "### By distance from start to end, yards", "", "Lost = gap to the segment's own version 1 type, current rotation minus best rotation, % of length. Fit = half-player types.", "", t_(A["yd"]), "", "### By distance from start to end, share of length", "", "This and the next table show the same measure from two sides: share of length lost to bending = 100% minus this share.", "", t_(A["rel"]), "", "### By share of length lost to bending", "", t_(A["bend"]), "", "### Were the misfits just over the limit?", "", "Average gap to half-player types in %, before (current rule) and after (best rotation). Misfit = within 4% in under half of the sets, so an average gap can be a little under 4%.", "", t_(A["misfits"], ".2f"), "", "### How far is the current rotation from the best one?", "", t_(A["angle"]), "", "### Moving the 0.5-yd switch", "", "Saved averages kept.", "", t_(A["switch"], ".2f"), "",
        "## Part B. Which segments change?", "", "From version 1 to 2, finished segments.", "", t_(P["who"]), "", "Moves between tiny and bigger types:", "", t_(P["tiny"]), "", "The whole spread, in % of length, for the segments that change (all with the best rotation):", "", t_(P["spread"], ".2f"), "", "Games, both together (number of segments):", "", t_(P["two_games"]), "", "Combine:", "", t_(P["two_combine"]), "", "![spread](changes_spread.png)", "", "Last segments and LB, only counted:", "", t_(apart), "", "### Do versions 1 and 3 put the same segments together?", "", "The rows with other random starts are the yardstick: how much a version differs from itself.", "", t_(P["alike"], ".2f"), "", t_(P["starts"]), "",
        "## Part C. How do the versions behave?", "", "### Types made from two halves of the players", "", t_(CC["halves"]), "", f"### Number of types, {DRAWS} resamples of the players", "", "Version 3 minus version 1, both made from the same draw. A draw has fewer different players, so only the difference is meaningful.", "", t_(CC["draws"], ".2f"), "", "### Fit, games, by position", "", t_(CC["g_pos"]), "", "### Fit, games, by length", "", t_(CC["g_len"]), "", "### Fit, combine, by position", "", t_(CC["c_pos"]), "", "### Fit, combine, by length", "", t_(CC["c_len"]), "", "### Fit, combine, by drill (20 or more finished segments)", "", t_(CC["drill"]), "", "### Same drill, same types", "", "Same drill / other drills. For distance, lower is more alike.", "", t_(CC["same"]), "",
        "## Checks that had to pass", "", *(f"- {n_}: yes" for n_, _ in checks), "", "## Files", "", "- largest_changes_games.png, largest_changes_combine.png, random_changes.png, four_bag_misfits.png", f"- reps_{BAG}.png, reps_SPEED_OUT_ROUTE_LEFT.png: type numbers in versions 1 / 2 / 3", "- types_version_3_1.png and on, types_version_3.csv, average_shapes.npz", "- game_segments.parquet, combine_segments.parquet: each finished segment in the three versions", "- same_drill.csv, player_resamples.csv", ""]
    (od / "report.md").write_text("\n".join(out)); say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--reuse", help="file with the made types: written if missing, else read"); a = ap.parse_args(); run(load_config(), a.workers, a.reuse)
