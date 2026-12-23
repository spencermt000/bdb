"""How do the 181, 112 and 124 types sort the same segments? (CLAUDE.md, LOG.md 2026-12-22, "overlap"). No type is changed; everything goes
to out/reports/path/overlap/.      .venv/bin/python -m p1.pathcut_overlap_run [--workers N]"""
import argparse
import json
import pickle
import time
from pathlib import Path

from . import pathcut_step5 as S5  # first: it limits BLAS threads
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform

from . import data, pathcut as PC, pathcut_overlap as O, pathcut_rotate as R, pathcut_step3 as S3, pathcut_step6 as S6, pathcut_turning as U, pathcut_types as T, typesplit as TS
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import BLUE, INK, INK2, ORANGE, SURF, _plt, group_weights
from .pathcut_step4 import md

M, L, LIMIT, ST, N_PT, POS = S5.M, S5.L, S5.LIMIT, S5.ST, S5.N_PT, S6.POS
A, B, C, E = "181", "124", "112", "181 re-sorted"
COMPS = {(A, B): (O.FIRST, O.SECOND), (A, C): (O.FIRST, O.SECOND), (C, B): (O.BOTH, O.FIRST)}        # the two groups compared
SCALE = {(k, "together"): (O.BOTH, O.NEITHER) for k in ((A, B), (A, C))}                             # for scale: does sharing a type say anything?
KINDS = ("both next segments finished", "one finished, one last", "both next segments last")
DRAWS, RATIO, PIECE_PL, SHUFFLES, N_SQ, CHANCE = 300, S6.SAME10, 20, 999, 2000, 20
COL = ("#2a78d6", "#eb6834", "#2f9e6e", "#a0489a", "#c79a00", "#6b7a8f", "#b3414b", "#4bb3c4")


def _init(G):
    global _G
    _G = G


def pool_types(X, g, player):
    return {"real": (X, g), "player": player}


def w_make(a):
    U._init(_G["types"]); return U.w_make(a)


def w_throw(a):
    tr, throw = a; k, s, _ = PC.frame_yards(tr, ST); return float(np.interp(throw, k, s)) if np.isfinite(throw) and throw <= k[-1] else np.nan


# ---------------------------------------------------------------- part D: one position, one set of types
def w_pairs(a):
    """domain, position, set (or 'saved') -> sums for every comparison and outcome, players and pairs behind them, pairs with no match."""
    dom, pos, s = a; d = _G["pairs"][dom, pos]; lab = {k: v[s] for k, v in d["lab"].items()}; held = d["held"][s]; ix = np.flatnonzero(held); I, J = O.pairs(d["yd"][ix], d["pl"][ix], d["play"][ix], RATIO); I, J = ix[I], ix[J]; n = len(held)
    gap = O.pair_gap(d["Z"], I, J); yd = (d["yd"][I] + d["yd"][J]) / 2; cell = O.cells(gap, yd); kind = d["nlast"][I].astype(int) + d["nlast"][J]; code = d["code"]; nxt = O.pair_gap(d["Zn"], I, J); joined = O.pair_gap(d["Zj"], I, J); dl = np.abs(d["ynext"][I] - d["ynext"][J]); p, q = d["pl"][I], d["pl"][J]; cnt = d["cnt"]; res = {}
    for key, (ga, gb) in {**COMPS, **SCALE}.items():
        x, y = key[0] if key in SCALE else key; grp = O.groups(lab[x], lab[y], I, J)
        for name, m, V in [("same", (code[I] >= 0) & (code[J] >= 0), lambda m: [100.0 * (code[I[m]] == code[J[m]])])] + [(KINDS[k], kind == k, lambda m: [100 * nxt[m], dl[m], 100 * joined[m]]) for k in range(3)]:
            m = np.flatnonzero(m)
            if len(m) == 0:
                continue
            Y = np.column_stack(V(m) + [100 * gap[m], yd[m]]); g, i, j, pp, qq = grp[m], I[m], J[m], p[m], q[m]; ok, _ = O.has_match(cell[m], g, ga, gb); _, k = O.has_match(cell[m][ok], g[ok], ga, gb) if ok.any() else (None, None)
            plain = np.stack([O.plain(Y, g, w, pp, qq, cnt) for w in (np.ones(len(m)), O.per_segment(i, j, g, n))])
            mat = np.stack([O.tally(Y[ok], g[ok], w, pp[ok], qq[ok], k, k.max() + 1, ga, gb, cnt) for w in (np.ones(ok.sum()), O.per_segment(i[ok], j[ok], g[ok], n))]) if ok.any() else np.zeros_like(plain)
            r = {"plain": plain, "matched": mat, "n": np.bincount(g, minlength=4), "n_matched": np.bincount(g[ok], minlength=4), "players": [np.unique(np.r_[pp[g == z], qq[g == z]]) for z in range(4)], "players_matched": [np.unique(np.r_[pp[ok & (g == z)], qq[ok & (g == z)]]) for z in range(4)], "codes": [np.unique(np.maximum(i, j)[u_] * n + np.minimum(i, j)[u_]) for v_ in (np.ones(len(m), bool), ok) for u_ in ((g == ga) & v_, (g == gb) & v_)] if key in COMPS else [np.zeros(0, int)] * 4}
            res[key, name] = r
        ok, _ = O.has_match(cell, grp, ga, gb); z = lambda m: np.c_[100 * gap[m], yd[m]].astype(np.float32); res[key, "match"] = {(h, t): z((grp == c) & (ok == t)) for h, c in (("a", ga), ("b", gb)) for t in (True, False)}
    return (dom, pos, s != "saved"), res


def add_up(parts):
    """Sums over the sets of one position."""
    out = {}
    for key, res in parts:
        for k, r in res.items():
            o = out.setdefault((*key, *k), [] if k[1] != "match" else {})
            if k[1] == "match":
                for h, v in r.items():
                    o.setdefault(h, []).append(v)
            else:
                o.append(r)
    for k, o in out.items():
        if k[-1] == "match":
            out[k] = {h: np.concatenate(v) for h, v in o.items()}
        else:
            out[k] = {"plain": sum(r["plain"] for r in o), "matched": sum(r["matched"] for r in o), "n": sum(r["n"] for r in o), "n_matched": sum(r["n_matched"] for r in o), "players": [len(np.unique(np.concatenate([r["players"][z] for r in o]))) for z in range(4)], "players_matched": [len(np.unique(np.concatenate([r["players_matched"][z] for r in o]))) for z in range(4)], "distinct": [len(np.unique(np.concatenate([r["codes"][z] for r in o]))) for z in range(4)]}
    return out


# ---------------------------------------------------------------- type by type
def w_group(a):
    """One merged group: does the piece a segment is in tell anything about it, more than shuffled pieces do?"""
    head, piece, f, seed = a; rng = np.random.default_rng([20261222, seed]); out = []; pos, player, yd = f["g"], f["pl"], f["yd"]; lc = np.floor(np.log(yd) / np.log(O.LEN_CELL) + 1e-9).astype(int); lc -= lc.min(); ps = pd.factorize(pos)[0]; K = piece.max() + 1; cat = lambda *c: np.unique(np.column_stack(c), axis=0, return_inverse=True)[1].ravel(); n_pieces = len(np.unique(piece))
    def test(name, version, m, st, bl, **v):
        m = np.flatnonzero(m); keep = O.enough(piece[m], player[m], st[m], PIECE_PL) if len(m) else np.zeros(0, bool); i = m[keep]; r = {**head, "check": name, "shuffled within": version, "pieces": len(np.unique(piece[i])) if len(i) else 0, "pieces left out": n_pieces - (len(np.unique(piece[i])) if len(i) else 0), "segments": len(i), "players": len(np.unique(player[i]))}
        if r["pieces"] < 2:
            return out.append(r)
        if "Z" in v:
            i = np.sort(rng.permutation(i)[:N_SQ]); D = R.compare(v["Z"][i], v["Z"][i])[0] / v["Z"].shape[1]; np.fill_diagonal(D, 0); w = {"sq": D}
        else:
            w = {k: (x[i] if k == "y" else pd.factorize(x[i])[0]) for k, x in v.items()}
        s = O.explained(piece[i], **w)
        if not np.isfinite(s):
            return out.append(r)
        sh = O.Shuffle(piece[i], bl[i], st[i]); z = np.array([O.explained(sh(rng), **w) for _ in range(SHUFFLES)]); out.append({**r, "explained %": 100 * s, "shuffled %": 100 * z.mean(), "more than shuffled": 100 * (s - z.mean()), "p": (1 + (z >= s - 1e-12).sum()) / (1 + SHUFFLES)})
    al = np.ones(len(piece), bool); zero = np.zeros(len(piece), int); b1, b2, s2 = cat(player, piece), cat(player, piece, lc), cat(ps, lc)
    test("position", "nothing", al, zero, b1, code=pos); test("length", "position", al, ps, b1, y=np.log(yd))
    for ver, st, bl in (("position", ps, b1), ("position and length", s2, b2)):
        for name, m in f["out"].items():
            test(name, ver, m, st, bl, code=f["code"])
        for last, t in ((False, "finished"), (True, "last")):
            q = f["nlast"] == last; test(f"next segment's length, {t}", ver, q, st, bl, y=np.log(np.maximum(f["ynext"], .05))); test(f"next segment's shape, {t}", ver, q, st, bl, Z=f["Zn"])
    return out


# ---------------------------------------------------------------- drawings
def panel(ax, title=""):
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=7, color=INK2)


def draw_overlap(a):
    f, title, sides = a; plt, cm = _plt(); w = sum(max(len(s[2]), 6) for s in sides); fig, axs = plt.subplots(1, 2, figsize=(5 + .34 * w, 2.4 + .33 * max(len(s[1]) for s in sides)), gridspec_kw={"width_ratios": [max(len(s[2]), 6) for s in sides]})
    for ax, (head, rows, cols, S, ry, cx) in zip(axs, sides):
        ax.imshow(100 * S, cmap=cm, vmin=0, vmax=100, aspect="auto"); ax.set_yticks(range(len(rows)), rows, fontsize=7); ax.set_xticks(range(len(cols)), cols, fontsize=7, rotation=90); ax.set_ylabel(ry); ax.set_xlabel(cx); ax.set_title(head, fontsize=9)
        for i in range(len(rows)):
            for j in range(len(cols)):
                if S[i, j] >= .05:
                    ax.text(j, i, f"{100 * S[i, j]:.0f}", ha="center", va="center", fontsize=6, color=SURF if S[i, j] > .5 else INK)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(f, dpi=90); plt.close(fig)


def draw_whole(f, W):
    plt, _ = _plt(); fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True); x = np.linspace(0, 100, 201)
    for ax, ((a, b), (t, n)) in zip(axs.T.ravel(), W.items()):
        ax.plot(x, [100 * (100 * t <= v).mean() for v in x], color=ORANGE, lw=2, label="% of types"); ax.plot(x, [100 * n[100 * t <= v].sum() / n.sum() for v in x], color=BLUE, lw=2, label="% of segments"); ax.set_title(f"types of the {a}, going to the {b}", fontsize=9); ax.grid(color="#e1e0d9", lw=.6)
    axs[0, 0].legend(frameon=False); [ax.set_xlabel("largest share going to one type, %") for ax in axs[1]]; [ax.set_ylabel("% at or below") for ax in axs[:, 0]]; fig.suptitle("How whole do types stay? A line far to the right = types stay whole"); fig.tight_layout(); fig.savefig(f, dpi=80); plt.close(fig)


def draw_pieces(a):
    """rows: (title, main average or None, [(name, average)], [(piece number, shape, title)])."""
    f, head, rows = a; plt, _ = _plt(); K = max(len(r[3]) for r in rows); fig, axs = plt.subplots(len(rows), K + 1, figsize=(3.6 + 1.7 * K, 1.9 * len(rows) + .9), squeeze=False, gridspec_kw={"width_ratios": [2.2] + [1] * K}); [ax.axis("off") for ax in axs.ravel()]; n = N_PT
    for r, (t, main, parts, ex) in enumerate(rows):
        ax = axs[r, 0]; ax.axis("on"); [ax.plot(c[:n], c[n:], color=COL[k % len(COL)], lw=1.7, label=s) for k, (s, c) in enumerate(parts)]
        if main is not None:
            ax.plot(main[:n], main[n:], color=INK, lw=2.4, ls="--")
        ax.plot(0, 0, "o", ms=4, mfc=SURF, mec=INK); panel(ax, t); ax.legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(-.03, .5))
        for ax, (k, x, s) in zip(axs[r, 1:], ex):
            ax.axis("on"); ax.plot(x[:n], x[n:], color=COL[k % len(COL)], lw=1.5); ax.plot(0, 0, "o", ms=3, mfc=SURF, mec=INK); panel(ax, s)
    fig.suptitle(head, fontsize=10); fig.tight_layout(rect=(.075, 0, 1, 1 - .5 / (1.9 * len(rows) + .9))); fig.savefig(f, dpi=75); plt.close(fig)


def draw_plays(a):
    f, head, rows = a; plt, _ = _plt(); fig, axs = plt.subplots(len(rows), 3, figsize=(15, 4.3 * len(rows)), squeeze=False)
    for r, (t, P, segs) in enumerate(rows):
        for c, v in enumerate((A, B, C)):
            ax = axs[r, c]; ax.plot(*P[0], "o", ms=7, mfc=SURF, mec=INK, zorder=4)
            for k, (i, j, lab, last) in enumerate(segs):
                ax.plot(*P[i:j + 1].T, color="#8a897f" if last else (BLUE, ORANGE)[k % 2], lw=2.4); ax.annotate(str(k + 1), P[(i + j) // 2], xytext=(7 if k % 2 else -7, 0), textcoords="offset points", ha="center", va="center", fontsize=8, bbox=dict(boxstyle="round,pad=.15", fc=SURF, ec="none", alpha=.85), zorder=5)
                if not last:
                    ax.plot(*P[j], "o", ms=4, color=INK, zorder=4)
            ax.text(1, 0, "\n".join(f"segment {k + 1}: type {q[2][c]}" + (" (last)" if q[3] else "") for k, q in enumerate(segs)), transform=ax.transAxes, ha="right", va="bottom", fontsize=8, bbox=dict(boxstyle="round,pad=.3", fc=SURF, ec="#c3c2b7"), zorder=6); mid, h = (P.min(0) + P.max(0)) / 2, max(np.ptp(P[:, 0]) / 1.3, np.ptp(P[:, 1]), 2) * .56; ax.set_xlim(P[:, 0].min() - .15 * h, P[:, 0].min() + 3.6 * h); ax.set_ylim(mid[1] - h, mid[1] + h); ax.set_aspect("equal", adjustable="box"); ax.grid(color="#e1e0d9", lw=.5); ax.set_title(f"{t}. The {v} types", fontsize=9, color=INK2)
    fig.suptitle(head, fontsize=11); fig.tight_layout(rect=(0, 0, 1, .985)); fig.savefig(f, dpi=60); plt.close(fig)


def draw_main(f, X, title):
    """X: (row name, [(difference, low, high) as is, matched])."""
    plt, _ = _plt(); fig, ax = plt.subplots(figsize=(10, .42 * len(X) + 1.6)); y = np.arange(len(X))[::-1]
    for k, (c, n) in enumerate(((INK2, "as is"), (BLUE, "matched on position, gap and length"))):
        v = np.array([r[1][k] for r in X]); ax.hlines(y + .13 - .26 * k, v[:, 1], v[:, 2], color=c, lw=1.6); ax.plot(v[:, 0], y + .13 - .26 * k, "o", color=c, ms=5, label=n)
    ax.axvline(0, color=INK, lw=.8); ax.set_yticks(y, [r[0] for r in X], fontsize=8); ax.grid(axis="x", color="#e1e0d9", lw=.6); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2); fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(f, dpi=85); plt.close(fig)


# ---------------------------------------------------------------- run
def run(cfg, workers, reuse=None):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); od = out_dir(cfg, "reports", "path", "overlap"); s4, tu = od.parent / "step4", od.parent / "turning"; checks = []
    def same(name, ok):
        checks.append(name); assert ok, f"not reproduced: {name}"
    # ---- segments, exactly as in the turning test
    D = S3.Data(cfg); G0 = D.cuts[M, L]; q = G0.play.to_numpy(); u = data.game_units(cfg).set_index("unit_id").reindex(D.ids); g, Xg = S6.table(D.F, D.off, q, G0.i0.to_numpy(), G0.i1.to_numpy(), D.h); g = g.assign(id=D.ids[q], nfl=u.nfl_id.to_numpy()[q].astype(int), g=D.g[q], player=D.player[q])
    v = json.loads((od.parent / "step2" / "settings.json").read_text())[f"{M}, {L}"]; reps = data.drill_reps(cfg); reps["drill"] = reps.drill_name.replace(S6.MERGE); dt = data.drill_trajectories(reps, cfg); assert_dev(dt); dt = {x["id"]: dict(x, k=np.arange(len(x["x"]))) for x in dt}; ids = reps.rep_id.to_numpy(); gt = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); assert_dev(gt); gt = {x["id"]: x for x in gt}
    with Pool(workers) as pool:
        cut = pool.map(S6.w_cut, [(dt[i], v) for i in ids], chunksize=50); thr = np.array(pool.map(w_throw, [(gt[i], D.throw[k]) for k, i in enumerate(D.ids)], chunksize=100))
    n = np.array([len(c[2]) - 1 for c in cut]); play = np.repeat(np.arange(len(cut)), n); hc = np.array([c[1] for c in cut]); Fc, offc = np.concatenate([q[0] for q in cut]), np.r_[0, np.cumsum([len(q[0]) for q in cut])]; c, Xc = S6.table(Fc, offc, play, np.concatenate([q[2][:-1] for q in cut]), np.concatenate([q[2][1:] for q in cut]), hc); r = reps.iloc[play].reset_index(drop=True); c = c.assign(id=r.rep_id, nfl=r.nfl_id, g=r.pos_group, drill=r.drill)
    fin, fk = np.flatnonzero(~g["last"] & (g.g != "LB")), np.flatnonzero(~c["last"] & (c.g != "LB")); gp, gg = g.player.to_numpy()[fin], g.g.to_numpy()[fin].astype(str); W = group_weights(gg); say("segments")
    # ---- types
    z = np.load(tu / "average_shapes.npz"); TY = {A: np.load(s4 / "average_shapes.npz")[f"{M}|{L}|4%"], C: z["version_3"], B: z["version_3_at_1s_detail"]}; TY[E] = TY[A]; near = {A: T.nearest, B: R.nearest, C: R.nearest, E: R.nearest}; NT = {k: len(x) for k, x in TY.items()}; assert (NT[A], NT[B], NT[C]) == (181, 124, 112)
    up, first = np.unique(D.player, return_index=True); ug = D.g[first]; ok = ug != "LB"; rng = np.random.default_rng(4); half = [up[ok][TS.halves(up[ok], ug[ok], rng)] for _ in range(S5.REPS)]; rows = [m for h in half for m in (np.isin(gp, h), ~np.isin(gp, h))]; nfl_of = u.nfl_id.to_numpy()[first].astype(int); made = [nfl_of[np.unique(gp[m])] for m in rows]; keep = od / "half_and_start_types.npz"
    if not keep.exists():
        with Pool(workers, initializer=_init, initargs=({"types": {"real": (Xg[fin], gg)}},)) as pool:
            jobs = [(k, "real", None, s, None) for k in ("cur", "rot") for s in U.STARTS] + [(k, "real", m, 1 + i // 2, None) for k in ("cur", "rot") for i, m in enumerate(rows)]; o = pool.map(w_make, jobs, chunksize=1); ns = len(U.STARTS); h1, h3 = o[2 * ns:2 * ns + 10], o[2 * ns + 10:]
            hold = [U.holding(T.nearest(Xg[fin][m], x)[0], group_weights(gg[m]), len(x)) for m, x in zip(rows, h1)]; o2 = pool.map(w_make, [("rot", "real", None, s, (18, len(o[ns + i]))) for i, s in enumerate(U.STARTS)] + [("rot", "real", m, 1 + i // 2, (hold[i], len(h3[i]))) for i, m in enumerate(rows)], chunksize=1)
        np.savez_compressed(keep, **{f"start|{k}|{i}": x for k, l in ((A, o[:ns]), (C, o[ns:2 * ns]), (B, o2[:ns])) for i, x in enumerate(l)}, **{f"half|{k}|{i}": x for k, l in ((A, h1), (C, h3), (B, o2[ns:])) for i, x in enumerate(l)}); say("half-player types and other random starts made")
    z = np.load(keep); HV = {k: [z[f"half|{k}|{i}"] for i in range(10)] for k in (A, B, C)}; SV = {k: [z[f"start|{k}|{i}"] for i in range(len(U.STARTS))] for k in (A, B, C)}; HV[E] = HV[A]
    sg, sc = ({k: near[k](X, TY[k]) for k in TY} for X in (Xg, Xc)); lab = {k: sg[k][0][fin] for k in TY}; labc = {k: sc[k][0][fk] for k in TY}
    # ---- everything saved must come out the same
    pg, pc = pd.read_parquet(tu / "game_segments.parquet"), pd.read_parquet(tu / "combine_segments.parquet")
    for nm, p, s, i, X, nfl in (("games", pg, sg, fin, Xg, g.nfl.to_numpy()), ("combine", pc, sc, fk, Xc, c.nfl.to_numpy())):
        same(f"types and gaps in {nm} (181, re-sorted, 112)", all((s[k][0][i] + 1 == p[t].to_numpy()).all() and np.allclose(s[k][2][i], p[e]) for k, t, e in ((A, "t1", "gap1"), (E, "t2", "gap2"), (C, "t3", "gap3")))); same(f"fit with the half-player types, {nm}", all(np.allclose(U.fit_sets(X[i], nfl[i], list(zip(HV[k], made)), k != A)["in"], p[t]) for k, t in ((A, "in1"), (E, "in2"), (C, "in3"))))
    tree = R.Slicer(Xg[fin], W); leaf = {C: tree.grow(LIMIT), B: tree.grow(LIMIT, NT[B])}; order = {k: [l[i] for i in np.argsort(-np.array([tree.w[tree.nodes[p][0]].sum() for p in l]), kind="stable")] for k, l in leaf.items()}
    same("the 112 and the 124 types, made again", all(np.allclose(R.flat(np.array([tree.nodes[p][1] for p in order[k]])), TY[k]) for k in (B, C)))
    rep = (tu / "report.md").read_text(); col = {k: x.strip() for k, x in zip(("", *U.V), next(l for l in rep.splitlines() if l.startswith("| types holding 90%")).split("|")[1:])}; hold = {k: U.holding(lab[k], W, NT[k]) for k in TY}; same("types holding 90% (turning report)", all(int(col[a]) == hold[k] for a, k in ((U.V[0], A), (U.V[1], E), (U.V[2], C), (U.V[5], B))))
    by = {k: [near[k](Xg[fin], x)[0] for x in HV[k]] for k in TY}; ari = {k: [U.alike(by[k][2 * i], by[k][2 * i + 1], gg)[0] for i in range(5)] for k in TY}; avg = next(l for l in rep[rep.index("### Types made from two halves"):].splitlines() if l.startswith("| average")); avg = dict(zip(U.V, [float(x) for x in avg.split("|")[2:-1]])); same("match between two halves of the players (turning report)", all(f"{np.mean(ari[k]):.2f}" == f"{avg[a]:.2f}" for a, k in ((U.V[0], A), (U.V[1], E), (U.V[2], C), (U.V[5], B)))); say("everything saved reproduced")
    # ---- facts per segment
    gf, cf = g.iloc[fin].reset_index(drop=True), c.iloc[fk].reset_index(drop=True); pu = np.unique(np.r_[c.nfl, g.nfl]); npl = {k: np.array([len(np.unique(gp[lab[k] == t])) for t in range(NT[k])]) for k in TY}; tiny = {k: x < S5.TINY for k, x in npl.items()}; nseg = {k: np.bincount(lab[k], minlength=NT[k]) for k in TY}; nm_ = lambda k, t: f"{t + 1}{'t' if tiny[k][t] else ''}"
    for t, X, i in ((gf, Xg, fin), (cf, Xc, fk)):
        P = R.cx(X[i]); d = P[:, -1]; s = np.clip((P * d.conj()[:, None]).real / np.maximum(np.abs(d) ** 2, 1e-12)[:, None], 0, 1); far = np.abs(P - s * d[:, None]).argmax(1) / (N_PT - 1); t["where"] = 100 * far; t["unclear"] = (t.bend < .02) | t.closed; t["p"] = np.searchsorted(pu, t.nfl); t["Bend"] = 100 * t.bend
    near2 = {}
    for k in TY:                                            # gap to its own type / gap to the closest other type, both with the best rotation
        Q = S5.gaps(Xg[fin], TY[k], True); r = np.arange(len(fin)); own = Q[r, lab[k]].copy(); Q[r, lab[k]] = np.inf; near2[k] = own / Q.min(1)
    def draws(pl, pos, seed, n=DRAWS):                       # players drawn within position
        rng = np.random.default_rng([20261222, seed]); m = int(pl.max()) + 1; out = np.ones((n + 1, m)); out[1:] = 0
        for k in np.unique(pos):
            uu = np.unique(pl[pos == k]); out[1:] += np.array([np.bincount(rng.choice(uu, len(uu)), minlength=m) for _ in range(n)])
        return out
    cntg = draws(gp, gg, 1); ci = lambda d, f="+.1f": S6.ci(np.asarray(d), f)
    out = ["# How the 181, 124 and 112 types sort the same segments", "", "<!-- SUMMARY -->", ""]; t_ = md
    # ---------------------------------------------------------------- part A
    PA = []; csv = []; wt = []; whole = {}; draw = []
    for a, b in ((A, B), (B, A), (A, C), (C, A), (C, B), (B, C)):
        for dom, la, lb in (("games", lab[a], lab[b]), ("combine", labc[a], labc[b])):
            K = np.zeros((NT[a], NT[b]), int); np.add.at(K, (la, lb), 1); s = K.sum(1); i = np.flatnonzero(s); S = K[i] / s[i][:, None]; srt = np.sort(S, 1)[:, ::-1]; top, n90 = srt[:, 0], (np.cumsum(srt, 1) < .9 - 1e-9).sum(1) + 1
            if dom == "games":
                whole[a, b] = (top, s[i]); KG = K
            m = 100 * np.quantile(top, [.25, .5, .75]); o = np.argsort(top); cw = np.cumsum(s[i][o]) / s.sum(); ws = [100 * top[o][np.searchsorted(cw, p)] for p in (.25, .5, .75)]
            PA.append({"from": a, "to": b, "segments of": dom, "types used": len(i), "largest share, by type (25% / middle / 75%)": " / ".join(f"{x:.0f}" for x in m), "largest share, by segment": " / ".join(f"{x:.0f}" for x in ws), "segments in their type's largest share %": 100 * (top * s[i]).sum() / s.sum(), "types to hold 90%, middle by segment": int(n90[np.argsort(n90)][np.searchsorted(np.cumsum(s[i][np.argsort(n90)]) / s.sum(), .5)])})
            for t, tp, k9 in zip(i, top, n90):
                w = np.argsort(-K[t], kind="stable")[:5]; csv.append({"from": a, "to": b, "segments of": dom, "type": t + 1, "tiny": tiny[a][t], "segments": s[t], "largest to": w[0] + 1, "largest to is tiny": tiny[b][w[0]], "largest share %": 100 * tp, "types to hold 90%": k9, "next largest": ", ".join(f"{x + 1} ({100 * K[t, x] / s[t]:.0f}%)" for x in w[1:] if K[t, x])})
            x, y = np.nonzero(K); wt.append(pd.DataFrame({"from": a, "to": b, "segments of": dom, "type": x + 1, "tiny": tiny[a][x], "lands in": y + 1, "lands in tiny": tiny[b][y], "segments": K[x, y], "share %": 100 * K[x, y] / s[x]}))
    pd.DataFrame(csv).to_csv(od / "where_types_go.csv", index=False); pd.concat(wt).to_csv(od / "overlap_full.csv", index=False); draw_whole(od / "how_whole.png", whole)
    big = lambda k: np.argsort(-np.bincount(lab[k], W, minlength=NT[k]), kind="stable")[:hold[k]]; tot = lambda k: np.bincount(lab[k], minlength=NT[k])
    def seriate(a, b):
        i, j = big(a), big(b); Q = np.concatenate([TY[a][i], TY[b][j]]); G = S5.gaps(Q, Q, True); np.fill_diagonal(G, 0); G = (G + G.T) / 2; y = squareform(G, checks=False); o = leaves_list(optimal_leaf_ordering(linkage(y, "average"), y)); return i[o[o < len(i)]], j[o[o >= len(i)] - len(i)]
    for a, b in COMPS:
        i, j = seriate(a, b); K = np.zeros((NT[a], NT[b])); np.add.at(K, (lab[a], lab[b]), 1); lb_ = lambda k, x: [f"{nm_(k, t)}  ({nseg[k][t]:,})" for t in x]
        draw.append((draw_overlap, (od / f"overlap_{a}_{b}.png", f"Where segments go, types holding 90% of segments (similar types side by side). Numbers = % of the row; under 5% not written", [(f"{a} to {b}: % of each {a} type", lb_(a, i), lb_(b, j), (K / K.sum(1)[:, None])[np.ix_(i, j)], f"types of the {a} (segments)", f"types of the {b}"), (f"{b} to {a}: % of each {b} type", lb_(b, j), lb_(a, i), (K / np.maximum(K.sum(0), 1)).T[np.ix_(j, i)], f"types of the {b} (segments)", f"types of the {a}")])))
    # the groups split on the way from 112 to 124
    gone = [p for p in order[C] if p not in order[B]]; SP = []; SM = []; spl_rows = []; par = np.array([next((order[C].index(p) for p in order[C] if q_.startswith(p)), -1) for q_ in order[B]]); assert (par >= 0).all(); inside = par[lab[B]] == lab[C]; move = {"segments": len(fin), "in a piece of the same group %": 100 * inside.mean(), "in another type %": 100 * (~inside).mean()}
    split_t = np.array([order[C].index(p) for p in gone]); from_split = np.isin(lab[C], split_t); newt = np.isin(par[lab[B]], split_t)
    MV = pd.DataFrame([{"where in the 112": n_, "segments": int(m.sum()), "stays inside the same group %": 100 * inside[m].mean(), "moves to another group %": 100 * (~inside[m]).mean(), "of those, to a new piece %": 100 * newt[m & ~inside].mean() if (m & ~inside).any() else np.nan} for n_, m in (("one of the 4 split groups", from_split), ("a group left alone", ~from_split), ("all", np.ones(len(fin), bool)))])
    for p in gone:
        kids = [q_ for q_ in order[B] if q_.startswith(p)]; m0 = tree.nodes[p][0]; pc_ = np.full(len(fin), -1)
        for k, q_ in enumerate(kids):
            i = tree.nodes[q_][0]; pc_[i] = k; f = gf.iloc[i]; cl = f[~f.unclear]; sh = f.g.value_counts(normalize=True)
            SP.append({"112 type": order[C].index(p) + 1, "124 type": nm_(B, order[B].index(q_)), "segments": len(i), "yd, middle": f.yd.median(), "lost to bending %, middle": f.Bend.median(), "farthest point at %, middle": cl["where"].median(), **{x: 100 * sh.get(x, 0) for x in POS}})
        i = m0; f = gf.iloc[i]; k = pc_[i]; cl = ~f.unclear.to_numpy(); SM.append({"112 type": order[C].index(p) + 1, "pieces": len(kids), "segments": len(i), "length": 100 * O.explained(k, y=np.log(f.yd.to_numpy())), "lost to bending": 100 * O.explained(k, y=f.Bend.to_numpy()), "farthest point": 100 * O.explained(k[cl], y=f["where"].to_numpy()[cl]), "position": 100 * O.explained(k, code=pd.factorize(f.g)[0])}); spl_rows.append((p, kids))
    say("part A")
    # ---------------------------------------------------------------- part B
    def share(la, lb):
        """Kept share and chance, positions equal, both directions; pairs together and ARI."""
        (k1, c1), (k2, c2) = O.kept(la, lb, W), O.kept(lb, la, W); f = lambda k, w=W: 100 * np.nansum(k * w) / w[np.isfinite(k)].sum(); return [f(k1), f(c1), f(k2), f(c2), U.alike(la, lb, gg)[0]]
    HD = ("kept from first to second %", "by chance %", "kept from second to first %", "by chance % ", "match (1 = the same)"); Bt = lambda n_, v: {"": n_, **dict(zip(HD, v))}; stl = {k: [near[k](Xg[fin], x)[0] for x in SV[k]] for k in (A, B, C)}; BY = [Bt(f"{a} to {b}", share(lab[a], lab[b])) for a, b in ((A, B), (A, C), (C, B), (A, E), (E, B), (E, C))]
    YS = []
    for k in (A, B, C):
        q_ = np.array([share(lab[k], x) for x in stl[k]]); YS.append({"": f"{k} with itself, other random starts ({', '.join(str(len(x)) for x in SV[k])} types)", **{h: f"{q_[:, i].mean():.{2 if i == 4 else 1}f} ({q_[:, i].min():.{2 if i == 4 else 1}f} to {q_[:, i].max():.{2 if i == 4 else 1}f})" for i, h in enumerate(HD)}})
    FACT = {"length, yd": ("yd", [0, 1.5, 3, 6, 10, np.inf]), "lost to bending, %": ("Bend", [0, 2, 5, 10, 20, 100.1]), "farthest point, % along the segment": ("where", [0, 30, 50, 70, 80, 90, 100.1]), "position": ("g", None)}; BT = []; third = lambda x: np.minimum(np.searchsorted(np.quantile(x, [1 / 3, 2 / 3]), x, "right"), 2); MF = []; one = {}
    for a, b in ((A, B), (A, C), (C, B)):
        k1, c1 = O.kept(lab[a], lab[b], W); k2, c2 = O.kept(lab[b], lab[a], W); one[a, b] = (k1, k2)
        def line(what, group, m):
            f = lambda k: 100 * np.nansum(k[m] * W[m]) / W[m][np.isfinite(k[m])].sum() if np.isfinite(k[m]).any() else np.nan
            BT.append({"from": a, "to": b, "by": what, "group": group, "segments": int(m.sum()), "kept, there %": f(k1), "by chance %": f(c1), "kept, back %": f(k2), "by chance % ": f(c2)})
        for what, (col_, bins) in FACT.items():
            x = gf[col_].to_numpy()
            if bins is None:
                [line(what, k, x == k) for k in POS]; continue
            uc = gf.unclear.to_numpy() if col_ == "where" else np.zeros(len(x), bool)
            [line(what, f"{lo:g} to {hi:g}" if hi < 100.05 else f"{lo:g} and more", (x >= lo) & (x < hi) & ~uc) for lo, hi in zip(bins[:-1], bins[1:])]
            if uc.any():
                line(what, "almost straight, or ends within 0.5 yd of its start", uc)
        for k in (a, b):
            r = near2[k]; [line(f"closeness to a second type in the {k}: own gap / next gap", n_, m) for n_, m in (("under 0.5", r < .5), ("0.5 to 0.8", (r >= .5) & (r < .8)), ("0.8 to 1", (r >= .8) & (r <= 1)), ("over 1 (another type is closer)", r > 1))]
        # each factor with the others held fixed
        w3 = third(gf["where"].to_numpy()); w3 = np.where(gf.unclear, 3, w3); fx = {"length": third(gf.yd.to_numpy()), "lost to bending": third(gf.Bend.to_numpy()), "farthest point": w3, f"closeness to a second type, {a}": third(near2[a]), f"closeness to a second type, {b}": third(near2[b]), "position": pd.factorize(gf.g)[0]}
        for f_, x in fx.items():
            oth = np.unique(np.column_stack([y for h, y in fx.items() if h != f_]), axis=0, return_inverse=True)[1].ravel()
            for lv in ([("highest against lowest third", x == 2, x == 0)] if f_ != "position" else [(f"{p} against the rest", gg == p, gg != p) for p in POS]):
                row = {"from": a, "to": b, "factor": f_, "compared": lv[0]}
                for t, k in (("there", k1), ("back", k2)):
                    m = np.flatnonzero((lv[1] | lv[2]) & np.isfinite(k)); y = 100 * k[m]; h = lv[1][m]; d, used = O.matched_diff(y, h, oth[m], int(oth.max()) + 1, gp[m], cntg); d0, _ = O.matched_diff(y, h, np.zeros(len(m), int), 1, gp[m], cntg); row |= {f"kept {t}, all": ci(d0), f"kept {t}, others held fixed": ci(d), f"segments used {t} %": 100 * used / len(m)}
                MF.append(row)
    BT, MF = pd.DataFrame(BT), pd.DataFrame(MF); BT.to_csv(od / "kept_by_group.csv", index=False); say("part B")
    # ---------------------------------------------------------------- part C
    three = lambda l: np.array([l[A], l[B], l[C]]); k, n, pl, ok = O.cores(three(lab), gp); inc = ok[k]; ws = lambda m: 100 * W[m].sum()
    def corestat(l, name):
        k, n, pl, ok = O.cores(l, gp); inc = ok[k]; cw = np.bincount(k, W); cov = [np.mean(100 * (n[k] / np.bincount(x)[x])) for x in l]
        return {"": name, "cores": int(ok.sum()), "segments in them %": 100 * W[inc].sum(), "cores holding 90% of segments": int(np.searchsorted(np.cumsum(np.sort(cw)[::-1]), .9) + 1), "largest core, segments": int(n[0]), **{f"share of its {x} type %": v for x, v in zip((A, B, C), cov)}, **{p: 100 * inc[gg == p].mean() for p in POS}}
    rng = np.random.default_rng(20261222); CR = [corestat(three(lab), "the three versions")]; both_ = lambda f, name: CR.append({"": name, **{k_: v for k_, v in pd.DataFrame([f() for _ in range(CHANCE)]).drop(columns="").mean().items()}})
    both_(lambda: corestat(np.array([O.shuffle_in(lab[x], gg, rng) for x in (A, B, C)]), ""), "all three shuffled"); both_(lambda: corestat(np.array([O.shuffle_in(lab[A], gg, rng), lab[B], lab[C]]), ""), "only the 181 shuffled")
    rnd = lambda m: R.nearest(Xg[fin], Xg[fin][rng.choice(len(fin), m, p=W, replace=False)])[0]; both_(lambda: corestat(np.array([rnd(NT[A]), rnd(NT[B]), rnd(NT[C])]), ""), "arbitrary slices, same number of types")
    CR = pd.DataFrame(CR); allp = {x: 100 * np.nansum(O.kept(lab[x], k, W)[0] * W) for x in (A, B, C)}; IN = []
    for what, col_, bins in (("length, yd", "yd", [0, 1.5, 3, 6, np.inf]), ("lost to bending, %", "Bend", [0, 2, 5, 10, 20, 100.1]), ("position", "g", None)):
        x = gf[col_].to_numpy(); it = [(p, x == p) for p in POS] if bins is None else [(f"{lo:g} to {hi:g}" if hi < 100.05 else f"{lo:g} and more", (x >= lo) & (x < hi)) for lo, hi in zip(bins[:-1], bins[1:])]
        IN += [{"by": what, "group": n_, "segments": int(m.sum()), "outside the cores": int((m & ~inc).sum()), "outside %": 100 * (~inc[m]).mean(), "share of all outside %": 100 * (m & ~inc).sum() / (~inc).sum()} for n_, m in it]
    top10 = [{"core": i + 1, "181 type": nm_(A, lab[A][k == i][0]), "124 type": nm_(B, lab[B][k == i][0]), "112 type": nm_(C, lab[C][k == i][0]), "segments": int(n[i]), "players": int(pl[i]), "share of the 181 type %": 100 * n[i] / nseg[A][lab[A][k == i][0]], "of the 124 type %": 100 * n[i] / nseg[B][lab[B][k == i][0]], "of the 112 type %": 100 * n[i] / nseg[C][lab[C][k == i][0]], "yd, middle": gf.yd[k == i].median()} for i in range(10)]
    pd.DataFrame({"core": np.arange(len(n)) + 1, "10 or more players": ok, "segments": n, "players": pl, **{x: [lab[x][j] + 1 for j in np.unique(k, return_index=True)[1]] for x in (A, B, C)}}).to_csv(od / "cores.csv", index=False); HC = []
    for s in range(5):
        tr = [O.cores(np.array([by[x][2 * s + h] for x in (A, B, C)]), gp) for h in (0, 1)]; cv = []
        for h in (0, 1):
            kk = tr[h][0]; m = rows[2 * s + h]; pl_ = np.bincount(np.unique(np.c_[kk[m], gp[m]], axis=0)[:, 0], minlength=kk.max() + 1); good = pl_ >= 10; f = lambda q_: 100 * (W[q_] * good[kk[q_]]).sum() / W[q_].sum(); cv.append((good.sum(), f(m), f(~m)))
        a_ = U.alike(tr[0][0], tr[1][0], gg); cv = np.mean(cv, 0); HC.append({"split": s + 1, "match of the cores": a_[0], "pairs kept together %": a_[1], "by chance %": a_[2], **{f"match of the {x}": ari[x][s] for x in (A, B, C)}, "cores with 10+ players in a half": cv[0], "own half's segments in them %": cv[1], "other half's segments in them %": cv[2]})
    HC = pd.DataFrame(HC); HC = pd.concat([HC.astype({"split": str}), pd.DataFrame([{"split": "average", **HC.iloc[:, 1:].mean()}])], ignore_index=True); say("part C")
    # ---------------------------------------------------------------- part D, pairs
    def joined(F, off, h, t, i):
        p = t.play.to_numpy()[i]; X, _, _ = S3.shapes(F, off, p, t.i0.to_numpy()[i], t.i1.to_numpy()[i + 1], S3.N_JOIN, ST.closed_yd); return R.cx(X / ((t.i1.to_numpy()[i + 1] - t.i0.to_numpy()[i]) * h[p])[:, None])
    assert (g.play.to_numpy()[fin + 1] == g.play.to_numpy()[fin]).all() and (c.play.to_numpy()[fk + 1] == c.play.to_numpy()[fk]).all()
    route = pd.factorize(D.route)[0]; rc = np.where(g.i1.to_numpy() * D.h[q] <= thr[q] + 1e-6, route[q], -1)[fin]; rc = np.where(np.isin(gg, ("WR", "TE")), rc, -1); nrep = reps[reps.pos_group != "LB"].drill.value_counts(); npos = reps.groupby(["pos_group", "drill"]).size(); okd = np.array([nrep.get(d, 0) >= S6.MIN_REPS and npos.get((p, d), 0) >= S6.MIN_POS for p, d in zip(cf.g, cf.drill)]); dc = np.where(okd, pd.factorize(cf.drill)[0], -1)
    facts = {"games": dict(g=gg, pl=gp, play=D.game[gf.play.to_numpy()], yd=gf.yd.to_numpy(), Z=R.cx(Xg[fin]), Zn=R.cx(Xg[fin + 1]), Zj=joined(D.F, D.off, D.h, g, fin), ynext=g.yd.to_numpy()[fin + 1], nlast=g["last"].to_numpy()[fin + 1], code=rc, nfl=gf.nfl.to_numpy()), "combine": dict(g=cf.g.to_numpy().astype(str), pl=pd.factorize(cf.nfl)[0], play=cf.play.to_numpy(), yd=cf.yd.to_numpy(), Z=R.cx(Xc[fk]), Zn=R.cx(Xc[fk + 1]), Zj=joined(Fc, offc, hc, c, fk), ynext=c.yd.to_numpy()[fk + 1], nlast=c["last"].to_numpy()[fk + 1], code=dc, nfl=cf.nfl.to_numpy())}
    PP = {}; hl = {"games": by, "combine": {x: [near[x](Xc[fk], y)[0] for y in HV[x]] for x in (A, B, C)}}; sv = {"games": lab, "combine": labc}
    for dom, f in facts.items():
        for p in POS:
            m = f["g"] == p; uu, pl_ = np.unique(f["pl"][m], return_inverse=True); PP[dom, p] = {**{x: f[x][m] for x in ("play", "yd", "Z", "Zn", "Zj", "ynext", "nlast", "code")}, "pl": pl_.ravel(), "cnt": draws(pl_.ravel(), f["g"][m], 2 + POS.index(p) + 10 * (dom == "combine")), "held": {"saved": np.ones(m.sum(), bool), **{s: ~np.isin(f["nfl"][m], made[s]) for s in range(10)}}, "lab": {x: {"saved": sv[dom][x][m], **{s: hl[dom][x][s][m] for s in range(10)}} for x in (A, B, C)}}
    jobs = sorted([(d, p, s) for d, p in PP for s in ("saved", *range(10))], key=lambda j: -(PP[j[:2]]["held"][j[2]].sum() ** 2)); say("pairs ready")
    GR = []; sd = 0
    for tgt in (B, C):                                      # type by type
        K = np.zeros((NT[A], NT[tgt]), int); np.add.at(K, (lab[A], lab[tgt]), 1); most = K.max(1) >= .5 * K.sum(1)
        for t in range(NT[tgt]):
            for fam in (f"181 types that mostly go to one {tgt} type", f"all 181 pieces of a {tgt} type"):
                src = [x for x in np.flatnonzero(K[:, t]) if (fam[:3] == "all" or (most[x] and K[x].argmax() == t)) and len(np.unique(gp[(lab[A] == x) & (lab[tgt] == t)])) >= PIECE_PL]
                if len(src) >= 2:
                    for dom in ("games", "combine"):
                        l1, l2 = sv[dom][A], sv[dom][tgt]; m = np.flatnonzero((l2 == t) & np.isin(l1, src)); f = facts[dom]; cd = f["code"][m]; o_ = {"route, WR": (cd >= 0) & (f["g"][m] == "WR"), "route, TE": (cd >= 0) & (f["g"][m] == "TE")} if dom == "games" else {"drill": cd >= 0}
                        GR.append(({"family": fam, "segments of": dom, f"type": t + 1, "181 types": ", ".join(str(x + 1) for x in src)}, np.searchsorted(src, l1[m]), {x: f[x][m] for x in ("g", "pl", "yd", "ynext", "nlast", "Zn")} | {"code": cd, "out": o_}, sd)); sd += 1
    GR = [x for x in GR if len(x[1])]
    old = pickle.loads(Path(reuse).read_bytes()) if reuse and Path(reuse).exists() else None
    with Pool(workers, initializer=_init, initargs=({"pairs": PP},)) as pool:
        w3 = [pool.apply_async(f, (a_,)) for f, a_ in draw]
        if old is None:
            w1 = pool.map_async(w_pairs, jobs, chunksize=1); TB = pd.DataFrame([r for x in pool.map(w_group, sorted(GR, key=lambda x: -len(x[1])), chunksize=1) for r in x]); say("type by type"); Q = add_up(w1.get()); old = (TB, Q)
            if reuse:
                Path(reuse).write_bytes(pickle.dumps(old))
        [x.get() for x in w3]
    TB, Q = old; say("pairs")
    # ---- tables from the sums
    def ratio(dom, held, comp, name, what, w, col_):
        """draws x 4 groups for each position with pairs; positions averaged."""
        ps = {}
        for p in POS:
            o = Q.get((dom, p, held, comp, name))
            if o is not None:
                x = o[what][w][:, :, col_]
                with np.errstate(invalid="ignore", divide="ignore"):
                    ps[p] = x[..., 0] / x[..., 1]
        return ps
    MS = [("same", 0, "same"), *[(k, j, n_) for k in KINDS for j, n_ in ((0, "gap between next segments, %"), (1, "difference in next length, yd"), (2, "joined gap, %"))]]; main = []; fig = {}
    for dom in ("games", "combine"):
        for held in (True, False):
            for key, (ga, gb) in {**COMPS, **SCALE}.items():
                comp = key[0] if key in SCALE else key; GN = {O.BOTH: "together in both", O.FIRST: f"only in the {comp[0]}", O.SECOND: f"only in the {comp[1]}", O.NEITHER: "in neither"}
                for name, j, lbl in MS:
                    for w, wn in enumerate(("pairs", "segments")):
                        for what in ("plain", "matched"):
                            if lbl.startswith("joined") and what == "plain":
                                continue
                            ps = ratio(dom, held, key, name, what, w, j)
                            def put(who, V, use):
                                d = V[:, ga] - V[:, gb]; nn = sum(np.array(Q[dom, p, held, key, name]["n" if what == "plain" else "n_matched"]) for p in use); np_ = sum(np.array(Q[dom, p, held, key, name]["players" if what == "plain" else "players_matched"]) for p in use); ds = sum(np.array(Q[dom, p, held, key, name]["distinct"]) for p in use)[0 if what == "plain" else 2:]
                                main.append({"segments of": dom, "types from other players": held, "comparison": f"{comp[0]} against {comp[1]}" + (", together in both against neither" if key in SCALE else ""), "outcome": {"same": "same route" if dom == "games" else "same drill"}.get(name, name + ": " + lbl), "position": who, "every ... equal": wn, "version": "as is" if what == "plain" else "matched", **{GN[x]: V[0, x] for x in range(4)}, "a": GN[ga], "b": GN[gb], "difference": d[0], "low": np.nanquantile(d[1:], .025), "high": np.nanquantile(d[1:], .975), "pair tests a": nn[ga], "pair tests b": nn[gb], "distinct pairs a": ds[0], "distinct pairs b": ds[1], "players a": np_[ga], "players b": np_[gb]})
                            good = [p for p in ps if np.isfinite(ps[p][0, [ga, gb]]).all()]; [put(p, ps[p], [p]) for p in good]
                            if good and not (dom == "games" and name == "same"):
                                with np.errstate(invalid="ignore"):
                                    put("all, positions equal", np.nanmean([ps[p] for p in good], 0), good)
    main = pd.DataFrame(main); main.to_csv(od / "pairs_all.csv", index=False)
    BAL = []; UN = []
    for dom in ("games", "combine"):
        for comp, (ga, gb) in COMPS.items():
            r = {"segments of": dom, "comparison": f"{comp[0]} against {comp[1]}"}
            for what in ("plain", "matched"):
                for j, n_ in ((3, "gap, %"), (4, "length, yd")):
                    ps = [ratio(dom, True, comp, KINDS[k], what, 0, j) for k in range(3)]; V = np.nanmean([x[p][0] for x in ps for p in x], 0); r[f"{n_}, {'as is' if what == 'plain' else 'matched'}"] = f"{V[ga]:.2f} / {V[gb]:.2f}"
            BAL.append(r)
            for h, z_ in (("a", ga), ("b", gb)):
                o = {p: Q[dom, p, True, comp, "match"] for p in POS}; no, ye = (np.concatenate([o[p][h, t] for p in POS]) for t in (False, True)); f = lambda x, j: " / ".join(f"{v_:.1f}" for v_ in np.quantile(x[:, j], [.1, .5, .9])) if len(x) else "-"; t_un = sum(len(o[p][h, False]) for p in POS)
                UN.append({"segments of": dom, "comparison": f"{comp[0]} against {comp[1]}", "pairs": {O.BOTH: "together in both", O.FIRST: f"only in the {comp[0]}", O.SECOND: f"only in the {comp[1]}"}[z_], "pair tests": len(no) + len(ye), "no match %": 100 * len(no) / (len(no) + len(ye)), "gap %, no match (10% / middle / 90%)": f(no, 0), "gap %, matched": f(ye, 0), "yd, no match": f(no, 1), "yd, matched": f(ye, 1), "no match, by position %": ", ".join(f"{p} {100 * len(o[p][h, False]) / max(len(o[p][h, False]) + len(o[p][h, True]), 1):.0f}" for p in POS)})
    BAL, UN = pd.DataFrame(BAL), pd.DataFrame(UN)
    def mt(dom, comp, ver, outs, held=True, w="pairs"):
        m = main[(main["segments of"] == dom) & (main.comparison == comp) & (main.version == ver) & (main["types from other players"] == held) & (main["every ... equal"] == w)]; rows_ = []
        for o in outs:
            for _, r in m[(m.outcome == o) & (m.position.isin(["WR", "TE"]) if o == "same route" else m.position == "all, positions equal")].iterrows():
                gs = [x for x in ("together in both", f"only in the {comp[:3]}", f"only in the {comp[-3:]}", "in neither")]; rows_.append({"": o + (", %" if o.startswith("same") else "") + (f", {r.position}" if o == "same route" else ""), **{x: r[x] for x in gs}, f"difference (95%)": f"{r.difference:+.2f} ({r.low:+.2f} to {r.high:+.2f})", "pairs tested": f"{int(r['pair tests a']):,} / {int(r['pair tests b']):,}", "different pairs": f"{int(r['distinct pairs a']):,} / {int(r['distinct pairs b']):,}", "players": f"{int(r['players a'])} / {int(r['players b'])}"})
        return pd.DataFrame(rows_)
    def scale(a, b):
        m = main[(main.comparison == f"{a} against {b}, together in both against neither") & main["types from other players"] & (main["every ... equal"] == "pairs") & ~main.outcome.str.contains("joined")]; m = m[m.position.isin(["WR", "TE"]) & (m.outcome == "same route") | (m.position == "all, positions equal")]; f = lambda r: f"{r.difference:+.2f} ({r.low:+.2f} to {r.high:+.2f})"
        return pd.DataFrame([{"segments of": d, "": o + (f", {p}" if o == "same route" else ""), "as is": f(x.loc["as is"]), "matched on position, gap and length": f(x.loc["matched"])} for (d, o, p), x in ((k_, x.set_index("version")) for k_, x in m.groupby(["segments of", "outcome", "position"], sort=False)) if len(x) == 2]).sort_values("segments of", ascending=False, kind="stable")
    nx = [f"{k}: {n_}" for k in KINDS for n_ in ("gap between next segments, %", "difference in next length, yd")]; jo = [f"{k}: joined gap, %" for k in KINDS]
    for a, b in ((A, B), (A, C)):
        cmp_ = f"{a} against {b}"
        for unit, outs, fn in (("points", ["same route", "same drill"], "same"), ("% of length (gaps) or yd (lengths)", nx, "next")):
            X = []
            for dom in ("games", "combine"):
                for o in outs:
                    s = main[(main["segments of"] == dom) & (main.comparison == cmp_) & (main.outcome == o) & main["types from other players"] & (main["every ... equal"] == "pairs")]; s = s[s.position.isin(["WR", "TE"])] if o == "same route" else s[s.position == "all, positions equal"]
                    for p, x in s.groupby("position", sort=False):
                        x = x.set_index("version"); X.append((f"{dom}: {o}" + (f", {p}" if o == "same route" else ""), [tuple(x.loc[v_, ["difference", "low", "high"]].astype(float)) if v_ in x.index else (np.nan,) * 3 for v_ in ("as is", "matched")]))
            if X:
                draw_main(od / f"difference_{fn}_{a}_{b}.png", X, f"Pairs only in the {a} minus pairs only in the {b}, {unit}.\n" + ("Right = the pairs of the 181 match more often" if fn == "same" else "Left = the pairs of the 181 are more alike"))
    TB = TB.sort_values(["family", "segments of", "check", "shuffled within", "type"]); TB.to_csv(od / "type_by_type.csv", index=False); done = TB[TB.p.notna()]
    TS_ = lambda F: pd.DataFrame([{"check": ck, "shuffled within": sw, "groups tested": len(x), "groups left out": int(TB[(TB.family == fa) & (TB["segments of"] == do) & (TB.check == ck) & (TB["shuffled within"] == sw)].p.isna().sum()), "expected by luck": .05 * len(x), "stand out (p < 0.05)": int((x.p < .05).sum()), "explained by the pieces, middle %": x["explained %"].median(), "by shuffled pieces, middle %": x["shuffled %"].median(), "more than shuffled, middle": x["more than shuffled"].median(), "largest": x["more than shuffled"].max()} for fa, do in [F] for (ck, sw), x in done[(done.family == fa) & (done["segments of"] == do)].groupby(["check", "shuffled within"], sort=False)])
    # ---------------------------------------------------------------- drawings
    rng = np.random.default_rng(11); yds = gf.yd.to_numpy(); Zf = R.cx(Xg[fin])
    def up_(k, t):
        m = lab[k] == t; return U.show(TY[k][t][None], np.array([np.median(yds[m]) if m.any() else 1.0]))[0]
    lay = lambda X, ref: R.flat(R.onto(R.cx(X), np.repeat(R.cx(ref)[None], len(X), 0), R.compare(R.cx(X), R.cx(ref)[None])[1][:, 0]))
    def some(i, n):
        i = rng.permutation(i); _, f = np.unique(gp[i], return_index=True); return i[np.sort(f)[:n]]
    def pieces(a, b, how):
        """how 'merge': types of b receiving segments of several a types; 'split': types of a spread over several b types."""
        K = np.zeros((NT[a], NT[b]), int); np.add.at(K, (lab[a], lab[b]), 1); K = K.T if how == "merge" else K; m_, p_ = (b, a) if how == "merge" else (a, b); o = np.argsort(-(K.sum(1) - K.max(1)), kind="stable")[:6]; rows_ = []
        for t in o:
            src = np.argsort(-K[t], kind="stable")[:6]; src = src[K[t, src] > 0]; ref = up_(m_, t); av = lay(TY[p_][src], ref); ex = []
            for r in range(8):
                j = r % len(src); i = some(np.flatnonzero((lab[m_] == t) & (lab[p_] == src[j])), 8); 
                if r // len(src) < len(i):
                    s = i[r // len(src)]; ex.append((j, lay(Xg[fin][[s]], ref)[0], f"{nm_(p_, src[j])}: {gg[s]}, {yds[s]:.1f} yd"))
            rows_.append((f"type {nm_(m_, t)} of the {m_} (dashed): {nseg[m_][t]:,} segments,\nfrom {(K[t] > 0).sum()} types of the {p_}" if how == "merge" else f"type {nm_(m_, t)} of the {m_} (dashed): {nseg[m_][t]:,} segments,\nto {(K[t] > 0).sum()} types of the {p_}", ref, [(f"{nm_(p_, x)}: {K[t, x]:,}", y) for x, y in zip(src, av)], ex))
        return rows_
    D2 = [(draw_pieces, (od / f"merges_{A}_{b}.png", f"The 6 largest merges: types of the {b} with the most segments from outside their largest {A} type. Colors = {A} types (up to 6 shown) and their number of segments", pieces(A, b, "merge"))) for b in (B, C)] + [(draw_pieces, (od / f"splits_{A}_{b}.png", f"The 6 largest splits: types of the {A} with the most segments outside their largest {b} type. Colors = {b} types (up to 6 shown) and their number of segments", pieces(A, b, "split"))) for b in (B, C)]
    rows_ = []
    for p, kids in spl_rows:
        t = order[C].index(p); ref = up_(C, t); kt = [order[B].index(q_) for q_ in kids]; av = lay(TY[B][kt], ref); ex = []
        for r in range(8):
            j = r % len(kids); i = some(tree.nodes[kids[j]][0], 2)
            if r // len(kids) < len(i):
                s = i[r // len(kids)]; ex.append((j, lay(Xg[fin][[s]], ref)[0], f"{nm_(B, kt[j])}: {gg[s]}, {yds[s]:.1f} yd"))
        rows_.append((f"type {t + 1} of the 112 (dashed),\n{len(kids)} pieces", ref, [(f"{nm_(B, x)}: {len(tree.nodes[q_][0]):,}", y) for x, y, q_ in zip(kt, av, kids)], ex))
    D2.append((draw_pieces, (od / "splits_112_124.png", "The 4 groups of the 112 that were split further in the 124. Colors = types of the 124 and their number of segments when split", rows_))); rows_ = []
    for i in range(10):
        m = np.flatnonzero(k == i); av = R.flat(R.kmeans(Zf[m], 1, np.ones(len(m)))[0]); ref = U.show(av, np.array([np.median(yds[m])]))[0]; w = top10[i]; rows_.append((f"core {i + 1}: {w['181 type']} / {w['124 type']} / {w['112 type']}, {len(m):,}", ref, [(lay(Xg[fin][[s]], ref)[0], f"{gg[s]}, {yds[s]:.1f} yd") for s in some(m, 8)]))
    D2.append((S5.draw_rows, (od / "largest_cores.png", "The 10 largest cores: average (orange) and random segments of different players. Title: types in the 181 / 124 / 112, segments", rows_, 8, 1)))
    for dom, t, s, F, off in (("game", g, sg, D.F, D.off), ("combine", c, sc, Fc, offc)):
        rows_ = []; nf = t[~t["last"]].groupby("play").size()
        for p in POS:
            cand = nf.index[(nf >= 2) & (t.drop_duplicates("play").set_index("play").g.reindex(nf.index) == p)]; x = int(rng.choice(cand)); j = np.flatnonzero(t.play == x); P = F[off[x]:off[x + 1]]
            rows_.append((f"{p}, play {t.id.iat[j[0]]}" if dom == "game" else f"{p}, {t.drill.iat[j[0]]}, rep {t.id.iat[j[0]]}", P, [(int(t.i0.iat[y]), int(t.i1.iat[y]), [nm_(v_, s[v_][0][y]) for v_ in (A, B, C)], bool(t["last"].iat[y])) for y in j]))
        D2.append((draw_plays, (od / f"plays_{dom}.png", f"6 random {'game plays' if dom == 'game' else 'combine reps'} with two or more finished segments, one per position. t = tiny type. Gray = last segment. Type numbers of different versions are unrelated. Yards", rows_)))
    with Pool(min(workers, len(D2))) as pool:
        [x.get() for x in [pool.apply_async(f, (a_,)) for f, a_ in D2]]
    pd.DataFrame({"id": gf.id, "i0": gf.i0, "i1": gf.i1, "g": gf.g, "yd": gf.yd, **{f"type {x}": lab[x] + 1 for x in TY}, "core": k + 1, "in a core": inc, **{f"kept {a} to {b} %": 100 * one[a, b][0] for a, b in one}, **{f"kept {b} to {a} %": 100 * one[a, b][1] for a, b in one}}).to_parquet(od / "game_segments.parquet", index=False); say("drawings")
    # ---------------------------------------------------------------- report
    P = pd.DataFrame(PA); fams = [(f"181 types that mostly go to one {x} type", d) for x in (B, C) for d in ("games", "combine")] + [(f"all 181 pieces of a {x} type", d) for x in (B, C) for d in ("games", "combine")]
    out += ["## Where do the segments go?", "", "For each type: the largest share of its segments that lands in one type of the other version. t = tiny type (under 10 players). Quarter points are given by type, and by segment because a few types hold most segments.", "", t_(P), "", "![how whole](how_whole.png)", "", *sum([[f"![{a} and {b}](overlap_{a}_{b}.png)", ""] for a, b in COMPS], []), "### From the 112 to the 124", "", f"{len(gone)} of the 112 groups were split again, into {len(gone) + NT[B] - NT[C]} pieces. The other {NT[C] - len(gone)} were left alone. Afterwards every segment goes to its closest type, which can move it out of its old group:", "", t_(MV), "", "The pieces, as they were when split:", "", t_(pd.DataFrame(SP)), "", "What separates the pieces: how much of the variation in each measure they explain, % (segments almost straight or ending near their start left out for the farthest point):", "", t_(pd.DataFrame(SM)), "",
            "## Why do they move?", "", "Kept = of the segments grouped with a segment in one version, the share still with it in the other. By chance = the share if the two versions were unrelated. Coarse types keep more by default, so read the two together.", "", t_(pd.DataFrame(BY).assign(**{HD[4]: [f"{x[HD[4]]:.2f}" for x in BY]})), "", "The step from 181 to re-sorted changes only the rotation. The step from re-sorted to the 124 or 112 changes the splits, but those exist because of the new rotation, so the steps do not add up to 100%.", "", "Yardstick, average (lowest to highest):", "", t_(pd.DataFrame(YS)), ""]
    for a, b in ((A, B), (A, C), (C, B)):
        out += [f"### {a} to {b}, by kind of segment", "", t_(BT[(BT["from"] == a) & (BT["to"] == b)].drop(columns=["from", "to"])), "", f"### {a} to {b}, one thing at a time", "", "Points of kept share, highest third minus lowest third (closeness: highest = closest to a second type). \"Others held fixed\" compares only segments in the same third of all the other factors and at the same position.", "", t_(MF[(MF["from"] == a) & (MF["to"] == b)].drop(columns=["from", "to"])), ""]
    out += ["## What stays together everywhere?", "", "Core = segments that share a type in the 181, the 124 and the 112. Counted here: cores with 10 or more players. Shares of its types are averages over segments. Chance rows are averages of 20 draws.", "", t_(CR.T.reset_index().set_axis(["", *CR[""]], axis=1).iloc[1:].pipe(lambda x: x.assign(**{c_: [f"{float(v_):.1f}" if "%" in str(n_).replace("90% of", "") or n_ in POS else f"{int(v_):,}" for n_, v_ in zip(x[""], x[c_])] for c_ in x.columns[1:]}))), "", "Of the segments grouped with a segment in one version, the share with it in all three: " + ", ".join(f"{x} {v_:.1f}%" for x, v_ in allp.items()) + ".", "", "### The 10 largest cores", "", t_(pd.DataFrame(top10)), "", "### Which segments are outside?", "", t_(pd.DataFrame(IN)), "", "### Do cores hold up for other players?", "", "Cores built from each half's types, same segments sorted with both. The match of each version alone is beside it.", "", t_(HC, ".2f"), ""]
    for a, b in ((A, B), (A, C)):
        cmp_ = f"{a} against {b}"; out += [f"## Do the differences mean anything? {cmp_}", "", *(["Both have 18 types holding 90% of segments, so this is the fair comparison."] if b == B else ["**Reminder: the 112 is coarser.** 9 of its types hold 90% of segments, against 18 for the 181."]), "", f"Types made from players who are not in the pairs. Pairs: same position, different players and plays, lengths within 10%. Difference = only in the {a} minus only in the {b}. Pair counts are written the same way round.", ""]
        for dom, outs in (("games", ["same route", *nx]), ("combine", ["same drill", *nx])):
            out += [f"### {dom.capitalize()}, as is", "", t_(mt(dom, cmp_, "as is", outs), ".2f"), "", f"### {dom.capitalize()}, matched on position, gap and length", "", t_(mt(dom, cmp_, "matched", outs), ".2f"), "", f"The two segments joined, {dom}, matched only. **Read this only here:** the joined shape contains the first segment, which is what the types were made from.", "", t_(mt(dom, cmp_, "matched", jo), ".2f"), ""]
        out += [f"### For scale, {cmp_}: does sharing a type say anything?", "", "Pairs together in both versions minus pairs together in neither. Matched on their own, so the second column compares pairs that are equally similar in shape and length. For route and drill, above 0 = the pairs that share a type match more often. For the next segment, below 0 = they are more alike.", "", t_(scale(a, b)), ""]
        out += [f"![routes and drills](difference_same_{a}_{b}.png)", "", f"![next segments](difference_next_{a}_{b}.png)", ""]
        out += [f"### {cmp_}: when every segment counts the same", "", *sum([[f"{dom.capitalize()}, {ver}:", "", t_(mt(dom, cmp_, ver, outs, w="segments").drop(columns=["pairs tested", "different pairs", "players"]), ".2f"), ""] for dom, outs in (("games", ["same route", *nx]), ("combine", ["same drill", *nx])) for ver in ("as is", "matched")], []), f"### {cmp_}: the saved types", "", "These types have seen the players in the pairs, so this only shows that the result is similar for the types you would use.", "", *sum([[f"{dom.capitalize()}, {ver}:", "", t_(mt(dom, cmp_, ver, outs, held=False).drop(columns=["different pairs", "players"]), ".2f"), ""] for dom, outs in (("games", ["same route", *nx]), ("combine", ["same drill", *nx])) for ver in ("as is", "matched")], [])]
    cmp_ = f"{C} against {B}"; out += ["## What do the extra splits of the 124 separate?", "", "Pairs together in the 112: those the 124 keeps together against those it splits. Difference = kept minus split.", ""]
    for dom, outs in (("games", ["same route", *nx]), ("combine", ["same drill", *nx])):
        out += [*sum([[f"{dom.capitalize()}, {ver}:", "", t_(mt(dom, cmp_, ver, outs + (jo if ver == "matched" else [])), ".2f"), ""] for ver in ("as is", "matched")], [])]
    out += ["## How good is the matching?", "", "Averages of the two compared groups (first / second), held-out types. After matching they should be nearly equal.", "", t_(BAL), "", "### Pairs with no match", "", "These pairs are left out of the matched comparison.", "", t_(UN), "",
            "## Type by type", "", f"One test = one group of segments, cut into pieces by the 181 types they came from (each piece {PIECE_PL}+ players). The number is how much of the variation inside the group the pieces explain (0 = nothing, 100 = everything), next to pieces shuffled {SHUFFLES} times. The saved types were made from these same segments. All checks per group: type_by_type.csv.", ""]
    nt = len(done); out += [f"**{nt:,} checks were run in all. By luck alone about {.05 * nt:.0f} would stand out; {int((done.p < .05).sum())} do.** The two kinds of group overlap, so the checks are not independent. {int(TB.p.isna().sum())} more were left out because fewer than two pieces had {PIECE_PL} players left.", ""]
    for fa, do in fams:
        x = TS_((fa, do))
        if len(x):
            out += [f"### {fa[0].upper() + fa[1:]}: {do}", "", t_(x), ""]
        else:
            out += [f"### {fa[0].upper() + fa[1:]}: {do}", "", "No group had two pieces large enough.", ""]
    out += ["## How to read the numbers", "", "- **Rotate** = rotating a segment about its start so two shapes can be compared. Every gap here uses the best rotation and flip. The 181 still sorts segments with its own rule.", "- **95% ranges** come from drawing players 300 times. The types and the matching groups stay fixed, so the ranges are a little too narrow.", "- **Pairs tested** counts a pair once for every set of types it was tested with. **Different pairs** counts it once.", "- Routes: only segments finished by the throw. Drills: at least 30 reps, and 10 at that position.", "", "## Checks that had to pass", "", *(f"- {x}: yes" for x in checks), "", "## Files", "", "- merges_181_124.png, splits_181_124.png, merges_181_112.png, splits_181_112.png, splits_112_124.png, largest_cores.png, plays_game.png, plays_combine.png", "- where_types_go.csv (one row per type and direction), overlap_full.csv (every pair of types)", "- pairs_all.csv (every pair result, by position), type_by_type.csv, cores.csv, kept_by_group.csv, game_segments.parquet", "- half_and_start_types.npz: the half-player types and the types from other random starts", ""]
    (od / "report.md").write_text("\n".join(out)); say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--reuse", help="file with the pair and type-by-type results: written if missing, else read"); a = ap.parse_args(); run(load_config(), a.workers, a.reuse)
