"""Side analysis (CLAUDE.md): how far apart are two whole paths, step by step? Exploration only; nothing is chosen here."""
import argparse
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from multiprocessing import Pool  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data, dip as DIP, pathcompare as P, pathcut as C, pathcut_step3 as S3, pathcut_types as T, typesplit as TS  # noqa: E402
from .common import load_config, out_dir  # noqa: E402
from .fixedlen import assert_dev  # noqa: E402
from .fixedlen_an import BLUE, INK, INK2, ORANGE, SURF, _plt, group_weights  # noqa: E402
from .pathcut_step4 import md  # noqa: E402
from .preprocess import smooth  # noqa: E402

PAIRS, HALVINGS, BOOT = 20000, 100, 500
POS, FIRST, LENGTHS, MIN_YD, SHORT_YD, SEP = S3.POS, (50, 30), (5, 10, 15), 1.0, 5.0, (1.0, 2.0)
SAME, LIKE, ANY = "same route", "different route, similar lengths", "different route, any length"
ST = C.Settings()


def w_frames(a):
    """Smoothed positions at every frame from the snap on, and yards traveled and frame number at the throw (NaN if none)."""
    tr, throw = a; k, s, _ = C.frame_yards(tr, ST); assert k[0] == 0 and (np.diff(k) == 1).all(), "a frame is missing"
    q = np.asarray(tr["k"]) >= 0; x, y = smooth(tr["x"], tr["y"])[:2]; ok = np.isfinite(throw) and throw <= k[-1]
    return np.c_[x[q], y[q]], (float(np.interp(throw, k, s)), float(throw)) if ok else (np.nan, np.nan)


def _init(G):
    global _G
    _G = G


def w_test(a):
    L, h, inA = a; X, w, p, g, tab = _G[L]; A = np.isin(p, inA); out = []
    for d, m in enumerate((A, ~A)):
        t, memb = T.one_tree(X, w, p, g, m, tab, 2 * h + d); out.append((TS.splits_of(t, memb), len(TS.splits_of(t, memb, "possible")), t.nodes[0].get("p", np.nan)))
    return L, out


# ---------------------------------------------------------------- drawings
def turned(F, a, b, n, t):
    """A and B from their starts, B turned and flipped."""
    A = F[a:a + n + 1] - F[a]; B = (F[b:b + n + 1] - F[b]) * [1, t[2]]; return A, B @ np.array([[t[0], t[1]], [-t[1], t[0]]])


def draw_pairs(a):
    """rows: (title, [(name, A, B, list, unit per point)])."""
    f, head, rows, xlab = a
    plt, _ = _plt(); R = len(rows); K = max(len(r[1]) for r in rows); fig, axs = plt.subplots(2 * R, K, figsize=(5.2 * K, 5.6 * R + 0.8), squeeze=False, height_ratios=[2.2, 1] * R)
    for ax in axs.ravel():
        ax.axis("off")
    for r, (title, cols) in enumerate(rows):
        top = max(c[3].max() for c in cols) * 1.1 + 0.1
        for k, (name, A, B, G, u) in enumerate(cols):
            ax = axs[2 * r, k]; ax.axis("on"); ax.plot(*A.T, color=BLUE, lw=2.2, label="shorter"); ax.plot(*B.T, color=ORANGE, lw=2.2, label="longer"); ax.plot(0, 0, "o", ms=8, mfc=SURF, mec=INK, zorder=5)
            if u == 1:
                ax.plot(*A[::10].T, ".", color=BLUE, ms=7); ax.plot(*B[::10].T, ".", color=ORANGE, ms=7)
            ax.set_aspect("equal", adjustable="datalim"); ax.grid(color="#e1e0d9", lw=0.6); ax.set_title(f"{title}\n{name}: average gap {G.mean():.2f} yd", fontsize=9, color=INK2)
            if r == k == 0:
                ax.legend(frameon=False, fontsize=8)
            ax = axs[2 * r + 1, k]; ax.axis("on"); ax.plot(np.arange(1, len(G) + 1) * u, G, color=INK, lw=1.6); ax.set_ylim(0, top); ax.grid(color="#e1e0d9", lw=0.6); ax.set_ylabel("gap, yd"); ax.set_xlabel(xlab[k])
    fig.suptitle(head, fontsize=11); fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (5.6 * R + 0.8))); fig.savefig(f, dpi=60); plt.close(fig)


# ---------------------------------------------------------------- run
def run(cfg, plays, n_pairs, halvings, workers):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:6.0f} s  {s}", flush=True); od = out_dir(cfg, "reports", "path", "compare", *(["pilot"] if plays else [])); numba.set_num_threads(workers)
    D = S3.Data(cfg, plays); trs = data.game_trajectories(data.game_units(cfg).query("unit_id in @D.ids"), cfg, pre_snap=True); assert_dev(trs); trs = {t["id"]: t for t in trs}; assert len(trs) == len(D.ids)
    with Pool(workers) as pool:
        r = pool.map(w_frames, [(trs[i], D.throw[n]) for n, i in enumerate(D.ids)], chunksize=50)
    FF = np.concatenate([x for x, _ in r]); fo = P.pointer([len(x) for x, _ in r]); throw = np.array([y for _, y in r])
    E = [P.even(D.F[D.off[i]:D.off[i + 1]], D.h[i]) for i in range(len(D.ids))]; F = np.concatenate(E); off = P.pointer([len(e) for e in E]); full = np.diff(off) - 1; frames = np.diff(fo) - 1; say(f"{len(D.ids)} plays")
    # ---- pairs
    rng = np.random.default_rng(5); route = pd.factorize(D.route)[0]; tn = np.where(np.isfinite(throw[:, 0]), np.minimum(np.floor(np.nan_to_num(throw[:, 0]) / P.STEP + 1e-6).astype(int), full), 0); tf = np.nan_to_num(throw[:, 1]).astype(int); lo = int(MIN_YD / P.STEP); S = []
    for g in POS:
        z = P.random_pairs(np.flatnonzero((D.g == g) & (full >= lo)), D.player, D.game, n_pairs, rng); S.append(pd.DataFrame({"set": "random", "g": g, "x": z[:, 0], "y": z[:, 1]}))
    wr = np.flatnonzero((D.g == "WR") & (route >= 0) & (tn >= lo)); no_throw = int(((D.g == "WR") & ~np.isfinite(throw[:, 0])).sum()); tl = tn * P.STEP
    same = P.random_pairs(wr, D.player, D.game, n_pairs, rng, lambda a, b: route[a] == route[b]); like = P.similar_pairs(same, wr, tl, D.player, D.game, route, rng); has = like[:, 0] >= 0
    other = P.random_pairs(wr, D.player, D.game, n_pairs, rng, lambda a, b: route[a] != route[b])
    for n, z, m in ((SAME, same, np.where(has, np.arange(len(same)), -1)), (LIKE, like[has], np.flatnonzero(has)), (ANY, other, -1)):
        S.append(pd.DataFrame({"set": n, "g": "WR", "x": z[:, 0], "y": z[:, 1], "match": m}))
    S = pd.concat(S, ignore_index=True); S["match"] = S["match"].fillna(-1).astype(int); q = (S.set != "random").to_numpy(); ln = lambda c: np.where(q, tn[S[c]], full[S[c]]); lx, ly = ln("x"), ln("y"); sw = lx > ly
    a, b = np.where(sw, S.y, S.x), np.where(sw, S.x, S.y); n, m = np.minimum(lx, ly), np.maximum(lx, ly); S = S.assign(a=a, b=b, short=n * P.STEP, long=m * P.STEP).drop(columns=["x", "y"]); S["a_id"], S["b_id"] = D.ids[a], D.ids[b]
    fl = lambda p: np.where(q, np.minimum(tf[p], frames[p]), frames[p]); fn = np.minimum(fl(a), fl(b)); assert fn.min() >= 1; ia, ib = off[a], off[b]; ptr = P.pointer(n); say(f"{len(S)} pairs")
    # ---- lists
    long5 = n >= FIRST[0]; Z = {"whole": P.fit(F, ia, ib, n, n)}; J = {}
    for k in FIRST:
        Z[k] = np.full((len(S), 4), np.nan); Z[k][long5] = P.fit(F, ia[long5], ib[long5], n[long5], np.full(long5.sum(), k))
    at, best, tries = P.slide(F, ia, ib, n, m, 5); Z["stretch"] = P.fit(F, ia, ib + at, n, n); assert np.allclose(Z["stretch"][:, 3], best); Z["frames"] = P.fit(FF, fo[a], fo[b], fn, fn)
    fp = P.pointer(fn); five = np.flatnonzero(long5); p5 = P.pointer(n[five])
    J["whole"] = P.lists(F, ia, ib, n, Z["whole"], ptr, ST.closed_yd); J["stretch"] = P.lists(F, ia, ib + at, n, Z["stretch"], ptr, ST.closed_yd); J["frames"] = P.lists(FF, fo[a], fo[b], fn, Z["frames"], fp, ST.closed_yd)
    for k in FIRST:
        J[k] = P.lists(F, ia[five], ib[five], n[five], Z[k][five], p5, ST.closed_yd)
    S["gap"], S["gap_first5"], S["gap_first3"], S["best"], S["frame_gap"] = (Z[k][:, 3] for k in ("whole", *FIRST, "stretch", "frames")); S["best_start"] = at * P.STEP; S["tries"] = tries; S["better"] = S.gap - S.best; S["frames"] = fn
    for k, y in zip(FIRST, (5, 3)):
        for lim in SEP:
            S[f"sep{lim:g}_first{y}"] = np.nan; S.loc[five, f"sep{lim:g}_first{y}"] = P.separates(J[k][0], p5, lim)
    S.to_parquet(od / "pairs.parquet", index=False); f2 = lambda v: v.astype(np.float32).round(3)
    np.savez_compressed(od / "lists.npz", start=ptr, start_first5=p5, rows_first5=five, start_frames=fp, **{f"{nm}_{w}": f2(v) for k, nm in (("whole", "whole"), (50, "first5"), (30, "first3"), ("stretch", "stretch"), ("frames", "frames")) for w, v in zip(("gap", "forward", "sideways", "change"), (*J[k], P.change(J[k][0], {"frames": fp, 50: p5, 30: p5}.get(k, ptr))))}); say("lists saved")
    # ---- same route against different routes: averages, 95% by resampling players
    pa, pb = D.player[a], D.player[b]; pl = np.unique(D.player[D.g == "WR"]); cnt = np.array([np.bincount(np.random.default_rng(i).choice(pl, len(pl)), minlength=D.player.max() + 1) for i in range(BOOT)]); cnt = np.r_[np.ones((1, cnt.shape[1]), int), cnt]
    def avg(v, i):
        i = i[np.isfinite(v[i])]; w = (cnt[:, pa[i]] * cnt[:, pb[i]]).astype(float); return (w @ v[i]) / np.maximum(w.sum(1), 1)
    ci = lambda d: "{:+.2f} ({:+.2f} to {:+.2f})".format(d[0], *np.quantile(d[1:], [.025, .975])); st = S.set.to_numpy(); matched = (st == SAME) & (S.match >= 0).to_numpy(); sh = S.short.to_numpy(); R2 = []
    for nm, w in ((f"{SHORT_YD:g} yd or more", sh >= SHORT_YD), (f"under {SHORT_YD:g} yd", sh < SHORT_YD)):
        ms = S.match.to_numpy(); keep = set(ms[matched & w]); i = np.flatnonzero(matched & w); j = np.flatnonzero((st == LIKE) & np.isin(ms, list(keep)))
        if len(i) < 2:
            continue
        for col, lab in (("gap", "average gap, whole-path turn"), ("gap_first5", "average gap, first-5 turn"), ("gap_first3", "average gap, first-3 turn"), ("best", "average gap, best stretch"), ("better", "how much better the best stretch is"), ("best_start", "where the best stretch starts, yd"), ("tries", "tries"), ("frame_gap", "average gap by frames"), ("short", "shorter length, yd"), ("long", "longer length, yd")):
            v = S[col].to_numpy(float)
            if np.isfinite(v[i]).any():
                x, y = avg(v, i), avg(v, j); R2.append({"same-route pair's shorter path": nm, "pairs": len(i), "": lab, "same route": x[0], "different route, similar lengths": y[0], "same - different (95%)": ci(x - y)})
    R2 = pd.DataFrame(R2)
    # ---- gap by yard
    W = 400; ty = {}; G = {"whole": P.table(J["whole"][0], ptr, W), 50: P.table(J[50][0], p5, W), 30: P.table(J[30][0], p5, W), "stretch": P.table(J["stretch"][0], ptr, W)}; pos5 = np.full(len(S), -1); pos5[five] = np.arange(len(five))
    rows_of = lambda k, i: G[k][i] if k in ("whole", "stretch") else G[k][pos5[i[pos5[i] >= 0]]]
    names = [(SAME, st == SAME), (LIKE, st == LIKE), (ANY, st == ANY), *((f"{g} random", (st == "random") & (S.g == g).to_numpy()) for g in POS)]; Y1 = []
    for nm, w in names:
        i = np.flatnonzero(w); row = {"pairs": nm}
        for y in (5, 10, 15, 20, 30):
            c = {k: rows_of(k, i)[:, y * 10 - 1] for k in ("whole", 50, 30)}; left = int(np.isfinite(c["whole"]).sum()); row[f"left at {y}"] = left
            for k, t in (("whole", "whole"), (50, "first 5"), (30, "first 3")):
                row[f"{y} yd, {t}"] = np.nanmedian(c[k]) if np.isfinite(c[k]).sum() >= 20 else np.nan
        Y1.append(row)
    Y1 = pd.DataFrame(Y1); Se = []
    for nm, w in names:
        i = np.flatnonzero(w & long5); row = {"pairs": nm, "number": len(i)}
        for lim in SEP:
            u, v = S[f"sep{lim:g}_first5"].to_numpy()[i], S[f"sep{lim:g}_first3"].to_numpy()[i]; o = np.isfinite(u) & np.isfinite(v); hi = lambda z: np.quantile(np.where(np.isfinite(z), z, 1e9), 0.5); h = [hi(u), hi(v)]
            row |= {f"past {lim:g} yd: middle, first 5": h[0] if h[0] < 1e8 else np.nan, f"first 3 ({lim:g})": h[1] if h[1] < 1e8 else np.nan, f"never, first 5 % ({lim:g})": 100 * np.mean(~np.isfinite(u)), f"never, first 3 % ({lim:g})": 100 * np.mean(~np.isfinite(v)), f"same answer within 1 yd % ({lim:g})": 100 * np.mean((o & (np.abs(np.nan_to_num(u) - np.nan_to_num(v)) <= 1 + 1e-9)) | (~np.isfinite(u) & ~np.isfinite(v)))}
        Se.append(row)
    Se = pd.DataFrame(Se); plt, cmap = _plt(); x = np.arange(1, W + 1) * P.STEP
    def curves(ax, k, i, c, lab, band=True):
        M = rows_of(k, i); left = np.isfinite(M).sum(0); e = left >= 50
        if e.any():
            q25, q50, q75 = np.nanquantile(M[:, e], [.25, .5, .75], axis=0); ax.plot(x[e], q50, color=c, lw=2, label=lab)
            if band:
                ax.fill_between(x[e], q25, q75, color=c, alpha=0.15, lw=0)
        return left
    KIN = (("whole", "turned on the whole path"), (50, "turned on the first 5 yd"), (30, "turned on the first 3 yd"), ("stretch", "best-matching stretch")); col3 = {SAME: ORANGE, LIKE: BLUE, ANY: "#8a897f"}
    fig, axs = plt.subplots(2, 4, figsize=(22, 8), height_ratios=[3, 1], sharex=True)
    for c, (k, t) in enumerate(KIN):
        for nm in col3:
            left = curves(axs[0, c], k, np.flatnonzero(st == nm), col3[nm], nm, nm != ANY); axs[1, c].plot(x, left, color=col3[nm], lw=1.6)
        axs[0, c].set_title(f"WR, {t}"); axs[0, c].set_ylabel("gap, yd (middle, and middle half)"); axs[1, c].set_ylabel("pairs left"); axs[1, c].set_xlabel("yards from the start")
    for r in (0, 1):
        t = max(z.get_ylim()[1] for z in axs[r]); [z.set_ylim(0, t) for z in axs[r]]
    axs[0, 0].legend(frameon=False); fig.tight_layout(); fig.savefig(od / "gap_by_yard_WR.png", dpi=75); plt.close(fig)
    fig, axs = plt.subplots(len(KIN), len(POS), figsize=(4 * len(POS), 3.2 * len(KIN)), sharex=True, sharey=True)
    for r, (k, t) in enumerate(KIN):
        for c, g in enumerate(POS):
            ax = axs[r, c]; left = curves(ax, k, np.flatnonzero((st == "random") & (S.g == g).to_numpy()), BLUE, g); ax.set_title(f"{g}, {t}", fontsize=9); ax.set_ylabel("gap, yd" if c == 0 else "")
            for y in (5, 10, 20, 30):
                ax.text(y, 0.98, f"{left[y * 10 - 1]:,}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=INK2)
    fig.suptitle("Random pairs: middle gap and middle half by yard. Small numbers at the top = pairs left at 5, 10, 20 and 30 yd", fontsize=11); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(od / "gap_by_yard_positions.png", dpi=65); plt.close(fig); say("gap by yard")
    # ---- best stretch by how much longer
    B2 = []; extra = pd.cut(S.long - S.short, [-1, 0.5, 2, 5, 10, 20, 1e9], labels=["under 0.5", "0.5 to 2", "2 to 5", "5 to 10", "10 to 20", "over 20"], right=False)
    for (g, s5, e), t in S[S.set == "random"].assign(e=extra, s5=np.where(S.short[S.set == "random"] < SHORT_YD, "under 5", "5 or more")).groupby(["g", "s5", "e"], observed=True):
        B2.append({"position": g, "shorter path, yd": s5, "how much longer the longer one is, yd": e, "pairs": len(t), "middle tries": t.tries.median(), "gap from the start": t.gap.median(), "gap, best stretch": t.best.median(), "how much better": t.better.median(), "best start, yd": t.best_start.median(), "best is the start %": 100 * (t.best_start == 0).mean()})
    B2 = pd.DataFrame(B2); B2["position"] = pd.Categorical(B2.position, POS); B2 = B2.sort_values(["position", "shorter path, yd"], kind="stable").astype({"position": str})
    # ---- PCA
    rq = np.flatnonzero(st == "random"); Pc = []; saved = {}; fig, axs = plt.subplots(8, 4, figsize=(18, 26)); r = 0
    for L in LENGTHS:
        i = rq[n[rq] >= 10 * L]; k10 = np.full(len(i), 10 * L); w = group_weights(S.g.to_numpy()[i]); pp = P.pointer(k10)
        for nm, shift, nf in (("from the start, turned on all of it", 0, 10 * L), *((("from the start, turned on the first 5 yd", 0, 50),) if L > 5 else ()), ("best stretch", at[i], 10 * L)):
            tt = P.fit(F, ia[i], ib[i] + shift, k10, np.full(len(i), nf)); M = P.lists(F, ia[i], ib[i] + shift, k10, tt, pp, ST.closed_yd)[0].reshape(len(i), -1)
            for c, (dn, Q) in enumerate((("yards", M), ("divided by its own average", M / np.maximum(M.mean(1, keepdims=True), 1e-9)))):
                mu, v, V = P.pca(Q, w); saved[f"{L}yd|{nm}|{dn}|average"], saved[f"{L}yd|{nm}|{dn}|curves"] = mu, V; Pc.append({"first yards": L, "list": nm, "numbers": dn, "pairs": len(i), **{g: int((S.g.to_numpy()[i] == g).sum()) for g in POS}, **{f"way {h + 1} %": 100 * v[h] for h in range(5)}})
                for z, (ttl, cur) in enumerate((("average list", [mu]), ("ways 1 to 3", V[:3]))):
                    ax = axs[r, 2 * c + z]; [ax.plot(x[:10 * L], u, color=[ORANGE, BLUE, "#8a897f"][h], lw=1.8, label=f"way {h + 1}, {100 * v[h]:.0f}%" if z else None) for h, u in enumerate(cur)]; ax.set_title(f"{L} yd, {nm}\n{dn}: {ttl}", fontsize=8)
                    if z:
                        ax.axhline(0, color=INK2, lw=0.6); ax.legend(frameon=False, fontsize=7)
            r += 1
    for ax in axs[r:].ravel():
        ax.axis("off")
    fig.tight_layout(); fig.savefig(od / "pca.png", dpi=60); plt.close(fig); Pc = pd.DataFrame(Pc); np.savez_compressed(od / "pca.npz", **saved); say("PCA")
    # ---- clustering
    tab = DIP.null_table(); Gc, Cl = {}, []
    for L in LENGTHS:
        i = np.flatnonzero((full >= 10 * L) & (D.g != "LB")); X, _, _ = S3.shapes(F, off, i, np.zeros(len(i), int), np.full(len(i), 10 * L), S3.N_PT, ST.closed_yd); Gc[L] = (X, TS.group_weights(D.g[i]), D.player[i], D.g[i], tab)
    up, fi = np.unique(D.player, return_index=True); ug = D.g[fi]; o = ug != "LB"; hr = np.random.default_rng(4); half = [up[o][TS.halves(up[o], ug[o], hr)] for _ in range(halvings)]; tests = {L: [] for L in LENGTHS}
    with Pool(workers, initializer=_init, initargs=(Gc,)) as pool:
        for L, t in pool.imap_unordered(w_test, [(L, h, half[h]) for h in range(halvings) for L in LENGTHS], chunksize=1):
            tests[L] += t
    for L in LENGTHS:
        z = tests[L]; g = Gc[L][3]; lab, _ = TS.consensus([t[0] for t in z], len(g)); u = np.bincount(lab); pv = [t[2] for t in z]
        Cl.append({"first yards": L, "paths": len(g), **{f"{k} (% of its paths)": f"{(g == k).sum():,} ({100 * (g == k).sum() / (D.g == k).sum():.0f}%)" for k in POS}, "trees": len(z), "groups": len(np.unique(lab)), "group sizes": " / ".join(f"{c:,}" for c in u if c), "trees with a kept split %": 100 * np.mean([len(t[0]) > 0 for t in z]), "trees with a possible small group %": 100 * np.mean([t[1] > 0 for t in z]), "first split: middle p": f"{np.nanmedian(pv):.3g}", "smallest p": f"{np.nanmin(pv):.3g}"})
        if len(np.unique(lab)) > 1:
            i = np.flatnonzero((full >= 10 * L) & (D.g != "LB")); pd.DataFrame({"id": D.ids[i], "group": lab + 1}).to_parquet(od / f"groups_{L}yd.parquet", index=False)
    Cl = pd.DataFrame(Cl); say("clustering")
    # ---- frames
    ry, rf = (P.rank_within(S[c].to_numpy()[rq], S.g.to_numpy()[rq], sh[rq]) for c in ("gap", "frame_gap")); Fr = []; far = rq[(ry <= .1) & (rf > .9)]
    for g in POS:
        w = S.g.to_numpy()[rq] == g; t = S.iloc[rq[w]]; Fr.append({"position": g, "pairs": int(w.sum()), "middle gap by yards": t.gap.median(), "middle gap by frames": t.frame_gap.median(), "rank correlation": f"{t.gap.corr(t.frame_gap, method='spearman'):.2f}", "same, similar shorter length": f"{np.corrcoef(ry[w], rf[w])[0, 1]:.2f}", "low by yards, high by frames %": 100 * np.mean((ry[w] <= .1) & (rf[w] > .9)), "high by yards, low by frames %": 100 * np.mean((ry[w] > .9) & (rf[w] <= .1)), "low by both %": 100 * np.mean((ry[w] <= .1) & (rf[w] <= .1)), "high by both %": 100 * np.mean((ry[w] > .9) & (rf[w] > .9)), "each by chance %": 1.0})
    Fr = pd.DataFrame(Fr); fig, axs = plt.subplots(1, len(POS), figsize=(4 * len(POS), 4.2))
    for ax, g in zip(axs, POS):
        t = S.iloc[rq[S.g.to_numpy()[rq] == g]]; hi = np.quantile(np.r_[t.gap, t.frame_gap], 0.99); ax.hexbin(t.gap, t.frame_gap, gridsize=45, extent=(0, hi, 0, hi), cmap=cmap, mincnt=1, bins="log", lw=0); ax.plot([0, hi], [0, hi], color=INK2, lw=0.8, ls=":"); ax.set_aspect("equal"); ax.set_title(g); ax.set_xlabel("average gap by yards")
    axs[0].set_ylabel("average gap by frames, includes speed"); fig.tight_layout(); fig.savefig(od / "yards_and_frames.png", dpi=75); plt.close(fig)
    # ---- pair drawings
    rg = np.random.default_rng(0); jobs = []; cut = lambda k, i: (J[k][0][ptr[i]:ptr[i + 1]] if k in ("whole", "stretch") else J["frames"][0][fp[i]:fp[i + 1]] if k == "frames" else J[k][0][p5[pos5[i]]:p5[pos5[i] + 1]])
    def cols(i, which):
        out = []
        for k, t in which:
            if k in FIRST and pos5[i] < 0:
                continue
            A, Bq = turned(FF, fo[a[i]], fo[b[i]], fn[i], Z["frames"][i]) if k == "frames" else turned(F, ia[i], ib[i] + (at[i] if k == "stretch" else 0), n[i], Z[k][i]); out.append((t + (f", from yard {at[i] * P.STEP:.1f}" if k == "stretch" else ""), A, Bq, cut(k, i), 1 if k == "frames" else P.STEP))
        return out
    title = lambda i: f"{S.g[i]}, {S.short[i]:.1f} and {S.long[i]:.1f} yd"
    for nm, w in [(f"{g} random", (st == "random") & (S.g == g).to_numpy()) for g in POS] + [("WR same route", st == SAME), ("WR different route, similar lengths", st == LIKE)]:
        i = rg.permutation(np.flatnonzero(w))[:4]; jobs.append((od / f"pairs_{nm.replace(',', '').replace(' ', '_')}.png", f"{nm} pairs: the longer path is cut off where the shorter one ends", [(title(j), cols(j, (("whole", "whole-path turn"), (50, "first-5 turn"), (30, "first-3 turn"), ("stretch", "best stretch")))) for j in i], ["yards"] * 4))
    pick = [rg.choice(far[S.g.to_numpy()[far] == g]) for g in POS if (S.g.to_numpy()[far] == g).any()]
    if pick:
        jobs.append((od / "close_by_yards_far_by_frames.png", "Lowest 10% by yards, highest 10% by frames. In the frames column a dot is every 10 frames", [(title(j), cols(j, (("whole", "by yards"), ("frames", "by frames, includes speed")))) for j in pick], ["yards", "frames"]))
    with Pool(min(workers, 8)) as pool:
        pool.map(draw_pairs, jobs, chunksize=1)
    say("drawings")
    # ---- report
    cn = S.groupby("set").size(); im = lambda f: f"![]({f})"
    L = ["# Side analysis: how far apart are two paths, step by step?", "", f"{len(D.ids):,} game plays, {len(set(D.player))} development players, {len(S):,} pairs. Exploration only: no pass mark, no winner. Settings: LOG.md, 2026-12-22.", "", "<!-- SUMMARY -->", "",
         "## Pairs", "", f"- Random pairs per position: " + ", ".join(f"{g} {((st == 'random') & (S.g == g)).sum():,}" for g in POS) + f". Paths under {MIN_YD:g} yd left out: {int(((full < lo) & (D.g != 'LB')).sum())}. LB left out.",
         f"- WR route pairs, up to the throw: {cn.get(SAME, 0):,} same-route. **{int((~has).sum()):,} of them have no different-route pair with both lengths within 10%** and are left out of the comparisons below. WR plays with no throw, left out: {no_throw:,}.", f"- Pairs with the shorter path under {SHORT_YD:g} yd (whole-path list only): {int((~long5).sum()):,}.", "",
         "## 1. Gap by yard, from the start", "", "Middle gap in yards at 5, 10, 15, 20 and 30 yd, by how the longer path was turned, and how many pairs are left. The whole-path turn mixes later differences into early yards; the first-5 and first-3 turns do not, but a small early wobble can swing the rest.", "", md(Y1, ".2f"), "", im("gap_by_yard_WR.png"), "", im("gap_by_yard_positions.png"), "",
         "### Where do they separate?", "", "The yard where the gap first passes 1 yd or 2 yd, using the first-5 and the first-3 turn. Pairs with a shorter path of 5 yd or more. - = more than half never pass it.", "", md(Se, ".1f"), "",
         "## 2. Same route against different routes, and the best-matching stretch", "", "Averages over pairs. Each same-route pair is compared with one different-route pair of similar lengths.", "", md(R2, ".2f"), "", "### Other pairs: best stretch by how much longer the longer path is", "", "Middle values, random pairs. There is nothing to judge these against, so they support no conclusion. More tries make the best gap smaller by luck alone, and it can never be worse than starting at the beginning.", "", md(B2, ".2f"), "",
         "## 3. PCA on the lists", "", "Random pairs, positions weighing equally. Each row is a pair, so these are ways two paths differ, not types of paths. Neighboring numbers in a list are 0.1 yd apart and almost equal, so a few smooth curves will always explain most of it.", "", md(Pc, ".1f"), "", im("pca.png"), "",
         "## 4. Clustering whole paths", "", "The splitting test on the first 5, 10 and 15 yd in real yards. One group means no gap was found. It does not prove there are no groups: the test misses rare groups and ones that overlap a lot.", "", md(Cl, ".1f"), "",
         "## 5. Frames version (includes speed)", "", "Kept apart from the yards results. The 10% cuts are within position and similar shorter length.", "", md(Fr, ".2f"), "", im("yards_and_frames.png"), "", *([im("close_by_yards_far_by_frames.png"), ""] if pick else []),
         "## Pair drawings", "", ", ".join(f"[{j[0].stem[6:].replace('_', ' ')}]({j[0].name})" for j in jobs if j[0].stem.startswith("pairs_")), "", "## Files", "", "- pairs.parquet: one row per pair. lists.npz: every list (gap, forward, sideways, change from the point before); pair q's numbers are at start[q] to start[q + 1]. pca.npz: the curves.", ""]
    (od / "report.md").write_text("\n".join(L)); say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plays", type=int); ap.add_argument("--pairs", type=int, default=PAIRS); ap.add_argument("--halvings", type=int, default=HALVINGS); ap.add_argument("--workers", type=int, default=9); a = ap.parse_args()
    run(load_config(), a.plays, a.pairs, a.halvings, a.workers)
