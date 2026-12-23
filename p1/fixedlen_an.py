"""Fixed-length rows: tables, PCA, closest matches, replay / noise / shift tests, speed loss (spec v1.0 §6-7 with the
changes of 2026-12-22; rules in LOG.md). No grouping.

    .venv/bin/python -m p1.fixedlen_an time [--plays 1000]    # whole run on a subset -> pilot/, with a time estimate
    .venv/bin/python -m p1.fixedlen_an run                    # -> out/data/fixedlen_*.parquet, out/reports/fixedlen/
"""
import argparse
import json
import time
from itertools import combinations
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd

from . import cutnoise, data, fixedlen as X
from .common import load_config, out_dir
from .dip import dip
from .preprocess import prep_params

VERS = ("frames", "dist")
GROUPS = ["WR", "DB", "TE", "OL", "DL", "EDGE"]          # LB: 2 players, never in a fit
FOLDS = [f"fold{i}" for i in range(5)]
LEVELS = (0.80, 0.90, 0.95)
CLASSES = ["turning", "braking or driving", "straight"]
FACTORS = {"faster": 0.8, "slower": 1.2}
NOISE = {"noise 1x": 1.0, "noise 2x": 2.0}
CONDS = list(FACTORS) + list(NOISE)
N_RANDOM, N_QUERY, N_CLOSE = 1000, 3000, 10
BANDS, BAND_NAMES = [-1, 1, 2, 3, 5, 99], ["<1", "1-2", "2-3", "3-5", ">=5"]

BLOCKS = {"Turn": X.TURN, "Speed": X.DSPD, "Effort": X.EFFORT, "Shape": X.SHAPE, "Facing": X.FACING}
for _n in X.JS:
    BLOCKS[f"Raw{_n}"] = X.JT[:_n] + X.JV[:_n]
    BLOCKS[f"Rhythm{_n}"] = [f"j{_n}_{c}" for c in ("spread", "brake", "drive")]
    BLOCKS[f"Path{_n}"] = [f"j{_n}_{c}" for c in ("straight", "net", "angcos", "angsin")]
    BLOCKS[f"Headroom{_n}"] = [f"j{_n}_head"]
KSETS = {"K-path": ["Turn"], "K-core": ["Turn", "Speed"], "K-effort": ["Turn", "Speed", "Effort"],
         "K-shape": ["Turn", "Speed", "Shape"], "K-all": ["Turn", "Speed", "Effort", "Shape"],
         "K-facing": ["Turn", "Speed", "Facing"]}
SHARED = [set(X.TURN), set(X.DSPD), set(X.JT), set(X.JV)]     # columns that share one SD


def cols_of(blocks):
    return [c for b in blocks for c in BLOCKS[b]]


# ================================================================ §6 scaling
def group_weights(g):
    """Each position group counts equally; LB gets 0. Weights sum to 1."""
    g = np.asarray(g); w = np.zeros(len(g))
    for k in GROUPS:
        m = g == k
        if m.any():
            w[m] = 1.0 / m.sum()
    return w / w.sum()


def wquantile(v, w, q):
    o = np.argsort(v); c = np.cumsum(w[o])
    return v[o][np.minimum(np.searchsorted(c, np.asarray(q) * c[-1]), len(v) - 1)]


class Scale:
    """Cap, centre, scale, equalise blocks. Everything is over both orientations, so mirroring a scaled row = negating
    its signed columns."""

    def __init__(self, blocks):
        self.blocks = blocks; self.cols = cols_of(blocks); self.sg = X.signed(self.cols)
        self.div = np.concatenate([np.full(len(BLOCKS[b]), np.sqrt(len(BLOCKS[b]))) for b in blocks])

    def fit(self, V, w):
        m = w > 0; V, w = V[m], w[m] / w[m].sum(); d = V.shape[1]
        self.lo, self.hi, self.mu, sd = (np.zeros(d) for _ in range(4))
        for i in range(d):
            v = V[:, i]
            if self.sg[i]:                                # both orientations: symmetric caps, mean 0
                a, b = wquantile(np.r_[v, -v], np.r_[w, w], [0.001, 0.999]); c = max(-a, b)
                self.lo[i], self.hi[i] = -c, c
            else:
                self.lo[i], self.hi[i] = wquantile(v, w, [0.001, 0.999])
            z = np.clip(v, self.lo[i], self.hi[i]); self.mu[i] = 0.0 if self.sg[i] else w @ z
            sd[i] = np.sqrt(w @ (z - self.mu[i]) ** 2)
        for s in SHARED:
            j = np.array([c in s for c in self.cols])
            if j.any():
                sd[j] = np.sqrt(np.mean(sd[j] ** 2))
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        return self

    def __call__(self, V):
        return (np.clip(V, self.lo, self.hi) - self.mu) / self.sd / self.div


# ================================================================ PCA fitted on both orientations
def moment(Z, sg, w):
    """Second moments over both orientations: signed x unsigned terms cancel."""
    S = (Z * (w / w.sum())[:, None]).T @ Z
    S[np.ix_(sg, ~sg)] = 0; S[np.ix_(~sg, sg)] = 0
    return S


def pca(S):
    val, V = np.linalg.eigh(S); o = np.argsort(-val)
    V = V[:, o]; V = V * np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])
    return val[o], V


def captured(S, V):
    """Share of the variance in S captured by the first 1, 2, ... columns of V."""
    return np.cumsum(np.einsum("ij,ik,kj->j", V, S, V)) / np.trace(S)


def dims(cap):
    return [int(np.searchsorted(cap, q - 1e-12) + 1) for q in LEVELS]


def cv_dims(V, blocks, g, fold):
    """Dimensions for each level on held-out players: scale and PCA from 4 folds, scored on the 5th. (folds, levels)"""
    out = []
    for f in FOLDS:
        tr, te = fold != f, fold == f
        w = group_weights(g[tr]); sc = Scale(blocks).fit(V[tr], w)
        _, P = pca(moment(sc(V[tr]), sc.sg, w))
        out.append(dims(captured(moment(sc(V[te]), sc.sg, group_weights(g[te])), P)))
    return np.array(out)


# ================================================================ mirrored matching
def dist2(Q, C, sg):
    """Squared distance, the closer of as is and mirrored (whole row flips together). (len(Q), len(C))"""
    u = ~sg
    D = (Q ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None] - 2 * (Q[:, u] @ C[:, u].T + np.abs(Q[:, sg] @ C[:, sg].T))
    return np.maximum(D, 0)


def dist2_pairs(A, B, sg):
    a = ((A[:, ~sg] - B[:, ~sg]) ** 2).sum(1)
    return a + np.minimum(((A[:, sg] - B[:, sg]) ** 2).sum(1), ((A[:, sg] + B[:, sg]) ** 2).sum(1))


def closest(Q, C, sg, pq, pc, k, chunk=200, threads=4):
    """Indices and squared distances of the k closest rows of C from other players, nearest first."""
    Q, C = Q.astype(np.float32), C.astype(np.float32)

    def one(a):
        D = dist2(Q[a:a + chunk], C, sg); D[pq[a:a + chunk, None] == pc[None]] = np.inf
        i = np.argpartition(D, k - 1, axis=1)[:, :k]; d = np.take_along_axis(D, i, 1); o = np.argsort(d, 1)
        return np.take_along_axis(i, o, 1), np.take_along_axis(d, o, 1)
    with ThreadPool(threads) as tp:
        r = tp.map(one, range(0, len(Q), chunk))
    return np.concatenate([a for a, _ in r]), np.concatenate([b for _, b in r])


def ranks(Z, player, partners, sg, seed=0, n_random=N_RANDOM, chunk=500, threads=4):
    """partners: name -> scaled partner rows (NaN = none), aligned with Z. Each true partner is ranked against
    n_random random rows of Z from other players; every partner of a row meets the same random rows."""
    out = {k: np.full(len(Z), np.nan, np.float32) for k in partners}
    share = max(np.bincount(np.unique(player, return_inverse=True)[1])) / len(Z)
    extra = int(n_random * (1 + 4 * share) + 60)
    starts = range(0, len(Z), chunk); seeds = np.random.SeedSequence(seed).spawn(len(starts))

    def one(a):
        i0, ss = a; sl = slice(i0, min(i0 + chunk, len(Z)))
        c = np.random.default_rng(ss).choice(len(Z), min(extra, len(Z)), replace=False)
        ok = player[sl][:, None] != player[c][None]
        ok &= np.cumsum(ok, 1) <= n_random
        assert (ok.sum(1) == n_random).all(), "too few random rows from other players"
        D = np.where(ok, dist2(Z[sl], Z[c], sg), np.inf)
        for k, P in partners.items():
            d = dist2_pairs(Z[sl], P[sl], sg)[:, None]
            r = 1 + (D < d).sum(1) + 0.5 * (D == d).sum(1)
            out[k][sl] = np.where(np.isfinite(d[:, 0]), r, np.nan)
    with ThreadPool(threads) as tp:
        tp.map(one, zip(starts, seeds))
    return out


# ================================================================ workers: one play -> everything
_G = {}


def _init(ctx, p, nm):
    _G.update(ctx=ctx, p=p, nm=nm)


def _partner(mid, prog, F, u, bad, factor):
    """Row of F whose midpoint is closest along the original play. -> features (NaN if left out or none), gap in yd"""
    n = len(mid)
    if not len(F):
        return np.full((n, len(X.K_COLS)), np.nan, np.float32), np.full(n, np.nan)
    pos = np.interp(u / factor, np.arange(len(prog)), prog)
    j = np.abs(mid[:, None] - pos[None]).argmin(1)
    P = F[j].astype(np.float32); P[bad[j]] = np.nan
    return P, np.abs(mid - pos[j])


def w_chunk(trs):
    ctx, p = _G["ctx"], _G["p"]
    out = {v: {"rows": [], "left": [], "shift": []} for v in VERS}; mvs = []; n = 0
    part = {v: {} for v in VERS}
    for tr in trs:
        T = X.track(tr, p)
        if T is None:
            continue
        n += 1; game = tr["kind"] == "game"
        prog = np.r_[0.0, np.cumsum(T.dp[T.s0:])]
        s = T.f.speed.to_numpy()
        if game:
            sl = slice(T.s0, None)
            mvs.append(pd.DataFrame({"speed": (s[:-1] + s[1:])[sl] / 2, "dp": T.dp[sl], "turn": np.abs(T.turn[sl]),
                                     "filled": T.mv_filled[sl], "big": T.mv_big[sl], "pos_group": tr["pos_group"]}))
            alt = {c: (X.track(X.warp(tr, f), p), f) for c, f in FACTORS.items()}
            for i, (c, m) in enumerate(NOISE.items()):
                x, y = cutnoise.add_tracking_noise(tr["x"], tr["y"], _G["nm"], m, np.random.default_rng([i, tr["id"]]))
                alt[c] = (X.track(dict(tr, x=x, y=y), p), 1.0)
        for v in VERS:
            rows, left = X.build(tr, v, ctx, T=T)
            out[v]["rows"] += rows
            out[v]["left"] += [{"kind": tr["kind"], "id": tr["id"], "pos_group": tr["pos_group"], "u0": a, "u1": b,
                                "why": why, "abs_turn": t} for a, b, why, t in left]
            if not game:
                continue
            for sh in (1, 2, 3):
                F, _, bad = X.k_only(T, v, ctx, sh); F = F[~bad]
                out[v]["shift"].append((sh, tr["nfl_id"], tr["pos_group"], F.astype(np.float32)))
            um = np.array([r["u_mid"] for r in rows if not r["still"]])
            if not len(um):
                continue
            mid = np.interp(um, np.arange(len(prog)), prog)
            for c, (T2, f) in alt.items():
                for sh in range(X.M if c in FACTORS else 1):
                    if T2 is None:
                        F, u, bad = np.zeros((0, len(X.K_COLS))), np.zeros(0), np.zeros(0, bool)
                    else:
                        F, u, bad = X.k_only(T2, v, ctx, sh)
                    part[v].setdefault((c, sh), []).append(_partner(mid, prog, F, u, bad, f))
    for v in VERS:
        o = out[v]; o["rows"] = pd.DataFrame(o["rows"]); o["left"] = pd.DataFrame(o["left"])
        o["part"] = {k: (np.concatenate([a for a, _ in z]), np.concatenate([b for _, b in z]).astype(np.float32))
                     for k, z in part[v].items()}
    return out, (pd.concat(mvs) if mvs else None), n


def build_tables(games, drills, ctx, cfg, workers, chunk=25):
    X.assert_dev(games + drills)
    ch = [t[i:i + chunk] for t in (games, drills) for i in range(0, len(t), chunk)]
    with Pool(workers, initializer=_init, initargs=(ctx, prep_params(cfg), cutnoise.noise_model(cfg))) as pool:
        res = list(pool.imap(w_chunk, ch))
    D = {}
    for v in VERS:
        t = pd.concat([r[0][v]["rows"] for r in res], ignore_index=True).copy()
        keys = next(r[0][v]["part"] for r in res if r[0][v]["part"]).keys()
        part = {k: tuple(np.concatenate([r[0][v]["part"][k][i] for r in res if r[0][v]["part"]]) for i in (0, 1))
                for k in keys}
        ngk = int(((t.kind == "game") & ~t.still).sum())
        assert all(len(a) == ngk for a, _ in part.values()), "partners out of line with the rows"
        sh = [s for r in res for s in r[0][v]["shift"]]
        shift = {k: (np.concatenate([F for q, _, _, F in sh if q == k]),
                     np.concatenate([np.full(len(F), g, object) for q, _, g, F in sh if q == k])) for k in (1, 2, 3)}
        D[v] = {"rows": t, "left": pd.concat([r[0][v]["left"] for r in res], ignore_index=True), "part": part,
                "shift": shift}
    return D, pd.concat([r[1] for r in res if r[1] is not None], ignore_index=True), sum(r[2] for r in res)


def classify(t):
    """Turning = top third by total turn / progress; braking or driving = top half of the rest by |net dlogv| /
    progress; cuts from all non-Still development game Ks except LB."""
    prog = t.total_turn / t.shp_total.where(t.shp_total > 0)
    prog = prog.fillna((t.path ** 2 + t.total_turn ** 2) ** 0.5)          # no turn at all: progress = path
    sc = (t.net_dlogv.abs() / prog.clip(lower=X.M * X.DP_FLOOR)).astype(float)
    ref = ~t.still & (t.kind == "game") & (t.pos_group != "LB")
    a = t.shp_total[ref].astype(float).quantile(2 / 3); b = sc[ref & (t.shp_total <= a)].quantile(0.5)
    c = np.where(t.shp_total > a, CLASSES[0], np.where(sc >= b, CLASSES[1], CLASSES[2])).astype(object)
    c[t.still.to_numpy()] = None
    return c, (float(a), float(b))


# ================================================================ §7 analyses
def md(df, fmt=".3f", index=True):
    f = lambda z: format(z, fmt) if isinstance(z, (float, np.floating)) else (f"{z:,}" if isinstance(z, (int, np.integer)) else str(z))
    return df.astype(object).map(f).to_markdown(index=index, disable_numparse=True)


def rep_masking(D, moves):
    L = ["## 1. The tables: masking, leftovers, Still rows (games)", ""]
    for v in VERS:
        t = D[v]["rows"]; t = t[t.kind == "game"]; k = t[~t.still]; lf = D[v]["left"]; lf = lf[lf.kind == "game"]
        z = (k.eff_cos == 0) & (k.eff_sin == 0)

        def agg(i):
            g = k.loc[i]; return pd.Series({
                "Ks": str(len(g)), "any filled move": (g.n_filled > 0).mean(), "left out (new)": g.mostly_filled.mean(),
                "left out (old)": g.old_filled.mean(), "any big turn": (g.n_big > 0).mean(),
                "path floored": g.path_floored.mean(), "partly still": (g.still_frames > 0).mean(),
                "Effort = 0": z.loc[i].mean()})
        rows = {g: agg(k.index[k.pos_group == g]) for g in GROUPS + ["LB"]}
        rows["ALL"] = agg(k.index); rows["first K"] = agg(k.index[k.k_num == 0])
        n_mv = len(moves)
        L += [f"### {v} version", "", f"{len(k):,} Ks and {int(t.still.sum()):,} Still rows from {t.id.nunique():,} "
              f"plays; {k.mostly_filled.sum():,} Ks left out.", "", md(pd.DataFrame(rows).T), ""]
        tu = k[k["class"] == "turning"]
        L += [f"Turning Ks left out: **{tu.old_filled.mean():.1%} under the old rule ({tu.old_filled.sum():,}), "
              f"{tu.mostly_filled.mean():.1%} under the new rule ({tu.mostly_filled.sum():,})** of {len(tu):,}.", "",
              "Share of Ks with Effort set to 0, by average speed (yd/s) and position group:", "",
              md(pd.crosstab(k.pos_group, pd.cut(k.speed_avg, BANDS, labels=BAND_NAMES, right=False), z,
                             aggfunc="mean", margins=True)), ""]
        e = lf.assign(why=lf.why.map({"end": "end of play", "stop": "a stop"}), moves=lf.u1 - lf.u0).groupby("why").agg(leftovers=("moves", "size"), moves=("moves", "sum"),
                                                             abs_turn=("abs_turn", "sum"))
        e["share of all moves"] = e.moves / n_mv; e["share of all turning"] = e.abs_turn / moves.turn.sum()
        L += ["Leftovers, ending at a stop or at the end of the play:", "", md(e.drop(columns="abs_turn")), ""]
        st = t[t.still]; a = st.u0 == 0
        s = pd.DataFrame({n: {"rows": str(len(g)), "share of all turning": g.abs_turn.sum() / moves.turn.sum(),
                              "rows turning >= 45 deg": (g.net_turn.abs() >= np.pi / 4).mean()}
                          for n, g in (("starts at the snap", st[a]), ("later in the play", st[~a]), ("all", st))}).T
        L += ["Turning inside Still rows (net change in direction across the stop; its timing is filled in):", "", md(s), ""]
    m = moves.assign(band=pd.cut(moves.speed, [-1, 0.5, 2, 4, 6, 99], labels=["<0.5", "0.5-2", "2-4", "4-6", ">=6"],
                                 right=False))

    def prog(g):
        s = g.dp.sum()
        return pd.Series({"share of progress": s / m.dp.sum(), "from filled": (g.dp * g.filled).sum() / s,
                          "from big turns": (g.dp * g.big).sum() / s, "from either": (g.dp * (g.filled | g.big)).sum() / s})
    L += ["### Progress that comes from filled moves and marked big turns", ""]
    for c in ("band", "pos_group"):
        t = m.groupby(c, observed=True)[["dp", "filled", "big"]].apply(prog); t.loc["ALL"] = prog(m); L += [md(t), ""]
    return L


def _task(a):
    name, V, blocks, g, fold = a
    r = cv_dims(V, blocks, g, fold)
    return name, len(V), r


def rep_pca(D, S):
    """Dimensions on held-out players, loadings, dips, projections."""
    L = ["## 3. PCA", ""]; tasks = []
    for v in VERS:
        t = D[v]["rows"]; gm = (t.kind == "game") & ~t.still & (t.pos_group != "LB"); k = t[gm & ~t.mostly_filled]
        arr = lambda d, bl: d[cols_of(bl)].to_numpy(float)
        def add(name, d, bl):
            tasks.append(((v, name), arr(d, bl), bl, d.pos_group.to_numpy(), d.fold.to_numpy()))
        for s, bl in KSETS.items():
            add(s, k, bl)
        add("K-core, left-out Ks included", t[gm], KSETS["K-core"])
        full = k[k.j16_missing == 0]
        nb = full[full[[c for n in X.JS for c in BLOCKS[f"Path{n}"]]].notna().all(axis=1)]
        S["counts"][v] = {"kept": len(k), "all 16 J frames": len(full), "no blank at any J length": len(nb)}
        for n in X.JS:
            allb = [f"{b}{n}" for b in ("Raw", "Rhythm", "Path", "Headroom")]
            ok = full[full[BLOCKS[f"Path{n}"]].notna().all(axis=1)]
            S["counts"][v][f"J{n} blank rows"] = len(full) - len(ok)
            add(f"J{n} raw", full, [f"Raw{n}"]); add(f"J{n} all", ok, allb); add(f"J{n} all, common rows", nb, allb)
            add(f"K-core + J{n} raw", full, KSETS["K-core"] + [f"Raw{n}"])
            add(f"K-core + J{n} all", ok, KSETS["K-core"] + allb)
    with ThreadPool(6) as tp:
        res = {n: (c, r) for n, c, r in tp.imap(_task, tasks)}
    for v in VERS:
        tb = pd.DataFrame({n: {"rows": f"{c:,}", "columns": str(len(cols_of(bl))),
                               **{f"{int(q * 100)}%": f"{r[:, i].mean():.1f}" for i, q in enumerate(LEVELS)}}
                           for (vv, n), _, bl, _, _ in tasks if vv == v for c, r in [res[(vv, n)]]}).T
        L += [f"### {v} version: dimensions needed on held-out players (mean of 5 folds)", "", md(tb), "",
              "Rows: " + "; ".join(f"{a} {b:,}" for a, b in S["counts"][v].items()) + ".", ""]
    rng = np.random.default_rng(0)
    for v in VERS:
        t = D[v]["rows"]; k = t[~t.still & ~t.mostly_filled]
        L += [f"### {v} version: what the first 4 dimensions are", ""]
        for s, bl in KSETS.items():
            fit = k[(k.kind == "game") & (k.pos_group != "LB")]; w = group_weights(fit.pos_group)
            sc = Scale(bl).fit(fit[cols_of(bl)].to_numpy(float), w); Z = sc(fit[sc.cols].to_numpy(float))
            M0 = moment(Z, sc.sg, w); val, P = pca(M0); cap = captured(M0, P); d90 = dims(cap)[1]
            S["fit"][(v, s)] = (sc, P, cap)
            proj = {}
            for nm, d in (("drills", k[(k.kind == "drill") & (k.pos_group != "LB")]),
                          ("LB games", k[(k.kind == "game") & (k.pos_group == "LB")])):
                if s == "K-facing" and nm == "drills" or len(d) < 50:
                    continue
                ww = group_weights(d.pos_group) if nm == "drills" else np.ones(len(d))
                proj[nm] = captured(moment(sc(d[sc.cols].to_numpy(float)), sc.sg, ww), P)[d90 - 1]
            rows = []
            sub = rng.choice(len(Z), min(len(Z), 20000), p=w, replace=True)
            for i in range(min(4, P.shape[1])):
                l = P[:, i]; o = np.argsort(-np.abs(l))[:6]; y = Z[sub] @ l; flip = sc.sg[np.abs(l).argmax()]
                if flip:
                    y = y * np.where(rng.random(len(y)) < 0.5, -1, 1)
                rows.append({"dim": i + 1, "variance": f"{val[i] / val.sum():.1%}", "mirrors": "yes" if flip else "no",
                             "largest loadings": ", ".join(f"{sc.cols[j]} {l[j]:+.2f}" for j in o if abs(l[j]) > 0.15),
                             "dip": f"{dip(y):.4f}"})
            L += [f"**{s}** ({d90} dimensions hold 90% of the fitted variance"
                  + "".join(f"; the same ones hold {p:.1%} for {n}" for n, p in proj.items()) + ")", "",
                  md(pd.DataFrame(rows), index=False), ""]
    return L


def rep_matches(D, S, od, seed=0):
    L = ["## 4. Closest matches", "", f"Average share of the {N_CLOSE} closest matches that two sets have in common "
         f"({N_QUERY:,} random query Ks, matches from other players' games).", ""]
    rng = np.random.default_rng(seed)
    for v in VERS:
        t = D[v]["rows"]; k = t[(t.kind == "game") & ~t.still & ~t.mostly_filled].reset_index(drop=True)
        pl = k.nfl_id.to_numpy(); q = rng.choice(len(k), min(N_QUERY, len(k)), replace=False); nn = {}
        for s in KSETS:
            sc = S["fit"][(v, s)][0]; Z = sc(k[sc.cols].to_numpy(float))
            nn[s] = closest(Z[q], Z, sc.sg, pl[q], pl, N_CLOSE)[0]
        O = pd.DataFrame(1.0, index=list(KSETS), columns=list(KSETS))
        for a, b in combinations(KSETS, 2):
            O.loc[a, b] = O.loc[b, a] = np.mean([len(set(x) & set(y)) / N_CLOSE for x, y in zip(nn[a], nn[b])])
        L += [f"### {v} version", "", md(O, ".2f"), ""]
        sc = S["fit"][(v, "K-core")][0]; Z = sc(k[sc.cols].to_numpy(float))
        for c in CLASSES:
            qi = rng.choice(np.flatnonzero((k["class"] == c).to_numpy()), 10, replace=False)
            i, d = closest(Z[qi], Z, sc.sg, pl[qi], pl, 5)
            f = f"matches_{v}_{c.split()[0]}.png"; draw_matches(k, Z, sc.sg, qi, i, d, f"{v} version, {c} Ks", od / f)
            L += [f"![{v} {c}]({f})", ""]
    return L


def rep_ranks(D, S):
    """Replay (7.3) and noise (7.4) ranks -> S['ranks'][v]: kept game Ks with one rank column per set and condition."""
    for v in VERS:
        t = D[v]["rows"]; g = t[(t.kind == "game") & ~t.still]; keep = ~g.mostly_filled.to_numpy(); k = g[keep]
        R = k[["id", "nfl_id", "pos_group", "class", "speed_avg"]].reset_index(drop=True); ci = {c: i for i, c in enumerate(X.K_COLS)}
        part = {c: (a[keep], b[keep]) for c, (a, b) in D[v]["part"].items()}
        for c in FACTORS:                                  # closest midpoint among the 4 starts, no extra tries
            G = np.stack([np.where(np.isnan(part[(c, s)][0][:, 0]), np.inf, part[(c, s)][1]) for s in range(X.M)])
            j = np.nan_to_num(G, nan=np.inf).argmin(0)
            part[(c, "lined up")] = (np.stack([part[(c, s)][0] for s in range(X.M)])[j, np.arange(len(k))], None)
        for c in CONDS:
            R[f"gap|{c}"] = part[(c, 0)][1]
        for s in KSETS:
            sc = S["fit"][(v, s)][0]; ix = [ci[c] for c in sc.cols]; Z = sc(k[sc.cols].to_numpy(float))
            P = {f"{c}|{h}": sc(a[:, ix].astype(float)) for (c, h), (a, _) in part.items()}
            r = ranks(Z, k.nfl_id.to_numpy(), P, sc.sg)
            for c in CONDS:
                R[f"{s}|{c}"] = r[f"{c}|0"]
            for c in FACTORS:
                R[f"{s}|{c}|best of 4"] = pd.DataFrame({h: r[f"{c}|{h}"] for h in range(X.M)}).min(axis=1).to_numpy()
                R[f"{s}|{c}|lined up"] = r[f"{c}|lined up"]
                R[f"{s}|{c}|half off"] = r[f"{c}|{X.M // 2}"]
                if s == "K-core":
                    for h in range(1, X.M):
                        R[f"{s}|{c}|start{h}"] = r[f"{c}|{h}"]
        S["ranks"][v] = R


def boot_diff(A, B, seed=0, n=2000):
    """A, B: Series of 0/1 indexed by player. Player bootstrap of mean(A), mean(B) and mean(A) - mean(B)."""
    pl = np.union1d(A.index, B.index)
    a, b = (np.stack([z.groupby(level=0).sum().reindex(pl).fillna(0), z.groupby(level=0).size().reindex(pl).fillna(0)])
            for z in (A, B))
    w = np.random.default_rng(seed).multinomial(len(pl), np.full(len(pl), 1 / len(pl)), n).T
    ma, mb = (a[0] @ w) / (a[1] @ w), (b[0] @ w) / (b[1] @ w)
    ci = lambda x: tuple(np.quantile(x, [0.025, 0.975]))
    return ci(ma), ci(mb), ci(ma - mb)


def hit(R, col):
    r = R[col].dropna(); return (r <= 0.01 * N_RANDOM).astype(float)


def rep_replay(S, od):
    L = ["## 2. Frames or distance? The replay test", ""]; RK = {v: S["ranks"][v][S["ranks"][v].pos_group != "LB"] for v in VERS}
    rows, wins = [], []
    for c in CONDS:
        for cl in CLASSES:
            r = {"replay": c, "Ks": cl}; H = {}
            for v in VERS:
                d = RK[v][RK[v]["class"] == cl]; col = f"K-core|{c}"
                r[f"{v}: median rank"] = f"{d[col].median():.1f}"
                H[v] = hit(d.set_index("nfl_id"), col); r[f"{v}: closest 1%"] = f"{H[v].mean():.1%}"
            a, b, df = boot_diff(H["dist"], H["frames"])
            r["distance - frames"] = f"{H['dist'].mean() - H['frames'].mean():+.1%} ({df[0]:+.1%} to {df[1]:+.1%})"
            rows.append(r); S["fig"].append((c, cl, H["frames"].mean(), b, H["dist"].mean(), a))
            if c in FACTORS and cl != "straight":
                wins.append("dist" if df[0] > 0 else "frames" if df[1] < 0 else "neither")
    S["verdict"] = {"dist": "distance", "frames": "frames"}.get(wins[0], "mixed") if len(set(wins)) == 1 else "mixed"
    L += [f"**Result on K-core by the rule fixed in advance: {S['verdict']}** (4 comparisons: {', '.join(wins)}).", "",
          f"Rank of the true partner among {N_RANDOM:,} random Ks of other players (1 = closest; chance = about 500 and 1%). "
          "95% intervals from resampling players. The noise rows are test 7.4.", "", md(pd.DataFrame(rows), index=False), "",
          "![ranks](ranks.png)", ""]
    rows = []
    for c in FACTORS:
        for cl in CLASSES:
            H = {v: pd.concat([hit(RK[v][RK[v]["class"] == cl].set_index("nfl_id"), f"K-core|{c}{h}")
                               for h in ("", "|start1", "|start2", "|start3")]) for v in VERS}
            a, b, df = boot_diff(H["dist"], H["frames"]); d = H["dist"].mean() - H["frames"].mean()
            rows.append({"replay": c, "Ks": cl, "frames: closest 1%": f"{H['frames'].mean():.1%}", "distance: closest 1%": f"{H['dist'].mean():.1%}",
                         "distance - frames": f"{d:+.1%} ({df[0]:+.1%} to {df[1]:+.1%})"})
    L += ["### Average over the 4 window starts (K-core; added after the first full run)", "", "A replay shares its snap with "
          "the original, so distance windows line up by themselves. Averaging over all 4 starts gives both versions the same "
          "chance of being out of line, as between two different plays.", "", md(pd.DataFrame(rows), index=False), ""]
    rows = []
    for v in VERS:
        for c in FACTORS:
            for cl in CLASSES:
                d = RK[v][RK[v]["class"] == cl]; r = {"version": v, "replay": c, "Ks": cl}
                for n, h in (("own windows", ""), ("start lined up", "|lined up"), ("best of 4 starts", "|best of 4"),
                             ("start 2 late", "|half off")):
                    r[f"{n}: median rank"] = f"{d[f'K-core|{c}{h}'].median():.1f}"; r[f"{n}: 1%"] = f"{hit(d, f'K-core|{c}{h}').mean():.1%}"
                rows.append(r)
    L += ["### Wrong length, or windows not lined up? (K-core)", "", "\"Best of 4\" gets four tries at a close distance and "
          "the random Ks get one, so it flatters. \"Start lined up\" takes the start whose midpoint is nearest. "
          "\"Start 2 late\" begins the replay's windows 2 moves or steps late: distance windows are then half a K out of line, "
          "as they can be between real plays.", "",
          md(pd.DataFrame(rows), index=False), "", "### Every set: closest 1% (median rank)", ""]
    for v in VERS:
        tb = {s: {f"{c}, {cl}": f"{hit(d, f'{s}|{c}').mean():.1%} ({d[f'{s}|{c}'].median():.0f})" for c in CONDS
                  for cl in CLASSES[:2] for d in [RK[v][RK[v]["class"] == cl]]} for s in KSETS}
        L += [f"**{v} version**", "", md(pd.DataFrame(tb)), ""]
    L += ["### K-core closest 1%, turning and braking or driving Ks, faster and slower together", ""]
    def by(key):
        o = {}
        for v in VERS:
            d = S["ranks"][v]; d = d[d["class"] != "straight"]; kk = key(d)
            z = pd.concat([pd.DataFrame({"h": hit(d, f"K-core|{c}"), "k": kk}).dropna() for c in FACTORS])
            o[v] = z.groupby("k").h.mean()
        return pd.DataFrame(o)
    L += [md(by(lambda d: d.pos_group)), "", "By average speed (yd/s):", "",
          md(by(lambda d: pd.cut(d.speed_avg, BANDS, labels=BAND_NAMES, right=False).astype(str)).reindex(BAND_NAMES)), ""]
    miss = {v: {c: f"{RK[v][f'K-core|{c}'].isna().mean():.1%}; median midpoint gap {RK[v][f'gap|{c}'].median():.2f} yd, "
                   f"95th percentile {RK[v][f'gap|{c}'].quantile(0.95):.2f}" for c in CONDS} for v in VERS}
    L += ["Ks with no usable partner, and how far apart the matched midpoints are:", "", md(pd.DataFrame(miss)), ""]
    return L


def rep_shift(D, S, seed=0, halves=20):
    L = ["## 5. Start shift", "", "Variance lost by using the original dimensions instead of the shifted rows' own best "
         "ones, at the original's 80 / 90 / 95% dimensions (percentage points). Halves: the same loss from one random half "
         f"of players to the other (mean and largest of {halves}).", ""]
    for v in VERS:
        t = D[v]["rows"]; k = t[(t.kind == "game") & ~t.still & ~t.mostly_filled & (t.pos_group != "LB")]; rows = []
        g = k.pos_group.to_numpy(); pl = k.nfl_id.to_numpy(); ids = np.unique(pl); ci = {c: i for i, c in enumerate(X.K_COLS)}
        for s in KSETS:
            sc, P, cap = S["fit"][(v, s)]; dd = np.array(dims(cap)) - 1; r = {"set": s, "dims": "/".join(str(d + 1) for d in dd)}
            loss = lambda M1, P0: 100 * (captured(M1, pca(M1)[1])[dd] - captured(M1, P0)[dd])
            for sh, (F, gs) in D[v]["shift"].items():
                M1 = moment(sc(F[:, [ci[c] for c in sc.cols]].astype(float)), sc.sg, group_weights(gs))
                r[f"captured, shift {sh}"] = " / ".join(f"{x:.1%}" for x in captured(M1, P)[dd])
                r[f"loss, shift {sh}"] = " / ".join(f"{x:.2f}" for x in loss(M1, P))
            Z = sc(k[sc.cols].to_numpy(float)); rng = np.random.default_rng(seed); h = []
            for _ in range(halves):
                a = np.isin(pl, rng.permutation(ids)[: len(ids) // 2])
                Ma, Mb = (moment(Z[m], sc.sg, group_weights(g[m])) for m in (a, ~a)); h.append(loss(Mb, pca(Ma)[1]))
            r["loss, halves: mean"] = " / ".join(f"{x:.2f}" for x in np.mean(h, 0))
            r["loss, halves: largest"] = " / ".join(f"{x:.2f}" for x in np.max(h, 0)); rows.append(r)
        L += [f"### {v} version", "", md(pd.DataFrame(rows).set_index("set")), ""]
    return L


KN = (5, 10, 25, 50, 100, 200)
WV = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)


def knn_mean(Q, C, sg, y, ks=KN, chunk=500, threads=6):
    """Mean outcome of the k closest rows of C, for every k. (len(Q), len(ks))"""
    Q, C = Q.astype(np.float32), C.astype(np.float32); km = min(max(ks), len(C) - 1)

    def one(a):
        D = dist2(Q[a:a + chunk], C, sg); i = np.argpartition(D, km, axis=1)[:, :km]
        o = np.argsort(np.take_along_axis(D, i, 1), 1); c = np.cumsum(y[np.take_along_axis(i, o, 1)], 1)
        return np.stack([c[:, min(k, km) - 1] / min(k, km) for k in ks], 1)
    with ThreadPool(threads) as tp:
        return np.concatenate(tp.map(one, range(0, len(Q), chunk)))


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def speed_loss(k, seed=0, n_pick=3000):
    """k: turning distance Ks. Held-out predictions of net dlogv from the path, and from path + entering speed.
    Players in the predicted fold are never used for picking or matching."""
    V = k[X.TURN].to_numpy(float); y = k.net_dlogv.to_numpy(float); lv = np.log(np.maximum(k.speed_in.to_numpy(float), 0.5))
    fold = k.fold.to_numpy(); rng = np.random.default_rng(seed); out = np.full((len(k), 2), np.nan); base = np.zeros(len(k)); picks = []
    sg = np.array([True] * X.M + [False])
    for fi, f in enumerate(FOLDS):
        te, tr = fold == f, fold != f; inner = FOLDS[(fi + 1) % 5]
        sd = np.sqrt(np.mean(V[tr] ** 2)) * np.sqrt(X.M); m, s = lv[tr].mean(), lv[tr].std()
        Z = lambda i, w: np.c_[V[i] / sd, w * (lv[i] - m) / s]
        a, b = np.flatnonzero(tr & (fold != inner)), np.flatnonzero(fold == inner)
        b = rng.choice(b, min(n_pick, len(b)), replace=False)
        best = []
        for ws in ((0.0,), WV):
            sco = {(w, kk): r2(y[b], p) for w in ws for kk, p in zip(KN, knn_mean(Z(b, w), Z(a, w), sg, y[a]).T)}
            best.append(max(sco, key=sco.get))
        for j, (w, kk) in enumerate(best):
            out[te, j] = knn_mean(Z(te, w), Z(tr, w), sg, y[tr], ks=(kk,))[:, 0]
        base[te] = y[tr].mean(); picks.append({"fold": f, "path k": best[0][1], "path + speed k": best[1][1], "speed weight": best[1][0]})
    den = np.sum((y - base) ** 2)
    return out, [1 - np.sum((y - out[:, j]) ** 2) / den for j in (0, 1)], picks


def odd_even(res, k, demean, min_n=10, seed=0, boots=2000):
    """Correlation across players of the mean leftover in odd and even games. -> r, 95% interval, Spearman-Brown, players"""
    d = pd.DataFrame({"r": res, "p": k.nfl_id.to_numpy(), "g": k.game_id.to_numpy(), "pos": k.pos_group.to_numpy()})
    gm = d[["p", "g"]].drop_duplicates().sort_values(["p", "g"]); gm["half"] = gm.groupby("p").cumcount() % 2
    d = d.merge(gm, on=["p", "g"]); a = d.groupby(["p", "half"]).r.agg(["mean", "size"]).unstack()
    a = a[(a["size"].reindex(columns=[0, 1]).fillna(0) >= min_n).all(axis=1)]["mean"]
    if len(a) < 10:
        return np.nan, (np.nan, np.nan), np.nan, len(a), a
    if demean:
        a = a - a.groupby(d.drop_duplicates("p").set_index("p").pos.reindex(a.index)).transform("mean")
    x = a.to_numpy(); c = lambda z: np.corrcoef(z[:, 0], z[:, 1])[0, 1]; rng = np.random.default_rng(seed)
    bs = [c(x[rng.integers(len(x), size=len(x))]) for _ in range(boots)]; r = c(x)
    return r, tuple(np.quantile(bs, [0.025, 0.975])), 2 * r / (1 + r), len(x), a


def rep_speed(D, S):
    t = D["dist"]["rows"]
    k0 = t[(t.kind == "game") & ~t.still & ~t.mostly_filled & (t.pos_group != "LB") & (t["class"] == "turning")]
    L = ["## 6. Is losing speed part of the cut?", "", "Distance version, turning Ks. Outcome: log(leaving / entering speed).", ""]; rows, rel, split = [], [], []
    for nm, k in (("all turning Ks", k0), ("entering at 2 yd/s or more", k0[k0.speed_in >= 2])):
        k = k.reset_index(drop=True); y = k.net_dlogv.to_numpy(float); out, (a, b), picks = speed_loss(k)
        rows.append({"Ks": nm, "n": f"{len(k):,}", "median leaving / entering": f"{np.exp(np.median(y)):.2f}", "SD of the log ratio": f"{y.std():.3f}",
                     "path alone R2": f"{a:.3f}", "path + entering speed R2": f"{b:.3f}", "added": f"{b - a:+.3f}", "left over": f"{1 - b:.1%}"})
        for what, res in (("after path", y - out[:, 0]), ("after path + entering speed", y - out[:, 1])):
            for dm in (True, False):
                r, ci, sb, n, h = odd_even(res, k, dm)
                rel.append({"Ks": nm, "leftover": what, "position means removed": "yes" if dm else "no", "players": n, "odd-even r": f"{r:.2f} ({ci[0]:.2f} to {ci[1]:.2f})",
                            "all-games reliability": f"{sb:.2f}", "SD between players' means": f"{h.to_numpy().mean(1).std() if len(h) else np.nan:.3f}"})
        S["speed"][nm] = picks; sharp = k[X.TURN].abs().max(axis=1).to_numpy() >= 0.5
        for lab, m in (("sharpest step under 0.5", ~sharp), ("sharpest step 0.5 or more", sharp)):
            split.append({"Ks": nm, "part": lab, "n": f"{m.sum():,}", "SD of the log ratio": f"{y[m].std():.3f}", "path alone R2": f"{r2(y[m], out[m, 0]):.3f}",
                          "path + entering speed R2": f"{r2(y[m], out[m, 1]):.3f}"})
    L += [md(pd.DataFrame(rows), index=False), "", "Settings picked inside the training folds: " + json.dumps(S["speed"], default=float), "",
          "By the K's sharpest step, |turn / dp| (added after the first full run). A sharp step covers almost no ground, so he has "
          "nearly stopped by definition; the first group is the fairer test of whether the path costs speed.", "", md(pd.DataFrame(split), index=False), "",
          "### Is the leftover consistent for a player (odd vs. even games)?", "", md(pd.DataFrame(rel), index=False), ""]
    return L


# ================================================================ figures
INK, INK2, GRID, SURF, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb", "#2a78d6", "#eb6834"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": "#c3c2b7", "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt, LinearSegmentedColormap.from_list("blue", RAMP)


def draw_matches(k, Z, sg, qi, nn, d, title, path):
    plt, _ = _plt(); fig, axs = plt.subplots(10, 6, figsize=(12, 20)); P = k[X.KX + X.KY].to_numpy(float); n = X.M + 1
    for r, q in enumerate(qi):
        lim = max(1.0, np.abs(P[np.r_[q, nn[r]]]).max() * 1.1)
        for c, i in enumerate(np.r_[q, nn[r]]):
            ax = axs[r, c]; x, y = P[i, :n], P[i, n:]
            if c and Z[q][sg] @ Z[i][sg] < 0:
                y = -y                                   # matched as its mirror image
            ax.plot(x, y, "-", color=BLUE if c == 0 else INK2, lw=2); ax.plot(x, y, "o", color=BLUE if c == 0 else INK2, ms=4, mec=SURF)
            ax.plot(0, 0, "o", ms=8, mfc=SURF, mec=INK)
            ax.set_xlim(-lim * 0.35, lim); ax.set_ylim(-lim * 0.68, lim * 0.68); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            z = k.iloc[i]
            ax.set_title(("K: " if c == 0 else f"d {np.sqrt(d[r, c - 1]):.2f}: ") + f"{z.pos_group} {z.speed_in:.1f} to {z.speed_out:.1f}, {z.sec:.1f} s", fontsize=8, color=INK2)
    fig.suptitle(f"{title}: each K (blue) and its 5 closest K-core matches from other players\n"
                 "Start = white dot, entering heading = right; speeds in yd/s; mirrored matches are flipped back", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(path, dpi=70); plt.close(fig)


def _density(a):
    v, s, Y, g, sp, ts, var, path = a
    plt, cm = _plt(); lim = [np.quantile(np.abs(Y[:, i]), 0.995) * 1.05 for i in range(3)]
    fig, axs = plt.subplots(3, 9, figsize=(27, 9.4))
    for r, (a, b) in enumerate([(0, 1), (0, 2), (1, 2)]):
        ex = (-lim[a], lim[a], -lim[b], lim[b]); kw = dict(gridsize=45, extent=ex, linewidths=0.1, mincnt=1)
        for c, (nm, C) in enumerate((("Density (log)", None), ("Median speed, yd/s", sp), ("Median s since snap", ts))):
            h = axs[r, c].hexbin(Y[:, a], Y[:, b], C=C, cmap=cm, **(kw | ({"bins": "log"} if C is None else {"reduce_C_function": np.median, "mincnt": 5})))
            fig.colorbar(h, ax=axs[r, c], fraction=0.045); axs[r, c].set_title(nm if r == 0 else "", fontsize=10)
        for c, gg in enumerate(GROUPS):
            m = g == gg; axs[r, 3 + c].hexbin(Y[m, a], Y[m, b], cmap=cm, bins="log", **kw)
            axs[r, 3 + c].set_title(f"{gg}, density (log)" if r == 0 else "", fontsize=10)
        for ax in axs[r]:
            ax.set_xlabel(f"dim {a + 1} ({var[a]:.0%})"); ax.set_ylabel(f"dim {b + 1} ({var[b]:.0%})"); ax.set_xlim(*ex[:2]); ax.set_ylim(*ex[2:])
    fig.suptitle(f"{'distance' if v == 'dist' else v} version, {s}: first 3 dimensions (each K drawn as is and mirrored)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(path, dpi=60); plt.close(fig)


def draw_density(D, S, od, workers=4):
    jobs, L = [], ["### Density plots of the first 3 dimensions", ""]; dbl = lambda a: np.r_[a, a]
    for v in VERS:
        t = D[v]["rows"]; k = t[(t.kind == "game") & ~t.still & ~t.mostly_filled & (t.pos_group != "LB")]
        for s in KSETS:
            sc, P, cap = S["fit"][(v, s)]; Z = sc(k[sc.cols].to_numpy(float)); f = f"density_{v}_{s.replace('-', '')}.png"
            Y = np.r_[Z @ P[:, :3], (Z * np.where(sc.sg, -1, 1)) @ P[:, :3]]                  # both orientations, as fitted
            jobs.append((v, s, Y, dbl(k.pos_group.to_numpy()), dbl(k.speed_avg.to_numpy(float)), dbl(k.since_snap.to_numpy(float)),
                         np.diff(np.r_[0, cap[:3]]), od / f))
            L += [f"![{v} {s}]({f})", ""] if s == "K-core" else [f"[{v}, {s}]({f})", ""]
    with Pool(workers) as pool:
        list(pool.imap_unordered(_density, jobs))
    return L


def draw_ranks(S, od):
    plt, _ = _plt(); fig, axs = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, c in zip(axs, CONDS):
        for i, (_, cl, f, fc, d, dc) in enumerate([z for z in S["fig"] if z[0] == c]):
            for off, m, ci, col, lab in ((0.12, f, fc, BLUE, "Frames"), (-0.12, d, dc, ORANGE, "Distance")):
                ax.plot(100 * np.array(ci), [-i + off] * 2, "-", color=col, lw=2); ax.plot(100 * m, -i + off, "o", color=col, ms=8, mec=SURF, label=lab if i == 0 else None)
                ax.annotate(f"{100 * m:.0f}%", (100 * m, -i + off), xytext=(0, 6 if off > 0 else -14), textcoords="offset points", ha="center", fontsize=8, color=INK2)
        ax.set_title({"faster": "Replayed faster", "slower": "Replayed slower", "noise 1x": "Noise 1x", "noise 2x": "Noise 2x"}[c], fontsize=10)
        ax.set_yticks([0, -1, -2], [x.capitalize() for x in CLASSES]); ax.set_ylim(-2.5, 0.5); ax.set_xlim(0, 105); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
        ax.set_xlabel("True partner in closest 1%, % of Ks")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
    fig.suptitle("K-core: how often a replayed K finds its original (chance 1%)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(od / "ranks.png", dpi=90); plt.close(fig)


# ================================================================ run
SCALING = {"load": 1, "constants": 1, "tables": 1, "save": 1, "masking": 1, "PCA": 1, "density plots": 1, "closest matches": 1,
           "replay and noise ranks": 1, "replay report": 1, "start shift": 1, "speed loss": 2}      # cost ~ plays ** this


def analyse(cfg, od, workers, plays=None, seed=0):
    tm = {}; t0 = time.time()

    def lap(n):
        nonlocal t0
        tm[n] = time.time() - t0; t0 = time.time(); print(f"{n}: {tm[n]:.1f} s", flush=True)
    units = cutnoise.real_units(cfg, cutnoise.N_REAL_PER_PLAYER); reps = data.drill_reps(cfg); full = len(units)
    if plays:
        rng = np.random.default_rng(seed); units = units[units.unit_id.isin(rng.permutation(np.sort(units.unit_id))[:plays])]
        reps = reps.iloc[np.sort(rng.permutation(len(reps))[:int(len(reps) * plays / full)])]
    games = data.game_trajectories(units, cfg, pre_snap=True); drills = data.drill_trajectories(reps, cfg); X.assert_dev(games + drills); lap("load")
    ctx, cnt = X.fit_ctx(games, cfg, workers); lap("constants")
    D, moves, n = build_tables(games, drills, ctx, cfg, workers); gid = units.set_index("unit_id").game_id; cuts = {}
    for v in VERS:
        t = D[v]["rows"]; t["class"], cuts[v] = classify(t); t["game_id"] = np.where(t.kind == "game", t.id.map(gid), -1)
    lap("tables")
    dd = out_dir(cfg, "data") if plays is None else od
    for v in VERS:
        D[v]["rows"].to_parquet(dd / f"fixedlen_{v}.parquet", index=False)
    lap("save")
    S = {"counts": {}, "fit": {}, "ranks": {}, "fig": [], "speed": {}}
    mask = rep_masking(D, moves); lap("masking")
    pc = rep_pca(D, S); lap("PCA")
    den = draw_density(D, S, od); lap("density plots")
    mat = rep_matches(D, S, od); lap("closest matches")
    rep_ranks(D, S); lap("replay and noise ranks")
    rp = rep_replay(S, od); draw_ranks(S, od); lap("replay report")
    sh = rep_shift(D, S); lap("start shift")
    sp = rep_speed(D, S); lap("speed loss")
    if plays is None:
        for v in VERS:
            S["ranks"][v].to_parquet(od / f"ranks_{v}.parquet", index=False)
    nd = sum(D["dist"]["rows"].groupby("kind").id.nunique().reindex(["drill"]).fillna(0))
    H = ["# Fixed-length movement rows: results", "", f"{len(games):,} plays from {units.nfl_id.nunique()} development players, and "
         f"{len(drills):,} drill reps ({int(nd):,} with rows). Drills and LB are never in a fit. Settings: LOG.md, 2026-12-22.", "", "<!-- SUMMARY -->", ""]
    e = pd.DataFrame({"speed yd/s": ctx.eff["frames"][:, 0], **{f"{v}: {w}": (np.rad2deg(ctx.eff[v][:, i]) if i == 1 else ctx.eff[v][:, i])
                                                               for v in VERS for i, w in ((1, "net turn, deg"), (2, "net dlogv"))}})
    T = ["## 7. Constants and timing", "", "Effort noise thresholds:", "", md(e, ".3g", False), "",
         *[f"- {v}: turning = total turn / progress above {a:.3f}; braking or driving = |net dlogv| / progress at or above {b:.3f}" for v, (a, b) in cuts.items()],
         f"- 95th percentile of acceleration: {int((cnt < X.V_BIN_MIN).sum())} of {len(cnt)} speed bins had under {X.V_BIN_MIN} frames and took the nearest bin",
         "- Seconds per stage: " + ", ".join(f"{a} {b:.0f}" for a, b in tm.items()), ""]
    (od / "report.md").write_text("\n".join(H + mask + rp + pc + den + mat + sh + sp + T))
    if plays:
        fac = full / plays; est = {k: s * fac ** SCALING[k] for k, s in tm.items()}
        print(f"subset total {sum(tm.values()):.0f} s; upper estimate for the full run {sum(est.values()) / 60:.0f} min")
        print({k: round(s / 60, 1) for k, s in est.items()})
    print("K-core verdict:", S["verdict"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["time", "run"])
    ap.add_argument("--plays", type=int, default=1000); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    cfg = load_config()
    if a.what == "time":
        analyse(cfg, out_dir(cfg, "reports", "fixedlen", "pilot"), a.workers, a.plays)
    else:
        analyse(cfg, out_dir(cfg, "reports", "fixedlen"), a.workers)
