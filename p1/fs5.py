"""Milestone 4, FS5: which set works best together? (rules in LOG.md, all logged before running)

    .venv/bin/python -m p1.fs5 --time        # time one forward step, project the total, stop
    .venv/bin/python -m p1.fs5               # full run (arms A-D and A-E)

Score = equal parts (rescaled for chance) of drill naming, cross-tempo drill naming and game matching.
- Drill naming: FS4b representation (20 points over the first 20 yd), no flipping: every pair is compared as is and
  mirrored (the whole set's signed columns negated together) and the smaller distance kept. kNN (k = 5) from other
  players of the same position group.
- Cross-tempo: thirds by average speed within drill x position group (training cut points; cells with < 15 training
  reps left out), slow and fast neighbour sets equal in size per cell.
- Game matching: features computed only from the path inside a 5-yd piece (original and copy: warp 0.8 / 1.2, noise
  0.03 yd), 11 points over the piece's own progress, as is vs mirrored; the original must beat 1,000 random
  distractors from other plays of the same group. Game clips end at the play-ending event.
Forward and backward search per fold and arm, up to 10 columns, RAND as control. Set size: the smallest set within
one SE of the best training score. Fold agreement (small M1: segments, mirrored k-means types, K = 8) is reported
only. Chosen sets are scored on the held-out fold.
-> out/reports/fs5/ (report.md, paths.csv, chosen.csv, timing.json, progress.log)
"""
import argparse
import itertools
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit, prange
from sklearn.metrics import adjusted_rand_score

from . import data, features as F, fs4b
from .common import load_config, out_dir
from .preprocess import add_noise, prep, prep_params, time_warp
from .scoring import (assign, bal_acc, chance, counts, dist2, equal_refs, hit_prob, knn, mirror, mirror_kmeans,
                      mirror_z, tempo_thirds)

RAND = "RAND"
DRILL_PTS, DRILL_SPAN, MIN_OV = 20, 20.0, 5
GWIN, GPTS, NWIN, N_DIS = 5.0, 11, 3, 1000
RATE, RATE_CHECK, CAL_N, MINLEN = 3.0, (2.0, 4.0), 1500, 2
K_TYPES, MAX_SET, N_BOOT, MIN_CELL = 8, 10, 200, 15
PARTS = ["drill", "cross", "match"]


# ================================================================ columns
def columns(cfg):
    drops = set(json.loads((out_dir(cfg, "reports", "fs123") / "summary.json").read_text())["fs1_dropped_columns"])
    return [c for c in F.columns(False) if c not in drops and c != "A5_w5"] + [RAND]


def base(c):
    return RAND if c == RAND else F.base_of(c)


def circ(c):
    return c != RAND and F.is_circular(c)


def signed(c):
    return c != RAND and F.is_signed(c)


def expand(fdf, cols):
    out = []
    for c in cols:
        v = fdf[c].to_numpy(float)
        out += [np.cos(v), np.sin(v)] if circ(c) else [v]
    return np.stack(out, 1).astype(np.float32)


def dim_map(cols):
    dims, sg, k = {}, [], 0
    for c in cols:
        if circ(c):
            dims[c] = [k, k + 1]; sg += [False, signed(c)]; k += 2
        else:
            dims[c] = [k]; sg += [signed(c)]; k += 1
    return dims, np.array(sg)


def traj_progress(s):
    Pt, off = np.empty(len(s)), 0.0
    pc = s.piece.to_numpy(); p = s.p.to_numpy()
    for k in np.unique(pc):
        m = pc == k
        Pt[m] = p[m] + off; off += p[m][-1]
    return Pt


def curve(fdf, cols, Pt, q):
    """Sample each column at progress points q (NaN outside / next to NaN). No flipping."""
    n = len(Pt)
    i1 = np.clip(np.searchsorted(Pt, q), 0, n - 1); i0 = np.clip(i1 - 1, 0, n - 1)
    outside = (q > Pt[-1] + 1e-9) | (q < Pt[0] - 1e-9)

    def samp(v):
        o = np.interp(q, Pt, v)
        o[~np.isfinite(v[i0]) | ~np.isfinite(v[i1]) | outside] = np.nan
        return o
    out = {}
    for c in cols:
        v = fdf[c].to_numpy(float)
        out[c] = np.r_[samp(np.cos(v)), samp(np.sin(v))] if circ(c) else samp(v)
    return out


def pieces_of(piece):
    b = np.flatnonzero(np.diff(piece) != 0) + 1
    return np.r_[0, b], np.r_[b, len(piece)]


def featurise(x, y, P, cols, seed, start="first"):
    pr = prep(x, y, start=start, p=P); s = pr.steps
    if len(s) < 2:
        return None, None, pr
    f = F.compute(s, games=False, step=P.get("step_yd", 0.5), L=P.get("L", 1.0))
    f[RAND] = np.random.default_rng(seed).normal(size=len(f))
    return s, f, pr


# ================================================================ workers
def drill_worker(tr):
    P, cols = tr["_P"], tr["_cols"]
    s, f, pr = featurise(tr["x"], tr["y"], P, cols, int(tr["id"]) + 303, start="move")
    meta = {k: tr[k] for k in ("id", "nfl_id", "pos_group", "split", "drill", "drill_type")}
    meta["avg_speed"] = float(pr.frames.speed.mean()) if len(pr.frames) else np.nan
    if s is None:
        return meta, None
    Pt = traj_progress(s)
    return meta, {"E": expand(f, cols), "piece": s.piece.to_numpy(), "psi": s.psi.to_numpy(float),
                  "spd": s.speed.to_numpy(float), "prog": float(Pt[-1]),
                  "samp": curve(f, cols, Pt, np.linspace(0.0, DRILL_SPAN, DRILL_PTS))}


def piece_curve(x, y, P, cols, seed):
    """Features from the path inside the piece only; 11 points over the piece's own progress."""
    s, f, _ = featurise(x, y, P, cols, seed)
    if s is None:
        return None
    Pt = traj_progress(s)
    return curve(f, cols, Pt, np.linspace(0.0, Pt[-1], GPTS))


def game_worker(tr):
    P, cols = tr["_P"], tr["_cols"]
    rid = int(tr["id"]); rng = np.random.default_rng(rid + 404)
    meta = {k: tr[k] for k in ("id", "nfl_id", "pos_group", "split")}
    s, f, _ = featurise(tr["x"], tr["y"], P, cols, rid + 405)
    if s is None:
        return meta, None
    Pt = traj_progress(s); t = s.t.to_numpy(); n = len(tr["x"])
    res = {"E": expand(f, cols), "piece": s.piece.to_numpy(), "psi": s.psi.to_numpy(float), "prog": float(Pt[-1]),
           "spd": s.speed.to_numpy(float), "wins": None, "copy": None, "why": "ok"}
    if Pt[-1] < GWIN:
        res["why"] = "short"; return meta, res
    wins, frames = [], []
    for k, p0 in enumerate(rng.uniform(0.0, Pt[-1] - GWIN, NWIN)):
        ta, tb = np.interp([p0, p0 + GWIN], Pt, t)
        fa, fb = int(np.floor(ta / 0.1 + 1e-9)), min(int(np.ceil(tb / 0.1 - 1e-9)), n - 1)
        frames.append((fa, fb))
        wins.append(piece_curve(tr["x"][fa:fb + 1], tr["y"][fa:fb + 1], P, cols, rid * 10 + k))
    if wins[0] is None:
        res["why"] = "piece_short"; return meta, res
    res["wins"] = wins
    fa, fb = frames[0]
    fac = float(rng.choice([0.8, 1.2]))
    x, y = time_warp(tr["x"][fa:fb + 1], tr["y"][fa:fb + 1], fac)
    x, y = add_noise(x, y, sd=0.03, rng=rng)
    res["copy"] = piece_curve(x, y, P, cols, rid * 10 + 7)
    if res["copy"] is None:
        res["why"] = "copy_short"
    return meta, res


# ================================================================ segmentation (small M1, step 1)
@njit(cache=True)
def _dp(Z, a, n, beta, minlen, starts):
    d = Z.shape[1]
    starts[a] = True
    if n < 2 * minlen:
        for i in range(1, n):
            starts[a + i] = False
        return 1
    Sx = np.zeros(n + 1); Sxx = np.zeros(n + 1)
    Sy = np.zeros((n + 1, d)); Sxy = np.zeros((n + 1, d)); Syy = np.zeros((n + 1, d))
    for i in range(n):
        Sx[i + 1] = Sx[i] + i; Sxx[i + 1] = Sxx[i] + i * i
        for k in range(d):
            y = Z[a + i, k]
            Sy[i + 1, k] = Sy[i, k] + y; Sxy[i + 1, k] = Sxy[i, k] + i * y; Syy[i + 1, k] = Syy[i, k] + y * y
    Fv = np.full(n + 1, np.inf); Fv[0] = 0.0
    bk = np.zeros(n + 1, np.int64)
    for j in range(minlen, n + 1):
        best = np.inf; bi = 0
        for i in range(0, j - minlen + 1):
            if Fv[i] == np.inf:
                continue
            m = j - i
            sx = Sx[j] - Sx[i]; vx = (Sxx[j] - Sxx[i]) - sx * sx / m
            c = 0.0
            for k in range(d):
                sy = Sy[j, k] - Sy[i, k]
                r = (Syy[j, k] - Syy[i, k]) - sy * sy / m
                if vx > 1e-12:
                    cv = (Sxy[j, k] - Sxy[i, k]) - sx * sy / m
                    r -= cv * cv / vx
                c += r
            v = Fv[i] + c + beta
            if v < best:
                best = v; bi = i
        Fv[j] = best; bk[j] = bi
    for i in range(1, n):
        starts[a + i] = False
    j = n; cnt = 0
    while j > 0:
        i = bk[j]; starts[a + i] = True; cnt += 1; j = i
    return cnt


@njit(parallel=True, cache=True)
def segment(Z, pa, pb, beta, minlen, starts):
    cnt = np.zeros(len(pa), np.int64)
    for k in prange(len(pa)):
        cnt[k] = _dp(Z, pa[k], pb[k] - pa[k], beta, minlen, starts)
    return cnt


def calibrate(Z, pa, pb, prog, starts, target, beta0):
    def rate(b):
        return 10.0 * segment(Z, pa, pb, b, MINLEN, starts).sum() / prog
    lo, hi = beta0 / 3, beta0 * 3
    rl, rh = rate(lo), rate(hi)
    while rl < target:
        lo /= 4; rl = rate(lo)
    while rh > target:
        hi *= 4; rh = rate(hi)
    mid, r = lo, rl
    for _ in range(40):
        mid = np.sqrt(lo * hi); r = rate(mid)
        if abs(r - target) <= 0.01 * target:
            break
        if r > target:
            lo = mid
        else:
            hi = mid
    return mid, r


def rows_of(pa, pb):
    L = pb - pa
    return np.repeat(pa - np.r_[0, np.cumsum(L)[:-1]], L) + np.arange(L.sum())


def sd2_of(X, is_c):
    if is_c:
        h = X.shape[1] // 2
        return float(np.nanvar(X[:, :h]) + np.nanvar(X[:, h:]))
    return float(np.nanvar(X))


def pair_mats(A, B, c, min_ov):
    """As-is and (for signed columns) mirrored squared-distance matrices; B is the side that is mirrored."""
    D = dist2(A, B, circ(c), min_ov)
    return D, (dist2(A, mirror(B, True, circ(c)), circ(c), min_ov) if signed(c) else None)


# ================================================================ the experiment
class FS5:
    def __init__(self, cfg, workers, cols=None):
        self.cfg = cfg; self.nf = cfg["splits"]["n_folds"]
        P = prep_params(cfg)
        self.cols = cols or columns(cfg); self.ci = {c: i for i, c in enumerate(self.cols)}
        self.dims, self.sg = dim_map(self.cols)
        cols = self.cols
        # ---- drills: the FS4b task
        reps = data.drill_reps(cfg)
        reps["drill"] = reps.drill_name.replace(fs4b.MERGE)
        nd = reps.drill.value_counts(); r2 = reps[reps.drill.isin(nd[nd >= fs4b.MIN_DRILL].index)]
        gd = r2.groupby(["pos_group", "drill"]).size(); gd = gd[gd >= fs4b.MIN_GROUP_DRILL]
        ng = gd.groupby(level=0).size(); groups = sorted(ng[ng >= fs4b.MIN_GROUP_DRILLS].index)
        task = set(map(tuple, gd[gd.index.get_level_values(0).isin(groups)].index))
        use = reps[[(g, d) in task for g, d in zip(reps.pos_group, reps.drill)]].reset_index(drop=True)
        trs = data.drill_trajectories(use, cfg)
        um = use.set_index("rep_id")
        for t in trs:
            t.update(_P=P, _cols=cols, drill=um.loc[t["id"], "drill"])
        assert not any(t["split"] == "test" for t in trs)
        print(f"drills: {len(trs)} development reps in the naming task", flush=True)
        t0 = time.time()
        with Pool(workers) as pool:
            dres = [r for r in pool.imap(drill_worker, trs, chunksize=8) if r[1] is not None]
            print(f"  drills featurised, {time.time() - t0:.0f}s", flush=True)
            gs = data.game_sample(cfg, per_group=20, plays=30, seed=0)
            gtr = data.game_trajectories(gs, cfg)                 # clips end at the play-ending event
            assert not any(t["split"] == "test" for t in gtr)
            for t in gtr:
                t.update(_P=P, _cols=cols)
            gres = [r for r in pool.imap(game_worker, gtr, chunksize=8) if r[1] is not None]
            print(f"  games featurised ({len(gres)} plays), {time.time() - t0:.0f}s", flush=True)
        self.why = pd.Series([r[1]["why"] for r in gres]).value_counts().to_dict()

        allp = sorted({m["nfl_id"] for m, _ in dres} | {m["nfl_id"] for m, _ in gres})
        self.players = np.array(allp); pix = {p: i for i, p in enumerate(allp)}
        psplit = {}
        for m, _ in dres + gres:
            psplit[m["nfl_id"]] = m["split"]
        self.psplit = np.array([psplit[p] for p in allp])

        # ---- step store (drill reps, game plays) for the small M1
        E, PSI, SPD, units, pa_all, pb_all, pu = [], [], [], [], [], [], []
        row = 0
        for kind, R in (("drill", dres), ("game", gres)):
            for m, r in R:
                n = len(r["E"]); a, b = pieces_of(r["piece"])
                u = len(units)
                units.append({"kind": kind, "id": m["id"], "p": pix[m["nfl_id"]], "split": m["split"],
                              "g": m["pos_group"], "prog": r["prog"], "row0": row, "row1": row + n})
                pa_all.append(a + row); pb_all.append(b + row); pu.append(np.full(len(a), u))
                E.append(r["E"]); PSI.append(r["psi"]); SPD.append(r["spd"]); row += n
        self.E = np.concatenate(E); self.PSI = np.concatenate(PSI)
        # per-step targets (Part 2): backward differences within a piece; first step of a piece = NaN
        lv = np.log(np.maximum(np.concatenate(SPD), 0.5))
        first = np.zeros(len(self.E), bool); first[np.concatenate(pa_all)] = True
        self.TURN = np.where(first, np.nan, np.r_[np.nan, np.diff(self.PSI)])
        self.DLV = np.where(first, np.nan, np.r_[np.nan, np.diff(lv)])
        self.U = pd.DataFrame(units)
        self.pa = np.concatenate(pa_all); self.pb = np.concatenate(pb_all); self.pu = np.concatenate(pu)
        print(f"  steps: {len(self.E)} rows x {self.E.shape[1]} dims; {len(self.U)} units", flush=True)

        # ---- drill naming
        self.DM = pd.DataFrame([m for m, _ in dres])
        cls = sorted(set(zip(self.DM.pos_group, self.DM.drill))); cix = {c: i for i, c in enumerate(cls)}
        self.lab = np.array([cix[(g, d)] for g, d in zip(self.DM.pos_group, self.DM.drill)])
        self.cls_group = np.array([g for g, _ in cls]); self.groups = groups; self.ncls = len(cls)
        self.dpix = np.array([pix[p] for p in self.DM.nfl_id])
        self.chance_d = chance(self.cls_group, groups)
        self.cell = np.array([f"{g} | {d}" for g, d in zip(self.DM.pos_group, self.DM.drill)], object)
        self.XD = {c: np.stack([r["samp"][c] for _, r in dres]) for c in cols}
        self.gidx = {g: np.flatnonzero(self.DM.pos_group.to_numpy() == g) for g in groups}
        t1 = time.time()
        self.D2, self.D2m = {}, {}
        for g, ix in self.gidx.items():
            mats = [pair_mats(self.XD[c][ix], self.XD[c][ix], c, MIN_OV) for c in cols]
            self.D2[g] = np.stack([m[0] for m in mats])
            self.D2m[g] = {i: m[1] for i, m in enumerate(mats) if m[1] is not None}
        print(f"  drill distance matrices (as is + mirrored), {time.time() - t1:.0f}s", flush=True)

        # ---- game matching
        W, Q, wmeta, qmeta = {c: [] for c in cols}, {c: [] for c in cols}, [], []
        for m, r in gres:
            if r["wins"] is None or r["copy"] is None:
                continue
            for k, w in enumerate(r["wins"]):
                if w is None:
                    continue
                wmeta.append({"play": m["id"], "p": pix[m["nfl_id"]], "g": m["pos_group"], "k": k})
                for c in cols:
                    W[c].append(w[c])
            qmeta.append({"play": m["id"], "p": pix[m["nfl_id"]], "g": m["pos_group"]})
            for c in cols:
                Q[c].append(r["copy"][c])
        self.WM = pd.DataFrame(wmeta); self.QM = pd.DataFrame(qmeta)
        self.XW = {c: np.stack(W[c]) for c in cols}; self.XQ = {c: np.stack(Q[c]) for c in cols}
        self.ggroups = sorted(self.WM.g.unique())
        self.Q2, self.Q2m, self.gq, self.gw, self.qorig = {}, {}, {}, {}, {}
        t1 = time.time()
        for g in self.ggroups:
            wi = np.flatnonzero(self.WM.g.to_numpy() == g); qi = np.flatnonzero(self.QM.g.to_numpy() == g)
            self.gw[g], self.gq[g] = wi, qi
            wp = self.WM.play.to_numpy()[wi]; wk = self.WM.k.to_numpy()[wi]
            loc = {p: i for i, (p, k) in enumerate(zip(wp, wk)) if k == 0}
            self.qorig[g] = np.array([loc[p] for p in self.QM.play.to_numpy()[qi]])
            mats = [pair_mats(self.XQ[c][qi], self.XW[c][wi], c, MIN_OV) for c in cols]
            self.Q2[g] = np.stack([m[0] for m in mats])
            self.Q2m[g] = {i: m[1] for i, m in enumerate(mats) if m[1] is not None}
        # share of game windows with fewer than MIN_OV defined points, per column (windowed features need half a
        # window on each side of the piece)
        self.win_undef = {c: float((np.isfinite(self.XW[c]).sum(1) / (2 if circ(c) else 1) < MIN_OV).mean())
                          for c in cols}
        print(f"  game windows {len(self.WM)}, copies {len(self.QM)} (plays: {self.why}), {time.time() - t1:.0f}s",
              flush=True)
        self.beta_cache = {}

    # ------------------------------------------------------------ per fold
    def fold(self, f):
        S = {"f": f}
        trp = self.psplit != f"fold{f}"
        S["trp"] = trp
        dtr = trp[self.dpix]; S["dtr"] = dtr
        S["sd_d"] = np.array([sd2_of(self.XD[c][dtr], circ(c)) for c in self.cols])
        S["sd_g"] = np.array([sd2_of(self.XW[c][trp[self.WM.p.to_numpy()]], circ(c)) for c in self.cols])
        third, out = tempo_thirds(self.DM.avg_speed.to_numpy(), self.cell, dtr, MIN_CELL)
        S["tempo_left_out"] = out
        S["slow_q"], S["fast_q"] = third == 0, third == 2
        S["slow_r"], S["fast_r"] = equal_refs(np.where(dtr, third, -1), self.cell, dtr,
                                              np.random.default_rng(500 + f))
        # small-M1 block: calibration drill reps (training) + all game plays
        U = self.U
        rng = np.random.default_rng(100 + f)
        dr = U[(U.kind == "drill") & trp[U.p.to_numpy()]]
        cal = dr.iloc[rng.permutation(len(dr))[:CAL_N]].index.to_numpy()
        games = U[U.kind == "game"].index.to_numpy()
        hdr = U[(U.kind == "drill") & ~trp[U.p.to_numpy()]].index.to_numpy()      # held-out drill reps (role 3)
        blk = np.r_[cal, games, hdr]
        role = np.r_[np.zeros(len(cal)), np.full(len(games), 2), np.full(len(hdr), 3)].astype(int)
        rows = rows_of(U.row0.to_numpy()[blk], U.row1.to_numpy()[blk])
        Ecal = self.E[rows_of(U.row0.to_numpy()[cal], U.row1.to_numpy()[cal])]
        mu = np.nanmean(Ecal, 0); sd = np.nanstd(Ecal, 0)
        for c in self.cols:
            if circ(c):
                i, j = self.dims[c]
                sd[i] = sd[j] = np.sqrt(sd[i] ** 2 + sd[j] ** 2)
        sd[sd == 0] = 1
        Eb = self.E[rows]
        S["Z"] = np.nan_to_num((Eb - mu) / sd).astype(np.float32)
        S["R"] = np.where(np.isfinite(Eb), Eb, mu).astype(np.float32)
        off = np.r_[0, np.cumsum(U.row1.to_numpy()[blk] - U.row0.to_numpy()[blk])[:-1]]
        bpos = {u: k for k, u in enumerate(blk)}
        sel = np.isin(self.pu, blk)
        bk = np.array([bpos[u] for u in self.pu[sel]])
        S["pa"] = self.pa[sel] - U.row0.to_numpy()[self.pu[sel]] + off[bk]
        S["pb"] = self.pb[sel] - U.row0.to_numpy()[self.pu[sel]] + off[bk]
        S["p_role"] = role[bk]; S["p_player"] = U.p.to_numpy()[self.pu[sel]]; S["p_unit"] = self.pu[sel]
        S["turn"], S["dlv"] = self.TURN[rows], self.DLV[rows]
        S["cal_prog"] = U.prog.to_numpy()[cal]; S["cal_player"] = U.p.to_numpy()[cal]
        S["starts"] = np.zeros(len(rows), bool); S["rows"] = rows
        return S

    # ------------------------------------------------------------ parts
    def _combine(self, w, idx, M, Mm):
        Da = np.tensordot(w, M[idx], 1)
        extra = [(wk, k) for wk, k in zip(w, idx) if k in Mm]
        if not extra:
            return Da
        Dm = np.zeros_like(Da)
        for wk, k in zip(w, idx):                              # no subtraction: inf - inf would give NaN
            Dm += wk * (Mm[k] if k in Mm else M[k])
        return np.minimum(Da, Dm)

    def drill_counts(self, cs, S, held):
        w = np.array([1.0 / S["sd_d"][self.ci[c]] for c in cs]) / len(cs)
        idx = [self.ci[c] for c in cs]
        tr = S["dtr"]; q_all = ~tr if held else tr
        modes = [(q_all, tr), (q_all & S["fast_q"], S["slow_r"]), (q_all & S["slow_q"], S["fast_r"])]
        C = np.zeros((3, len(self.players), self.ncls, 2))
        for g, ix in self.gidx.items():
            D = self._combine(w, idx, self.D2[g], self.D2m[g])
            for m, (q, r) in enumerate(modes):
                pred = knn(D, self.lab[ix], self.dpix[ix], q[ix], r[ix], self.ncls)
                C[m] += counts(pred, self.lab[ix], self.dpix[ix], q[ix], len(self.players), self.ncls)
        return C

    def match_counts(self, cs, S, held):
        w = np.array([1.0 / S["sd_g"][self.ci[c]] for c in cs]) / len(cs)
        idx = [self.ci[c] for c in cs]
        H = np.zeros((len(self.players), 2))
        trp = S["trp"]
        for g in self.ggroups:
            qi, wi = self.gq[g], self.gw[g]
            qp = self.QM.p.to_numpy()[qi]; wp = self.WM.p.to_numpy()[wi]
            qsel = ~trp[qp] if held else trp[qp]
            wsel = np.ones(len(wi), bool) if held else trp[wp]
            if not qsel.any():
                continue
            D = self._combine(w, idx, self.Q2[g], self.Q2m[g])
            qs = np.flatnonzero(qsel)
            sub = D[np.ix_(qs, np.flatnonzero(wsel))]
            d0 = D[qs, self.qorig[g][qs]]
            same = self.QM.play.to_numpy()[qi][qs][:, None] == self.WM.play.to_numpy()[wi][wsel][None, :]
            r = ((sub <= d0[:, None]) & ~same).sum(1); N = (~same).sum(1)
            np.add.at(H[:, 0], qp[qs], hit_prob(r, N, N_DIS)); np.add.at(H[:, 1], qp[qs], 1)
        return H

    def evaluate(self, cs, S, held=False):
        return {"C": self.drill_counts(cs, S, held), "H": self.match_counts(cs, S, held)}

    def parts(self, ev, w):
        Cs = np.einsum("p,mpkj->mkj", w, ev["C"])
        ba, _ = bal_acc(Cs, self.cls_group, self.groups)
        acc, cross = ba[0], (ba[1] + ba[2]) / 2
        H = w @ ev["H"]; match = H[0] / H[1]
        raw = {"drill": acc, "cross": cross, "match": match}
        cd, cm = self.chance_d, 1 / (N_DIS + 1)
        sc = {"drill": (acc - cd) / (1 - cd), "cross": (cross - cd) / (1 - cd), "match": (match - cm) / (1 - cm)}
        return raw, sc, float(np.mean(list(sc.values())))

    def train_score(self, cs, S):
        ev = self.evaluate(cs, S)
        return self.parts(ev, S["trp"].astype(float))[2], ev

    # ------------------------------------------------------------ small M1 (fold agreement, report only)
    def zmat(self, cs, S):
        d = [k for c in cs for k in self.dims[c]]
        return np.ascontiguousarray(S["Z"][:, d], dtype=np.float64)

    def beta_for(self, Z, S, rate, players=None):
        m = S["p_role"] == 0
        cp = np.ones(len(S["cal_player"]), bool)
        if players is not None:
            m &= np.isin(S["p_player"], players); cp = np.isin(S["cal_player"], players)
        key = (S["f"], rate, Z.shape[1])
        beta, r = calibrate(Z, S["pa"][m], S["pb"][m], S["cal_prog"][cp].sum(), S["starts"], rate,
                            self.beta_cache.get(key, 1.0 * Z.shape[1]))
        self.beta_cache[key] = beta
        return beta, r

    def describe(self, S, cs, pa, pb):
        """Segment descriptors (no flipping): columns at 5 points + log length; signed-dimension mask."""
        d = [k for c in cs for k in self.dims[c]]
        rows = rows_of(pa, pb); st = S["starts"][rows]
        first = np.flatnonzero(st); last = np.r_[first[1:] - 1, len(rows) - 1]
        a, b = rows[first], rows[last]
        pos = a[:, None] + np.linspace(0, 1, 5)[None, :] * (b - a)[:, None]
        lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, b[:, None]); w = (pos - lo)[..., None]
        R = S["R"][:, d]
        V = R[lo] * (1 - w) + R[hi] * w                                  # (nseg, 5, dims)
        desc = np.c_[V.reshape(len(a), -1), np.log((b - a + 1) * 0.5)]
        sgn = np.r_[np.repeat(self.sg[d][None, :], 5, 0).ravel(), False]
        return desc, sgn, np.cumsum(st) - 1

    def fold_agreement(self, cs, S, rate=RATE):
        f = S["f"]
        Z = self.zmat(cs, S)
        trp = np.flatnonzero(S["trp"])
        lab_m = (S["p_role"] == 2) & np.isin(S["p_player"], trp)
        labels = []
        for g in [k for k in range(self.nf) if k != f]:
            inner = trp[self.psplit[trp] != f"fold{g}"]
            beta, _ = self.beta_for(Z, S, rate, players=inner)
            fit_m = np.isin(S["p_player"], inner) & (S["p_role"] != 3)
            segment(Z, S["pa"][fit_m], S["pb"][fit_m], beta, MINLEN, S["starts"])
            V, sgn, _ = self.describe(S, cs, S["pa"][fit_m], S["pb"][fit_m])
            Zd, mu, sd = mirror_z(V, sgn)
            C, _, _, _ = mirror_kmeans(Zd, sgn, K_TYPES, n_init=5, seed=0)
            segment(Z, S["pa"][lab_m], S["pb"][lab_m], beta, MINLEN, S["starts"])
            Vl, _, segid = self.describe(S, cs, S["pa"][lab_m], S["pb"][lab_m])
            labels.append(assign((Vl - mu) / sd, C, sgn)[0][segid])
        return float(np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(labels, 2)]))


# ================================================================ search
def forward(X, S, cand, log, label):
    path, chosen, t0 = [], [], time.time()
    first = {}
    for step in range(MAX_SET):
        opts = [c for c in cand if base(c) not in {base(x) for x in chosen}]
        if not opts:
            break
        res = []
        for c in opts:
            sc, ev = X.train_score(chosen + [c], S)
            res.append((sc, c, ev))
            if step == 0:
                first[c] = sc
        sc, c, ev = max(res, key=lambda r: r[0])
        chosen = chosen + [c]
        path.append({"set": list(chosen), "added": c, "score": sc, "ev": ev})
        log(f"    {label} forward {step + 1}: +{c} score {sc:.3f} ({len(opts)} evals, {time.time() - t0:.0f}s)")
        if c == RAND:
            break
    return path, first


def backward(X, S, cand, first, log, label):
    bases = list(dict.fromkeys(base(c) for c in cand if c != RAND))
    start = [max([c for c in cand if base(c) == b], key=lambda c: first[c]) for b in bases] + [RAND]
    cur = list(start); sc, ev = X.train_score(cur, S)
    path = [{"set": list(cur), "removed": None, "score": sc, "ev": ev}]
    t0 = time.time()
    while len(cur) > 1:
        res = []
        for c in cur:
            rest = [x for x in cur if x != c]
            s2, e2 = X.train_score(rest, S)
            res.append((s2, c, e2))
        sc, c, ev = max(res, key=lambda r: r[0])
        cur = [x for x in cur if x != c]
        path.append({"set": list(cur), "removed": c, "score": sc, "ev": ev})
        log(f"    {label} backward -> {len(cur)}: -{c} score {sc:.3f} ({time.time() - t0:.0f}s)")
    return path


def choose(X, path, direction, boots):
    """Smallest eligible set within one SE of the best training score (RAND control: forward sizes before RAND
    is added; backward sets after RAND is removed, up to MAX_SET)."""
    elig = [p for p in path if RAND not in p["set"] and len(p["set"]) <= MAX_SET]
    if not elig:
        return None
    for p in elig:
        p["se"] = float(np.std([X.parts(p["ev"], w)[2] for w in boots]))
    best = max(elig, key=lambda p: p["score"])
    within = [p for p in elig if best["score"] - p["score"] <= best["se"]]
    return min(within, key=lambda p: len(p["set"]))


def run(X, arms, folds, od, log, tag=""):
    rows_path, rows_chosen = [], []
    for f in folds:
        S = X.fold(f)
        trp = np.flatnonzero(S["trp"])
        rng = np.random.default_rng(1000 + f)
        boots = []
        for _ in range(N_BOOT):
            w = np.zeros(len(X.players)); np.add.at(w, rng.choice(trp, len(trp)), 1.0); boots.append(w)
        hw = (~S["trp"]).astype(float); tw = S["trp"].astype(float)
        log(f"fold {f}: {len(trp)} training players; tempo cells left out: {S['tempo_left_out']}")
        first_all = {}
        for arm, cand in arms.items():
            fw, first = forward(X, S, cand, log, f"{tag}f{f} {arm}")
            first_all.update(first)
            bw = backward(X, S, cand, {c: first_all[c] for c in cand}, log, f"{tag}f{f} {arm}")
            for direction, path in (("forward", fw), ("backward", bw)):
                ch = choose(X, path, direction, boots)
                for p in path:
                    if len(p["set"]) > MAX_SET + 1:
                        continue
                    traw, tsc, tscore = X.parts(p["ev"], tw)
                    hraw, hsc, hscore = X.parts(X.evaluate(p["set"], S, held=True), hw)
                    rows_path.append({"fold": f, "arm": arm, "direction": direction, "size": len(p["set"]),
                                      "step": p.get("added") or p.get("removed") or "start",
                                      "set": " ".join(p["set"]), "train_score": tscore, "held_score": hscore,
                                      "se": p.get("se", np.nan), "chosen": ch is not None and p is ch,
                                      **{f"train_{k}": v for k, v in tsc.items()},
                                      **{f"held_{k}": v for k, v in hsc.items()},
                                      **{f"held_raw_{k}": v for k, v in hraw.items()}})
                if ch is None:
                    log(f"  fold {f} {arm} {direction}: no eligible set"); continue
                fa = {f"fold_agreement_rate{rt:g}": X.fold_agreement(ch["set"], S, rate=rt)
                      for rt in (RATE_CHECK[0], RATE, RATE_CHECK[1])}
                hraw, hsc, hscore = X.parts(X.evaluate(ch["set"], S, held=True), hw)
                rows_chosen.append({"fold": f, "arm": arm, "direction": direction, "size": len(ch["set"]),
                                    "set": " ".join(ch["set"]), "train_score": ch["score"], "se": ch["se"],
                                    "held_score": hscore, **{f"held_{k}": v for k, v in hsc.items()},
                                    **{f"held_raw_{k}": v for k, v in hraw.items()}, **fa})
                log(f"  fold {f} {arm} {direction}: chosen {ch['set']} held score {hscore:.3f} "
                    f"fold agreement {fa[f'fold_agreement_rate{RATE:g}']:.3f}")
                pd.DataFrame(rows_chosen).to_csv(od / "chosen.csv", index=False)
            pd.DataFrame(rows_path).to_csv(od / "paths.csv", index=False)
    return pd.DataFrame(rows_path), pd.DataFrame(rows_chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    a = ap.parse_args()
    cfg = load_config(); od = out_dir(cfg, "reports", "fs5")
    logf = open(od / "progress.log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    X = FS5(cfg, a.workers)
    arms = {"A-D": [c for c in X.cols if not base(c).startswith("E")], "A-E": list(X.cols)}
    folds = a.folds if a.folds is not None else list(range(X.nf))
    if a.time:
        S = X.fold(0)
        X.train_score(["A1"], S)
        t0 = time.time()
        for c in arms["A-E"]:
            X.train_score([c], S)
        t_step = time.time() - t0; n1 = len(arms["A-E"])
        rng = np.random.default_rng(0); per = {}
        bases = list(dict.fromkeys(base(c) for c in X.cols))
        for k in (5, 10, 20, len(bases)):
            pick = rng.choice(len(bases), size=k, replace=False)
            cs = [next(c for c in X.cols if base(c) == bases[i]) for i in pick]
            t1 = time.time(); X.train_score(cs, S); per[k] = time.time() - t1
        X.fold_agreement(cs[:2], S)
        t1 = time.time(); X.fold_agreement(cs[:5], S); t_fa = time.time() - t1

        def tk(k):
            ks = sorted(per); return float(np.interp(k, [1] + ks, [t_step / n1] + [per[x] for x in ks]))
        total = 0.0
        for arm, cand in arms.items():
            nb = len({base(c) for c in cand})
            total += sum(len(cand) * tk(s + 1) for s in range(MAX_SET)) + sum(k * tk(k - 1) for k in range(nb, 1, -1))
            total += 2 * 20 * tk(6)                                       # held-out evaluation of path sets
        total = total * len(folds) + len(folds) * 2 * 2 * 3 * t_fa          # fold agreement of chosen sets x 3 rates
        tim = {"forward_step_1_s": t_step, "evals_in_step": n1, "per_eval_s_by_size": {1: t_step / n1, **per},
               "fold_agreement_s": t_fa, "projected_total_h": total / 3600}
        (od / "timing.json").write_text(json.dumps(tim, indent=1))
        log(json.dumps(tim, indent=1))
        return
    P, C = run(X, arms, folds, od, log)
    write_report(X, od, P, C)


def write_report(X, od, P, C):
    L = ["# Milestone 4: FS5 (which set works best together)", "",
         "Rules logged before running (LOG.md). Development players only; selection on each fold's training players; "
         "chosen sets scored on the held-out fold. Score = mean of drill naming, cross-tempo drill naming and game "
         "matching, each rescaled (s - chance) / (1 - chance). Set size = smallest within one SE of the best. Fold "
         "agreement is reported only.", "",
         f"Data: drill-naming task {len(X.DM)} reps; game windows {len(X.WM)}, copies {len(X.QM)} (plays: {X.why}).",
         "", "Share of game windows with fewer than 5 defined points, by column (windowed features need half a "
         "window on each side inside the 5-yd piece):", "",
         pd.Series(X.win_undef).round(3).rename("undefined share").to_frame().to_markdown(), "",
         "## Chosen sets per fold", "",
         C[["fold", "arm", "direction", "size", "set", "train_score", "se", "held_score", "held_drill", "held_cross",
            "held_match"]].round(3).to_markdown(index=False), "",
         "### Fold agreement of the chosen sets at 2 / 3 / 4 segments per 10 yd (report only)", "",
         C[["fold", "arm", "direction", "fold_agreement_rate2", "fold_agreement_rate3", "fold_agreement_rate4"]]
         .round(3).to_markdown(index=False), ""]
    lens = [{"arm": r.arm, "base": base(c), "length": c.split("_w")[1] if "_w" in c else "-"}
            for _, r in C.iterrows() for c in r.set.split()]
    if lens:
        Lg = pd.DataFrame(lens)
        L += ["## Window lengths picked (count over fold x arm x direction)", "",
              pd.crosstab(Lg.base, Lg.length).to_markdown(), "",
              "## How often each base is chosen (fold x direction, per arm)", "",
              pd.crosstab(Lg.base, Lg.arm).to_markdown(), ""]
    k = ["held_drill", "held_cross", "held_match", "held_score"]
    m = C.pivot_table(index=["fold", "direction"], columns="arm", values=k)
    if ("held_score", "A-E") in m.columns and ("held_score", "A-D") in m.columns:
        add = pd.DataFrame({x: m[(x, "A-E")] - m[(x, "A-D")] for x in k})
        L += ["## What E adds (A-E chosen minus A-D chosen, held-out, rescaled)", "", add.round(3).to_markdown(),
              "", f"Mean: {add.mean().round(3).to_dict()}", ""]
    for (f, arm), g in P[P.direction == "forward"].groupby(["fold", "arm"]):
        L += [f"### Forward path, fold {f}, {arm}", "",
              g[["size", "step", "train_score", "se", "chosen", "train_drill", "train_cross", "train_match",
                 "held_score", "held_drill", "held_cross", "held_match"]].round(3).to_markdown(index=False), ""]
    for (f, arm), g in P[(P.direction == "backward") & (P["size"] <= MAX_SET)].groupby(["fold", "arm"]):
        L += [f"### Backward path (sizes <= {MAX_SET}), fold {f}, {arm}", "",
              g[["size", "step", "set", "train_score", "se", "chosen", "held_score"]].round(3)
              .to_markdown(index=False), ""]
    (od / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
