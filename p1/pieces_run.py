"""Angle layer: every fitted line is its own piece. Numbers and tables (LOG.md, 2026-12-23). Settled curves and types are only read.

    .venv/bin/python -m p1.pieces_run [sample]     -> out/reports/angle/turns/pieces/ (sample: pieces/sample/), then p1.pieces_plots
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import angle_path as A, cutnoise, data, dip as DIP, pieces as P, speedtypes as Q, turncut as T, typesplit as TS
from .angle_cut import curves
from .angle_cut_run import w_path
from .angle_types import wrap
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import group_weights
from .speed_explore import POS
from .turncut_run import SIXN, signal
from .turning_run import SIX, even

NOISE, NC, LEAST, SHUFFLES, BOOT = (.5, 1.), len(P.COSTS), 5, 20, 1000
VALUES = ("slope", "amount turned", "length", "variance")
SCALE = {"ratio": (lambda v: np.log(v + 15), lambda v: np.log(v + 15), np.log, lambda v: np.log(np.sqrt(v) + 1)), "plain": (lambda v: v,) * 4}


def w_made(a):
    """One made-up play (the same as in turns/cutting), both noise levels, every cost: counts, its real cuts, its real stretches."""
    i, half, speed, first, nt, slow, seed, nm = a; rng = np.random.default_rng([31, seed]); p = T.plan(rng, nt)
    while T.needs(p) > len(speed) - first: p = T.plan(rng, nt)
    d, t = T.lay(rng, p, speed, first, slow); k, x, y = T.positions(speed, d, rng.uniform(0, 360)); real = P.true_cuts(p, t); out = []; s, L, kind, _, dr = p
    for q, m in enumerate(NOISE):
        h, r = signal(curves(k, *cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng([32, seed, q])))); rc = real[real[:, 0] > h]; ts = t - h; Z = np.zeros((NC, 5), int); F = np.full((len(rc), NC), np.nan)
        e = np.r_[0, np.maximum(ts, 0).ravel(), len(speed) - 1 - h].reshape(-1, 2); st = np.r_[e, np.maximum(ts, 0)]; ok = st[:, 1] - st[:, 0] >= 2; ok[nt + 1:] &= ts[:, 0] >= 0; tr = d[h:]; true = np.array([(tr[b] - tr[a]) / max(b - a, 1) * 10 for a, b in st]); W = np.full((len(st), NC, 6), np.nan); own = []
        for c, cost in enumerate(P.COSTS):
            kn, v, sl, am, n, var = P.pieces(r, cost); g = kn[1:-1].astype(float); to = P.pair(rc[:, 0] - h, g, P.TOL); hit = np.zeros(len(g), bool); hit[to[to >= 0]] = True; F[to >= 0, c] = g[to[to >= 0]] - (rc[to >= 0, 0] - h); inside = np.array([((x_ > ts[:, 0]) & (x_ < ts[:, 1])).any() for x_ in g], bool); Z[c] = (to >= 0).sum(), len(g), (~hit & ~inside).sum(), (~hit & inside).sum(), len(rc)
            o = P.overlap(st[:, 0], st[:, 1], kn); j = o.argmax(1); sg = np.where(true < 0, -1, 1); W[:, c, 0] = sl[j] * sg - np.abs(true)
            for u in range(len(st)):
                w = 2 * o[u] > n; W[u, c, 1] = w.sum()
                if w.sum() > 1: z = np.abs(am[w]); b = z.argmax(); rest = np.delete(z, b); W[u, c, 2], W[u, c, 3], W[u, c, 4] = rest.max(), 100 * rest.sum() / z.sum(), np.delete(n[w], b).min() / 10; f = np.abs(sl[w]); W[u, c, 5] = np.delete(f, b).min() / max(f[b], 1e-9)
            own.append(np.c_[np.abs(sl), [(tr[b] - tr[a]) / (b - a) * 10 for a, b in zip(kn[:-1], kn[1:])] * np.sign(sl)])
        j = rc[:, 4].astype(int); out.append((Z, np.c_[np.abs(rc[:, 1] - rc[:, 2]), rc[:, 3], np.abs(s[j]), L[j] / 10, kind[j]] if len(rc) else np.zeros((0, 5)), F, np.c_[np.r_[np.zeros(nt + 1), np.abs(s)], np.r_[np.zeros(nt + 1), L / 10], np.r_[np.full(nt + 1, -1), kind], np.abs(true)][ok], W[ok], own))
    return i, half, nt, out


def w_real(a):
    """One play or rep: pieces at the picked cost, cuts at every cost, clean and noisy."""
    key, held, turned, raw, k, nm, seed, pick = a; out = []; h0 = 0
    for m in (0, *NOISE):
        h, r = signal({"held": held, "turned": turned} if m == 0 else curves(k, *cutnoise.add_tracking_noise(*raw, nm, m, np.random.default_rng(seed)))); h0 = h if m == 0 else h0; out.append((h, len(r), [P.pieces(r, c) for c in P.COSTS]))
    r = signal({"held": held, "turned": turned})[1]; mir = np.array_equal(P.pieces(-r, P.COSTS[pick])[0], out[0][2][pick][0]); rng = np.random.default_rng(seed); h, n, D = out[0]; kn, v, sl, am, ln, var = D[pick]; cuts = [d[0][1:-1] + h for d in D]; C = np.zeros((NC, 8)); keep = None
    for c in range(NC):
        C[c, 0] = len(cuts[c]); C[c, 1] = (P.pair(cuts[pick].astype(float), cuts[c].astype(float), P.TOL) >= 0).sum()
        for q in (1, 2):
            z = out[q][2][c][0][1:-1] + out[q][0]; b = P.pair(cuts[c].astype(float), z.astype(float), P.TOL) >= 0; C[c, 2 * q] = b.sum(); C[c, 2 * q + 1] = len(z)
            if c == pick: keep = (keep or []) + [(b, np.mean([(P.pair(cuts[c].astype(float), g.astype(float), P.TOL) >= 0) for g in P.random_places(rng, h, h + n - 1, len(z), 10)], 0) if len(b) else np.zeros(0))]
    N = np.full((len(sl), 2, 5), np.nan)
    for q in (1, 2):
        hh, nn, E = out[q]; kz, vz, sz, az, lz, wz = E[pick]
        if len(sl) and len(sz):
            kz = kz + hh; o = P.overlap(kn[:-1] + h, kn[1:] + h, kz); j = o.argmax(1); ok = o.max(1) > 0; sg = np.where(sl < 0, -1, 1); N[ok, q - 1, :4] = np.c_[sz[j] * sg, np.abs(az[j]), lz[j], wz[j]][ok]; g = np.interp(kn + h, kz, vz); N[ok, q - 1, 4] = (np.diff(g) / ln * 10 * sg)[ok]
    return key, h, n, kn + h, v, sl, am, ln, var, C, keep, N, mir


def qs(x, w, q=(.05, .5, .95)):
    x = np.asarray(x, float); ok = np.isfinite(x); return np.quantile(x[ok], q, weights=np.asarray(w)[ok], method="inverted_cdf") if ok.any() else [np.nan] * len(q)


def f1(z):
    return 200 * z[..., 0] / np.maximum(z[..., 1] + z[..., 4], 1)


def made_part(M, src_player, save, say, small):
    half = np.array([m[1] for m in M]); nt = np.array([m[2] for m in M]); Z = np.array([[o[0] for o in m[3]] for m in M]); S = f1(Z[half == 0].sum((0, 1))); pick = int(S.argmax()); O = []; alone = [int(f1(Z[half == 0][:, q].sum(0)).argmax()) for q in (0, 1)]; forgiven = Z.copy(); forgiven[..., 1] -= forgiven[..., 3]; soft = f1(forgiven[half == 0].sum((0, 1)))
    for h in (0, 1):
        for q, name in ((slice(None), "both"), (0, "0.5x"), (1, "1x")):
            z = Z[half == h][:, q].reshape(-1, NC, 5); g = forgiven[half == h][:, q].reshape(-1, NC, 5); u = z.sum(0); empty = np.repeat(nt[half == h] == 0, 2 if name == "both" else 1)
            for c in range(NC): O.append({"half": ("picking", "scoring")[h], "noise": name, "cost": P.COSTS[c], "picked": c == pick, "score": f1(u)[c], "score, cuts inside turns forgiven": f1(g.sum(0))[c], "found, %": 100 * u[c, 0] / u[c, 4], "invented per play": u[c, 2:4].sum() / len(z), "of them in holds": u[c, 2] / len(z), "of them inside turns": u[c, 3] / len(z), "invented per play with no turns": z[empty][:, c, 2].mean(), "cuts given per play": u[c, 1] / len(z), "real cuts per play": u[c, 4] / len(z)})
    save(O, "cost"); H = Z[half == 0].sum(1); pl = pd.factorize(src_player[half == 0])[0]; rng = np.random.default_rng(9); per = np.zeros((pl.max() + 1, NC, 5)); np.add.at(per, pl, H); wins = np.bincount([f1(np.einsum("p,pcv->cv", np.bincount(rng.integers(len(per), size=len(per)), minlength=len(per)), per)).argmax() for _ in range(BOOT)], minlength=NC); save([{"cost": P.COSTS[c], "best in this many of 1,000 draws of players": int(wins[c])} for c in range(NC)], "cost_draws")
    use = [(m[0], q, o) for m in M if m[1] == 1 for q, o in enumerate(m[3])]; RC = np.concatenate([o[1] for _, _, o in use]); F = np.concatenate([o[2] for _, _, o in use]); ST = np.concatenate([o[3] for _, _, o in use]); W = np.concatenate([o[4] for _, _, o in use]); kinds = np.array(["turn starts", "turn ends", "corner before a snap"])[RC[:, 1].astype(int)]; B = []
    by = {"all": np.full(len(RC), "all"), "kind of cut": kinds, "turn size, °": RC[:, 2], "turn length, s": RC[:, 3], "shape": np.array(T.SHAPES)[RC[:, 4].astype(int)], "change of slope": pd.cut(RC[:, 0], [0, 10, 30, 90, 300, 1e9], labels=["1. 10 deg/s or less", "2. 10 to 30", "3. 30 to 90", "4. 90 to 300", "5. over 300"]).astype(str)}
    for b, g in by.items():
        for u in np.unique(g):
            i = g == u
            for c in range(NC): f = F[i, c]; e = f[np.isfinite(f)] / 10; B.append({"by": b, "group": u, "cost": P.COSTS[c], "picked": c == pick, "real cuts": int(i.sum()), "found, %": 100 * np.isfinite(f).mean(), "too late, s: average": e.mean() if len(e) else np.nan})
    save(B, "made_cuts"); turn = ST[:, 0] > 0; E, X = [], []; tt, wt = ST[turn], W[turn]; by = {"all": np.full(len(tt), "all"), "turn size, °": tt[:, 0], "turn length, s": tt[:, 1], "shape": np.array(T.SHAPES)[tt[:, 2].astype(int)], "how fast": pd.cut(tt[:, 3], [0, 10, 30, 90, 300, 1e9], labels=["1. 10 deg/s or less", "2. 10 to 30", "3. 30 to 90", "4. 90 to 300", "5. over 300"], include_lowest=True).astype(str)}
    def err(name, u, tr, e, c): return {"by": name, "group": u, "cost": P.COSTS[c], "picked": c == pick, "real stretches": len(e), "true slope, deg/s: middle": np.median(tr), "slope error: 5%": np.quantile(e, .05), "slope error: middle": np.median(e), "slope error: 95%": np.quantile(e, .95), "size of the error: middle": np.median(np.abs(e)), "error in % of the true slope: middle": np.median(100 * e / np.maximum(tr, 1e-9)) if tr.min() > 0 else np.nan}
    for c in range(NC):
        E.append(err("holds", "all", ST[~turn, 3], W[~turn, c, 0], c))
        for b, g in by.items():
            for u in np.unique(g):
                i = g == u; w = wt[i, c]; E.append(err(b, u, tt[i, 3], w[:, 0], c)); n = w[:, 1]; m = n > 1; X.append({"by": b, "group": u, "cost": P.COSTS[c], "picked": c == pick, "turns": int(i.sum()), "0 pieces mostly inside, %": 100 * (n == 0).mean(), "1 piece, %": 100 * (n == 1).mean(), "2 or more, %": 100 * m.mean(), "3 or more, %": 100 * (n > 2).mean()} | {k: np.median(w[m, j]) if m.any() else np.nan for j, k in ((2, "largest extra piece, °: middle"), (3, "extra pieces, % of the turning: middle"), (4, "shortest extra piece, s: middle"), (5, "slowest extra piece's slope over the main one's: middle"))})
    save(E, "made_slopes"); save(X, "made_turn_pieces"); ow = np.concatenate([o[5][pick] for _, _, o in use]); e = ow[:, 0] - ow[:, 1]; save([{"slope of the piece, deg/s": str(k), "pieces": len(z), "against the true slope over the same frames: 5%": z.quantile(.05), "middle": z.median(), "95%": z.quantile(.95)} for k, z in pd.Series(e).groupby(pd.cut(ow[:, 0], [0, 10, 30, 90, 300, 1e9], include_lowest=True, labels=["0 to 10", "10 to 30", "30 to 90", "90 to 300", "over 300"]), observed=True)], "made_same_frames")
    say(f"picked cost {P.COSTS[pick]:g}; at 0.5x alone {P.COSTS[alone[0]]:g}, 1x alone {P.COSTS[alone[1]]:g}, cuts inside turns forgiven {P.COSTS[soft.argmax()]:g}"); return pick


def w_tree(a):
    n, s, Z, w, p, g, mask, tab = a; t, memb = Q.one_tree(Z, w, p, g, mask, tab, s); return n, s, len(TS.splits_of(t, memb)), len(TS.splits_of(t, memb, "possible")), t.nodes[0].get("p", np.nan), t.nodes[0].get("D", np.nan)


def labels(U, keys, segs):
    """For every piece: which segment covers the most of it. segs: key -> (starts, ends, types)."""
    out = np.zeros(len(U), int); share, match = np.zeros(len(U)), np.zeros(len(U)); K, a, b = U.id.to_numpy(), U.first_frame.to_numpy(float), U.last_frame.to_numpy(float); e = np.r_[0, np.flatnonzero(K[1:] != K[:-1]) + 1, len(K)]
    for i, j in zip(e[:-1], e[1:]): s, t, l = segs[K[i]]; q, w = P.most(a[i:j], b[i:j], s, t); out[i:j] = np.where(q >= 0, l[q], 0); share[i:j] = w; v = w * (b[i:j] - a[i:j]); match[i:j] = v / np.maximum(b[i:j] - a[i:j] + t[q] - s[q] - v, 1e-9)
    return out, share, match


def explain(a):
    """3. What is left of each value for players not used."""
    U, name, shuffles, seeds = a; D = []
    g = U.position.to_numpy().astype(str); pl = pd.factorize(U.player)[0]; w = group_weights(g); fold = A.folds(pl, g, 0); z0 = np.zeros(len(U), int); pa, sp = pd.factorize(U.path_type)[0], pd.factorize(U.speed_type)[0]; bo = A.join(pa, sp); rng = np.random.default_rng(seeds); draws = np.stack([np.bincount(rng.integers(pl.max() + 1, size=pl.max() + 1), minlength=pl.max() + 1) for _ in range(BOOT)])
    def mix(i=None): return np.concatenate([i_[rng.permutation(len(i_))] for i_ in (np.flatnonzero(g == p) for p in np.unique(g))])
    where = np.concatenate([np.flatnonzero(g == p) for p in np.unique(g)])
    def added(y, a, b):
        out = np.zeros(len(y)); s = [pa.max() + 1, sp.max() + 1]
        for f in range(A.FOLDS): tr, te = fold != f, fold == f; out[te] = (y[te] - P.ridge(y[tr], w[tr], [a[tr], b[tr]], s)([a[te], b[te]])) ** 2
        return out
    for sc, fs in SCALE.items():
        for v, f, c in zip(VALUES, fs, ("slope", "amount", "frames", "variance")):
            y = f(U[c].to_numpy(float) / (10 if c == "frames" else 1)); base = A.predict([z0], fold, w, A.fit_number(y, w))[0]; left = lambda e: 100 * (w @ e) / (w @ base); fit = A.fit_number(y, w); row = {"path type": lambda a, b: A.predict([a, z0], fold, w, fit), "speed type": lambda a, b: A.predict([b, z0], fold, w, fit), "both, as pairs": lambda a, b: A.predict([A.join(a, b), a, z0], fold, w, fit), "both, added up": lambda a, b: (added(y, a, b), None)}; N = {}
            for q, m in enumerate(("0.5x", "1x")): x = U[("n_slope", "n_amount", "n_frames", "n_variance")[VALUES.index(v)] + f"_{m}"].to_numpy(float); x = f(np.maximum(x, 0) / (10 if c == "frames" else 1) if c != "frames" else np.maximum(x, 1) / 10); ok = np.isfinite(x); wi = w[ok] / w[ok].sum(); xc, yc = x[ok] - wi @ x[ok], y[ok] - wi @ y[ok]; b_ = (wi @ (xc * yc)) / (wi @ xc ** 2); N[m] = 100 * (wi @ (yc - b_ * xc) ** 2) / (wi @ yc ** 2)
            sh = {k: [] for k in row}
            for _ in range(shuffles): m = np.empty(len(y), int); m[where] = mix(); [sh[k].append(left(fn(pa[m], sp[m])[0])) for k, fn in row.items()]
            for k, fn in row.items():
                e, used = fn(pa, sp); num = np.bincount(pl, w * e); den = np.bincount(pl, w * base); bs = 100 * (draws @ num) / (draws @ den); D.append({"data": name[0], "pieces": name[1], "number of pieces": len(U), "scale": sc, "value": v, "known": k, "left, %": left(e), "95% range": f"{np.quantile(bs, .025):.0f} to {np.quantile(bs, .975):.0f}", "left with shuffled types, %": np.mean(sh[k]), "left when guessed from its own 0.5x noise copy, %": N["0.5x"], "from its 1x copy, %": N["1x"], "too few, simpler label used, %": 100 * (w @ (used > 0)) if used is not None else np.nan, "labels": len(np.unique({"path type": pa, "speed type": sp}.get(k, bo)))})
    return D


def main():
    small = "sample" in sys.argv; shuffles = 2 if small else SHUFFLES; t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); base = out_dir(cfg, "reports", "angle", "turns", "pieces"); od = base / "sample" if small else base; od.mkdir(exist_ok=True); an = base.parents[1]; rep = an.parent; old = an / "turns/cutting"; save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f"); nm = cutnoise.noise_model(cfg)
    B = pd.read_parquet(an / "turning/plays.parquet"); ids, gp, who = B.play.to_numpy(), B.position.to_numpy().astype(str), B.player.to_numpy(); keep = ~np.isin(ids, pd.read_csv(old / "plays_to_mark.csv").play); assert (~keep).sum() == 60; cols = ("direction", "speed", "held", "turned", "x", "y")
    def read(w, key):
        C = pd.read_parquet(an / f"v1/part1/curves_{w}.parquet", columns=[key, *cols]); k = C[key].to_numpy(); o = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1, len(k)]; A_ = {c: C[c].to_numpy() for c in cols}; return k[o[:-1]], [{n: A_[n][a:b] for n in cols} for a, b in zip(o[:-1], o[1:])]
    kid, G = read("games", "play"); assert np.array_equal(kid, ids); L = np.array([len(c["speed"]) for c in G]); tr = data.game_trajectories(data.game_units(cfg).set_index("unit_id").reindex(ids).reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); say("read")
    # ---- the same made-up plays as in turns/cutting (same draws, checked against its saved turns)
    n = 6000; rng = np.random.default_rng(31); first = np.array([int(c["held"].sum()) for c in G]); six = keep & (gp != "LB"); up = np.unique(who[six]); half_of = dict(zip(rng.permutation(up), np.arange(len(up)) % 2)); hv = np.array([half_of.get(p, -1) for p in who]); free = L - first; pool_of = {(p, h): np.flatnonzero(six & (gp == p) & (hv == h)) for p in SIX for h in (0, 1)}; jobs, src = [], []
    for i in range(n):
        h, nt, p = i % 2, (i // 2) % 5, SIX[rng.integers(6)]; seed = i
        while True:
            need = T.needs(T.plan(np.random.default_rng([31, seed]), nt)); a = pool_of[p, h]; a = a[free[a] >= need + 2]
            if len(a) >= 5: break
            seed += n
        j = a[rng.integers(len(a))]; src.append(j); jobs.append((i, h, G[j]["speed"], first[j], nt, bool(rng.random() < .5), seed, nm))
    if small: jobs, src = jobs[:600], src[:600]
    with Pool(9) as pool: M = pool.map(w_made, jobs, chunksize=20)
    O = pd.read_parquet(old / "made_turns.parquet"); O = O[(O.method == T.METHODS[0]) & (O.noise == .5) & (O.made < len(jobs))].groupby("made")["size"].sum(); mine = pd.Series({m[0]: np.abs(T.plan(np.random.default_rng([31, jobs[m[0]][6]]), m[2])[0]).sum() for m in M if m[1] == 1 and m[2]}); same = (mine.reindex(O.index) == O).mean(); say(f"made-up plays that match last time's: {100 * same:.2f}%"); assert same > .99
    pick = made_part(M, who[src], save, say, small); near = lambda c: int(np.abs(np.log(np.array(P.COSTS) / c)).argmin()); three = [near(P.COSTS[pick] / 10), pick, near(P.COSTS[pick] * 10)]
    # ---- real plays
    use = np.flatnonzero(keep); use = np.sort(np.random.default_rng(1).permutation(use)[:2500]) if small else use; K = pd.read_parquet(an / "turning/reps.parquet"); rid, CC = read("combine", "rep_id"); assert np.array_equal(rid, K.rep_id); r = data.drill_reps(cfg); lb = r[r.pos_group == "LB"]; allr = data.drill_trajectories(pd.concat([r.set_index("rep_id").loc[K.rep_id].reset_index(), lb]), cfg); assert_dev(allr); ct = {t["id"]: t for t in allr}; lbi = lb.rep_id.tolist(); CC += [curves(np.arange(len(ct[i]["x"])), ct[i]["x"], ct[i]["y"]) for i in lbi]; cid = np.r_[rid, lbi]; cg = np.r_[K.position.to_numpy().astype(str), ["LB"] * len(lbi)]; cp = np.r_[K.player, [ct[i]["nfl_id"] for i in lbi]]; forty = np.r_[K.drill, lb.drill_name].astype(str) == "FORTY_YARD_DASH"; assert len(cid) == 5344; cu = np.arange(len(cid))[::4 if small else 1]
    J = [(("games", i), G[i]["held"], G[i]["turned"], (tr[i]["x"], tr[i]["y"]), tr[i]["k"], nm, [20261223, int(ids[i])], pick) for i in use] + [(("combine", i), CC[i]["held"], CC[i]["turned"], (ct[cid[i]]["x"], ct[cid[i]]["y"]), np.arange(len(ct[cid[i]]["x"])), nm, [20261223, 1, int(cid[i])], pick) for i in cu]
    with Pool(9) as pool: X = pool.map(w_real, J, chunksize=60)
    say("real plays cut"); print("mirrored play gets other cuts:", sum(not x[-1] for x in X), "of", len(X)); turn = np.load(an / "v1/part2/work_curves.npz")["turn"]; rows, cuts = [], []
    for (w, i), h, n_, kn, v, sl, am, ln, var, C, back, N, _ in X:
        g, p, key, c = (gp[i], who[i], ids[i], G[i]) if w == "games" else (cg[i], cp[i], cid[i], CC[i]); d = np.asarray(c["direction"], float); a = np.abs(wrap(d - 90 + turn[i])) if w == "games" else np.abs(wrap(d - d[h]))
        for j in range(len(sl)): e = N[j]; rows.append((w, key, p, g, j, len(sl), kn[j], kn[j + 1], kn[j] - h <= P.START, j == len(sl) - 1, a[kn[j]], a[kn[j + 1]], abs(sl[j]), "+" if sl[j] >= 0 else "-", abs(am[j]), abs(v[j + 1] - v[j]), ln[j], var[j], *e[0], *e[1]))
        for j in range(1, len(kn) - 1): cuts.append((w, key, p, g, kn[j], h, n_, kn[j] - h <= P.START, back[0][0][j - 1], back[0][1][j - 1], back[1][0][j - 1], back[1][1][j - 1]))
    nn = lambda m: [f"n_{k}_{m}" for k in ("slope", "amount", "frames", "variance", "same_moments")]; U = pd.DataFrame(rows, columns=["data", "id", "player", "position", "piece", "pieces", "first_frame", "last_frame", "start", "last", "angle_start", "angle_end", "slope", "side", "amount", "amount_line", "frames", "variance", *nn("0.5x"), *nn("1x")]); V = pd.DataFrame(cuts, columns=["data", "id", "player", "position", "frame", "hold", "frames", "start", "back_0.5x", "chance_0.5x", "back_1x", "chance_1x"]); per = pd.DataFrame([(x[0][0], (gp if x[0][0] == "games" else cg)[x[0][1]], (ids if x[0][0] == "games" else cid)[x[0][1]], len(x[5]), sum(x[3][:-1] - x[1] > P.START)) for x in X], columns=["data", "position", "id", "pieces", "later"]); CT = np.array([x[9] for x in X]); GROUPS_ = [(SIXN, SIX)] + [(p, [p]) for p in POS]; wt = lambda z: even(z.position.to_numpy().astype(str))
    O = []
    for w in ("games", "combine"):
        for name, sel in GROUPS_[:1] + [("OL", ["OL"])]:
            i = ((per.data == w) & per.position.isin(sel)).to_numpy(); q = wt(per[i]); f = lambda c, k: q @ CT[i][:, c, k]
            for c in range(NC): O.append({"data": w, "position": name, "cost": P.COSTS[c], "picked": c == pick, "pieces per play": f(c, 0) / q.sum() + 1, "picked cost's cuts that are also here, %": 100 * f(c, 1) / f(pick, 0), "cuts back within 0.2 s, 0.5x, %": 100 * f(c, 2) / f(c, 0), "1x, %": 100 * f(c, 4) / f(c, 0), "pieces per play with 0.5x noise": f(c, 3) / q.sum() + 1, "with 1x": f(c, 5) / q.sum() + 1})
    save(O, "cost_real"); O = []
    for w in ("games", "combine"):
        for st in ("all pieces", "without start pieces"):
            for name, sel in GROUPS_:
                z = U[(U.data == w) & U.position.isin(sel)]; z = z if st == "all pieces" else z[~z.start]; e = per[(per.data == w) & per.position.isin(sel)]; q = wt(z); row = {"data": w, "pieces": st, "position": name, "plays or reps": len(e), "number of pieces": len(z), "per play": np.average(e.pieces if st == "all pieces" else e.later, weights=wt(e)), "end with the play, %": 100 * np.average(z["last"], weights=q)}
                for c, t in (("slope", "slope, deg/s"), ("frames", "length, s"), ("amount", "turned, °"), ("variance", "variance, °²")): a = qs(z[c] / (10 if c == "frames" else 1), q); row |= {f"{t}: 5%": a[0], f"{t}: middle": a[1], f"{t}: 95%": a[2]}
                O.append(row)
    save(O, "pieces_by_position"); save([{"data": w, "position": n_, "pieces per play": k, "plays, %": 100 * wt(e)[e.pieces.clip(upper=8) == k].sum() / wt(e).sum()} for w in ("games", "combine") for n_, sel in GROUPS_ for e in [per[(per.data == w) & per.position.isin(sel)]] for k in range(1, 9)], "pieces_per_play")
    # ---- noise
    O, S = [], []; U["group"] = pd.cut(U.slope, [0, 10, 30, 90, 300, 1e9], include_lowest=True, labels=["0 to 10", "10 to 30", "30 to 90", "90 to 300", "over 300"]).astype(str)
    for w in ("games", "combine"):
        for st in ("all", "without start"):
            for name, sel in GROUPS_:
                z = V[(V.data == w) & V.position.isin(sel)]; z = z if st == "all" else z[~z.start]; u = U[(U.data == w) & U.position.isin(sel)]; u = u if st == "all" else u[~u.start]; q, qu = wt(z), wt(u)
                for m in ("0.5x", "1x"):
                    O.append({"data": w, "cuts": st, "position": name, "noise": m, "number of cuts": len(z), "back within 0.2 s, %": 100 * np.average(z[f"back_{m}"], weights=q), "same number at random places, %": 100 * np.average(z[f"chance_{m}"], weights=q)})
                    for k, x in [("all", u)] + list(u.groupby("group") if name == SIXN else []):
                        d = (x[f"n_slope_{m}"] - x.slope); d2 = x[f"n_same_moments_{m}"] - x.slope; q_ = wt(x); a = qs(d.abs(), q_, (.5, .9)); b = qs(d2.abs(), q_, (.5, .9)); a2 = qs(d.abs() / np.maximum(x.slope, 1e-9) * 100, q_, (.5,)); S.append({"data": w, "pieces": st, "position": name, "noise": m, "slope, deg/s": k, "number of pieces": len(x), "slope: middle": qs(x.slope, q_)[1], "change of slope: middle": a[0], "change: 90%": a[1], "change in % of the slope: middle": a2[0], "goes the other way, %": 100 * np.average(x[f"n_slope_{m}"] < 0, weights=q_), "same moments, change: middle": b[0], "same moments, change: 90%": b[1]})
    save(O, "noise_cuts"); save(S, "noise_slopes")
    # ---- forties
    f = U[(U.data == "combine") & U.id.isin(cid[forty])]; e = per[(per.data == "combine") & per.id.isin(cid[forty])]; O = []
    for st, z, k in (("all pieces", f, e.pieces), ("without start pieces", f[~f.start], e.later), ("start pieces only", f[f.start], e.pieces - e.later)):
        a = np.quantile(z.slope, (.05, .25, .5, .75, .95)); O.append({"pieces": st, "reps": len(e), "per rep": k.mean(), "reps with none, %": 100 * (k == 0).mean(), "slope, deg/s: 5%": a[0], "25%": a[1], "middle": a[2], "75%": a[3], "95%": a[4], "over 30 deg/s, %": 100 * (z.slope > 30).mean(), "length, s: middle": z.frames.median() / 10, "turned, °: middle": z.amount.median(), "turned: 95%": z.amount.quantile(.95)})
    save(O, "forties"); say("tables")
    # ---- natural groups
    tab, O, tj = DIP.null_table(), [], []; rng = np.random.default_rng(2)
    for w, st in [(w, st) for w in ("games", "combine") for st in ("all pieces", "without start pieces")] + [("combine", "without start pieces and forties")]:
            z = U[(U.data == w) & (U.position != "LB")]; z = z if st == "all pieces" else z[~z.start]; z = z if "forties" not in st else z[~z.id.isin(cid[forty])]; ls, la, ll = np.log(z.slope + 15), np.log(z.amount + 15), np.log(z.frames); s1 = lambda *c: np.stack([(v - v.mean()) / v.std() for v in c], 1); lo, hi = np.quantile(ls, (.4, .6)); mid = ls.between(lo, hi).to_numpy(); u = rng.random(len(z)); sets = {"slope": (s1(z.slope), None), "slope, ratio scale": (s1(ls), None), "slope and length": (s1(ls, ll), None), "slope and amount turned": (s1(ls, la), None)} | {f"slope, ratio scale, {k}% of the middle fifth taken out": (s1(ls), ~(mid & (u < k / 100))) for k in (50, 80, 100)}
            g = z.position.to_numpy().astype(str); p = pd.factorize(z.player)[0]; up, one = np.unique(p, return_index=True)
            for n_, (Z, ok) in sets.items():
                ok = np.ones(len(z), bool) if ok is None else ok; r_ = np.random.default_rng(4)
                for h in range(3): half = up[TS.halves(up, g[one], r_)]; m = np.isin(p, half); tj += [((w, st, n_), 2 * h + d, Z[ok], group_weights(g[ok]), p[ok], g[ok], k[ok], tab) for d, k in enumerate((m, ~m))]
    with Pool(9) as pool: TR = pool.map(w_tree, tj, chunksize=1)
    TR = pd.DataFrame([(*n_, *r_) for n_, *r_ in TR], columns=["data", "pieces", "looked at", "try", "splits kept", "possible splits", "chance of this with one group", "size of the dip"]); save(TR.groupby(["data", "pieces", "looked at"], sort=False).agg(**{"tries": ("try", "size"), "tries with a real gap": ("splits kept", lambda v: int((v > 0).sum())), "tries with a gap around few pieces": ("possible splits", lambda v: int((v > 0).sum())), "chance of this with one group: lowest": ("chance of this with one group", "min"), "size of the dip: largest": ("size of the dip", "max")}).reset_index(), "groups"); say("groups")
    # ---- 3. path and speed
    F = pd.read_parquet(rep / "path/step5/segment_plays.parquet", columns=["id", "type", "start_frame", "end_frame"]); lt = pd.read_parquet(rep / "path/step4/segment_types.parquet", filters=[("method", "==", "C yards"), ("level", "==", "few"), ("limit", "==", .04)]); lt = lt[lt.last_segment & (lt.pos_group != "LB")]; e = F.groupby("id").end_frame.max(); lt = lt.assign(start_frame=lt.id.map(e).fillna(0.), end_frame=L[np.searchsorted(ids, lt.id)] - 1.); PA = pd.concat([F, lt[["id", "type", "start_frame", "end_frame"]]]).sort_values(["id", "start_frame", "end_frame"]); seg = lambda D: {i: (z.start_frame.to_numpy(float), z.end_frame.to_numpy(float), z.type.to_numpy()) for i, z in D.groupby("id")}
    q = pd.read_parquet(rep / "path/step6/combine_segments.parquet", columns=["id", "i0", "i1", "yd", "last", "type", "g"]).query("g != 'LB'").sort_values(["id", "i0"]); q["h"] = q.yd / (q.i1 - q.i0); cn = cid[cg != "LB"]; qq = {i: z for i, z in q.groupby("id")}
    with Pool(9) as pool: pe = pool.map(w_path, [(ct[i], (z.i0 * z.h).to_numpy(), (z.i1 * z.h).to_numpy()) for i in cn for z in [qq[i][~qq[i]["last"]]]], chunksize=100)
    pathseg = {"games": seg(PA), "combine": {i: (np.r_[0., e_], np.r_[e_, len(ct[i]["x"]) - 1.], qq[i].type.to_numpy()) for i, e_ in zip(cn, pe)}}; sp = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet", columns=["side", "play_or_rep", "start_frame", "end_frame", "type_plain", "position"]).query("position != 'LB'").rename(columns={"play_or_rep": "id", "type_plain": "type"}).sort_values(["id", "start_frame"]); speedseg = {w: seg(sp[sp.side == k]) for w, k in (("games", "game"), ("combine", "combine"))}
    U6 = U[U.position != "LB"].copy(); U6["path_type"] = U6["path_share"] = U6["speed_type"] = U6["speed_share"] = 0.; O, D, NR = [], [], []
    for w in ("games", "combine"):
        i = (U6.data == w).to_numpy()
        for k, s_ in (("path", pathseg[w]), ("speed", speedseg[w])): l, h, m = labels(U6[i], None, s_); U6.loc[i, f"{k}_type"] = l; U6.loc[i, f"{k}_share"] = h; U6.loc[i, f"{k}_match"] = m
        z = U6[i]; assert (z.path_type > 0).all() and (z.speed_type > 0).all(); q = wt(z); O.append({"data": w, "pieces": len(z)} | {f"{k}: {t}": v for k in ("path", "speed") for t, v in (("share of the piece covered, average %", 100 * np.average(z[f"{k}_share"], weights=q)), ("over half covered, % of pieces", 100 * np.average(z[f"{k}_share"] > .5, weights=q)), ("types used", z[f"{k}_type"].nunique()))} | {"pairs of types": len(z[["path_type", "speed_type"]].drop_duplicates()), "pairs with under 5 pieces, % of pairs": 100 * (z.groupby(["path_type", "speed_type"]).size() < 5).mean(), "pieces in them, %": 100 * (z.groupby(["path_type", "speed_type"]).id.transform("size") < 5).mean()})
        D += [(z if st == "all pieces" else z[~z.start], (w, st), shuffles, 3) for st in ("all pieces", "without start pieces")] + [(z[z[f"{k}_match"] >= .7], (w, f"pieces that nearly match their {k} segment"), shuffles, 3) for k in ("path", "speed")]
        ends = {k: {i_: (s_[1][:-1]) for i_, s_ in v.items()} for k, v in (("path", pathseg[w]), ("speed", speedseg[w]))}; v = V[(V.data == w) & (V.position != "LB")].copy(); pool_ = {p: per[(per.data == w) & (per.position == p)].id.to_numpy() for p in SIX}; rng = np.random.default_rng(6)
        for k in ("path", "speed", "path or speed"):
            get = lambda i_, k=k: np.r_[ends["path"][i_], ends["speed"][i_]] if k == "path or speed" else ends[k][i_]; near_, ch, mt = [], [], []; mate = {}
            for i_, p, fr, h, nf in zip(v.id, v.position, v.frame, v.hold, v.frames):
                if i_ not in mate: o = get(i_); m = pool_[p]; m = m[m != i_]; ob = get(m[rng.integers(len(m))]); x = np.arange(h + 1, h + nf - 1); ob = ob[ob < h + nf - 1]; mate[i_] = (o, (np.abs(x[:, None] - o[None]).min(1) <= 2).mean() if len(o) else 0., ob)
                o, c, ob = mate[i_]; near_.append(len(o) and np.abs(o - fr).min() <= 2); ch.append(c); mt.append(len(ob) and np.abs(ob - fr).min() <= 2)
            v["near"], v["chance"], v["mate"] = np.array(near_, float), ch, np.array(mt, float)
            for st, y in (("all", v), ("without start", v[~v.start])):
                for n_, sel in [(SIXN, SIX)] + [(p, [p]) for p in SIX]: x = y[y.position.isin(sel)]; q = wt(x); NR.append({"data": w, "angle cuts": st, "position": n_, "near a": k + " cut", "number of cuts": len(x), "within 0.2 s, %": 100 * np.average(x.near, weights=q), "random places in the play, %": 100 * np.average(x.chance, weights=q), "another play's cuts, %": 100 * np.average(x.mate, weights=q)})
        say(f"path and speed, {w}")
    save(O, "labels"); D = Pool(4).map(explain, D, chunksize=1); save([x for d in D for x in d], "explained"); save(NR, "near_cuts"); U.drop(columns="group").merge(U6[["data", "id", "piece", "path_type", "path_share", "speed_type", "speed_share", "path_match", "speed_match"]], on=["data", "id", "piece"], how="left").to_parquet(od / "pieces.parquet", index=False); V.to_parquet(od / "cuts.parquet", index=False); per.to_parquet(od / "plays.parquet", index=False)
    # ---- drawings: last time's plays
    X_ = pd.read_parquet(old / "drawn.parquet").drop_duplicates(["play", "frame"]); assert keep[np.searchsorted(ids, X_.play.unique())].all(); W = {}
    for i in X_.play.unique(): h, r = signal(G[np.searchsorted(ids, i)]); W[int(i)] = {"hold": h, "lines": [[(z[0] + h).tolist(), z[1].tolist(), z[2].tolist()] for z in (P.pieces(r, P.COSTS[c]) for c in three)]}
    (od / "drawn.json").write_text(json.dumps({"costs": [P.COSTS[c] for c in three], "plays": W})); say("done")


if __name__ == "__main__":
    main()
