"""Where should a fixed-length K start? Four ways to place distance windows, tested on replays with a moved start
(rules in LOG.md, 2026-12-22 "window alignment"). K-core only, no grouping.

    .venv/bin/python -m p1.fixedlen_align run [--plays N]     # -> out/reports/fixedlen/align/ (subset: align/pilot/)

(a) snap: 4-step windows from the start of each moving piece.   (b) slide: a start every 0.5 yd, best start counts.
(c) onset: from each turn / speed-change onset.                 (d) peak: centred on each peak of turning / speed change.
"""
import argparse
import time
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from . import cutnoise, data, fixedlen as X, fixedlen_an as A
from .common import load_config, out_dir
from .preprocess import prep_params

METHODS = ["snap", "slide", "onset", "peak"]
NAMES = {"snap": "(a) from the snap", "slide": "(b) sliding", "onset": "(c) onset", "peak": "(d) peak"}
STEP, LEN = 0.5, X.M * 0.5
GRID, HALF, MERGE, REARM, MOVE = 0.05, 0.5, 1.0, 0.5, 2.0     # yd, yd, yd, share of the level, yd
TRIES, N_RANDOM = 4, 1000
CORE = X.TURN + X.DSPD
SG = X.signed(CORE)
# name -> (time factor, noise multiple, start moved)
CONDS = {"faster": (0.8, 0, True), "slower": (1.2, 0, True), "faster, noise": (0.8, 1, True), "slower, noise": (1.2, 1, True),
         "faster, start not moved": (0.8, 0, False), "slower, start not moved": (1.2, 0, False)}
MAIN = list(CONDS)[:4]


# ================================================================ curves and windows
def curves(T):
    """One dict per moving piece (the pieces of fixedlen.cut_dist): progress P, time u (frames from the snap), direction,
    speed at its frames."""
    still = T.f.still.to_numpy()[T.s0:]; touch = still[:-1] | still[1:]
    psi, v = T.f.psi.to_numpy()[T.s0:], T.f.speed.to_numpy()[T.s0:]; dp = T.dp[T.s0:]
    e = np.flatnonzero(np.r_[True, touch[1:] != touch[:-1], True]); out = []
    for a, b in zip(e[:-1], e[1:]):
        if not touch[a]:
            P = np.r_[0.0, np.cumsum(dp[a:b])]
            out.append({"P": P + np.arange(len(P)) * 1e-9, "L": P[-1], "u": np.arange(a, b + 1.0), "psi": psi[a:b + 1], "v": v[a:b + 1]})
    return out


def windows(T, c, starts):
    """K-core and bookkeeping of the windows of one piece that start at `starts` (yd into the piece)."""
    u = np.interp(np.asarray(starts, float)[:, None] + STEP * np.arange(X.M + 1), c["P"], c["u"])
    psi = np.interp(u, c["u"], c["psi"]); lv = np.log(np.maximum(np.interp(u, c["u"], c["v"]), X.FLOOR_V))
    tu, dl = np.diff(psi, axis=1), np.diff(lv, axis=1)
    cf = np.r_[0, np.cumsum(T.filled[T.s0:])]
    nf = cf[np.floor(u[:, -1] + X.EPS).astype(int) + 1] - cf[np.ceil(u[:, 0] - X.EPS).astype(int)]
    return {"F": np.c_[tu, dl] / STEP, "u0": u[:, 0], "um": u[:, X.M // 2], "u1": u[:, -1], "ok": nf < X.MOSTLY_FILLED}


def signals(c, o=0.0):
    """Turn and dlogv per yd averaged over 1 yd, from o yd into the piece on."""
    g = np.arange(o, c["L"] + 1e-9, GRID)
    lo, hi = np.maximum(g - HALF, o), np.minimum(g + HALF, c["L"]); w = np.maximum(hi - lo, 1e-6)
    f = lambda p, k: np.interp(np.interp(p, c["P"], c["u"]), c["u"], c[k])
    lv = lambda p: np.log(np.maximum(f(p, "v"), X.FLOOR_V))
    return g, (f(hi, "psi") - f(lo, "psi")) / w, (lv(hi) - lv(lo)) / w


def crossings(g, s, level):
    """Places where s rises above the level, re-armed below REARM * level; the first point counts if already above."""
    out, armed = [], True
    for i in np.flatnonzero((s >= level) | (s < REARM * level)):
        if s[i] < level:
            armed = True
        elif armed:
            armed = False
            out.append(g[i] if i == 0 or s[i] == s[i - 1] else g[i - 1] + (g[i] - g[i - 1]) * np.clip((level - s[i - 1]) / (s[i] - s[i - 1]), 0, 1))
    return out


def onsets(c, lev, o=0.0):
    g, a, b = signals(c, o); keep = []
    for p in sorted(crossings(g, np.abs(a), lev[0]) + crossings(g, np.abs(b), lev[1])):
        if not keep or p - keep[-1] >= MERGE:
            keep.append(p)
    return np.array([p for p in keep if p + LEN <= c["L"] + 1e-9], float)


def peaks(c, lev, o=0.0):
    """-> window starts, peak places"""
    g, a, b = signals(c, o); s = np.maximum(np.abs(a) / lev[0], np.abs(b) / lev[1])
    i, _ = find_peaks(np.r_[0, s, 0], height=1, prominence=REARM, distance=int(round(MERGE / GRID)))
    p = g[i - 1]
    return np.clip(p - LEN / 2, o, c["L"] - LEN), p


def starts(c, method, lev, o=0.0):
    if c["L"] - o < LEN - 1e-9:
        return np.zeros(0)
    if method == "snap":
        return o + LEN * np.arange(int((c["L"] - o + 1e-12) / STEP) // X.M)
    if method == "slide":
        return o + STEP * np.arange(int((c["L"] - o + 1e-12) / STEP) - X.M + 1)
    return onsets(c, lev, o) if method == "onset" else peaks(c, lev, o)[0]


def place(T, cs, method, lev, off=None):
    """All windows of a play for one method, in order, with the piece number."""
    W = [dict(windows(T, c, s), piece=np.full(len(s), i)) for i, c in enumerate(cs)
         for s in [starts(c, method, lev, 0.0 if off is None else off[i])] if len(s)]
    if not W:
        return {"F": np.zeros((0, 8)), **{k: np.zeros(0) for k in ("u0", "um", "u1")}, "ok": np.zeros(0, bool), "piece": np.zeros(0, int)}
    return {k: np.concatenate([w[k] for w in W]) for k in W[0]}


# ================================================================ workers
_G = {}


def _init(p, nm, lev, methods, conds=None):
    _G.update(p=p, nm=nm, lev=lev, methods=methods, conds=conds or CONDS)


def neighbours(mid, pos, k):
    """The k places in pos (sorted) nearest to each mid. (len(mid), k) indices, -1 where there are fewer."""
    j = np.argsort(np.abs(mid[:, None] - pos[None]), axis=1, kind="stable")[:, :k]
    return np.pad(j, ((0, 0), (0, k - j.shape[1])), constant_values=-1)


def take(W, j):
    """K-core rows of the windows j (n, tries); NaN where there is none or it is left out."""
    F = np.full(j.shape + (8,), np.nan, np.float32); ok = j >= 0
    if ok.any():
        ok[ok] = W["ok"][j[ok]]; F[ok] = W["F"][j[ok]]
    return F


def new_amounts(W, cum):
    """Progress, turning and speed change inside each window that no earlier window covers (windows in time order)."""
    n = len(W["u0"]); out = np.zeros((n, 3)); end = 0.0; x = np.arange(cum.shape[1])
    for i in np.argsort(W["u0"], kind="stable"):
        a, b = max(W["u0"][i], end), W["u1"][i]
        if W["ok"][i] and b > a:
            out[i] = [np.interp(b, x, c) - np.interp(a, x, c) for c in cum]; end = b
    return out


def w_play(tr):
    p, lev = _G["p"], _G["lev"]; T = X.track(tr, p)
    if T is None:
        return None
    cs = curves(T); s = slice(T.s0, None); z = lambda a: np.r_[0.0, np.cumsum(a[s])]
    run = z(T.ds); v = T.f.speed.to_numpy()[s]                                # yards run since the snap, speed
    cum = np.stack([z(T.dp), z(np.abs(T.turn)), z(np.abs(T.dlv))]); x = np.arange(cum.shape[1]); prog = cum[0]
    rng = np.random.default_rng([7, tr["id"]]); off = rng.uniform(0, MOVE, 200)
    rep = {}
    for c, (f, m, moved) in _G["conds"].items():
        w = X.warp(tr, f)
        if m:
            w["x"], w["y"] = cutnoise.add_tracking_noise(w["x"], w["y"], _G["nm"], m, np.random.default_rng([8, tr["id"], int(f * 10)]))
        T2 = X.track(w, p)
        if T2 is None:
            rep[c] = None; continue
        c2 = curves(T2); o = off[np.arange(len(c2)) % 200] if moved else np.zeros(len(c2))
        to = lambda u, f=f: np.interp(np.asarray(u) / f, x, prog)                  # replay time -> yd along the original play
        cutout = np.array([(to(q["u"][0]), to(np.interp(min(d, q["L"]), q["P"], q["u"]))) for q, d in zip(c2, o)]).reshape(-1, 2)
        rep[c] = (T2, c2, o, to, cutout)
    out = {}
    slide = place(T, cs, "slide", lev)
    for m in _G["methods"]:
        W = place(T, cs, "snap" if m == "slide" else m, lev); n = len(W["u0"])
        r = {"F": W["F"].astype(np.float32), "ok": W["ok"], "new": new_amounts(W, cum), "u0": W["u0"], "u1": W["u1"], "piece": W["piece"],
             "cover": new_amounts(slide if m == "slide" else W, cum).sum(0), "part": {}, "gap": {}, "test": {}}
        d0, d1 = np.interp(W["u0"], x, run), np.interp(W["u1"], x, run)
        r.update(dist=d0, v_in=np.interp(W["u0"], x, v), v_avg=(d1 - d0) / ((W["u1"] - W["u0"]) * X.DEFAULTS["dt"]),
                 net_turn=W["F"][:, :X.M].sum(1) * STEP, net_dlogv=W["F"][:, X.M:].sum(1) * STEP)
        a, b, mid = (np.interp(W[k], x, prog) for k in ("u0", "u1", "um"))
        if m == "slide":                                                      # 4 neighbouring starts, for the random Ks
            j = np.full((n, TRIES), -1)
            for i in range(n):
                q = np.flatnonzero(slide["piece"] == W["piece"][i])
                if len(q) >= TRIES:
                    at = np.argmin(np.abs(slide["u0"][q] - W["u0"][i])); j[i] = q[np.clip(at - 2, 0, len(q) - TRIES)] + np.arange(TRIES)
            r["pool"] = take(slide, j)
        k = TRIES if m == "slide" else 1
        for c, R in rep.items():
            r["part"][c] = np.full((n, k, 8), np.nan, np.float32); r["gap"][c] = np.full(n, np.nan); r["test"][c] = np.ones(n, bool)
            if R is None:
                continue
            T2, c2, o, to, cutout = R; V = place(T2, c2, m, lev, o)
            for lo, hi in cutout:
                r["test"][c] &= ~((a < hi - 1e-6) & (b > lo + 1e-6))
            if n and len(V["u0"]):
                pos = to(V["um"]); j = neighbours(mid, pos, k); r["part"][c] = take(V, j); r["gap"][c] = pos[j[:, 0]] - mid
        out[m] = r
    return {"id": tr["id"], "nfl_id": tr["nfl_id"], "pos_group": tr["pos_group"], "total": cum[:, -1], "m": out}


def build(trs, cfg, lev, workers, methods=METHODS, conds=None):
    X.assert_dev(trs)
    with Pool(workers, initializer=_init, initargs=(prep_params(cfg), cutnoise.noise_model(cfg), lev, methods, conds)) as pool:
        res = [r for r in pool.imap(w_play, trs, chunksize=40) if r is not None]
    D = {"total": sum(r["total"] for r in res), "plays": len(res)}
    for m in methods:
        n = [len(r["m"][m]["ok"]) for r in res]; cat = lambda f: np.concatenate([f(r["m"][m]) for r in res])
        K = pd.DataFrame({k: np.repeat([r[k] for r in res], n) for k in ("id", "nfl_id", "pos_group")})
        K["ok"] = cat(lambda q: q["ok"]); K["u0"], K["u1"] = cat(lambda q: q["u0"]), cat(lambda q: q["u1"])
        for q in ("dist", "v_in", "v_avg", "net_turn", "net_dlogv"):
            K[q] = cat(lambda z: z[q])
        K["new_prog"], K["new_turn"], K["new_dlv"] = cat(lambda q: q["new"]).T
        F = cat(lambda q: q["F"]); K["class"] = None
        D[m] = {"K": K, "F": F, "cover": sum(r["m"][m]["cover"] for r in res), "pool": cat(lambda q: q["pool"]) if m == "slide" else F[:, None],
                **{w: {c: cat(lambda q: q[w][c]) for c in conds or CONDS} for w in ("part", "gap", "test")}}
    return D


def classes(F, cuts):
    t = np.abs(F[:, :X.M]).mean(1); s = np.abs(F[:, X.M:].mean(1))
    return np.where(t > cuts[0], A.CLASSES[0], np.where(s >= cuts[1], A.CLASSES[1], A.CLASSES[2]))


# ================================================================ ranks with equal tries
def tries_rank(Q, player, partners, pool, pool_player, seed=0, n_random=N_RANDOM, chunk=400, threads=6):
    """Q (n, d) scaled originals; partners name -> (n, k, d), NaN = unusable try; pool (N, k, d), all finite.
    Rank of the best true try among n_random random Ks of other players, each given as many tries as the true partner
    had usable ones. No usable try -> inf (a miss)."""
    k = pool.shape[1]; N = len(pool); d = Q.shape[1]
    out = {c: np.full(len(Q), np.inf) for c in partners}
    share = np.bincount(np.unique(pool_player, return_inverse=True)[1]).max() / N
    extra = min(N, int(n_random * (1 + 4 * share) + 60)); at = range(0, len(Q), chunk); seeds = np.random.SeedSequence(seed).spawn(len(at))

    def one(z):
        i0, ss = z; sl = slice(i0, min(i0 + chunk, len(Q))); q = Q[sl]; rng = np.random.default_rng(ss)
        j = rng.choice(N, extra, replace=False); C = pool[j]
        if k > 1:                                                             # tries of a random K in random order
            C = np.take_along_axis(C, rng.random((extra, k)).argsort(1)[:, :, None], 1)
        ok = player[sl][:, None] != pool_player[j][None]; ok &= np.cumsum(ok, 1) <= n_random
        assert (ok.sum(1) == n_random).all(), "too few random Ks from other players"
        D = A.dist2(q, C.reshape(-1, d), SG).reshape(len(q), extra, k)
        D = np.minimum.accumulate(D, axis=2)
        for c, P in partners.items():
            p = P[sl]; dd = np.stack([A.dist2_pairs(q, p[:, i], SG) for i in range(k)], 1)
            n = np.isfinite(dd).sum(1); best = np.where(n > 0, np.nanmin(np.where(np.isfinite(dd), dd, np.inf), 1), np.inf)[:, None]
            R = np.where(ok, D[np.arange(len(q)), :, np.maximum(n, 1) - 1], np.inf)
            r = 1 + (R < best).sum(1) + 0.5 * ((R == best) & ok).sum(1)
            out[c][sl] = np.where(n > 0, r, np.inf)
    with ThreadPool(threads) as tp:
        tp.map(one, zip(at, seeds))
    return out


def score(D, scale, cuts, methods=METHODS):
    """-> per method: tested table with one rank column per condition (NaN = not tested), LB left out."""
    out = {}
    for m in methods:
        d = D[m]; K = d["K"]; K["class"] = classes(d["F"], cuts); use = K.ok.to_numpy(); Z = scale(d["F"][use].astype(float))
        good = np.isfinite(d["pool"]).all(axis=(1, 2)) & use
        pool = scale(d["pool"][good].astype(float).reshape(-1, 8)).reshape(-1, d["pool"].shape[1], 8)
        P = {c: scale(d["part"][c][use].astype(float).reshape(-1, 8)).reshape(use.sum(), -1, 8) for c in CONDS}
        r = tries_rank(Z, K.nfl_id.to_numpy()[use], P, pool, K.nfl_id.to_numpy()[good])
        R = K[use].reset_index(drop=True)
        for c in CONDS:
            R[c] = np.where(d["test"][c][use], r[c], np.nan); R[f"gap|{c}"] = np.where(d["test"][c][use], d["gap"][c][use], np.nan)
        out[m] = R[R.pos_group != "LB"].reset_index(drop=True)
    return out


def cells(S, methods, conds=MAIN, cls=A.CLASSES[:2]):
    """Player sums of hits and counts: (methods, cells, 2, players)"""
    pl = np.unique(np.concatenate([S[m].nfl_id for m in methods])); out = np.zeros((len(methods), len(conds) * len(cls), 2, len(pl)))
    for i, m in enumerate(methods):
        for j, (c, k) in enumerate((c, k) for c in conds for k in cls):
            d = S[m][(S[m]["class"] == k) & S[m][c].notna()]; w = np.searchsorted(pl, d.nfl_id)
            out[i, j, 0] = np.bincount(w, d[c] <= 0.01 * N_RANDOM, len(pl)); out[i, j, 1] = np.bincount(w, minlength=len(pl))
    return out


def winner(S, cover, methods=METHODS, boots=2000, seed=0):
    """The rule in LOG.md. -> scores, intervals, lead intervals, verdict"""
    H = cells(S, methods); n = H.shape[-1]; mean = lambda W: (H[:, :, 0] @ W / (H[:, :, 1] @ W)).mean(1)
    s = mean(np.ones((n, 1)))[:, 0]; B = mean(np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), boots).T.astype(float))
    ci = np.quantile(B, [0.025, 0.975], axis=1).T; el = [i for i, m in enumerate(methods) if min(cover[m][1:]) >= 0.5]
    if not el:
        return s, ci, {}, "no eligible method"
    b = max(el, key=lambda i: s[i]); lead = {methods[i]: (s[b] - s[i], *np.quantile(B[b] - B[i], [0.025, 0.975])) for i in range(len(methods)) if i != b}
    tied = [methods[i] for i in el if i != b and lead[methods[i]][1] <= 0]
    return s, ci, lead, NAMES[methods[b]] if not tied else "tied: " + ", ".join(NAMES[m] for m in [methods[b]] + tied)


# ================================================================ report
def pct(v, d=1):
    return "" if not np.isfinite(v) else f"{100 * v:.{d}f}%"


def rep_align(D, S, cover, V, title="K-core scaling of step 5"):
    s, ci, lead, verdict = V; hit = lambda x: (x.dropna() <= 0.01 * N_RANDOM).mean()
    rows = [{"method": NAMES[m], "score": pct(s[i]), "95% interval": f"{pct(ci[i][0])} to {pct(ci[i][1])}",
             "lead of the top method": "-" if m not in lead else f"{100 * lead[m][0]:+.1f} ({100 * lead[m][1]:+.1f} to {100 * lead[m][2]:+.1f})",
             "covers: progress": pct(cover[m][0]), "covers: turning": pct(cover[m][1]), "covers: speed change": pct(cover[m][2])} for i, m in enumerate(METHODS)]
    L = [f"**Winner by the rule fixed in advance ({title}): {verdict}**", "", A.md(pd.DataFrame(rows), index=False), ""]
    rows = []
    for k in A.CLASSES:
        for c in CONDS:
            r = {"Ks": k, "replay": c}
            for m in METHODS:
                x = S[m].loc[S[m]["class"] == k, c].dropna(); r[NAMES[m]] = f"{pct(hit(x))} ({x.median():.0f})"
            rows.append(r)
    return L + ["Closest 1% (median rank). Chance = 1% (about 500).", "", A.md(pd.DataFrame(rows), index=False), ""]


def shared(q, ev):
    """Rows of q that share at least half their time with some window of ev (same play)."""
    m = q.reset_index()[["index", "id", "u0", "u1"]].merge(ev[["id", "u0", "u1"]], on="id", suffixes=("", "_e"))
    h = np.minimum(m.u1, m.u1_e) - np.maximum(m.u0, m.u0_e) >= 0.5 * (m.u1 - m.u0)
    return q.index.isin(m["index"][h])


def rep_extra(D, S, cover):
    L = ["### How well do windows land in the same place?", "", "Distance along the play between the middle of a K and the middle of its "
         "partner (for sliding: the nearest try). Missed = no usable partner.", ""]; rows = []
    for m in METHODS:
        for c in MAIN:
            d = S[m][S[m][c].notna() & (S[m]["class"] != "straight")]; g = d[f"gap|{c}"].abs()
            rows.append({"method": NAMES[m], "replay": c, "Ks tested": f"{len(d):,}", "median yd": f"{g.median():.2f}", "within 0.25 yd": pct((g <= 0.25).mean()),
                         "over 1 yd": pct((g > 1).mean()), "missed": pct(np.isinf(d[c]).mean())})
    L += [A.md(pd.DataFrame(rows), index=False), "", "### The same movements", "", "(a) and (b) only on their Ks that share at least half their time with an "
          "onset K or a peak K, next to those event Ks. Mean closest 1% over the 4 main replays.", ""]; rows = []
    for ev in ("onset", "peak"):
        for m in ("snap", "slide", ev):
            q = S[m]; q = q if m == ev else q[shared(q, S[ev])]
            f = lambda d, cs=MAIN: pct(np.mean([(d[c].dropna() <= 0.01 * N_RANDOM).mean() for c in cs])); t, b = (q[q["class"] == k] for k in A.CLASSES[:2])
            rows.append({"movements at": f"{ev}s", "method": NAMES[m], "Ks": f"{len(q):,}", **{f"{k}, {n}": f(d, cs) for k, d in (("turning", t), ("braking or driving", b))
                         for n, cs in (("no noise", MAIN[:2]), ("noise", MAIN[2:]))}})
    L += [A.md(pd.DataFrame(rows), index=False), "", "### What each method covers", ""]; rows = []
    for m in METHODS:
        K = D[m]["K"]; K = K[K.pos_group != "LB"]; u = K[K.ok]; tot = D["total"]; q = S[m]
        f = {}
        for a, t in (("new_turn", "turning"), ("new_dlv", "speed change")):
            i = 1 if a == "new_turn" else 2
            h = [np.average(z[c] <= 0.01 * N_RANDOM, weights=z[a] + 1e-12) for c in MAIN for z in [q[q[c].notna()]]]; f[t] = cover[m][i] * np.mean(h)
        rows.append({"method": NAMES[m], "Ks per play": f"{len(K) / D['plays']:.1f}", "left out": pct(1 - K.ok.mean()),
                     **{f"{k}": pct((u["class"] == k).mean()) for k in A.CLASSES}, "turning found again": pct(f["turning"]), "speed change found again": pct(f["speed change"])})
    return L + [A.md(pd.DataFrame(rows), index=False), "", "\"Found again\" = share of all post-snap turning (or speed change) that is covered and whose K has its "
                "partner in the closest 1%, averaged over the 4 main replays. For sliding, the Ks per play and class shares are those of (a), which are its test Ks.", ""]


def refit(cfg, od):
    """K-core scaling and PCA with and without first Ks. -> report lines, the two scalings"""
    t = pd.read_parquet(out_dir(cfg, "data") / "fixedlen_dist.parquet", columns=CORE + ["kind", "still", "mostly_filled", "pos_group", "k_num", "speed_in", "nfl_id", "fold", "speed_avg", "since_snap", "class"])
    k = t[(t.kind == "game") & ~t.still & ~t.mostly_filled]; fit = k[k.pos_group != "LB"]; first = fit.k_num == 0; bl = A.KSETS["K-core"]; R = {}
    arr = lambda d: d[CORE].to_numpy(float)
    for nm, d in (("with", fit), ("without", fit[~first])):
        w = A.group_weights(d.pos_group); sc = A.Scale(bl).fit(arr(d), w); M = A.moment(sc(arr(d)), SG, w); val, P = A.pca(M)
        R[nm] = dict(d=d, sc=sc, M=M, val=val, P=P, cv=A.cv_dims(arr(d), bl, d.pos_group.to_numpy(), d.fold.to_numpy()).mean(0))
    a, b = R["with"], R["without"]
    L = ["## 2. K-core without first Ks", "", f"First Ks are {first.mean():.1%} of the {len(fit):,} fitted Ks (LB and left-out Ks not counted); {len(b['d']):,} remain. "
         f"{(b['d'].speed_in < 1).mean():.1%} of those still start under 1 yd/s, against {(fit.speed_in[first] < 1).mean():.0%} of first Ks.", "",
         A.md(pd.DataFrame({"column": CORE, **{f"{x}: {n} first Ks": [f"{v:.3f}" for v in f(r)] for n, r in R.items() for x, f in
                            (("mean", lambda r: r["sc"].mu), ("SD", lambda r: r["sc"].sd), ("lower cap", lambda r: r["sc"].lo), ("upper cap", lambda r: r["sc"].hi))}}), index=False), "",
         "Dimensions on held-out players for 80 / 90 / 95%: " + "; ".join(f"{n} first Ks {' / '.join(f'{x:.1f}' for x in r['cv'])}" for n, r in R.items()) + ".", ""]
    rows = [{"dim": i + 1, "first Ks": n, "variance": pct(r["val"][i] / r["val"].sum()),
             "largest loadings": ", ".join(f"{CORE[j]} {r['P'][j, i]:+.2f}" for j in np.argsort(-np.abs(r["P"][:, i]))[:5] if abs(r["P"][j, i]) > 0.15)} for i in range(4) for n, r in R.items()]
    L += [A.md(pd.DataFrame(rows), index=False), ""]
    M = A.moment(a["sc"](arr(b["d"])), SG, A.group_weights(b["d"].pos_group)); c1, c2 = A.captured(M, a["P"]), A.captured(M, A.pca(M)[1])
    L += ["Same rows (no first Ks) in the old scaling: the old dimensions hold " + " / ".join(pct(c1[i]) for i in range(4)) + " of the variance with 1 / 2 / 3 / 4, the rows' own best dimensions "
          + " / ".join(pct(c2[i]) for i in range(4)) + ".", ""]
    d = k[k.k_num > 0].reset_index(drop=True); rng = np.random.default_rng(0); q = rng.choice(len(d), 3000, replace=False); pl = d.nfl_id.to_numpy()
    nn = [A.closest(r["sc"](arr(d))[q], r["sc"](arr(d)), SG, pl[q], pl, 10)[0] for r in (a, b)]; same = np.array([len(set(x) & set(y)) / 10 for x, y in zip(*nn)]); cl = d["class"].to_numpy()[q]
    L += [f"10 closest matches kept when only the scaling changes (3,000 later Ks matched to later Ks): {pct(same.mean())}; " + ", ".join(f"{c} {pct(same[cl == c].mean())}" for c in A.CLASSES) + ".", ""]
    g = lambda r: r["d"]; Y = lambda r: np.r_[r["sc"](arr(r["d"])) @ r["P"][:, :3], (r["sc"](arr(r["d"])) * np.where(SG, -1, 1)) @ r["P"][:, :3]]
    db = lambda z: np.r_[z, z]
    A._density(("dist", "K-core without first Ks", Y(b), db(g(b).pos_group.to_numpy()), db(g(b).speed_avg.to_numpy(float)), db(g(b).since_snap.to_numpy(float)), b["val"][:3] / b["val"].sum(), od / "density_nofirst.png"))
    return L + ["![without first Ks](density_nofirst.png)", ""], a["sc"], b["sc"]


COLORS = {"snap": "#257de0", "slide": "#f47230", "onset": "#00b894", "peak": "#f2a600"}


def draw_scores(S, path):
    plt, _ = A._plt(); fig, axs = plt.subplots(1, 4, figsize=(13, 4), sharey=True)
    for ax, c in zip(axs, MAIN):
        for i, k in enumerate(A.CLASSES):
            for j, m in enumerate(METHODS):
                x = S[m].loc[S[m]["class"] == k, c].dropna(); v = 100 * (x <= 0.01 * N_RANDOM).mean(); y = -i * 1.3 - j * 0.24
                ax.plot([0, v], [y, y], "-", color=A.GRID, lw=2, zorder=1); ax.plot(v, y, "o", ms=9, color=COLORS[m], mec=A.SURF, zorder=2)
                ax.annotate(f"{'abcd'[j]}  {v:.0f}%", (v, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=A.INK2)
        ax.set_title(c.capitalize(), fontsize=10); ax.set_yticks([-i * 1.3 - 0.36 for i in range(3)], [x.capitalize() for x in A.CLASSES]); ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("True partner in closest 1%, % of Ks")
    fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=8, color=COLORS[m], label=NAMES[m]) for m in METHODS], loc="upper right", ncol=4, frameon=False)
    fig.suptitle("Start moved 0-2 yd: how often a K finds its replay (chance 1%)", x=0.01, ha="left", fontsize=11); fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(path, dpi=90); plt.close(fig)


def draw_examples(trs, cfg, lev, path, seed=3, n=3):
    """Windows of every method on 3 plays and on their slower replay with a moved start, along the play."""
    plt, _ = A._plt(); p = prep_params(cfg); rng = np.random.default_rng(seed); fig, axs = plt.subplots(n, 1, figsize=(13, 3.6 * n)); done = 0
    for i in rng.permutation(len(trs)):
        T = X.track(trs[i], p); cs = curves(T) if T else []
        if len(cs) != 1 or not 14 < cs[0]["L"] < 30 or len(onsets(cs[0], lev)) < 3:
            continue
        ax = axs[done]; c = cs[0]; g, a, b = signals(c); T2 = X.track(X.warp(trs[i], 1.2), p); c2 = curves(T2); prog = np.r_[0, np.cumsum(T.dp[T.s0:])]; o = rng.uniform(0, 2, len(c2))
        base = prog[int(c["u"][0])]; ax.plot(g + base, np.abs(a) / lev[0], color=A.INK, lw=1.5, label="Turning / level"); ax.plot(g + base, np.abs(b) / lev[1], color="#8a8984", lw=1.5, label="Speed change / level"); ax.axhline(1, color=A.GRID, lw=1)
        for j, m in enumerate(["snap", "onset", "peak"]):
            for y, (TT, cc, oo, f) in ((-0.5 - j * 1.1, (T, cs, None, 1.0)), (-0.9 - j * 1.1, (T2, c2, o, 1.2))):
                W = place(TT, cc, m, lev, oo)
                for z, (u0, u1) in enumerate(zip(W["u0"], W["u1"])):
                    s0, s1 = np.interp([u0 / f, u1 / f], np.arange(len(prog)), prog); ax.plot([s0 + 0.08, s1 - 0.08], [y - 0.09 * (z % 2)] * 2, color=COLORS[m], lw=4, alpha=1 if f == 1 else 0.5, solid_capstyle="butt")
            ax.text(base - 0.2, -0.7 - j * 1.1, NAMES[m], ha="right", va="center", fontsize=8, color=A.INK2)
        ax.set_ylim(-3.6, 5); ax.set_yticks([0, 1, 2, 3, 4]); ax.set_xlim(base - 3.2, base + c["L"] + 0.3); ax.set_title(f"{trs[i]['pos_group']} play {trs[i]['id']}", loc="left", fontsize=9); done += 1
        if done == n:
            break
    axs[0].legend(frameon=False, ncol=2, loc="upper right"); axs[-1].set_xlabel("Progress along the original play, yd")
    fig.suptitle("Windows on the original (solid) and on its slower replay with a moved start (pale). They should line up.", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(path, dpi=80); plt.close(fig)


def levels(cfg, share=1 / 3):
    """Event level per yd for each signal, from step 5's distance Ks; and step 5's class cuts."""
    t = pd.read_parquet(out_dir(cfg, "data") / "fixedlen_dist.parquet", columns=["kind", "still", "pos_group", "net_turn", "net_dlogv", "total_turn", "shp_total", "path"])
    k = t[(t.kind == "game") & ~t.still & (t.pos_group != "LB")]
    return tuple(float((k[c].abs() / LEN).quantile(1 - share)) for c in ("net_turn", "net_dlogv")), A.classify(t)[1]


def run(cfg, plays, workers):
    od = out_dir(cfg, "reports", "fixedlen", "align", *(["pilot"] if plays else [])); t0 = time.time(); say = lambda s: print(f"{time.time() - t0:6.0f} s  {s}", flush=True)
    lev, cuts = levels(cfg); units = cutnoise.real_units(cfg, cutnoise.N_REAL_PER_PLAYER); ids = np.random.default_rng(0).permutation(np.sort(units.unit_id))
    if plays:
        units = units[units.unit_id.isin(ids[:plays])]
    trs = data.game_trajectories(units, cfg, pre_snap=True); X.assert_dev(trs); say("loaded")
    part2, sc, sc2 = refit(cfg, od); say("refit without first Ks")
    D = build(trs, cfg, lev, workers); cover = {m: D[m]["cover"] / D["total"] for m in METHODS}; say("windows built")
    S = score(D, sc, cuts); V = winner(S, cover); say("ranked: " + V[3])
    S2 = score(D, sc2, cuts); V2 = winner(S2, cover); say("ranked, scaling without first Ks: " + V2[3])
    rows = []; sub = [t for t in trs if t["id"] in set(ids[:4000].tolist())]
    for nm, sh in (("top half", 1 / 2), ("top third (used)", 1 / 3), ("top fifth", 1 / 5)):
        l2 = levels(cfg, sh)[0]; E = build(sub, cfg, l2, workers, ["onset", "peak"]); Q = score(E, sc, cuts, ["onset", "peak"]); cv = {m: E[m]["cover"] / E["total"] for m in ("onset", "peak")}; s = winner(Q, cv, ["onset", "peak"], 50)[0]
        for i, m in enumerate(("onset", "peak")):
            rows.append({"event level": nm, "turn, deg per yd": f"{np.rad2deg(l2[0]):.1f}", "dlogv per yd": f"{l2[1]:.3f}", "method": NAMES[m], "score": pct(s[i]), "covers: turning": pct(cv[m][1]), "covers: speed change": pct(cv[m][2])})
    say("event levels")
    draw_scores(S, od / "scores.png"); draw_examples(trs, cfg, lev, od / "examples.png")
    L = ["# Where should a K start? Window alignment, distance version, K-core", "", f"{D['plays']:,} plays, development players only. Rules and settings: LOG.md, 2026-12-22 (window alignment).", "", "<!-- SUMMARY -->", "",
         "## 1. Four ways to place windows", "", *rep_align(D, S, cover, V), "![scores](scores.png)", "", "![examples](examples.png)", "", *rep_extra(D, S, cover),
         f"### Event level (first {len(sub):,} random plays)", "", A.md(pd.DataFrame(rows), index=False), "", *part2, "### The alignment test with scaling fitted without first Ks", "", *rep_align(D, S2, cover, V2, "scaling without first Ks"),
         f"Settings: event levels {np.rad2deg(lev[0]):.1f} deg and {lev[1]:.3f} dlogv per yd; class cuts {cuts[0]:.3f} and {cuts[1]:.3f}. Run time {time.time() - t0:.0f} s.", ""]
    (od / "report.md").write_text("\n".join(L))
    if not plays:
        for m in METHODS:
            S[m].to_parquet(od / f"ranks_{m}.parquet", index=False)
    say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["run"]); ap.add_argument("--plays", type=int); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    run(load_config(), a.plays, a.workers)
