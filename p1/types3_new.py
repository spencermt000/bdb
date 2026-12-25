"""v3.0 analyses 6: what is new next to analyses 1 to 5 (CLAUDE_v3.0_analyses.md section 13, LOG.md 2026-12-25). Analyses 1 to 4 with the new types come from their own code with V3_PREP=new.

    V3_PREP=new .venv/bin/python -m p1.types3_new            can the slow types be trusted, and where the new types come from
    V3_PREP=new .venv/bin/python -m p1.types3_new scores     same label closer, 9 from version 4 and 20 from version 2 together
    V3_PREP=new .venv/bin/python -m p1.types3_new line       speed groups near the 5% line at 0.75"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import check1_setup as S1, feat3_final as X3, fixed4 as F, types3_make as K, types3_runs as X, types3_squeeze as Q
from .common import load_config, out_dir
from .feat3_setup import COL

SLOW, FEW, NOISE = 2., 30, ("0.5x", "1x")
BINS = {"angle": np.array([0, 2, 5, 10, 20, 30, 45, 60, 90, 120, 1e9]), "speed": np.array([-1e9, -2, -1.5, -1, -.75, -.5, -.25, -.1, 0, .1, .25, .5, .75, 1, 1.5, 2, 1e9])}
MIX = "9 no squeeze, 20 larger floor"


def turned(a, b):
    """How far apart two turns with a side are, the short way around."""
    d = np.abs(a - b) % 360; return np.minimum(d, 360 - d)


def like(x, w, e, fast, bins):
    """Weights for the fast windows, so that x is spread over the bins as in the windows e. -> weights, share of e in bins with enough fast windows."""
    b = np.digitize(x, bins[1:-1]); n = len(bins) - 1; T, D = np.bincount(b[e], w[e], n), np.bincount(b[fast], w[fast], n); ok = np.bincount(b[fast], minlength=n) >= FEW; r = np.where(ok & (D > 0), T / np.where(D > 0, D, 1), 0); return np.where(fast, w * r[b], 0), T[ok].sum() / T.sum()


def w_noisy(a):
    """Noisy windows of some plays: still or not, the 7 features as they are, and the turn with its side."""
    sc, L = a; O = []
    for k, x, y in L: P = X3.new_play(k, x, y, sc); V = P[[COL[q] for q in X3.FINAL]].to_numpy(np.float32); O.append((P.is_still.to_numpy(), V, V[:, X3.FINAL.index("20")] * np.where(P[X3.SIDE] == "left", -1, 1)))
    return O


def spread(v, w): return F.quantile(v, w, np.array([.5, .9])) if w.sum() > 0 else (np.nan, np.nan)


def one_set(a):
    """One set of types on the windows it reads -> a row per type, and the slow types together against the others."""
    prep, l, r, lim, t, N, C, D = a; S, U, at, w, V, sg = (D[c] for c in ("S", "U", "at", "w", "V", "signed")); j9 = X3.FINAL.index("9"); x = V[:, X3.FINAL.index("20")] if l == "angle" else V[:, j9]; v1 = V[:, X3.FINAL.index("1")]; slow = v1 < SLOW; m = len(C); W = np.bincount(t, w, m + 1); share = np.bincount(t, w * slow, m + 1) / np.where(W > 0, W, 1); is_slow = share > .5; is_slow[0] = False; near = F.between(C / 2) <= lim; near = np.pad(near, ((1, 0), (1, 0))); near[0, 0] = True; per = lambda c: np.bincount(at, c, len(U)); base = {"types from": prep, "layer": l, "reading": r, "limit": lim}; O = [{**base, "type": j, "share, %": 100 * W[j] / W.sum(), "under 2 yd/s, %": 100 * share[j], "slow type": bool(is_slow[j])} for j in range(1, m + 1)]; G = []
    for nz in NOISE:
        tn, (sn, n9) = N[nz].astype(np.int64), D[nz]; same = tn == t; close = near[t, tn]; p = np.bincount(tn, w, m + 1) / w.sum(); ch = turned(sg, sn) if l == "angle" else np.abs(n9 - x); flip = (np.sign(sg) != np.sign(sn)) if l == "angle" else (np.sign(x) != np.sign(n9))
        for j in range(1, m + 1):
            e = t == j; row = O[j - 1]; row["yards, middle"] = F.quantile(.4 * v1[e], w[e], np.array([.5]))[0]; row["size, middle"] = F.quantile(np.abs(x[e]), w[e], np.array([.5]))[0]
            for nm, c in (("keeps", same), ("keeps or a close one", close)): z = X.ends(S.draws(per(e & c), per(e))["both"][:, 0]); row |= {f"{nz} {nm}, %": 100 * z["value"], f"{nz} {nm}, % low": 100 * z["low"], f"{nz} {nm}, % high": 100 * z["high"]}
            go = np.bincount(tn[e], w[e], m + 1); go[j] = 0; k = int(go.argmax()); was = tn == j; f, cov = like(x, w, e, ~slow, BINS[l]); a_, b_ = spread(ch[e], w[e]); c_, d_ = spread(ch[~slow], f[~slow]); fs = max(f.sum(), 1e-300)
            row |= {f"{nz} luck, %": 100 * p[j], f"{nz} was in it before, %": 100 * w[was & e].sum() / max(w[was].sum(), 1e-300), f"{nz} others go mostly to": k, f"{nz} share of the others, %": 100 * go[k] / max(go.sum(), 1e-300), f"{nz} that one is close": bool(near[j, k]), f"{nz} change, middle": a_, f"{nz} change, 90%": b_, f"{nz} flips, %": 100 * w[e & flip].sum() / w[e].sum(), "covered by faster windows, %": 100 * cov, f"{nz} faster ones: keeps, %": 100 * f[same].sum() / fs, f"{nz} faster ones: change, middle": c_, f"{nz} faster ones: change, 90%": d_, f"{nz} faster ones: flips, %": 100 * f[flip].sum() / fs}
        big = [("windows in slow types", is_slow[t]), ("windows in other types", ~is_slow[t]), ("windows under 2 yd/s", slow), ("windows from 2 yd/s", ~slow)] + ([("under 2 yd/s, 60° or more", slow & (x >= 60)), ("from 2 yd/s, 60° or more", ~slow & (x >= 60))] if l == "angle" else [])
        for nm, e in big:
            if not e.any(): continue
            for side, d in S.draws(per(e & same), per(e)).items(): z = X.ends(d[:, 0]); G.append({**base, "noise": nz, "windows": nm, "side": side, "share, %": 100 * w[e].sum() / w.sum(), "keeps, %": 100 * z["value"], "low": 100 * z["low"], "high": 100 * z["high"], "luck, %": 100 * (w[e] @ p[t[e]]) / w[e].sum()})
    return O, G


_G = {}


def start(d): _G.update(d)


def w_set(a): prep, l, r, lim, t, N, C = a; return one_set((prep, l, r, lim, t, N, C, _G[r]))


def main():
    assert X3.new_prep(), "run it with V3_PREP=new"; t0 = time.time(); say = lambda z: print(f"{time.time() - t0:4.0f} s  {z}", flush=True); od, _ = K.where("5_slow_types"); su, _ = K.where("setup"); old = out_dir(load_config(), "reports", "v3", "analyses", "setup"); A, T, M, first, off, U = X.load(); at = np.repeat(np.arange(len(U)), np.diff(off)); go = ~A.is_still.to_numpy(); TO = {l: pd.read_parquet(old / f"windows_{l}.parquet", columns=["data", "play", "first_frame", "is_LB", *[f"{r} {q:g} type" for r in K.SAVED for q in K.LIMITS]]) for l in K.LAYERS}; TO = {l: q[~q.is_LB].set_index(["data", "play", "first_frame"]).loc[pd.MultiIndex.from_frame(A[["data", "play", "first_frame"]])] for l, q in TO.items()}; MO = K.load_types(old); SC = {"new": X3.scaling(True), "old": X3.scaling(False)}
    Y = S1.load("noisy").set_index(["data", "id"]); g = Y.groupby(level=[0, 1], sort=False).indices; k, *xy = (Y[c].to_numpy() for c in ("k", "x_05", "y_05", "x_1", "y_1")); rows = [g[d, i] for d, i in zip(U.data, U.play)]; J = [(SC["new"], [(k[q], xy[2 * z][q], xy[2 * z + 1][q]) for q in rows[i:i + 200]]) for z in (0, 1) for i in range(0, len(rows), 200)]
    with Pool(9) as pool: N = pool.map(w_noisy, J, chunksize=1)
    h = len(N) // 2; NZ = {n: [np.concatenate([q[c] for o in b for q in o]) for c in range(3)] for n, b in zip(NOISE, (N[:h], N[h:]))}; say("noisy copies"); V = A[[COL[c] for c in X3.FINAL]].to_numpy(float); signed = V[:, X3.FINAL.index("20")] * np.where(A[X3.SIDE] == "left", -1, 1); S = X.Sums(U.player.to_numpy(), U.position.to_numpy(str), (U.data == "games").to_numpy()); G, pick = {}, {}
    for r in K.SAVED: e = go & ((A["shift"] == 0).to_numpy() if r == "fixed" else True); pick[r] = e; n = np.maximum(np.bincount(at[e], minlength=len(U)), 1); G[r] = {"S": S, "U": U, "at": at[e], "w": (S.weight() / n)[at[e]], "V": V[e], "signed": signed[e], **{q: (NZ[q][2][e], NZ[q][1][e, X3.FINAL.index("9")].astype(float)) for q in NOISE}}
    jobs = []
    for prep, MM, TT in (("new", M, T), ("old", MO, TO)):
        for l in K.LAYERS:
            ix = [X3.FINAL.index(c) for c in K.LAYERS[l]]; Z = {n: X3.prepared(q[1], SC[prep])[:, ix] for n, q in NZ.items()}
            for r in K.SAVED:
                e = pick[r]
                for q in K.LIMITS:
                    C = MM[l, r, q]; ns = {}
                    for n in NOISE: tn = np.zeros(e.sum(), np.int64); mv = ~NZ[n][0][e]; tn[mv] = K.give(Z[n][e][mv], C)[0] + 1; ns[n] = tn.astype(np.int16)
                    jobs.append((prep, l, r, q, TT[l][f"{r} {q:g} type"].to_numpy()[e].astype(np.int64), ns, C))
    say("types of the noisy copies")
    with Pool(5, start, (G,)) as pool: R = pool.map(w_set, jobs, chunksize=1)
    pd.DataFrame([z for o, _ in R for z in o]).to_csv(od / "types.csv", index=False); pd.DataFrame([z for _, o in R for z in o]).to_csv(od / "groups.csv", index=False); say("slow types"); O = []
    for prep, l, r, q, t, _, C in jobs:
        if prep == "old": continue
        a = TO[l][f"{r} {q:g} type"].to_numpy()[pick[r]].astype(int); w = G[r]["w"]; H = np.zeros((len(C) + 1, a.max() + 1)); np.add.at(H, (t, a), w); O += [{"layer": l, "reading": r, "limit": q, "new type": i, "old type": j, "of the new type, %": 100 * H[i, j] / H[i].sum(), "of the old type, %": 100 * H[i, j] / H[:, j].sum()} for i in range(1, len(C) + 1) for j in range(1, H.shape[1]) if H[i, j] > 0]
    pd.DataFrame(O).to_csv(od / "from_old_types.csv", index=False); say("saved")


def scores():
    assert X3.new_prep(); Q.scores(K.where("6_same_label_closer")[0], {MIX: X3.scaling(True)})


def line():
    """The groups of the speed tree near the 5% line at 0.75, for fixed, sliding and the other start frames."""
    W = K.windows(); Z = W[[COL[c] + X3.PREPARED for c in K.LAYERS["speed"]]].to_numpy(float); O = []
    for s in ("fixed", "fixed, 1 later", "fixed, 2 later", "fixed, 3 later", "sliding"):
        q = K.rows_of(s, W, {}) & np.isfinite(Z).all(1); L = F.Slicer(Z[q] * .5, K.weights(W[q]), K.seed_of(s)); G = L.grow(.75); O += [{"layer": "speed", "set": s, "types": len(G), "group": p, "kept": p in G, "share of windows, %": 100 * L.w[L.nodes[p][0]].sum(), "outside, %": 100 * L.outside(p, .75)[1]} for p in sorted(L.nodes) if any(g.startswith(p) for g in G)]
    pd.DataFrame(O).to_csv(K.where("1_same_types")[0] / "near_the_line_0.75.csv", index=False)


if __name__ == "__main__":
    scores() if "scores" in sys.argv else line() if "line" in sys.argv else main()
