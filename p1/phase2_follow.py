"""Phase 2, D11: which type follows which inside one layer, against shuffled order (PHASE2.md, LOG.md 2026-12-24).

    .venv/bin/python -m p1.phase2_follow     -> out/reports/phase2/D11"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit

from . import together4 as T4
from .common import load_config, out_dir
from .phase2_inside import LAYERS, POSITIONS, SIDES, SIZE

SEED, SHUFFLES, LEAST, DRAWS = 20261224, 200, 10, 1000
MOMENTS = ("1st second", "2nd second", "later")
VERSIONS = {"path": ("finished", "with last pieces", "first piece stays"), **{l: ("finished", "first piece stays") for l in LAYERS[1:]}}


def gaps(cfg):
    """Gap between every two types, types from 1 (row and column 0: layer 4's still)."""
    r = cfg["paths"]["out"] / "reports"; o = {"path": np.pad(pd.read_csv(r / "path/step5/gaps_between_types_best_turn.csv", index_col=0).to_numpy(float), (1, 0)), "layer4": pd.read_csv(r / "layers/fixed4_v1_final/gaps_between_types.csv", index_col=0).to_numpy(float)}
    for l, f, c in (("speed", "speed/types_shared/gaps_between_types_plain.csv", "gap_together"), ("angle", "angle/v1_final/gaps_between_types.csv", "squares_apart")): q = pd.read_csv(r / f); g = np.zeros((SIZE[l], SIZE[l])); g[q.type_a, q.type_b] = q[c]; o[l] = np.maximum(g, g.T)
    return o


@njit(cache=True)
def shuffled(start, group, fixed, seed):
    """One new order: pieces trade places inside their play and group (group: 0 or 1; fixed: the first piece stays)."""
    np.random.seed(seed); o = np.arange(start[-1])
    for p in range(len(start) - 1):
        a, b = start[p] + fixed, start[p + 1]
        for g in (0, 1):
            w = [i for i in range(a, b) if group[i] == g]
            for i in range(len(w) - 1, 0, -1): j = np.random.randint(i + 1); o[w[i]], o[w[j]] = o[w[j]], o[w[i]]
    return o


@njit(cache=True)
def borders(start, frames, first):
    """The frame at which each piece ends, with the pieces in this order. first: where the play's first piece begins."""
    out = np.zeros(len(frames), np.int64)
    for p in range(len(start) - 1):
        t = first[p]
        for i in range(start[p], start[p + 1]): t += frames[i]; out[i] = t
    return out


def pairs(t, start):
    """Rows of the first piece of every neighboring pair."""
    k = np.ones(len(t), bool); k[start[1:] - 1] = False; return np.flatnonzero(k)


def moment(f):
    return (f >= 10).astype(int) + (f >= 20)


def job(a):
    """One layer, side, position and version."""
    key, t, start, group, frames, first, who, G, K = a; fixed = int(key[3] == "first piece stays"); i = pairs(t, start); n = who.max() + 1; w = who[i]; seed = SEED + 1000 * (sum(map(ord, "".join(key[:4]))) % 997)
    m0 = moment(borders(start, frames, first)[i]); c0 = t[i] * K + t[i + 1]; levels = ("all", *MOMENTS); real = np.stack([np.bincount(c0 if v == 0 else c0[m0 == v - 1], minlength=K * K) for v in range(4)]); shuf = np.zeros((SHUFFLES, 4, K * K), np.int32); exp = np.zeros((n, K * K), np.float32); gs = np.zeros((SHUFFLES, n)); per = np.bincount(w, minlength=n); cell = w * K * K
    for d in range(SHUFFLES):
        o = shuffled(start, group, fixed, seed + d); u = t[o]; c = u[i] * K + u[i + 1]; m = moment(borders(start, frames[o], first)[i]); shuf[d, 0] = np.bincount(c, minlength=K * K); np.add.at(exp.ravel(), cell + c, 1. / SHUFFLES); gs[d] = np.bincount(w, G[u[i], u[i + 1]], n)
        for v in range(3): shuf[d, v + 1] = np.bincount(c[m == v], minlength=K * K)
    uq, cu = np.unique(cell + c0, return_counts=True); people = np.bincount(uq % (K * K), minlength=K * K); mine = np.zeros((n, K * K), np.float32); mine.ravel()[uq] = cu; D = np.r_[np.ones((1, n)), np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), DRAWS)].astype(np.float32); O, S = [], []
    for v, name in enumerate(levels):
        ppl = people if v == 0 else np.bincount(np.unique((cell + c0)[m0 == v - 1]) % (K * K), minlength=K * K); hi, lo = np.quantile(shuf[:, v], (.975, .025), 0); e = shuf[:, v].mean(0); ok = ppl >= LEAST; more, less = ok & (real[v] > hi), ok & (real[v] < lo); luck = []
        for d in range(0, 40):                              # a shuffle in the place of the real order
            r = shuf[d, v]; luck.append(((r > hi) & (r >= LEAST)).sum())
        base = {"data": key[0], "layer": key[1], "position": key[2], "order": key[3], "moment": name}; S.append({**base, "plays": len(start) - 1, "pairs in all": int(real[v].sum()), "kinds with 10 players": int(ok.sum()), "more often than shuffled": int(more.sum()), "less often": int(less.sum()), "would pass by luck": float(np.mean(luck)), "share of pairs in them, %": 100 * real[v][more].sum() / max(real[v].sum(), 1), "the same share, shuffled, %": 100 * e[more].sum() / max(e.sum(), 1)}); q = np.flatnonzero(more | less)
        if not len(q): continue
        if v == 0: ra = (D @ mine[:, q]) / np.maximum(D @ exp[:, q], 1e-9); rl, rh = np.quantile(ra[1:], (.025, .975), 0)
        for j, c in enumerate(q): O.append({**base, "from": c // K, "to": c % K, "more or less": "more" if more[c] else "less", "times": int(real[v][c]), "players": int(ppl[c]), "shuffled": e[c], "ratio": real[v][c] / max(e[c], 1e-9), "low": rl[j] if v == 0 else np.nan, "high": rh[j] if v == 0 else np.nan})
    g0 = np.bincount(w, G[t[i], t[i + 1]], n); ok = per > 0; x = np.stack([g0[ok] / per[ok], gs.mean(0)[ok] / per[ok]], 1); return O, S, (key, x, float((gs.sum(1) < g0.sum()).mean()))


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "phase2", "D11"); P = pd.read_parquet(od.parent / "pieces.parquet", columns=["data", "id", "player", "position", "layer", "piece", "first_frame", "last_frame", "type", "cut_off", "speed_start_speed", "speed_end_speed"]); P = P[P.position != "LB"].sort_values(["data", "id", "layer", "piece"], kind="stable"); G = gaps(cfg); J = []
    for s in SIDES:
        for l in LAYERS:
            for p in POSITIONS:
                q = P[(P.data == s) & (P.layer == l) & (P.position == p)]
                for v in VERSIONS[l]:
                    z = q if v == "with last pieces" else q[~q.cut_off]; n = z.groupby("id").id.transform("size"); z = z[n >= 2]; ids = z.id.to_numpy(); start = np.r_[np.flatnonzero(np.r_[True, np.diff(ids) != 0]), len(ids)]; k = z.piece.to_numpy(); same = np.diff(ids) == 0; assert (np.diff(k)[same] == 1).all(), "a piece is missing in between"
                    J.append(((s, l, p, v), z.type.to_numpy(np.int64), start, (z.speed_end_speed > z.speed_start_speed).to_numpy(np.int64) if l == "speed" else np.zeros(len(z), np.int64), (z.last_frame - z.first_frame).to_numpy(np.int64), z.first_frame.to_numpy(np.int64)[start[:-1]], np.unique(z.player, return_inverse=True)[1], G[l], SIZE[l]))
    say(f"{len(J)} jobs")
    with Pool(6) as pool: R = pool.map(job, J, chunksize=1)
    say("shuffled"); pd.DataFrame([o for r in R for o in r[0]]).to_csv(od / "pairs.csv", index=False); pd.DataFrame([o for r in R for o in r[1]]).to_csv(od / "summary.csv", index=False); X = {r[2][0]: r[2][1:] for r in R}; O = []
    for s in SIDES:
        for l in LAYERS:
            for v in VERSIONS[l]:
                A = [X[s, l, p, v][0] for p in POSITIONS]; pos = np.repeat(POSITIONS, [len(a) for a in A]); A = np.concatenate(A); A = np.c_[A, A[:, 0] - A[:, 1]]; D = T4.redraws(pos, DRAWS, SEED)
                for p in ("all", *POSITIONS):
                    m = np.ones(len(pos), bool) if p == "all" else pos == p; z = T4.over_positions(A[m], pos[m], D[:, m]); lo, hi = np.quantile(z[1:], (.025, .975), 0); O.append({"data": s, "layer": l, "order": v, "position": p, "gap to the next piece": z[0, 0], "shuffled": z[0, 1], "minus shuffled": z[0, 2], "low": lo[2], "high": hi[2], "players": int(m.sum())})
    pd.DataFrame(O).to_csv(od / "gaps.csv", index=False); say("saved")


if __name__ == "__main__":
    main()
