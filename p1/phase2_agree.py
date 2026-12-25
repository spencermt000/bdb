"""Phase 2, D13: where path (at its corner), speed and angle cut together. Agreed = 2 of 3 layers (PHASE2.md, LOG.md 2026-12-24).

    .venv/bin/python -m p1.phase2_agree            -> out/reports/phase2/D13
    .venv/bin/python -m p1.phase2_agree sample     1 play in 40, only the time"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit

from . import together as G, together4 as T4
from .common import load_config, out_dir
from .together_run import allowed, tracking

SEED, SLIDES, SWAPS, DRAWS = 20261224, 50, 20, 1000
VERSIONS, WITHIN, LAYERS = ("corner", "saved"), (1, 2), ("path", "speed", "angle")
KINDS = ("two", "all", "moments", "path and speed", "path and angle", "speed and angle")
TWO, ALL = (3, 5, 6, 7), 7                                  # sums of 1 path, 2 speed, 4 angle


def corners(L):
    """Path cuts moved back to their corner. L: from path_layer. -> frames, yards."""
    e = L["e"]; b = np.array([G.corner(L["P"], i, j) for i, j in zip(e[:-2], e[1:-1])], int); return G.reach(L["yards"], b * L["h"]), b * L["h"]


@njit(cache=True)
def grouped(f, l, same):
    """Cuts (sorted by frame) -> per moment: average frame, layers as a sum of 1, 2 and 4. Same rule as together.moments."""
    out = np.zeros((len(f), 2)); n = np.zeros(len(f)); m, start = -1, -10 ** 9
    for i in range(len(f)):
        if f[i] - start > same: m += 1; start = f[i]
        out[m, 0] += f[i]; n[m] += 1; out[m, 1] = float(int(out[m, 1]) | (1 << l[i]))
    m += 1; out[:m, 0] /= n[:m]; return out[:m]


def moments(cuts, same):
    f = np.concatenate(cuts).astype(np.int64); l = np.repeat(np.arange(3), [len(c) for c in cuts]); o = np.argsort(f, kind="stable"); return grouped(f[o], l[o], same)


@njit(cache=True)
def count(f, l, same):
    o = np.argsort(f, kind="mergesort"); m = grouped(f[o], l[o], same); n = np.zeros(8)
    for v in m[:, 1]: n[int(v)] += 1
    return np.array([n[3] + n[5] + n[6] + n[7], n[7], len(m), n[3], n[5], n[6]])


@njit(cache=True)
def _slid(f, l, lo, hi, draws, same, seed):
    np.random.seed(seed); T = np.zeros(6); w = hi - lo + 1; q = w.min() / 4.
    for _ in range(draws):
        while True:                                         # three turns, every two at least a quarter apart
            u = np.random.random(3); d = np.abs(np.array([u[0] - u[1], u[1] - u[2], u[0] - u[2]])); d = np.minimum(d, 1 - d)
            if d.min() >= .25: break
        s = (u * w).astype(np.int64); g = lo[l] + (f - lo[l] + s[l]) % w[l]; T += count(g, l, same)
    return T / draws


def slid(cuts, hold, n, same, seed, draws=SLIDES):
    """Average (2 of 3, all 3, moments, and only path + speed, path + angle, speed + angle) with each layer turned around its own stretch."""
    if not sum(map(len, cuts)): return np.zeros(6)
    hi = max(n - 2, *(int(c.max()) for c in cuts if len(c))); lo = np.array([1 if len(c) and c.min() <= hold else min(hold + 1, hi) for c in cuts]); return _slid(np.concatenate(cuts).astype(np.int64), np.repeat(np.arange(3), [len(c) for c in cuts]), lo, hi, draws, same, seed)


def agreed(cuts, n, same, least=2):
    """Frames where at least `least` of the 3 layers cut."""
    m = moments(cuts, same) if sum(map(len, cuts)) else np.zeros((0, 2)); k = np.array([bin(int(v)).count("1") for v in m[:, 1]], int); f = np.floor(m[k >= least, 0] + .5).astype(int); return np.unique(np.clip(f, 1, max(n - 2, 1)))


def inside(a, b, first, last):
    """Which pieces belong to the move from frame a to b: at least half of their frames in it, or else the one at its middle."""
    ov = np.minimum(last, b) - np.maximum(first, a); ok = np.flatnonzero(ov * 2 >= np.maximum(last - first, 1)); 
    return ok if len(ok) else np.flatnonzero((first <= (a + b) / 2) & (last >= (a + b) / 2))[:1]


# ---------------------------------------------------------------- every play
def w_cuts(t):
    L = G.path_layer(t["k"], t["x"], t["y"], G.settled()[0]); s, _, e = G.speed_layer(t["k"], t["x"], t["y"]); _, h, kn, *_ = G.angle_layer(t["k"], t["x"], t["y"]); c = G.cuts_of(L["frame"], e, kn); return {"data": t["data"], "id": t["id"], "player": t["player"], "position": t["position"], "drill": t["drill"], "n": len(s), "hold": int(h), "saved": c[0], "corner": corners(L)[0].astype(np.int64), "speed": c[1], "angle": c[2]}


def w_play(a):
    p, others = a; O = []
    for v in VERSIONS:
        c = (p[v], p["speed"], p["angle"])
        for w in WITHIN:
            m = moments(c, w)[:, 1].astype(int) if sum(map(len, c)) else np.zeros(0, int); s = slid(c, p["hold"], p["n"], w, int(p["id"]) * 4 + w + 10 ** 7 * (v == "saved")); z = np.zeros(6)
            for q in others: d = [x[(x >= 1) & (x <= p["n"] - 2)] for x in (p[v], q[0], q[1])]; f = np.concatenate(d).astype(np.int64); z += count(f, np.repeat(np.arange(3), [len(x) for x in d]), w) if len(f) else 0
            z = z / max(len(others), 1) if others else np.full(6, np.nan); O.append({"version": v, "within": w, **{f"m{j}": int((m == j).sum()) for j in range(1, 8)}, "two": np.isin(m, TWO).sum(), "all": (m == ALL).sum(), "moments": len(m), **{f"slid_{k}": x for k, x in zip(KINDS, s)}, **{f"clock_{k}": x for k, x in zip(KINDS, z)}})
    return [{k: p[k] for k in ("data", "id", "player", "position", "n")} | o for o in O]


def partners(C, rng):
    """For every play SWAPS pairs of other plays (one gives speed, one gives angle): same position and side (combine: drill), nearly the same length, three different players."""
    out = [[] for _ in C]; D = pd.DataFrame({"g": [f"{c['data']}|{c['position']}|{c['drill']}" for c in C], "n": [c["n"] for c in C], "p": [c["player"] for c in C]})
    for _, q in D.groupby("g"):
        o = q.sort_values("n", kind="stable").index.to_numpy(); pl = D.p.to_numpy()[o]
        for j in range(len(o)):
            lo, hi = max(0, j - 40), min(len(o), j + 41); w = np.arange(lo, hi); w = w[pl[w] != pl[j]]
            if len(np.unique(pl[w])) < 5: continue
            for _ in range(SWAPS):
                a = rng.choice(w); b = rng.choice(w[pl[w] != pl[a]]); out[o[j]].append((C[o[a]]["speed"], C[o[b]]["angle"]))
    return out


def moves(C, P):
    """One row per move, for both versions and both widths."""
    by = {k: q for k, q in P.groupby(["data", "id"], sort=False)}; O = []
    for c in C:
        q = by[(c["data"], c["id"])]; L = {l: (z.first_frame.to_numpy(), z.last_frame.to_numpy(), z.type.to_numpy()) for l, z in q.groupby("layer")}
        for v in VERSIONS:
            for w in WITHIN:
                b = agreed((c[v], c["speed"], c["angle"]), c["n"], w); e = np.r_[0, b, c["n"] - 1]
                for i in range(len(e) - 1):
                    r = {"data": c["data"], "id": c["id"], "player": c["player"], "position": c["position"], "version": v, "within": w, "move": i + 1, "of": len(e) - 1, "first_frame": e[i], "last_frame": e[i + 1], "frames": e[i + 1] - e[i], "ends_with_play": i == len(e) - 2}
                    for l in (*LAYERS, "layer4"): k = inside(e[i], e[i + 1], *L[l][:2]) if l in L else np.zeros(0, int); r |= {f"{l}_pieces": len(k), f"{l}_types": " ".join(map(str, L[l][2][k])) if len(k) else ""}
                    O.append(r)
    return pd.DataFrame(O)


def averages(T, cols, D0=DRAWS):
    """Players equal inside positions, positions equal. T: one row per play. -> per column: value, low, high; for "all" and every position."""
    u, i = np.unique(T.player, return_inverse=True); pos = T.groupby("player").position.first().reindex(u).to_numpy(str); A = T4.per_player(T[cols].to_numpy(float), i, len(u)); D = T4.redraws(pos, D0, SEED); out = {"all": T4.over_positions(A, pos, D)}
    for p in np.unique(pos): out[p] = T4.over_positions(np.where((pos == p)[:, None], A, np.nan)[pos == p], pos[pos == p], D[:, pos == p])
    return out


def tables(T, od):
    T = T.assign(**{f"{a}{b} per 10 s": 100 * T[f"{a}{b}"] / T.n for a in ("", "slid_", "clock_") for b in ("two", "all")}); O = []
    for (s, v, w), q in T.groupby(["data", "version", "within"]):
        for b, name in (("two", "2 of 3 layers"), ("all", "all 3 layers")):
            c = [f"{b}", f"slid_{b}", f"clock_{b}", f"{b} per 10 s", f"slid_{b} per 10 s", f"clock_{b} per 10 s"]; q2 = q.assign(d1=q[b] - q[f"slid_{b}"], d2=q[b] - q[f"clock_{b}"], none=100. * (q[b] == 0)); R = averages(q2, [*c, "d1", "d2", "none"])
            for p, z in R.items():
                k = q if p == "all" else q[q.position == p]; lo, hi = np.nanquantile(z[1:], (.025, .975), 0); O.append({"data": s, "path cut": v, "within, frames": w, "agree": name, "position": p, "plays": len(k), "players": k.player.nunique(), "per play": z[0, 0], "low": lo[0], "high": hi[0], "slid": z[0, 1], "same clock": z[0, 2], "minus slid": z[0, 6], "minus slid, low": lo[6], "minus slid, high": hi[6], "minus same clock": z[0, 7], "minus same clock, low": lo[7], "minus same clock, high": hi[7], "per 10 s": z[0, 3], "per 10 s, low": lo[3], "per 10 s, high": hi[3], "slid per 10 s": z[0, 4], "same clock per 10 s": z[0, 5], "plays with none, %": z[0, 8], "share of moments, %": 100 * k[b].sum() / max(k.moments.sum(), 1), "slid share, %": 100 * k[f"slid_{b}"].sum() / max(k.slid_moments.sum(), 1), "same clock share, %": 100 * k[f"clock_{b}"].sum() / max(k.clock_moments.sum(), 1)})
    pd.DataFrame(O).to_csv(od / "boundaries.csv", index=False); X = []
    for (s, v, w), q in T.groupby(["data", "version", "within"]):
        for j, name in ((3, "path and speed"), (5, "path and angle"), (6, "speed and angle")):
            q2 = pd.DataFrame({"player": q.player, "position": q.position, "a": q[f"m{j}"] + q.m7, **{h: q[f"{h}_{name}"] + q[f"{h}_all"] for h in ("slid", "clock")}}); q2["d"], q2["e"] = q2.a - q2.clock, q2.a - q2.slid
            for p, z in averages(q2, ["a", "slid", "clock", "d", "e"]).items(): lo, hi = np.nanquantile(z[1:], (.025, .975), 0); X.append({"data": s, "path cut": v, "within, frames": w, "layers": name, "position": p, "per play": z[0, 0], "slid": z[0, 1], "same clock": z[0, 2], "minus same clock": z[0, 3], "minus same clock, low": lo[3], "minus same clock, high": hi[3], "minus slid": z[0, 4], "minus slid, low": lo[4], "minus slid, high": hi[4]})
    pd.DataFrame(X).to_csv(od / "pairs_of_layers.csv", index=False); k = {1: "path", 2: "speed", 4: "angle", 3: "path and speed", 5: "path and angle", 6: "speed and angle", 7: "all 3"}
    pd.DataFrame([{"data": s, "path cut": v, "within, frames": w, "position": p, **{k[j]: 100 * z[f"m{j}"].sum() / z.moments.sum() for j in (1, 2, 4, 3, 5, 6, 7)}, "moments": z.moments.sum()} for (s, v, w), q in T.groupby(["data", "version", "within"]) for p, z in [("all", q), *q.groupby("position")]]).to_csv(od / "who_agrees.csv", index=False)


def move_tables(M, od):
    O = []
    for (s, v, w), q in M.groupby(["data", "version", "within"]):
        for p, z in [("all", q), *q.groupby("position")]:
            f = z[~z.ends_with_play]; n = z.groupby("id").size(); O.append({"data": s, "path cut": v, "within, frames": w, "position": p, "plays": len(n), "moves per play": n.mean(), "plays with 1 move, %": 100 * (n == 1).mean(), "finished moves": len(f), "middle length, s": f.frames.median() / 10, "10%, s": f.frames.quantile(.1) / 10, "90%, s": f.frames.quantile(.9) / 10, **{f"{l} pieces": f[f"{l}_pieces"].mean() for l in (*LAYERS, "layer4")}, "last moves, middle length, s": z[z.ends_with_play].frames.median() / 10})
    pd.DataFrame(O).to_csv(od / "moves_summary.csv", index=False)


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); small = "sample" in sys.argv; od = out_dir(cfg, "reports", "phase2", "D13"); u, r = allowed(cfg); u, r = u[u.pos_group != "LB"], r[r.pos_group != "LB"]
    if small: u, r = u[::40], r[::40]
    tr = tracking(cfg, u, r); say(f"{len(u):,} plays, {len(r):,} reps loaded")
    with Pool(9) as pool:
        C = pool.map(w_cuts, tr, chunksize=40); say("cuts"); S = partners(C, np.random.default_rng(SEED)); say("partners"); T = pd.DataFrame([o for q in pool.imap(w_play, zip(C, S), chunksize=40) for o in q]); say("moments")
    P = pd.read_parquet(od.parent / "pieces.parquet", columns=["data", "id", "layer", "piece", "first_frame", "last_frame", "type"]).sort_values(["data", "id", "layer", "piece"]); 
    if small: P = P[pd.MultiIndex.from_frame(P[["data", "id"]].astype({"data": str})).isin({(c["data"], c["id"]) for c in C})]
    w = P[P.piece > 1].groupby(["data", "id", "layer"]).first_frame.apply(np.array); bad = sum(not np.array_equal(np.sort(c[a]), np.sort(w.get((c["data"], c["id"], l), np.zeros(0, int)))) for c in C for a, l in (("saved", "path"), ("speed", "speed"), ("angle", "angle"))); assert bad == 0, f"{bad} plays with other cuts than the saved ones"; say("every cut is the saved one")
    M = moves(C, P); say("moves")
    if small: tables(T, out_dir(cfg, "reports", "phase2", "D13", "sample")); say("sample done, nothing kept"); return
    pd.DataFrame([{**c, **{k: c[k].tolist() for k in ("saved", "corner", "speed", "angle")}} for c in C]).to_parquet(od / "cuts.parquet", index=False); T.to_parquet(od / "per_play.parquet", index=False); M.to_parquet(od / "moves.parquet", index=False); tables(T, od); move_tables(M, od); say("saved")


if __name__ == "__main__":
    main()
