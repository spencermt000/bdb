"""Phase 2, T2: types of combinations. A combination = the four layers' types at one frame (PHASE2.md, LOG.md 2026-12-23).

    .venv/bin/python -m p1.phase2_combinations     -> out/reports/phase2/T2/"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from . import cutnoise, framemap as M, layer4v1 as V4, phase2_frequency as Q, speedshared as H, together4 as T4
from .common import load_config, out_dir
from .splits import load_splits
from .together_run import SPEED_NOISE, allowed, tracking

SIZES = np.array([181, 156, 49, 19]); HELD = 48             # numbers from 0: path, speed, angle (48 = held), layer 4 (0 = still)
MADE, HEIGHTS, NOISE = ("games", "combine", "both"), ("as many", "half as many", "twice as many"), (.5, 1.)


# ---------------------------------------------------------------- how far apart
def tables(cfg, held):
    """held: frames per angle type, for the gap between held and the others. -> close (4 yes / no tables), gap (4 tables, 1 = the layer's limit)."""
    r = cfg["paths"]["out"] / "reports"; p, _, a = M.saved_distances(); q = pd.read_csv(r / "speed/types_shared/gaps_between_types_plain.csv"); s = np.zeros((156, 156)); v = np.maximum(q.speed_gap_pct / 12.5, q.acceleration_gap / 1.25); s[q.type_a - 1, q.type_b - 1] = v; s[q.type_b - 1, q.type_a - 1] = v; l = pd.read_csv(r / "layers/fixed4_v1_final/gaps_between_types.csv", index_col=0).to_numpy(float); a = M.with_held(a, held)
    g = [p / 4, s, a, l / .75]; c = [x <= 1 + 1e-9 for x in g]; c[2][HELD] = c[2][:, HELD] = False; c[3][0] = c[3][:, 0] = False; c[2][HELD, HELD] = c[3][0, 0] = True; return c, [x.astype(np.float32) for x in g]


def code(X): return ((X[:, 0] * SIZES[1] + X[:, 1]) * SIZES[2] + X[:, 2]) * SIZES[3] + X[:, 3]


def back(c): return np.stack([c // (156 * 49 * 19), c // (49 * 19) % 156, c // 19 % 49, c % 19], 1)


# ---------------------------------------------------------------- version 1
@njit(cache=True)
def merge(X, a, b, c, d):
    """X: combinations, the most common first. Each joins the first type it is close to in all four layers, or starts one. -> type of each, row of each type's first combination."""
    first = np.empty(len(X), np.int64); lab = np.empty(len(X), np.int64); T = 0
    for i in range(len(X)):
        p, s, g, l = X[i]; lab[i] = -1
        for t in range(T):
            f = first[t]
            if a[p, X[f, 0]] and b[s, X[f, 1]] and c[g, X[f, 2]] and d[l, X[f, 3]]: lab[i] = t; break
        if lab[i] < 0: first[T] = i; lab[i] = T; T += 1
    return lab, first[:T].copy()


@njit(cache=True, parallel=True)
def place(X, F, a, b, c, d, A, B, C, D):
    """X against the first combinations F of version 1's types. -> type, fits, how many types it is close to, smallest and second smallest gap."""
    n = len(X); lab, m = np.empty(n, np.int64), np.zeros(n, np.int64); g1, g2 = np.empty(n), np.empty(n)
    for i in prange(n):
        p, s, g, l = X[i]; x = y = np.inf; at = near = -1; k = 0
        for t in range(len(F)):
            u, v, w, z = F[t]; e = A[p, u] + B[s, v] + C[g, w] + D[l, z]
            if e < x: y = x; x = e; near = t
            elif e < y: y = e
            if a[p, u] and b[s, v] and c[g, w] and d[l, z]:
                k += 1
                if at < 0: at = t
        lab[i] = at if at >= 0 else near; m[i] = k; g1[i] = x; g2[i] = y
    return lab, m > 0, m, g1, g2


# ---------------------------------------------------------------- version 2
@njit(cache=True, parallel=True)
def all_gaps(X, A, B, C, D):
    n = len(X); G = np.zeros((n, n), np.float64)
    for i in prange(n):
        for j in range(n): G[i, j] = A[X[i, 0], X[j, 0]] + B[X[i, 1], X[j, 1]] + C[X[i, 2], X[j, 2]] + D[X[i, 3], X[j, 3]]
    return G


@njit(cache=True, parallel=True)
def nearest_group(X, Y, lab, T, A, B, C, D):
    """Smallest and second smallest average gap from X to the members Y of each of T types. -> type, gap, second gap."""
    n = len(X); size = np.bincount(lab, minlength=T).astype(np.float64); at = np.empty(n, np.int64); g1, g2 = np.empty(n), np.empty(n)
    for i in prange(n):
        s = np.zeros(T)
        for j in range(len(Y)): s[lab[j]] += A[X[i, 0], Y[j, 0]] + B[X[i, 1], Y[j, 1]] + C[X[i, 2], Y[j, 2]] + D[X[i, 3], Y[j, 3]]
        x = y = np.inf; q = 0
        for t in range(T):
            e = s[t] / size[t]
            if e < x: y = x; x = e; q = t
            elif e < y: y = e
        at[i] = q; g1[i] = x; g2[i] = y
    return at, g1, g2


def half_of(c, n):
    """The most common combinations that hold half of the frames."""
    o = np.lexsort((c, -n)); k = int((np.cumsum(n[o]) < n.sum() / 2).sum()) + 1; return c[o[:k]]


class Made:
    """Types of one set of frames. codes: combination of each frame, w: weight, side: games or combine per frame."""

    def __init__(self, codes, w, side, tab, second=True, number=None):
        self.c, self.g = tab; u, i = np.unique(codes, return_inverse=True); W = np.bincount(i, w, len(u)); o = np.lexsort((u, -W)); X = back(u[o]); lab, f = merge(X, *self.c); self.first = X[f]; self.seen = len(u); self.base = None
        if second:
            b = np.unique(np.concatenate([half_of(*np.unique(codes[side == s], return_counts=True)) for s in np.unique(side)])); at = np.searchsorted(u, b); b = b[np.lexsort((b, -W[at]))]; self.base = back(b); self.k = len(merge(self.base, *self.c)[1]) if number is None else number; Z = linkage(squareform(all_gaps(self.base, *self.g), checks=False), "average"); self.v2 = {}
            for h, k in zip(HEIGHTS, (self.k, max(self.k // 2, 2), self.k * 2)):
                k = min(k, len(self.base)); l = fcluster(Z, k, "maxclust") - 1; T = int(l.max()) + 1; self.v2[h] = (l.astype(np.int64), T, float(Z[len(Z) - T, 2]) if T > 1 else np.inf)

    def give(self, u, name):
        """Combinations -> type, fits, smallest gap, second smallest gap, close to how many types (version 1 only)."""
        X = back(u)
        if name == "version 1": l, ok, m, a, b = place(X, self.first, *self.c, *self.g); return l, ok, a, b, m
        lab, T, h = self.v2[name]; l, a, b = nearest_group(X, self.base, lab, T, *self.g); return l, a <= h + 1e-6, a, b, np.zeros(len(X), int)

    def types(self, name): return len(self.first) if name == "version 1" else self.v2[name][1]


SETS = ("version 1", *HEIGHTS)


def sizes(l, w):
    """How big the types are: used, for 50 and 90% of frames, share of the largest and of the 10 largest."""
    s = np.sort(np.bincount(l, w))[::-1]; s = s[s > 0] / s.sum(); c = np.cumsum(s); return {"types used": len(s), "types for 50% of frames": int((c < .5 - 1e-12).sum()) + 1, "types for 90%": int((c < .9 - 1e-12).sum()) + 1, "largest, %": 100 * s[0], "10 largest, %": 100 * c[min(9, len(c) - 1)]}


# ---------------------------------------------------------------- noise
def w_noise(a):
    """The four types of every frame of a play after noise, as combinations (-1 = no layer 4 piece)."""
    t, nm = a; out = []
    for j, m in enumerate(NOISE):
        x, y = cutnoise.add_tracking_noise(t["x"], t["y"], nm, m, np.random.default_rng([SPEED_NOISE, t["id"]])); T = M.values(t["k"], x, y, t["left"], t["defense"])[0].astype(int); q = V4.cut_and_type(t["k"], x, y, t["left"], t["defense"]).type.to_numpy(int); n = 4 * len(q); T = T[:n]; out.append(code(np.c_[T - 1, np.repeat(q, 4)]) if n else np.zeros(0, int))
    return t["data"], t["id"], out


# ---------------------------------------------------------------- does it know more
def w_more(a):
    """One target, one way of saying what he is doing. -> scores per player for the best C."""
    side, target, name = a; m, y, cols = K[side, target, name]; q = K[side]; pl, po, fold = q["player"][m], q["position"][m], q["fold"][m]; w = Q.weigh(po); lv, y = np.unique(y, return_inverse=True); X = Q.one_hot(cols); up, p1 = np.unique(pl, return_inverse=True); pos = po[np.unique(p1, return_index=True)[1]]; D = T4.redraws(pos, Q.DRAWS, Q.SEED); r = np.arange(len(y)); f0 = fold == 0; best = min((.1, 1.), key=lambda C: -np.log(Q.logistic(X, y, w, fold, len(lv), C, (0,))[0][f0, y[f0]]).mean()); p, b = Q.logistic(X, y, w, fold, len(lv), best); Z = np.c_[-np.log(p[r, y]), -np.log(b[r, y]), p.argmax(1) == y, b.argmax(1) == y]; return (side, target, name), T4.over_positions(T4.per_player(Z, p1, len(up)), pos, D), {"frames": len(y), "players": len(up), "answers": len(lv), "C": best}


def _init(k):
    global K
    K = k


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:4.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "phase2", "T2"); Z = pd.read_parquet(out_dir(cfg, "reports", "phase2") / "frames.parquet", columns=["data", "id", "player", "position", "frame", "held", "layer4_has_piece", "any_cut_off", "phase", *[f"{l}_type" for l in Q.LAYERS]]); Z = Z[(Z.position != "LB") & Z.layer4_has_piece].reset_index(drop=True); Z["data"] = Z.data.astype(str); Z["position"] = Z.position.astype(str); sp = load_splits(cfg).set_index("nfl_id").split; fold = Z.player.map(sp).str[-1].astype(int).to_numpy()
    side, po, pl = Z.data.to_numpy(str), Z.position.to_numpy(str), Z.player.to_numpy(); X = np.c_[Z.path_type - 1, Z.speed_type - 1, np.where(Z.held, HELD, Z.angle_type - 1), Z.layer4_type].astype(np.int64); C = code(X); cut = Z.any_cut_off.to_numpy(); tab = tables(cfg, np.bincount(X[X[:, 2] < HELD, 2], minlength=48)); rows = {s: side == s if s != "both" else np.ones(len(Z), bool) for s in MADE}; W = {s: H.weights(po[m], (side[m] == "combine").astype(int)) for s, m in rows.items()}; say(f"{len(Z):,} frames")
    for s, a, b in (("games", 90281, 3707), ("combine", 35524, 854)): c, n = np.unique(C[rows[s]], return_counts=True); assert len(c) == a and len(half_of(c, n)) == b, "not the known combinations"
    A = {s: Made(C[m], W[s], side[m], tab) for s, m in rows.items()}; O, keep = [], {}; say("types made")
    for s, m in rows.items():
        u, i, n = np.unique(C[m], return_inverse=True, return_counts=True)
        for v in SETS:
            l, ok, a, b, k = A[s].give(u, v); keep[s, v] = u, l; w = W[s]; row = {"made on": s, "types": v, "different combinations": len(u), "number of types": A[s].types(v), **sizes(l[i], w), "fits, %": 100 * w @ ok[i] / w.sum(), "almost as close to a second type, %": 100 * w @ (b <= 1.25 * a + 1e-9)[i] / w.sum()}
            if v == "version 1": row["close to 2 or more types, %"] = 100 * w @ (k > 1)[i] / w.sum()
            else: row["cut height"] = A[s].v2[v][2]; row["base combinations"] = len(A[s].base)
            O.append(row)
    say("typed"); F = Z[["data", "id", "frame"]].copy()
    for (s, v), (u, l) in keep.items(): x = np.full(len(Z), -1); x[rows[s]] = l[np.searchsorted(u, C[rows[s]])] + 1; F[f"{s}: {v}"] = x
    F.to_parquet(od / "frame_types.parquet", index=False, compression="zstd"); R = pd.DataFrame(O)
    # without cut-off frames, and slid layers
    E = []
    for s, m in rows.items():
        q = m & ~cut; z = Made(C[q], H.weights(po[q], (side[q] == "combine").astype(int)), side[q], tab, False); u, i = np.unique(C[q], return_inverse=True); E.append({"made on": s, "frames": "without cut-off frames", "used": int(q.sum()), "different combinations": z.seen, "version 1 types": len(z.first), **sizes(z.give(u, "version 1")[0][i], H.weights(po[q], (side[q] == "combine").astype(int)))})
    v = ~Z.held.to_numpy(); Y, sv, pv = X[v], side[v], po[v]; n = Z[v].groupby(["data", "id"], sort=False).size().to_numpy(); st = np.r_[0, np.cumsum(n)[:-1]]
    for s in MADE:
        m = sv == s if s != "both" else np.ones(len(Y), bool); w = H.weights(pv[m], (sv[m] == "combine").astype(int))
        for r in range(4):
            if r: h = Q.slides(n, np.random.default_rng([Q.SEED, 9, r])); c = code(np.stack([Y[Q.slid_rows(st, n, h[:, j]), j] for j in range(4)], 1))[m]
            else: c = code(Y)[m]
            z = Made(c, w, sv[m], tab, False); u, i = np.unique(c, return_inverse=True); E.append({"made on": s, "frames": f"slid {r}" if r else "real, after the hold", "used": int(m.sum()), "different combinations": z.seen, "version 1 types": len(z.first), **sizes(z.give(u, "version 1")[0][i], w)})
    pd.DataFrame(E).to_csv(od / "slid_and_cut_off.csv", index=False); say("slid layers")
    # halves of the players
    I = Z[["player", "position"]].assign(nfl=Z.player, g=Z.position, side=(side == "combine").astype(int)).drop_duplicates(["player", "side"]); L = []
    for r, half in enumerate(H.halves(I)):
        a = np.isin(pl, half)
        for s, m in rows.items():
            T = [Made(C[q], H.weights(po[q], (side[q] == "combine").astype(int)), side[q], tab) for q in (m & a, m & ~a)]; u, i = np.unique(C[m], return_inverse=True); own = a[m]
            for v in SETS:
                g = [t.give(u, v) for t in T]; w = W[s]; other = np.where(own, g[1][1][i], g[0][1][i]); L.append({"made on": s, "types": v, "halving": r + 1, "agreement": adjusted_rand_score(g[0][0][i], g[1][0][i]), "fits, other half, %": 100 * w @ other / w.sum(), "types, first half": T[0].types(v), "types, second half": T[1].types(v)})
        say(f"halving {r + 1}")
    L = pd.DataFrame(L); L.to_csv(od / "halves.csv", index=False); R = R.merge(L.groupby(["made on", "types"])[["agreement", "fits, other half, %"]].mean().reset_index(), on=["made on", "types"])
    # noise
    nm = cutnoise.noise_model(cfg); tr = [t for t in tracking(cfg, *allowed(cfg)) if t["position"] != "LB"]
    with Pool(9) as pool: N = pool.map(w_noise, [(t, nm) for t in tr], chunksize=50)
    say("noise"); at = {k: v for k, v in zip(zip(*Z.drop_duplicates(["data", "id"])[["data", "id"]].T.to_numpy()), np.split(np.arange(len(Z)), np.flatnonzero((Z.id.to_numpy()[1:] != Z.id.to_numpy()[:-1]) | (side[1:] != side[:-1])) + 1))}; J = [np.full(len(Z), -1) for _ in NOISE]
    for d, i, o in N:
        for j in (0, 1):
            if (d, i) in at: r = at[d, i]; assert len(r) == len(o[j]); J[j][r] = o[j]
    S = []
    for s, m in rows.items():
        w = W[s] / W[s].sum()
        for j, lev in enumerate(NOISE):
            a, b = C[m], J[j][m]; S.append({"made on": s, "types": "the combination itself", "noise": lev, "same, %": 100 * w @ (a == b), "same by luck, %": 100 * float((np.bincount(np.unique(a, return_inverse=True)[1], w) ** 2).sum())}); xa, xb = back(a), back(b); near = lambda i, j: np.logical_and.reduce([tab[0][q][xa[i, q], xb[j, q]] for q in range(4)]); g = np.random.default_rng(1); every = np.arange(len(a)); S[-1] |= {"close in all four layers, %": 100 * w @ near(every, every), "close by luck, %": 100 * near(g.choice(len(a), 400000, p=w), g.choice(len(a), 400000, p=w)).mean()}
            for v in SETS:
                u, l = keep[s, v]; x = l[np.searchsorted(u, a)]; ub, ib = np.unique(b, return_inverse=True); y = A[s].give(ub, v)[0][ib]; p, q = np.bincount(x, w, A[s].types(v)), np.bincount(y, w, A[s].types(v)); S.append({"made on": s, "types": v, "noise": lev, "same, %": 100 * w @ (x == y), "same by luck, %": 100 * p @ q})
    S = pd.DataFrame(S); S.to_csv(od / "noise.csv", index=False); R.to_csv(od / "types.csv", index=False)
    # what the types know
    G = {}; rng = np.random.default_rng([Q.SEED, 10]); P = pd.read_parquet(out_dir(cfg, "reports", "phase2") / "pieces.parquet", columns=["data", "id", "route_ran", "drill_merged"]).drop_duplicates(["data", "id"]); z = Z[["data", "id"]].merge(P, on=["data", "id"], how="left"); route = z.route_ran.astype("string").fillna("").to_numpy(str); drill = z.drill_merged.astype("string").fillna("").to_numpy(str); sec = Z.frame.to_numpy() / 10; mo = np.where(sec < 1, "1", np.where(sec < 2, "2", "3")); jobs = []
    for s in ("games", "combine"):
        key = rng.random(len(Z)); r = pd.DataFrame({"i": np.flatnonzero(rows[s])}).assign(p=lambda q: Z.id.to_numpy()[q.i], k=lambda q: key[q.i]); r = np.sort(r.sort_values("k").groupby("p").head(3).i.to_numpy()); G[s] = {"player": pl[r], "position": po[r], "fold": fold[r]}; tg = {"position": (np.ones(len(r), bool), po[r]), "moment": (np.ones(len(r), bool), mo[r])}
        if s == "games":
            b = rows[s] & np.isin(po, ("WR", "TE")) & (Z.phase == "before throw").to_numpy(); x = pd.DataFrame({"i": np.flatnonzero(b)}).assign(p=lambda q: Z.id.to_numpy()[q.i], k=lambda q: key[q.i]); x = np.sort(x.sort_values("k").groupby("p").head(3).i.to_numpy()); G["route"] = {"player": pl[x], "position": po[x], "fold": fold[x]}; e = route[x]; cnt = pd.Series(pl[x]).groupby(e).nunique(); ok = np.isin(e, cnt[cnt >= 10].index)
        else: e = drill[r]; cnt = pd.Series(pl[r]).groupby(e).nunique(); tg["drill"] = (np.isin(e, cnt[cnt >= 10].index), e)
        ways = lambda i: {"four labels": [X[i, j] for j in range(4)], "the combination as one label": [C[i]], **{f"{v}, made on {o}": [F[f"{o}: {v}"].to_numpy()[i]] for o in (s, "both") for v in SETS}}
        for t, (m, y) in tg.items():
            for n_, c in ways(r[m]).items(): G[s, t, n_] = (m, y[m], c); jobs.append((s, t, n_))
        if s == "games":
            for n_, c in ways(x[ok]).items(): G["route", "route", n_] = (ok, e[ok], c); jobs.append(("route", "route", n_))
    jobs.sort(key=lambda j: (j[1] != "drill", j[1] != "position"))
    with Pool(9, initializer=_init, initargs=(G,)) as pool: B = pool.map(w_more, jobs, chunksize=1)
    got = {k: v for k, v, _ in B}; Y = []; un = lambda v: 100 * (1 - v[:, 0] / v[:, 1]); rg = lambda v: (v[0], *np.quantile(v[1:], (.025, .975)))
    for (s, t, n_), v, info in B: a, b = un(v), un(got[s, t, "four labels"]); d = rg(a - b); g = rg(a); h = rg(100 * (v[:, 2] - got[s, t, "four labels"][:, 2])); Y.append({"data": "games" if s == "route" else s, "guessed": t, "from": n_, **info, "uncertainty gone, %": g[0], "low": g[1], "high": g[2], "guessed right, %": 100 * v[0, 2], "always the most common, %": 100 * v[0, 3], "minus the four labels": d[0], "minus, low": d[1], "minus, high": d[2], "right, minus the four labels": h[0], "right, low": h[1], "right, high": h[2]})
    pd.DataFrame(Y).to_csv(od / "knows_more.csv", index=False); say("knows more")
    # the types themselves
    T = []
    for (s, v), (u, l) in keep.items():
        m = rows[s]; x = l[np.searchsorted(u, C[m])]; w = W[s] / W[s].sum(); d = pd.DataFrame({"type": x, "w": w, "c": C[m], "player": pl[m]}); q = d.groupby("type").agg(share=("w", "sum"), players=("player", "nunique"), combinations=("c", "nunique")).reset_index(); top = d.groupby(["type", "c"]).w.sum().reset_index().sort_values(["type", "w"], ascending=[True, False]).drop_duplicates("type").set_index("type").c; e = back(top.reindex(q.type).to_numpy()); q["share"] *= 100; T.append(q.sort_values("share", ascending=False).assign(**{"made on": s, "set": v}).join(pd.DataFrame(e + [1, 1, 1, 0], columns=["path", "speed", "angle", "layer4"]), how="left").assign(type=lambda z: z.type + 1))
    pd.concat(T).to_csv(od / "each_type.csv", index=False); say("saved"); print(R.round(1).to_string()); print(S.round(1).to_string()); print(pd.DataFrame(E).round(1).to_string())


if __name__ == "__main__":
    main()
