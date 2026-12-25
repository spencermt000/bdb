"""Layer 4, combine to games: does a player move in the combine the way he moves in games? (LOG.md, 2026-12-23). Everything saved before is only read.

    .venv/bin/python -m p1.fixed4match_run sample     a quarter of the players: counts only, no scores
    .venv/bin/python -m p1.fixed4match_run power      the pieces, and how small an effect could show (no scores)
    .venv/bin/python -m p1.fixed4match_run earlier    path and speed from the earlier test
    .venv/bin/python -m p1.fixed4match_run            everything -> out/reports/layers/fixed4_combine_to_games/
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, fixed4 as F, fixed4match as G, fixed4v3 as E, layer4v1 as V4
from .common import load_config, out_dir
from .fixed4_run import SPEED_NOISE, vendor_jumps
from .speed import speed_accel
from .together_run import allowed, tracking
from .turning_run import SIX

SEED, DRAWS, SHUFFLES, G_SPLITS, C_SPLITS, LEAST_PLAYS, LEAST_DRILLS, LEAST_PIECES, CORES = 20261223, 1000, 300, 10, 20, 20, 3, 10, 10
FEATURES = [f"f{j}" for j in range(6)] + ["avg"]
R1, R2, R3, R4, R5, R6, R7, R7B, R8 = "1. how often each type", "2. how, inside each type", "3. 1 and 2 together", "4. which type follows which", "5. simple baseline (speeds)", "6. the 6 features, no types", "7a. 2 without average speed", "7b. 2 plus the baseline", "8. path and speed, earlier test"
BLOCKS = {R1: ("use",), R2: ("how",), R3: ("use", "how"), R4: ("follow",), R5: ("base",), R6: ("features",), R7: ("shape",), R7B: ("how", "base")}
INSIDE = (R1, R2, R3, R5, R6)
VARIANTS = {"main": ("clean", None), "only pieces that end by the throw": ("clean", "throw"), "without pieces that have slow frames": ("clean", "slow"), "pieces start 2 frames later": ("later", None), "0.5x noise on both sides": ("noise", None)}


# ---------------------------------------------------------------- pieces
def give(f, x, y, k, shift, t):
    """One version of one play: every piece's type, features as scaled for the types, average speed, and the highest speed and accelerations in its frames."""
    P = F.cut(f, shift); first = F.starts(len(f), shift)[0]
    if not len(P): return np.zeros((0, 13))
    R, b = F.features(P), F.beside(P); Z = E.scaled(R, b["net_speed_change"], {q: t[q] for q in ("floor", "low", "high", "mean", "sd")}, dict(zip(("floor", "low", "high", "sd"), t["net_speed_change_scaling"]))); ty = np.where(b["slow_frames"] == F.M + 1, 0, V4.give(R, b["net_speed_change"], t)[0]); a = speed_accel(x, y)[1][np.asarray(k) >= 0][first[:, None] + np.arange(F.M + 1)]; return np.c_[first, ty, b["slow_frames"], Z[:, E.columns("E")], b["average_speed"], P[:, :, 2].max(1), a.max(1), a.min(1)]


def w_play(a):
    t, nm = a; k, x, y = np.asarray(t["k"]), np.asarray(t["x"], float), np.asarray(t["y"], float); T = V4.types(); xn, yn = cutnoise.add_tracking_noise(x, y, nm, .5, np.random.default_rng([SPEED_NOISE, t["id"]])); f = F.frames(k, x, y); return give(f, x, y, k, 0, T), give(f, x, y, k, 2, T), give(F.frames(k, xn, yn), xn, yn, k, 0, T)


def make(cfg, od, say, sample):
    """Every piece of every development play and rep without LB, three versions."""
    u, r = allowed(cfg); u, r = u[u.pos_group != "LB"], r[r.pos_group != "LB"]
    if sample: pl = np.unique(np.r_[u.nfl_id, r.nfl_id]); some = np.random.default_rng(1).choice(pl, len(pl) // 4, replace=False); u, r = u[u.nfl_id.isin(some)], r[r.nfl_id.isin(some)]
    tr = tracking(cfg, u, r); J = vendor_jumps(cfg, tr); nm = cutnoise.noise_model(cfg)
    with Pool(CORES) as pool: out = pool.map(w_play, [(t, nm) for t in tr], chunksize=100)
    gm, yr = u.set_index("unit_id").game_id, r.set_index("rep_id").draft_year; I = pd.DataFrame({"data": [t["data"] for t in tr], "id": [t["id"] for t in tr], "player": [t["player"] for t in tr], "position": [t["position"] for t in tr], "route": [t["route"] for t in tr], "drill": [t["drill"] for t in tr], "throw": [t["throw"] for t in tr], "game": [gm[t["id"]] if t["data"] == "games" else 0 for t in tr], "year": [0 if t["data"] == "games" else 1 + (yr[t["id"]] == 2025) for t in tr]}); O = {}
    for j, v in enumerate(("clean", "later", "noise")):
        m = [len(o[j]) for o in out]; z = pd.DataFrame(np.concatenate([o[j] for o in out]), columns=["first", "type", "slow_frames", *FEATURES, "vmax", "amax", "amin"]).astype({"first": int, "type": int, "slow_frames": int}); at = np.repeat(np.arange(len(I)), m); z = pd.concat([I.iloc[at].reset_index(drop=True), z], axis=1); z["play"] = at; z["piece"] = np.arange(len(z)) - np.repeat(np.cumsum(m) - m, m); z["jump"] = [bool(J[d, i][max(a - 2, 0):a + F.M + 3].any()) for d, i, a in zip(z.data, z.id, z["first"])]; O[v] = z
    S = pd.read_parquet(cfg["paths"]["out"] / "reports/layers/fixed4_v1_final/pieces.parquet", columns=["data", "id", "piece", "type", "average_speed", "tracking_jump"]); m = O["clean"].assign(piece=lambda d: d.piece + 1).merge(S, on=["data", "id", "piece"], how="left", validate="1:1"); n = len(S[S.set_index(["data", "id"]).index.isin(I.set_index(["data", "id"]).index)]); assert len(m) == n and (m.type_x == m.type_y).all() and np.allclose(m.avg, m.average_speed) and (m.jump == m.tracking_jump).all(); say(f"{len(I):,} plays and reps, {n:,} pieces equal the saved v1.0 ones (type, average speed, jump mark)")
    return O


# ---------------------------------------------------------------- one position: numbers minus the usual
def groups():
    """The 18 types in 6 groups by their middle net speed change and net turn, still = 0."""
    t = pd.read_csv(out_dir(load_config(), "reports", "layers", "fixed4_v1_final") / "types.csv"); s = np.where(t.middle_net_speed_change <= -.4, 0, np.where(t.middle_net_speed_change >= .4, 2, 1)); return np.r_[0, 1 + s + 3 * (t.middle_net_turn >= 22)]


def onehot(v, k): return (np.asarray(v)[:, None] == np.arange(k)) * 1.


class Side:
    """Rows minus the usual, for one block of numbers on one side."""

    def __init__(self, T, V, extra, who, part, K=1, least=1, equal=False, by_play=False):
        """extra: a group (type) that is part of every cell, or None."""
        g = T["data"].iloc[0] == "games"; x = () if extra is None else (extra,); t = (T.seconds if by_play else np.minimum(T["first"] // F.M, 15)).to_numpy(); wr = T.route.to_numpy(str); ph = np.zeros(len(T), int) if by_play else T.after.to_numpy()
        keys, need = ([G.code(*x, t, ph, wr), G.code(*x, t, ph), G.code(*x, ph), G.code(*x, np.zeros(len(T), int))], (8, 8, 8, 1)) if g else ([G.code(*x, T.drill.to_numpy(str), T.year.to_numpy()), G.code(*x, T.drill.to_numpy(str))], (8, 1 if extra is None else 3)); self.R, self.level = G.minus_usual(V, T.player.to_numpy(), keys, need); self.who, self.part, self.play, self.which, self.K, self.least, self.equal = who, part, T.play.to_numpy(), extra, K, least, equal and not g

    def table(self, n, d, keep=None):
        k = slice(None) if keep is None else keep; return G.table(self.R[k], self.who[k], self.part[k] if d > 1 else np.zeros(len(self.R[k]), int), n, d, None if self.which is None else self.which[k], self.K, self.equal and d > 1)

    def steady(self, n, keep=None):
        k = slice(None) if keep is None else keep; return G.steady(self.R[k], self.who[k], self.play[k], n, None if self.which is None else self.which[k], self.K, self.least)


def sides(T, players, drills):
    """All blocks of one side at one position."""
    who = np.where(T.player.isin(players), np.searchsorted(players, T.player), -1); part = np.searchsorted(drills, T.drill.to_numpy(str)) if T["data"].iloc[0] == "combine" else np.zeros(len(T), int); ty = T.type.to_numpy(); X = T[FEATURES].to_numpy(); go = ty > 0; B = {"use": Side(T, onehot(ty, 19), None, who, part, equal=True), "how": Side(T[go], X[go], ty[go] - 1, who[go], part[go], 18, LEAST_PIECES), "features": Side(T[go], X[go][:, :6], None, who[go], part[go], equal=True)}
    q = groups()[ty]; nx = np.flatnonzero((T.play.to_numpy()[1:] == T.play.to_numpy()[:-1]) & (T["first"].to_numpy()[1:] - T["first"].to_numpy()[:-1] == F.M)); B["follow"] = Side(T.iloc[nx], onehot(q[nx + 1], 7), q[nx], who[nx], part[nx], 7, LEAST_PIECES)
    p = T.groupby("play", sort=True); L = p.agg(data=("data", "first"), player=("player", "first"), drill=("drill", "first"), route=("route", "first"), year=("year", "first"), last=("first", "max"), top=("vmax", "max"), mean=("avg", "mean"), up=("amax", "max"), down=("amin", "min")).reset_index(); L["seconds"] = (L["last"] + F.M) // 10; a = p.ngroup().to_numpy(); f = np.unique(a, return_index=True)[1]; B["base"] = Side(L, L[["top", "mean", "up", "down"]].to_numpy(), None, who[f], part[f], equal=True, by_play=True); return B


def variant(T, cut):
    T = T[~T.jump]; T = T.assign(after=((T.data == "games") & (T["first"] + F.M > T.throw)).astype(int)); return T[T.after == 0] if cut == "throw" else T[T.slow_frames == 0] if cut == "slow" else T


def blocks_of(row, D): return [D["shape" if b == "shape" else b] for b in BLOCKS[row]]




def pair_up(A, B, hA, hB, w, names, few=LEAST_PIECES):
    """Tables of both sides -> ready blocks. shape = how without average speed."""
    out = {}
    for b in names:
        s = "how" if b == "shape" else b; keep = np.arange(126) % 7 < 6 if b == "shape" else slice(None); (S1, N1), (S2, N2) = A[s], B[s]; out[b] = G.ready((S1[..., keep], N1[..., keep], hA), (S2[..., keep], N2[..., keep], hB), w[s][keep], few if s in ("how", "follow") else 1)
    return out


def w_position(a):
    """One version, one position. what: across / inside / power."""
    name, T, players, year, seed, what = a; g, c = T[T.data == "games"], T[T.data == "combine"]; n = len(players); runs = c.groupby("drill").player.nunique(); drills = np.sort(runs.index[runs >= 2].to_numpy(str)); c = c[c.drill.isin(drills)]; d = len(drills); Gs, Cs = sides(g, players, drills), sides(c, players, drills); has = np.zeros((n, d), bool); z = c[c.player.isin(players)]; has[np.searchsorted(players, z.player), np.searchsorted(drills, z.drill.to_numpy(str))] = True; one = np.ones((n, 1), bool); O = {"n": n}
    names = ("use", "how", "follow", "base", "features", "shape"); w = {b: Gs[b].steady(n) for b in Gs}; A = {b: Cs[b].table(n, d) for b in Cs}; B = {b: Gs[b].table(n, 1) for b in Gs}; D = pair_up(A, B, has, one, w, names); ok = G.compared(has, one, LEAST_DRILLS); same = year[:, None] == year[None]
    lv = lambda s: np.bincount(s.level[s.who >= 0] + 1, minlength=5) / max((s.who >= 0).sum(), 1); O["levels"] = {(sd, b): lv(X[b]) for sd, X in (("games", Gs), ("combine", Cs)) for b in ("use", "how")}; O["pieces"] = (int((g.player.isin(players)).sum()), int((c.player.isin(players)).sum())); O["has"], O["ok"] = has, ok
    how = G.score([D["how"]], ok); O["how_numbers"] = how[4][ok] / 7; O["pairs"] = (int(ok.sum() // 2), int(how[2].sum() // 2)); O["any"] = int(ok.any(1).sum())
    if what == "count": return name, O
    rng = np.random.default_rng([SEED, seed]); perms = [rng.permutation(n) for _ in range(SHUFFLES)] if name == "main" else []
    if what == "power": O["shuffled"] = {r: [G.score(blocks_of(r, D), ok, p)[:4] for p in perms] for r in (R1, R2, R3)}; return name, O
    O["across"] = {r: G.score(blocks_of(r, D), ok)[:4] for r in BLOCKS}
    if name == "main":
        O["years"] = {k: {r: [z & m if j in (2, 3) else z for j, z in enumerate(O["across"][r])] for r in (R1, R2, R3, R5)} for k, m in (("same year group", same), ("2023-24 only", same & (year[:, None] == 1)), ("2025 only", same & (year[:, None] == 2)))}
        for r, b, K in ((R1, "use", 19), (R2, "how", 126)):              # one type or feature alone, or left out
            sd = {}; a_, b_, w_ = pair_full(A[b], B[b], has, one, w[b], LEAST_PIECES if b == "how" else 1); parts = {f"type {i}" if i else "still": np.arange(K) == i for i in range(19)} if b == "use" else {**{f"type {i + 1}": np.arange(K) // 7 == i for i in range(18)}, **{f: np.arange(K) % 7 == j for j, f in enumerate((*V4.FEATURES, "average speed"))}}
            for q, m in parts.items(): sd[q] = (G.score([(a_[..., m], b_[..., m], w_[m])], ok)[:3], G.score([(a_[..., ~m], b_[..., ~m], w_[~m])], ok)[:3])
            O["parts", r] = sd; O["weights", r] = w[b]; gm = lambda S: G.mean(S[0], S[1], LEAST_PIECES if b == "how" else 1)[0]; O["profiles", r] = [gm(A[b]) / G.spread(gm(A[b])), gm(B[b]) / G.spread(gm(B[b]))]
        O["weights", R5], O["weights", R6] = w["base"], w["features"]; O["drills"] = drills
        # ---- inside games: whole games in two halves
        from .useful import halves
        pl = g.groupby("play").agg(player=("player", "first"), game=("game", "first")); pl = pl[pl.player.isin(players)]; W = {r: [] for r in INSIDE}
        for s in range(G_SPLITS):
            h = pd.Series(halves(pl.game.to_numpy(), pl.player.to_numpy(), np.random.default_rng([52, s, seed])), pl.index); H, w2 = [], []
            for k in (0, 1): m = {b: np.isin(Gs[b].play, h.index[h == k]) for b in Gs}; H.append({b: Gs[b].table(n, 1, m[b]) for b in Gs}); w2.append({b: Gs[b].steady(n, m[b]) for b in Gs})
            wm = {b: (w2[0][b] + w2[1][b]) / 2 for b in w2[0]}; full = np.logical_and(*[(H[k]["use"][1].sum((1, 2)) > 0) for k in (0, 1)]); k2 = full[:, None] & full[None] & ~np.eye(n, dtype=bool)
            for x, y in ((0, 1), (1, 0)): D2 = pair_up(H[x], H[y], one, one, wm, ("use", "how", "base", "features")); [W[r].append(G.score(blocks_of(r, D2), k2)[:4]) for r in INSIDE]
        O["games"] = W; few = {"games": {r: [] for r in INSIDE}, "games, as few pieces as half a combine": {r: [] for r in INSIDE}, "combine": {r: [] for r in INSIDE}}; O["few"] = few; size = pd.Series(np.bincount(np.searchsorted(players, c.player[c.player.isin(players)]), minlength=n) / 2, players); many = g.groupby("play").size()
        for s in range(G_SPLITS):                                       # added after the scores: at least 3 pieces of a type, and few plays
            rng2 = np.random.default_rng([54, s, seed]); h = pd.Series(halves(pl.game.to_numpy(), pl.player.to_numpy(), np.random.default_rng([52, s, seed])), pl.index)
            for name2, thin in (("games", False), ("games, as few pieces as half a combine", True)):
                H, w2 = [], []
                for k in (0, 1):
                    keep = h.index[h == k]
                    if thin: z = pd.DataFrame({"play": rng2.permutation(keep)}); z["m"], z["player"] = many.reindex(z.play).to_numpy(), pl.player.reindex(z.play).to_numpy(); keep = z.play[z.groupby("player").m.cumsum() - z.m < size.reindex(z.player).to_numpy()]
                    m = {b: np.isin(Gs[b].play, keep) for b in Gs}; H.append({b: Gs[b].table(n, 1, m[b]) for b in Gs}); w2.append({b: with_least(Gs[b], 3).steady(n, m[b]) for b in Gs})
                wm = {b: (w2[0][b] + w2[1][b]) / 2 for b in w2[0]}; k2 = ~np.eye(n, dtype=bool)
                for x, y in ((0, 1), (1, 0)): D2 = pair_up(H[x], H[y], one, one, wm, ("use", "how", "base", "features"), 3); [few[name2][r].append(G.score(blocks_of(r, D2), k2)[:4]) for r in INSIDE]
        W = {r: [] for r in INSIDE}; nn = []; n3 = []
        for s in range(C_SPLITS):
            h = G.deal(has.sum(0), np.random.default_rng([53, s, seed])); H, w2 = [], []
            for k in (0, 1): m = {b: h[Cs[b].part] == k for b in Cs}; H.append({b: tuple(z[:, h == k] for z in A[b]) for b in Cs}); w2.append({b: Cs[b].steady(n, m[b]) for b in Cs})
            wm = {b: (w2[0][b] + w2[1][b]) / 2 for b in w2[0]}; hs = [has[:, h == k] for k in (0, 1)]; k2 = G.compared(hs[0], hs[1], 2)
            for x, y in ((0, 1), (1, 0)): D2 = pair_up(H[x], H[y], hs[x], hs[y], wm, ("use", "how", "base", "features")); [W[r].append(G.score(blocks_of(r, D2), k2)[:4]) for r in INSIDE]; q = G.score([D2["how"]], k2); nn.append((k2.sum() / 2, q[2].sum() / 2, q[4][k2].mean() / 7))
            w3 = [{b: with_least(Cs[b], 3).steady(n, h[Cs[b].part] == k) for b in Cs} for k in (0, 1)]; wm = {b: (w3[0][b] + w3[1][b]) / 2 for b in w3[0]}
            for x, y in ((0, 1), (1, 0)): D2 = pair_up(H[x], H[y], hs[x], hs[y], wm, ("use", "how", "base", "features"), 3); [few["combine"][r].append(G.score(blocks_of(r, D2), k2)[:4]) for r in INSIDE]
            n3.append(G.score([D2["how"]], k2)[4][k2].mean() / 7)
        O["types_with_3"] = np.mean(n3)
        O["combine"] = W; O["combine_pairs"] = np.mean(nn, 0)
    return name, O


def with_least(s, k):
    import copy
    s = copy.copy(s); s.least = min(k, s.least); return s


def pair_full(A, B, hA, hB, w, least):
    """Like ready(), but every number keeps its place (unused ones get weight 0)."""
    out = []
    for (S, N), h in ((A, hA), (B, hB)): out.append(G.shared(S, N, h, least, S.shape[1] == 1) / G.spread(G.mean(S, N, least)[0]))
    ok = np.isfinite(out[0]).any((0, 1)) & np.isfinite(out[1]).any((0, 1)) & (w > 0); w = np.where(ok, w, 0); a, b = (np.where(ok, z, np.nan) * np.sqrt(w) for z in out); return a, b, w


# ---------------------------------------------------------------- everything
def earlier(cfg, od):
    """Question 5 of the earlier test, set 2 (path and speed), with its own code."""
    from . import useful_run as Q
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); old = out_dir(cfg, "reports", "angle", "turns", "useful"); B, K, wr, og, oc, ot, LL, rep, _ = Q.load(cfg, old, say, False); q5 = Q.QUESTIONS[4]; S = Q.sets(B, K, wr, og, oc, ot, LL, (0,), False)[0]; Q.init(S); O = {}
    for p in S[q5]: O[p] = (S[q5][p]["nfl"], *Q.w_field((q5, p, 0, Q.TWO, 0, 0, True))[1])
    pickle.dump(O, open(od / "work/earlier.pkl", "wb")); say("saved")


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "layers", "fixed4_combine_to_games"); [(od / k).mkdir(exist_ok=True) for k in ("tables", "work")]; mode = next((m for m in ("sample", "power", "earlier") if m in sys.argv), "full")
    if mode == "earlier": return earlier(cfg, od)
    file = od / "work/pieces.pkl"
    if mode == "full" and file.exists(): P = pickle.load(open(file, "rb"))
    else:
        P = make(cfg, od, say, mode == "sample")
        if mode == "power": pickle.dump(P, open(file, "wb"))
    T = P["clean"]; n = T[T.data == "games"].groupby("player").play.nunique(); c = T[T.data == "combine"].groupby("player").agg(position=("position", "first"), year=("year", "first")); c = c[c.index.isin(n.index[n >= (LEAST_PLAYS if mode != "sample" else 10)])]; who = {p: np.sort(c.index[c.position == p].to_numpy()) for p in SIX}; say({p: len(v) for p, v in who.items()}); jobs = []
    for v, (src, cut) in VARIANTS.items():
        if mode == "power" and v != "main": continue
        Z = variant(P[src], cut); jobs += [(v, Z[Z.position == p].reset_index(drop=True), who[p], c.year.loc[who[p]].to_numpy(), SIX.index(p), {"sample": "count", "power": "power"}.get(mode, "scores")) for p in SIX if len(who[p]) >= 3]
    with Pool(CORES) as pool: out = pool.map(w_position, jobs, chunksize=1)
    out = {(v, SIX[j[4]]): o for j, (v, o) in zip(jobs, out)}; say("positions")
    if mode != "full":
        for (v, p), o in out.items(): print(f"{v[:36]:36} {p:4} players {o['n']}, with a pair {o['any']}, pairs {o['pairs'][0]}, with a type in row 2 {o['pairs'][1]}, types per pair {np.mean(o['how_numbers']):.1f}, pieces {o['pieces']}, usual from levels: " + "; ".join(f"{a} {b} {np.round(100 * x).astype(int).tolist()}" for (a, b), x in o["levels"].items()))
    if mode == "power":
        O = []
        for r in (R1, R2, R3): z = [np.nanmean([G.pairwise(out["main", p]["shuffled"][r][s][0], out["main", p]["shuffled"][r][s][2], np.ones((1, len(who[p]))))[0] for p in SIX]) for s in range(SHUFFLES)]; O.append({"row": r, "average of the shuffles": np.mean(z), "spread": np.std(z, ddof=1), "found 80% of the time from": 50 + 2.8 * np.std(z, ddof=1), "clear from about": 50 + 1.96 * np.std(z, ddof=1)}); np.save(od / f"work/shuffled_{r[0]}.npy", z)
        O = pd.DataFrame(O); O.to_csv(od / "tables/smallest_effect.csv", index=False); print(O.round(2).to_string())
    if mode == "full": pickle.dump({"who": who, "year": c.year, "out": out}, open(od / "work/scores.pkl", "wb"))
    say("done")


if __name__ == "__main__":
    main()
