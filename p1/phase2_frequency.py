"""Phase 2, B5, B6 and B7: which types go with which factors, and which types of two layers happen together (PHASE2.md, LOG.md 2026-12-23). Reads only the two tables.

    .venv/bin/python -m p1.phase2_frequency     -> out/reports/phase2/B5, B6, B7"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import together4 as T4
from .common import load_config, out_dir
from .splits import load_splits

LAYERS, SIDES = ("path", "speed", "angle", "layer4"), ("games", "combine")
POSITIONS = ("DB", "DL", "EDGE", "OL", "TE", "WR")
SIZE = {"path": 182, "speed": 157, "angle": 49, "layer4": 19}      # labels from 0; 0 = none (layer 4: still)
SEED, DRAWS, SHUFFLES, LEAST, EXPECTED, PAIR = 20261223, 1000, 5, 10, 10, 20
COV, COV2 = "coverage assignment", "coverage assignment, without NO_ASSIGNMENT"
FACTORS = {"games": ["position", "lined up", "route", COV, COV2, "blitzing", "formation", "coverage type", "pass rushers", "moment", "throw"], "combine": ["position", "drill", "moment"]}
LEANS = (20., 100., 500., 2500., 1e6)
INSIDE = ("moment", "throw")                                 # differ inside a play


# ---------------------------------------------------------------- the pieces and their factors
def load(cfg):
    c = ["data", "id", "player", "position", "layer", "first_frame", "last_frame", "type", "cut_off", "before_throw", "game_id", "throw_frame", "lined_up_position", "route_ran", "coverage_assignment_at_snap", "blitzing", "offense_formation", "team_coverage_type", "pass_rushers_encountered", "drill_merged"]
    P = pd.read_parquet(out_dir(cfg, "reports", "phase2") / "pieces.parquet", columns=c); P = P[P.position != "LB"].reset_index(drop=True); s = load_splits(cfg).set_index("nfl_id").split; P["fold"] = P.player.map(s).str[-1].astype(int); return factors(P)


def factors(P):
    """Adds one label column per factor, "" where it isn't filled."""
    t = lambda c: P[c].astype("string").fillna("").to_numpy(str); g = (P.data == "games").to_numpy(); r = P.pass_rushers_encountered.astype(float).to_numpy(); s = P.first_frame.to_numpy() / 10; cov = t("coverage_assignment_at_snap"); th = P.throw_frame.astype(float).to_numpy(); bt = P.before_throw.to_numpy(bool)
    return P.assign(**{"lined up": t("lined_up_position"), "route": np.where(bt & np.isin(P.position, ("WR", "TE")), t("route_ran"), ""), COV: cov, COV2: np.where(cov == "NO_ASSIGNMENT", "", cov), "blitzing": t("blitzing"), "formation": t("offense_formation"), "coverage type": t("team_coverage_type"), "pass rushers": np.where(np.isfinite(r) & (P.position == "OL"), np.where(r >= 2, "2 or more", np.where(r == 1, "1", "0")), ""), "moment": np.where(s < 1, "1st second", np.where(s < 2, "2nd second", "later")), "throw": np.where(g & np.isfinite(th), np.where(bt, "before the throw", "after the throw"), ""), "drill": t("drill_merged")})


def usable(f, position, player, least=LEAST):
    """f: labels ("" = blank). -> rows to use: levels with `least` players at a position, at positions with 2 such levels."""
    q = pd.DataFrame({"f": f, "p": position, "n": player}); q = q[q.f != ""]; n = q.groupby(["p", "f"]).n.nunique(); n = n[n >= least]; k = n.groupby(level=0).size(); ok = {(p, l) for p, l in n.index if k[p] >= 2}; return np.array([z in ok for z in zip(position, f)], bool)


def traded(f, play, player, position, rng):
    """Every play gets the label of a random play of another player at his position."""
    d = pd.DataFrame({"play": play, "player": player, "position": position, "f": f}).drop_duplicates("play"); own = {k: v.f.to_numpy() for k, v in d.groupby("player")}; new = {}
    for _, q in d.groupby("position"):
        u = rng.permutation(q.player.unique()); to = dict(zip(u, np.roll(u, 1)))
        for p, z in q.groupby("player"): o = own[to[p]]; new.update(zip(z.play, rng.permutation(o)[:len(z)] if len(o) >= len(z) else rng.choice(o, len(z))))
    return np.array([new[p] for p in play])


def inside(ty, play, rng):
    """The types trade places inside the play."""
    o = np.argsort(play, kind="stable"); r = np.empty(len(o), int); r[o] = np.lexsort((rng.random(len(o)), play)); return ty[r]


# ---------------------------------------------------------------- B5
def counts(player, a, b, P, A, B):
    """Players x a x b."""
    return np.bincount((player * A + a) * B + b, minlength=P * A * B).reshape(P, A, B).astype(float)


def ratios(C, pos, D, by_position=False):
    """C: players x levels x types; pos: position number of each player; D: draws x players. -> draws x levels x types: share at the level / share over all levels, inside positions, then averaged over the positions with the level."""
    n, L, K = C.shape; num, den, m = (np.zeros((len(D), L, K)) for _ in range(3)); allp = np.zeros((len(D), K)); u = np.unique(pos)
    for p in u:
        i = pos == p; q = (D[:, i] @ C[i].reshape(i.sum(), -1)).reshape(len(D), L, K); s = q.sum(2, keepdims=True); has = C[i].sum((0, 2)) > 0; al = q.sum(1); al = al / np.maximum(al.sum(1, keepdims=True), 1e-12); allp += al / len(u)
        z = np.where(s > 0, q / np.maximum(s, 1e-12), 0); ok = (s > 0) & has[None, :, None]; num += z * ok; den += al[:, None] * ok; m += ok
    if by_position: den = allp[:, None] * m
    with np.errstate(divide="ignore", invalid="ignore"): return num / den, num / np.maximum(m, 1), den / np.maximum(m, 1)


def effective(C, pos, by_position=False):
    """Expected pieces per level and type, as if all came from one position: (sum of shares)^2 / sum of (share / pieces at the level). A position with few pieces pulls it down, because it counts as much as the others."""
    a, v = np.zeros(C.shape[1:]), np.zeros(C.shape[1:]); al = [C[pos == p].sum((0, 1)) / C[pos == p].sum() for p in np.unique(pos)]; mean = np.mean(al, 0)
    for p, s in zip(np.unique(pos), al):
        n = C[pos == p].sum((0, 2)); s = mean if by_position else s; ok = n > 0; a[ok] += s; v[ok] += s / n[ok][:, None]
    return np.where(v > 0, a ** 2 / np.maximum(v, 1e-300), 0)


def table(player, pos_of, lev, ty, L, K, draws, by_position=False):
    """One layer, one factor -> per level and type: pieces, players, expected pieces, ratio, range."""
    u, pl = np.unique(player, return_inverse=True); pos = pos_of[u]; C = counts(pl, lev, ty, len(u), L, K); D = T4.redraws(pos, draws, SEED); r, a, b = ratios(C, pos, D, by_position); n = C.sum(0); lo, hi = np.nanquantile(r[1:], (.025, .975), axis=0); i, k = np.meshgrid(np.arange(L), np.arange(K), indexing="ij"); e = effective(C, pos, by_position)
    O = pd.DataFrame({"level": i.ravel(), "type": k.ravel(), "pieces": n.ravel().astype(int), "players": (C > 0).sum(0).ravel(), "expected": e.ravel(), "share, %": 100 * a[0].ravel(), "share over all, %": 100 * b[0].ravel(), "ratio": r[0].ravel(), "low": lo.ravel(), "high": hi.ravel()}); return O


def judged(O):
    """Which ratios are reported, and which are clear."""
    q = (O.expected >= EXPECTED) & np.isfinite(O.ratio); q &= (O.ratio <= 1) | (O.players >= LEAST); return O.assign(reported=q, clear=q & ((O.low > 1) | (O.high < 1)))


def w_b5(a):
    side, layer, name, cut = a; q = G[side, layer]; q = q[q.cut_off == cut]; f = q[name].to_numpy(str); po = q.position.to_numpy(str); pl = q.player.to_numpy(); play = q.id.to_numpy(); ty = q.type.to_numpy(int); m = np.ones(len(q), bool) if name == "position" else usable(f, po, pl)
    if not m.any(): return []
    f, po, pl, play, ty = f[m], po[m], pl[m], play[m], ty[m]; lv, lev = np.unique(f, return_inverse=True); pi = {p: i for i, p in enumerate(POSITIONS)}; up, first = np.unique(pl, return_index=True); size = int(up.max()) + 1; pos_of = np.zeros(size, int); pos_of[up] = [pi[p] for p in po[first]]; by = name == "position"; K = SIZE[layer]; out = []
    run = lambda pl_, pos_, lev_, ty_, d: judged(table(pl_, pos_, lev_, ty_, len(lv), K, d, by)); O = run(pl, pos_of, lev, ty, DRAWS); O["level"] = lv[O.level]; out.append(O.assign(data=side, layer=layer, factor=name, pieces_used="cut off" if cut else "finished", shuffle=0))
    if not cut:
        rng = np.random.default_rng([SEED, 5])
        for s in range(SHUFFLES):
            if by: ps = pos_of.copy(); ps[up] = rng.permutation(pos_of[up]); S = run(pl, ps, ps[pl], ty, 300)
            elif name in INSIDE: S = run(pl, pos_of, lev, inside(ty, play, rng), 300)
            else: S = run(pl, pos_of, np.searchsorted(lv, traded(f, play, pl, po, rng)), ty, 300)
            out.append(pd.DataFrame({"reported": [S.reported.sum()], "clear": [S.clear.sum()], "data": side, "layer": layer, "factor": name, "pieces_used": "finished", "shuffle": s + 1}))
    return out


# ---------------------------------------------------------------- B6
def gone(p, base, y, player, P, pos, D):
    """Chances given and plain shares -> uncertainty gone (%), its range, guessed right (%), always the most common (%)."""
    r = np.arange(len(y)); Z = np.c_[-np.log(p[r, y]), -np.log(base[r, y]), p.argmax(1) == y, base.argmax(1) == y]; v = T4.over_positions(T4.per_player(Z, player, P), pos, D); g = 100 * (1 - v[:, 0] / v[:, 1]); return {"uncertainty gone, %": g[0], "low": np.nanquantile(g[1:], .025), "high": np.nanquantile(g[1:], .975), "guessed right, %": 100 * v[0, 2], "always the most common, %": 100 * v[0, 3]}


def weigh(po):
    """Positions equal."""
    u, i, n = np.unique(po, return_inverse=True, return_counts=True); return len(po) / len(u) / n[i]


def lean(src, y, S, K, w, fold):
    """How much rare labels lean on the plain shares: the best of LEANS, tried inside these rows (each fold guessed from the others)."""
    loss = np.zeros(len(LEANS))
    for f in np.unique(fold):
        t, n = fold != f, fold == f
        if not t.any(): continue
        for i, a in enumerate(LEANS): loss[i] -= w[n] @ np.log(T4.lookup(src[t], y[t], w[t], src[n], K, S, a)[0][np.arange(n.sum()), y[n]])
    return LEANS[int(loss.argmin())]


def known(src, y, S, K, w, fold):
    """Chances of y from one label, learned from the other folds. The players guessed for never help pick anything."""
    p = np.zeros((len(y), K)); b = np.zeros((len(y), K))
    for f in range(5):
        t, n = fold != f, fold == f
        if n.any(): p[n], b[n] = T4.lookup(src[t], y[t], w[t], src[n], K, S, lean(src[t], y[t], S, K, w[t], fold[t]))
    return p, b


def own_shares(pl, pn, ty, w, t, n, P, K, a):
    """Rows n guessed from rows t -> from his position, plain shares, and his own shares leaning on his position's with the weight of a pieces."""
    pp, bb = T4.lookup(pn[t], ty[t], w[t], pn[n], K, pn.max() + 1); c = np.zeros((P, K)); np.add.at(c, (pl[t], ty[t]), 1.); z = c[pl[n]]; return pp, bb, (z + a * pp) / (z.sum(1, keepdims=True) + a)


def lean_own(pl, pn, ty, w, t, play, P, K):
    """The best weight for own_shares, tried inside rows t: even plays guessed from odd ones."""
    e = play[t] % 2 == 0; loss = [-(w[t[e]] @ np.log(own_shares(pl, pn, ty, w, t[~e], t[e], P, K, a)[2][np.arange(e.sum()), ty[t[e]]])) for a in LEANS]; return LEANS[int(np.argmin(loss))]


def one_hot(cols):
    """Label columns -> sparse 0/1 columns."""
    from scipy import sparse
    X = []
    for c in cols: u, i = np.unique(c, return_inverse=True); X.append(sparse.csr_matrix((np.ones(len(i)), (np.arange(len(i)), i)), shape=(len(i), len(u))))
    return sparse.hstack(X, format="csr")


def logistic(X, y, w, fold, K, C, folds=range(5)):
    """Chances of y from sparse columns, for players not learned from. Rows of folds not asked for stay at the plain shares."""
    from sklearn.linear_model import LogisticRegression
    p = np.zeros((len(y), K)); b = np.zeros((len(y), K))
    for f in folds:
        t, n = fold != f, fold == f; m = np.bincount(y[t], w[t], K) + 1e-3 * w[t].sum() / K; m /= m.sum(); b[n] = m; h = LogisticRegression(alpha=1 / C, max_iter=150, tol=1e-3).fit(X[t], y[t], sample_weight=w[t]); q = np.zeros((n.sum(), K)); q[:, h.classes_] = h.predict_proba(X[n]); p[n] = .999 * q + .001 * m
    return p, b


def w_b6(a):
    side, layer, name, way = a; q = G[side, layer]; q = q[~q.cut_off]; f = q[name].to_numpy(str) if name not in ("all together", "player") else None; po, pl = q.position.to_numpy(str), q.player.to_numpy(); m = usable(f, po, pl) if f is not None and name != "position" else np.ones(len(q), bool)
    if not m.any(): return None
    q = q[m]; rng = np.random.default_rng([SEED, 6])
    if name == "all together" and len(q) > 60000: q = q.iloc[np.sort(rng.choice(len(q), 60000, replace=False))]
    po, fold, ty = q.position.to_numpy(str), q.fold.to_numpy(), q.type.to_numpy(int); up, pl = np.unique(q.player, return_inverse=True); first = np.unique(pl, return_index=True)[1]; pos = po[first]; D = T4.redraws(pos, DRAWS, SEED); w = weigh(po); K = SIZE[layer]; base = {"data": side, "layer": layer, "factor": name, "way": way, "pieces": len(q), "players": len(up)}; pn = np.unique(po, return_inverse=True)[1]
    if name == "all together":
        p, b = logistic(one_hot([q[c].to_numpy(str) for c in FACTORS[side] if c != COV2]), ty, w, fold, K, .3); return base | gone(p, b, ty, pl, len(up), pos, D)
    if name == "player":
        O = []
        for s in range(5):
            r = np.random.default_rng([SEED, 7, s]); u = q[["player", "game_id"]].drop_duplicates().astype("int64"); u["h"] = r.random(len(u)); u["h"] = u.groupby("player").h.rank(method="first").astype(int) % 2; h = q[["player", "game_id"]].astype("int64").merge(u, on=["player", "game_id"], how="left").h.to_numpy(); two = np.isin(pl, np.flatnonzero(np.bincount(pl[h == 0], minlength=len(up)) * np.bincount(pl[h == 1], minlength=len(up))))
            for x in (0, 1):
                t, n = (h == x) & two, (h != x) & two; pp, bb, own = own_shares(pl, pn, ty, w, np.flatnonzero(t), np.flatnonzero(n), len(up), K, lean_own(pl, pn, ty, w, np.flatnonzero(t), q.id.to_numpy(), len(up), K)); B = np.broadcast_to(bb, pp.shape); O.append((gone(pp, B, ty[n], pl[n], len(up), pos, D), gone(own, B, ty[n], pl[n], len(up), pos, D), gone(own, pp, ty[n], pl[n], len(up), pos, D)))
        mean = lambda j: {k: float(np.mean([o[j][k] for o in O])) for k in O[0][0]}; return [base | {"factor": n} | mean(j) for j, n in enumerate(("position, on the same halves", "position and player", "player, beyond his position"))]
    f = q[name].to_numpy(str); lv, l = np.unique(f, return_inverse=True); L = len(lv); g = lambda s, y, S, K_: gone(*known(s, y, S, K_, w, fold), y, pl, len(up), pos, D)
    if way == "type from the factor":
        o = base | g(l, ty, L, K); o["position on the same pieces, %"] = g(pn, ty, pn.max() + 1, K)["uncertainty gone, %"]
        if name == "position": z = rng.permutation(pos); s = np.unique(z[pl], return_inverse=True)[1]; o["shuffled, %"] = g(s, ty, L, K)["uncertainty gone, %"]
        elif name in INSIDE: t2 = inside(ty, q.id.to_numpy(), rng); o["shuffled, %"] = g(l, t2, L, K)["uncertainty gone, %"]
        else: o["shuffled, %"] = g(np.searchsorted(lv, traded(f, q.id.to_numpy(), pl, po, rng)), ty, L, K)["uncertainty gone, %"]
    else:
        o = base | g(ty, l, K, L); o["position on the same pieces, %"] = g(pn, l, pn.max() + 1, L)["uncertainty gone, %"]
        if name == "position": z = rng.permutation(pos); o["shuffled, %"] = np.nan
        elif name in INSIDE: o["shuffled, %"] = g(inside(ty, q.id.to_numpy(), rng), l, K, L)["uncertainty gone, %"]
        else: o["shuffled, %"] = g(ty, np.searchsorted(lv, traded(f, q.id.to_numpy(), pl, po, rng)), K, L)["uncertainty gone, %"]
    return o


# ---------------------------------------------------------------- B7
def slides(n, rng):
    """For plays of n frames: how far each of the four layers moves (0, 1, 2 and 3 quarters of the play, in random order)."""
    n = np.asarray(n); q = np.argsort(rng.random((len(n), 4)), 1); return np.rint(q * n[:, None] / 4).astype(int) % np.maximum(n, 1)[:, None]


def slid_rows(start, n, shift):
    """Row number each frame takes its value from. start, n: first row and frames of every play; shift per play."""
    s, m = np.repeat(start, n), np.repeat(n, n); at = np.arange(n.sum()) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n); return s + (at - np.repeat(shift, n)) % m


def together(a, b, A, B, player, pos, D, pairs=None, least=PAIR):
    """Pairs of types over frames. pos: position number per player. -> pairs with `least` players (or the ones asked for): frames, players, ratio over draws."""
    P = len(pos); code = a.astype(np.int64) * B + b; u, i = np.unique(code, return_inverse=True); k, n = np.unique(player.astype(np.int64) * len(u) + i, return_counts=True); who = np.bincount(k % len(u), minlength=len(u)); keep = np.flatnonzero(who >= least) if pairs is None else np.flatnonzero(np.isin(u, pairs)); at = np.full(len(u), -1); at[keep] = np.arange(len(keep)); M = np.zeros((P, len(keep))); q = at[k % len(u)] >= 0; M[k[q] // len(u), at[k[q] % len(u)]] = n[q]; Ca, Cb = np.zeros((P, A)), np.zeros((P, B)); np.add.at(Ca, (player, a), 1); np.add.at(Cb, (player, b), 1); ua, ub = u[keep] // B, u[keep] % B; num, den = 0., 0.
    for p in np.unique(pos):
        j = pos == p; d = D[:, j]; t = np.maximum(d @ Ca[j].sum(1), 1e-12)[:, None]; num = num + d @ M[j] / t; den = den + (d @ Ca[j])[:, ua] / t * ((d @ Cb[j])[:, ub] / t)
    with np.errstate(divide="ignore", invalid="ignore"): r = num / den
    e = den[0] / len(np.unique(pos)); return pd.DataFrame({"code": u[keep], "a": ua, "b": ub, "frames": M.sum(0).astype(int), "players": who[keep], "share, %": 100 * num[0] / len(np.unique(pos)), "expected share, %": 100 * e}), r


def frames_of(cfg, side):
    """The frames of B7 (after the hold, with a layer 4 piece): types, cut-off marks, player, and every play's first row and length."""
    Z = pd.read_parquet(out_dir(cfg, "reports", "phase2") / "frames.parquet", columns=["data", "id", "player", "position", "held", "layer4_has_piece", *[f"{l}_type" for l in LAYERS], *[f"{l}_cut_off" for l in LAYERS[:3]]], filters=[("data", "==", side)]); Z = Z[(Z.position != "LB") & ~Z.held & Z.layer4_has_piece]; n = Z.groupby("id", sort=False).size().to_numpy(); up, pl = np.unique(Z.player, return_inverse=True); po = Z.position.astype(str).to_numpy(); pos = np.array([POSITIONS.index(p) for p in po[np.unique(pl, return_index=True)[1]]]); return {"T": Z[[f"{l}_type" for l in LAYERS]].to_numpy(int), "O": np.c_[Z[[f"{l}_cut_off" for l in LAYERS[:3]]].to_numpy(bool), np.zeros(len(Z), bool)], "pl": pl, "pos": pos, "n": n, "start": np.r_[0, np.cumsum(n)[:-1]]}


def w_b7(a):
    side, i, j, q = a; la, lb = LAYERS[i], LAYERS[j]; T, O, pl, pos = q["T"], q["O"], q["pl"], q["pos"]; A, B = SIZE[la], SIZE[lb]; D = T4.redraws(pos, DRAWS, SEED); ok = ~O[:, i] & ~O[:, j]; R, r = together(T[ok, i], T[ok, j], A, B, pl[ok], pos, D); lo, hi = np.nanquantile(r[1:], (.025, .975), axis=0); R = R.assign(ratio=r[0], low=lo, high=hi); al, ra = together(T[:, i], T[:, j], A, B, pl, pos, D[:1], R.code.to_numpy()); R["ratio, all frames"] = R.code.map(dict(zip(al.code, ra[0]))).to_numpy(); S, C = np.zeros(len(R)), []
    for s in range(SHUFFLES):
        sh = slides(q["n"], np.random.default_rng([SEED, 8, s])); x, y = slid_rows(q["start"], q["n"], sh[:, i]), slid_rows(q["start"], q["n"], sh[:, j]); m = ~O[x, i] & ~O[y, j]; z, rz = together(T[x[m], i], T[y[m], j], A, B, pl[m], pos, D[:1], R.code.to_numpy()); S += R.code.map(dict(zip(z.code, rz[0]))).fillna(0).to_numpy() / SHUFFLES
        if s < 2: z, rz = together(T[x[m], i], T[y[m], j], A, B, pl[m], pos, D[:301]); l_, h_ = np.nanquantile(rz[1:], (.025, .975), axis=0); C.append((len(z), int(((l_ > 1) | (h_ < 1)).sum()), int((l_ > 2).sum())))
    R["ratio, slid"] = S; R["clear"] = (R.low > 1) | (R.high < 1); n = lambda x: float(np.mean([c[x] for c in C])); d1 = pd.Series(np.bincount(T[ok, i], minlength=A)), pd.Series(np.bincount(T[ok, j], minlength=B))
    return R.assign(data=side, first=la, second=lb).drop(columns="code"), {"data": side, "first": la, "second": lb, "frames": int(ok.sum()), "of all frames, %": 100 * ok.mean(), "pairs seen": int(len(np.unique(T[ok, i] * B + T[ok, j]))), "pairs with 20 players": len(R), "clear": int(R.clear.sum()), "at least twice as often": int((R.low > 2).sum()), "slid: pairs with 20 players": n(0), "slid: clear": n(1), "slid: at least twice as often": n(2)}


def _init(g):
    global G
    G = g


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:4.0f} s  {s}", flush=True); cfg = load_config(); od = {k: out_dir(cfg, "reports", "phase2", k) for k in ("B5", "B6", "B7")}; P = load(cfg); g = {(s, l): q for (s, l), q in P.groupby(["data", "layer"])}; say(f"{len(P):,} pieces")
    j5 = [(s, l, f, c) for c in (False, True) for s in SIDES for f in FACTORS[s] for l in LAYERS if not (c and l == "layer4")]; j6 = [(s, l, f, w) for s in SIDES for l in LAYERS for f in ("all together", *(("player",) if s == "games" else ()), *FACTORS[s]) for w in ("type from the factor", "factor from the type") if not (f in ("all together", "player") and w != "type from the factor")]; j6.sort(key=lambda a: (a[2] != "all together", a[1] != "layer4", a[2] != "player"))
    with Pool(9, initializer=_init, initargs=(g,)) as pool:
        r6 = pool.map_async(w_b6, j6, chunksize=1); r5 = pool.map_async(w_b5, j5, chunksize=1); a6 = r6.get(); say("B6"); a5 = r5.get(); say("B5")
    X = pd.concat([o for r in a5 for o in r], ignore_index=True); real = X[X["shuffle"] == 0].drop(columns="shuffle"); real = real.assign(reported=real.reported.astype(bool), clear=real.clear.astype(bool)); c = real.groupby(["data", "layer", "factor", "pieces_used"], sort=False).agg(tested=("reported", "sum"), clear=("clear", "sum")).reset_index(); s = X[X["shuffle"] > 0].groupby(["data", "layer", "factor"]).agg(t=("reported", "sum"), c=("clear", "sum")).reset_index(); s["shuffled, clear %"] = 100 * s.c.astype(float) / s.t.astype(float); c["clear, %"] = 100 * c.clear.astype(float) / c.tested.astype(float); c = c.merge(s.drop(columns=["t", "c"]), how="left"); c.loc[c.pieces_used != "finished", "shuffled, clear %"] = np.nan; c.to_csv(od["B5"] / "tested.csv", index=False)
    key = ["data", "layer", "factor", "level", "type"]; f = real[real.pieces_used == "finished"].drop(columns="pieces_used"); b = real[real.pieces_used == "cut off"][[*key, "ratio", "pieces"]].rename(columns={"ratio": "ratio, cut-off pieces", "pieces": "cut-off pieces"}); f = f.merge(b, on=key, how="left"); f = f[f.pieces.gt(0) | f.reported]
    for l in LAYERS: f[f.layer == l].to_csv(od["B5"] / f"ratios_{l}.csv", index=False)
    B6 = pd.DataFrame([o for r in a6 if r is not None for o in (r if isinstance(r, list) else [r])]); B6.to_csv(od["B6"] / "uncertainty.csv", index=False); say("B5 and B6 saved")
    q = {s: frames_of(cfg, s) for s in SIDES}
    with Pool(6) as pool: a7 = pool.map(w_b7, [(s, i, j, q[s]) for s in SIDES for i in range(4) for j in range(i + 1, 4)], chunksize=1)
    R = pd.concat([o[0] for o in a7]); R.to_csv(od["B7"] / "pairs.csv", index=False); pd.DataFrame([o[1] for o in a7]).to_csv(od["B7"] / "summary.csv", index=False); say("B7")


if __name__ == "__main__":
    main()
