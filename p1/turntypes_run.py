"""Angle layer: types from the pieces. Numbers and tables (LOG.md, 2026-12-23). Settled curves and types are only read.

    .venv/bin/python -m p1.turntypes_run [sample]     compare every version    -> out/reports/angle/types/ (sample: types/sample/)
    .venv/bin/python -m p1.turntypes_run test [sample]     the WR route and position test
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score

from . import angle_path as A, data, speedshared as H, turntypes as K, typesplit as TS, useful as U
from .angle_cut import curves
from .common import load_config, out_dir
from .turning_run import SIX, even

SPLITS, NEAR, SIZES, DRAWS3, NOISE, SLOW = 5, (1.1, 1.25), (1 / 8, 1 / 4, 1 / 2), 3, ("0.5x", "1x"), .5
COUNT = ("all pieces", "without start pieces", "without slow pieces", "without start and slow pieces")
SIDES = ("games", "combine")


def init(d):
    global D
    D = d


# ---------------------------------------------------------------- the pieces
def load(an, sample=False):
    """Every piece with its marks. Row order = pieces.parquet."""
    P = pd.read_parquet(an / "turns/pieces/pieces.parquet"); mark = pd.read_csv(an / "turns/cutting/plays_to_mark.csv").play; assert not P[P.data == "games"].id.isin(mark).any()
    low = np.zeros(len(P))
    for w, key in (("games", "play"), ("combine", "rep_id")):
        C = pd.read_parquet(an / f"v1/part1/curves_{w}.parquet", columns=[key, "speed"]); gone = np.setdiff1d(P.id[P.data == w], C[key])
        if len(gone): assert w == "combine"; C = pd.concat([C, *[pd.DataFrame({key: t["id"], "speed": curves(np.arange(len(t["x"])), t["x"], t["y"])["speed"]}) for t in data.drill_trajectories(data.drill_reps(load_config()).set_index("rep_id").loc[gone].reset_index(), load_config())]], ignore_index=True)     # the LB reps aren't in the saved curves
        s = C.speed.to_numpy(); off = pd.Series(np.arange(len(C))).groupby(C[key].to_numpy()).min(); i = np.flatnonzero(P.data == w); a = off.reindex(P.id.to_numpy()[i]).to_numpy().astype(int); low[i] = [s[o + p:o + q + 1].min() for o, p, q in zip(a, P.first_frame.to_numpy()[i], P.last_frame.to_numpy()[i])]
    P["slow"] = low < SLOW; P["LB"] = P.position == "LB"; P["finished"] = ~P["last"]
    if sample: u = P[["player", "position"]].drop_duplicates("player"); rng = np.random.default_rng(7); some = np.concatenate([rng.permutation(np.sort(z.player))[:-(-len(z) // 3)] for _, z in u.groupby("position")]); P = P[P.player.isin(some)].reset_index(drop=True)
    return P


def arrays(P):
    return {"V": P[["amount", "slope"]].to_numpy(float), "g": P.position.to_numpy().astype(str), "side": (P.data == "combine").to_numpy().astype(int), "player": P.player.to_numpy()}


def w_make(a):
    """key, version, rows (None = all)."""
    key, v, m = a; m = slice(None) if m is None else np.unpackbits(m, count=len(D["V"])).astype(bool); return key, v, K.make(v, D["V"][m], D["g"][m], D["side"][m])


bits = lambda m: np.packbits(m)


def subset(P, k):
    return np.ones(len(P), bool) if k == 0 else ~P.start.to_numpy() if k == 1 else ~P.slow.to_numpy() if k == 2 else ~(P.start | P.slow).to_numpy()


# ---------------------------------------------------------------- noise
def noise_tables(F, save):
    O, L = [], []; V = F[["amount", "slope"]].to_numpy(float)
    for w in SIDES:
        m = (F.data == w).to_numpy(); e = even(F.position[m].to_numpy().astype(str)); s, a = V[m, 1], V[m, 0]
        for n in NOISE:
            N = np.abs(F.loc[m, [f"n_amount_{n}", f"n_slope_{n}"]].to_numpy(float)); ok = np.isfinite(N).all(1); da, ds = np.abs(N[:, 0] - a), np.abs(N[:, 1] - s); fac = np.exp(np.abs(np.log(np.maximum(N[:, 1], .1) / np.maximum(s, .1)))); q = lambda x, k, i: np.quantile(x[i & ok], k, weights=e[i & ok], method="inverted_cdf"); pc = lambda b, i=slice(None): 100 * np.average(b[ok & i] if not isinstance(i, slice) else b[ok], weights=e[ok & i] if not isinstance(i, slice) else e[ok]); al = np.ones(len(s), bool)
            by = {"all": al, "no start or slow": subset(F[m], 3), "slope 0 to 10": s <= 10, "slope 10 to 30": (s > 10) & (s <= 30), "slope 30 to 90": (s > 30) & (s <= 90), "slope 90 to 300": (s > 90) & (s <= 300), "slope over 300": s > 300}
            for g, i in by.items(): O.append({"data": w, "noise": n, "pieces": g, "number": int(i.sum()), "amount moves, °: middle": q(da, .5, i), "90%": q(da, .9, i), "slope moves, deg/s: middle": q(ds, .5, i), "90% ": q(ds, .9, i), "slope moves, factor: middle": q(fac, .5, i), "90%  ": q(fac, .9, i)})
            for x in K.AMOUNTS: L.append({"data": w, "noise": n, "limit": f"amount {x:g}°", "moved farther than the limit, %": pc(da > x), "no start or slow, %": pc(da > x, subset(F[m], 3))})
            for x in K.FACTORS: b = ~K.near(N[:, 1], s, x); L.append({"data": w, "noise": n, "limit": f"slope x{x:g}", "moved farther than the limit, %": pc(b), "no start or slow, %": pc(b, subset(F[m], 3))})
            for x, f in K.PAIRS: b = ~K.fits(N, V[m], x, f); L.append({"data": w, "noise": n, "limit": f"both: {x:g}°, x{f:g}", "moved farther than the limit, %": pc(b), "no start or slow, %": pc(b, subset(F[m], 3))})
    save(O, "noise_moves"); save(L, "noise_against_limits")


# ---------------------------------------------------------------- compare
def w_score(v):
    """Every number of one version."""
    F, V, g, side, pl, half, M, N, noted, VP, fin = (D[k] for k in ("F", "V", "g", "side", "pl", "half", "M", "N", "noted", "VP", "fin")); O, FI, GR, ONE = [], [], [], []; pc = lambda b, w: 100 * np.average(b, weights=w)
    nm = K.name(v); C = M[("full", 0), v]; la, fa, _, _ = K.give(v, VP, C); lab, fit, g1, g2 = K.give(v, V, C); assert np.array_equal(lab, la[fin]); keep = {n: np.where(noted[n], K.give(v, np.nan_to_num(N[n]), C)[0] == lab, False) for n in NOISE}; hv = {(r, h): K.give(v, V, M[("half", 0, r, h), v]) for r in range(SPLITS) for h in (True, False)}
    w0 = H.weights(g, side); W = np.bincount(lab, w0, len(C)); T = pd.DataFrame({"type": np.arange(1, len(C) + 1), "amount turned, °": C[:, 0], "slope, deg/s": C[:, 1], "share, %": 100 * W}); G = F.groupby(lab); T["pieces"] = G.size(); T["players"] = G.player.nunique(); T["pieces in games"] = np.bincount(lab[side == 0], minlength=len(C)); T["pieces in combine"] = np.bincount(lab[side == 1], minlength=len(C)); T["start pieces, %"] = 100 * G.start.mean(); T["slow pieces, %"] = 100 * G.slow.mean(); T["length, s: middle"] = G.frames.median() / 10; T["fit, %"] = 100 * pd.Series(fit).groupby(lab).mean(); T["used in"] = np.where(T["pieces in games"] == 0, "combine only", np.where(T["pieces in combine"] == 0, "games only", "both"));
    ONE += [{"version": nm} | r for r in T[T["used in"] != "both"].drop(columns=["share, %"]).to_dict("records")]
    for k in range(4):
        m = subset(F, k); w = H.weights(g[m], side[m]); lm = lab[m]; Wm = np.bincount(lm, w, len(C)); here = Wm > 0; z = pd.DataFrame({"l": lm, "p": pl[m], "s": side[m]}); npl = z.groupby("l").p.nunique(); two = z.groupby("l").s.nunique() == 2; row = {"version": nm, "kind": v[0], "amount limit": v[1], "slope limit": v[2], "counted": COUNT[k], "types": int(here.sum()), "hold 90%": K.holding(Wm), "hold 95%": K.holding(Wm, .95), "under 10 players": int((npl < 10).sum()), "their pieces, %": 100 * Wm[npl.index[npl < 10]].sum(), "fit, %": pc(fit[m], w)}
        fr, te = [], []
        for (r, h), x in hv.items(): t = (half[r] != h) & m; te.append([pc(x[1][t & (side == s)], H.weights(g[t & (side == s)], side[t & (side == s)])) for s in (0, 1)]); [fr.append((s, p, 100 * x[1][t & (side == s) & (g == p)].mean())) for s in (0, 1) for p in SIX]
        row |= dict(zip(("unseen players fit, games, %", "unseen players fit, combine, %"), np.mean(te, 0))); fr = pd.DataFrame(fr).groupby([0, 1])[2].mean(); FI += [{"version": nm, "counted": COUNT[k], "data": SIDES[s]} | {p: fr[s, p] for p in SIX} for s in (0, 1)]
        for n in NOISE: mm = noted[n] & m; row[f"keep their type, {n} noise, %"] = pc(keep[n][mm], H.weights(g[mm], side[mm])); row[f"games {n}, %"] = pc(keep[n][mm & (side == 0)], H.weights(g[mm & (side == 0)], side[mm & (side == 0)])); row[f"combine {n}, %"] = pc(keep[n][mm & (side == 1)], H.weights(g[mm & (side == 1)], side[mm & (side == 1)]))
        for x in NEAR: row[f"second type within {x}x, %"] = pc((g2 <= x * g1)[m], w)
        row["halves match"] = np.mean([adjusted_rand_score(hv[r, True][0][m], hv[r, False][0][m]) for r in range(SPLITS)]); row["types in a half"] = np.mean([len(M[("half", 0, r, h), v]) for r in range(SPLITS) for h in (True, False)]); row["used in both, % of types"] = 100 * two.mean(); row["games only"] = int((z.groupby("l").s.max() == 0).sum()); row["combine only"] = int((z.groupby("l").s.min() == 1).sum()); row["pieces in types used by both, %"] = 100 * Wm[two.index[two]].sum(); sl = z.assign(x=F.slow.to_numpy()[m]).groupby("l").x.mean(); row["mostly slow types"] = int((sl > .5).sum()); row["pieces in them, %"] = 100 * Wm[sl.index[sl > .5]].sum(); O.append(row)
        if k:                                           # made again without them
            C2 = M[("full", k), v]; l2, f2, a1, a2 = K.give(v, V[m], C2); W2 = np.bincount(l2, w, len(C2)); np2 = pd.Series(pl[m]).groupby(l2).nunique(); h2 = {(r, h): K.give(v, V[m], M[("half", k, r, h), v]) for r in range(SPLITS) for h in (True, False)}; te = [[pc(x[1][t & (side[m] == s)], H.weights(g[m][t & (side[m] == s)], side[m][t & (side[m] == s)])) for s in (0, 1)] for (r, h), x in h2.items() for t in [half[r][m] != h]]; ks = [pc((K.give(v, np.nan_to_num(N[n]), C2)[0][m] == l2)[noted[n][m]], w[noted[n][m]]) for n in NOISE]; two2 = pd.Series(side[m]).groupby(l2).nunique() == 2
            GR.append({"version": nm, "made": COUNT[k], "types": len(C2), "hold 90%": K.holding(W2), "under 10 players": int((np2 < 10).sum()), "unseen players fit, games, %": np.mean(te, 0)[0], "combine, %": np.mean(te, 0)[1], "keep their type, 0.5x, %": ks[0], "1x, %": ks[1], "second type within 1.25x, %": pc(a2 <= 1.25 * a1, w), "halves match": np.mean([adjusted_rand_score(h2[r, True][0], h2[r, False][0]) for r in range(SPLITS)]), "used in both, % of types": 100 * two2.mean()})
    return v, O, FI, GR, ONE, T, la, fa


def w_same(p):
    """A stopped at (or going on to) B's number of types: does it fit as well?"""
    V, g, side, pl, half, N, noted = (D[k] for k in ("V", "g", "side", "pl", "half", "N", "noted")); v = ("A", *p); w = H.weights(g, side); number = D["B"][p]; C = K.make(v, V, g, side, number=number[0]); lab, fit, g1, g2 = K.give(v, V, C); H2, te = {}, []
    for (r, h), n in zip([(r, h) for r in range(SPLITS) for h in (True, False)], number[1:]): m = half[r] == h; H2[r, h] = x = K.give(v, V, K.make(v, V[m], g[m], side[m], number=n)); te.append([100 * np.average(x[1][~m & (side == s)], weights=H.weights(g[~m & (side == s)], side[~m & (side == s)])) for s in (0, 1)])
    return {"limits": K.name(v)[3:], "types": len(C), "hold 90%": K.holding(np.bincount(lab, w, len(C))), "fit, %": 100 * np.average(fit, weights=w), "unseen players fit, games, %": np.mean(te, 0)[0], "combine, %": np.mean(te, 0)[1]} | {f"keep their type, {n} noise, %": 100 * np.average((K.give(v, np.nan_to_num(N[n]), C)[0] == lab)[noted[n]], weights=w[noted[n]]) for n in NOISE} | {"second type within 1.25x, %": 100 * np.average(g2 <= 1.25 * g1, weights=w), "halves match": np.mean([adjusted_rand_score(H2[r, True][0], H2[r, False][0]) for r in range(SPLITS)])}


def compare(P, od, save, say):
    F = P[P.finished & ~P.LB].reset_index(drop=True); F["row"] = np.flatnonzero(P.finished & ~P.LB); noise_tables(F, save); say(f"{len(P):,} pieces, {len(F):,} finished without LB"); d = arrays(F); V, g, side, pl = d["V"], d["g"], d["side"], d["player"]; al = np.ones(len(F), bool)
    up, one = np.unique(pl, return_index=True); rng = np.random.default_rng(4); half = [np.isin(pl, up[TS.halves(up, g[one], rng)]) for _ in range(SPLITS)]; key = side * 10 ** 9 + F.id.to_numpy(); plays = np.unique(key); jobs = []
    for v in K.VERSIONS:
        jobs += [(("full", k), v, bits(subset(F, k))) for k in range(4)] + [(("half", k, r, h), v, bits(subset(F, k) & (half[r] == h))) for k in range(4) for r in range(SPLITS) for h in (True, False)]
        for z in SIZES:
            for r in range(DRAWS3): jobs.append((("size", z, r), v, bits(np.isin(key, np.random.default_rng([61, r]).permutation(plays)[:int(len(plays) * z)]))))
    with Pool(11, initializer=init, initargs=(d,)) as pool: M = {(k, v): C for k, v, C in pool.imap_unordered(w_make, jobs, chunksize=2)}
    say(f"{len(jobs)} sets of types made"); O, FI, GR, ONE = [], [], [], []; out = P[["data", "id", "player", "position", "piece", "pieces", "first_frame", "last_frame", "amount", "slope", "side"]].copy(); out["length_s"] = P.frames / 10; out["variance"] = P.variance
    for w, c in (("games", "from_his_own_way"), ("combine", "from_his_first_direction")):
        for e in ("start", "end"): out[f"{w}_direction_at_{e}_{c}"] = np.where(P.data == w, P[f"angle_{e}"], np.nan)
    out["is_start_piece"], out["is_slow_piece"], out["cut_off_by_the_end"], out["is_LB"], out["used_to_make_types"] = P.start, P.slow, P["last"], P.LB, P.finished & ~P.LB; VP = P[["amount", "slope"]].to_numpy(float); fin = (P.finished & ~P.LB).to_numpy(); N = {n: np.abs(F[[f"n_amount_{n}", f"n_slope_{n}"]].to_numpy(float)) for n in NOISE}; noted = {n: np.isfinite(N[n]).all(1) for n in NOISE}
    with Pool(9, initializer=init, initargs=(dict(F=F, V=V, g=g, side=side, pl=pl, half=half, M=M, N=N, noted=noted, VP=VP, fin=fin),)) as pool:
        for v, o, fi, gr, one_, T, la, fa in pool.imap(w_score, K.VERSIONS): O += o; FI += fi; GR += gr; ONE += one_; nm = K.name(v); out[f"type {nm}"], out[f"fits {nm}"] = la + 1, fa; save(T, f"versions/{nm.replace(', ', '_').replace('°', 'deg')}/types")
    say("scored")
    with Pool(9, initializer=init, initargs=(dict(V=V, g=g, side=side, pl=pl, half=half, N=N, noted=noted, B={v[1:]: [len(M[k, v]) for k in [("full", 0)] + [("half", 0, r, h) for r in range(SPLITS) for h in (True, False)]] for v in K.VERSIONS if v[0] == "B"}),)) as pool: save(pool.map(w_same, K.PAIRS), "same_number")
    say("A at B's number of types")
    SZ = []
    for v in K.VERSIONS:
        r = {"version": K.name(v)}; r2 = {}
        for z in (*SIZES, 1):
            c = [M[("size", z, i), v] for i in range(DRAWS3)] if z < 1 else [M[("full", 0), v]]; lb = {1 / 8: "an eighth", 1 / 4: "a quarter", 1 / 2: "half", 1: "all"}[z]; r[f"types, {lb}"] = np.mean([len(x) for x in c]); n9 = []
            for i, x in enumerate(c): q = np.isin(key, np.random.default_rng([61, i]).permutation(plays)[:int(len(plays) * z)]) if z < 1 else al; n9.append(K.holding(np.bincount(K.give(v, V[q], x)[0], H.weights(g[q], side[q]), len(x))))
            r2[f"hold 90%, {lb}"] = np.mean(n9)
        SZ.append(r | r2)
    save(O, "compare"); save(FI, "unseen_fit_by_position"); save(GR, "made_again"); save(SZ, "more_pieces"); save(ONE, "one_side_only"); out.to_parquet(od / "pieces_typed.parquet"); L = []
    for v in K.VERSIONS:                                     # last pieces and LB, typed afterward
        n = K.name(v)
        for t, m in (("cut off by the end", out.cut_off_by_the_end & ~out.is_LB), ("LB", out.is_LB & ~out.cut_off_by_the_end)):
            for s in SIDES: q = m & (out.data == s); L.append({"version": n, "typed afterward": t, "data": s, "pieces": int(q.sum()), "fit, %": 100 * out.loc[q, f"fits {n}"].mean()})
    save(L, "typed_afterward"); X = pd.DataFrame(O); print(X[X.counted == COUNT[0]].drop(columns=["kind", "amount limit", "slope limit", "counted"]).round(1).T.to_string()); print(pd.read_csv(od / "noise_against_limits.csv").round(1).to_string()); print(pd.DataFrame(SZ).round(0).to_string()); print(pd.read_csv(od / "same_number.csv").round(2).to_string()); say("done")


# ---------------------------------------------------------------- route and position
Q1, Q2 = "WR route", "position"
REFS = ("path + speed", "+ direction of the path segments", "+ raw angle numbers (all)", "+ raw turning numbers, no direction", "+ raw amount and slope only", "+ direction beside the pieces, no types", "+ raw amount and slope, with direction")
TWO = ("angle types only", "angle types with direction")


def w_fit(a):
    """One fold of one repeat of one set. -> the test plays guessed right."""
    q, s, v, rep, k = a; d = D[q]; c = [d["types"], d["plain"]] + ([d["way"]] if s != REFS[0] else []); an = d["angle"]; turn = ("number of pieces", "slope", "amount turned"); ends = ("angle at start", "angle at end")
    if v is None: use = {REFS[2]: tuple(an), REFS[3]: tuple(n for n in an if n not in ends), REFS[4]: turn, REFS[5]: ends, REFS[6]: turn + ends}.get(s, ())
    else: use = ("number of pieces",) + (ends if s == TWO[1] else ()); L = d["L"]; c.append(U.labels(K.give(v, L.angle[:, [1, 0]], D["made"][q, v, rep, k])[0], L.ai, L.n).astype(np.float32))
    X = np.concatenate(c + [an[n] for n in use], 1).astype(np.float32); f = d["fold"][rep]; tr = f != k; m = LogisticRegression(C=D["C"], max_iter=400, class_weight="balanced" if q == Q2 else None)
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); return a, np.flatnonzero(~tr), m.fit(X[tr], d["y"][tr]).predict(X[~tr]) == d["y"][~tr]


def test(P, od, an, save, say, sample):
    from . import useful_run as UR
    cfg = load_config(); us = an / "turns/useful"; B, Kr, wr, og, oc, ot, LL, rep, _ = UR.load(cfg, us, say, sample); C = json.loads((us / "picked.json").read_text())["strength"]; P = P[P.player.isin(set(B.player) | set(Kr.player)) | (P.LB & (not sample))].reset_index(drop=True); F = P[P.finished & ~P.LB].reset_index(drop=True); d = arrays(F); fz = lambda v: pd.factorize(v)[0]; w = B[wr]; X = {}
    Lg = LL(og); assert len(Lg.angle) == ((P.data == "games") & ~P.LB).sum() and np.allclose(np.sort(Lg.angle[:, 1]), np.sort(P[(P.data == "games") & ~P.LB].amount)); assert Lg.angle[:, 7].mean() == P[(P.data == "games") & ~P.LB].slow.mean()
    for q, L, z, y, g in ((Q1, LL(ot), w, fz(w.route), np.full(len(w), "WR")), (Q2, Lg, B, fz(B.position.to_numpy().astype(str)), B.position.to_numpy().astype(str))): m = UR.make(L, None, None, (0,)); X[q] = {"types": m["types"], "plain": m["plain"], "way": m["way"], "angle": m["angle"][0], "L": L, "y": y, "g": g, "nfl": z.player.to_numpy(), "fold": [A.folds(fz(z.player), g, 100 + r, UR.FOLDS) for r in range(UR.REPS)]}
    jobs = [((q, r, k), v, bits(~np.isin(d["player"], X[q]["nfl"][X[q]["fold"][r] == k]))) for q in X for r in range(UR.REPS) for k in range(UR.FOLDS) for v in K.VERSIONS]
    with Pool(11, initializer=init, initargs=(d,)) as pool: made = {(k[0], v, k[1], k[2]): c for k, v, c in pool.imap_unordered(w_make, jobs, chunksize=2)}
    say(f"types made again for {len(jobs) // 18} folds"); jobs = [(q, s, v, r, k) for q in (Q2, Q1) for s, v in [(s, None) for s in REFS] + [(s, v) for v in K.VERSIONS for s in TWO] for r in range(UR.REPS) for k in range(UR.FOLDS)]; hit = {}
    with Pool(11, initializer=init, initargs=(X | {"made": made, "C": C},)) as pool:
        for (q, s, v, r, k), i, h in pool.imap_unordered(w_fit, jobs, chunksize=1): hit.setdefault((q, s, v), np.zeros((UR.REPS, len(X[q]["y"]))))[r, i] = h
    say(f"{len(jobs)} models"); O = []; rg = lambda x: tuple(np.quantile(x[1:], (.025, .975))); tx = lambda x: "{:+.1f} to {:+.1f}".format(*rg(x)); PO = []
    for q in (Q1, Q2):
        S, by = {}, {}
        for (qq, s, v), h in hit.items():
            if qq == q: g, r, c = UR.score_rows({q: {"x": X[q]}}, q, {"x": h.mean(0)}); W = np.r_[np.ones((1, len(g))), U.redraw(g, UR.DRAWS, np.random.default_rng(8))]; Z = UR.by_draw(g, r, c, W); S[s, v] = Z.mean(1); by[s, v] = dict(zip(pd.unique(g), Z[0]))
        for (s, v), x in S.items():
            row = {"question": q, "set": s, "version": "" if v is None else K.name(v), "score, %": x[0], "95% range": "{:.1f} to {:.1f}".format(*rg(x))}
            for t, b in (("over direction of the path segments", (REFS[1], None)), ("against raw angle numbers (all)", (REFS[2], None)), ("against raw turning numbers, no direction", (REFS[3], None)), ("against raw amount and slope" + (", with direction" if s == TWO[1] else ""), (REFS[6 if s == TWO[1] else 4], None)), ("over direction beside the pieces", (REFS[5], None))):
                if b[0] == s: continue
                if t.startswith("against raw amount"): t = "against raw amount and slope, same direction"
                y = x - S[b]; row[t] = y[0]; row[t + ", range"] = tx(y)
            if v is not None and v[0] == "A": y = x - S[s, ("B", *v[1:])]; row["A minus B"] = y[0]; row["A minus B, range"] = tx(y)
            O.append(row)
            if q == Q2: PO.append({"set": s, "version": row["version"]} | by[s, v])
    save(O, "route_and_position"); save(PO, "position_by_position"); print(pd.DataFrame(O)[["question", "set", "version", "score, %", "95% range", "over direction of the path segments", "over direction of the path segments, range", "against raw angle numbers (all)", "against raw angle numbers (all), range", "A minus B, range"]].round(1).to_string()); say("done")


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); an = out_dir(load_config(), "reports", "angle"); sm = "sample" in sys.argv; od = an / "types" / ("sample" if sm else "."); od.mkdir(parents=True, exist_ok=True)
    def save(t, n): f = od / f"{n}.csv"; f.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(t).to_csv(f, index=False, float_format="%.4f")
    P = load(an, sm and "test" not in sys.argv); test(P, od, an, save, say, sm) if "test" in sys.argv else compare(P, od, save, say)


if __name__ == "__main__":
    main()
