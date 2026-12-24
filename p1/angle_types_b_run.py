"""Angle layer v1.0, part 2b: makes and checks the simpler types on part 2's pieces (LOG.md, 2026-12-23). Earlier results are only read.

    .venv/bin/python -m p1.angle_types_b_run       -> out/reports/angle/v1/part2b/ (tables and pieces), then p1.angle_types_b_plots draws and writes the report
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import angle_types_b as B, cutnoise, data, pathcut_step3 as S3, pathcut_types as T, speedtypes as Q, typesplit as TS
from .angle_types import left, numbers, wrap
from .angle_types_run import KINDS, SIX, path_shape, w_curves
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import group_weights
from .pathcut_step4 import N_LAB, NEAR, REPS

N, SETS, GROUP = B.N, ("finished pieces only", "all pieces"), ("all pieces", *KINDS)
TREES = {f"A{k + 1}": (B.space_a(l), [(f"A{k + 1}", 1.0)]) for k, l in enumerate(B.A_LIMITS)} | {"B": (B.space_b(B.B_LIMITS[0]), [(f"B{k + 1}", l / B.B_LIMITS[0]) for k, l in enumerate(B.B_LIMITS)])}
SPACE = {v: (sp, l) for sp, ls in TREES.values() for v, l in ls}
NAME = {f"A{k + 1}": f"A: {a:g}°, {b:g}°, {c:g}x" for k, (a, b, c) in enumerate(B.A_LIMITS)} | {f"B{k + 1}": f"B: {l:g}°" for k, l in enumerate(B.B_LIMITS)}
SIZES, DRAWS, TINY = (2000, 4000, 8000, 16000), 3, 10
PEAK = ([-1, 45, 90, 180, 360, 1e9], ["up to 45", "45 to 90", "90 to 180", "180 to 360", "over 360"])


def init(G):
    global _G
    _G = G


def sort_in(X, C, v):
    sp, l = SPACE[v]; lab, flip, d, l2, d2 = B.assign(X, C, sp.kind, sp.half); g = sp.gaps(X, C[lab], flip); n = np.sqrt((sp.group == 0).sum()) * l; return {"lab": lab, "flip": flip, "gaps": g, "g": np.sqrt(d) / n, "lab2": l2, "g2": np.sqrt(d2) / n, "fit": g.max(1) <= l}


def w_tree(a):
    """One tree: all players' types (r None), or both halves'."""
    t, s, r, inA = a; sp, ls = TREES[t]; m = _G["made"][s]; g = _G["g"]; X = sp.scale(_G["Y"][t[0]]); out = {}; S = lambda i, seed: B.Slicer(X[i], group_weights(g[i]), sp, seed)
    if r is None:
        one = S(np.flatnonzero(m), 0)
        for v, l in ls:
            C = B.make(one, l); out[v] = sort_in(X, C, v) | {"C": sp.real(C), "noisy": [np.where((k := np.isfinite(y).all(1)), B.assign(sp.scale(np.nan_to_num(y)), C, sp.kind, sp.half)[0], -1) for y in _G["noisy"][t[0]]]}
        return (s, r), out
    inside = np.isin(_G["player"], inA); two = [S(np.flatnonzero(m & q), 1 + r) for q in (inside, ~inside)]
    for v, l in ls:
        q = [sort_in(X, B.make(x, l), v) for x in two]; out[v] = {"n": [int(x["lab"].max()) + 1 for x in q], "other": np.where(inside, q[1]["fit"], q[0]["fit"]), "match": {k: np.mean([T.together(q[0]["lab"][z], q[1]["lab"][z]) for p in SIX if (z := (g == p) & (m if k == GROUP[0] else _G["kind"] == k)).sum() > 1], 0) for k in GROUP}}
    return (s, r), out


def w_size(a):
    """Types from fewer pieces. Smaller draws lie inside the bigger ones."""
    t, s, n, d = a; sp, ls = TREES[t]; i = np.flatnonzero(_G["made"][s]); i = np.sort(np.random.default_rng([1, d]).permutation(i)[:n]) if n else i; X = sp.scale(_G["Y"][t[0]][i]); w = group_weights(_G["g"][i]); S = B.Slicer(X, w, sp); out = []
    for v, l in ls:
        lab = B.assign(X, C := B.make(S, l), sp.kind, sp.half)[0]; W = np.sort(np.bincount(lab, w, len(C)))[::-1]; k = pd.Series(_G["player"][i]).groupby(lab).nunique(); out.append({"set": v, "made from": SETS[s], "pieces": len(i), "draw": d, "types": len(C), "of 10 or more players": int((k >= TINY).sum()), "holding 90%": int(np.searchsorted(np.cumsum(W), .9) + 1)})
    return out


def mean6(v, g, m):
    """Average with positions counted equally."""
    m = m & np.isfinite(v); return np.mean([v[m & (g == p)].mean() for p in SIX if (m & (g == p)).any()])


def w_check(a):
    """Every check of one set of types."""
    v, s, o, h = a; G = _G; g, kd, made, pl = G["g"], G["kind"], G["made"][s], G["player"]; lab, C = o["lab"], o["C"]; K = len(C); P = G["P"]; stay = [np.where(z >= 0, 100. * (z == lab), np.nan) for z in o["noisy"]]; head = {"set": v, "limits": NAME[v], "made from": SETS[s]}; sp, l = SPACE[v]; R_ = {}
    w = np.zeros(len(g)); w[made] = group_weights(g[made]); D = P[made].assign(lab=lab[made], w=w[made], out=~o["fit"][made], pl=pl[made]); e = D.groupby("lab"); full = range(K); Y = pd.DataFrame({"type": np.arange(K) + 1, "share_pct": 100 * e.w.sum().reindex(full, fill_value=0), "pieces": e.size().reindex(full, fill_value=0), "players": e.pl.nunique().reindex(full, fill_value=0)})
    for z in KINDS: Y[f"{z}_pct"] = 100 * (D.kind == z).groupby(D.lab).mean().reindex(full)
    for z in SIX: Y[f"{z}_pct"] = 100 * (D[D.position == z].groupby("lab").w.sum() / e.w.sum()).reindex(full, fill_value=0)
    Y["outside_pct"] = 100 * (D.w * D.out).groupby(D.lab).sum() / e.w.sum()
    if v[0] == "A": Y["average_start_angle"], Y["average_turn"], Y["average_highest_rate"] = C[:, 0], C[:, 1], np.exp(C[:, 2])
    for z in ("frames", "yards", "highest_rate", "fastest_at_pct", "speed_at_fastest"): Y[f"{z}_middle"] = e[z].median().reindex(full)
    Y["with_later_stop_pct"] = 100 * e.has_later_stop.mean().reindex(full); sh = np.sort(Y.share_pct)[::-1]; few = Y.players < TINY; R_["types"] = Y
    R_["overview"] = [head | {"types": K, "types holding 90% of pieces": int(np.searchsorted(np.cumsum(sh), 90) + 1), "largest type, % of pieces": sh[0], "20 most common, % of pieces": sh[:20].sum(), "under 10 players": int(few.sum()), "pieces in those, %": Y.share_pct[few].sum(), "one piece": int((Y.pieces <= 1).sum()), "over 5% outside the limits": int((Y.outside_pct > 5).sum()), "types from half the players: average of 10": np.mean([x for z in h for x in z["n"]])}]
    oth = 100 * np.mean([z["other"] for z in h], 0); ch = []; CT = R_["checks"] = []
    for z in GROUP:
        m = made if z == GROUP[0] else kd == z; mt = np.mean([x["match"][z] for x in h], 0); ch = 100 * np.mean([np.sum(pd.Series(lab[m & (g == x)]).value_counts(normalize=True) ** 2) for x in SIX]); a6 = lambda y: mean6(np.asarray(y, float), g, m)
        if s == 0 and z == GROUP[0]: continue                # the same rows as finished
        CT.append(head | {"pieces": z, "typed afterward": "yes" if not made[m].any() else "", "number": int(m.sum()), "fit, own types, %": a6(100 * o["fit"]), "fit, other players' types, %": a6(oth), "same type after 0.5x noise, %": a6(stay[0]), "after 1x, %": a6(stay[1]), "same type by chance, %": ch, "match between halves (1 = same)": mt[0], "pairs kept together by both halves, %": mt[1], "by chance, %": mt[2], **{f"second type within {c}x, %": a6(100 * (o["g2"] <= c * o["g"])) for c in NEAR}})
    size = np.bincount(lab[made], minlength=K); R_["by_highest_rate"] = [head | {"highest rate, deg/s": z, "pieces": int((m := made & (G["peak"] == z)).sum()), "pieces, %": 100 * m.sum() / made.sum(), "types they are in": len(np.unique(lab[m])), "in types under 5 pieces, %": 100 * (size[lab[m]] < 5).mean(), "fit, other players' types, %": oth[m].mean(), "same type after 0.5x noise, %": np.nanmean(stay[0][m])} for z in PEAK[1]]
    R_["by_later_stop"] = [head | {"later standing-still stretch": n, "pieces": int((m := made & (P.has_later_stop.to_numpy() == q)).sum()), "types they are in": len(np.unique(lab[m])), "fit, other players' types, %": oth[m].mean(), "same type after 0.5x noise, %": np.nanmean(stay[0][m])} for n, q in (("yes", True), ("no", False))]
    R_["mostly"] = []
    if s:
        k_, lb, cnt, rng = kd[made], lab[made], np.maximum(size, 1), np.random.default_rng(0)
        def mostly(x): q = {z: np.bincount(lb, x == z, K) / cnt * 100 for z in KINDS}; return q | {"last or no cuts": q["last"] + q["no cuts"]}
        s0, sr = mostly(k_), [mostly(rng.permutation(k_)) for _ in range(20)]
        for z in ("last or no cuts", *KINDS):
            for lim in (50, 80): hit = lambda q, m: int(((q[z] > lim) & (size >= m)).sum()); R_["mostly"].append(head | {"types made up of over": f"{lim}% {z}", "types": hit(s0, 1), "shuffled": np.mean([hit(q, 1) for q in sr]), "of 20 or more pieces": hit(s0, 20), "shuffled ": np.mean([hit(q, 20) for q in sr]), "all types of 20 or more pieces": int((size >= 20).sum()), "pieces in them, %": 100 * w[made][(s0[z] > lim)[lb]].sum()})
    r = G["route"]; bo = S3.Boot(r["player"], r["g"]); R_["routes"] = []; ci = lambda x: f"{x[0]:+.1f} ({np.nanquantile(x[1:], .025):+.1f} to {np.nanquantile(x[1:], .975):+.1f})"
    for z, m in (("finished, ending by the throw", (kd == KINDS[0]) & r["by_throw"]), ("finished, all", kd == KINDS[0]), ("last, whole", kd == KINDS[1]), ("no cuts, whole", kd == KINDS[2])):
        m = m & r["wr"]; x, at = np.unique(r["p"][m], return_inverse=True); rt = pd.factorize(r["route"][x])[0]; may = (r["player"][x][:, None] != r["player"][x]) & (r["game"][x][:, None] != r["game"][x]); a_, c_ = T.same_route(lab[m], at, may, rt); rng = np.random.default_rng(0); null = [100 * np.nanmean(np.subtract(*T.same_route(lab[m], at, may, rng.permutation(rt)))) for _ in range(N_LAB)]; ok = np.isfinite(a_)
        R_["routes"].append(head | {"WR pieces": z, "typed afterward": "yes" if not made[m].any() else "", "number": int(m.sum()), "run past the throw, %": 100 * (~r["by_throw"][m]).mean(), "same type, same route, %": 100 * np.nanmean(a_), "by chance, %": 100 * c_[ok].mean(), "points above chance (95%)": ci(bo.mean(pd.DataFrame({"player": r["player"][x][at], "gain": 100 * (a_ - c_)}), "gain")["WR"]), "with shuffled routes": np.mean(null), "pieces with another play of the type, %": 100 * ok.mean()})
    R_["left_inside"], R_["rate_inside"] = [], []; long = G["long"]
    for z in KINDS if s else KINDS[:1]:
        for what, unit, y, need in (("path shape", "% of length", G["shape"], long), ("length", "yd", P.yards.to_numpy(), long), ("length lost to bending", "%", G["bend"], long), ("speed", "% of his max", G["speed"], True), ("acceleration", "yd/s²", G["acc"], True)):
            m = (kd == z) & need; a_, b_, c_, d_ = left(lab[m], y[m], group_weights(g[m])); R_["left_inside"].append(head | {"pieces": z, "number": int(m.sum()), "what": what, "unit": unit, "typical spread in all": c_, "inside the types": d_, "left inside, % of the variation": a_, "with shuffled types, %": b_})
        m = kd == z; lr = B.log_rate(P.highest_rate.to_numpy()); a_, b_, c_, d_ = left(lab[m], lr[m], group_weights(g[m])); W = np.bincount(lab[m], w[m], K); av = np.bincount(lab[m], w[m] * lr[m], K) / np.where(W > 0, W, 1); gap = np.abs(lr[m] - av[lab[m]]); big = size[lab[m]] >= 20
        q = pd.Series(np.exp(lr[m])).groupby(lab[m]).agg([lambda x: x.quantile(.9) / x.quantile(.1), "size"]); q = q[q["size"] >= 20].iloc[:, 0]; R_["rate_inside"].append(head | {"pieces": z, "typical ratio to the average, all pieces": np.exp(c_), "inside a type": np.exp(d_), "left inside, % of the variation": a_, "with shuffled types, %": b_, **{f"within {c:g}x of the type's average, %": 100 * np.average(gap[big] <= np.log(c), weights=w[m][big]) for c in (1.35, 1.5, 1.75)}, "90% point / 10% point, middle type of 20 or more pieces": q.median(), "largest": q.max()})
    return (s, v), R_


def rebuilt(P, Z, Y, g):
    """A: the angle curve from the three numbers against the real one, with an even turn beside it."""
    a = (P.start_with_side.to_numpy(), P.turn_with_side.to_numpy()); real = lambda q: np.abs(wrap(q - Z[:, :N])); G_ = {"one hump, saved time": real(B.rebuild(*a, np.exp(Y[:, 2]), P.fastest_at_pct.to_numpy() / 100, P.frames.to_numpy())), "one hump, always in the middle": real(B.rebuild(*a, np.exp(Y[:, 2]), np.full(len(P), .5), P.frames.to_numpy())), "even turn (no rate, no time)": real(B.even(*a)), "start angle only": real(np.repeat(a[0][:, None], N, 1))}
    G_ = {k: np.sqrt((v ** 2).mean(1)) for k, v in G_.items()}; sudden = (P.highest_rate >= 180) & (P.turn_with_side.abs() >= 45); rows = []
    for what, m in [("all pieces", np.ones(len(P), bool))] + [(z, (P.kind == z).to_numpy()) for z in KINDS] + [(f"highest rate {z} deg/s", (P.peak == z).to_numpy()) for z in PEAK[1]] + [("sudden turns", sudden.to_numpy()), ("with a later standing-still stretch", P.has_later_stop.to_numpy()), ("without one", ~P.has_later_stop.to_numpy())]:
        w = group_weights(g[m]); q = lambda x, z: np.quantile(x[m], z, weights=w, method="inverted_cdf"); rows += [{"pieces": what, "number": int(m.sum()), "rebuilt with": k, "gap, °: middle": q(x, .5), "90% under": q(x, .9), **{f"within {l:g}°, %": 100 * w @ (x[m] <= l) for l in B.B_LIMITS}} for k, x in G_.items()]
    return rows, G_["one hump, saved time"]


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "angle", "v1", "part2b"); v1 = od.parent; rep = od.parents[2]; save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f")
    F = pd.read_parquet(v1 / "part1/curves_games.parquet"); start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; ids = F.play.to_numpy()[start]; L = np.diff(off); P = pd.read_parquet(v1 / "part2/pieces.parquet", columns=["play", "nfl_id", "position", "piece", "kind", "used_to_make_types", "start_frame", "end_frame", "frames", "yards", "start_angle_with_side", "total_turning", "highest_rate", "held_frames", "filled_frames", "later_still_frames"]); K2 = np.load(v1 / "part2/work_curves.npz"); keep = P.used_to_make_types.to_numpy(); turn = np.repeat(K2["turn"], L); P = P[keep].drop(columns="used_to_make_types").reset_index(drop=True); Z = K2["Z"][keep].astype(float)
    u = data.game_units(cfg).set_index("unit_id").reindex(ids); assert u.nfl_id.notna().all(), "a play is not a development play"; tr = data.game_trajectories(u.rename_axis("unit_id").reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); nm = cutnoise.noise_model(cfg); gu, pn = u.pos_group.to_numpy().astype(str), u.nfl_id.to_numpy(); player = pd.factorize(pn)[0]; game = pd.factorize(u.game_id.astype(str) + "_" + u.play_id.astype(str))[0]
    with Pool(9) as pool: W = pool.map(w_curves, [(t, nm) for t in tr], chunksize=100)
    yd = np.concatenate([w[0] for w in W]); p = np.searchsorted(ids, P.play); a, b = off[p] + P.start_frame.to_numpy(), off[p] + P.end_frame.to_numpy(); say("pieces and noise")
    # ---- the numbers of every piece
    side = lambda d: wrap(d - 90 + turn); YA = B.three(side(F.direction.to_numpy()), F.turned.to_numpy(), F.rate.to_numpy(), a, b); YB = Z[:, :N]; assert np.abs(wrap(YA[:, 0] - P.start_angle_with_side)).max() < 1e-6 and np.abs(wrap(YA[:, 0] + YA[:, 1] - YB[:, -1])).max() < 1e-3
    noisy = {"A": [], "B": []}
    for m in (0, 1): d, t, r = (np.concatenate([w[1][m][c] for w in W]) for c in range(3)); noisy["A"].append(B.three(side(d), t, r, a, b)); noisy["B"].append(numbers(side(d), t, r, a, b)[:, :N]); say(f"noise {m}: {int((~np.isfinite(noisy['A'][m]).all(1) | ~np.isfinite(noisy['B'][m]).all(1)).sum())} pieces with no direction, left out of the noise check")
    raw, sp = F.rate_raw.to_numpy(), F.speed.to_numpy(); at = np.array([x + int(np.argmax(raw[x:y + 1])) for x, y in zip(a, b)]); P = P.rename(columns={"start_angle_with_side": "start_with_side"}).assign(turn_with_side=YA[:, 1], highest_rate_topped=np.minimum(P.highest_rate, B.TOP), fastest_at_pct=100 * (at - a) / (b - a), speed_at_fastest=sp[at], has_later_stop=P.later_still_frames > 0); P["peak"] = pd.cut(P.highest_rate, PEAK[0], labels=PEAK[1]).astype(str); g, kind = P.position.to_numpy().astype(str), P.kind.to_numpy().astype(str); assert np.allclose(P.highest_rate, raw[at])
    rows, gap = rebuilt(P, Z, YA, g); save(rows, "rebuilt_from_three_numbers"); P["rebuilt_gap"] = gap; say("rebuilt curves")
    # ---- what the overlap needs
    V = pd.read_parquet(rep / "speed/explore/vectors.parquet"); assert np.array_equal(V.play.to_numpy(), F.play.to_numpy()); top = np.maximum.reduceat(V.speed.to_numpy(), start); long = P.yards.to_numpy() >= 1; SH, bend = np.full((len(P), 2 * N), np.nan), np.full(len(P), np.nan); x_, y_ = F.x.to_numpy(), F.y.to_numpy()
    for j in np.flatnonzero(long): q = slice(off[p[j]], off[p[j] + 1]); SH[j], bend[j] = path_shape(x_[q], y_[q], yd[q], a[j] - off[p[j]], b[j] - off[p[j]])
    route, throw = u.route_ran.to_numpy(object), (u.pass_fi - u.snap_fi).to_numpy(float); G = {"Y": {"A": YA, "B": YB}, "noisy": noisy, "g": g, "kind": kind, "player": player[p], "made": [kind == KINDS[0], np.ones(len(P), bool)], "P": P, "peak": P.peak.to_numpy(), "shape": SH, "bend": bend, "long": long, "speed": 100 * Q.stretch(V.speed.to_numpy(), a, b) / top[p][:, None], "acc": Q.stretch(V.acceleration.to_numpy(), a, b), "route": {"p": p, "player": player, "g": gu, "game": game, "route": route, "wr": (g == "WR") & pd.notna(route[p]), "by_throw": P.end_frame.to_numpy() <= np.nan_to_num(throw[p], nan=-1)}}
    up, first = np.unique(player, return_index=True); ug = gu[first]; q = ug != "LB"; rng = np.random.default_rng(4); half = [up[q][TS.halves(up[q], ug[q], rng)] for _ in range(REPS)]; full, hv, out = {}, {}, {}; say("making types")
    with Pool(10, initializer=init, initargs=(G,)) as pool:
        big = pool.map_async(w_size, [(t, s, n, d) for n in SIZES[::-1] for t in ("B", "A1", "A2", "A3") for s in (1, 0) for d in range(DRAWS)] + [(t, s, 0, 0) for t in TREES for s in (0, 1)], chunksize=1)
        for (s, r), o in pool.imap_unordered(w_tree, [(t, s, None, None) for t in ("B", "A1", "A2", "A3") for s in (1, 0)] + [(t, s, r, half[r]) for t in ("B", "A1", "A2", "A3") for s in (1, 0) for r in range(REPS)], chunksize=1):
            for v, x in o.items():
                if r is None: full[s, v] = x
                else: hv.setdefault((s, v), []).append(x)
        say(f"types: {({f'{v} {s}': len(full[s, v]['C']) for s in (0, 1) for v in NAME})}"); out = dict(pool.imap_unordered(w_check, [(v, s, full[s, v], hv[s, v]) for s in (0, 1) for v in NAME], chunksize=1)); say("checks"); size = pd.DataFrame(sum(big.get(), [])); say("types from fewer pieces")
    order = [(s, v) for s in (0, 1) for v in NAME]; [save(sum([out[k][t] for k in order], []), t) for t in ("overview", "checks", "by_highest_rate", "by_later_stop", "mostly", "routes", "left_inside")]; save(sum([out[k]["rate_inside"] for k in order if k[1][0] == "B"], []), "rate_inside")
    size["asked"] = np.where((size.pieces == 16850) | (size.pieces == len(P)), 0, size.pieces); c = size.groupby(["set", "made from", "pieces"], as_index=False)[["types", "of 10 or more players", "holding 90%"]].mean(); assert all((c[(c.set == v) & (c["made from"] == SETS[s])].sort_values("pieces").types.iloc[-1]) == len(full[s, v]["C"]) for s, v in order); c["limits"] = c.set.map(NAME); save(c, "types_by_number_of_pieces"); save(size.drop(columns="asked"), "types_by_number_of_pieces_every_draw")
    curves = {}
    for s, v in order:
        o = full[s, v]; tag = f"{v}_{'all' if s else 'finished'}"; save(out[s, v]["types"], f"types_{tag}"); curves[tag] = o["C"]; P[f"type_{tag}"], P[f"gap_together_{tag}"], P[f"fits_{tag}"], P[f"mirrored_{tag}"], P[f"second_type_{tag}"], P[f"second_gap_together_{tag}"] = o["lab"] + 1, o["g"], o["fit"], o["flip"], o["lab2"] + 1, o["g2"]
    np.savez_compressed(od / "averages.npz", **curves); P.to_parquet(od / "pieces.parquet", index=False)
    # ---- what is left of the three numbers inside the other layers' types (their finished segments, as in part 2)
    O = []; f = pd.read_parquet(rep / "path/step5/segment_plays.parquet", columns=["id", "type", "start_frame", "end_frame"]); z = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet", columns=["side", "play_or_rep", "kind", "start_frame", "end_frame", "type_plain", "position"]).query("side == 'game' and position != 'LB' and kind == 'finished'").rename(columns={"play_or_rep": "id", "type_plain": "type"})
    for where, t in (("181 path types", f), ("156 speed types", z)):
        i = np.searchsorted(ids, t.id); x, y = [off[i] + np.floor(t[c].to_numpy(float) + .5).astype(int) for c in ("start_frame", "end_frame")]; q = B.three(side(F.direction.to_numpy()), F.turned.to_numpy(), F.rate.to_numpy(), x, y); w = group_weights(gu[i])
        for what, unit, col in (("start angle, 0 to 180", "°", np.abs(q[:, 0])), ("amount turned, no side", "°", np.abs(q[:, 1])), ("highest rate", "log", q[:, 2])): a_, b_, c_, d_ = left(t.type.to_numpy(), col, w); O.append({"inside": where, "number": len(t), "what": what, "unit": unit, "typical spread in all": c_, "inside the types": d_, "left inside, % of the variation": a_, "with shuffled types, %": b_})
    save(O, "left_inside_path_and_speed_types"); say("done")


if __name__ == "__main__":
    main()
