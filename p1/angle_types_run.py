"""Angle layer v1.0, part 2: makes and checks the types of pieces cut by way 3 at the 11.26 degree line (LOG.md, 2026-12-23). Earlier results are only read.

    .venv/bin/python -m p1.angle_types_run       -> out/reports/angle/v1/part2/ (tables and pieces), then p1.angle_types_plots draws and writes the report
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import angle_types as A, cutnoise, data, pathcut as C, pathcut_step3 as S3, pathcut_types as T, speedtypes as Q, typesplit as TS
from .angle_cut import curves
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import group_weights, wquantile
from .pathcut_step4 import N_LAB, NEAR, REPS

SIX, KINDS, NAMES = list(S3.POS), ("finished", "last", "no cuts"), [f"{a:g}° and {b:g} deg/s" for a, b in A.PAIRS]
TINY, MOSTLY, SOME = 10, (50, 80), 20
N = A.N


def init(G):
    global _G
    _G = G


def w_curves(a):
    """One play: path yards per frame, and the noisy curves (same draws as part 1)."""
    t, nm = a; k, s, _ = C.frame_yards(t); k = np.asarray(k); q = np.asarray(t["k"]) >= 0; yd = np.interp(np.arange(q.sum()), k[k >= 0], np.asarray(s)[k >= 0]) if len(k) else np.zeros(q.sum()); out = []
    for m in (.5, 1.):
        c = curves(t["k"], *cutnoise.add_tracking_noise(t["x"], t["y"], nm, m, np.random.default_rng([20261223, t["id"]]))); out.append((c["direction"], c["turned"], c["rate"]))
    return yd, out


def sort_in(Z, X, pair, limit):
    """Closest type of every piece: everything that is saved about it."""
    p = A.PAIRS[pair]; u = A.PAIRS[pair if limit == 1 else 1]; lab, flip, d, l2, d2 = A.assign(A.scale(Z, u), X, 180 / u[0]); a, r, pa, pr = A.gaps(Z, X[lab] * np.repeat(u, N), flip)
    return {"lab": lab, "flip": flip, "a": a, "r": r, "g": np.sqrt(d / N) / limit, "lab2": l2, "g2": np.sqrt(d2 / N) / limit, "fit": (a <= p[0]) & (r <= p[1]), "plain": (pa <= p[0]) & (pr <= p[1])}


def w_make(a):
    """One tree. inA None = all players, else types from each half and how every piece fits them."""
    sc, r, inA = a; Z, w0 = _G["Z"], _G["base"]; u = A.PAIRS[sc]; out = {}; X = A.scale(Z, u); g = _G["g"]
    if inA is None:
        i = np.flatnonzero(w0); S = A.Slicer(X[i], group_weights(g[i]), 180 / u[0])
        for pair, l in A.TREES[sc]:
            c = A.make(S, l); o = sort_in(Z, c, pair, l); o["C"] = c * np.repeat(u, N); o["noisy"] = [np.where(np.isfinite(z).all(1), A.assign(A.scale(np.nan_to_num(z), u), c, 180 / u[0])[0], -1) for z in _G["noisy"]]; out[pair] = o
        return (sc, r), out
    inside = np.isin(_G["player"], inA); S = [A.Slicer(X[(i := np.flatnonzero(w0 & m))], group_weights(g[i]), 180 / u[0], seed=1 + r) for m in (inside, ~inside)]
    for pair, l in A.TREES[sc]:
        q = [(c := A.make(s, l), sort_in(Z, c, pair, l)) for s in S]; f, pl = [np.where(inside, q[1][1][k], q[0][1][k]) for k in ("fit", "plain")]
        out[pair] = {"n": [len(x[0]) for x in q], "other": f, "plain": pl, "match": {k: np.mean([T.together(q[0][1]["lab"][m], q[1][1]["lab"][m]) for p in SIX if (m := w0 & (g == p) & ((_G["kind"] == k) | (k == "all pieces"))).sum() > 1], 0) for k in ("all pieces", *KINDS)}}
    return (sc, r), out


def path_shape(x, y, yd, i0, i1):
    """Same-size path of one piece (20 points evenly by yards), end to the right, the farther side up, % of its length. Also the share of the length lost to bending."""
    v = np.maximum.accumulate(yd[i0:i1 + 1]); g = np.flatnonzero(np.r_[True, np.diff(v) > 0]); at = np.linspace(v[0], v[-1], N); X = np.stack([np.interp(at, v[g], z[i0:i1 + 1][g]) for z in (x, y)], 1); X -= X[0]; L = v[-1] - v[0]; line = np.hypot(*X[-1]); e = X[-1] if line >= .5 else X[np.hypot(*X.T).argmax()]
    t = np.arctan2(e[1], e[0]); X = X @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); X[:, 1] *= -1 if X[np.abs(X[:, 1]).argmax(), 1] < 0 else 1; return np.r_[X[:, 0], X[:, 1]] / L * 100, 100 * (1 - line / L)


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "angle", "v1", "part2"); rep = od.parents[2]; save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f")
    F = pd.read_parquet(rep / "angle/v1/part1/curves_games.parquet"); start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; ids = F.play.to_numpy()[start]; L = np.diff(off); assert len(ids) == 17316 and (np.diff(ids) > 0).all()
    u = data.game_units(cfg).set_index("unit_id").reindex(ids); assert u.nfl_id.notna().all(), "a play is not a development play"; u = u.rename_axis("unit_id"); g, pn = u.pos_group.to_numpy().astype(str), u.nfl_id.to_numpy(); player = pd.factorize(pn)[0]; game = pd.factorize(u.game_id.astype(str) + "_" + u.play_id.astype(str))[0]; route, throw = u.route_ran.to_numpy(object), (u.pass_fi - u.snap_fi).to_numpy(float)
    tr = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); nm = cutnoise.noise_model(cfg)
    # ---- angle with its side: direction turned so his own way is 90, minus 90
    d = F.direction.to_numpy(); a0 = A.wrap(d - 90); bad = [np.maximum.reduceat(np.abs(np.abs(z) - F.angle.to_numpy()), start) for z in (a0, A.wrap(a0 + 180))]; turn = np.where(bad[0] <= bad[1], 0., 180.); assert np.minimum(*bad).max() < 1e-6; signed = A.wrap(a0 + np.repeat(turn, L)); say("plays read")
    with Pool(9) as pool: W = pool.map(w_curves, [(t, nm) for t in tr], chunksize=100)
    yd = np.concatenate([w[0] for w in W]); assert len(yd) == len(F); ns = [[np.concatenate([w[1][m][c] for w in W]) for c in range(3)] for m in (0, 1)]; say("yards and noise")
    # ---- pieces
    cu = pd.read_parquet(rep / "angle/v1/part1/cuts_games.parquet").query("way == 3 and level == 1"); by = {k: np.sort(v.to_numpy()) for k, v in cu.groupby("id").cut_frame}; cuts = [by.get(i, np.zeros(0, int)) for i in ids]; n = np.array([len(c) for c in cuts]); p = np.repeat(np.arange(len(ids)), n + 1); i0 = np.concatenate([np.r_[0, c] for c in cuts]).astype(int); i1 = np.concatenate([np.r_[c, l - 1] for c, l in zip(cuts, L)]).astype(int); a, b = off[p] + i0, off[p] + i1; last = np.r_[p[1:] != p[:-1], True]; kind = np.where(~last, KINDS[0], np.where(n[p] > 0, KINDS[1], KINDS[2])); assert (i1 - i0).min() >= 3
    Z = A.numbers(signed, F.turned.to_numpy(), F.rate.to_numpy(), a, b); assert np.isfinite(Z).all(); noisy = [A.numbers(A.wrap(x - 90 + np.repeat(turn, L)), y, z, a, b) for x, y, z in ns]; raw = F.rate_raw.to_numpy(); count = lambda c: (lambda s: s[b + 1] - s[a])(np.r_[0, np.cumsum(F[c].to_numpy())])
    P = pd.DataFrame({"play": ids[p], "nfl_id": pn[p], "position": g[p], "piece": np.concatenate([np.arange(k + 1) + 1 for k in n]), "kind": kind, "last_piece": last, "used_to_make_types": g[p] != "LB", "start_frame": i0, "end_frame": i1, "frames": i1 - i0, "yards": yd[b] - yd[a], "start_angle": np.abs(signed[a]), "end_angle": np.abs(signed[b]), "start_angle_with_side": signed[a], "end_angle_with_side": signed[b], "total_turning": [np.abs(np.diff(F.turned.to_numpy()[x:y + 1])).sum() for x, y in zip(a, b)], "highest_rate": [raw[x:y + 1].max() for x, y in zip(a, b)], "held_frames": count("held"), "filled_frames": count("filled"), "later_still_frames": count("still")})
    base = P.used_to_make_types.to_numpy(); gp, pl = g[p], player[p]; G = {"Z": Z, "noisy": noisy, "g": gp, "player": pl, "kind": kind, "base": base}; say(f"{len(P):,} pieces: {P.kind.value_counts().to_dict()}")
    up, first = np.unique(player, return_index=True); ug = g[first]; q = ug != "LB"; rng = np.random.default_rng(4); half = [up[q][TS.halves(up[q], ug[q], rng)] for _ in range(REPS)]; full, hv = {}, {k: [] for k in range(3)}
    with Pool(10, initializer=init, initargs=(G,)) as pool:
        for (s, r), o in pool.imap_unordered(w_make, [(s, None, None) for s in A.TREES] + [(s, r, half[r]) for r in range(REPS) for s in A.TREES], chunksize=1):
            if r is None: full |= o; say(f"types: {({NAMES[k]: len(v['C']) for k, v in o.items()})}")
            else: [hv[k].append(v) for k, v in o.items()]
    say("types and halves"); B = S3.Boot(player, g); w6 = np.where(base, 0., 0.); w6[base] = group_weights(gp[base]); GROUP = ("all pieces", *KINDS); sel = {k: base & ((kind == k) | (k == GROUP[0])) for k in GROUP}; ci = lambda x: f"{x[0]:+.1f} ({np.nanquantile(x[1:], .025):+.1f} to {np.nanquantile(x[1:], .975):+.1f})"
    # ---- checks
    CT, OT, TT, MT, RT = [], [], [], [], []
    for k, name in enumerate(NAMES):
        o = full[k]; lab, K = o["lab"], len(o["C"]); h = hv[k]; assert (o["lab2"] >= 0).all()
        D = P[base].assign(lab=lab[base], w=w6[base], out=~o["fit"][base], pl=pl[base]); e = D.groupby("lab"); Y = pd.DataFrame({"type": np.arange(K) + 1, "share_pct": 100 * e.w.sum().reindex(range(K), fill_value=0)}); Y["pieces"] = e.size().reindex(range(K), fill_value=0); Y["players"] = e.pl.nunique().reindex(range(K), fill_value=0)
        for z in KINDS: Y[f"{z}_pct"] = 100 * (D.kind == z).groupby(D.lab).mean().reindex(range(K))
        for z in SIX: Y[f"{z}_pct"] = 100 * (D[D.position == z].groupby("lab").w.sum() / e.w.sum()).reindex(range(K), fill_value=0)
        Y["outside_pct"] = 100 * (D.w * D.out).groupby(D.lab).sum() / e.w.sum()
        for z in ("frames", "yards", "start_angle", "end_angle", "total_turning", "highest_rate"): Y[f"{z}_middle"] = e[z].median().reindex(range(K))
        Y["with_later_stop_pct"] = 100 * (D.later_still_frames > 0).groupby(D.lab).mean(); ga, gr = A.between(o["C"], A.PAIRS[k]); gt = np.hypot(ga / A.PAIRS[k][0], gr / A.PAIRS[k][1]); np.fill_diagonal(gt, np.inf); nb = gt.argmin(1); j = np.arange(K); Y["closest_type"], Y["angle_gap_to_it"], Y["rate_gap_to_it"], Y["gap_together"] = nb + 1, ga[j, nb], gr[j, nb], gt[j, nb]; tag = "_".join(f"{x:g}" for x in A.PAIRS[k]); save(Y, f"types_{tag}"); np.savez_compressed(od / f"types_{tag}.npz", average_curves=o["C"])
        sh = np.sort(Y.share_pct)[::-1]; few = Y.players < TINY; OT.append({"limits": name, "types": K, "types holding 90% of pieces": int(np.searchsorted(np.cumsum(sh), 90) + 1), "largest type, % of pieces": sh[0], "20 most common, % of pieces": sh[:20].sum(), "under 10 players": int(few.sum()), "pieces in those, %": Y.share_pct[few].sum(), "one piece": int((Y.pieces <= 1).sum()), "over 5% outside the limits": int((Y.outside_pct > 5).sum()), "types from half the players: average of 10": np.mean([x for z in h for x in z["n"]])})
        # mostly last or no-cut, next to shuffled labels
        rng = np.random.default_rng(0); kd = D.kind.to_numpy(); lb = D.lab.to_numpy(); cnt = np.bincount(lb, minlength=K)
        def mostly(kk):
            s = {z: np.bincount(lb, kk == z, K) / np.maximum(cnt, 1) * 100 for z in KINDS}; s["last or no cuts"] = s["last"] + s["no cuts"]; return s
        s0, sr = mostly(kd), [mostly(rng.permutation(kd)) for _ in range(20)]
        for z in ("last or no cuts", *KINDS):
            for lim in MOSTLY:
                hit = lambda s, m: int(((s[z] > lim) & (cnt >= m)).sum()); MT.append({"limits": name, "types made up of over": f"{lim}% {z}", "types": hit(s0, 1), "shuffled": np.mean([hit(s, 1) for s in sr]), "of 20 or more pieces": hit(s0, SOME), "shuffled ": np.mean([hit(s, SOME) for s in sr]), "all types of 20 or more pieces": int((cnt >= SOME).sum()), "pieces in them, %": 100 * D.w.to_numpy()[(s0[z] > lim)[lb]].sum(), "among all pieces, %": 100 * np.mean(np.isin(kd, KINDS[1:]) if z == "last or no cuts" else kd == z)})
        E = pd.DataFrame({"player": pl, "own": 100. * o["fit"], "plain own": 100. * o["plain"], "other": 100 * np.mean([z["other"] for z in h], 0), "plain other": 100 * np.mean([z["plain"] for z in h], 0), "k0": np.where(o["noisy"][0] >= 0, 100. * (o["noisy"][0] == lab), np.nan), "k1": np.where(o["noisy"][1] >= 0, 100. * (o["noisy"][1] == lab), np.nan)} | {f"n{c}": 100. * (o["g2"] <= c * o["g"]) for c in NEAR}, index=P.index)
        for z in GROUP:
            m = sel[z]; v = {c: B.mean(E[m], c)["all"][0] for c in E.columns[1:]}; mt = np.mean([x["match"][z] for x in h], 0); ch = 100 * np.mean([np.sum(pd.Series(lab[m & (gp == x)]).value_counts(normalize=True) ** 2) for x in SIX])
            CT.append({"limits": name, "pieces": z, "number": int(m.sum()), "fit, own types, %": v["own"], "fit, other players' types, %": v["other"], "the same with a plain average gap, %": v["plain other"], "same type after 0.5x noise, %": v["k0"], "after 1x, %": v["k1"], "same type by chance, %": ch, "match between halves (1 = same)": mt[0], "pairs kept together by both halves, %": mt[1], "by chance, %": mt[2], "second type within 1.1x, %": v["n1.1"], "within 1.25x, %": v["n1.25"]})
        m = gp == "LB"; CT.append({"limits": name, "pieces": "LB (2 players), all", "number": int(m.sum()), "fit, own types, %": 100 * o["fit"][m].mean()})
        # WR routes
        end = i1 <= np.nan_to_num(throw[p], nan=-1); wr = (gp == "WR") & pd.notna(route[p])
        for z, m in (("finished, ending by the throw", (kind == KINDS[0]) & end), ("finished, all", kind == KINDS[0]), ("last, whole", kind == KINDS[1]), ("no cuts, whole", kind == KINDS[2])):
            m = m & wr; x, at = np.unique(p[m], return_inverse=True); rt = pd.factorize(route[x])[0]; may = (player[x][:, None] != player[x]) & (game[x][:, None] != game[x]); s_, c_ = T.same_route(lab[m], at, may, rt); rng = np.random.default_rng(0); null = [100 * np.nanmean(np.subtract(*T.same_route(lab[m], at, may, rng.permutation(rt)))) for _ in range(N_LAB)]; e_ = pd.DataFrame({"player": player[x][at], "gain": 100 * (s_ - c_)}); ok = np.isfinite(s_)
            RT.append({"limits": name, "WR pieces": z, "number": int(m.sum()), "run past the throw, %": 100 * (~end[m]).mean(), "same type, same route, %": 100 * np.nanmean(s_), "by chance, %": 100 * c_[ok].mean(), "points above chance (95%)": ci(B.mean(e_, "gain")["WR"]), "with shuffled routes": np.mean(null), "pieces with another play of the type, %": 100 * ok.mean()})
        for c, v in (("type", lab + 1), ("angle_gap", o["a"]), ("rate_gap", o["r"]), ("gap_together", o["g"]), ("fits", o["fit"]), ("mirrored", o["flip"]), ("second_type", o["lab2"] + 1), ("second_gap_together", o["g2"])): P[f"{c}_{tag}"] = v
    P.to_parquet(od / "pieces.parquet", index=False); np.savez_compressed(od / "work_curves.npz", Z=Z.astype(np.float32), turn=turn); [save(t, f) for t, f in ((OT, "overview"), (CT, "checks"), (MT, "mostly_last_or_no_cut"), (RT, "routes"))]; say("checks saved")
    # ---- what is left inside the other layers' types, and the other way around
    V = pd.read_parquet(rep / "speed/explore/vectors.parquet"); assert np.array_equal(V.play.to_numpy(), F.play.to_numpy()) and np.array_equal(V.frame.to_numpy(), F.frame.to_numpy()); spd, acc = V.speed.to_numpy(), V.acceleration.to_numpy(); top = np.maximum.reduceat(spd, start); O = []
    f = pd.read_parquet(rep / "path/step5/segment_plays.parquet", columns=["id", "type", "end_frame", "start_frame"]).assign(kind=KINDS[0]); lt = pd.read_parquet(rep / "path/step4/segment_types.parquet", filters=[("method", "==", "C yards"), ("level", "==", "few"), ("limit", "==", .04)]); lt = lt[lt.last_segment & (lt.pos_group != "LB")]; e = f.groupby("id").end_frame.max(); lt = lt.assign(start_frame=lt.id.map(e).fillna(0.), end_frame=L[np.searchsorted(ids, lt.id)] - 1., kind=np.where(lt.id.isin(e.index), KINDS[1], KINDS[2])); pa = pd.concat([f, lt[["id", "type", "start_frame", "end_frame", "kind"]]])
    sp = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet", columns=["side", "play_or_rep", "kind", "start_frame", "end_frame", "type_plain", "position"]).query("side == 'game' and position != 'LB'").rename(columns={"play_or_rep": "id", "type_plain": "type"}); say(f"path segments {pa.kind.value_counts().to_dict()}, speed segments {sp.kind.value_counts().to_dict()}")
    tn = np.r_[0, np.cumsum(np.abs(np.r_[0, np.diff(F.turned.to_numpy())]))]
    def add(where, z, m, what, unit, lab_, Y, g_): a_, b_, c_, d_ = A.left(lab_, Y, group_weights(g_)); O.append({"inside": where, "pieces": z, "number": len(lab_), "what": what, "unit": unit, "typical spread in all": c_, "inside the types": d_, "left inside, % of the variation": a_, "with shuffled types, %": b_})
    for where, t in (("181 path types", pa), ("156 speed types", sp)):
        i = np.searchsorted(ids, t.id); assert (ids[i] == t.id).all(); x, y = [off[i] + np.floor(t[c].to_numpy(float) + .5).astype(int) for c in ("start_frame", "end_frame")]; assert (y < off[i + 1]).all(); okk = y > x; q = A.numbers(signed, F.turned.to_numpy(), F.rate.to_numpy(), x[okk], y[okk]); tot = (tn[y + 1] - tn[x + 1])[okk]; lab_, kd, g_ = t.type.to_numpy()[okk], t.kind.to_numpy()[okk], g[i][okk]
        if (~okk).any(): say(f"{where}: {(~okk).sum()} segments under 1 frame left out")
        for z in KINDS:
            m = kd == z
            for what, unit, Y in (("angle", "°", np.abs(q[:, :N])), ("rate", "deg/s", q[:, N:]), ("total turning", "°", tot)): add(where, z, m, what, unit, lab_[m], Y[m], g_[m])
    x_, y_ = F.x.to_numpy(), F.y.to_numpy(); long = P.yards.to_numpy() >= 1; SH, bend = np.full((len(P), 2 * N), np.nan), np.full(len(P), np.nan)
    for j in np.flatnonzero(long & base): SH[j], bend[j] = path_shape(x_[off[p[j]]:off[p[j] + 1]], y_[off[p[j]]:off[p[j] + 1]], yd[off[p[j]]:off[p[j] + 1]], i0[j], i1[j])
    cs, ca = 100 * Q.stretch(spd, a, b) / top[p][:, None], Q.stretch(acc, a, b)
    for k, name in enumerate(NAMES):
        for z in KINDS:
            for what, unit, Y, m in (("path shape", "% of length", SH, long), ("length", "yd", P.yards.to_numpy(), long), ("length lost to bending", "%", bend, long), ("speed", "% of his max", cs, True), ("acceleration", "yd/s²", ca, True)): m = m & sel[z]; add(f"{len(full[k]['C'])} angle types ({name})", z, m, what, unit, full[k]["lab"][m], Y[m], gp[m])
    save(O, "overlap"); m = base & ~long; save([{"pieces": z, "number": int((s := sel[z]).sum()), "under 1 yd": int((s & ~long).sum()), "frames, middle": float(wquantile(P.frames.to_numpy(float)[s], group_weights(gp[s]), [.5])[0]), "yards, middle": float(wquantile(P.yards.to_numpy()[s], group_weights(gp[s]), [.5])[0]), "total turning, middle": float(wquantile(P.total_turning.to_numpy()[s], group_weights(gp[s]), [.5])[0]), "with frames held at the snap, %": 100 * w6[s & (P.held_frames.to_numpy() > 0)].sum() / w6[s].sum(), "with a later stop, %": 100 * w6[s & (P.later_still_frames.to_numpy() > 0)].sum() / w6[s].sum()} for z in GROUP], "pieces_by_kind"); say("done")


if __name__ == "__main__":
    main()
