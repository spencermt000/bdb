"""Angle layer: is B just path? Labels, splits and predictions on the same stretches (LOG.md, 2026-12-23). Earlier results are only read.

    .venv/bin/python -m p1.angle_path_run       -> out/reports/angle/v1/against_path/, then p1.angle_path_plots draws and writes the report
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import angle_path as A, angle_types_b as B, data, pathcut as C, pathcut_step3 as S3, pathcut_types as T, speedtypes as Q
from .angle_types import wrap
from .angle_types_run import KINDS, SIX
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import group_weights, wquantile

SETS = ("B's pieces", "path's segments")
N, FINE, SHUF, SHUF_MI, REPEATS, NPAIR, DRAW, BOOT = 20, 101, 5, 20, 10, 20000, 12, 1000
RATE = np.array([45, 90, 180, 360])
SP = B.space_b(30.0)
P1, D6, D12, S1, B1 = "path type", "direction", "direction against the bend", "speed type", "B type"
b_type = lambda Z, CB: B.assign(SP.scale(Z), CB, SP.kind, SP.half)[:2]


def init(G):
    global _G
    _G = G


def w_yards(t):
    k, s, _ = C.frame_yards(t); return np.asarray(s)[np.asarray(k) >= 0]


def sets_of(q):
    """Labels used in the predictions: name -> chain from fine to simple."""
    z = np.zeros(len(q["path"]), int); p, d, e, s, b = (q[k] for k in ("path", "d6", "d12", "speed", "b")); pd_, pe = A.join(p, d), A.join(p, e)
    return {"nothing (the average of all)": [z], "direction only": [d, z], P1: [p, z], f"{P1} + {D6}": [pd_, p, z], f"{P1} + {D6} + {S1}": [A.join(p, d, s), pd_, p, z], f"{P1} + {D12}": [pe, p, z], f"{P1} + {D12} + {S1}": [A.join(p, e, s), pe, p, z], B1: [b, z]}


def w_labels(a):
    """1. Overlap of the labels, one set (and one kind of piece)."""
    s, kind = a; q = _G[s]; m = np.ones(len(q["g"]), bool) if kind is None else q["kind"] == kind; g, pl, w = q["g"][m], q["player"][m], group_weights(q["g"][m]); p, b, sp = (np.unique(q[k][m], return_inverse=True)[1] for k in ("path", "b", "speed")); rng = np.random.default_rng(0); head = {"stretches": SETS[s], "kind": kind or "all"}; six = lambda x, y: np.mean([A.share_pairs(x[g == k], y[g == k], pl[g == k]) for k in SIX], 0)
    def mix(x):
        x = x.copy()
        for k in SIX: i = np.flatnonzero(g == k); x[i] = x[rng.permutation(i)]
        return x
    real, sh = six(p, b), np.mean([six(p, mix(b)) for _ in range(SHUF)], 0); pairs = [head | {"number": int(m.sum()), "same path type, also same B type, %": real[0], "shuffled": sh[0], "same B type, also same path type, %": real[1], "shuffled ": sh[1]}]; out = []
    labels = {P1: p, "direction (6 steps)": q["d6"][m], f"{P1} + {D6}": A.join(p, q["d6"][m]), f"{P1} + {D12}": A.join(p, q["d12"][m]), S1: sp, f"{P1} + {D6} + {S1}": A.join(p, q["d6"][m], sp)}
    fold = q["fold"][m]; z = np.zeros(len(p), int)
    for x, y, nx, ny in [(v, b, k, B1) for k, v in labels.items()] + [(b, p, B1, P1)]:
        mi, _, hy = A.shared(x, y, w); e = np.mean([A.shared(x, y[rng.permutation(len(y))], w)[0] for _ in range(SHUF_MI)]); y6 = 100 * w @ A.predict([x, z], fold, w, A.fit_class(y, w))[0]; y0 = 100 * w @ A.predict([z], fold, w, A.fit_class(y, w))[0]; out.append(head | {"from": nx, "to": ny, "different labels": int(x.max()) + 1, "uncertainty taken away, %": 100 * mi / hy, "by shuffled labels, %": 100 * e / hy, "corrected, %": 100 * (mi - e) / (hy - e), "guessed right for other players, %": y6, "always the most common, %": y0})
    return ("pairs", pairs), ("predict_labels", out)


def w_split(a):
    """2. Variation left inside labels, one quantity."""
    s, what = a; q = _G[s]; g = q["g"]; w = group_weights(g); Z = {"whole angle curve": q["curve"], "overall direction": q["dir"][:, None], "turning left, by time": wrap(q["time"]), "turning left, by yards": wrap(q["yards"])}[what]; z = np.zeros(len(g), int); rng = np.random.default_rng(0); rows = []; both = A.join(q["path"], q["speed"]); e0 = w @ A.predict([z], q["fold"], w, A.fit_curves(Z, w))[0]; tot = A.averages(Z, z, 1, w)[1].sum()
    for n, lab, chain in ((P1, q["path"], [q["path"], z]), (S1, q["speed"], [q["speed"], z]), ("both together", both, [both, q["path"], z]), (B1, q["b"], [q["b"], z])):
        lab = np.unique(lab, return_inverse=True)[1]; e, used = A.predict(chain, q["fold"], w, A.fit_curves(Z, w)); rows.append({"stretches": SETS[s], "what": what, "inside": n, "different labels": int(lab.max()) + 1, "typical spread in all, °": np.sqrt(tot), "left inside, %": A.left_curves(Z, lab, w), "shuffled, %": np.mean([A.left_curves(Z, rng.permutation(lab), w) for _ in range(SHUF)]), "left for players not used, %": 100 * w @ e / e0, "too few examples, %": 100 * w @ (used > 0)})
    return ("split", rows),


def w_curve(a):
    """3. The angle curve predicted from one label chain."""
    s, n = a; q = _G[s]; g = q["g"]; w = group_weights(g); ch = sets_of(q)[n]; e, used = A.predict(ch, q["fold"], w, A.fit_curves(q["curve"], w)); gap = np.sqrt(e); W = np.sort(np.bincount(ch[0], w))[::-1]; out = []
    for k in (None, *(KINDS if s == 0 else ())):
        m = np.ones(len(g), bool) if k is None else q["kind"] == k; v = group_weights(g[m]); out.append({"stretches": SETS[s], "kind": k or "all", "predicted from": n, "number": int(m.sum()), "gap, °: middle": wquantile(gap[m], v, [.5])[0], "90% under": wquantile(gap[m], v, [.9])[0], "within 30°, %": 100 * v @ (gap[m] <= 30), "different labels": len(np.unique(ch[0])), "labels holding 90%": int(np.searchsorted(np.cumsum(W), .9) + 1), "fell back to a simpler one, %": 100 * v @ (used[m] > 0), "fell back more than once, %": 100 * v @ (used[m] > 1)})
    return ("curves", out),


def draw_pairs(same, other, g, player, rng, n):
    """Random pairs (different players, same position, positions equal) with the same `same` and, if other is given, a different `other`."""
    I, J = [], []
    for k in SIX:
        i = np.flatnonzero(g == k); i = i[np.argsort(same[i], kind="stable")]; c = np.bincount(same[i], minlength=same.max() + 1).astype(float); st = np.r_[0, np.cumsum(c)].astype(int); p = c * (c - 1); a_, b_, need = [], [], n // len(SIX); tries = 0
        while need > 0 and tries < 200:
            t = rng.choice(len(c), 4 * n // len(SIX), p=p / p.sum()); x, y = i[st[t] + (rng.random(len(t)) * c[t]).astype(int)], i[st[t] + (rng.random(len(t)) * c[t]).astype(int)]; ok = (player[x] != player[y]) & ((other[x] != other[y]) if other is not None else True); x, y = x[ok][:need], y[ok][:need]; a_.append(x); b_.append(y); need -= len(x); tries += 1
        I.append(np.concatenate(a_)); J.append(np.concatenate(b_))
    return np.concatenate(I), np.concatenate(J)


def w_differ(s):
    """4. Pairs that share one label but not the other."""
    q = _G[s]; g, pl, b, p = q["g"], q["player"], q["b"], q["path"]; CB = _G["CB"]; rng = np.random.default_rng([4, s]); i, j = draw_pairs(p, b, g, pl, rng, NPAIR); f = np.where(q["bend"], -1., 1.); D, Y, L = f * q["dir"], f[:, None] * q["yards"], f[:, None] * q["time"]
    own, both = A.swap(D[i], q["clock"][i], D[j], (f[:, None] * q["yards_fine"])[j]); is_ = lambda Z: b_type(Z, CB)[0] == b[i]; back = b_type(wrap(D[j][:, None] + L[j]), CB)[0] == b[j]; assert back.mean() > .999
    d, t, x = is_(wrap(D[i][:, None] + L[j])), is_(own), is_(both); names = {"his direction alone": d & ~t, "his timing alone": t & ~d, "either one": d & t, "only both together": x & ~d & ~t, "neither": ~x & ~d & ~t}; dd = np.abs(wrap(D[i] - D[j])); tt = np.sqrt((wrap(L[i] - L[j]) ** 2).mean(1)); ty = np.sqrt((wrap(Y[i] - Y[j]) ** 2).mean(1)); w = group_weights(g[i]); med = lambda v, m: wquantile(v[m], w[m], [.5])[0]
    w0, w1 = draw_pairs(p, None, g, pl, rng, NPAIR); ab = group_weights(g[w0]) @ (b[w0] != b[w1]); rows = [{"stretches": SETS[s], "same path type, different B type. The B types match after giving": n, "pairs, %": 100 * w @ m, "direction differs by, ° (middle)": med(dd, m), "turning by time differs by": med(tt, m), "turning by yards differs by": med(ty, m)} for n, m in (*names.items(), ("all", np.ones(len(i), bool)))]
    # same path and same B, to know what is normal
    u, v = draw_pairs(A.join(p, b), None, g, pl, rng, NPAIR); wu = group_weights(g[u]); m3 = lambda z: wquantile(z, wu, [.5])[0]; rows.append({"stretches": SETS[s], "same path type, different B type. The B types match after giving": "(beside: same path type and same B type)", "direction differs by, ° (middle)": m3(np.abs(wrap(D[u] - D[v]))), "turning by time differs by": m3(np.sqrt((wrap(L[u] - L[v]) ** 2).mean(1))), "turning by yards differs by": m3(np.sqrt((wrap(Y[u] - Y[v]) ** 2).mean(1)))})
    # same B, different path type: how different are the shapes?
    k, l = draw_pairs(b, p, g, pl, rng, NPAIR); r1, r2 = draw_pairs(np.zeros(len(g), int), None, g, pl, rng, NPAIR); X, C0 = q["shape"], _G["C0"]; rs = []
    for n, (x_, y_) in {"same B type, different path type": (k, l), "same B type, same path type": (u, v), "same path type, different B type": (i, j), "any two": (r1, r2)}.items():
        z = group_weights(g[x_]); e, h = 100 * A.path_gap(X[x_], X[y_]), 100 * A.path_gap(X[x_], X[y_], True); a1, a2 = (100 * A.path_gap(C0[p[x_]], C0[p[y_]], t) for t in (False, True)); rs.append({"stretches": SETS[s], "pairs": n, "shape gap, % of length: middle": wquantile(e, z, [.5])[0], "90% under": wquantile(e, z, [.9])[0], "within 4%, %": 100 * z @ (e <= 4), "within 8%, %": 100 * z @ (e <= 8), "with the best turn: middle": wquantile(h, z, [.5])[0], "within 4%, % ": 100 * z @ (h <= 4), "their path types are apart by: middle": wquantile(a1, z, [.5])[0], "with the best turn: middle ": wquantile(a2, z, [.5])[0]})
    c0, c1 = draw_pairs(b, None, g, pl, rng, NPAIR); ba = group_weights(g[c0]) @ (p[c0] != p[c1]); how = [{"stretches": SETS[s], "same path type: B type differs, %": 100 * ab, "same B type: path type differs, %": 100 * ba}]
    pick = lambda a_, b_: np.stack([a_, b_], 1)[np.random.default_rng([9, s]).choice(len(a_), DRAW, False)].tolist(); return ("why_b_differs", rows), ("shapes_apart", rs), ("how_often", how), ("drawn", {f"{s} path": pick(i, j), f"{s} b": pick(k, l)}), ("drawn_why", {f"{s} path": [[n for n, m in names.items() if m[z]][0] for z in np.random.default_rng([9, s]).choice(len(i), DRAW, False)]})


def w_football(a):
    """5. Route or position guessed from one label, averaged over several splits of the players."""
    s, what, n = a; q = _G[s]; m = q["wr"] if what == "route" else np.ones(len(q["g"]), bool); g, pl = q["g"][m], q["player"][m]; y = np.unique(q["route"][m] if what == "route" else g, return_inverse=True)[1]; w = group_weights(g); z = np.zeros(len(y), int); p, d, b = (q[k][m] for k in ("path", "d6", "b")); pd_ = A.join(p, d); r = np.digitize(q["rate"][m], RATE)
    ch = {"always the most common": [z], P1: [p, z], f"{P1} + {D6}": [pd_, p, z], f"{P1} + {B1}": [A.join(p, b), p, z], B1: [b, z], f"{P1} + {D6} + highest rate": [A.join(p, d, r), pd_, p, z], f"{P1} + {D12}": [A.join(p, q["d12"][m]), p, z], "direction only": [d, z]}[n]; hit, few = np.zeros(len(y)), 0.0
    for k in range(REPEATS): e, used = A.predict(ch, A.folds(pl, g, 100 + k), w, A.fit_class(y, w)); hit += 100 * e / REPEATS; few += 100 * w @ (used > 0) / REPEATS
    up, i = np.unique(pl, return_inverse=True); rng = np.random.default_rng(0); est = []
    pos = g[np.unique(i, return_index=True)[1]]
    for _ in range(BOOT):
        c = np.zeros(len(up))
        for k in np.unique(pos): j = np.flatnonzero(pos == k); c[j] = np.bincount(rng.integers(len(j), size=len(j)), minlength=len(j))
        c = c[i]; est.append(np.mean([(c * hit)[g == k].sum() / c[g == k].sum() for k in np.unique(g)]))
    return ("football", [{"stretches": SETS[s], "guess": what, "from": n, "number": len(y), "players": len(up), "different labels": len(np.unique(ch[0])), "right, %": w @ hit, "95% range": f"{np.quantile(est, .025):.1f} to {np.quantile(est, .975):.1f}", "fell back to a simpler one, %": few}]), ("hits", {(s, what, n): (hit, est)})


def w_rate(a):
    """6. The highest rate left inside one label."""
    s, scale = a; q = _G[s]; g = q["g"]; w = group_weights(g); y = np.minimum(q["rate"], 360.) if scale == "deg/s" else B.log_rate(q["rate"]); z = np.zeros(len(g), int); p, rng = q["path"], np.random.default_rng(0); e0 = w @ A.predict([z], q["fold"], w, A.fit_number(y, w))[0]; rows = []
    for n, lab, simple in ((P1, p, None), (f"{P1} + {D6}", A.join(p, q["d6"]), p), (f"{P1} + {S1}", A.join(p, q["speed"]), p), (B1, q["b"], None), (S1, q["speed"], None), (f"{P1} + {D6} + {S1}", A.join(p, q["d6"], q["speed"]), p), (f"{P1} + {D6} + {S1} + {B1}", A.join(p, q["d6"], q["speed"], q["b"]), p)):
        lab = np.unique(lab, return_inverse=True)[1]; e, used = A.predict([lab, *([simple] if simple is not None else []), z], q["fold"], w, A.fit_number(y, w)); rows.append({"stretches": SETS[s], "scale": scale, "inside": n, "different labels": int(lab.max()) + 1, "left inside, %": A.left_number(y, lab, w), "shuffled, %": np.mean([A.left_number(y, rng.permutation(lab), w) for _ in range(SHUF)]), "left for players not used, %": 100 * w @ e / e0, "too few examples, %": 100 * w @ (used > 0)})
    return ("rate", rows),


def w_where(s):
    """Added afterward: where the simpler labels miss, and what exact direction and real timing would add."""
    q = _G[s]; g = q["g"]; w = group_weights(g); L = sets_of(q); fit = lambda ch, Z: np.sqrt(A.predict(ch, q["fold"], w, A.fit_curves(Z, w))[0]); names = (f"{P1} + {D6}", f"{P1} + {D12}", f"{P1} + {D12} + {S1}", B1); E = {n: fit(L[n], q["curve"]) for n in names}; E[f"{P1} + exact direction"] = fit(L[P1], wrap(q["time"])); E[f"{P1} + exact direction + real timing"] = fit(L[P1], wrap(q["yards"])); turn = np.abs(q["time"][:, -1] - q["time"][:, 0]); rows = []
    for n, m in (("all", turn >= 0), ("no stop inside", ~q["stop"]), ("a stop inside", q["stop"]), ("turned under 45°", turn < 45), ("turned 45 to 90°", (turn >= 45) & (turn < 90)), ("turned 90 to 180°", (turn >= 90) & (turn < 180)), ("turned over 180°", turn >= 180)):
        v = group_weights(g[m]); rows += [{"stretches": SETS[s], "group": n, "number": int(m.sum()), "stretches, %": 100 * w @ m, "predicted from": k, "gap, °: middle": wquantile(e[m], v, [.5])[0], "within 30°, %": 100 * v @ (e[m] <= 30)} for k, e in E.items()]
    return ("where_it_misses", rows),


def go(a):
    return a[0](a[1])


def time_yards(q, s):
    """2, second half: how far the turning by time and by yards are apart, and when."""
    g, gap = q["g"], np.sqrt((wrap(q["time"] - q["yards"]) ** 2).mean(1)); turn = np.abs(q["time"][:, -1] - q["time"][:, 0]); cut = lambda v, e, n: np.array(n)[np.digitize(v, e)]; rows = []; ALL = {"all": np.full(len(g), "all")}
    G_ = ALL | {"slow frames": cut(q["slow"], [1e-9, 10, 25, 50], ["none", "up to 10%", "10 to 25%", "25 to 50%", "over 50%"]), "a stop inside": np.where(q["stop"], "yes", "no"), "length, yards": cut(q["yd"], [2, 5, 10, 20], ["1 to 2", "2 to 5", "5 to 10", "10 to 20", "over 20"]), "length, frames": cut(q["frames"], [10, 20, 40], ["under 10", "10 to 20", "20 to 40", "over 40"]), "amount turned": cut(turn, [15, 45, 90, 180], ["under 15°", "15 to 45°", "45 to 90°", "90 to 180°", "over 180°"]), "highest rate": cut(q["rate"], RATE, ["under 45 deg/s", "45 to 90", "90 to 180", "180 to 360", "over 360"])}
    G_["stop and amount turned"] = np.char.add(np.char.add(np.where(q["stop"], "stop, ", "no stop, "), np.where(turn < 45, "under 45°", np.where(turn < 90, "45 to 90°", "over 90°"))), ""); G_["slow frames and amount turned"] = np.char.add(np.where(q["slow"] >= 25, "25% or more slow, ", "under 25% slow, "), np.where(turn < 45, "under 45°", np.where(turn < 90, "45 to 90°", "over 90°")))
    for n, v in G_.items():
        for k in pd.unique(np.sort(v)):
            m = v == k; w = group_weights(g[m]); rows.append({"stretches": SETS[s], "by": n, "group": k, "number": int(m.sum()), "gap, °: middle": wquantile(gap[m], w, [.5])[0], "90% under": wquantile(gap[m], w, [.9])[0], "over 15°, %": 100 * w @ (gap[m] > 15), "over 30°, %": 100 * w @ (gap[m] > 30)})
    return rows


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "angle", "v1", "against_path"); v1 = od.parent; rep = od.parents[2]; save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f")
    F = pd.read_parquet(v1 / "part1/curves_games.parquet"); start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; ids = F.play.to_numpy()[start]; L = np.diff(off); K = np.load(v1 / "part2/work_curves.npz")["turn"]; u = data.game_units(cfg).set_index("unit_id").reindex(ids); assert u.nfl_id.notna().all(), "a play is not a development play"; tr = data.game_trajectories(u.rename_axis("unit_id").reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); gu = u.pos_group.to_numpy().astype(str); player = pd.factorize(u.nfl_id)[0]; throw = (u.pass_fi - u.snap_fi).to_numpy(float); route = u.route_ran.to_numpy(object)
    with Pool(9) as pool: yd = np.concatenate(pool.map(w_yards, tr, chunksize=100))
    assert len(yd) == len(F); V = pd.read_parquet(rep / "speed/explore/vectors.parquet"); assert np.array_equal(V.play.to_numpy(), F.play.to_numpy()); spd, acc = V.speed.to_numpy(), V.acceleration.to_numpy(); top = np.maximum.reduceat(spd, start); say("frames read")
    pt = pd.read_parquet(out_dir(cfg, "data") / "path_points.parquet").sort_values(["id", "i"]); n = pt.groupby("id").size().reindex(ids).to_numpy(); PP, po = pt[["x", "y"]].to_numpy(), np.r_[0, np.cumsum(n)]; assert np.array_equal(pt.id.to_numpy()[po[:-1]], ids); total = yd[off[1:] - 1]; h = total / (n - 1); assert np.abs(h - .1).max() < .06
    C0 = np.load(rep / "path/step4/average_shapes.npz")["C yards|few|4%"]; avg = np.load(v1 / "part2b/averages.npz")["B2_all"]; CB = SP.scale(avg); CS = np.load(rep / "speed/types_shared/average_curves.npz")["plain_rule"] / np.repeat((12.5, 1.25), Q.N_PT); assert (len(C0), len(CB), len(CS)) == (181, 357, 156)
    signed0 = wrap(F.direction.to_numpy()[start] - 90 + K); turned, raw, slow, still = F.turned.to_numpy(), F.rate_raw.to_numpy(), spd < 1, (F.held | F.still).to_numpy(); angle = lambda p, t: signed0[p][:, None] + A.at(turned, off, p, t)
    speed_type = lambda p, a, b: Q.nearest(np.c_[100 * A.at(spd, off, p, A.grid(a, b, N)) / top[p][:, None], A.at(acc, off, p, A.grid(a, b, N))] / np.repeat((12.5, 1.25), N), CS)[0]
    # ---- the rules must give back the saved labels
    BP = pd.read_parquet(v1 / "part2b/pieces.parquet", columns=["play", "nfl_id", "position", "kind", "start_frame", "end_frame", "highest_rate", "type_B2_all"]); SG = pd.read_parquet(rep / "path/step5/segment_plays.parquet"); sp = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet", columns=["side", "play_or_rep", "start_frame", "end_frame", "type_plain"]).query("side == 'game'"); i = np.searchsorted(ids, sp.play_or_rep); same = (speed_type(i, sp.start_frame.to_numpy(float), sp.end_frame.to_numpy(float)) + 1 == sp.type_plain).mean(); say(f"saved speed types that come back: {100 * same:.3f}%"); assert same > .999
    G, left_out = {"C0": C0, "CB": CB}, []
    for s, D in enumerate((BP, SG)):
        p = np.searchsorted(ids, D.play if s == 0 else D.id); a, b = D.start_frame.to_numpy(float), D.end_frame.to_numpy(float)
        if s == 0: y0, y1 = (A.at(yd, off, p, t[:, None])[:, 0] for t in (a, b)); i0, i1 = (np.clip(np.round(y / h[p]).astype(int), 0, n[p] - 1) for y in (y0, y1))
        else: i0, i1 = D.i0.to_numpy(), D.i1.to_numpy(); y0, y1 = i0 * h[p], i1 * h[p]
        ok = y1 - y0 >= 1 - 1e-6 if s == 0 else np.ones(len(D), bool); left_out.append({"stretches": SETS[s], "all": len(D), "under 1 yd, left out": int((~ok).sum())} | {f"left out, {k}": int((~ok & (D.kind == k)).sum()) for k in KINDS if s == 0}); D = D[ok].reset_index(drop=True); p, a, b, y0, y1, i0, i1 = (v[ok] for v in (p, a, b, y0, y1, i0, i1))
        X = S3.shapes(PP, po, p, i0, i1, N, .5)[0] / ((i1 - i0) * h[p])[:, None]; path, bend, pg, _ = T.nearest(X, C0); curve = angle(p, A.grid(a, b, N)); lab, flip = b_type(curve, CB)
        if s == 0: back = (lab + 1 == D.type_B2_all).mean(); say(f"saved B types that come back: {100 * back:.3f}%")
        else: back = (path + 1 == D.type).mean(); say(f"saved path types that come back: {100 * back:.3f}%")
        assert back > .999; d, closed = A.overall(PP, po, p, i0, i1); d = wrap(d - 90 + K[p]); mt = A.moments(yd, off, p, y0, y1, a, b, FINE); fine = angle(p, mt); t20 = A.at(yd, off, p, A.grid(a, b, N)); f0, f1 = (np.floor(t + .5).astype(int) for t in (a, b)); hi = np.array([raw[off[q] + x:off[q] + y + 1].max() for q, x, y in zip(p, f0, f1)]); cum = lambda v: (lambda c: c[off[p] + f1 + 1] - c[off[p] + f0])(np.r_[0, np.cumsum(v)])
        g = gu[p]; kind = D.kind.to_numpy().astype(str) if s == 0 else np.full(len(D), KINDS[0]); assert set(g) == set(SIX)
        G[s] = {"path": path, "bend": bend, "b": lab, "speed": speed_type(p, a, b), "d6": A.steps(d), "d12": A.steps(d, bend), "dir": d, "curve": wrap(curve), "time": curve - d[:, None], "yards": A.at(turned, off, p, A.moments(yd, off, p, y0, y1, a, b, N)) + signed0[p][:, None] - d[:, None], "clock": np.clip((t20 - y0[:, None]) / (y1 - y0)[:, None], 0, 1), "shape": X, "g": g, "player": player[p], "kind": kind, "fold": A.folds(player[p], g, 0), "rate": hi, "route": route[p].astype(str), "wr": (g == "WR") & pd.notna(route[p]) & (b <= np.nan_to_num(throw[p], nan=-1)), "slow": 100 * cum(slow) / (f1 - f0 + 1), "stop": cum(still) > 0, "yd": y1 - y0, "frames": b - a}
        G[s]["fine"] = fine - d[:, None]; pd.DataFrame({"play": ids[p], "position": g, "kind": kind, "start_frame": a, "end_frame": b, "first_point": i0, "last_point": i1, "yards": y1 - y0, "path_type": path + 1, "path_gap": pg, "path_mirrored": bend, "B_type": lab + 1, "B_mirrored": flip, "speed_type": G[s]["speed"] + 1, "direction": d, "direction_from_farthest_point": closed, "direction_step": G[s]["d6"], "direction_step_against_the_bend": G[s]["d12"], "highest_rate": hi, "slow_frames_pct": G[s]["slow"], "stop_inside": G[s]["stop"], "time_against_yards_gap": np.sqrt((wrap(G[s]["time"] - G[s]["yards"]) ** 2).mean(1))}).to_parquet(od / f"stretches_{('b', 'path')[s]}.parquet", index=False)
        np.savez_compressed(od / f"work_{('b', 'path')[s]}.npz", curve=curve.astype(np.float32), yards=(G[s]["yards"] + d[:, None]).astype(np.float32), shape=X.astype(np.float32)); left_out[-1] |= {"used": len(D), "within 4% of their path type, %": 100 * group_weights(g) @ (pg <= .04), "within 30° of their B type, %": 100 * group_weights(g) @ (np.sqrt(A.gap2(wrap(curve), SP.real(CB)[lab])) <= 30), "direction from the farthest point": int(closed.sum()), "WR stretches ending by the throw": int(G[s]["wr"].sum())}
    for s in (0, 1): G[s]["yards_fine"] = G[s].pop("fine")
    save(left_out, "stretches"); save(time_yards(G[0], 0) + time_yards(G[1], 1), "time_against_yards"); say("labels")
    names = list(sets_of({k: np.zeros(1, int) for k in ("path", "d6", "d12", "speed", "b")})); FB = ["always the most common", P1, f"{P1} + {D6}", f"{P1} + {B1}", B1, f"{P1} + {D6} + highest rate", f"{P1} + {D12}", "direction only"]
    jobs = [(f, s) for f in (w_differ, w_where) for s in (0, 1)] + [(w_labels, (0, k)) for k in (None, *KINDS)] + [(w_labels, (1, None))] + [(w_split, (s, k)) for s in (0, 1) for k in ("whole angle curve", "overall direction", "turning left, by time", "turning left, by yards")] + [(w_curve, (s, k)) for s in (0, 1) for k in names] + [(w_football, (s, y, k)) for s in (0, 1) for y in ("route", "position") for k in FB] + [(w_rate, (s, k)) for s in (0, 1) for k in ("deg/s", "ratio")]; O, hits, drawn, why = {}, {}, {}, {}
    with Pool(10, initializer=init, initargs=(G,)) as pool:
        for r in pool.map(go, jobs, chunksize=1):
            for k, v in r:
                if k == "hits": hits |= v
                elif k == "drawn": drawn |= v
                elif k == "drawn_why": why |= v
                else: O.setdefault(k, []).extend(v)
    df = []
    for s in (0, 1):                                        # differences between labels, same resamples of players
        for y in ("route", "position"):
            for x, z in ((f"{P1} + {B1}", f"{P1} + {D6}"), (B1, P1), (f"{P1} + {B1}", P1), (f"{P1} + {D6}", P1), (B1, f"{P1} + {D6}"), (f"{P1} + {D6} + highest rate", f"{P1} + {D6}")):
                e = np.subtract(hits[s, y, x][1], hits[s, y, z][1]); g = G[s]["g"][G[s]["wr"]] if y == "route" else G[s]["g"]; w = group_weights(g); df.append({"stretches": SETS[s], "guess": y, "from": x, "against": z, "difference, points": w @ (hits[s, y, x][0] - hits[s, y, z][0]), "95% range": f"{np.quantile(e, .025):+.1f} to {np.quantile(e, .975):+.1f}"})
    O["football_differences"] = df; [save(v, k) for k, v in O.items()]; import json; (od / "drawn.json").write_text(json.dumps({"pairs": drawn, "why": why})); say("done")


if __name__ == "__main__":
    main()
