"""Angle layer v1.0, part 1: lines, cuts, tables (LOG.md, 2026-12-23). Look only, nothing is picked.

    .venv/bin/python -m p1.angle_cut_run          -> out/reports/angle/v1/part1/ (curves, cuts, tables)
    .venv/bin/python -m p1.angle_cut_plots        -> drawings and report, from the saved numbers
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, data, pathcut as C
from .angle import DEFENSE, own_way
from .angle_cut import LEVELS, WAYS, curves, cut, later_stops, near, near_by_chance
from .common import load_config, out_dir, raw
from .fixedlen import assert_dev
from .fs4b import MERGE
from .pathcut_step5_plays import times
from .preprocess import smooth
from .speed_explore import POS
from .speedcut import MIN_LEN
from .speedhold import by_chance, match
from .turning_run import SIX, YEARS, even

NAMED, FIXED = [283, 156309, 90332], ("FORTY_YARD_DASH", "SHORT_SHUTTLE", "THREE_CONE_DRILL")
SIXN, TOL, DRAWS = "six positions equally", 2, 200
KEEP = ("direction", "rate", "rate_raw", "turned", "speed", "x", "y", "held", "filled", "still")
FOUR = ("+x", "-x", "+y", "-y")


def w_curves(a):
    """Clean, 0.5x and 1x noise."""
    seed, k, x, y, nm = a; return [curves(k, *((x, y) if m == 0 else cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng(seed)))) for m in (0, .5, 1.)]


def w_mean(a):
    """Cuts per play for every line, one way."""
    Z, way, lines = a; return np.array([[len(cut(c, way, l)) for l in lines] for c in Z], np.int32)


def w_score(a):
    """All ways and levels of one unit: cuts, noisy cuts, share back, by chance, near speed and path cuts, by chance."""
    seed, Z, lines, sp, pa = a; out = []; n = len(Z[0]["rate"])
    for (w, l), line in lines.items():
        c = cut(Z[0], w, line); row = {"way": w, "level": l, "cuts": c, "n": len(c)}
        for m, name in ((1, "0.5x"), (2, "1x")):
            z = cut(Z[m], w, line); row[f"n {name}"] = len(z); row[f"back {name}"] = (match(c, z, TOL) >= 0) if len(c) and len(z) else np.zeros(len(c), bool); row[f"chance {name}"] = by_chance(c, len(z), n, 0, DRAWS, seed)[:, TOL - 1] if len(c) else np.zeros(0)
        for what, o in (("speed", sp), ("path", pa)):
            row[f"near {what}"] = near(c, o, TOL); row[f"near {what}, chance"] = near_by_chance(len(c), n, o, TOL, DRAWS, seed) if len(c) and len(o) else 0.0
        out.append(row)
    return out


def w_path(a):
    """Path cuts of one unit, in frames: where its finished segments end."""
    tr, y0, y1 = a; tr = tr if "k" in tr else tr | {"k": np.arange(len(tr["x"]))}; k, s, _ = C.frame_yards(tr); xs, ys = smooth(tr["x"], tr["y"])[:2]; q = np.asarray(tr["k"]) >= 0; return times(k, s, C.still_runs(xs[q], ys[q]), y0, y1)[1] if len(y0) else np.zeros(0)


def first_yard(t):
    """Start, direction over the first 1 yd traveled, direction from the start to the farthest point, distance to it. Yards as in the path layer."""
    k, s, _ = C.frame_yards(t | {"k": np.arange(len(t["x"]))}); x, y = smooth(t["x"], t["y"])[:2]; out = [x[0], y[0], np.nan, np.nan, np.nan]
    if s[-1] >= 1: g = np.flatnonzero(np.r_[True, np.diff(s) > 0]); out[2] = np.degrees(np.arctan2(np.interp(1, s[g], x[g]) - x[0], np.interp(1, s[g], y[g]) - y[0])) % 360
    d = np.hypot(x - x[0], y - y[0]); j = int(d.argmax()); out[4] = d[j]; out[3] = np.degrees(np.arctan2(x[j] - x[0], y[j] - y[0])) % 360 if d[j] > 0 else np.nan; return out


def way_of(d):
    """Nearest of the four ways on the field (0 = +y, 90 = +x)."""
    d = np.asarray(d, float); return np.where(np.isfinite(d), np.array(["+y", "+x", "-y", "-x"])[(np.floor((np.nan_to_num(d) + 45) / 90) % 4).astype(int)], "none")


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "angle", "v1", "part1"); rep = od.parents[2]; save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f")
    base = pd.read_parquet(rep / "angle/turning/plays.parquet"); ids, gp, player = base.play.to_numpy(), base.position.to_numpy().astype(str), base.player.to_numpy(); u = data.game_units(cfg).set_index("unit_id").reindex(ids).reset_index(); tr = data.game_trajectories(u, cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist() and len(ids) == 17316
    K = pd.read_parquet(rep / "angle/turning/reps.parquet"); r = data.drill_reps(cfg).set_index("rep_id").loc[K.rep_id].reset_index(); ct = {t["id"]: t for t in data.drill_trajectories(r, cfg)}; ct = [ct[i] for i in K.rep_id]; assert_dev(ct); assert len(ct) == 5307 and (r.drill_name.replace(MERGE) == K.drill).all(); nm = cutnoise.noise_model(cfg); dr, yr, cp = K.drill.to_numpy(), K.years.to_numpy(), K.position.to_numpy().astype(str); say("tracking read")
    # ---- speed and path cuts
    s = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet", columns=["side", "play_or_rep", "kind", "end_frame"]).query("kind == 'finished'"); sp = {k: z.groupby("play_or_rep").end_frame.apply(lambda v: v.to_numpy(float)).to_dict() for k, z in s.groupby("side")}
    p = pd.read_parquet(rep / "path/step5/segment_plays.parquet", columns=["id", "end_frame"]); pg = p.groupby("id").end_frame.apply(lambda v: v.to_numpy(float)).to_dict(); lb = pd.read_parquet(rep / "path/step4/segment_types.parquet", filters=[("method", "==", "C yards"), ("level", "==", "few"), ("limit", "==", .04)]); say(f"path segments {len(lb):,}")
    q = pd.read_parquet(rep / "path/step6/combine_segments.parquet", columns=["id", "i0", "i1", "yd", "last"]); size = lambda z: z.yd / (z.i1 - z.i0); q["h"] = size(q); q = q[~q["last"]]; cb = {i: (z.i0.to_numpy() * z.h.to_numpy(), z.i1.to_numpy() * z.h.to_numpy()) for i, z in q.groupby("id")}; zero = np.zeros(0)
    lbi = lb[lb.id.isin(ids[gp == "LB"])]; lbi = lbi[lbi.groupby("id").i1.transform("max") != lbi.i1]; lbh = {i: (z.i0.to_numpy() * (z.yd / (z.i1 - z.i0)).to_numpy(), z.i1.to_numpy() * (z.yd / (z.i1 - z.i0)).to_numpy()) for i, z in lbi.groupby("id")}
    with Pool(9) as pool:
        Z = pool.map(w_curves, [([20261223, t["id"]], t["k"], t["x"], t["y"], nm) for t in tr] + [([20261223, 1, t["id"]], np.arange(len(t["x"])), t["x"], t["y"], nm) for t in ct], chunksize=150); say("curves made")
        pc = pool.map(w_path, [(t, *cb.get(t["id"], (zero, zero))) for t in ct] + [(t, *lbh.get(t["id"], (zero, zero))) for t, g in zip(tr, gp) if g == "LB"], chunksize=60); pcc = dict(zip([t["id"] for t in ct], pc)); pg |= {i: v for i, v in zip(ids[gp == "LB"], pc[len(ct):]) if len(v)}
        # ---- checks against the third look: same rate wherever the snap hold and the fill don't reach
        V = pd.read_parquet(rep / "angle/sudden/game_frames.parquet", columns=["standing_still"]); a = pd.read_parquet(rep / "angle/explore_v2/vectors.parquet", columns=["rate_of_turn_unsigned"]).to_numpy(float)[:, 0]; f = {c: np.concatenate([z[0][c] for z in Z[:len(tr)]]) for c in KEEP}; m = f["held"] | f["filled"]; free = np.isfinite(a) & ~m & ~np.r_[False, m[:-1]] & ~np.r_[m[1:], False]; assert np.abs(f["rate_raw"][free] - a[free]).max() < 1e-6 and ((f["held"] | f["still"]) == V.standing_still).all(); say(f"rate same as the first look on {free.sum():,} frames")
        # ---- lines
        six = [np.flatnonzero(gp == p) for p in SIX]; G = [z[0] for z in Z[:len(tr)]]; parts = [G[i::9] for i in range(9)]; back = np.argsort(np.concatenate([np.arange(len(tr))[i::9] for i in range(9)])); mean = lambda w, ls: (lambda M: np.mean([M[j].mean(0) for j in six], 0))(np.concatenate(pool.map(w_mean, [(z, w, ls) for z in parts], chunksize=1))[back]); L, T = {}, []
        grid = (np.r_[np.arange(5, 100, 5)], np.r_[1, 2, 3, 5, 8, np.arange(10, 101, 5), np.arange(110, 260, 10)], np.r_[.1, .2, .3, .5, .7, 1, 1.5, 2, 3, 5, 7, 10, 12, 15, 20, 30, 40, 60, 90])
        for w in range(3):
            y = mean(w, grid[w].astype(float)); T += [{"way": WAYS[w], "line": a, "cuts per play": b} for a, b in zip(grid[w], y)]; top = int(y.argmax()) if w == 1 else 0
            for l in LEVELS:
                j = top + int(np.flatnonzero(y[top:] >= l)[-1]); lo, hi = float(grid[w][j]), float(grid[w][j + 1])
                for _ in range(3): x = np.linspace(lo, hi, 9); v = mean(w, x); j = int(np.flatnonzero(v >= l)[-1]) if (v >= l).any() else 0; lo, hi = x[j], x[min(j + 1, 8)]
                L[w, l] = round((lo + hi) / 2, 1 if w < 2 else 2)
            say(f"{WAYS[w]}: {[L[w, l] for l in LEVELS]}")
        save(T, "cuts_by_line"); (od / "lines.json").write_text(json.dumps({f"{WAYS[w]}, {l}": v for (w, l), v in L.items()}, indent=1))
        S = pool.map(w_score, [(int(t["id"]) % 100000, z, L, sp["game"].get(t["id"], zero), pg.get(t["id"], zero)) for t, z in zip(tr, Z)] + [(int(t["id"]) % 100000, z, L, sp["combine"].get(t["id"], zero), pcc[t["id"]]) for t, z in zip(ct, Z[len(tr):])], chunksize=100)
    say("cuts scored"); U = [("games", S[:len(tr)], ids, gp, None, None, Z[:len(tr)]), ("combine", S[len(tr):], K.rep_id.to_numpy(), cp, dr, yr, Z[len(tr):])]
    # ---- curves, stops, cuts
    for what, s_, key, g, d, y, z in U:
        n = [len(c[0]["rate"]) for c in z]; t = pd.DataFrame({"play" if what == "games" else "rep_id": np.repeat(key, n), "frame": np.concatenate([np.arange(i) for i in n])} | {c: np.concatenate([v[0][c] for v in z]) for c in KEEP})
        if what == "games": e = pd.read_parquet(rep / "angle/explore_v2/vectors.parquet", columns=["direction", "angle"]); df = np.array([p in DEFENSE for p in gp]); side = u.merge(pd.read_csv(raw(cfg, "player_play.csv"), usecols=["game_id", "play_id", "nfl_id", "play_direction"]), on=["game_id", "play_id", "nfl_id"], how="left", validate="1:1").play_direction.to_numpy() == "left"; turn = np.repeat(np.where(side != df, 180, 0), n); own = (t.direction + turn) % 360; t["angle"] = np.abs(180 - (180 - (own - 90)) % 360); ok = np.isfinite(e.angle) & ~t.held; assert np.abs(t.angle - e.angle)[ok].max() < 1e-6; flip = side != df
        t.to_parquet(od / f"curves_{what}.parquet", index=False); pd.DataFrame([{"id": k, "first_frame": a, "last_frame": b, "direction_before": p, "direction_after": q} for k, v in zip(key, z) for a, b, p, q in later_stops(v[0])]).to_parquet(od / f"later_stops_{what}.parquet", index=False)
        pd.DataFrame([{"id": k, "way": x["way"] + 1, "level": x["level"], "cut_frame": int(c)} for k, v in zip(key, s_) for x in v for c in x["cuts"]]).to_parquet(od / f"cuts_{what}.parquet", index=False)
    # ---- tables
    A, B, N, O, M = [], [], [], [], []
    for what, s_, key, g, d, y, z in U:
        fr = np.array([len(c[0]["rate"]) for c in z]); held, stop = np.array([c[0]["held"].sum() for c in z]), np.array([c[0]["still"].sum() for c in z]); fil = np.array([c[0]["filled"].sum() for c in z]); M.append({"data": what, "frames": fr.sum(), "held at the snap, frames": held.sum(), "plays or reps with a hold, %": 100 * (held > 0).mean(), "later standing still, frames": stop.sum(), "plays or reps with a later stop, %": 100 * (stop > 0).mean(), "filled, no direction": fil.sum(), "over 360 before topping out, frames": sum(int((c[0]["rate_raw"] > 360).sum()) for c in z), "no curve": sum(not np.isfinite(c[0]["rate"]).all() for c in z)})
        cats = [(SIXN, g != "LB")] + [(p, g == p) for p in POS if (g == p).any()]; drills = [("drill", x, d == x) for x in np.unique(d)] + [("years", x, y == x) for x in YEARS] if d is not None else []
        for i, (w, l) in enumerate(L):
            X = [v[i] for v in s_]; n = np.array([x["n"] for x in X]); own = np.repeat(np.arange(len(X)), n); h = {"way": WAYS[w], "level": l}; pieces = [np.diff(np.r_[0, x["cuts"], f - 1]) for x, f in zip(X, fr)]; fin = np.concatenate([p[:-1] for p in pieces]); fo = np.repeat(np.arange(len(X)), n); last = np.array([p[-1] for p in pieces]); col = lambda c: np.concatenate([x[c] for x in X])
            wm = lambda v, m, gg: float(np.average(v[m], weights=even(gg[m]))) if m.any() else np.nan; plain = lambda v, m, gg: float(v[m].mean()) if m.any() else np.nan
            for kind, name, m in [("position", a, b) for a, b in cats] + drills:
                f_ = wm if name == SIXN else plain; quant = lambda v, mm, gg: np.quantile(v[mm], [.05, .25, .5, .75, .95], weights=even(gg[mm]) if name == SIXN else np.ones(mm.sum()), method="inverted_cdf") if mm.any() else [np.nan] * 5; k = quant(fin, m[fo], g[fo]); j = m & (n > 0); e = quant(last, j, g)
                A.append({"data": what} | h | {"by": kind, "group": name, "plays or reps": int(m.sum()), "cuts each": f_(n, m, g), "no cuts, %": 100 * f_((n == 0).astype(float), m, g), "3 or more, %": 100 * f_((n >= 3).astype(float), m, g), "finished pieces": int(m[fo].sum())} | dict(zip(("finished: 5%", "25%", "middle", "75%", "95%"), k)) | {"finished, 3 or 4 frames, %": 100 * f_((fin <= 4).astype(float), m[fo], g[fo]), "last pieces: middle": e[2]})
                if kind != "drill":
                    for z_ in ("0.5x", "1x"): N.append({"data": what} | h | {"noise": z_, "group": name, "cuts": int(n[m].sum()), "cuts come back, %": 100 * f_(col(f"back {z_}").astype(float), m[own], g[own]), "random cuts, %": 100 * f_(col(f"chance {z_}"), m[own], g[own]), "cuts per play before": f_(n, m, g), "with noise": f_(np.array([x[f"n {z_}"] for x in X]), m, g)})
                    O.append({"data": what} | h | {"group": name, "cuts": int(n[m].sum())} | {k: v for t_ in ("speed", "path") for k, v in ((f"near a {t_} cut, %", 100 * f_(col(f"near {t_}").astype(float), m[own], g[own])), (f"random, {t_}, %", 100 * f_(np.repeat([x[f"near {t_}, chance"] for x in X], n).astype(float), m[own], g[own])))})
    for t, n in ((A, "cuts_per_play"), (N, "noise"), (O, "near_speed_and_path_cuts"), (M, "marked_frames")): save(t, n)
    say("tables done")
    # ---- which way drills were recorded
    D = pd.DataFrame([first_yard(t) for t in ct], columns=["start_x", "start_y", "first_yard", "farthest", "farthest_yd"]).assign(rep_id=K.rep_id, player=K.player, position=cp, drill=r.drill_name, merged=dr, years=yr, event=r.event_id); D["first_way"], D["far_way"] = way_of(D.first_yard), way_of(D.farthest); D.to_parquet(od / "recorded.parquet", index=False); W = []
    for (n, y), z in D.groupby(["drill", "years"]):
        q = lambda v: [z[v].quantile(x) for x in (.05, .5, .95)]; row = {"drill": n, "years": y, "reps": len(z)} | dict(zip(("start x: 5%", "start x: middle", "start x: 95%"), q("start_x"))) | dict(zip(("start y: 5%", "start y: middle", "start y: 95%"), q("start_y")))
        for v, c, t in (("first_way", "first_yard", "first 1 yd"), ("far_way", "farthest", "farthest")):
            row |= {f"{t}, {k}": int((z[v] == k).sum()) for k in FOUR} | {f"{t}, none": int((z[v] == "none").sum())}; b = np.radians(z[c].dropna()); row |= {f"{t}, average direction": np.degrees(np.arctan2(np.sin(b).mean(), np.cos(b).mean())) % 360, f"{t}, how alike (0 to 1)": np.hypot(np.sin(b).mean(), np.cos(b).mean())}
        W.append(row)
    save(W, "recorded")
    # ---- what to draw
    shown = json.loads((rep / "angle/turning/drawn_plays.json").read_text()); rng = np.random.default_rng(0); vc = K.drill.value_counts(); rest = sorted(vc[vc >= 3].index.difference(FIXED)); five = [str(x) for x in rng.permutation(rest)[:5]]; ref = {}
    for x in (*FIXED, *five): z = K[K.drill == x]; z = z.iloc[rng.permutation(len(z))]; z = pd.concat([z[~z.player.duplicated()], z[z.player.duplicated()]]); ref[x] = z.rep_id.head(3).tolist()
    ten = {}
    for (n, y), z in D.groupby(["drill", "years"]): ten[f"{n}|{y}"] = z.rep_id.iloc[np.random.default_rng(0).permutation(len(z))[:10]].tolist()
    (od / "drawn.json").write_text(json.dumps(shown | {"named": {"WR": NAMED}, "reps": ref, "recorded": ten}, indent=1)); want = np.unique(sum((sum(z.values(), []) for z in shown.values()), []) + NAMED); xy = []
    for i in want: j = int(np.searchsorted(ids, i)); c = Z[j][0]; x, y = own_way(c["x"], c["y"], *((True, False) if flip[j] else (False, False))); xy.append(pd.DataFrame({"play": i, "player": player[j], "position": gp[j], "frame": np.arange(len(x)), "x": x, "y": y}))
    pd.concat(xy).to_parquet(od / "drawn_xy.parquet", index=False); say("numbers done")


if __name__ == "__main__":
    main()
