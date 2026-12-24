"""Angle layer, how much he turns: all numbers and tables (LOG.md, 2026-12-23). Look only.

    .venv/bin/python -m p1.turning_run            -> out/reports/angle/turning/ (tables and frames), then plots and report
    .venv/bin/python -m p1.turning_plots          -> plots and report again, from the saved numbers
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import time
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import cutnoise, data
from .angle import DEFENSE, STILL, own_way
from .common import load_config, out_dir, raw
from .fixedlen import assert_dev
from .fs4b import MERGE
from .preprocess import smooth
from .speed_explore import POS, Q
from .turning import VERSIONS, WINDOWS, inside, left_inside, run_values, running, trailing, used, whole

SIX = [p for p in POS if p != "LB"]
FILE = {"every frame": "every_frame", "0.5 yd/s or faster": "from_0.5", "1 yd/s or faster": "from_1.0"}
MEAS = ("total", "net")
PC = {5: "5%", 25: "25%", 50: "middle", 75: "75%", 95: "95%"}
BANDS, BAND_NAMES = [-1, .5, 1, 2, 4, 6, 8, 99], ["under 0.5", "0.5 to 1", "1 to 2", "2 to 4", "4 to 6", "6 to 8", "over 8"]
GROUPS = ("low total", "high total, high net", "high total, low net")
YEARS = ("2023-24", "2025")


def w_noise(a):
    """Direction and speed of one play or rep: clean, with 0.5x and with 1x noise."""
    seed, k, x, y, nm = a; out = []; q = k >= 0
    for m in (0, .5, 1.):
        p = (x, y) if m == 0 else cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng(seed)); vx, vy = smooth(*p)[2:4]; v = np.hypot(vx, vy); h = np.degrees(np.arctan2(vx, vy)) % 360
        out.append((np.where(v < STILL, np.nan, h)[q], v[q]))                  # p1.angle.direction, without smoothing a second time
    return out


def offsets(key):
    key = np.asarray(key); return np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, len(key)]


def pct(x, w=None):
    x = np.asarray(x, float); ok = np.isfinite(x); x = x[ok]
    p = np.percentile(x, Q) if w is None else np.quantile(x, np.array(Q) / 100, weights=np.asarray(w)[ok], method="inverted_cdf")
    return {"number": len(x), "lowest": x.min()} | {PC[q]: v for q, v in zip(Q, p)} | {"highest": x.max()}


def even(g):
    """Weights so that every value of g counts the same."""
    u, i, n = np.unique(g, return_inverse=True, return_counts=True); return 1 / n[i]


def by_position(x, g):
    """Spread at each position, and over the six positions counted equally."""
    six = g != "LB"; return [{"position": p} | pct(x[g == p]) for p in POS] + [{"position": "six positions equally"} | pct(x[six], even(g[six]))]


def frames_of(d, s, off, fps_keys, start_to_now):
    """{version: (table of running and trailing values, whole-play values, use, first)}"""
    out = {}
    for n, least in VERSIONS.items():
        u = used(d, s, least); r = running(d, u, off); t = dict(fps_keys); names = ("total", "net", "start_to_now") if start_to_now else MEAS
        for c, v in zip(names, run_values(*r, off)): t[f"{c}_running"] = v.astype(np.float32)
        for w, k in WINDOWS.items():
            for c, v in zip(names, trailing(*r, off, k)): t[f"{c}_last_{w.replace(' ', '_')}"] = v.astype(np.float32)
        t["used"] = u; out[n] = (pd.DataFrame(t), whole(*r, off), u, r[3])
    return out


def picks(P, g, seed=0):
    """3 random plays of each group per position and version, different players where possible. -> rows, how many plays each group has"""
    rng = np.random.default_rng(seed); rows, cnt = [], []
    for n in VERSIONS:
        for p in POS:
            z = P[(P.position == p) & P[f"total, {n}"].notna()]; t, m = z[f"total, {n}"], z[f"net, {n}"]; a, b = t.quantile([.25, .75]); c, d = m.quantile([.25, .75])
            for k, q in zip(GROUPS, (t <= a, (t >= b) & (m >= d), (t >= b) & (m <= c))):
                y = z[q].iloc[rng.permutation(int(q.sum()))]; first = ~y.player.duplicated(); y = pd.concat([y[first], y[~first]]).head(3); cnt.append({"slow frames": n, "position": p, "group": k, "plays": int(q.sum()), "total limit": a if k == GROUPS[0] else b, "net limit": np.nan if k == GROUPS[0] else d if k == GROUPS[1] else c})
                rows += [{"slow frames": n, "position": p, "group": k, "play": int(i)} for i in y.play]
    return pd.DataFrame(rows), pd.DataFrame(cnt)


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "angle", "turning"); rep = od.parents[1]; save = lambda t, n: t.to_csv(od / f"{n}.csv", index=False, float_format="%.4f")
    F = pd.read_parquet(rep / "angle/explore_v2/vectors.parquet", columns=["player", "play", "position", "frame", "direction", "angle", "rate_of_turn_unsigned", "speed"]); d, s = F.direction.to_numpy(), F.speed.to_numpy(); off = offsets(F.play); ids = F.play.to_numpy()[off[:-1]]; assert len(ids) == 17316 and (np.diff(ids) > 0).all() and (F.frame.to_numpy()[off[:-1]] == 0).all()
    g = F.position.to_numpy().astype(str); gp = g[off[:-1]]; say("game frames read")
    # ---- combine reps, and every play and rep with noise
    r = data.drill_reps(cfg); r = r[r.pos_group != "LB"].reset_index(drop=True); assert len(r) == 5307; ct = data.drill_trajectories(r, cfg); assert_dev(ct); r = r.set_index("rep_id").loc[[t["id"] for t in ct]].reset_index(); r["drill"] = r.drill_name.replace(MERGE); r["years"] = np.where(r.draft_year == 2025, YEARS[1], YEARS[0])
    u = data.game_units(cfg).set_index("unit_id").reindex(ids).reset_index(); tr = data.game_trajectories(u, cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); nm = cutnoise.noise_model(cfg); say("tracking read")
    with Pool(8) as pool:
        N = pool.map(w_noise, [([20261223, t["id"]], t["k"], t["x"], t["y"], nm) for t in tr] + [([20261223, 1, t["id"]], np.arange(len(t["x"])), t["x"], t["y"], nm) for t in ct], chunksize=150)
    G_, C_ = N[:len(tr)], N[len(tr):]; flat = lambda Z, m: (np.concatenate([z[m][0] for z in Z]), np.concatenate([z[m][1] for z in Z])); cd, cs = flat(C_, 0); co = np.r_[0, np.cumsum([len(z[0][0]) for z in C_])]; say("noise done")
    # ---- values per frame and per play
    G = frames_of(d, s, off, {"play": F.play.to_numpy(), "frame": F.frame.to_numpy()}, True); rid = np.repeat(r.rep_id.to_numpy(), np.diff(co)); C = frames_of(cd, cs, co, {"rep_id": rid, "frame": np.arange(len(rid)) - np.repeat(co[:-1], np.diff(co))}, False)
    for n, f in FILE.items():
        G[n][0].to_parquet(od / f"game_frames_{f}.parquet", index=False); C[n][0].to_parquet(od / f"combine_frames_{f}.parquet", index=False)
    P = pd.DataFrame({"play": ids, "player": F.player.to_numpy()[off[:-1]], "position": gp, "frames": np.diff(off)}); K = r[["rep_id", "nfl_id", "pos_group", "drill", "years"]].rename(columns={"nfl_id": "player", "pos_group": "position"}).assign(frames=np.diff(co)); use_rows, far = [], []
    for n in VERSIONS:
        for T, Z, what, o in ((P, G, "games", off), (K, C, "combine", co)):
            w = Z[n][1]; T[f"total, {n}"], T[f"net, {n}"] = w[0], w[1]; cnt = np.add.reduceat(Z[n][2].astype(int), o[:-1]); pos = T.position.to_numpy()
            use_rows += [{"data": what, "slow frames": n, "position": p, "plays or reps": int(m.sum()), "no used frame": int((cnt[m] == 0).sum()), "one used frame": int((cnt[m] == 1).sum()), "no usable value": int((cnt[m] < 2).sum()), "frames used, %": 100 * cnt[m].sum() / np.diff(o)[m].sum()} for p, m in [("all", np.ones(len(T), bool))] + [(p, pos == p) for p in POS if (pos == p).any()]]
        P[f"start to now, {n}"] = G[n][1][2]; t = G[n][0]; q = t.used.to_numpy(); diff = np.abs(t.net_running - t.start_to_now_running).to_numpy() > 5; dw = np.abs(P[f"net, {n}"] - P[f"start to now, {n}"]).to_numpy()
        far += [{"slow frames": n, "position": p, "whole plays, %": 100 * np.mean(dw[(gp == p) & np.isfinite(dw)] > 5), "plays": int(((gp == p) & (dw > 5)).sum()), "used frames, %": 100 * diff[q & (g == p)].mean()} for p in POS]
        assert np.nanmax(np.abs(t.net_running - t.total_running) * (t.net_running > t.total_running + .01)) == 0
    P.to_parquet(od / "plays.parquet", index=False); K.to_parquet(od / "reps.parquet", index=False); save(pd.DataFrame(use_rows), "no_usable_value"); save(pd.DataFrame(far), "net_against_start_to_now"); say("values saved")
    # ---- spread, whole plays and trailing
    A, B, S_, T_, jobs = [], [], [], [], []; kd, ky = K.drill.to_numpy(), K.years.to_numpy(); drills = np.unique(kd)
    for n in VERSIONS:
        for c in MEAS:
            v = P[f"{c}, {n}"].to_numpy(); A += [{"slow frames": n, "what": c} | x for x in by_position(v, gp)]; v = K[f"{c}, {n}"].to_numpy()
            B += [{"slow frames": n, "what": c, "drill": b, "years": y} | pct(v[m]) for b in ("all reps", *drills) for y in ("all", *YEARS) for m in [((kd == b) | (b == "all reps")) & ((ky == y) | (y == "all")) & np.isfinite(v)] if m.any()]
            fd, fy = np.repeat(kd, np.diff(co)), np.repeat(ky, np.diff(co)); uq, cu = G[n][2], C[n][2]
            for w in WINDOWS:
                col = f"{c}_last_{w.replace(' ', '_')}"; v = np.where(uq, G[n][0][col].to_numpy(float), np.nan); jobs.append((dict(zip(("slow frames", "what", "over the last"), (n, c, w))), v)); v = np.where(cu, C[n][0][col].to_numpy(float), np.nan); ok = np.isfinite(v)
                T_ += [{"slow frames": n, "what": c, "over the last": w, "drill": b, "years": y} | pct(v[m]) for b in ("all reps", *drills) for y in ("all", *YEARS) for m in [((fd == b) | (b == "all reps")) & ((fy == y) | (y == "all")) & ok] if m.any()]
    with ThreadPool(6) as pool:
        S_ = [h | x for (h, _), z in zip(jobs, pool.map(lambda j: by_position(j[1], g), jobs)) for x in z]
    for t, n in ((A, "spread_games"), (B, "spread_combine"), (S_, "spread_trailing_games"), (T_, "spread_trailing_combine")): save(pd.DataFrame(t), n)
    b = pd.DataFrame(B).query("drill != 'all reps' and years != 'all'").pivot(index=["slow frames", "what", "drill"], columns="years", values=["number", "middle"]); b = b[(b["number"] >= 10).all(axis=1)]; e = pd.DataFrame({"2023-24": b["middle", YEARS[0]], "2025": b["middle", YEARS[1]]}).reset_index(); e["difference"] = e["2025"] - e["2023-24"]; save(e, "combine_years_same_drill"); say("spread done")
    # ---- what the slow-frame versions and noise change
    H, first = [], "every frame"
    for T, what in ((P, "games"), (K, "combine")):
        for n in list(VERSIONS)[1:]:
            for c in MEAS:
                a = (T[f"{c}, {n}"] - T[f"{c}, {first}"]).to_numpy(); pos = T.position.to_numpy()
                for p, m in [("six positions equally", pos != "LB")] + [(p, pos == p) for p in POS if (pos == p).any()]:
                    m = m & np.isfinite(a); w = even(pos[m]); q = lambda v, z: np.quantile(v, z, weights=w, method="inverted_cdf"); z = a[m]; H.append({"data": what, "version": n, "what": c, "position": p, "number": int(m.sum()), "middle, every frame": q(T[f"{c}, {first}"].to_numpy()[m], .5), "middle, this version": q(T[f"{c}, {n}"].to_numpy()[m], .5), "middle change": q(z, .5), "95% of changes under (size)": q(abs(z), .95), "changes by over 30°, %": 100 * (w * (abs(z) > 30)).sum() / w.sum()})
    save(pd.DataFrame(H), "slow_frame_versions"); H = []
    for T, Z, what, o in ((P, G_, "games", off), (K, C_, "combine", co)):
        c0 = flat(Z, 0); check = whole(*running(c0[0], used(*c0, 0), o), o)[0]; assert np.nanmax(np.abs(check - T[f"total, {first}"])) < 1e-3, "not the same directions"; pos = T.position.to_numpy()
        for i, m in ((1, "0.5x"), (2, "1x")):
            z = flat(Z, i)
            for n, least in VERSIONS.items():
                for c, v in zip(MEAS, whole(*running(z[0], used(*z, least), o), o)):
                    a, v0 = v - T[f"{c}, {n}"].to_numpy(), T[f"{c}, {n}"].to_numpy()
                    for p, k in [("six positions equally", pos != "LB")] + [(p, pos == p) for p in POS if (pos == p).any()]:
                        k = k & np.isfinite(a); w = even(pos[k]); q = lambda x, y: np.quantile(x, y, weights=w, method="inverted_cdf"); H.append({"data": what, "noise": m, "slow frames": n, "what": c, "position": p, "number": int(k.sum()), "middle without noise": q(v0[k], .5), "middle change": q(a[k], .5), "middle size of change": q(abs(a[k]), .5), "95% of sizes under": q(abs(a[k]), .95), "changes by over 30°, %": 100 * (w * (abs(a[k]) > 30)).sum() / w.sum(), "rank correlation": np.mean([spearmanr(v0[k & (pos == x)], v[k & (pos == x)])[0] for x in np.unique(pos[k])])})
    save(pd.DataFrame(H), "noise"); say("noise tables done")
    # ---- by frame since the snap, and by speed
    W = []; fr = F.frame.to_numpy()
    for n in VERSIONS:
        t = G[n][0]; cols = {"total, running": "total_running", "net, running": "net_running", "total, last 0.5 s": "total_last_0.5_s", "net, last 0.5 s": "net_last_0.5_s"}; z = pd.DataFrame({"position": g, "frame": fr} | {k: t[c].to_numpy() for k, c in cols.items()}).groupby(["position", "frame"])
        for k in cols:
            a = z[k].quantile(np.array(Q) / 100).unstack().set_axis(list(PC.values()), axis=1); a.insert(0, "plays with a value", z[k].count()); W.append(a.reset_index().assign(**{"slow frames": n, "what": k}))
    save(pd.concat(W)[["slow frames", "what", "position", "frame", "plays with a value", *PC.values()]], "by_frame"); band = pd.cut(s, BANDS, labels=BAND_NAMES, right=False).astype(str); W = []
    series, rate = {}, F.rate_of_turn_unsigned.to_numpy()
    for n in VERSIONS:                                      # both measures on the same frames: used, window full, rate known
        v = G[n][0]["net_last_0.5_s"].to_numpy(float) / .5; q = G[n][2] & np.isfinite(v) & np.isfinite(rate); series |= {(n, "rate of turn, frame by frame"): (rate, q), (n, "net over 0.5 s"): (v, q)}
    for (n, k), (v, q) in series.items():
        for p, m0 in [("six positions equally", g != "LB")] + [(p, g == p) for p in POS]:
            for h in BAND_NAMES:
                m = m0 & q & (band == h) & np.isfinite(v)
                if m.sum() >= 50: x = np.quantile(v[m], [.5, .95], weights=even(g[m]), method="inverted_cdf"); W.append({"slow frames": n, "measure": k, "position": p, "speed, yd/s": h, "frames": int(m.sum()), "middle": x[0], "95%": x[1]})
    save(pd.DataFrame(W), "by_speed"); say("by frame and by speed done")
    # ---- overlap with path and speed
    seg = pd.read_parquet(rep / "path/step4/segment_types.parquet", filters=[("method", "==", "C yards"), ("level", "==", "few"), ("limit", "==", .04)], columns=["id", "yd"]); pts = pd.read_parquet(out_dir(cfg, "data") / "path_points.parquet").sort_values(["id", "i"]).groupby("id"); a, b = pts[["x", "y"]].first().reindex(ids), pts[["x", "y"]].last().reindex(ids)
    P["path length"] = seg.groupby("id").yd.sum().reindex(ids).to_numpy(); P["path length minus straight line"] = P["path length"] - np.hypot(b.x - a.x, b.y - a.y).to_numpy(); sp = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet", columns=["side", "play_or_rep", "kind", "position", "start_frame", "end_frame", "type_plain"]).query("side == 'game'"); P["speed cuts"] = (sp.groupby("play_or_rep").size().reindex(ids) - 1).to_numpy(); assert P[["path length", "speed cuts"]].notna().all().all() and P["path length minus straight line"].min() > -1e-6
    W = []
    for n in VERSIONS:
        for c in MEAS:
            for o in ("path length", "path length minus straight line", "frames", "speed cuts"):
                x = {p: spearmanr(*P.loc[(P.position == p) & P[f"{c}, {n}"].notna(), [f"{c}, {n}", o]].to_numpy().T)[0] for p in POS}; W.append({"slow frames": n, "what": c, "against": o} | x | {"average of six": np.mean([x[p] for p in SIX])})
    save(pd.DataFrame(W), "overlap_whole_plays"); st = pd.read_parquet(rep / "path/step5/segment_plays.parquet", columns=["id", "type", "pos_group", "start_frame", "end_frame"]).rename(columns={"id": "play", "pos_group": "position"}); sp = sp[(sp.kind == "finished") & (sp.position != "LB")].rename(columns={"play_or_rep": "play", "type_plain": "type"}); W, V = [], []
    assert len(st) == 24042
    for what, z in (("path, 181 types", st), ("speed, 156 types", sp)):
        z = z.reset_index(drop=True); i = np.searchsorted(ids, z.play); f0, f1 = (np.floor(z[c].to_numpy(float) + .5).astype(int) for c in ("start_frame", "end_frame")); assert (ids[i] == z.play).all() and (f1 < np.diff(off)[i]).all() and (f1 > f0).all(); pos = z.position.to_numpy().astype(str)
        for n, least in VERSIONS.items():
            a, agree, t, m = inside(d, used(d, s, least), off[i] + f0, off[i] + f1); V.append(pd.DataFrame({"kind": what, "slow frames": n, "play": z.play, "position": pos, "type": z.type, "start_frame": f0, "end_frame": f1, "average_angle": a, "agreement": agree, "total": t, "net": m}))
            for c, v in (("average angle", a), ("total", t), ("net", m)):
                x = left_inside(v, z.type.to_numpy(), pos); y = np.mean([left_inside(v, z.type.to_numpy(), pos, np.random.default_rng([0, k])) for k in range(20)], 0); ok = np.isfinite(v)
                W.append({"types": what, "slow frames": n, "what": c, "segments": int(ok.sum()), "no value": int((~ok).sum()), "middle, all segments": np.quantile(v[ok], .5, weights=even(pos[ok]), method="inverted_cdf"), "left inside, squares, %": x[0], "shuffled types, squares, %": y[0], "left inside, plain distance, %": x[1], "shuffled types, plain distance, %": y[1], "average angle unclear (agreement under 0.5), %": 100 * np.mean(agree[ok] < .5)})
    save(pd.DataFrame(W), "overlap_types"); pd.concat(V).to_parquet(od / "segments.parquet", index=False); say("overlap done")
    # ---- frames of the drawn plays
    ex, cnt = picks(P, gp); save(ex, "examples"); save(cnt, "example_groups"); shown = json.loads((rep / "angle/explore_v2/counts.json").read_text())["shown"]; go = pd.read_csv(rep / "angle/explore_v2/slow_and_go.csv")["drawn plays"]; go = {p: [int(x) for x in q.split(",")] for p, q in zip(POS, go)}; assert {22147, 74873, 72982, 138778, 126411} <= set(sum(go.values(), []))
    (od / "drawn_plays.json").write_text(json.dumps({"random": shown, "slow and go": go}, indent=1)); want = np.unique(sum(shown.values(), []) + sum(go.values(), []) + ex.play.tolist()); keys = ["game_id", "play_id", "nfl_id"]; w = u[u.unit_id.isin(want)].merge(pd.read_csv(raw(cfg, "player_play.csv"), usecols=[*keys, "play_direction"]), on=keys, how="left", validate="1:1").set_index("unit_id").play_direction; out = []
    for i in want:
        j = np.searchsorted(ids, i); t = tr[j]; q = t["k"] >= 0; x, y = own_way(t["x"][q], t["y"][q], w[i] == "left", t["pos_group"] in DEFENSE); z = F.iloc[off[j]:off[j + 1]].assign(x=x, y=y)
        for n, f in FILE.items():
            for c in ("total_running", "net_running", "total_last_0.5_s", "net_last_0.5_s"): z[f"{c}|{n}"] = G[n][0][c].to_numpy()[off[j]:off[j + 1]]
        out.append(z)
    pd.concat(out).to_parquet(od / "drawn_frames.parquet", index=False); say("numbers done")


if __name__ == "__main__":
    main()
