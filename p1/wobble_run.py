"""Angle layer: is wobble at low speed a real problem? Numbers and tables (LOG.md, 2026-12-23). Look only; the settled curves are only read.

    .venv/bin/python -m p1.wobble_run        -> out/reports/angle/turns/wobble/, then p1.wobble_plots draws and writes the report
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, data, wobble as W
from .angle import own_way, short_way
from .angle_cut import curves
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .preprocess import smooth
from .speed_explore import POS
from .turning_run import SIX, even

LINES, ANGLES, DATA = (.5, 1.0, 1.5), ("ours", "vendor's"), ("games", "combine")
SIXN = "six positions equally"
FROM = {"raw step into the frame": (1, 0), "raw step out of the frame": (0, 1), "raw, frame before to frame after": (1, 1)}
SMOOTH = {"smoothed, 5 frames (ours)": (5, 0), "ours, one frame earlier": (5, -1), "ours, one frame later": (5, 1), "smoothed, 7 frames": (7, 0), "smoothed, 9 frames": (9, 0), "smoothed, 11 frames": (11, 0)}
ROUND = "(what rounding to 0.01 yd alone would give)"
SPEEDS = [0, .5, 1, 2, 4, np.inf]
SPEED_NAMES = ["under 0.5", "0.5 to 1", "1 to 2", "2 to 4", "over 4"]
E = W.EDGES
STEP = [f"{a:g} to {b:g}" if np.isfinite(b) else f"{a:g} and over" for a, b in zip(E[:-1], E[1:])]


def w_unit(a):
    """One play or rep: every frame's numbers, its slow stretches, and those stretches rebuilt with one clean turn."""
    i, c, raw, nm = a; d, v, held, filled = c["direction"], c["speed"], c["held"], c["filled"]; ok = np.isfinite(d).all(); n = len(d); st, sv = (W.steps(d) if ok else np.full(n, np.nan)), W.steps(raw["dir"][-n:]); u = W.usable(held, filled) & ok; free = ~held & ~filled & ok; dv = raw["dir"][-n:]
    F = {"speed": v, "ours": np.where(u, np.abs(st), np.nan), "vendor's": np.where(u, np.abs(sv), np.nan), "angle_gap": np.where(free, np.abs(short_way(d - dv)), np.nan), "step_gap": np.where(u, np.abs(short_way(st - sv)), np.nan), "signed_gap": np.where(u, st - sv, 0.0), "free": ~held, "still_raw": W.not_moving(raw["x"], raw["y"])[-n:], "still_vendor": raw["s"][-n:] == 0}
    for k, (b, f) in FROM.items(): F[k] = np.abs(short_way(W.raw_way(raw["x"], raw["y"], b, f)[-n:] - dv))
    j = np.random.default_rng([5, i]).uniform(-.005, .005, (2, len(raw["x"]))); F[ROUND] = np.abs(short_way(W.raw_way(raw["x"], raw["y"], 1, 1) - W.raw_way(raw["x"] + j[0], raw["y"] + j[1], 1, 1)))[-n:]
    F["held change"] = np.where(held & np.r_[False, held[:-1]], np.abs(sv), np.nan)
    H = {w: W.heading(raw["x"], raw["y"], sg_window=w)[0] for w in (5, 7, 9, 11)}
    for k, (w, m) in SMOOTH.items(): h = H[w]; h = h if m == 0 else np.r_[np.nan, h[:-1]] if m == -1 else np.r_[h[1:], np.nan]; F[k] = np.abs(short_way(h[-n:] - dv))
    S = []; rng = np.random.default_rng([4, i])
    if ok:
        for line in LINES:
            for x, y in W.slow(v, held, line):
                before, after = W.beside(v, x, y); r = {"unit": i, "line": line, "first": x, "last": y, "before": before is not None, "after": after is not None}
                if before and after:
                    for nme, dd, s in (("ours", d, st), ("vendor's", dv, sv)): r |= dict(zip((f"lasting {nme}", f"inside {nme}", f"whole {nme}", f"net {nme}"), W.measure(dd, s, x, y, before, after)))
                    r["lasting ours, whole run"] = W.lasting(d, *W.beside(v, x, y, True)); r |= {"before_from": before[0], "after_to": after[1]}
                    lo, hi = max(before[0] - 5, 0), min(after[1] + 5, n - 1); corner = x + int(np.argmin(v[x:y + 1])) - lo; px, py = W.one_turn(v[lo:hi + 1], corner, r["lasting ours"], rng.uniform(0, 360)); sh = lambda q: (q[0] - lo, q[1] - lo)
                    for m in (0, .5, 1.0):
                        q = (px, py) if m == 0 else cutnoise.add_tracking_noise(px, py, nm, m, rng); h = W.heading(*q)[0]
                        if np.isfinite(h).all(): z = W.measure(h, W.steps(h), x - lo, y - lo, sh(before), sh(after)); r |= {f"lasting {m:g}x": z[0], f"inside {m:g}x": z[1], f"whole {m:g}x": z[2]}
                S.append(r)
    return F, S


def w_straight(a):
    nm, m, seed = a; rng = np.random.default_rng([8, seed]); r = [W.straight(v, rng.uniform(0, 360), 56, nm, m, rng) for v in np.arange(0, 12.001, .05) for _ in range(5)]; return m, *(np.concatenate([z[j] for z in r]) for j in (0, 1))


def q3(x, w, qs=(.5, .75, .95)):
    return np.quantile(x, qs, weights=w, method="inverted_cdf") if len(x) else [np.nan] * len(qs)


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "angle", "turns", "wobble"); an = od.parents[1]; save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f"); nm = cutnoise.noise_model(cfg)
    base = pd.read_parquet(an / "turning/plays.parquet"); ids, gp = base.play.to_numpy(), base.position.to_numpy().astype(str); tr = data.game_trajectories(data.game_units(cfg).set_index("unit_id").reindex(ids).reset_index(), cfg, pre_snap=True); K = pd.read_parquet(an / "turning/reps.parquet"); r = data.drill_reps(cfg); lb = r[r.pos_group == "LB"]; ct = {t["id"]: t for t in data.drill_trajectories(r, cfg)}; assert_dev(tr); assert_dev(list(ct.values())); assert [t["id"] for t in tr] == ids.tolist() and len(lb) == 37
    turn = np.load(an / "v1/part2/work_curves.npz")["turn"]; J, meta = {}, {}; cols = ("direction", "speed", "held", "filled", "x", "y", "turned")
    for w, key in (("games", "play"), ("combine", "rep_id")):
        C = pd.read_parquet(an / f"v1/part1/curves_{w}.parquet", columns=[key, *cols]); k = C[key].to_numpy(); o = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1, len(k)]; A = {c: C[c].to_numpy() for c in cols}; c = [{n: A[n][a:b] for n in cols} for a, b in zip(o[:-1], o[1:])]
        if w == "games": assert np.array_equal(k[o[:-1]], ids); T, g, who, drill = tr, gp, ids, np.full(len(ids), "")
        else: assert np.array_equal(k[o[:-1]], K.rep_id); T = [ct[i] for i in (*K.rep_id, *lb.rep_id)]; c += [curves(np.arange(len(t["x"])), t["x"], t["y"]) for t in T[len(K):]]; g = np.r_[K.position.to_numpy().astype(str), np.full(len(lb), "LB")]; who = np.r_[K.rep_id, lb.rep_id]; drill = np.r_[K.drill, lb.drill_name].astype(str)
        for t, z in zip(T, c): assert len(t["x"]) >= len(z["direction"]) and (w == "games" or len(t["x"]) == len(z["direction"]))
        year = np.full(len(g), "") if w == "games" else np.r_[K.years, np.where(lb.event_id.astype(str).str[:4] == "2025", "2025", "2023-24")].astype(str); J[w] = [(i, z, {q: t[q] for q in ("x", "y", "s", "dir")}, nm) for i, (t, z) in enumerate(zip(T, c))]; meta[w] = dict(g=g, who=who, drill=drill, year=year, n=np.array([len(z["speed"]) for z in c]), c=c, T=T)
    # the saved speed has to come back from the raw x and y with our smoothing
    j = J["games"][5]; vx, vy = smooth(j[2]["x"], j[2]["y"])[2:4]; assert np.abs(np.hypot(vx, vy)[-len(j[1]["speed"]):] - j[1]["speed"]).max() < 1e-6; say("read")
    with Pool(10) as pool:
        sim = pool.map_async(w_straight, [(nm, m, s) for m in (0, .5, 1.0) for s in range(8)], chunksize=1); O = {w: pool.map(w_unit, J[w], chunksize=100) for w in DATA}; sim = sim.get()
    say("measured"); D = {}; M = {m: [np.concatenate([z[j] for z in sim if z[0] == m]) for j in (1, 2)] for m in (0, .5, 1.0)}; blank = {m: int((~np.isfinite(v[0])).sum()) for m, v in M.items()}; M = {m: [x[np.isfinite(v[0])] for x in v] for m, v in M.items()}
    for w in DATA:
        m = meta[w]; F = pd.DataFrame({c: np.concatenate([f[c] for f, _ in O[w]]) for c in O[w][0][0]}); F["position"], F["unit"] = np.repeat(m["g"], m["n"]), np.repeat(np.arange(len(m["g"])), m["n"]); S = pd.DataFrame(sum((s for _, s in O[w]), [])); S["position"], S["id"], S["drill"] = m["g"][S.unit], m["who"][S.unit], m["drill"][S.unit]; D[w] = F, S; assert (F.ours.notna() == F["vendor's"].notna()).all()
    cats = lambda g: [(SIXN, g != "LB")] + [(p, g == p) for p in POS]; wt = lambda g: even(g); T1, T2, T3, T4, T5, T6, G2 = [], [], [], [], [], [], []
    # ---- 1 and 2: by speed step
    B = {m: np.digitize(v[1], E) - 1 for m, v in M.items()}
    for w in DATA:
        F, S = D[w]; b, g = np.digitize(F.speed, E) - 1, F.position.to_numpy().astype(str); ok = F.ours.notna().to_numpy(); fy = np.repeat(meta[w]["year"], meta[w]["n"])
        for name, m in cats(g) + ([(y, (g != "LB") & (fy == y)) for y in ("2023-24", "2025")] if w == "combine" else []):
            for k in range(len(STEP)):
                i = np.flatnonzero(m & ok & (b == k)); W_ = (1 / pd.Series(g[m & ok]).value_counts())[g[i]].to_numpy() if name not in POS else np.ones(len(i)); row = {"data": w, "position": name, "speed, yd/s": STEP[k], "frames": len(i)}
                if not len(i): continue
                for a in ANGLES: x = F[a].to_numpy()[i]; row |= dict(zip((f"{a}: middle", f"{a}: 75%", f"{a}: 95%"), q3(x, W_))) | {f"{a}: average": np.average(x, weights=W_)}
                for z in (.5, 1.0): x = M[z][0][B[z] == k]; row |= dict(zip((f"wobble {z:g}x: middle", f"wobble {z:g}x: 75%", f"wobble {z:g}x: 95%"), q3(x, np.ones(len(x))))) | {f"wobble {z:g}x: average": x.mean() if len(x) else np.nan}
                T1.append(row); r2 = {"data": w, "position": name, "speed, yd/s": STEP[k], "frames": len(i)}
                for c, t in (("angle_gap", "angle"), ("step_gap", "change")): x = F[c].to_numpy()[i]; f = np.isfinite(x); mid = q3(x[f], W_[f], (.5, .95)); r2 |= {f"{t} gap: middle": mid[0], f"{t} gap: 95%": mid[1]} | {f"{t} gap: over {y}°, %": 100 * np.average(x[f] > y, weights=W_[f]) for y in (15, 30, 90)}
                T2.append(r2)
        # ---- where the vendor's dir comes from
        sb = np.digitize(F.speed, SPEEDS) - 1; free = F.angle_gap.notna().to_numpy() & (g != "LB")
        for wn, ym in [(w, free)] + ([(f"combine, {y}", free & (fy == y)) for y in ("2023-24", "2025")] if w == "combine" else []):
          for k, n in enumerate(SPEED_NAMES):
            for c in (*FROM, *SMOOTH, ROUND): i = np.flatnonzero(ym & (sb == k)); x = F[c].to_numpy()[i]; f = np.isfinite(x); ww = even(g[i])[f]; G2.append({"data": wn, "speed, yd/s": n, "compared with": c, "frames": len(i), "no direction, %": 100 * (~f).mean(), "gap to the vendor's: middle": q3(x[f], ww, (.5,))[0], "95%": q3(x[f], ww, (.95,))[0], "within 0.05°, %": 100 * np.average(x[f] < .05, weights=ww), "within 1°, %": 100 * np.average(x[f] < 1, weights=ww)})
        hc = F["held change"].to_numpy(); hk = np.isfinite(hc); sr, sv0 = F.still_raw.to_numpy(), F.still_vendor.to_numpy()
        for n, x in (("after the hold: raw x and y don't move, 2 frames on either side", F["vendor's"].to_numpy()[sr & ok]), ("after the hold: the vendor's speed is 0", F["vendor's"].to_numpy()[sv0 & ok]), ("held at the snap: all", hc[hk]), ("held at the snap: raw x and y don't move, 2 frames on either side", hc[hk & sr]), ("held at the snap: the vendor's speed is 0", hc[hk & sv0])): T6.append({"data": w, "frames where": n, "frames": len(x)} | ({"vendor's change per frame: middle": np.median(x), "95%": np.quantile(x, .95), "exactly 0, %": 100 * (x == 0).mean(), "over 1°, %": 100 * (x > 1).mean()} if len(x) else {}))
        # ---- 3: slow stretches
        for line in LINES:
            s = S[S.line == line]; q = s[s.before & s.after]; gs = s.position.to_numpy().astype(str); held = np.concatenate([z["held"] for z in meta[w]["c"]])
            for name, m in cats(gs): z = s[m]; T3.append({"data": w, "line, yd/s": line, "position": name, "slow stretches": len(z), "qualify": int((z.before & z.after).sum()), "don't qualify": int((~(z.before & z.after)).sum()), "no fast run before": int((~z.before & z.after).sum()), "none after": int((z.before & ~z.after).sum()), "neither": int((~z.before & ~z.after).sum()), "middle length, frames": np.median((z["last"] - z["first"] + 1)[z.before & z.after]) if (z.before & z.after).any() else np.nan})
            gq = q.position.to_numpy().astype(str); u = {a: (q[f"inside {a}"] - q[f"lasting {a}"]).to_numpy() for a in (*ANGLES, "0x", "0.5x", "1x")}; uw = {a: (q[f"whole {a}"] - q[f"lasting {a}"]).to_numpy() for a in (*ANGLES, "0x", "0.5x", "1x")}
            for name, m in cats(gq):
                if not m.any(): continue
                W_ = wt(gq[m]); sh = lambda t: 100 * np.average(t[m], weights=W_)
                for kind, ex in (("inside the slow stretch", u), ("from before to after", uw)):
                    for a in ex:
                        la = q[f"lasting {a}"].to_numpy(); f = np.isfinite(ex[a]); eg, lg = W.group(np.nan_to_num(ex[a])), W.group(np.nan_to_num(la)); W_ = wt(gq[m & f]); sh = lambda t: 100 * np.average(t[m & f], weights=W_); row = {"data": w, "line, yd/s": line, "position": name, "turning counted": kind, "angle": a if a in ANGLES else f"one clean turn, {a} noise", "stretches": int((m & f).sum())}
                        T4.append(row | {f"lasting {n}, %": sh(lg == k) for k, n in enumerate(W.GROUPS)} | {f"extra {n}, %": sh(eg == k) for k, n in enumerate(W.GROUPS)} | {f"lasting {W.GROUPS[i]}, extra {W.GROUPS[k]}, %": sh((lg == i) & (eg == k)) for i in range(3) for k in range(3)} | {"extra: middle": q3(ex[a][m & f], W_, (.5,))[0], "turned over 180° one way in all, %": sh(np.abs(q[f"net {a}"]) > 180) if a in ANGLES else np.nan, "extra over 90° and turned over 180° one way, %": sh((np.abs(q[f"net {a}"]) > 180) & (eg == 2)) if a in ANGLES else np.nan, "extra over 90° with the whole fast run, %": sh(ex[a] + la - q["lasting ours, whole run"].to_numpy() >= 90) if a == "ours" else np.nan})
                W_ = wt(gq[m]); sh = lambda t: 100 * np.average(t[m], weights=W_)
                A_, B_ = [[W.group(e[a]) for a in ANGLES] for e in (u, {a: q[f"lasting {a}"].to_numpy() for a in ANGLES})]; ch = lambda p: sum(np.average(p[0][m] == k, weights=W_) * np.average(p[1][m] == k, weights=W_) for k in range(3)) * 100
                T5.append({"data": w, "line, yd/s": line, "position": name, "stretches": int(m.sum()), "same lasting group, %": sh(B_[0] == B_[1]), "same extra group, %": sh(A_[0] == A_[1]), "by chance, %": ch(A_), "both the same, %": sh((A_[0] == A_[1]) & (B_[0] == B_[1])), "over 90° extra in ours, %": sh(A_[0] == 2), "of those, also in the vendor's, %": 100 * np.average(A_[1][m & (A_[0] == 2)] == 2, weights=W_[(A_[0] == 2)[m]]) if (m & (A_[0] == 2)).any() else np.nan, "over 90° extra in the vendor's, %": sh(A_[1] == 2)} | {f"ours {W.GROUPS[i]}, vendor's {W.GROUPS[k]}, %": sh((A_[0] == i) & (A_[1] == k)) for i in range(3) for k in range(3)})
    # ---- running totals that end far apart, and swings that went one way
    RT, OW = [], []
    for w in DATA:
        F, S = D[w]; un, nu = meta[w]["g"], len(meta[w]["g"]); end = np.abs(np.bincount(F.unit, F.signed_gap, nu)); big = np.abs(F.signed_gap.to_numpy()) > 180; low = np.full(nu, np.inf); np.minimum.at(low, F.unit.to_numpy(), np.where(F.free, F.speed, np.inf))
        for name, m in cats(un): W_ = wt(un[m]); h = end[m] > 180; RT.append({"data": w, "position": name, "plays or reps": int(m.sum()), "end gap, °: middle": q3(end[m], W_, (.5,))[0], "95%": q3(end[m], W_, (.95,))[0], "over 180° apart, %": 100 * np.average(h, weights=W_), "number": int(h.sum()), "of those, lowest speed under 0.5, %": 100 * (low[m][h] < .5).mean() if h.any() else np.nan, "all others, lowest speed under 0.5, %": 100 * (low[m][~h] < .5).mean()})
        q = S[(S.line == 1) & S.before & S.after & (S.position != "LB")]; e = q[q["inside ours"] - q["lasting ours"] >= 90]; one = e["net ours"].abs() / e["whole ours"]; OW.append({"data": w, "stretches over 90° extra": len(e), "turned over 180° one way": int((e["net ours"].abs() > 180).sum()), "at least 90% of the turning one way": int((one >= .9).sum()), "at most half of it one way in the end": int((one <= .5).sum()), "middle length, frames": e.eval("last - first + 1").median(), "all qualifying, middle length": q.eval("last - first + 1").median()})
    save(RT, "running_total_end"); save(OW, "one_way")
    # ---- 5: how big
    H, TT = [], []
    for w in DATA:
        F, S = D[w]; g, un = F.position.to_numpy().astype(str), meta[w]["g"]; free = F.free.to_numpy(); nf = np.bincount(F.unit, free); start = np.r_[0, np.cumsum(meta[w]["n"])]
        for line in LINES:
            s = S[(S.line == line)].copy(); s["n"] = s["last"] - s["first"] + 1; ex, la = (s["inside ours"] - s["lasting ours"]).to_numpy(), s["lasting ours"].to_numpy(); evx = (s["inside vendor's"] - s["lasting vendor's"]).to_numpy(); q = (s.before & s.after).to_numpy(); P = {"any slow stretch": np.ones(len(s), bool), "qualifying": q, "extra 30 to 90°": q & (ex >= 30) & (ex < 90), "extra over 90°": q & (ex >= 90), "extra over 90°, lasting under 30°": q & (ex >= 90) & (la < 30), "extra over 90° in ours and the vendor's": q & (ex >= 90) & (evx >= 90)}
            for n, m in P.items():
                fr = np.bincount(s.unit[m], s.n[m], len(un)); has = fr > 0
                for name, z in cats(un): per = [(100 * fr[(un == p) & z].sum() / nf[(un == p) & z].sum(), 100 * has[(un == p) & z].mean()) for p in (SIX if name == SIXN else [name])]; H.append({"data": w, "line, yd/s": line, "slow stretches with": n, "position": name, "frames, %": np.mean([p[0] for p in per]), "plays or reps, %": np.mean([p[1] for p in per]), "number of plays or reps": int(has[z].sum())})
        cov = np.zeros(len(F), bool)
        for t in S[(S.line == 1) & S.before & S.after].itertuples(): a0 = start[t.unit]; cov[a0 + t.first:a0 + t.last + 1] = True
        for name, z in cats(g):
            row = {"data": w, "position": name}; ps = SIX if name == SIXN else [name]; v1 = np.nan_to_num(F.ours.to_numpy()); u1 = F.speed.to_numpy() < 1; row["of ours under 1, in stretches that qualify, %"] = np.mean([100 * v1[(g == p) & u1 & cov].sum() / v1[(g == p) & u1].sum() for p in ps])
            for y in (.5, 1, 2):
                lo = F.speed.to_numpy() < y; row[f"frames under {y:g}, %"] = np.mean([100 * (lo & free)[g == p].sum() / free[g == p].sum() for p in ps])
                for a in ANGLES: v = np.nan_to_num(F[a].to_numpy()); row[f"{a}, under {y:g}, %"] = np.mean([100 * v[(g == p) & lo].sum() / v[g == p].sum() for p in ps])
            for z_ in (.5, 1.0): av = np.array([M[z_][0][B[z_] == k].mean() if (B[z_] == k).any() else 0 for k in range(len(STEP))]); e = np.where(F.ours.notna(), av[np.digitize(F.speed, E) - 1], 0); v = np.nan_to_num(F.ours.to_numpy()); lo = F.speed.to_numpy() < 1; row[f"wobble alone at {z_:g}x would make, under 1, % of ours there"] = np.mean([100 * e[(g == p) & lo].sum() / v[(g == p) & lo].sum() for p in ps]); row[f"the same at {z_:g}x, 1 and over"] = np.mean([100 * e[(g == p) & ~lo].sum() / v[(g == p) & ~lo].sum() for p in ps])
            TT.append(row)
    C = [{"data": w, "plays or reps": len(meta[w]["g"]), "frames": int(meta[w]["n"].sum()), "held at the snap, left out": int((~D[w][0].free).sum()), "no direction (filled)": int(sum(z["filled"].sum() for z in meta[w]["c"])), "no curve at all": int(sum(~np.isfinite(z["direction"]).all() for z in meta[w]["c"])), "made-up frames with no direction, 0.5x and 1x": f"{blank[.5]} and {blank[1.0]}", "vendor's dir blank": int(sum(np.isnan(t["dir"]).sum() for t in meta[w]["T"]))} for w in DATA]
    for t, n in ((C, "counts"), (T1, "change_by_speed"), (T2, "against_vendor"), (G2, "vendor_source"), (T6, "vendor_still"), (T3, "slow_stretches"), (T4, "groups"), (T5, "same_group"), (H, "how_common"), (TT, "share_of_turning")): save(t, n)
    say("tables")
    # ---- 4: which plays to draw
    rng = np.random.default_rng(0); S = D["games"][1]; s1 = S[(S.line == 1) & S.before & S.after]; sw = s1[(s1["inside ours"] - s1["lasting ours"]) >= 90]; draw = {}
    for p in POS: a = np.flatnonzero(gp == p); b = np.unique(sw.unit[sw.position == p]); draw[f"{p} random"] = rng.permutation(a)[:4].tolist(); draw[f"{p} swing"] = rng.permutation(b)[:4].tolist()
    f = np.flatnonzero(K.drill == "FORTY_YARD_DASH"); draw["forty"] = rng.permutation(f)[:4].tolist(); out = []
    for n, v in draw.items():
        w = "combine" if n == "forty" else "games"; m = meta[w]
        for i in v:
            c, L = m["c"][i], m["n"][i]; dv = m["T"][i]["dir"][-L:]; left = turn[i] if w == "games" else 0; x, y = own_way(c["x"], c["y"], bool(left), False); k = np.flatnonzero(~c["held"])[0]; add = lambda s: np.r_[np.zeros(k + 1), np.cumsum(s[k + 1:])]
            st, sv = W.steps(c["direction"]), W.steps(dv); st[:k + 1], sv[:k + 1] = np.nan, np.nan; out.append(pd.DataFrame({"what": n, "id": int(m["who"][i]), "position": m["g"][i], "frame": np.arange(L), "x": x, "y": y, "speed": c["speed"], "held": c["held"], "direction": (c["direction"] + left) % 360, "vendor_direction": (dv + left) % 360, "change": st, "vendor_change": sv, "total": add(st), "vendor_total": add(sv)}))
    pd.concat(out).to_parquet(od / "drawn.parquet", index=False); (od / "drawn_plays.json").write_text(json.dumps({n: [int(meta["combine" if n == "forty" else "games"]["who"][i]) for i in v] for n, v in draw.items()}, indent=1))
    for w in DATA: F, S = D[w]; F["year"] = np.repeat(meta[w]["year"], meta[w]["n"]); F[["position", "year", "speed", *ANGLES, "angle_gap"]].astype({c: np.float32 for c in ("speed", *ANGLES, "angle_gap")}).to_parquet(od / f"frames_{w}.parquet", index=False); S.drop(columns="unit").to_parquet(od / f"slow_stretches_{w}.parquet", index=False)
    say("done")


if __name__ == "__main__":
    main()
