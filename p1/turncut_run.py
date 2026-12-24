"""Angle layer: splitting a play into turns and holds. Numbers and tables (LOG.md, 2026-12-23). The settled curves are only read; nothing is locked.

    .venv/bin/python -m p1.turncut_run [sample]     -> out/reports/angle/turns/cutting/ (sample: a small try, in cutting/sample/), then p1.turncut_plots
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, data, turncut as T
from .angle import own_way
from .angle_cut import curves
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .speed_explore import POS
from .turning_run import SIX, even

SIXN, NOISE, NAMED = "six positions equally", (.5, 1.), {"OL": 58005, "WR": [24898, 12098]}
SET, M4 = T.SETTINGS, T.METHODS
COLS = ("found", "split", "joined", "other way", "given", "invented", "real")


def signal(c):
    """Running total from the first frame after the hold, that frame, and whether it exists."""
    k = int(c["held"].sum()); r = np.asarray(c["turned"][k:], float); return k, (r - r[0] if len(r) and np.isfinite(r).all() else np.zeros(0))


def w_made(a):
    """One made-up play, both noise levels: counts for every setting, and the turns themselves."""
    i, half, speed, first, nt, slow, seed, nm = a; rng = np.random.default_rng([31, seed]); p = T.plan(rng, nt)
    while T.needs(p) > len(speed) - first: p = T.plan(rng, nt)          # never true here: the play was picked long enough
    d, t = T.lay(rng, p, speed, first, slow); k, x, y = T.positions(speed, d, rng.uniform(0, 360)); out = []
    low = np.array([speed[u:v + 1].min() for u, v in t]); gap = np.array([min(t[j, 0] - t[j - 1, 1] if j else 99, t[j + 1, 0] - t[j, 1] if j + 1 < nt else 99) for j in range(nt)])
    for q, m in enumerate(NOISE):
        c = curves(k, *cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng([32, seed, q]))); h, r = signal(c); ok = t[:, 1] > h; tt = np.maximum(t[ok] - h, 0); ts = p[0][ok].astype(float); D = T.find_all(r); Z = np.zeros((len(SET), len(COLS)), np.int32); E = []; easy = np.abs(ts) / p[1][ok] * 10 > 10
        for s, det in enumerate(D):
            ds = T.sizes(r, det); to, sp, jo, ot, fr, inv = T.match(tt, ts, det, ds); Z[s] = (to >= 0).sum(), sp.sum(), jo.sum(), ot.sum(), len(det), inv.sum(), len(tt); E.append((to, sp, jo, ot, det, ds, inv))
        out.append((Z, np.array([((e[0] >= 0) & easy).sum() for e in E]), easy.sum(), tt, ts, p[1][ok], p[2][ok], low[ok], gap[ok], np.abs(p[4])[:-1][ok] if nt else np.zeros(0), E, len(r), int((~ok).sum()), h))
    return i, half, nt, out


def w_real(a):
    """One play or rep: turns with the picked settings, clean and noisy, and turns per setting for the forties."""
    k, z, pick, nm, seed, noisy, every = a; out = []
    for m in (0, *NOISE) if noisy else (0,):
        c = z if m == 0 else curves(k, *cutnoise.add_tracking_noise(z["raw"][0], z["raw"][1], nm, m, np.random.default_rng(seed))); h, r = signal(c); D = [T.find(r, s) for s in pick]; out.append((h, len(r), [(d + h, T.sizes(r, d)) for d in D]))
    mir = [np.array_equal(T.find(-signal(z)[1], s) + out[0][0], d[0]) for s, d in zip(pick, out[0][2])]; return out, mir, [len(d) for d in T.find_all(signal(z)[1])] if every else None


def qs(x, w=None, q=(.05, .5, .95)):
    return np.quantile(x, q, weights=np.ones(len(x)) if w is None else w, method="inverted_cdf") if len(x) else [np.nan] * len(q)


def say_setting(s):
    m, a, b = s; return [f"cost {a:g}, line {b:g} deg/s", f"high {a:g}, low {b:g} deg/s", f"window {a:g} frames, line " + ("the play's average" if b < 0 else f"{b:g}°"), "none"][m]


def main():
    small = "sample" in sys.argv; t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); base = out_dir(cfg, "reports", "angle", "turns", "cutting"); od = base / "sample" if small else base; od.mkdir(exist_ok=True); an = base.parents[1]; save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f"); nm = cutnoise.noise_model(cfg)
    B = pd.read_parquet(an / "turning/plays.parquet"); ids, gp, who = B.play.to_numpy(), B.position.to_numpy().astype(str), B.player.to_numpy(); named = [NAMED["OL"], *NAMED["WR"]]; f = base / "plays_to_mark.csv"
    # ---- the 60 plays to mark come first and stay out of everything
    rng = np.random.default_rng(60); mark = np.concatenate([rng.permutation(ids[(gp == p) & ~np.isin(ids, named)])[:10] for p in SIX]); M = B.set_index("play").loc[mark, ["position", "player", "frames"]].reset_index()
    if f.exists(): assert np.array_equal(pd.read_csv(f).play, mark)
    keep = ~np.isin(ids, mark); cols = ("direction", "speed", "held", "filled", "x", "y", "turned"); turn = np.load(an / "v1/part2/work_curves.npz")["turn"]
    def read(w, key):
        C = pd.read_parquet(an / f"v1/part1/curves_{w}.parquet", columns=[key, *cols]); k = C[key].to_numpy(); o = np.r_[0, np.flatnonzero(k[1:] != k[:-1]) + 1, len(k)]; A = {c: C[c].to_numpy() for c in cols}; return k[o[:-1]], [{n: A[n][a:b] for n in cols} for a, b in zip(o[:-1], o[1:])]
    kid, G = read("games", "play"); assert np.array_equal(kid, ids); L = np.array([len(c["speed"]) for c in G]); tr = data.game_trajectories(data.game_units(cfg).set_index("unit_id").reindex(ids).reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist()
    def drawing(i): c = G[i]; x, y = own_way(c["x"], c["y"], bool(turn[i]), False); return pd.DataFrame({"play": ids[i], "position": gp[i], "frame": np.arange(L[i]), "x": x, "y": y, "direction": (c["direction"] + turn[i]) % 360, "turned": c["turned"], "held": c["held"]})
    if not small: M.to_csv(f, index=False); pd.concat([drawing(i) for i in np.flatnonzero(~keep)]).to_parquet(od / "to_mark.parquet", index=False)
    say("read"); use = np.flatnonzero(keep)
    # ---- made-up plays
    n = 400 if small else 6000; rng = np.random.default_rng(31); first = np.array([int(c["held"].sum()) for c in G]); six = keep & (gp != "LB"); up = np.unique(who[six]); half_of = dict(zip(rng.permutation(up), np.arange(len(up)) % 2)); hv = np.array([half_of.get(p, -1) for p in who]); free = L - first; pool_of = {(p, h): np.flatnonzero(six & (gp == p) & (hv == h)) for p in SIX for h in (0, 1)}; jobs, src = [], []
    for i in range(n):
        h, nt, p = i % 2, (i // 2) % 5, SIX[rng.integers(6)]; seed = i
        while True:                                                     # the plan is made again inside from the same seed
            need = T.needs(T.plan(np.random.default_rng([31, seed]), nt)); a = pool_of[p, h]; a = a[free[a] >= need + 2]
            if len(a) >= 5: break
            seed += n
        j = a[rng.integers(len(a))]; src.append(j); jobs.append((i, h, G[j]["speed"], first[j], nt, bool(rng.random() < .5), seed, nm))
    with Pool(9) as pool: made = pool.map(w_made, jobs, chunksize=20)
    say(f"{n} made-up plays"); half = np.array([z[1] for z in made]); nt = np.array([z[2] for z in made]); Z = np.array([[o[0] for o in z[3]] for z in made]); EZ = np.array([[o[1] for o in z[3]] for z in made]); ER = np.array([[o[2] for o in z[3]] for z in made]); score = lambda z: 200 * z[..., 0] / np.maximum(z[..., 4] + z[..., 6], 1)
    A = []; S1 = score(Z[half == 0].sum((0, 1))); pick = [int(max((s for s in range(len(SET)) if SET[s][0] == m), key=lambda s: S1[s])) for m in range(4)]; pp = [SET[s] for s in pick]
    for h in (0, 1):
        for q, nq in ((slice(None), "both"), (0, "0.5x"), (1, "1x")):
            z = Z[half == h][:, q]; z = z.reshape(-1, len(SET), len(COLS)); e, er = EZ[half == h][:, q].reshape(-1, len(SET)).sum(0), ER[half == h][:, q].sum(); empty = np.repeat(nt[half == h] == 0, 2 if nq == "both" else 1)
            for s, u in enumerate(z.sum(0)): A.append({"half": ("picking", "scoring")[h], "noise": nq, "method": M4[SET[s][0]], "a": SET[s][1], "b": SET[s][2], "setting": say_setting(SET[s]), "picked": s in pick, "score": score(u), "found, %": 100 * u[0] / u[6], "found, faster than drift, %": 100 * e[s] / er, "invented per play": u[5] / len(z), "invented per play with no turns": z[empty, s, 5].mean(), "split, %": 100 * u[1] / u[6], "joined, %": 100 * u[2] / u[6], "other way around, %": 100 * u[3] / u[6], "given turns per play": u[4] / len(z), "real turns per play": u[6] / len(z)})
    save(A, "settings"); (od / "picked.json").write_text(json.dumps({M4[s[0]]: s for s in pp}, indent=1)); say("picked: " + "; ".join(say_setting(s) for s in pp))
    for q, nq in enumerate(("0.5x", "1x")): s_ = score(Z[half == 0][:, q].sum(0)); say(f"best at {nq} alone: " + "; ".join(say_setting(SET[max((s for s in range(len(SET)) if SET[s][0] == m), key=lambda s: s_[s])]) for m in range(3)))
    # ---- one row per real turn of the scoring half
    rows = []
    for i, h, k, o in made:
        if h != 1: continue
        for q, (_, _, _, tt, ts, ln, sh, low, gap, dr, E, _, _, _) in enumerate(o):
            for m, s in enumerate(pick[:3]):
                to, sp, jo, ot, det, ds, inv = E[s]
                for j in range(len(tt)): d = to[j]; f_ = d >= 0; rows.append((i, NOISE[q], M4[m], abs(ts[j]), ln[j] / 10, T.SHAPES[sh[j]], low[j] < 1, low[j] < .5, gap[j] <= 5, dr[j], f_, sp[j], jo[j], ot[j], (det[d, 0] - tt[j, 0]) / 10 if f_ else np.nan, (det[d, 1] - tt[j, 1]) / 10 if f_ else np.nan, (det[d, 1] - det[d, 0] - ln[j]) / 10 if f_ else np.nan, abs(ds[d]) - abs(ts[j]) if f_ else np.nan))
    W = pd.DataFrame(rows, columns=["made", "noise", "method", "size", "length", "shape", "under_1", "under_05", "close", "drift", "found", "split", "joined", "other", "start_error", "end_error", "length_error", "size_error"]); W.to_parquet(od / "made_turns.parquet", index=False); BR, ER_ = [], []
    W["kind of speed"] = np.where(W.under_05, "under 0.5 yd/s", np.where(W.under_1, "0.5 to 1 yd/s", "1 yd/s or faster")); W["close to another"] = np.where(W.close, "within 0.5 s of another turn", "not close to another"); W["how fast"] = pd.cut(W["size"] / W.length, [0, 10, 30, 90, 300, 1000], labels=["10 deg/s or less", "10 to 30", "30 to 90", "90 to 300", "over 300"]).astype(str); W["noise level"] = W.noise.map({.5: "0.5x", 1.: "1x"}); W["all"] = "all"
    for by in ("all", "size", "length", "how fast", "kind of speed", "shape", "close to another", "drift", "noise level"):
        for (g, me), z in W.groupby([by, "method"], sort=True): BR.append({"by": by, "group": g, "method": me, "turns": len(z), "found, %": 100 * z.found.mean(), "split, %": 100 * z.split.mean(), "joined, %": 100 * z.joined.mean(), "other way around, %": 100 * z.other.mean()})
        for (g, me), z in W[W.found].groupby([by, "method"], sort=True):
            r = {"by": by, "group": g, "method": me, "found turns": len(z)}
            for c, t in (("start_error", "start, s"), ("end_error", "end, s"), ("length_error", "length, s"), ("size_error", "size, °")): a = qs(z[c]); r |= {f"{t}: middle": a[1], f"{t}: middle size of miss": z[c].abs().median(), f"{t}: 5%": a[0], f"{t}: 95%": a[2]}
            ER_.append(r)
    save(BR, "made_by_kind"); save(ER_, "made_errors"); save([{"method": me, "size": s, "length": l, "turns": len(z), "found, %": 100 * z.found.mean()} for (me, s, l), z in W.groupby(["method", "size", "length"])], "made_size_length")
    # ---- invented turns by speed, found turns by speed at the same mix, ranges
    inv_, hold_s, names = [], {}, ("under 0.5 yd/s", "0.5 to 1 yd/s", "1 yd/s or faster"); band = lambda v: 0 if v < .5 else 1 if v < 1 else 2
    for i, h, k, o in made:
        if h != 1: continue
        for q, z in enumerate(o):
            v = jobs[i][2][z[13]:]; inside = np.zeros(len(v), bool)
            for a_, b_ in z[3]: inside[a_ + 1:b_ + 1] = True
            for g in range(3): hold_s[q, g] = hold_s.get((q, g), 0) + (~inside & (np.digitize(v, [.5, 1]) == g)).sum() / 10
            for m, s in enumerate(pick[:3]):
                e = z[10][s]
                for (a_, b_), sz, bad in zip(e[4], e[5], e[6]):
                    if bad: inv_.append((m, q, band(v[a_:b_ + 1].min()), abs(sz), (b_ - a_) / 10))
    I = pd.DataFrame(inv_, columns=["m", "q", "g", "size", "length"]); save([{"method": M4[m], "noise": ("0.5x", "1x")[q], "lowest speed in the invented turn": names[g], "invented turns": len(z), "share of invented, %": 100 * len(z) / max(((I.m == m) & (I.q == q)).sum(), 1), "minutes of hold at that speed": hold_s[q, g] / 60, "invented per minute of hold": len(z) / hold_s[q, g] * 60, "size, °: middle": z["size"].median(), "size: 95%": z["size"].quantile(.95), "length, s: middle": z["length"].median()} for m in range(3) for q in range(2) for g in range(3) for z in [I[(I.m == m) & (I.q == q) & (I.g == g)]]], "made_invented")
    cell = W.groupby(["method", "size", "length", "kind of speed"]).found.agg(["mean", "size"]).unstack(); full = (cell["size"].fillna(0) >= 5).all(axis=1); cc = 100 * cell["mean"][full].groupby("method").mean(); cc["size and length pairs"] = full.groupby("method").sum(); save(cc.reset_index(), "made_speed_same_mix")
    H = Z[half == 1].sum(1); rng = np.random.default_rng(9); dr = rng.integers(len(H), size=(1000, len(H))); bs = np.array([score(H[d][:, pick[:3]].sum(0)) for d in dr]); save([{"score of": M4[a], "minus": M4[b], "difference": score(H[:, pick[a]].sum(0)) - score(H[:, pick[b]].sum(0)), "95% range": f"{np.quantile(bs[:, a] - bs[:, b], .025):+.1f} to {np.quantile(bs[:, a] - bs[:, b], .975):+.1f}"} for a, b in ((2, 0), (0, 1), (2, 1))], "made_score_ranges")
    paper = [{"method": M4[m] + ", the paper's setting"} | dict(zip(COLS, np.zeros(7, int))) for m in (1, 2)]; mt = [z for z in made if z[1] == 1]
    for z in mt:
        for o in z[3]:
            # method 2's paper setting is in the grid; method 3's needs the smallest size, so its small turns are dropped here
            for P, (m, ps, least) in zip(paper, ((1, T.PAPER[1], 0), (2, T.PAPER[2], 30))): e = o[10][SET.index(ps)]; big = np.abs(e[5]) >= least; to, sp, jo, ot, fr, inv = T.match(o[3], o[4], e[4][big], e[5][big]); P["found"] += (to >= 0).sum(); P["split"] += sp.sum(); P["joined"] += jo.sum(); P["other way"] += ot.sum(); P["given"] += big.sum(); P["invented"] += inv.sum(); P["real"] += len(to)
    save([{"method": P["method"], "score": 200 * P["found"] / (P["given"] + P["real"]), "found, %": 100 * P["found"] / P["real"], "invented per play": P["invented"] / 2 / len(mt), "split, %": 100 * P["split"] / P["real"], "joined, %": 100 * P["joined"] / P["real"]} for P in paper], "made_paper_settings")
    save([{"made-up plays": n, "source plays used": len(set(src)), "picking half, players": sum(v == 0 for v in half_of.values()), "scoring half, players": sum(v == 1 for v in half_of.values()), "plays under 0.5 yd/s somewhere, %": 100 * np.mean([j[2].min() < .5 for j in jobs]), "turns under 1 yd/s, %": 100 * W.under_1.mean(), "turns lost inside the snap hold": sum(o[12] for z in made for o in z[3])}], "made_counts"); say("made-up tables")
    # ---- real data
    if small: use = np.random.default_rng(1).permutation(use)[:1500]
    K = pd.read_parquet(an / "turning/reps.parquet"); rid, C = read("combine", "rep_id"); assert np.array_equal(rid, K.rep_id); r = data.drill_reps(cfg); lb = r[r.pos_group == "LB"]; ct = data.drill_trajectories(lb, cfg); assert_dev(ct); C += [curves(np.arange(len(t["x"])), t["x"], t["y"]) for t in ct]; cg = np.r_[K.position.to_numpy().astype(str), np.full(len(ct), "LB")]; drill = np.r_[K.drill, lb.set_index("rep_id").loc[[t["id"] for t in ct]].drill_name].astype(str); cid = np.r_[K.rep_id, [t["id"] for t in ct]]; cu = np.arange(len(C)); cu = cu if not small else cu[::5]; forty = drill == "FORTY_YARD_DASH"
    J = [(tr[i]["k"], {k: G[i][k] for k in ("held", "turned")} | {"raw": (tr[i]["x"], tr[i]["y"])}, pp[:3], nm, [20261223, int(ids[i])], True, False) for i in use] + [(None, {k: C[i][k] for k in ("held", "turned")}, pp[:3], nm, 0, False, bool(forty[i])) for i in cu]
    with Pool(9) as pool: X = pool.map(w_real, J, chunksize=60)
    say("real plays cut"); XG, XC = X[:len(use)], X[len(use):]; print("mirrored play gets other turns:", [sum(not x[1][m] for x in X) for m in range(3)], "of", len(X)); RT, CT, HT = [], [], []
    for w, U, g, key, cv in (("games", XG, gp[use], ids[use], [G[i] for i in use]), ("combine", XC, cg[cu], cid[cu], [C[i] for i in cu])):
        for (o, _, _), p, i, c in zip(U, g, key, cv):
            h, n_, D = o[0]
            for m in range(3):
                d, s = D[m]; CT.append((w, i, p, M4[m], len(d), n_, d[:, 0].min() - h if len(d) else -1))
                for (a, b), z in zip(d, s): RT.append((w, i, p, M4[m], a, b, z, c["speed"][a:b + 1].min()))
                e = np.r_[h, d.ravel(), h + n_ - 1].reshape(-1, 2) if len(d) else np.array([[h, h + n_ - 1]])
                for q, (a, b) in enumerate(e):
                    if b > a: HT.append((w, i, p, M4[m], a, b, c["turned"][b] - c["turned"][a], "whole play" if len(e) == 1 else "between turns" if 0 < q < len(e) - 1 else "at an end"))
    RT = pd.DataFrame(RT, columns=["data", "id", "position", "method", "first", "last", "size", "lowest_speed"]); CT = pd.DataFrame(CT, columns=["data", "id", "position", "method", "turns", "frames", "first_turn"]); HT = pd.DataFrame(HT, columns=["data", "id", "position", "method", "first", "last", "size", "kind"]); [t.to_parquet(od / f"{n_}.parquet", index=False) for t, n_ in ((RT, "turns"), (CT, "plays"), (HT, "holds"))]
    PP = []
    for (w, me), z in CT.groupby(["data", "method"]):
        t = RT[(RT.data == w) & (RT.method == me)]; hh = HT[(HT.data == w) & (HT.method == me)]
        for name, sel in [(SIXN, SIX)] + [(p, [p]) for p in POS]:
            a, b, c = (v[v.position.isin(sel)] for v in (z, t, hh)); wa, wb, wc = (even(v.position.to_numpy().astype(str)) if len(v) else None for v in (a, b, c)); bt = c.kind == "between turns"; ln, sz = qs((b["last"] - b["first"]) / 10, wb), qs(b["size"].abs(), wb); hl = qs((c["last"] - c["first"])[bt] / 10, wc[bt] if len(c) else None); hz = qs(c["size"].abs(), wc)
            PP.append({"data": w, "method": me, "position": name, "plays or reps": len(a), "turns each": np.average(a.turns, weights=wa), "no turns, %": 100 * np.average(a.turns == 0, weights=wa), "4 or more, %": 100 * np.average(a.turns >= 4, weights=wa), "turn length, s: 5%": ln[0], "turn length: middle": ln[1], "turn length: 95%": ln[2], "turn size, °: 5%": sz[0], "turn size: middle": sz[1], "turn size: 95%": sz[2], "turns with a slow frame (under 1 yd/s), %": 100 * np.average(b.lowest_speed < 1, weights=wb) if len(b) else np.nan, "time in turns, %": 0.0 if not len(b) else 100 * np.mean([(b["last"] - b["first"])[b.position == p].sum() / a.frames[a.position == p].sum() for p in sel]), "hold between turns, s: 5%": hl[0], "hold between turns: middle": hl[1], "hold between turns: 95%": hl[2], "turning inside a hold, °: middle": hz[1], "turning inside a hold: 95%": hz[2]})
    save(PP, "real_turns_and_holds")
    # ---- forties
    F = CT[(CT.data == "combine") & CT.id.isin(cid[forty])]; fr = RT[(RT.data == "combine") & RT.id.isin(cid[forty])]; save([{"method": me, "reps": len(z), "turns per rep": z.turns.mean(), "none, %": 100 * (z.turns == 0).mean(), "turns starting in the first second, %": 100 * (fr[fr.method == me]["first"] < 10).mean(), "turns per rep after the first second": (fr[fr.method == me]["first"] >= 10).sum() / len(z), "turn size, °: middle": fr[fr.method == me]["size"].abs().median(), "turn length, s: middle": ((fr[fr.method == me]["last"] - fr[fr.method == me]["first"]) / 10).median()} for me, z in F.groupby("method")] + [{"method": M4[3], "reps": int(F.id.nunique()), "turns per rep": 0, "none, %": 100}], "forties")
    N = np.array([x[2] for x in XC if x[2] is not None]); save([{"method": M4[s[0]], "a": s[1], "b": s[2], "setting": say_setting(s), "picked": i in pick, "turns per rep": N[:, i].mean(), "none, %": 100 * (N[:, i] == 0).mean()} for i, s in enumerate(SET)], "forties_by_setting")
    # ---- noise
    NB, g = [], gp[use]; rng = np.random.default_rng(5); mate = np.arange(len(use))
    for p in POS: i = np.flatnonzero(g == p); mate[i] = i[(np.arange(len(i)) + 1 + rng.integers(max(len(i) - 1, 1))) % len(i)]
    def back(d, s, e, z): to = T.match(d, s, e, z)[0]; ok = to >= 0; near = np.zeros(len(d), bool); near[ok] = (np.abs(e[to[ok]] - d[ok]) <= 2).all(1); return ok, near
    for m in range(3):
        for q, nq in ((1, "0.5x"), (2, "1x")):
            a = [(*back(*x[0][0][2][m], *x[0][q][2][m]), *back(*x[0][0][2][m], *XG[j][0][q][2][m])) for x, j in zip(XG, mate)]; own = np.repeat(np.arange(len(XG)), [len(v[0]) for v in a]); V = [np.concatenate([v[k] for v in a]) for k in range(4)]; c0, c1 = (np.array([len(x[0][k][2][m][0]) for x in XG]) for k in (0, q))
            for name, sel in [(SIXN, SIX)] + [(p, [p]) for p in POS]: i = np.isin(g[own], sel); u = np.isin(g, sel); wt = even(g[own][i]); wu = even(g[u]); pc = lambda v: 100 * np.average(v[i], weights=wt); NB.append({"method": M4[m], "noise": nq, "position": name, "turns": int(i.sum()), "back within 0.2 s, %": pc(V[1]), "another play's turns, %": pc(V[3]), "found at all, %": pc(V[0]), "another play's, found at all, %": pc(V[2]), "turns each before": np.average(c0[u], weights=wu), "turns each with noise": np.average(c1[u], weights=wu)})
    save(NB, "noise"); say("noise")
    # ---- do two methods agree?
    AG, DK = [], []; why = ("nothing there", "part of a longer turn", "cut into shorter turns", "the other way around", "there, but placed differently")
    for w, U, g_ in (("games", XG, g), ("combine", XC, cg[cu])):
        for a in range(3):
            for b in range(3):
                if a == b: continue
                rows = []
                for x, p in zip(U, g_):
                    (d, s), (e, z) = x[0][0][2][a], x[0][0][2][b]
                    if not len(d): continue
                    to, sp, jo, ot, _, _ = T.match(d, s, e, z); ov = np.maximum(0, np.minimum(d[:, 1][:, None], e[:, 1][None]) - np.maximum(d[:, 0][:, None], e[:, 0][None])).max(1) if len(e) else np.zeros(len(d))
                    k = np.where(to >= 0, -1, np.where(ov == 0, 0, np.where(ot, 3, np.where(sp, 2, np.where(jo | (len(e) > 0) & (2 * ov >= d[:, 1] - d[:, 0]), 1, 4))))); rows += [(p, k[j], abs(s[j]), (d[j, 1] - d[j, 0]) / 10) for j in range(len(d))]
                Y = pd.DataFrame(rows, columns=["position", "why", "size", "length"]); Y["slow"] = RT[(RT.data == w) & (RT.method == M4[a])].lowest_speed.to_numpy() < 1
                for name, sel in [(SIXN, SIX), ("OL", ["OL"])]: y = Y[Y.position.isin(sel)]; v = even(y.position.to_numpy().astype(str)); AG.append({"data": w, "position": name, "turns of": M4[a], "looked for in": M4[b], "turns": len(y), "also there, %": 100 * np.average(y.why == -1, weights=v)} | {n_: 100 * np.average(y.why == k, weights=v) for k, n_ in enumerate(why)})
                y = Y[Y.position != "LB"]
                for by, cut, lab in (("size", [0, 15, 30, 60, 120, 1e9], ["under 15°", "15 to 30°", "30 to 60°", "60 to 120°", "over 120°"]), ("length", [0, .35, .65, 1.05, 2.05, 99], ["up to 0.3 s", "0.4 to 0.6", "0.7 to 1", "1.1 to 2", "over 2"])):
                    for n_, k in y.groupby(pd.cut(y[by], cut, labels=lab, right=False), observed=True): DK.append({"data": w, "turns of": M4[a], "looked for in": M4[b], "by": by, "group": n_, "turns": len(k), "also there, %": 100 * np.average(k.why == -1, weights=even(k.position.to_numpy().astype(str)))})
                for n_, k in y.groupby(np.where(y.slow, "a frame under 1 yd/s", "never under 1 yd/s")): DK.append({"data": w, "turns of": M4[a], "looked for in": M4[b], "by": "speed", "group": n_, "turns": len(k), "also there, %": 100 * np.average(k.why == -1, weights=even(k.position.to_numpy().astype(str)))})
    save(AG, "agreement"); save(DK, "agreement_by_kind"); say("agreement")
    # ---- drawings
    rng = np.random.default_rng(0); draw = {p: rng.permutation(np.flatnonzero(keep & (gp == p) & ~np.isin(ids, named)))[:4].tolist() for p in POS}; draw["named"] = [int(np.searchsorted(ids, i)) for i in named]; out = []
    for w, v in draw.items():
        for i in v:
            h, s = signal(G[i]); out.append(drawing(i).assign(what=w)); (od / "drawn").mkdir(exist_ok=True); c, z = T.cpop(s, pp[0][1]); (od / "drawn" / f"{ids[i]}.json").write_text(json.dumps({"hold": h, "cuts": (c + h).tolist(), "values": z.tolist(), "turns": [(T.find(s, q) + h).tolist() for q in pp[:3]]}))
    pd.concat(out).to_parquet(od / "drawn.parquet", index=False); (od / "drawn_plays.json").write_text(json.dumps({k: [int(ids[i]) for i in v] for k, v in draw.items()}, indent=1))
    show = [z for z in made if z[1] == 1 and z[2] > 0][:12]; (od / "made_examples.json").write_text(json.dumps([{"noise": "1x", "speed": jobs[z[0]][2].tolist(), "hold": int(z[3][1][13]), "real": (z[3][1][3] + z[3][1][13]).tolist(), "sizes": z[3][1][4].tolist(), "turns": [(z[3][1][10][s][4] + z[3][1][13]).tolist() for s in pick[:3]], "id": z[0]} for z in show])); say("done")


if __name__ == "__main__":
    main()
