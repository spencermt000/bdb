"""Angle layer, how sudden his turns are: all numbers and tables (LOG.md, 2026-12-23). Look only.

    .venv/bin/python -m p1.sudden_run             -> out/reports/angle/sudden/ (frames, plays and tables)
    .venv/bin/python -m p1.sudden_plots           -> plots and report, from the saved numbers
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
from .angle import DEFENSE, own_way
from .common import load_config, out_dir, raw
from .fixedlen import assert_dev
from .fs4b import MERGE
from .speed_explore import POS, Q
from .sudden import ALL, C_WAYS, OWN, TOPS, VERSIONS, Normal, average, frames, highest, made_up, own_highest, versions
from .turning import left_inside
from .turning_run import PC, SIX, YEARS, even, offsets, pct

STATES = ("as is", "filled")
SIXN = "six positions equally"
TOPN = tuple(f"highest, {w[3:]}, deg/s" for w in C_WAYS)
TWO = ("high in A, not in D", "high in D, not in A")
EXTRA = [283, 156309, 90332]


def w_frames(a):
    """One play or rep, clean and with 0.5x and 1x noise: speed, standing still, direction and rate as is, direction and rate filled."""
    seed, k, x, y, nm = a; return [frames(k, *((x, y) if m == 0 else cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng(seed)))) for m in (0, .5, 1.)]


def wq(x, q, g):
    """Quantiles with every position counted the same."""
    return np.quantile(x, q, weights=even(g), method="inverted_cdf") if len(np.unique(g)) > 1 else np.quantile(x, q)


def groups(g):
    return [(SIXN, g != "LB")] + [(p, g == p) for p in POS if (g == p).any()]


def picks(H, g, player, own):
    """3 random plays per position high in one and not in the other, different players where possible."""
    rng = np.random.default_rng(0); rows, cnt = [], []
    for p in POS:
        i = np.flatnonzero((g == p) & np.isfinite(H["A"])); a, d = H["A"].to_numpy()[i], H[own].to_numpy()[i]; hi, lo = (lambda v: v >= np.quantile(v, .75)), (lambda v: v <= np.median(v))
        for k, q in zip(TWO, (hi(a) & lo(d), hi(d) & lo(a))):
            z = rng.permutation(i[q]); first = ~pd.Series(player[z]).duplicated().to_numpy(); z = np.r_[z[first], z[~first]][:3]; cnt.append({"D": own, "position": p, "group": k, "plays": int(q.sum()), "of": len(i), "top quarter of A from": np.quantile(a, .75), "middle of A": np.median(a), "top quarter of D from": np.quantile(d, .75), "middle of D": np.median(d)}); rows += [{"D": own, "position": p, "group": k, "row": int(x)} for x in z]
    return rows, cnt


def turns(every, own):
    """The made-up turns: what each version reads at its highest, and what flattens it."""
    rows, lines = [], []
    for v in (3, 6):
        for T in (.3, .5, 1., 2.):
            one = []
            for s in np.arange(0, 1, .1):
                x, y, d = made_up(T, v, s); sp, still, _, r, _, _ = frames(np.arange(len(x)), x, y); off = np.array([0, len(r)]); z, top = versions(r, sp, off, every); w = np.gradient(y, .1), np.gradient(x, .1); raw_ = np.degrees(np.unwrap(np.arctan2(w[1], w[0]))); two = lambda h: np.abs(h[2:] - h[:-2]).max() / .2; i = int(np.nanargmax(r)); o = [n.rank(sp[i:i + 1], r[i:i + 1])[0] for p, n in own.items() if p != "LB"]
                assert not still.any()
                one.append({"true rate": 90 / T, "two-frame difference, no smoothing": two(d), "raw positions": two(raw_), "A": r[i], "speed read there": sp[i]} | {k: z[k][i] for k in VERSIONS if k in z and k != "A"} | {"D, own position, lowest": min(o), "D, own position, highest": max(o), "frames over half its highest": int((r > r[i] / 2).sum()), "total read": np.nansum(np.abs(np.diff(np.unwrap(np.radians(frames(np.arange(len(x)), x, y)[2]))))) * 180 / np.pi})
                if s == 0: lines.append(pd.DataFrame({"speed_": v, "seconds": T, "t": np.arange(len(r)) * .1 - 1, "true": np.where((np.arange(len(r)) * .1 - 1 >= 0) & (np.arange(len(r)) * .1 - 1 <= T + 1e-9), 90 / T, 0), "speed": sp, "x": x, "y": y} | {k: z[k] for k in z}))
            one = pd.DataFrame(one); rows.append({"speed, yd/s": v, "turn lasts, s": T} | one.mean().to_dict() | {"A, lowest of 10 starts": one.A.min(), "A, highest of 10 starts": one.A.max()})
    return pd.DataFrame(rows), pd.concat(lines)


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "angle", "sudden"); rep = od.parents[1]; save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f"); tp = ThreadPool(7)
    F = pd.read_parquet(rep / "angle/explore_v2/vectors.parquet", columns=["player", "play", "position", "frame", "direction", "angle", "rate_of_turn_unsigned", "speed"]); off = offsets(F.play); ids = F.play.to_numpy()[off[:-1]]; g = F.position.to_numpy().astype(str); gp = g[off[:-1]]; player = F.player.to_numpy()[off[:-1]]; assert len(ids) == 17316
    r = data.drill_reps(cfg); r = r[r.pos_group != "LB"].reset_index(drop=True); ct = data.drill_trajectories(r, cfg); assert_dev(ct); r = r.set_index("rep_id").loc[[t["id"] for t in ct]].reset_index(); r["drill"] = r.drill_name.replace(MERGE); r["years"] = np.where(r.draft_year == 2025, YEARS[1], YEARS[0]); assert r.rep_id.tolist() == pd.read_parquet(rep / "angle/turning/reps.parquet").rep_id.tolist() and len(r) == 5307
    u = data.game_units(cfg).set_index("unit_id").reindex(ids).reset_index(); tr = data.game_trajectories(u, cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); nm = cutnoise.noise_model(cfg); say("tracking read")
    with Pool(9) as pool:
        N = pool.map(w_frames, [([20261223, t["id"]], t["k"], t["x"], t["y"], nm) for t in tr] + [([20261223, 1, t["id"]], np.arange(len(t["x"])), t["x"], t["y"], nm) for t in ct], chunksize=150)
    co = np.r_[0, np.cumsum([len(z[0][0]) for z in N[len(tr):]])]; flat = lambda Z, m: [np.concatenate([z[m][i] for z in Z]) for i in range(6)]; W = {"games": [flat(N[:len(tr)], m) for m in range(3)], "combine": [flat(N[len(tr):], m) for m in range(3)]}; del N
    v, still, _, r0, _, _ = W["games"][0]; x = F.rate_of_turn_unsigned.to_numpy(); assert np.array_equal(np.isnan(x), np.isnan(r0)) and np.nanmax(np.abs(x - r0)) < 1e-6 and np.abs(v - F.speed).max() < 1e-9; say("rates made, same as the first look on every frame")
    INFO = {"games": (off, g, gp), "combine": (co, np.repeat(r.pos_group.to_numpy().astype(str), np.diff(co)), r.pos_group.to_numpy().astype(str))}; six = g != "LB"; wt = np.zeros(len(g)); wt[six] = even(g[six])
    # ---- the references for D, and all versions
    REF = {s: (Normal(v[six], W["games"][0][k][six], wt[six]), {p: Normal(v[g == p], W["games"][0][k][g == p]) for p in POS}) for s, k in zip(STATES, (3, 5))}
    save([{"filling": s, "against": n, "band from, yd/s": a, "to": b, "game frames": len(q)} for s, (e, o) in REF.items() for n, z in [("all positions", e), *o.items()] for a, b, q in zip(z.edges, z.edges[1:], z.r)], "speed_bands")
    def make(a):
        what, m, s = a; k = 3 if s == "as is" else 5; Z = W[what][m]; o, fg, _ = INFO[what]; e, own = REF[s]; z, top = versions(Z[k], Z[0], o, e, own if what == "games" else None, fg); return z, top, {n: highest(x, o) for n, x in z.items()}
    keys = [(w, m, s) for w in INFO for m in range(3) for s in STATES]; V = dict(zip(keys, tp.map(make, keys))); say("versions made")
    HI = {}
    for w, (o, fg, pg) in INFO.items():
        Z = W[w][0]; key = ids if w == "games" else r.rep_id.to_numpy(); T = pd.DataFrame({"play" if w == "games" else "rep_id": key, "player": player if w == "games" else r.nfl_id, "position": pg} | ({} if w == "games" else {"drill": r.drill, "years": r.years}) | {"frames": np.diff(o)}); t = pd.DataFrame({T.columns[0]: np.repeat(key, np.diff(o)), "frame": np.arange(o[-1]) - np.repeat(o[:-1], np.diff(o)), "speed": Z[0], "standing_still": Z[1]})
        for s in STATES:
            z, top, hi = V[w, 0, s]
            for n in z: t[f"{n}|{s}"] = z[n].astype(np.float32); T[f"{n}|{s}"] = hi[n]
            for n, x in zip(TOPN, top): T[f"{n}|{s}"] = x
        t.to_parquet(od / f"{'game' if w == 'games' else 'combine'}_frames.parquet", index=False); T.to_parquet(od / ("plays.parquet" if w == "games" else "reps.parquet"), index=False); HI[w] = T
    P, K = HI["games"], HI["combine"]; say("values saved")
    # ---- standing still
    B = []
    for w, (o, fg, pg) in INFO.items():
        s0, st, d0, a0, d1, a1 = W[w][0]; per = lambda q: np.add.reduceat(q.astype(int), o[:-1]) > 0; ch = ~((a0 == a1) | (np.isnan(a0) & np.isnan(a1))); filled = st & np.isfinite(d1); T = HI[w]; jump = (T["A|as is"] - T["A|filled"]).to_numpy(); yr = np.repeat(r.years.to_numpy(), np.diff(co)) if w == "combine" else None
        G = [(p, fg == p, pg == p) for p in POS if (pg == p).any()] + [("all", np.ones(len(fg), bool), np.ones(len(pg), bool))] + ([(y, yr == y, r.years.to_numpy() == y) for y in YEARS] if w == "combine" else [])
        B += [{"data": w, "group": p, "frames": int(m.sum()), "filled frames": int((filled & m).sum()), "filled, %": 100 * filled[m].mean(), "frames whose rate changes, %": 100 * ch[m].mean(), "plays or reps": int(k.sum()), "with a filled frame": int(per(filled)[k].sum()), "with a filled frame, %": 100 * per(filled)[k].mean(), "still, but no good frame": int((st & ~filled & m).sum()), "of the filled: at 0.5 yd/s or faster, %": 100 * (s0[filled & m] >= .5).mean(), "at 1 yd/s or faster, %": 100 * (s0[filled & m] >= 1).mean(), "highest falls by over 10 deg/s, % of plays": 100 * np.mean(jump[k] > 10), "highest rises by over 10, %": 100 * np.mean(jump[k] < -10), "no rate, as is": int((np.isnan(a0) & m).sum()), "no rate, filled": int((np.isnan(a1) & m).sum())} for p, m, k in G]
    save(B, "standing_still"); say("standing still done")
    # ---- 1. made-up turns, 2. what sets the highest, 3. nearly straight plays
    t, lines = turns(*REF["as is"]); save(t, "made_up_turns"); lines.to_csv(od / "made_up_lines.csv", index=False, float_format="%.4f"); A2, A3 = [], []; base = pd.read_parquet(rep / "angle/turning/plays.parquet"); assert base.play.tolist() == ids.tolist(); tot = base["total, 0.5 yd/s or faster"].to_numpy(); low = np.zeros(len(tot), bool)
    for p in POS: q = gp == p; low[q] = tot[q] <= np.nanquantile(tot[q], .25)
    for w, (o, fg, pg) in INFO.items():
        for s in STATES:
            Z, (z, top, hi) = W[w][0], V[w, 0, s]; a = np.where(np.isfinite(z["A"]), z["A"], -1); h = np.repeat(np.maximum.reduceat(a, o[:-1]), np.diff(o)); i = np.flatnonzero(a == h); i = i[np.unique(np.searchsorted(o, i, "right"), return_index=True)[1]]; ok = a[i] > 0; last = np.isin(i, o[1:] - 1); sp, st = Z[0][i], Z[1][i]; assert len(i) == len(pg)
            cat = groups(pg) + ([(y, r.years.to_numpy() == y) for y in YEARS] if w == "combine" else [])
            for n, m in cat:
                m = m & ok; c = even(pg[m]); c = c / c.sum() if n == SIXN else np.full(m.sum(), 1 / m.sum()); sh = lambda q: 100 * (c * q[m]).sum(); x = np.quantile(a[i][m], np.array(Q) / 100, weights=c, method="inverted_cdf")
                A2.append({"data": w, "filling": s, "group": n, "number": int(m.sum()), "speed under 0.5, %": sh(sp < .5), "under 1, %": sh(sp < 1), "under 2, %": sh(sp < 2), "standing still, %": sh(st), "last frame, %": sh(last)} | dict(zip(PC.values(), x)))
    save(A2, "what_sets_the_highest"); fast = W["games"][0][0] >= 1
    for s in STATES:
        z, _, hi = V["games", 0, s]
        for n in VERSIONS:
            for what, x in (("highest", hi[n]), ("highest at 1 yd/s or faster", highest(np.where(fast, z[n], np.nan), off)), ("average", average(z[n], off))):
                for p, m in groups(gp):
                    a, b = m & low & np.isfinite(x), m & np.isfinite(x); A3.append({"filling": s, "version": n, "what": what, "position": p, "plays": int(a.sum())} | dict(zip(("nearly straight: 25%", "middle", "75%"), wq(x[a], [.25, .5, .75], gp[a]))) | dict(zip(("all plays: 25%", "all: middle", "all: 75%"), wq(x[b], [.25, .5, .75], gp[b]))) | {"nearly straight plays above the middle of all, %": 100 * (even(gp[a]) * (x[a] > wq(x[b], .5, gp[b]))).sum() / even(gp[a]).sum()})
    save(A3, "nearly_straight"); O = []
    for w, (o, fg, pg) in INFO.items():
        for s in STATES:
            z = V[w, 0, s][0][C_WAYS[1]]; x = np.add.reduceat((z > 100).astype(int), o[:-1]) > 0
            O += [{"data": w, "filling": s, "position": p, "frames over 100%, %": 100 * np.average(z[m] > 100, weights=even(fg[m]) if p == SIXN else None), "over 200%, %": 100 * np.average(z[m] > 200, weights=even(fg[m]) if p == SIXN else None), "plays or reps with one, %": 100 * np.average(x[k], weights=even(pg[k]) if p == SIXN else None), "largest, %": np.nanmax(z[m]), "no value: plays or reps": int(np.isnan(V[w, 0, s][2][C_WAYS[1]])[k].sum())} for (p, m), (_, k) in zip(groups(fg), groups(pg))]
    save(O, "over_100"); sc = W["combine"][0][0]; e = REF["as is"][0]; far = sc > e.top; lastband = sc >= e.edges[-2]; per = lambda q, m: 100 * (np.add.reduceat(q.astype(int), co[:-1]) > 0)[m].mean(); fy = np.repeat(r.years.to_numpy(), np.diff(co))
    save([{"reps": n, "number": int(m.sum()), "fastest game frame, yd/s": e.top, "frames faster, %": 100 * far[k].mean(), "reps with one, %": per(far, m), "top band from, yd/s": e.edges[-2], "frames in the top band, %": 100 * lastband[k].mean(), "reps with one there, %": per(lastband, m)} for n, m, k in [("all", np.ones(len(r), bool), np.ones(co[-1], bool))] + [(y, r.years.to_numpy() == y, fy == y) for y in YEARS]], "combine_speeds"); say("questions 1 to 3 done")
    # ---- 4. by speed, by frame
    sb = np.floor(v * 2).astype(int); Y, U = [], []; fr = F.frame.to_numpy()
    def speed_rows(a):
        s, n = a; x = V["games", 0, s][0][n]; ok = np.isfinite(x); out = []
        for p, m in groups(g):
            i = np.flatnonzero(m & ok); i = i[np.argsort(sb[i], kind="stable")]; c = np.r_[0, np.flatnonzero(np.diff(sb[i])) + 1, len(i)]
            for j, k in zip(c, c[1:]):
                if k - j >= 200: q = i[j:k]; y = np.quantile(x[q], [.5, .75, .95], weights=wt[q], method="inverted_cdf") if p == SIXN else np.quantile(x[q], [.5, .75, .95]); out.append({"filling": s, "version": n, "position": p, "speed from, yd/s": sb[q[0]] / 2, "frames": k - j, "middle": y[0], "75%": y[1], "95%": y[2]})
        return out
    save(sum(tp.map(speed_rows, [(s, n) for s in STATES for n in VERSIONS], chunksize=1), []), "by_speed")
    for s in STATES:
        t = pd.DataFrame({"position": g, "frame": fr} | {n: V["games", 0, s][0][n] for n in ("B, top 360", OWN, ALL)}).groupby(["position", "frame"])
        for n in ("B, top 360", OWN, ALL): a = t[n].quantile(np.array(Q) / 100).unstack().set_axis(list(PC.values()), axis=1); a.insert(0, "plays with a value", t[n].count()); U.append(a.reset_index().assign(filling=s, version=n))
    save(pd.concat(U)[["filling", "version", "position", "frame", "plays with a value", *PC.values()]], "by_frame"); say("by speed and by frame done")
    # ---- 5. noise
    def noise_rows(a):
        w, s, m, n = a; o, fg, pg = INFO[w]; z0, t0_, h0 = V[w, 0, s]; z1, t1, h1 = V[w, m, s]; out = []; J = [("every frame", z0[n], z1[n], fg), ("highest", h0[n], h1[n], pg)] if n in z0 else [("highest", t0_[TOPN.index(n)], t1[TOPN.index(n)], pg)]
        for k, x, y, pos in J:
            ok = np.isfinite(x) & np.isfinite(y)
            for p, q in groups(pos):
                q = q & ok; d = y[q] - x[q]; pp = pos[q]; lo, mid, hi = wq(x[q], [.05, .5, .95], pp); c = wq(np.abs(d), [.5, .95], pp); out.append({"data": w, "filling": s, "noise": ("", "0.5x", "1x")[m], "version": n, "what": k, "position": p, "number": int(q.sum()), "middle without noise": mid, "middle change": wq(d, .5, pp), "middle size of change": c[0], "95% of sizes under": c[1], "middle size, % of the 5 to 95% range": 100 * c[0] / (hi - lo) if hi > lo else np.nan, "rank correlation": np.nan if n in (C_WAYS[0], C_WAYS[2]) and k == "highest" else np.mean([spearmanr(x[q & (pos == z)], y[q & (pos == z)])[0] for z in np.unique(pp)])})
        return out
    J = [(w, s, m, n) for w in INFO for s in STATES for m in (1, 2) for n in (*V[w, 0, s][0], *TOPN[:2])]; save(sum(tp.map(noise_rows, J, chunksize=1), []), "noise"); say("noise done")
    # ---- 6. inside the types
    seg = pd.read_parquet(rep / "angle/turning/segments.parquet", filters=[("slow frames", "==", "every frame")]); X = {}
    for what, z in seg.groupby("kind"):
        i = np.searchsorted(ids, z.play); a, b = off[i] + z.start_frame.to_numpy(), off[i] + z.end_frame.to_numpy(); n_ = b - a + 1; so = np.r_[0, np.cumsum(n_)]; X[what] = (np.repeat(a - so[:-1], n_) + np.arange(so[-1]), so, z.type.to_numpy(), z.position.to_numpy().astype(str))
    def inside_rows(a):
        what, s, n = a; j, so, typ, pos = X[what]; x = V["games", 0, s][0][n][j]; out = []
        for k, y in (("highest", highest(x, so)), ("average", average(x, so))):
            ok = np.isfinite(y); q = left_inside(y, typ, pos); h = np.mean([left_inside(y, typ, pos, np.random.default_rng([0, c])) for c in range(20)], 0); out.append({"types": what, "filling": s, "version": n, "what": k, "segments": int(ok.sum()), "no value": int((~ok).sum()), "middle, all segments": wq(y[ok], .5, pos[ok]), "left inside, squares, %": q[0], "shuffled types, squares, %": h[0], "left inside, plain distance, %": q[1], "shuffled types, plain distance, %": h[1]})
        return out
    save(sum(tp.map(inside_rows, [(w, s, n) for w in X for s in STATES for n in VERSIONS], chunksize=1), []), "overlap_types"); say("overlap done")
    # ---- highest by position and by drill
    M = [n for n in (*VERSIONS, *TOPN[:2]) if n in P.columns or f"{n}|as is" in P.columns]
    save([{"filling": s, "version": n, "position": p} | pct(x[m], even(gp[m]) if p == SIXN else None) for s in STATES for n in M for x in [P[f"{n}|{s}"].to_numpy()] for p, m in groups(gp)], "highest_games"); dr, yr = K.drill.to_numpy(), K.years.to_numpy()
    save([{"filling": s, "version": n, "drill": d, "years": y} | pct(x[m]) for s in STATES for n in M if n != OWN for x in [K[f"{n}|{s}"].to_numpy()] for d in ("all reps", *np.unique(dr)) for y in ("all", *YEARS) for m in [((dr == d) | (d == "all reps")) & ((yr == y) | (y == "all")) & np.isfinite(x)] if m.any()], "highest_combine")
    # ---- plays to draw
    ex, cnt = [], []
    for s in STATES:
        for n in (OWN, ALL):
            a, b = picks(pd.DataFrame({"A": P[f"A|{s}"], n: P[f"{n}|{s}"]}), gp, player, n); ex += [{"filling": s} | x | {"play": int(ids[x.pop("row")])} for x in a]; cnt += [{"filling": s} | x for x in b]
    ex = pd.DataFrame(ex); save(ex, "disagree"); save(cnt, "disagree_groups"); shown = json.loads((rep / "angle/turning/drawn_plays.json").read_text()); want = np.unique(sum((sum(z.values(), []) for z in shown.values()), []) + ex.play.tolist() + EXTRA); keys = ["game_id", "play_id", "nfl_id"]
    side = u[u.unit_id.isin(want)].merge(pd.read_csv(raw(cfg, "player_play.csv"), usecols=[*keys, "play_direction"]), on=keys, how="left", validate="1:1").set_index("unit_id").play_direction; out = []
    for i in want:
        j = np.searchsorted(ids, i); t = tr[j]; q = t["k"] >= 0; x, y = own_way(t["x"][q], t["y"][q], side[i] == "left", t["pos_group"] in DEFENSE); c = slice(off[j], off[j + 1]); z = F.iloc[c][["player", "play", "position", "frame", "angle", "speed"]].assign(x=x, y=y, still=still[c])
        for s in STATES:
            for n in VERSIONS: z[f"{n}|{s}"] = V["games", 0, s][0][n][c]
        out.append(z)
    pd.concat(out).to_parquet(od / "drawn_frames.parquet", index=False); say("numbers done")


if __name__ == "__main__":
    main()
