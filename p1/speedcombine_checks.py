"""Speed layer, combine check: how the raw combine positions were made, and why 2025 has fewer cuts (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.speedcombine_checks          -> out/reports/speed/combine/checks.md, reps.parquet
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import data, pathcut as C, speedcombine_grid as G, speedfix as X, speedline as L
from .common import load_config, out_dir
from .pathcut_step5 import ST
from .preprocess import smooth
from .speed import speed_accel
from .speed_explore import BLUE, ORANGE, POS, plt, save
from .speedhold_run import md

STEPS, TOL = 5, 1e-3
YEARS = ("2023-24", G.LATER)
f1, f2 = (lambda v: f"{v:.1f}"), (lambda v: f"{v:.2f}")


def constant(x, y):
    """Stretches of STEPS or more equal steps in a row: (first frame, steps, yards per step)."""
    d = np.c_[np.diff(x), np.diff(y)]; same = (np.abs(np.diff(d, axis=0)) < TOL).all(1); e = np.flatnonzero(np.diff(np.r_[False, same, False].astype(int))); return [(int(a), int(b - a + 1), float(np.hypot(*d[a]))) for a, b in zip(e[::2], e[1::2]) if b - a + 1 >= STEPS]


def by_position(x, y, seed):
    return G.on_grid(x, y, seed)


def by_step(x, y, seed=None):
    return [np.r_[0, np.cumsum(np.round(np.diff(v) / L.GRID))] * L.GRID for v in (x, y)]


def look(P):
    """How a set of raw paths looks: size of the 2nd and 4th differences in grid steps, and constant stretches."""
    d = lambda n: np.concatenate([np.diff(np.c_[x, y] / L.GRID, n=n, axis=0).ravel() for x, y in P]); k = [constant(x, y) for x, y in P]; mv = [max([q[1] for q in z if q[2] > TOL], default=0) for z in k]; sl = [max([q[1] for q in z if q[2] <= TOL], default=0) for z in k]; pos = [m for m in mv if m]
    return {"reps": len(P), "2nd difference": f2(d(2).std()), "4th difference": f2(d(4).std()), "moving at a constant step, reps": len(pos), "%": f1(100 * len(pos) / len(P)), "steps: middle (longest)": f"{np.median(pos):.0f} ({max(pos)})" if pos else "-", "standing, reps": sum(m > 0 for m in sl), "standing, %": f1(100 * np.mean([m > 0 for m in sl])), "standing steps: middle (longest)": f"{np.median([m for m in sl if m]):.0f} ({max(sl)})" if any(sl) else "-"}


def w_game(a):
    x, y = a; k = constant(x, y); return max([q[1] for q in k if q[2] > TOL], default=0), max([q[1] for q in k if q[2] <= TOL], default=0)


def facts(t, sa, cuts):
    """Per rep, for check 2."""
    xs, ys = smooth(t["x"], t["y"])[:2]; s = sa[0]; r = C.still_runs(xs, ys, ST); n = len(s); return {"frames": n - 1, "distance": np.hypot(np.diff(xs), np.diff(ys)).sum(), "his_max": s.max(), "start_speed": s[0], "end_speed": s[-1], "end_pct": 100 * s[-1] / s.max(), "starts_still": bool(r) and r[0][0] == 0, "cuts": len(cuts), "cuts_per_second": 10 * len(cuts) / (n - 1)}


def cells(r, cols, least=10, draws=300, seed=0):
    """2025 minus 2023-24 inside each drill and position, cells equal -> cells, {column: (average 23-24, average 2025, difference, low, high)}."""
    q = r[r.pos_group != "LB"].copy(); n = q.groupby(["drill", "pos_group", "years"]).size().unstack("years", fill_value=0); keep = n[(n >= least).all(axis=1)].reset_index()[["drill", "pos_group"]]; q = q.merge(keep); cell = pd.factorize(pd.MultiIndex.from_frame(q[["drill", "pos_group"]]))[0]; m = cell.max() + 1; p = pd.factorize(q.nfl_id)[0]; k = p.max() + 1; late = (q.years == G.LATER).to_numpy(); rng = np.random.default_rng(seed)
    W = np.vstack([np.ones(k), [np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(draws)]])[:, p]; out = {}
    for c in cols:
        v = q[c].to_numpy(float); a, b = [np.array([np.bincount(cell, w * v * g, m) / np.maximum(np.bincount(cell, w * g, m), 1e-12) + np.where(np.bincount(cell, w * g, m) > 0, 0, np.nan) for w in W]) for g in (~late, late)]; d = np.nanmean(b - a, 1); out[c] = (a[0].mean(), b[0].mean(), d[0], *np.quantile(d[1:], [.025, .975]), b[0] - a[0])
    names = q.assign(cell=cell).drop_duplicates("cell").sort_values("cell")[["drill", "pos_group"]].reset_index(drop=True); return names, out


def draw_steps(items, f):
    fig, ax = plt.subplots(len(items), 1, figsize=(13, 2.6 * len(items)), layout="constrained")
    for a, (head, x, y) in zip(ax, items):
        for v, c, n in ((x, BLUE, "along the field"), (y, ORANGE, "across the field")):
            a.plot(np.diff(v) / L.GRID, "-o", ms=3.5, lw=1.2, color=c, label=n)
        a.set_title(head, loc="left", fontsize=10); a.set_ylabel("step, in 1/30 yd")
    ax[0].legend(frameon=False); ax[-1].set_xlabel("frame"); save(fig, f, 75)


def main():
    t0 = time.time(); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "combine"); r, tr, sa, cuts = G.reps_ready(cfg); raw = [(t["x"], t["y"]) for t in tr]; k = [constant(*p) for p in raw]; r["constant_moving"] = [max([q[1] for q in z if q[2] > TOL], default=0) for z in k]; r["constant_standing"] = [max([q[1] for q in z if q[2] <= TOL], default=0) for z in k]; r["marked"] = (r.constant_moving > 0) | (r.constant_standing > 0)
    F = pd.DataFrame([facts(t, a, c) for t, a, c in zip(tr, sa, cuts)]); r = r.drop(columns=["cuts", "his_max"]).assign(**F); yr = r.draft_year.to_numpy(); six = (r.pos_group != "LB").to_numpy()
    # ---- check 1
    pick = lambda m: [raw[i] for i in np.flatnonzero(m)]; made = {n: [f(*raw[i], [20261226, int(r.rep_id[i])]) for i in np.flatnonzero(yr == 2025)] for n, f in (("2025, each position rounded", by_position), ("2025, each step rounded", by_step))}; at25 = np.flatnonzero(yr == 2025)
    T1 = pd.DataFrame([{"data": n, **look(p)} for n, p in (("2023", pick(yr == 2023)), ("2024", pick(yr == 2024)), ("2025", pick(yr == 2025)), *made.items())]); T2 = []
    for d, g in r.groupby("drill"):
        a, b = (g.years == YEARS[0]).sum(), (g.years == G.LATER).sum(); i25 = [j for j, i in enumerate(at25) if r.drill[i] == d]; mv = lambda p: 100 * np.mean([any(q[2] > TOL for q in constant(*z)) for z in p]); d4 = lambda p: np.concatenate([np.diff(np.c_[x, y] / L.GRID, n=4, axis=0).ravel() for x, y in p]).std()
        T2.append({"drill": d, "reps, 2023": int((g.draft_year == 2023).sum()), "2024": int((g.draft_year == 2024).sum()), "2025": int(b), **{f"moving, {y}, %": f1(100 * (g.constant_moving[g.draft_year == y] > 0).mean()) if (g.draft_year == y).any() else "-" for y in (2023, 2024, 2025)}, "longest": int(g.constant_moving.max()), "standing, reps": int((g.constant_standing > 0).sum()), "2025 with positions rounded, moving, %": f1(mv([made["2025, each position rounded"][j] for j in i25])) if i25 else "-", "steps rounded, %": f1(mv([made["2025, each step rounded"][j] for j in i25])) if i25 else "-",
                   "4th difference, 2023-24": f2(d4(pick(((r.drill == d) & (r.years == YEARS[0])).to_numpy()))) if a else "-", "2025 positions rounded": f2(d4([made["2025, each position rounded"][j] for j in i25])) if i25 else "-", "2025 steps rounded": f2(d4([made["2025, each step rounded"][j] for j in i25])) if i25 else "-"})
    T2 = pd.DataFrame(T2).sort_values("reps, 2023", ascending=False); ids = np.sort(pd.read_parquet(od.parent / "types_fixed/segment_types.parquet", columns=["play"]).play.unique()); u = data.game_units(cfg).set_index("unit_id").reindex(ids).reset_index(); gt = data.game_trajectories(u, cfg, pre_snap=True); G.assert_dev(gt); gp = [(t["x"][t["k"] >= 0], t["y"][t["k"] >= 0]) for t in gt]
    with Pool(10) as pool:
        gm = np.array(pool.map(w_game, gp, chunksize=200))
    gr = pd.DataFrame([{"position": p, "plays": int((q := (u.pos_group == p).to_numpy()).sum()), "moving, plays": int((gm[q, 0] > 0).sum()), "moving, %": f1(100 * (gm[q, 0] > 0).mean()), "moving, longest": int(gm[q, 0].max()), "standing, plays": int((gm[q, 1] > 0).sum()), "standing, %": f1(100 * (gm[q, 1] > 0).mean()), "standing steps: middle": f"{np.median(gm[q, 1][gm[q, 1] > 0]):.0f}" if (gm[q, 1] > 0).any() else "-"} for p in POS]); where = {i: j for j, i in enumerate(r.rep_id)}
    draw_steps([(f"Rep {i}, {r.drill[where[i]]}, {yr[where[i]]}", *raw[where[i]]) for i in (1945, 1727, 457)] + [(f"Rep 4156, {r.drill[where[4156]]}, 2025, for comparison (on no grid)", *raw[where[4156]])], od / "raw_steps.png"); err = lambda v: np.abs(v / L.GRID - np.round(v / L.GRID)).max()
    one = pd.DataFrame([{"rep": i, "drill": r.drill[where[i]], "farthest from the grid, in grid steps": f"{max(err(x), err(y)):.4f}", "longest run of one step along the field": max(len(z) for z in np.split(q, np.flatnonzero(np.diff(q)) + 1)), "steps in a row, same both ways": max([z[1] for z in constant(x, y)], default=0), "steps that go up then down or down then up by 1": int(((np.diff(q)[1:] * np.diff(q)[:-1]) == -1).sum())} for i in (1945, 1727, 457) for x, y in [raw[where[i]]] for q in [np.round(np.diff(x) / L.GRID).astype(int)]])
    # ---- check 2
    COL = {"cuts": "cuts per rep", "cuts_per_second": "cuts per second", "frames": "length, frames", "distance": "distance, yd", "his_max": "his max, yd/s", "start_speed": "speed at the first frame, yd/s", "still": "begins standing still, %", "end_speed": "speed at the last frame, yd/s", "end_pct": "speed at the last frame, % of his max"}; r["still"] = 100.0 * r.starts_still; names, D = cells(r, COL); fm = {k: (f2 if k not in ("frames", "still", "end_pct", "distance") else f1) for k in COL}
    T3 = pd.DataFrame([{"": COL[k], "2023-24": fm[k](a), "2025": fm[k](b), "difference (95%)": f"{d:+.2f} ({lo:+.2f} to {hi:+.2f})", "cells where 2025 is lower / higher": f"{(v < -1e-9).sum()} / {(v > 1e-9).sum()}", "goes with the difference in cuts (rank correlation over cells)": "" if k == "cuts" else f2(pd.Series(v).corr(pd.Series(D['cuts'][5]), method="spearman"))} for k, (a, b, d, lo, hi, v) in D.items()])
    per = names.assign(**{COL[k]: v[5] for k, v in D.items()}).sort_values("cuts per rep"); per.to_csv(od / "years_by_drill_position.csv", index=False, float_format="%.3f"); shown = pd.concat([per.head(10), per.tail(5)]); shown = shown.assign(**{c: shown[c].map("{:+.2f}".format) for c in COL.values()})
    # the 2025 reps put on the grid, cut again
    c25 = np.array([len(X.cut(speed_accel(x, y)[0])) for x, y in made["2025, each position rounded"]]); g25 = r.iloc[at25].reset_index(drop=True); on = pd.concat([r[yr != 2025], g25.assign(cuts=c25, cuts_per_second=10 * c25 / g25.frames)], ignore_index=True); _, Dg = cells(on, ["cuts", "cuts_per_second"])
    add = np.array([G.compare(a := cuts[i], b := X.cut(s := speed_accel(*made["2025, each position rounded"][j])[0]), G.high(sa[i][0], a), G.high(s, b)) for j, i in enumerate(at25)]); s6 = six[at25]; gain = add[s6, 0] > 0; new = add[s6, 0] > add[s6, 2]
    T4 = pd.DataFrame([{"2025 minus 2023-24, same drill and position": COL[k], "2025 as it is": f"{D[k][2]:+.3f} ({D[k][3]:+.3f} to {D[k][4]:+.3f})", "2025 put on the grid": f"{Dg[k][2]:+.3f} ({Dg[k][3]:+.3f} to {Dg[k][4]:+.3f})"} for k in ("cuts", "cuts_per_second")])
    gridline = f"2025 reps put on the grid (without LB): {100 * gain.mean():.1f}% gain a cut, {100 * new.mean():.1f}% a truly new one, {100 * (add[s6, 1] > 0).mean():.1f}% lose one. Cuts per rep go from {np.mean([len(cuts[i]) for i in at25[s6]]):.2f} to {c25[s6].mean():.2f}."
    r.drop(columns="still").to_parquet(od / "reps.parquet", index=False); m6 = r[six]
    O = ["### Constant stretches", "", f"A constant stretch = {STEPS} or more steps in a row with the same step both along and across the field, in the raw positions. Differences are in steps of 1/30 yd.", "", md(T1), "", f"Marked reps (either kind), without LB: {int(m6.marked.sum()):,} of {len(m6):,} ({int((m6.constant_moving > 0).sum())} moving, {int((m6.constant_standing > 0).sum())} standing).", "", "Games, on a 0.01-yd grid:", "", md(gr), "", "By drill:", "", md(T2), "", "### The three reps", "", md(one), "", "![Raw steps](raw_steps.png)", "", "### Why does 2025 have fewer cuts?", "", f"{len(names)} drill and position pairs with 10 or more reps in both. Pairs equal. 95% from drawing players again.", "", md(T3), "", "The 10 pairs with the biggest drop in cuts and the 5 with the biggest rise (2025 minus 2023-24; every pair: years_by_drill_position.csv):", "", md(shown), "", "**The grid on combine reps themselves**", "", gridline, "", md(T4), ""]
    (od / "checks.md").write_text("\n".join(O)); print("\n".join(O)); print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
