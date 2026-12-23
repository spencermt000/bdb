"""Speed layer, combine check, part 0: what does the combine's 1/30-yd grid do to cuts, acceleration and types? (LOG.md, 2026-12-23)

    .venv/bin/python -m p1.speedcombine_grid          -> out/reports/speed/combine/part0_grid.md
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # first: it sets the thread limits

import numpy as np
import pandas as pd

from . import cutnoise, data, speedfix as X, speedfull as W, speedhold as H, speedline as L, speedtypes as Q
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fs4b import MERGE
from .preprocess import smooth
from .speed import speed_accel
from .speed_explore import BLUE, INK2, ORANGE, POS, name, plt, save
from .speedhold_run import md

SIX, STOP, NEAR = [p for p in POS if p != "LB"], 5.0, 2
KINDS = ("smoothed real plays", "made plays, large turns 20%", "made plays, large turns 40%")
LATER = "2025"
f1, f2 = (lambda v: f"{v:.1f}"), (lambda v: f"{v:.2f}")


def on_grid(x, y, seed):
    """x and y on the combine's grid, at a random offset, as in the line test."""
    o = np.random.default_rng(seed).uniform(0, L.GRID, 2); return [np.round((v + a) / L.GRID) * L.GRID for v, a in zip((x, y), o)]


def high(s, c):
    """Is each cut a high point (True) or a low one?"""
    e = np.r_[0, c, len(s) - 1]; return np.array([s[e[i]] > s[e[i - 1]:e[i + 1] + 1].mean() for i in range(1, len(e) - 1)], bool)


def compare(a, b, ha, hb):
    """Cuts without (a) and with the grid (b) -> added, removed, of the added: moved by 3 or more frames."""
    m = H.match(a, b, NEAR) if len(a) and len(b) else np.full(len(a), -1); gone = np.flatnonzero(m < 0); new = np.setdiff1d(np.arange(len(b)), m[m >= 0]); kept = b[m[m >= 0]]
    pairs = sorted((abs(int(a[i]) - int(b[j])), i, j) for i in gone for j in new if ha[i] == hb[j] and not ((kept > min(a[i], b[j])) & (kept < max(a[i], b[j]))).any()); ui, uj = set(), set()
    for _, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i); uj.add(j)
    return len(new), len(gone), len(uj)


def _init(nm, types):
    global NM, C_
    NM, C_ = nm, types


def w_grid(a):
    """One play, three versions: cuts added, removed, moved; acceleration; the type of every segment with and without the grid."""
    uid, k, x, y = a; q = k >= 0; s = speed_accel(x, y)[0]; v = s[q]; made = [(*smooth(x, y)[:2],)]; out = []
    for large in L.LARGE:
        n = s.copy(); n[q], _ = L.flatten(v, large); made.append(L.rebuild(x, y, s, n))
    for X_, Y_ in made:
        (s0, a0), (s1, a1) = ([z[q].copy() for z in speed_accel(*p)] for p in ((X_, Y_), on_grid(X_, Y_, [20261225, uid]))); c0, c1 = X.cut(s0), X.cut(s1); e = np.r_[0, c0, len(s0) - 1]
        z0, z1 = (Q.numbers(s_, a_, e[:-1], e[1:], np.full(len(e) - 1, s_.max())) / Q.SCALE for s_, a_ in ((s0, a0), (s1, a1))); t0, t1 = (Q.nearest(z, C_)[0] for z in (z0, z1)); gs, ga = Q.gaps(z0 * Q.SCALE, z1 * Q.SCALE)
        out.append((len(c0), len(c1), *compare(c0, c1, high(s0, c0), high(s1, c1)), np.abs(a1 - a0), np.abs(s1 - s0).mean(), np.c_[t0 != t1, gs, ga, np.arange(len(t0)) == len(t0) - 1]))
    return out


def reps_ready(cfg):
    """Combine reps with speed, acceleration and cuts, all from x and y, from their first frame."""
    r = data.drill_reps(cfg); r["drill"] = r.drill_name.replace(MERGE); tr = data.drill_trajectories(r, cfg); assert_dev(tr); r = r.set_index("rep_id").loc[[t["id"] for t in tr]].reset_index(); r["years"] = np.where(r.draft_year == 2025, LATER, "2023-24")
    sa = [speed_accel(t["x"], t["y"]) for t in tr]; cuts = [X.cut(s) for s, _ in sa]; r["cuts"] = [len(c) for c in cuts]; r["his_max"] = [s.max() for s, _ in sa]; return r, tr, sa, cuts


def by_year(r, least=10, draws=300):
    """Cuts per rep in 2023-24 and 2025 inside the same drill and position, and the average difference with players drawn again."""
    q = r[r.pos_group != "LB"]; n = q.groupby(["drill", "pos_group", "years"]).cuts.agg(["size", "mean"]).unstack("years"); n = n[(n["size"].fillna(0) >= least).all(axis=1)]; t = pd.DataFrame({"reps, 2023-24": n["size", "2023-24"].astype(int), "reps, 2025": n["size", LATER].astype(int), "cuts per rep, 2023-24": n["mean", "2023-24"], "2025": n["mean", LATER]}).reset_index(); t["difference"] = t["2025"] - t["cuts per rep, 2023-24"]
    q = q.merge(t[["drill", "pos_group"]]); cell = pd.factorize(q.drill + q.pos_group)[0]; p = pd.factorize(q.nfl_id)[0]; rng = np.random.default_rng(0); D = []; w5 = (q.years == LATER).to_numpy(); m = cell.max() + 1; v = q.cuts.to_numpy(float)
    for _ in range(draws):
        w = np.bincount(rng.integers(p.max() + 1, size=p.max() + 1), minlength=p.max() + 1)[p].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            a, b = (np.bincount(cell, w * v * k, m) / np.bincount(cell, w * k, m) for k in (~w5, w5))
        D.append(np.nanmean(b - a))
    return t, t.difference.mean(), np.quantile(D, [.025, .975])


def draw_reps(rows, f):
    fig, ax = plt.subplots(6, 4, figsize=(19, 20), layout="constrained", height_ratios=(1.2, 1) * 3)
    for j, (head, s, a, c) in enumerate(rows):
        i, k = 2 * (j // 4), j % 4
        for x, y in ((ax[i, k], s), (ax[i + 1, k], a)):
            x.plot(y, color=BLUE, lw=2.2); [x.axvline(q, color=ORANGE, lw=1.6) for q in c]
        ax[i, k].set_ylim(0, s.max() * 1.08); ax[i + 1, k].axhline(0, color=INK2, lw=.7); ax[i, k].set_title(head, loc="left", fontsize=10); ax[i + 1, k].set_xlabel("frames since the rep's first frame")
        if k == 0:
            ax[i, k].set_ylabel("speed, yd/s"); ax[i + 1, k].set_ylabel("acceleration, yd/s²")
    fig.suptitle("12 random combine reps. Orange = cut", fontsize=13); save(fig, f, 75)


def main():
    t0 = time.time(); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "combine"); rep = od.parent; ids = np.sort(pd.read_parquet(rep / "types_fixed/segment_types.parquet", columns=["play"]).play.unique()); u = data.game_units(cfg).set_index("unit_id").reindex(ids); assert len(ids) == 17316 and u.nfl_id.notna().all()
    tr = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); g = u.pos_group.to_numpy().astype(str); z = np.load(rep / "types_fixed/average_curves.npz"); A = z[z.files[0]]; assert A.shape == (121, 40)
    with Pool(12, initializer=_init, initargs=(cutnoise.noise_model(cfg), A / Q.SCALE)) as pool:
        r = pool.map(w_grid, [(t["id"], t["k"], t["x"], t["y"]) for t in tr], chunksize=50)
    six = lambda v: float(np.mean([v[g == p].mean() for p in SIX])); T, P, Ac, worst = [], [], [], 0.0
    for j, kind in enumerate(KINDS):
        n0, n1, add, gone, moved = np.array([z[j][:5] for z in r]).T; pure = add > moved; v = 100.0 * (add > 0); worst = max(worst, six(v)); T.append({"plays": kind, "cuts per play, no grid": f2(six(n0)), "on the grid": f2(six(n1)), "plays that gain a cut, %": f2(six(v)), "of those: a truly new cut": f"{int(pure[g != 'LB'].sum())}", "only a moved cut": f"{int(((add > 0) & ~pure)[g != 'LB'].sum())}", "plays with a truly new cut, %": f2(six(100. * pure)), "plays that lose a cut, %": f2(six(100. * (gone > 0))), "cuts added": int(add[g != "LB"].sum()), "cuts removed": int(gone[g != "LB"].sum())}); P.append({"plays that gain a cut, %": kind, **{p: f2(v[g == p].mean()) for p in POS}})
        d = np.concatenate([z[j][5] for z in r]); e = np.concatenate([z[j][7] for z in r]); eg = np.repeat(g, [len(z[j][7]) for z in r]); avg = lambda m, c: float(np.mean([e[m & (eg == p), c].mean() for p in SIX]))
        for lab, m in (("finished", e[:, 3] == 0), ("last, and plays with no cuts", e[:, 3] == 1)):
            k = m & (eg != "LB"); Ac.append({"plays": kind, "segments": lab, "number": int(k.sum()), "acceleration, per frame, yd/s²: middle (95%)": "{:.2f} ({:.2f})".format(*np.quantile(d, [.5, .95])), "speed, per frame, yd/s: average": f"{np.mean([z[j][6] for z in r]):.3f}", "acceleration gap over the segment, yd/s²: middle (95%)": "{:.2f} ({:.2f})".format(*np.quantile(e[k, 2], [.5, .95])), "speed gap, % of max: middle (95%)": "{:.2f} ({:.2f})".format(*np.quantile(e[k, 1], [.5, .95])), "changes type, %": f1(100 * avg(m, 0))})
    R_, trs, sa, cuts = reps_ready(cfg); q = R_[R_.pos_group != "LB"]; agg = lambda t: {"reps": len(t), "cuts per rep": f2(t.cuts.mean()), "no cuts, %": f1(100 * (t.cuts == 0).mean())}; dr = pd.DataFrame([{"drill": d, **agg(t), **{f"{y}: cuts per rep (reps)": f"{t.cuts[t.years == y].mean():.2f} ({(t.years == y).sum()})" if (t.years == y).any() else "-" for y in ("2023-24", LATER)}} for d, t in q.groupby("drill")]).sort_values("cuts per rep", key=lambda s: s.astype(float), ascending=False)
    ov = pd.DataFrame([{"reps from": n, **agg(t)} for n, t in (("all", q), *q.groupby("years"), ("LB (3 players)", R_[R_.pos_group == "LB"]))]); cell, dm, dc = by_year(R_); cell.to_csv(od / "cuts_by_drill_position_year.csv", index=False, float_format="%.3f"); show = np.random.default_rng(0).choice(np.flatnonzero(R_.pos_group != "LB"), 12, replace=False)
    draw_reps([(f"{name(R_.pos_group[i])}, rep {R_.rep_id[i]}, {R_.draft_year[i]}\n{R_.drill[i]}", *sa[i], cuts[i]) for i in show], od / "random_reps.png"); stop = worst > STOP
    O = ["# Speed layer: the 121 types and the combine", "", *([SUMMARY, ""] if stop else []), "# Part 0: does the 0.4 line hold up on the combine's grid?", "", f"{'**Over the stop:**' if stop else 'Under the stop:'} the highest share of plays that gain a cut is {worst:.2f}% (stop: over {STOP:g}%). Settings: LOG.md, 2026-12-23. Six positions equal, LB apart.", "", "## Game plays on the 1/30-yd grid", "", f"Added = no cut within {NEAR} frames without the grid. Moved = an old cut of the same kind (high or low) that is 3 or more frames away. The stop counts both.", "", md(pd.DataFrame(T)), "", md(pd.DataFrame(P)), "", "## Speed, acceleration and types", "", "Same start and end frames with and without the grid.", "", md(pd.DataFrame(Ac)), "",
         "## Cuts per combine rep", "", "All 2023 and 2024 reps are on the grid. No 2025 rep is, so the test above says nothing about them.", "", md(ov), "", f"**Same drill and position, 2025 against 2023-24:** {len(cell)} drill and position pairs with 10 or more reps in both. 2025 has {dm:+.2f} cuts per rep on average ({dc[0]:+.2f} to {dc[1]:+.2f}). Every pair: cuts_by_drill_position_year.csv.", "", md(cell.sort_values("difference").assign(**{c: cell[c].map(f2) for c in ("cuts per rep, 2023-24", "2025", "difference")})), "", "By drill:", "", md(dr), "", "Drawing: [12 random reps with their cuts](random_reps.png)", ""]
    (od / "part0_grid.md").write_text("\n".join(O)); print("\n".join(O)); print(f"{time.time() - t0:.0f} s"); return not stop


SUMMARY = """**Part 0 went over the 5% stop: the grid adds a cut in more than 5% of plays.** The user then chose to go on with Parts 1 and 2 (report.md). The line, the smoothing and the 121 types are unchanged.

- **The grid adds a cut in 6.2% of smoothed real plays.** In the made plays it is 3.2 and 5.5%. Two of the three are over 5%.
- **Not all of these are new cuts.** In the smoothed real plays, 637 of the 1,105 plays that gain a cut have a truly new one (3.5% of plays). In the other 468, an old cut only moved by 3 or more frames. Truly new cuts alone stay under 5% in all three.
- **OL and DL are hit most:** 8.1 and 7.0% of plays, against 5.5 to 5.7% at the other positions.
- **The number of cuts hardly changes:** 2.09 to 2.11 per play. The grid also removes cuts, in 4.4% of plays.
- **Acceleration moves little compared with its limit.** Over a finished segment the gap is 0.19 yd/s² in the middle and 0.28 at the 95% point. The limit is 1.25. Still, 5.2% of finished segments change type, and 6.9% of last segments and plays with no cuts, because many types are close to each other.
- **This is about 2023 and 2024 only.** No 2025 rep is on the grid.
- **2025 has fewer cuts at the same drill and position:** 0.23 fewer per rep (0.17 to 0.30). In games the grid adds only about 0.02 cuts per play, so the grid as tested here does not explain most of that. The biggest gaps are in the drills with the most cuts.
- **Combine reps have 2.52 cuts on average, and 25% have none.** The 40-yard dash has none in 93% of reps."""

if __name__ == "__main__":
    main()
