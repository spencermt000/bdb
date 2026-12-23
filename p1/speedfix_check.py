"""Speed layer: checks of the new rule and its 5% line, before any types (LOG.md, 2026-12-22).

    .venv/bin/python -m p1.speedfix_check          -> out/reports/speed/types_fixed/check.md, fake_cuts_new_rule.csv
"""
import time
from multiprocessing import Pool

from . import speedline_run as LR  # first: it sets the thread limits

import numpy as np
import pandas as pd

from . import cutnoise, data, speedfix as X, speedfull as W, speedline as Q
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .speed import speed_accel
from .speed_explore import POS
from .speedhold_run import md

NOISE, KEEP, KINDS = .73, (.35, .45), ("old rule", "new rule", "new rule, ends by biggest move")


def _init(nm):
    global NM
    NM = nm


def w_line(a):
    """The line test's made plays at one noise level, noise alone, counted with the old and the new rule."""
    uid, k, x, y = a; q = k >= 0; s = speed_accel(x, y)[0]; v = s[q]; out = []
    for large in Q.LARGE:
        new = s.copy(); new[q], _ = Q.flatten(v, large); P, R = Q.rebuild(x, y, s, new); calm, w = (speed_accel(*Q.noisy(P, R, NM, m, [20261224, uid]))[0][q] for m in (0.0, NOISE))
        out.append((Q.count(w, calm, Q.YARDS)[1], X.count(w, calm, Q.YARDS), X.count(w, calm, Q.YARDS, False)))
    return out


def w_rule(s):
    """One play: cuts before and after the 3-frame minimum, the smaller side of each, the same turns found the other way, and backward."""
    f, c, n = X.found(s), X.cut(s), len(s) - 1; other = X.turning_points(s); b0, b1 = (n - g(s[::-1].copy())[::-1] for g in (X.found, X.cut))
    same = lambda a, b: 2 if np.array_equal(a, b) else int(len(a) == len(b) and all(abs(s[min(i, j):max(i, j) + 1] - s[i]).max() <= 2e-9 for i, j in zip(a, b)))
    ends = int(((f < 3) | (n - f < 3)).sum()); return len(f), len(c), ends, X.sides(s, f).min(1) if len(f) else np.zeros(0), X.sides(s, c).min(1) if len(c) else np.zeros(0), same(f, other), same(f, b0), same(c, b1)


def main():
    t0 = time.time(); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "types_fixed"); rep = cfg["paths"]["out"] / "reports"; nm = cutnoise.noise_model(cfg); F = pd.read_parquet(rep / "speed/explore/vectors.parquet", columns=["play", "frame", "speed"]); ids = F.play.to_numpy()[F.frame.to_numpy() == 0]; off = np.r_[np.flatnonzero(F.frame.to_numpy() == 0), len(F)]; S = [F.speed.to_numpy()[a:b].copy() for a, b in zip(off[:-1], off[1:])]
    U = data.game_units(cfg).set_index("unit_id").reindex(ids); assert len(ids) == 17316 and U.nfl_id.notna().all(); tr = data.game_trajectories(U.reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); g, player = U.pos_group.to_numpy().astype(str), pd.factorize(U.nfl_id)[0]
    with Pool(12, initializer=_init, initargs=(nm,)) as pool:
        r = pool.map(w_rule, S, chunksize=100); R = pool.map(w_line, [(t["id"], t["k"], t["x"], t["y"]) for t in tr], chunksize=50)
    nf, nc, ends = (np.array([z[i] for z in r]) for i in range(3)); side0, side1 = (np.concatenate([z[i] for z in r]) for i in (3, 4)); eq = np.array([z[5:] for z in r]); six = g != "LB"; x = S[int(np.flatnonzero(ids == 99827)[0])]
    rows, csv, asked = [], {"line, yd/s": Q.YARDS}, []
    for a, large in enumerate(Q.LARGE):
        for b, kind in enumerate(KINDS):
            e = LR.Set(kind, [z[a][b] for z in R], g, player, np.array([len(z) for z in S]) / 10, np.array([z.max() for z in S]), True); e.F = np.stack([e.F], 1); best, ci = e.lines(0); c = e.curves(0); csv[f"{kind}, large {100 * large:.0f}%: share of plays"] = c[0]
            rows.append({"rule": kind, "large turns": f"{100 * large:.0f}% of his max", **{f"line for a fake cut in {100 * t:.0f}% of plays, yd/s (95%)": f"{v:.3f} ({p:.2f} to {q:.2f})" for t, v, (p, q) in zip(LR.TARGETS, best, ci)}, "plays with a fake cut at 0.4, %": f"{100 * np.interp(.4, Q.YARDS, c[0]):.1f}"}); asked += [best[1]] if b == 1 else []
    line = pd.DataFrame(rows); pd.DataFrame(csv).to_csv(od / "fake_cuts_new_rule.csv", index=False, float_format="%.5f"); ok = all(KEEP[0] <= v <= KEEP[1] for v in asked)
    lost = pd.DataFrame([{"position": p, "cuts before the 3-frame minimum": int(nf[m].sum()), "removed": int((nf - nc)[m].sum()), "removed, %": f"{100 * (nf - nc)[m].sum() / nf[m].sum():.2f}", "close to the snap or end": int(ends[m].sum()), "two close together": int((nf - nc - ends)[m].sum()), "plays that lose a cut": int(((nf - nc)[m] > 0).sum())} for p, m in [*((p, g == p) for p in POS), ("all without LB", six)]])
    B = lambda i: f"{int((eq[:, i] == 2).sum()):,} plays the same, {int((eq[:, i] == 1).sum()):,} the same apart from ties, {int((eq[:, i] == 0).sum()):,} different"
    O = ["# Checks of the new rule for way 3", "", f"All 17,316 plays. Settings: LOG.md, 2026-12-22. The line test {'stays inside' if ok else '**falls outside**'} {KEEP[0]} to {KEEP[1]} yd/s.", "", "## The rule", "", f"- **Every turn of at least 0.4 yd/s on both sides is found** (checked with a second way of finding turns that doesn't go forward): {B(0)}.", f"- **Every cut has at least 0.4 on both sides:** the smallest is {side0.min():.4f} before the 3-frame minimum and {side1.min():.4f} after it. A side = the biggest change before the next cut, the snap or the end.",
         f"- **Backward, before the 3-frame minimum:** {B(1)}.", f"- **Backward, after it:** {B(2)}.", f"- **Play 99827** has cuts at frames {', '.join(map(str, X.cut(x)))}, where speed is {', '.join(f'{x[i]:.2f}' for i in X.cut(x))} yd/s.", "", "**How often the 3-frame minimum removes a cut**", "", md(lost), "", "## The 5% line at 0.73x noise", "", "Same made plays, noise and count as in the line report (noise alone). The old rule is run again as a check. 'Ends by biggest move' measures the first and last segment by the biggest move from their cut.", "", md(line), ""]
    (od / "check.md").write_text("\n".join(O)); print("\n".join(O)); print("different:", ids[eq[:, 0] == 0][:9], ids[eq[:, 1] == 0][:9], ids[eq[:, 2] == 0][:9], f"{time.time() - t0:.0f} s"); return ok


if __name__ == "__main__":
    main()
