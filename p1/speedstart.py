"""Speed layer: combine reps that begin with a sudden slowdown. Real, or an effect of the tracking and the smoothing at the edge? (LOG.md, 2026-12-23)
The vendor's speed is only used to compare.

    .venv/bin/python -m p1.speedstart          -> out/reports/speed/types_shared/step1.md, starts.csv, starts.png
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import data, speedcombine_grid as G
from .common import load_config, out_dir
from .speed import speed_accel
from .speed_explore import BLUE, INK2, ORANGE, name, plt, save
from .speedhold_run import md

SLOW, FIRST, WITHIN, REAL, FALSE, PLAYS, CUTS, KEEP = -2.0, 3, 9, .5, .25, 5000, 8, 12
VERDICTS = ("real", "can't tell", "not real")


def start_acc(a):
    return float(np.mean(a[:FIRST]))


def drop(v):
    """Biggest fall of a speed within its first frames, starting in the first 3."""
    v = np.asarray(v, float)[:WITHIN]; return float(max(v[i] - v[i:].min() for i in range(FIRST)))


def verdict(ours, vendor):
    q = vendor / ours; return "real" if q >= REAL else "not real" if q < FALSE else "can't tell"


def starts(tr, sa):
    """Every rep that begins with a sudden slowdown -> its row in the list, acceleration, both drops, verdict."""
    i = np.array([j for j, (_, a) in enumerate(sa) if start_acc(a) <= SLOW], int); d = [(drop(sa[j][0]), drop(tr[j]["s"])) for j in i]
    return pd.DataFrame({"row": i, "start_acceleration": [start_acc(sa[j][1]) for j in i], "drop": [a for a, _ in d], "vendor_drop": [b for _, b in d], "ratio": [b / a for a, b in d], "verdict": [verdict(a, b) for a, b in d]})


def w_known(a):
    x, y, v, at = a; s, acc = speed_accel(x, y); out = []
    for j in at:
        k = slice(j, j + KEEP); es, ea = speed_accel(x[k], y[k]); out.append((start_acc(ea), start_acc(acc[j:]), drop(es), drop(s[j:]), drop(v[k])))
    return np.array(out)


def known(tr, seed=0):
    """Paths cut at random later moments: acceleration at the edge and with all frames, and the three drops."""
    rng = np.random.default_rng(seed); jobs = [(t["x"], t["y"], t["s"], rng.integers(5, len(t["x"]) - KEEP, CUTS)) for t in tr if len(t["x"]) >= 25]
    with Pool(9) as pool:
        return np.concatenate(pool.map(w_known, jobs, chunksize=100))


def draw(rows, f):
    fig, ax = plt.subplots(6, 4, figsize=(19, 21), layout="constrained", height_ratios=(1.25, 1) * 3)
    for j, (head, t, s) in enumerate(rows):
        a, b = ax[2 * (j // 4), j % 4], ax[2 * (j // 4) + 1, j % 4]; m = min(16, len(s) - 1); step = np.hypot(np.diff(t["x"]), np.diff(t["y"]))[:m] * 10
        a.plot(np.arange(m) + .5, step, "o", color=INK2, ms=5, label="raw step"); a.plot(s[:m + 1], color=BLUE, lw=2.4, label="our speed"); a.plot(t["s"][:m + 1], color=ORANGE, lw=2, ls=(0, (4, 2)), label="vendor's speed (check only)"); a.set_ylim(0, None); a.set_title(head, loc="left", fontsize=10)
        b.plot(t["x"][:m + 1], t["y"][:m + 1], "-o", color="#a9a8a2", ms=4, lw=1); b.plot(t["x"][0], t["y"][0], "o", color=ORANGE, ms=9); b.set_aspect("equal", "datalim"); b.margins(.15)
        if j % 4 == 0:
            a.set_ylabel("yd/s"); b.set_ylabel("raw positions, yd")
    ax[0, 0].legend(frameon=False, fontsize=9); fig.suptitle("Combine reps that begin with a sudden slowdown. Top: speed in the first frames. Bottom: raw positions, orange = first frame", fontsize=13); save(fig, f, 70)


def main():
    t0 = time.time(); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "types_shared"); r, tr, sa, cuts = G.reps_ready(cfg); q = starts(tr, sa); i = q.row.to_numpy(); q = pd.concat([r.loc[i, ["rep_id", "nfl_id", "pos_group", "drill", "draft_year"]].reset_index(drop=True), q], axis=1); q["first_segment"] = ["finished" if len(cuts[j]) else "whole rep" for j in i]; q["first_cut"] = [cuts[j][0] if len(cuts[j]) else -1 for j in i]; step = [np.hypot(np.diff(tr[j]["x"]), np.diff(tr[j]["y"])) * 10 for j in i]; q["biggest_change_between_raw_steps"] = [np.abs(np.diff(s[:4])).max() for s in step]
    ids = np.sort(pd.read_parquet(od.parent / "types_fixed/segment_types.parquet", columns=["play"]).play.unique()); u = data.game_units(cfg).set_index("unit_id").reindex(ids).reset_index(); u = u[u.pos_group != "LB"].sample(PLAYS, random_state=0).reset_index(drop=True); gt = data.game_trajectories(u, cfg, pre_snap=True); G.assert_dev(gt); K = {"game plays": known(gt), "later in combine reps": known(tr)}
    a0 = np.array([start_acc(a) for _, a in sa]); T0 = pd.DataFrame([{"average acceleration in the first 3 frames": f"{x:g} yd/s² or lower", "reps": int((a0 <= x).sum()), "of all reps, %": f"{100 * (a0 <= x).mean():.2f}"} for x in (-2, -3, -4)]); T1 = []
    for n, o in K.items():
        e = o[:, 0] <= SLOW; ok = e & (o[:, 3] >= .6 * o[:, 2]); v = o[ok, 4] / o[ok, 2]; small = o[ok, 2] < 1.5; T1.append({"cut at a later moment": n, "moments": len(o), "slowdown at the edge": int(e.sum()), "of all, %": f"{100 * e.mean():.1f}", "made by the edge alone (above -1 with all frames), % of all moments": f"{100 * (e & (o[:, 1] > -1)).mean():.2f}", "edge minus all frames, yd/s²: 1%, middle, 99%": ", ".join(f"{x:+.1f}" for x in np.quantile(o[:, 0] - o[:, 1], [.01, .5, .99])), "known real": int(ok.sum()), "vendor's drop / ours: 0.5%, 5%, middle": ", ".join(f"{x:.2f}" for x in np.quantile(v, [.005, .05, .5])), "the same, drops under 1.5 yd/s": ", ".join(f"{x:.2f}" for x in np.quantile(v[small], [.005, .05, .5])), f"real ones under {REAL:g}, %": f"{100 * (v < REAL).mean():.2f}", f"under {FALSE:g}, %": f"{100 * (v < FALSE).mean():.2f}"})
    by = lambda c: q.groupby([c, "verdict"]).size().unstack(fill_value=0).reindex(columns=VERDICTS, fill_value=0).assign(all=lambda t: t.sum(axis=1)).sort_values("all", ascending=False).reset_index(); f = q[(q.first_segment == "finished") & (q.pos_group != "LB")]; T4 = q.drop(columns=["row", "nfl_id"]).sort_values("ratio"); T4 = T4.assign(**{c: T4[c].map("{:.2f}".format) for c in ("start_acceleration", "drop", "vendor_drop", "ratio", "biggest_change_between_raw_steps")}, draft_year=T4.draft_year.astype(str))
    rng = np.random.default_rng(0); c = q[q.verdict == "can't tell"]; show = pd.concat([c.head(4), *[z.iloc[np.sort(rng.permutation(len(z))[:n])] for z, n in ((q[q.verdict == "not real"], 8 - len(c.head(4)) // 2), (q[q.verdict == "real"], 12 - len(c.head(4)) - 8 + len(c.head(4)) // 2))]]); draw([(f"{x.verdict.upper()}: {name(x.pos_group)}, rep {x.rep_id}, {x.draft_year}\n{x.drill[:24]}. Drop {x.drop:.1f}, vendor {x.vendor_drop:.1f} yd/s", tr[x.row], sa[x.row][0]) for x in show.rename(columns={"drop": "drop_"}).rename(columns={"drop_": "drop"}).itertuples()], od / "starts.png")
    q.drop(columns="row").to_csv(od / "starts.csv", index=False, float_format="%.3f")
    O = [md(T0), "", f"Below: {SLOW:g} or lower.", "", "**By year**", "", md(by("draft_year").assign(draft_year=lambda t: t.draft_year.astype(str))), "", "**By drill**", "", md(by("drill")), "", "**What real slowdowns look like when a path is cut at the same kind of edge**", "", md(pd.DataFrame(T1)), "", f"Real = the vendor's drop is at least {REAL:g} of ours. Not real = under {FALSE:g}. In between = can't tell.", "", f"First segments that could make types (finished, without LB): {len(f)}, of which " + ", ".join(f"{(f.verdict == v).sum()} {v}" for v in VERDICTS) + ".", "", "**Every rep**", "", md(T4), "", "![12 reps](starts.png)", ""]
    (od / "step1.md").write_text("\n".join(O)); print("\n".join(O)); print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
