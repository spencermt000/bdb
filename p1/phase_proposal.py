"""Proposal data for FS4 drill phases (user 2026-12-21): brake / pivot / drive around each shuttle reversal, defined by
distance to the far point only. Uses positions and clock order only: no speed, no candidate feature.

    .venv/bin/python -m p1.phase_proposal

Per complete development shuttle rep (span >= 6 yd), S1 steps: d_k = distance along the rep's main axis from the step
to far point k (the far points are the min / max projection, as in the structure check). A step near far point k is
'pivot' if d_k <= D_pivot, 'brake' if D_pivot < d_k <= D_outer and the step comes before the far-point frame, 'drive'
if after; everything else is 'run'. Reports steps and yards of progress per phase for candidate (D_pivot, D_outer).
-> out/reports/fs123/phase_proposal.md
"""
import numpy as np
import pandas as pd

from . import data
from .common import load_config, out_dir
from .preprocess import prep, prep_params

CANDIDATES = [(0.25, 1.5), (0.5, 1.5), (0.5, 2.0), (0.75, 2.0), (0.75, 2.5), (1.0, 2.5)]


def main():
    cfg = load_config(); P = prep_params(cfg); span_min = cfg["preprocess"]["complete_shuttle_span"]
    trs = data.drill_trajectories(data.drill_reps(cfg, drills=["SHORT_SHUTTLE"]), cfg)
    assert not any(t["split"] == "test" for t in trs)
    rows, geo = [], []
    for tr in trs:
        x, y = tr["x"], tr["y"]
        X = np.c_[x - x.mean(), y - y.mean()]
        ax = np.linalg.svd(X, full_matrices=False)[2][0]
        u = X @ ax
        i1, i2 = sorted([int(np.argmin(u)), int(np.argmax(u))])
        span = u.max() - u.min()
        if span < span_min:
            continue
        s = prep(x, y, start="move", p=P).steps
        us = np.c_[s.x - x.mean(), s.y - y.mean()] @ ax
        t = s.t.to_numpy()
        far = [(u[i1], i1 * 0.1), (u[i2], i2 * 0.1)]
        # geometry: start position relative to the far points; progress spent near each far point
        geo.append({"span": span, "start_to_far1": abs(u[np.argmax(np.hypot(np.diff(x, prepend=x[0]),
                                                                                np.diff(y, prepend=y[0])) > 0)] - u[i1]),
                    **{f"prog_within_{d}": np.mean([(np.abs(us - uf) <= d).sum() * 0.5 for uf, _ in far])
                       for d in (0.25, 0.5, 0.75, 1.0)}})
        for dp, do in CANDIDATES:
            lab = np.full(len(s), "run", dtype=object)
            for k, (uf, tf) in enumerate(far):
                d = np.abs(us - uf)
                lab[d <= dp] = f"pivot{k + 1}"
                near = (d > dp) & (d <= do)
                lab[near & (t < tf)] = np.where(lab[near & (t < tf)] == "run", f"brake{k + 1}", lab[near & (t < tf)])
                lab[near & (t >= tf)] = np.where(lab[near & (t >= tf)] == "run", f"drive{k + 1}", lab[near & (t >= tf)])
            c = pd.Series(lab).value_counts()
            rows.append({"cand": f"pivot <= {dp}, brake/drive {dp}-{do} yd", **c.to_dict(), "rep": tr["id"]})
    R = pd.DataFrame(rows).fillna(0)
    phases = [f"{p}{k}" for k in (1, 2) for p in ("brake", "pivot", "drive")] + ["run"]
    tab = R.groupby("cand", sort=False)[phases].agg(["median", "min"]).astype(int)
    zero = R.groupby("cand", sort=False)[phases].agg(lambda v: (v == 0).mean()).round(3)
    G = pd.DataFrame(geo).describe().loc[["mean", "50%", "min", "max"]].round(2)
    L = ["# FS4 drill phases: proposal data (positions and clock order only)", "",
         f"{len(R.rep.unique())} complete development shuttle reps. Distance d = along the rep's main axis to the far "
         "point. pivot: d <= D_pivot; brake: D_pivot < d <= D_outer before the far-point frame; drive: same, after; "
         "else run.", "", "## Geometry", "",
         "start_to_far1 = axis distance from the first moving frame to far point 1 (yd). prog_within_d = yards of "
         "progress (0.5-yd steps) spent within d yd of a far point, mean of the two turns.", "",
         G.to_markdown(), "", "## Steps per phase (median / min over reps), by candidate distances", "",
         tab.to_markdown(), "", "## Share of reps where a phase gets 0 steps", "", zero.to_markdown()]
    p = out_dir(cfg, "reports", "fs123") / "phase_proposal.md"
    p.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
