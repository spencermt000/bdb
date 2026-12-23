"""Milestone 3: structure check on development shuttle reps (spec §9.3; user 2026-12-21).

    .venv/bin/python -m p1.structure_check

This checks preprocessing only: nothing here drops, ranks or selects features (that is FS1-FS6).

Data: development shuttle reps with far-point span >= complete_shuttle_span (6 yd), preprocessed with config S1,
all A-E candidates (F needs orientation; drills have none).

Fixed before running:
- Turns are located from the drill layout only: the two far points along the rep's main axis (frame of min / max
  projection). Turn centre k = the step whose clock time is nearest the far-point frame time.
- Turn region T_k = steps of the same piece within +-TURN_HW (1.5 yd) of progress of the centre (a 180 deg pivot
  spans ~pi yd of progress). Mid-run M = steps between the two centres more than MID_GAP (3 yd) from both.
- Per candidate column and rep: D_TT = mean |f_i - f_j| over i in T1, j in T2; D_TM = mean over i in T1 u T2, j in M
  (circular difference for circular features; pairs with a NaN skipped). The rep "shows the structure" if
  D_TT < D_TM; undefined (counted as not showing it) if either mean has no valid pair.
- Mirrored variant (primary; spec §5.6 mirrors whole segments): signed features in each region are multiplied by
  the sign of that region's net turn (psi at last step - first step); a region with |net turn| < 15 deg keeps its sign.
  The raw (unmirrored) variant is reported too.
- Share of reps, 95% interval from 2,000 resamples of players (cluster bootstrap, seed 0).
- Milestone 3 passes if at least one A-D column (tempo-free) has a mirrored point-estimate share >= 0.90.
Similarity matrices: exp(-|f_i - f_j| / IQR(f over all reps' steps)), 5 seeded reps per candidate base.
-> out/reports/structure_check/ (report.md, per_rep.parquet, summary.csv, figs/<base>.png)
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data, features as F
from .common import load_config, out_dir
from .pilot_smoothing import far_points
from .preprocess import prep, prep_params

TURN_HW = 1.5
MID_GAP = 3.0
SIDE_MIN = np.deg2rad(15)
PASS_SHARE = 0.90
N_BOOT = 2000
N_PLOT = 5


def regions(tr, pr):
    (i1, i2), span = far_points(tr["x"], tr["y"])
    s = pr.steps
    if not len(s):
        return None
    st = s.t.to_numpy(); p = s.p.to_numpy(); pc = s.piece.to_numpy()
    cs = [int(np.argmin(np.abs(st - i * 0.1))) for i in (i1, i2)]
    T = [np.flatnonzero((pc == pc[c]) & (np.abs(p - p[c]) <= TURN_HW)) for c in cs]
    M = np.flatnonzero((pc == pc[cs[0]]) & (pc == pc[cs[1]]) & (p > p[cs[0]] + MID_GAP) & (p < p[cs[1]] - MID_GAP))
    return {"T1": T[0], "T2": T[1], "M": M, "c": cs, "span": span}


def side(psi, idx):
    if len(idx) < 2:
        return 1.0
    net = psi[idx[-1]] - psi[idx[0]]
    return 1.0 if abs(net) < SIDE_MIN else float(np.sign(net))


def mean_dist(a, b, circ):
    d = a[:, None] - b[None, :]
    if circ:
        d = F.wrap(d)
    d = np.abs(d)
    return float(np.nanmean(d)) if np.isfinite(d).any() else np.nan


def rep_rows(tr, P, cols):
    pr = prep(tr["x"], tr["y"], start="move", p=P)
    R = regions(tr, pr)
    if R is None:
        return [], None
    f = F.compute(pr.steps, games=False, step=P.get("step_yd", 0.5), L=P.get("L", 1.0))
    psi = pr.steps.psi.to_numpy()
    sg = {k: side(psi, R[k]) for k in ("T1", "T2", "M")}
    rows = []
    for c in cols:
        v = f[c].to_numpy(float); circ = F.is_circular(c)
        for variant in ("raw", "mirrored"):
            def get(k):
                x = v[R[k]]
                return x * sg[k] if (variant == "mirrored" and F.is_signed(c)) else x
            t1, t2, m = get("T1"), get("T2"), get("M")
            dtt = mean_dist(t1, t2, circ) if len(t1) and len(t2) else np.nan
            dtm = mean_dist(np.r_[t1, t2], m, circ) if len(m) else np.nan
            rows.append({"rep_id": tr["id"], "nfl_id": tr["nfl_id"], "pos_group": tr["pos_group"], "col": c,
                         "variant": variant, "d_tt": dtt, "d_tm": dtm,
                         "shows": bool(np.isfinite(dtt) and np.isfinite(dtm) and dtt < dtm),
                         "undefined": not (np.isfinite(dtt) and np.isfinite(dtm)),
                         "n_t1": len(R["T1"]), "n_t2": len(R["T2"]), "n_mid": len(R["M"]),
                         "opposite_sides": sg["T1"] * sg["T2"] < 0})
    return rows, (pr, f, R)


def boot_share(df, rng):
    """Share of reps showing the structure, with a player-cluster bootstrap interval."""
    by = df.groupby("nfl_id").shows.agg(["sum", "size"])
    s, n = by["sum"].to_numpy(float), by["size"].to_numpy(float)
    idx = rng.integers(0, len(by), size=(N_BOOT, len(by)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def plot_sim(base, cache, scale, od):
    cols = [F.wname(base, w) for w in F.WINDOWS] if F.BASE[base] else [base]
    fig, axes = plt.subplots(len(cols), len(cache), figsize=(3.2 * len(cache), 3.0 * len(cols)), squeeze=False)
    for j, (rid, (pr, f, R)) in enumerate(cache.items()):
        for i, c in enumerate(cols):
            v = f[c].to_numpy(float)
            d = v[:, None] - v[None, :]
            if F.is_circular(c):
                d = F.wrap(d)
            S = np.exp(-np.abs(d) / scale[c])
            ax = axes[i, j]
            ax.imshow(S, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            for k, col in (("T1", "cyan"), ("T2", "lime")):
                if len(R[k]):
                    a, b = R[k][0] - 0.5, R[k][-1] + 0.5
                    ax.plot([a, b, b, a, a], [a, a, b, b, a], color=col, lw=0.8)
            ax.set_title(f"{c}  rep {rid}", fontsize=7); ax.tick_params(labelsize=5)
    fig.suptitle(f"{base}: step x step similarity exp(-|diff| / IQR); cyan = turn 1, lime = turn 2 (layout)",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(od / f"{base}.png", dpi=80); plt.close(fig)


def main():
    cfg = load_config(); P = prep_params(cfg)
    span_min = cfg["preprocess"]["complete_shuttle_span"]
    od = out_dir(cfg, "reports", "structure_check"); figs = out_dir(cfg, "reports", "structure_check", "figs")
    print("loading development shuttle reps ...", flush=True)
    reps = data.drill_reps(cfg, drills=["SHORT_SHUTTLE"])
    trs = data.drill_trajectories(reps, cfg)
    assert not any(t["split"] == "test" for t in trs)
    spans = np.array([far_points(t["x"], t["y"])[1] for t in trs])
    keep = [t for t, sp in zip(trs, spans) if sp >= span_min]
    print(f"{len(trs)} development shuttle reps, {len(keep)} complete (span >= {span_min} yd), "
          f"{len(trs) - len(keep)} excluded; {len({t['nfl_id'] for t in keep})} players", flush=True)
    cols = F.columns(games=False)
    rng = np.random.default_rng(0)
    plot_ids = set(int(i) for i in rng.choice([t["id"] for t in keep], N_PLOT, replace=False))
    rows, cache, allf = [], {}, []
    t0 = time.time()
    for n, tr in enumerate(keep, 1):
        r, obj = rep_rows(tr, P, cols)
        rows += r
        if obj is not None:
            allf.append(obj[1][cols])
            if tr["id"] in plot_ids:
                cache[tr["id"]] = obj
        if n % 25 == 0 or n == len(keep):
            print(f"  {n}/{len(keep)} reps, {time.time() - t0:.0f}s", flush=True)
    D = pd.DataFrame(rows)
    D.to_parquet(od / "per_rep.parquet", index=False)

    allf = pd.concat(allf)
    scale = {}
    for c in cols:
        q = np.nanpercentile(allf[c], [25, 75])
        scale[c] = max(q[1] - q[0], 1e-6)
    print("similarity figures ...", flush=True)
    for b in [b for b in F.BASE if not b.startswith("F")]:
        plot_sim(b, cache, scale, figs)

    print("bootstrap intervals ...", flush=True)
    out = []
    brng = np.random.default_rng(0)
    for (c, var), g in D.groupby(["col", "variant"], sort=False):
        sh, lo, hi = boot_share(g, brng)
        out.append({"col": c, "base": F.base_of(c), "group": c[0], "variant": var, "share": sh, "lo95": lo,
                    "hi95": hi, "undefined": int(g.undefined.sum()),
                    "median_ratio_tt_tm": float(np.nanmedian(g.d_tt / g.d_tm))})
    Sm = pd.DataFrame(out)
    Sm.to_csv(od / "summary.csv", index=False)
    wide = Sm.pivot(index="col", columns="variant", values="share").reindex(cols)
    tab = pd.DataFrame({
        "group": [F.GROUPS[c[0]] for c in cols],
        "share_mirrored": wide["mirrored"],
        "95% interval (mirrored)": [f"{a:.3f}-{b:.3f}" for a, b in
                                    Sm[Sm.variant == "mirrored"].set_index("col").loc[cols, ["lo95", "hi95"]].to_numpy()],
        "share_raw": wide["raw"],
        "undefined_reps": Sm[Sm.variant == "mirrored"].set_index("col").loc[cols, "undefined"],
        "median D_TT/D_TM (mirrored)": Sm[Sm.variant == "mirrored"].set_index("col").loc[cols, "median_ratio_tt_tm"],
    }, index=cols)
    td = tab[[c[0] in "ABCD" for c in cols]]
    passing = td[td.share_mirrored >= PASS_SHARE]
    ok = len(passing) > 0
    opp = D.drop_duplicates("rep_id").opposite_sides.mean()
    reg = D.drop_duplicates("rep_id")[["n_t1", "n_t2", "n_mid"]].describe().loc[["mean", "min", "max"]].round(1)
    L = ["# Milestone 3: structure check (development shuttle reps)", "",
         "Checks preprocessing only. Nothing here drops, ranks or selects a feature; columns are in ID order.", "",
         f"Reps: {len(trs)} development shuttle reps; {len(keep)} complete (far-point span >= {span_min} yd), "
         f"{len(trs) - len(keep)} excluded; {D.nfl_id.nunique()} players. Turn regions from the layout's far points "
         f"(+-{TURN_HW} yd progress); mid-run = between turns, > {MID_GAP} yd from both. A rep shows the structure if "
         "the mean |difference| turn 1 vs turn 2 is smaller than turn vs mid-run. Mirrored = signed features flipped "
         "to each region's own side (primary). Interval: player cluster bootstrap, 2,000 resamples.", "",
         f"Steps per region (mean / min / max):", "", reg.to_markdown(), "",
         f"Reps whose two turns are on opposite sides (left vs right): {opp:.1%}.", "",
         f"## Result: **{'PASS' if ok else 'FAIL'}** — {len(passing)} of {len(td)} tempo-free (A-D) columns show the "
         f"structure in >= {PASS_SHARE:.0%} of reps (mirrored).", "",
         "## All candidates (A-E, ID order)", "", tab.round(3).to_markdown(), "",
         "E columns are tempo versions; reported, not part of the pass criterion. F needs orientation (games only).", "",
         "Similarity matrices: figs/<base>.png (5 seeded reps; rows = window lengths)."]
    (od / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
