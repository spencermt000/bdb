"""Milestone 4, FS1-FS3 (spec §5.4; decisions in LOG.md "Milestone 4 decisions", logged before running).

    .venv/bin/python -m p1.fs123 [--workers N]

Data (development only): every development drill rep, and the §5.3 game sample (20 players x 30 plays per group).
Each fold's statistics use that fold's training players only (the other 4 folds). Drills and games separately.

Per trajectory: S1 original + five perturbations, each re-preprocessed and re-featurised from raw x / y:
  noise0.01, noise0.03 (add_noise on x / y; orientation unchanged), S2 (same raw data, other smoothing),
  warp0.8, warp1.2 (time_warp on x / y; orientation warped the same way, linear on the unwrapped angle).
Perturbed steps are matched to the original at clock f * t (f = warp factor, else 1), linear interpolation within one
moving piece (circular columns along the shorter arc).

FS1: drop flag per (fold, data) if noise0.03 self-correlation < 0.8 or undefined on > 20% of the noisy trajectory's
     moving steps. Column dropped only if flagged in every fold and every data set it applies to; any disagreement ->
     kept and flagged. Candidate (all window lengths of one base) dropped only if all its columns are dropped.
     noise0.01 and S2 reported only.
FS2: flag if Pearson < 0.9 for either warp in any fold / data set. Lin's CCC reported only. Nothing dropped.
FS3: pairwise single-predictor binned regression (50 quantile bins), held out by player (within the fold's 4 training
     folds: fit 3, score 1, rotate, mean R^2). Link if R^2 >= 0.9 both ways; groups = connected components. Circular
     target: mean R^2 over cos and sin. Columns dropped by FS1 excluded. Nothing dropped.
-> out/reports/fs123/ (report.md, fs1.csv, fs2.csv, fs3_r2_<kind>_fold<f>.csv, fs3_groups.csv, stats.npz)
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import data, features as F
from .common import load_config, out_dir
from .preprocess import add_noise, prep, prep_params, time_warp

PERTS = ["noise0.01", "noise0.03", "S2", "warp0.8", "warp1.2"]
FACTOR = {"warp0.8": 0.8, "warp1.2": 1.2}
FS1_R, FS1_UNDEF, FS2_R, FS3_R2 = 0.8, 0.2, 0.9, 0.9
N_BINS = 50
CFG = None  # set in workers


def ext_cols(cols):
    out = []
    for c in cols:
        out += [(c, "cos"), (c, "sin")] if F.is_circular(c) else [(c, "")]
    return out


def ext_vals(df, ec):
    m = np.empty((len(df), len(ec)))
    for k, (c, part) in enumerate(ec):
        v = df[c].to_numpy(float)
        m[:, k] = np.cos(v) if part == "cos" else np.sin(v) if part == "sin" else v
    return m


def warp_angle(o, f, dt=0.1):
    o = np.unwrap(np.deg2rad(np.asarray(o, float)))
    t = np.arange(len(o)) * dt
    tn = np.arange(0.0, t[-1] * f + 1e-9, dt)
    return np.rad2deg(np.interp(tn, t * f, o))


def match(orig, q, cols, f):
    """q's columns at clock f * orig.t (same piece only)."""
    tq = orig.t.to_numpy(float) * f
    qt = q.t.to_numpy(float); qp = q.piece.to_numpy()
    out = pd.DataFrame(np.nan, index=orig.index, columns=cols)
    if len(qt) < 2:
        return out
    i1 = np.clip(np.searchsorted(qt, tq), 1, len(qt) - 1); i0 = i1 - 1
    ok = (tq >= qt[i0]) & (tq <= qt[i1]) & (qp[i0] == qp[i1])
    span = qt[i1] - qt[i0]
    w = np.where(span > 0, (tq - qt[i0]) / np.where(span > 0, span, 1), 0.0)
    for c in cols:
        v = q[c].to_numpy(float)
        a, b = v[i0], v[i1]
        val = a + F.wrap(b - a) * w if F.is_circular(c) else a * (1 - w) + b * w
        out[c] = np.where(ok, val, np.nan)
    return out


def suff(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    a = np.where(m, a, 0.0); b = np.where(m, b, 0.0)
    return np.stack([m.sum(0), a.sum(0), b.sum(0), (a * a).sum(0), (b * b).sum(0), (a * b).sum(0)], axis=-1)


def process(tr):
    P = tr["_P"]; games = tr["kind"] == "game"
    start = "first" if games else "move"
    cols = F.columns(games); ec = ext_cols(cols)
    o = tr.get("o") if games else None
    step, L = P.get("step_yd", 0.5), P.get("L", 1.0)

    def feats(x, y, o_, pp):
        pr = prep(x, y, start=start, p=pp, o=o_)
        return F.compute(pr.steps, games=games, step=step, L=L)
    f0 = feats(tr["x"], tr["y"], o, P)
    stats = np.zeros((len(PERTS), len(ec), 6)); undef = np.zeros((len(PERTS), len(cols) + 1))
    if not len(f0):
        return tr["_meta"], stats, undef, None
    rng = np.random.default_rng(int(tr["id"]) * 2 + int(games))
    for k, name in enumerate(PERTS):
        if name.startswith("noise"):
            x, y = add_noise(tr["x"], tr["y"], sd=float(name[5:]), rng=rng); q = feats(x, y, o, P)
        elif name == "S2":
            q = feats(tr["x"], tr["y"], o, dict(P, smoothing="S2"))
        else:
            fct = FACTOR[name]
            x, y = time_warp(tr["x"], tr["y"], fct)
            q = feats(x, y, None if o is None else warp_angle(o, fct), P)
        undef[k, 0] = len(q)
        undef[k, 1:] = q[cols].isna().sum().to_numpy() if len(q) else 0
        m = match(f0, q, cols, FACTOR.get(name, 1.0)) if len(q) else pd.DataFrame(np.nan, index=f0.index, columns=cols)
        stats[k] = suff(ext_vals(f0, ec), ext_vals(m, ec))
    return tr["_meta"], stats, undef, f0[cols].to_numpy(np.float32)


# ---------------------------------------------------------------- pooling
def pearson(S):
    n, sx, sy, sxx, syy, sxy = (S[..., i] for i in range(6))
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / n; vx = sxx - sx * sx / n; vy = syy - sy * sy / n
        return cov / np.sqrt(vx * vy)


def ccc(S):
    n, sx, sy, sxx, syy, sxy = (S[..., i] for i in range(6))
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = sx / n, sy / n
        vx, vy = sxx / n - mx ** 2, syy / n - my ** 2
        cov = sxy / n - mx * my
        return 2 * cov / (vx + vy + (mx - my) ** 2)


def per_col(vals, ec, cols):
    """Ext-column values -> per column (circular: mean of cos and sin)."""
    s = pd.Series(vals, index=pd.MultiIndex.from_tuples(ec))
    return pd.Series([s[c].mean() for c in cols], index=cols)


# ---------------------------------------------------------------- FS3
def _bins(xf, xe):
    """50 quantile bins of the predictor, edges from its finite fit values."""
    mf = np.isfinite(xf)
    if mf.sum() < 100:
        return None
    edges = np.unique(np.quantile(xf[mf], np.linspace(0, 1, N_BINS + 1)[1:-1]))
    return np.searchsorted(edges, np.nan_to_num(xf)), np.searchsorted(edges, np.nan_to_num(xe)), len(edges) + 1, mf, np.isfinite(xe)


def binned_r2(B, yf, ye):
    """Held-out R^2 of y from the binned predictor B (from _bins)."""
    bf, be, nb, mxf, mxe = B
    mf = mxf & np.isfinite(yf); me = mxe & np.isfinite(ye)
    if mf.sum() < 100 or me.sum() < 50:
        return np.nan
    cnt = np.bincount(bf[mf], minlength=nb); sm = np.bincount(bf[mf], weights=yf[mf], minlength=nb)
    mean = np.where(cnt > 0, sm / np.maximum(cnt, 1), yf[mf].mean())
    y = ye[me]; pred = mean[be[me]]
    sst = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - pred) ** 2).sum() / sst if sst > 0 else np.nan


def fs3_fold(X, cols, split, f, n_folds):
    """R[a, b] = mean held-out R^2 of column b from column a, over inner player rotations (training folds of f)."""
    inner = [g for g in range(n_folds) if g != f]
    R = np.zeros((len(cols), len(cols))); cnt = np.zeros_like(R)
    for g in inner:
        fit = np.isin(split, [f"fold{h}" for h in inner if h != g]); ev = split == f"fold{g}"
        Xf, Xe = X[fit], X[ev]
        targets = []
        for b, cb in enumerate(cols):
            if F.is_circular(cb):
                targets.append([(np.cos(Xf[:, b]), np.cos(Xe[:, b])), (np.sin(Xf[:, b]), np.sin(Xe[:, b]))])
            else:
                targets.append([(Xf[:, b], Xe[:, b])])
        for a in range(len(cols)):
            B = _bins(Xf[:, a], Xe[:, a])
            if B is None:
                continue
            for b in range(len(cols)):
                if a == b:
                    continue
                with np.errstate(invalid="ignore"):
                    r = np.nanmean([binned_r2(B, yf, ye) for yf, ye in targets[b]])
                if np.isfinite(r):
                    R[a, b] += r; cnt[a, b] += 1
    with np.errstate(invalid="ignore"):
        return R / cnt


def components(cols, links):
    parent = {c: c for c in cols}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]; c = parent[c]
        return c
    for a, b in links:
        parent[find(a)] = find(b)
    groups = {}
    for c in cols:
        groups.setdefault(find(c), []).append(c)
    return [sorted(g, key=cols.index) for g in groups.values() if len(g) > 1]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--kinds", nargs="+", default=["drill", "game"])
    ap.add_argument("--out", default="fs123", help="subfolder of out/reports")
    ap.add_argument("--prior-drops", default=None,
                    help="summary.json of an earlier run: its FS1 drops are kept for every column not recomputed "
                         "here (rerun of F3 after the build fix)")
    a = ap.parse_args()
    cfg = load_config(); P = prep_params(cfg); nf = cfg["splits"]["n_folds"]
    od = out_dir(cfg, "reports", *a.out.split("/"))
    print("loading development drills and game sample ...", flush=True)
    drills = data.drill_trajectories(data.drill_reps(cfg), cfg) if "drill" in a.kinds else []
    games = data.game_trajectories(data.game_sample(cfg, per_group=20, plays=30, seed=0), cfg) \
        if "game" in a.kinds else []
    trs = drills + games
    assert not any(t["split"] == "test" for t in trs)
    for t in trs:
        t["_P"] = P
        t["_meta"] = {"kind": t["kind"], "id": t["id"], "nfl_id": t["nfl_id"], "pos_group": t["pos_group"],
                      "split": t["split"]}
    print(f"{len(drills)} drill reps, {len(games)} game plays; 1 + {len(PERTS)} preps + feature sets each", flush=True)
    res = {k: [] for k in a.kinds}
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process, trs, chunksize=4), 1):
            res[r[0]["kind"]].append(r)
            if i % 250 == 0 or i == len(trs):
                el = time.time() - t0
                print(f"  {i}/{len(trs)} trajectories, {el:.0f}s, ~{el / i * (len(trs) - i):.0f}s left", flush=True)

    fs1_rows, fs2_rows, groups_rows, fs3_mats = [], [], [], {}
    for kind, R in res.items():
        cols = F.columns(kind == "game"); ec = ext_cols(cols)
        meta = pd.DataFrame([r[0] for r in R])
        ST = np.stack([r[1] for r in R]); UD = np.stack([r[2] for r in R])
        for f in range(nf):
            tr = (meta.split != f"fold{f}").to_numpy()
            S = ST[tr].sum(0); U = UD[tr].sum(0)
            for k, name in enumerate(PERTS):
                r = per_col(pearson(S[k]), ec, cols)
                c = per_col(ccc(S[k]), ec, cols)
                und = pd.Series(U[k, 1:] / max(U[k, 0], 1), index=cols)
                for col in cols:
                    row = {"kind": kind, "fold": f, "pert": name, "col": col, "base": F.base_of(col),
                           "r": r[col], "ccc": c[col], "undefined": und[col]}
                    (fs1_rows if not name.startswith("warp") else fs2_rows).append(row)
        np.savez_compressed(od / f"stats_{kind}.npz", stats=ST, undef=UD)
        meta.to_csv(od / f"meta_{kind}.csv", index=False)
    fs1 = pd.DataFrame(fs1_rows); fs2 = pd.DataFrame(fs2_rows)
    fs1.to_csv(od / "fs1.csv", index=False); fs2.to_csv(od / "fs2.csv", index=False)

    # FS1 decisions
    f3 = fs1[fs1.pert == "noise0.03"].copy()
    f3["drop_flag"] = (f3.r < FS1_R) | (f3.undefined > FS1_UNDEF) | f3.r.isna()
    d1 = f3.groupby("col").agg(n_flag=("drop_flag", "sum"), n_cells=("drop_flag", "size"),
                               r_min=("r", "min"), r_max=("r", "max"), undef_max=("undefined", "max"),
                               kinds=("kind", lambda s: ",".join(sorted(set(s)))))
    d1["decision"] = np.where(d1.n_flag == d1.n_cells, "drop",
                              np.where(d1.n_flag > 0, "keep, flagged (disagreement)", "keep"))
    oth = fs1[fs1.pert != "noise0.03"].groupby(["col", "pert"]).r.min().unstack()
    d1 = d1.join(oth.add_prefix("r_min_"))
    allcols = F.columns(True)
    d1 = d1.reindex([c for c in allcols if c in d1.index])
    cand = d1.groupby(lambda c: F.base_of(c)).decision.agg(lambda s: "drop" if (s == "drop").all() else
                                                           ("keep (some lengths dropped)" if (s == "drop").any() else "keep"))
    cand = cand.reindex(list(dict.fromkeys(F.base_of(c) for c in d1.index)))
    dropped_cols = set(d1.index[d1.decision == "drop"])
    if a.prior_drops:
        prior = set(json.loads(open(a.prior_drops).read())["fs1_dropped_columns"])
        dropped_cols = {c for c in prior if c not in d1.index} | dropped_cols

    # FS2
    d2 = fs2.groupby(["col", "pert"]).agg(r_min=("r", "min"), ccc_min=("ccc", "min")).unstack()
    d2.columns = [f"{a}_{b}" for a, b in d2.columns]
    d2["flag"] = (fs2.groupby("col").r.min() < FS2_R)
    d2["n_cells_below"] = fs2.assign(b=fs2.r < FS2_R).groupby("col").b.sum()
    d2 = d2.reindex([c for c in allcols if c in d2.index])

    # FS3
    print("FS3 pairwise binned regressions ...", flush=True)
    fs3_out = {}
    for kind, R in res.items():
        cols_all = F.columns(kind == "game")
        meta = pd.DataFrame([r[0] for r in R])
        keep = [i for i, r in enumerate(R) if r[3] is not None]
        X = np.concatenate([R[i][3] for i in keep]).astype(np.float64)
        split = np.concatenate([[R[i][0]["split"]] * len(R[i][3]) for i in keep])
        cols = [c for c in cols_all if c not in dropped_cols]
        X = X[:, [cols_all.index(c) for c in cols]]
        mats = []
        for f in range(nf):
            t1 = time.time()
            M = fs3_fold(X, cols, split, f, nf)
            mats.append(M)
            pd.DataFrame(M, index=cols, columns=cols).to_csv(od / f"fs3_r2_{kind}_fold{f}.csv")
            print(f"  {kind} fold {f}: {len(cols)} columns, {(split != f'fold{f}').sum()} training steps, "
                  f"{time.time() - t1:.0f}s", flush=True)
        mats = np.stack(mats)
        mutual = (mats >= FS3_R2) & (np.transpose(mats, (0, 2, 1)) >= FS3_R2)
        per_fold = [components(cols, [(cols[i], cols[j]) for i, j in zip(*np.nonzero(np.triu(mutual[f], 1)))])
                    for f in range(nf)]
        all_folds = np.all(mutual, 0); any_fold = np.any(mutual, 0)
        cons = components(cols, [(cols[i], cols[j]) for i, j in zip(*np.nonzero(np.triu(all_folds, 1)))])
        loose = components(cols, [(cols[i], cols[j]) for i, j in zip(*np.nonzero(np.triu(any_fold, 1)))])
        oneway = np.all(mats >= FS3_R2, 0) & ~all_folds
        ow = [(cols[i], cols[j], float(mats[:, i, j].min())) for i, j in zip(*np.nonzero(oneway))]
        fs3_out[kind] = {"cols": cols, "consensus": cons, "any_fold": loose, "per_fold": per_fold, "oneway": ow,
                         "mats": mats}
        for g_i, g in enumerate(cons):
            groups_rows.append({"kind": kind, "group": g_i + 1, "columns": " ".join(g)})
    pd.DataFrame(groups_rows).to_csv(od / "fs3_groups.csv", index=False)

    # report
    L = ["# Milestone 4: FS1-FS3", "",
         f"Development players only. {len(drills)} drill reps, {len(games)} game plays (§5.3 sample). "
         "Each fold's numbers use its training players only (the other 4 folds). Rules and implementation details "
         "were fixed before running (LOG.md, 'Milestone 4 decisions').", "",
         "## FS1: measurable? (drop on noise sd 0.03 only: r < 0.8 or undefined > 20%)", "",
         "Cells = folds x data sets the column applies to (10 for A-E, 5 for F). r = self-correlation, min / max over "
         "cells; noise 0.01 and S2 are reported only (min over cells).", "",
         d1.round(3).to_markdown(), "", "### FS1 by candidate (all window lengths of one base)", "",
         cand.to_frame("FS1").to_markdown(), "",
         "## FS2: tempo-free? (flag if Pearson < 0.9 for either warp in any fold / data set; drop nothing)", "",
         "r_min / ccc_min = minimum over folds and data sets. CCC is reported only (Pearson can't see a uniform "
         "rescaling).", "", d2.round(3).to_markdown(), "",
         "## FS3: duplicate groups (held-out R^2 >= 0.9 both ways, by player; drop nothing)", ""]
    for kind, o in fs3_out.items():
        L += [f"### {kind}s ({len(o['cols'])} columns after FS1)", "",
              "Linked in all 5 folds (consensus groups):", ""]
        L += [f"- {' · '.join(g)}" for g in o["consensus"]] or ["- none"]
        L += ["", "Linked in at least one fold (looser groups):", ""]
        L += [f"- {' · '.join(g)}" for g in o["any_fold"]] or ["- none"]
        L += ["", "One-way only (A rebuilds B at R^2 >= 0.9 in every fold, not the reverse): "
              + (", ".join(f"{a} → {b} ({r:.2f})" for a, b, r in o["oneway"]) or "none"), ""]
    (od / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    summary = {"fs1_dropped_columns": sorted(dropped_cols),
               "fs1_dropped_candidates": [b for b, v in cand.items() if v == "drop"],
               "fs1_flagged": list(d1.index[d1.decision.str.startswith("keep, flagged")]),
               "fs2_flagged": list(d2.index[d2.flag])}
    (od / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
