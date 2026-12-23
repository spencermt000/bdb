"""Milestone 4, FS4b: name the drill from one full rep (post hoc, user 2026-12-21; design in LOG.md before running).

    .venv/bin/python -m p1.fs4b [--workers N]

Drill name merges (MERGE), drills with >= 30 development reps; per position group, drills with >= 10 of that group's
development reps; groups with >= 3 drills are scored and averaged. Each candidate column is sampled at 20 equal points
over the first 20 yd of trajectory progress (shorter reps: overlap only); no flipping: each pair is compared as is
and mirrored (signed columns negated) and the smaller distance kept; kNN (k = 5) from other players of the same group
within the fold's training players; mean squared difference over overlapping points.
Tempo (rerun 2026-12-21): thirds by average speed within drill x position group (fold training reps); cells with < 15
training reps left out; slow and fast neighbour sets equal in size per cell; cross = slow->fast and fast->slow;
same = slow->slow and fast->fast. Columns: every FS1 survivor at every length; baselines RAND (N(0,1) per step) and LEN (total
progress, one value). Picks: highest-mean length per base and fold; within FS3 drill consensus groups carry the best
plus any within one paired SE. Selection score = mean(accuracy, cross-tempo accuracy).
Gate: best column accuracy < 0.95 and >= 0.10 above both baselines, else unusable.
-> out/reports/fs4b/ (report.md, scores.csv, by_group.csv, picks.csv)
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import data, features as F
from .scoring import bal_acc, counts, dist2, equal_refs, knn, mirror, tempo_thirds
from .common import load_config, out_dir
from .preprocess import prep, prep_params

MERGE = {"POST_CORNER_ROUTE_LEFT": "POST_CORNER_ROUTE", "POST_CORNER_ROUTE_RIGHT": "POST_CORNER_ROUTE",
         "OVER_THE_SHOULDER_ADJUST": "OVER_SHOULDER_ADJUST", "PASS_PRO-MIRROR_DRILL": "PASS_PRO_MIRROR_DRILL",
         "SPEED_OUT_LEFT": "SPEED_OUT_ROUTE_LEFT", "LINE": "LINE_DRILL"}
MIN_DRILL, MIN_GROUP_DRILL, MIN_GROUP_DRILLS = 30, 10, 3
NPTS, SPAN = 20, 20.0
K, MIN_OVERLAP, N_BOOT = 5, 5, 1000
RAND, LEN = "RAND", "LEN"
MODES = ["all", "slow_to_fast", "fast_to_slow", "slow_to_slow", "fast_to_fast"]


def process(tr):
    P = tr["_P"]; cols = tr["_cols"]
    pr = prep(tr["x"], tr["y"], start="move", p=P)
    s = pr.steps
    meta = {k: tr[k] for k in ("id", "nfl_id", "pos_group", "split", "drill")}
    meta["avg_speed"] = float(pr.frames.speed.mean()) if len(pr.frames) else np.nan
    out = {}
    if len(s) < 2:
        meta["length"] = 0.0
        return meta, None
    f = F.compute(s, games=False, step=P.get("step_yd", 0.5), L=P.get("L", 1.0))
    f[RAND] = np.random.default_rng(int(tr["id"]) + 202).normal(size=len(f))
    # trajectory-level progress: pieces concatenated
    off, Ptraj = 0.0, np.empty(len(s))
    for pc, g in s.groupby("piece", sort=True):
        Ptraj[g.index.to_numpy() - s.index[0]] = g.p.to_numpy() + off
        off += g.p.iloc[-1]
    order = np.argsort(Ptraj, kind="stable")
    Pt = Ptraj[order]
    meta["length"] = float(Pt[-1])
    q = np.linspace(0.0, SPAN, NPTS)
    inside = q <= Pt[-1]

    def samp(v):
        v = np.asarray(v, float)[order]
        out_ = np.interp(q, Pt, v)
        # NaN propagation: a point is NaN if either neighbouring step is NaN
        i1 = np.clip(np.searchsorted(Pt, q), 0, len(Pt) - 1); i0 = np.clip(i1 - 1, 0, len(Pt) - 1)
        bad = ~np.isfinite(v[i0]) | ~np.isfinite(v[i1])
        out_[bad | ~inside] = np.nan
        return out_
    for c in cols:
        v = f[c].to_numpy(float)
        if F.is_circular(c):
            cs, sn = samp(np.cos(v)), samp(np.sin(v))
            out[c] = np.r_[cs, sn]
        else:
            out[c] = samp(v)
    out[RAND] = samp(f[RAND].to_numpy())
    return meta, out


def pair_dist(X, c):
    """As-is vs mirrored, smaller kept (only signed columns differ)."""
    is_c = c != RAND and c != LEN and F.is_circular(c)
    sg = c not in (RAND, LEN) and F.is_signed(c)
    mo = min(MIN_OVERLAP, X.shape[1] // (2 if is_c else 1))
    D = dist2(X, X, is_c, mo)
    return np.minimum(D, dist2(X, mirror(X, True, is_c), is_c, mo)) if sg else D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cfg = load_config(); P = prep_params(cfg); nf = cfg["splits"]["n_folds"]
    od = out_dir(cfg, "reports", "fs4b")
    drops = set(json.loads((out_dir(cfg, "reports", "fs123") / "summary.json").read_text())["fs1_dropped_columns"])
    cols = [c for c in F.columns(False) if c not in drops]
    allc = cols + [RAND, LEN]
    circ = {c: F.is_circular(c) for c in allc}

    reps = data.drill_reps(cfg)
    reps["drill"] = reps.drill_name.replace(MERGE)
    n_drill = reps.drill.value_counts()
    reps = reps[reps.drill.isin(n_drill[n_drill >= MIN_DRILL].index)]
    gd = reps.groupby(["pos_group", "drill"]).size()
    gd = gd[gd >= MIN_GROUP_DRILL]
    ng = gd.groupby(level=0).size()
    groups = sorted(ng[ng >= MIN_GROUP_DRILLS].index)
    task = gd[gd.index.get_level_values(0).isin(groups)]
    reps = reps.set_index(["pos_group", "drill"]).loc[task.index].reset_index()
    print(f"task: {len(reps)} development reps, groups {groups}, "
          f"{task.groupby(level=0).size().to_dict()} drills per group", flush=True)
    trs = data.drill_trajectories(reps, cfg)
    dm = reps.set_index("rep_id").drill
    for t in trs:
        t["_P"] = P; t["_cols"] = cols; t["drill"] = dm.loc[t["id"]]
    assert not any(t["split"] == "test" for t in trs)
    metas, vecs = [], []
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (m, v) in enumerate(pool.imap_unordered(process, trs, chunksize=8), 1):
            if v is not None:
                metas.append(m); vecs.append(v)
            if i % 500 == 0 or i == len(trs):
                print(f"  {i}/{len(trs)} reps featurised, {time.time() - t0:.0f}s", flush=True)
    M = pd.DataFrame(metas).reset_index(drop=True)
    X = {c: np.stack([v[c] for v in vecs]) for c in cols + [RAND]}
    X[LEN] = M.length.to_numpy(float)[:, None]

    cls = sorted(set(zip(M.pos_group, M.drill)))
    ci = {c: i for i, c in enumerate(cls)}
    lab = np.array([ci[(g, d)] for g, d in zip(M.pos_group, M.drill)])
    cls_group = np.array([g for g, _ in cls])
    players = np.sort(M.nfl_id.unique()); pidx = np.searchsorted(players, M.nfl_id.to_numpy())
    player = M.nfl_id.to_numpy(); grp = M.pos_group.to_numpy()
    # fold masks and tempo thirds (within drill x position group, fold training reps; equal slow / fast references)
    specs, left_out = [], []
    cell = np.array([f"{g} | {d}" for g, d in zip(M.pos_group, M.drill)], object)
    for f in range(nf):
        tr = (M.split != f"fold{f}").to_numpy()
        third, out = tempo_thirds(M.avg_speed.to_numpy(), cell, tr, min_cell=15)
        left_out += [{"fold": f, "cell": c, "training_reps": n} for c, n in out]
        third[~tr] = -1
        slow_r, fast_r = equal_refs(third, cell, tr, np.random.default_rng(500 + f))
        slow_q, fast_q = third == 0, third == 2
        specs.append({"all": (tr, tr), "slow_to_fast": (fast_q, slow_r), "fast_to_slow": (slow_q, fast_r),
                      "slow_to_slow": (slow_q, slow_r), "fast_to_fast": (fast_q, fast_r)})   # (query, reference)
    LO = pd.DataFrame(left_out)
    print(f"tempo test: {LO.cell.nunique() if len(LO) else 0} drill x group cells left out (< 15 training reps)",
          flush=True)
    print(f"kNN over {len(allc)} columns x {len(groups)} groups x {nf} folds x {len(MODES)} modes ...", flush=True)
    C = np.zeros((len(allc), nf, len(MODES), len(players), len(cls), 2), dtype=np.float32)
    t1 = time.time()
    for c_i, c in enumerate(allc):
        for g in groups:
            gi = np.flatnonzero(grp == g)
            D = pair_dist(X[c][gi], c)
            for f, sp in enumerate(specs):
                for m_i, m in enumerate(MODES):
                    q, r = sp[m]
                    pr_ = knn(D, lab[gi], player[gi], q[gi], r[gi], len(cls), k=K)
                    C[c_i, f, m_i] += counts(pr_, lab[gi], pidx[gi], q[gi], len(players), len(cls))
        if (c_i + 1) % 10 == 0 or c_i + 1 == len(allc):
            print(f"  {c_i + 1}/{len(allc)} columns, {time.time() - t1:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    rows, grows, boots = [], [], {}
    for f in range(nf):
        tr_players = np.isin(players, M.nfl_id[(M.split != f"fold{f}").to_numpy()].unique())
        pl = np.flatnonzero(tr_players)
        idx = rng.integers(0, len(pl), size=(N_BOOT, len(pl)))
        Wb = np.zeros((N_BOOT, len(players)))
        np.add.at(Wb, (np.repeat(np.arange(N_BOOT), len(pl)), pl[idx].ravel()), 1.0)
        for c_i, c in enumerate(allc):
            S = C[c_i, f].sum(1)                                        # (modes, cls, 2)
            ba, per = bal_acc(S, cls_group, groups)                     # (modes,), (modes, groups)
            Sb = np.matmul(Wb[None].astype(np.float32), C[c_i, f].reshape(len(MODES), len(players), -1)).reshape(
                len(MODES), N_BOOT, len(cls), 2)
            bb, _ = bal_acc(Sb, cls_group, groups)                      # (modes, B)
            acc, cross, same = ba[0], (ba[1] + ba[2]) / 2, (ba[3] + ba[4]) / 2
            sc_b = (bb[0] + (bb[1] + bb[2]) / 2) / 2
            boots[(f, c)] = sc_b
            rows.append({"fold": f, "col": c, "base": F.base_of(c) if c not in (RAND, LEN) else c,
                         "acc": acc, "cross": cross, "same": same, "tempo_loss": same - cross,
                         "score": (acc + cross) / 2, "se": sc_b.std(),
                         **{f"ba_{m}": ba[i] for i, m in enumerate(MODES)}})
            for gi_, g in enumerate(groups):
                grows.append({"fold": f, "col": c, "group": g, "acc": per[0, gi_],
                              "cross": (per[1, gi_] + per[2, gi_]) / 2})
    S = pd.DataFrame(rows); G = pd.DataFrame(grows)
    S.to_csv(od / "scores.csv", index=False); G.to_csv(od / "by_group.csv", index=False)

    # picks
    fs3 = out_dir(cfg, "reports", "fs123")
    mats = np.stack([pd.read_csv(fs3 / f"fs3_r2_drill_fold{f}.csv", index_col=0).to_numpy() for f in range(nf)])
    f3cols = list(pd.read_csv(fs3 / "fs3_r2_drill_fold0.csv", index_col=0).index)
    mutual = np.all((mats >= 0.9) & (np.transpose(mats, (0, 2, 1)) >= 0.9), 0)
    link = {(f3cols[i], f3cols[j]) for i, j in zip(*np.nonzero(mutual)) if i != j}
    bases = list(dict.fromkeys(F.base_of(c) for c in cols))
    prow = []
    for f in range(nf):
        sf = S[S.fold == f].set_index("col")
        chosen = {b: max([c for c in cols if F.base_of(c) == b], key=lambda c: sf.loc[c, "score"]) for b in bases}
        ch = list(chosen.values())
        parent = {c: c for c in ch}

        def find(c):
            while parent[c] != c:
                c = parent[c]
            return c
        for i, c1 in enumerate(ch):
            for c2 in ch[i + 1:]:
                if (c1, c2) in link:
                    parent[find(c1)] = find(c2)
        gr = {}
        for c in ch:
            gr.setdefault(find(c), []).append(c)
        for g in gr.values():
            best = max(g, key=lambda c: sf.loc[c, "score"])
            for c in g:
                diff_se = (boots[(f, best)] - boots[(f, c)]).std()
                prow.append({"fold": f, "base": F.base_of(c), "chosen_col": c, "score": sf.loc[c, "score"],
                             "group": " · ".join(F.base_of(x) for x in g) if len(g) > 1 else "",
                             "carried": c == best or sf.loc[best, "score"] - sf.loc[c, "score"] <= diff_se,
                             "above_rand": sf.loc[c, "score"] - sf.loc[RAND, "score"] >
                             (boots[(f, c)] - boots[(f, RAND)]).std(),
                             "above_len": sf.loc[c, "score"] - sf.loc[LEN, "score"] >
                             (boots[(f, c)] - boots[(f, LEN)]).std()})
    PK = pd.DataFrame(prow); PK.to_csv(od / "picks.csv", index=False)

    mean = S.groupby("col", sort=False)[["acc", "cross", "same", "tempo_loss", "score", "se", "ba_slow_to_fast",
                                        "ba_fast_to_slow", "ba_slow_to_slow", "ba_fast_to_fast"]].mean().reindex(allc)
    feat = mean.drop([RAND, LEN])
    best = feat.acc.idxmax(); base_best = max(mean.loc[RAND, "acc"], mean.loc[LEN, "acc"])
    usable = feat.acc.max() < 0.95 and feat.acc.max() - base_best >= 0.10
    chance = float(np.mean([1 / (cls_group == g).sum() for g in groups]))
    pk = PK.groupby("base", sort=False).agg(
        lengths=("chosen_col", lambda s: " ".join(x.split("_w")[1] if "_w" in x else "-" for x in s)),
        carried_folds=("carried", "sum"), above_rand_folds=("above_rand", "sum"),
        above_len_folds=("above_len", "sum"), group=("group", lambda s: max(s, key=len)))
    gt = G.groupby(["col", "group"]).acc.mean().unstack().reindex(allc)
    short = int((M.length < SPAN * (MIN_OVERLAP - 1) / (NPTS - 1)).sum())
    lo_t = (LO.groupby("cell").agg(folds=("fold", "size"), training_reps=("training_reps", "max"))
            .to_markdown() if len(LO) else "none")
    merges = "\n".join(f"- {a} → {b}" for a, b in MERGE.items())
    L = ["# Milestone 4: FS4b (name the drill from one full rep)", "",
         "Post hoc test (FS4 hit a ceiling); design logged before running (LOG.md). Development players only; each "
         "fold uses its training players; neighbours from other players of the same group.", "",
         "## Drill names merged", "", merges,
         "- not merged: SHORT_ZONE_BREAKS (2023-24) vs its three 2025 parts (a part is not the same unit; each < 30 "
         "reps); END_ZONE_FADE vs RED_ZONE_FADE (co-occur in the same years)", "",
         "## Task", "",
         f"{len(M)} reps; groups scored: {', '.join(groups)} (LB has no drill with >= {MIN_GROUP_DRILL} reps). "
         f"Chance (mean over groups) = {chance:.3f}. Reps shorter than "
         f"{SPAN * (MIN_OVERLAP - 1) / (NPTS - 1):.2f} yd of progress have fewer than {MIN_OVERLAP} sampled points, "
         f"so no neighbour is comparable and they always count as wrong: {short} of {len(M)} reps. This is why RAND "
         f"can score below chance.", "",
         "Tempo test: drill x position group cells left out (< 15 training reps; listed with the folds where left "
         "out and their largest training count):", "", lo_t, "",
         task.rename("dev reps").to_frame().to_markdown(), "",
         f"## Gate: **{'USABLE' if usable else 'NOT USABLE'}**", "",
         f"Best single column: {best}, accuracy {feat.acc.max():.3f} (must be < 0.95); best baseline "
         f"{base_best:.3f} (RAND {mean.loc[RAND, 'acc']:.3f}, LEN {mean.loc[LEN, 'acc']:.3f}); margin "
         f"{feat.acc.max() - base_best:.3f} (must be >= 0.10).", "",
         "## Scores (mean over folds)", "",
         "acc = all reps; cross = mean of slow->fast and fast->slow; same = mean of slow->slow and fast->fast; "
         "tempo_loss = same - cross; score = (acc + cross) / 2 (selection).", "",
         mean.round(3).to_markdown(), "",
         "## Accuracy by position group (mean over folds)", "", gt.round(3).to_markdown(), "",
         "## Picks (replace FS4's): highest-mean length; within FS3 groups best + within one paired SE", "",
         "lengths = per fold 0..4; counts = folds.", "", pk.to_markdown()]
    (od / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    (od / "summary.json").write_text(json.dumps({"usable": bool(usable), "best": best,
                                                 "best_acc": float(feat.acc.max()), "best_baseline": float(base_best)},
                                                indent=1))


if __name__ == "__main__":
    main()
