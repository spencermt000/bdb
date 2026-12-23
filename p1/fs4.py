"""Milestone 4, FS4: what does each candidate separate alone? (spec §5.4; design logged in LOG.md before running)

    .venv/bin/python -m p1.fs4 [--workers N]

Answer key from drill layout and clock order only. Shuttle (complete, span >= 6 yd): pivot <= 0.5 yd from a far
point along the main axis; brake 0.5-2.0 yd before it; drive 0.5-2.0 yd after it and 0.5-2.0 yd from the start.
40: drive 0.5-2.0 yd from the start; top speed 30-38 yd. Bend (3-cone) left out: the layout rule found it in 57% of
complete reps (< 90%). A step meeting two labels is unlabeled.
Window = 2 yd of progress (5 points) centred on each labelled run; compared as a 5-point curve, mirrored to positive
net turn. kNN (k = 5) from other players within each fold's training players. Balanced accuracy (pivot, brake, drive,
top): all, slow->fast, fast->slow (median rep duration within drill); report-only split within drill x position group.
Selection score = mean of the three. Length per candidate and fold = shortest within one paired SE of the best;
within FS3 duplicate groups carry the best plus any within one paired SE. Random N(0,1) feature as the floor (report).
Route drills: route-name accuracy at the layout break, report only.
-> out/reports/fs4/ (report.md, scores.csv, per_phase.csv, choices.csv, routes.csv)
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import data, features as F
from .common import load_config, out_dir
from .preprocess import prep, prep_params

CLASSES = ["pivot", "brake", "drive", "top"]
K = 5
HALF = 2                     # window = centre +- 2 steps = 2 yd of progress at 0.5-yd steps
N_BOOT = 1000
PIVOT, OUTER = 0.5, 2.0
TOP = (30.0, 38.0)
MIN_ROUTE_REPS = 20
RAND = "RAND"


def axis_proj(x, y, sx, sy):
    X = np.c_[x - x.mean(), y - y.mean()]
    ax = np.linalg.svd(X, full_matrices=False)[2][0]
    return X @ ax, np.c_[sx - x.mean(), sy - y.mean()] @ ax


def label_steps(tr, s):
    x, y = tr["x"], tr["y"]
    u, us = axis_proj(x, y, s.x.to_numpy(), s.y.to_numpy())
    t = s.t.to_numpy(); n = len(s)
    hits = [[] for _ in range(n)]
    d0 = np.abs(us - us[0])
    if tr["drill_type"] == "SHORT_SHUTTLE":
        i1, i2 = sorted([int(np.argmin(u)), int(np.argmax(u))])
        if u.max() - u.min() < tr["_span_min"]:
            return None
        far = [(u[i1], i1 * 0.1), (u[i2], i2 * 0.1)]
        for uf, tf in far:
            d = np.abs(us - uf)
            for j in range(n):
                if d[j] <= PIVOT:
                    hits[j].append("pivot")
                elif d[j] <= OUTER:
                    hits[j].append("brake" if t[j] < tf else "drive")
        for j in range(n):
            if PIVOT < d0[j] <= OUTER and t[j] < far[0][1]:
                hits[j].append("drive")
    else:                                                       # FORTY_YARD_DASH
        for j in range(n):
            if PIVOT < d0[j] <= OUTER:
                hits[j].append("drive")
            if TOP[0] <= d0[j] <= TOP[1]:
                hits[j].append("top")
    return np.array([h[0] if len(h) == 1 else ("" if len(h) else "") for h in hits], dtype=object)


def route_name(name):
    return name.replace("_ROUTE", "").replace("_LEFT", "").replace("_RIGHT", "")


def windows_for(tr, f, s, centres, labels, cols):
    psi = s.psi.to_numpy(); pc = s.piece.to_numpy()
    sign = np.array([-1.0 if F.is_signed(c) else 1.0 for c in cols])
    V = f[cols].to_numpy(float)
    out, skipped = [], 0
    for c, lab in zip(centres, labels):
        a, b = c - HALF, c + HALF
        if a < 0 or b >= len(s) or pc[a] != pc[b]:
            skipped += 1; continue
        w = V[a:b + 1].T.copy()                                  # (cols, 5)
        if psi[b] - psi[a] < 0:
            w = np.where(sign[:, None] < 0, -w, w)
        out.append((lab, w))
    return out, skipped


def process(tr):
    P = tr["_P"]; cols = tr["_cols"]
    pr = prep(tr["x"], tr["y"], start="move", p=P)
    s = pr.steps
    meta = {k: tr[k] for k in ("id", "nfl_id", "pos_group", "split", "drill_type", "drill_name")}
    meta["duration"] = len(pr.frames) * 0.1
    if len(s) < 2 * HALF + 1:
        return meta, [], 0, "short"
    f = F.compute(s, games=False, step=P.get("step_yd", 0.5), L=P.get("L", 1.0))
    f[RAND] = np.random.default_rng(int(tr["id"]) + 101).normal(size=len(f))
    if tr["_route"]:
        sx, sy = s.x.to_numpy(), s.y.to_numpy()
        cx, cy = sx[-1] - sx[0], sy[-1] - sy[0]; cl = np.hypot(cx, cy)
        dist = np.abs((sx - sx[0]) * cy - (sy - sy[0]) * cx) / max(cl, 1e-6)
        w, sk = windows_for(tr, f, s, [int(np.argmax(dist))], [route_name(tr["drill_name"])], cols)
        return meta, w, sk, "route"
    lab = label_steps(tr, s)
    if lab is None:
        return meta, [], 0, "incomplete"
    centres, labels = [], []
    j = 0
    pc = s.piece.to_numpy()
    while j < len(lab):
        if lab[j]:
            k = j
            while k + 1 < len(lab) and lab[k + 1] == lab[j] and pc[k + 1] == pc[j]:
                k += 1
            centres.append((j + k) // 2); labels.append(lab[j]); j = k + 1
        else:
            j += 1
    w, sk = windows_for(tr, f, s, centres, labels, cols)
    return meta, w, sk, "phase"


# ---------------------------------------------------------------- kNN
def dist_matrix(X, circ):
    """X (n, 5) -> (n, n) Euclidean over the 5 points; NaN rows -> inf."""
    d = X[:, None, :] - X[None, :, :]
    if circ:
        d = F.wrap(d)
    D = np.sqrt((d ** 2).sum(-1))
    bad = ~np.isfinite(X).all(1)
    D[bad, :] = np.inf; D[:, bad] = np.inf
    return D


def knn_predict(D, y, player, query, ref):
    """Predictions for query rows using ref rows from other players. '' if no finite neighbour."""
    pred = np.full(len(y), "", dtype=object)
    qi = np.flatnonzero(query); ri = np.flatnonzero(ref)
    if not len(ri):
        return pred
    sub = D[np.ix_(qi, ri)].copy()
    sub[player[qi][:, None] == player[ri][None, :]] = np.inf
    k = min(K, len(ri))
    nn = np.argpartition(sub, k - 1, axis=1)[:, :k]
    for row, q in enumerate(qi):
        cand = nn[row][np.argsort(sub[row, nn[row]])]
        cand = cand[np.isfinite(sub[row, cand])]
        if not len(cand) or not np.isfinite(D[q, q]):
            continue
        labs = y[ri[cand]]
        vals, cnt = np.unique(labs, return_counts=True)
        top = vals[cnt == cnt.max()]
        pred[q] = top[0] if len(top) == 1 else next(l for l in labs if l in top)
    return pred


def counts(pred, y, player, mask, players, classes):
    """(players, classes, 2): correct, total."""
    C = np.zeros((len(players), len(classes), 2))
    pi = {p: i for i, p in enumerate(players)}; ci = {c: i for i, c in enumerate(classes)}
    for p, t, ok in zip(player[mask], y[mask], (pred == y)[mask]):
        if t in ci:
            C[pi[p], ci[t], 0] += ok; C[pi[p], ci[t], 1] += 1
    return C


def bal_acc(C):
    """C (..., players, classes, 2) -> balanced accuracy (...), per-class recall (..., classes)."""
    s = C.sum(-3)
    with np.errstate(invalid="ignore"):
        rec = s[..., 0] / s[..., 1]
    return np.nanmean(rec, -1), rec


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cfg = load_config(); P = prep_params(cfg); nf = cfg["splits"]["n_folds"]
    od = out_dir(cfg, "reports", "fs4")
    drops = set(json.loads((out_dir(cfg, "reports", "fs123") / "summary.json").read_text())["fs1_dropped_columns"])
    cols = [c for c in F.columns(False) if c not in drops] + [RAND]
    bases = list(dict.fromkeys(F.base_of(c) for c in cols))
    circ = np.array([F.is_circular(c) for c in cols])

    print("loading development drill reps ...", flush=True)
    reps = data.drill_reps(cfg)
    is_route = reps.drill_name.str.contains("ROUTE") | reps.drill_name.str.startswith("SPEED_OUT")
    use = reps[reps.drill_type.isin(["SHORT_SHUTTLE", "FORTY_YARD_DASH"]) | is_route]
    trs = data.drill_trajectories(use, cfg)
    assert not any(t["split"] == "test" for t in trs)
    rset = set(use.rep_id[is_route.loc[use.index]])
    for t in trs:
        t["_P"] = P; t["_cols"] = cols; t["_route"] = t["id"] in rset
        t["_span_min"] = cfg["preprocess"]["complete_shuttle_span"]
    print(f"{len(trs)} reps ({len(rset)} route drills); {len(cols)} columns incl. {RAND}", flush=True)
    rows, W, skipped, kinds = [], [], 0, {}
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (meta, ws, sk, kind) in enumerate(pool.imap_unordered(process, trs, chunksize=8), 1):
            skipped += sk; kinds[kind] = kinds.get(kind, 0) + 1
            for lab, w in ws:
                rows.append(meta | {"label": lab, "route": kind == "route"}); W.append(w)
            if i % 500 == 0 or i == len(trs):
                print(f"  {i}/{len(trs)} reps, {time.time() - t0:.0f}s", flush=True)
    M = pd.DataFrame(rows); W = np.stack(W)               # (n, cols, 5)
    print(f"windows: {M[~M.route].label.value_counts().to_dict()}; route windows {M.route.sum()}; "
          f"skipped {skipped}; reps by kind {kinds}", flush=True)

    # FS3 drill consensus groups over columns
    mats = np.stack([pd.read_csv(out_dir(cfg, "reports", "fs123") / f"fs3_r2_drill_fold{f}.csv", index_col=0)
                     .to_numpy() for f in range(nf)])
    f3cols = list(pd.read_csv(out_dir(cfg, "reports", "fs123") / "fs3_r2_drill_fold0.csv", index_col=0).index)
    mutual = np.all((mats >= 0.9) & (np.transpose(mats, (0, 2, 1)) >= 0.9), 0)
    link = {(f3cols[i], f3cols[j]) for i, j in zip(*np.nonzero(mutual)) if i != j}

    ph = M[~M.route].reset_index(drop=True); Wp = W[~M.route.to_numpy()]
    y = ph.label.to_numpy(object); player = ph.nfl_id.to_numpy()
    score_rows, phase_rows, choice_rows = [], [], []
    rng = np.random.default_rng(0)
    print("FS4 kNN (distances once per column, then folds and modes) ...", flush=True)
    specs = []
    dur = ph.duration.to_numpy()
    for f in range(nf):
        tr = (ph.split != f"fold{f}").to_numpy()
        players = np.sort(ph.nfl_id[tr].unique())
        med = ph[tr].drop_duplicates("id").groupby("drill_type").duration.median()
        slow = dur > ph.drill_type.map(med).to_numpy()
        medg = ph[tr].drop_duplicates("id").groupby(["drill_type", "pos_group"]).duration.median()
        slowg = dur > np.array([medg.get((d, g), np.nan) for d, g in zip(ph.drill_type, ph.pos_group)])
        modes = {"all": (tr, tr), "slow_to_fast": (tr & ~slow, tr & slow), "fast_to_slow": (tr & slow, tr & ~slow),
                 "slow_to_fast_bygroup": (tr & ~slowg, tr & slowg),
                 "fast_to_slow_bygroup": (tr & slowg, tr & ~slowg)}
        specs.append((tr, players, modes))
    Cs = [np.zeros((len(cols), 5, len(sp[1]), len(CLASSES), 2)) for sp in specs]
    t1 = time.time()
    for c in range(len(cols)):
        D = dist_matrix(Wp[:, c, :], circ[c])
        for f, (tr, players, modes) in enumerate(specs):
            for m, (q, r) in enumerate(modes.values()):
                Cs[f][c, m] = counts(knn_predict(D, y, player, q, r), y, player, q, players, CLASSES)
        if (c + 1) % 10 == 0 or c + 1 == len(cols):
            print(f"  {c + 1}/{len(cols)} columns, {time.time() - t1:.0f}s", flush=True)
    for f, (tr, players, modes) in enumerate(specs):
        C = Cs[f]
        idx = rng.integers(0, len(players), size=(N_BOOT, len(players)))
        ba, rec = bal_acc(C)                                     # (cols, modes), (cols, modes, classes)
        bscore = np.zeros((len(cols), N_BOOT))
        for c in range(len(cols)):
            bb, _ = bal_acc(C[c][:, idx])                        # (modes, B)
            bscore[c] = bb[:3].mean(0)
        score = ba[:, :3].mean(1)
        for c, col in enumerate(cols):
            score_rows.append({"fold": f, "col": col, "base": F.base_of(col), "score": score[c],
                               "se": bscore[c].std(), **{f"ba_{m}": ba[c, i] for i, m in enumerate(modes)}})
            for i, m in enumerate(modes):
                for k, cl in enumerate(CLASSES):
                    phase_rows.append({"fold": f, "col": col, "mode": m, "phase": cl, "recall": rec[c, i, k]})
        # length choice: shortest within one paired SE of the best length
        ci = {col: i for i, col in enumerate(cols)}
        chosen = {}
        for b in bases:
            cc = [col for col in cols if F.base_of(col) == b]
            best = max(cc, key=lambda col: score[ci[col]])
            ok = [col for col in cc if score[ci[best]] - score[ci[col]] <=
                  (bscore[ci[best]] - bscore[ci[col]]).std()]
            chosen[b] = ok[0] if len(cc) > 1 else best         # cols are ordered shortest first
        # duplicate groups among chosen columns, carry best + within one paired SE
        ch = [chosen[b] for b in bases if b != RAND]
        parent = {c: c for c in ch}

        def find(c):
            while parent[c] != c:
                c = parent[c]
            return c
        for i1, c1 in enumerate(ch):
            for c2 in ch[i1 + 1:]:
                if (c1, c2) in link:
                    parent[find(c1)] = find(c2)
        grp = {}
        for c in ch:
            grp.setdefault(find(c), []).append(c)
        fl = ci[RAND]
        for g in grp.values():
            best = max(g, key=lambda col: score[ci[col]])
            for col in g:
                diff_se = (bscore[ci[best]] - bscore[ci[col]]).std()
                carry = col == best or score[ci[best]] - score[ci[col]] <= diff_se
                above = score[ci[col]] - score[fl] > (bscore[ci[col]] - bscore[fl]).std()
                choice_rows.append({"fold": f, "base": F.base_of(col), "chosen_col": col, "score": score[ci[col]],
                                    "group": " · ".join(F.base_of(x) for x in g) if len(g) > 1 else "",
                                    "group_best": F.base_of(best), "carried": carry, "above_floor": above})
        print(f"  fold {f}: {tr.sum()} training windows, {len(players)} players", flush=True)
    S = pd.DataFrame(score_rows); PH = pd.DataFrame(phase_rows); CH = pd.DataFrame(choice_rows)
    S.to_csv(od / "scores.csv", index=False); PH.to_csv(od / "per_phase.csv", index=False)
    CH.to_csv(od / "choices.csv", index=False)

    # routes (report only)
    rt = M[M.route].reset_index(drop=True); Wr = W[M.route.to_numpy()]
    keep_r = rt.label.value_counts(); keep_r = keep_r[keep_r >= MIN_ROUTE_REPS].index
    rt = rt[rt.label.isin(keep_r)]; Wr = Wr[rt.index.to_numpy()]; rt = rt.reset_index(drop=True)
    rcl = sorted(keep_r)
    rrows = []
    yr = rt.label.to_numpy(object); pr_ = rt.nfl_id.to_numpy()
    for c, col in enumerate(cols):
        D = dist_matrix(Wr[:, c, :], circ[c])
        for f in range(nf):
            trm = (rt.split != f"fold{f}").to_numpy(); pl = np.sort(rt.nfl_id[trm].unique())
            b, r = bal_acc(counts(knn_predict(D, yr, pr_, trm, trm), yr, pr_, trm, pl, rcl))
            rrows.append({"fold": f, "col": col, "ba": b, **{f"recall_{k}": v for k, v in zip(rcl, r)}})
    R = pd.DataFrame(rrows); R.to_csv(od / "routes.csv", index=False)

    # report
    mean = S.groupby("col", sort=False)[["score", "se", "ba_all", "ba_slow_to_fast", "ba_fast_to_slow",
                                         "ba_slow_to_fast_bygroup", "ba_fast_to_slow_bygroup"]].mean()
    mean = mean.reindex(cols)
    php = PH[PH["mode"] == "all"].pivot_table(index="col", columns="phase", values="recall", aggfunc="mean")
    php = php.reindex(cols)[CLASSES]
    phs = PH[PH["mode"].isin(["slow_to_fast", "fast_to_slow"])].pivot_table(
        index="col", columns="phase", values="recall", aggfunc="mean").reindex(cols)[CLASSES]
    cs = CH.groupby("base", sort=False).agg(
        chosen=("chosen_col", lambda s: ", ".join(f"{v}" for v in s.value_counts().index)),
        lengths=("chosen_col", lambda s: " ".join(x.split("_w")[1] if "_w" in x else "-" for x in s)),
        carried_folds=("carried", "sum"), above_floor_folds=("above_floor", "sum"),
        group=("group", lambda s: max(s, key=len)))
    rmean = R.groupby("col", sort=False).ba.mean().reindex(cols)
    nwin = ph[ph.split != "fold0"].label.value_counts().reindex(CLASSES)
    L = ["# Milestone 4: FS4 (each candidate alone)", "",
         f"Development players only; each fold uses its training players; neighbours from other players (k = {K}). "
         f"Windows: {ph.label.value_counts().reindex(CLASSES).to_dict()} (all folds); skipped {skipped}. "
         f"Bend left out (layout rule found it in 57% of complete 3-cone reps). Chance = 0.25. Design: LOG.md.", "",
         f"Random floor ({RAND}) score: {mean.loc[RAND, 'score']:.3f}.", "",
         "## Balanced accuracy, mean over folds (score = mean of all / slow->fast / fast->slow)", "",
         "bygroup columns: slow / fast split within drill x position group (report only).", "",
         mean.round(3).to_markdown(), "",
         "## Recall per phase, all reps (mean over folds)", "", php.round(3).to_markdown(), "",
         "## Recall per phase, slow<->fast (mean of both directions and folds)", "", phs.round(3).to_markdown(), "",
         "## Window length and carry-forward per candidate (over 5 folds)", "",
         "lengths = chosen length per fold (fold 0..4). carried / above floor = number of folds.", "",
         cs.to_markdown(), "",
         "## Route drills (report only): route-name balanced accuracy at the layout break, mean over folds", "",
         f"Routes with >= {MIN_ROUTE_REPS} development reps: {', '.join(rcl)} (chance {1 / len(rcl):.3f}).", "",
         rmean.round(3).to_frame("route_ba").to_markdown()]
    (od / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
