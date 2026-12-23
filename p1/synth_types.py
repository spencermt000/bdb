"""Made-up descriptor data with known answers for the splitting method (design_types.md §5 + R1/R4).

    .venv/bin/python -m p1.synth_types --workers 3 [--time]

Scenarios (types are unnamed random centres; nothing predefined):
  null:  none_gauss, none_skew, mirror_only, styles_1, styles_2     (must find no types; R4 stop rules)
  other: clear4, overlap_{1,2,3,4}, rare_{0.5,1,2,5}
-> out/reports/synth_types/ (report.md, per_dataset.csv, per_tree.csv, progress.log)
"""
import argparse
import json
import os
import time

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binom  # noqa: E402
from sklearn.cluster import HDBSCAN  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from . import dip as DIP, typesplit as TS  # noqa: E402
from .common import load_config, out_dir  # noqa: E402

DIM, NSIGNED = 20, 8
PLAYERS, SEG_PER_PLAYER, SEG_PER_PLAY = 200, 100, 7
GROUP_SIZES = [45, 37, 14, 2, 46, 17, 39]          # players per group, shaped like the development data
TAU, PLAY_SD = 0.3, 0.2
NULL = ["none_gauss", "none_skew", "mirror_only", "styles_1", "styles_2"]
OTHER = ["clear4", "overlap_1", "overlap_2", "overlap_3", "overlap_4", "rare_0.5", "rare_1", "rare_2", "rare_5"]
N_DATA = {**{s: 20 for s in NULL}, **{s: 5 for s in OTHER}}
N_HALVINGS = 10


def sgn_mask():
    s = np.zeros(DIM, bool); s[:NSIGNED] = True
    return s


def make(scen, seed):
    """-> Z (n x DIM), true type, player, group, segment flip."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(DIM, DIM)))
    ev = np.linspace(0.3, 1.7, DIM)
    Sh = Q @ np.diag(np.sqrt(ev)) @ Q.T                     # Sigma^(1/2), mean variance 1
    groups = np.repeat(np.arange(len(GROUP_SIZES)), GROUP_SIZES)[:PLAYERS]
    nseg = rng.poisson(SEG_PER_PLAYER, PLAYERS).clip(10)
    player = np.repeat(np.arange(PLAYERS), nseg); group = groups[player]; n = len(player)
    play = np.concatenate([np.arange(k) // SEG_PER_PLAY for k in nseg]) + player * 10000
    tau = {"styles_1": 1.0, "styles_2": 2.0}.get(scen, TAU)
    pl_off = rng.normal(size=(PLAYERS, DIM)) @ Sh.T * tau
    up, pinv = np.unique(play, return_inverse=True)
    play_off = rng.normal(size=(len(up), DIM)) @ Sh.T * PLAY_SD
    if scen == "none_skew":
        E = (rng.gamma(2.0, 1.0, size=(n, DIM)) - 2.0) / np.sqrt(2.0)
    else:
        E = rng.normal(size=(n, DIM))
    X = E @ Sh.T
    typ = np.zeros(n, int)

    def centres(k, sep):
        dirs, _ = np.linalg.qr(rng.normal(size=(DIM, k)))
        return (sep / np.sqrt(2)) * (dirs.T @ Sh.T)       # pairwise Mahalanobis distance = sep

    if scen == "clear4":
        C = centres(4, 6.0); typ = rng.integers(0, 4, n)
    elif scen.startswith("overlap_"):
        sep = float(scen.split("_")[1])
        v = rng.normal(size=DIM); v /= np.sqrt(v @ np.linalg.solve(Sh @ Sh.T, v))
        C = np.stack([-v * sep / 2, v * sep / 2]); typ = rng.integers(0, 2, n)
    elif scen.startswith("rare_"):
        share = float(scen.split("_")[1]) / 100
        C = centres(4, 6.0)
        typ = np.where(rng.random(n) < share, 3, rng.integers(0, 3, n))
    elif scen == "mirror_only":
        v = np.zeros(DIM); v[:NSIGNED] = rng.normal(size=NSIGNED)
        v /= np.sqrt(v @ np.linalg.solve(Sh @ Sh.T, v))
        C = (3.0 * v)[None]                                 # the type and its mirror image are 6 SD apart
    else:
        C = np.zeros((1, DIM))
    X = X + C[typ] + pl_off[player] + play_off[pinv]
    flip = rng.random(n) < 0.5
    X[np.ix_(flip, sgn_mask())] *= -1
    return X, typ, player, group


def job(arg):
    scen, d = arg
    seed = 10_000 + 97 * d + (NULL + OTHER).index(scen) * 1_000_003
    Z, typ, player, group = make(scen, seed)
    w = TS.group_weights(group)
    table = DIP.null_table()
    t0 = time.time()
    trees, membs = TS.run_trees(Z, sgn_mask(), w, player, group, N_HALVINGS, seed, table)
    splits = [TS.splits_of(t, m) for t, m in zip(trees, membs)]
    lab, kept = TS.consensus(splits, len(Z))
    per_tree = [{"scen": scen, "data": d, "tree": i, "m": t.m, "kept": sum(n["kept"] for n in t.nodes),
                 "possible": sum(n["possible"] for n in t.nodes),
                 "any_pass": any(n["passed"] for n in t.nodes),
                 "min_p": min([n["p"] for n in t.nodes if n["tested"]], default=np.nan),
                 "root_n_eff": next((n["n_eff"] for n in t.nodes if n["path"] == "r" and n["tested"]), np.nan),
                 "root_p": next((n["p"] for n in t.nodes if n["path"] == "r" and n["tested"]), np.nan)}
                for i, t in enumerate(trees)]
    poss = [{"tree": i, "path": n["path"], "p": n["p"], "sides": n["sides"]}
            for i, t in enumerate(trees) for n in t.nodes if n["possible"]]
    hu = TS.holdup(splits)
    # density cross-check: HDBSCAN on mirrored min distance over a 3k subsample
    rng = np.random.default_rng(seed + 5); sub = rng.choice(len(Z), min(3000, len(Z)), replace=False)
    Zs = Z[sub]; Zm = Zs.copy(); Zm[:, sgn_mask()] *= -1
    sq = (Zs ** 2).sum(1)
    Da = sq[:, None] + sq[None] - 2 * Zs @ Zs.T; Dm = sq[:, None] + sq[None] - 2 * Zs @ Zm.T
    Dd = np.sqrt(np.clip(np.minimum(Da, Dm), 0, None)); np.fill_diagonal(Dd, 0)
    hl = HDBSCAN(min_cluster_size=max(5, int(0.01 * len(sub))), min_samples=10, metric="precomputed").fit_predict(Dd)
    ok = hl >= 0
    row = {"scen": scen, "data": d, "n": len(Z), "trees": len(trees),
           "tree_any_pass_rate": float(np.mean([r["any_pass"] for r in per_tree])),
           "tree_kept_rate": float(np.mean([r["kept"] > 0 for r in per_tree])),
           "mean_tree_leaves": float(np.mean([r["kept"] + 1 for r in per_tree])),
           "consensus_leaves": int(lab.max() + 1), "consensus_ari": float(adjusted_rand_score(typ, lab)),
           "true_types": int(typ.max() + 1), "possible_types": len(poss),
           "mean_holdup": float(np.mean([h["holdup"] for h in hu])) if hu else np.nan,
           "hdb_clusters": int(hl.max() + 1), "hdb_noise": float(1 - ok.mean()),
           "hdb_ari_nonnoise": float(adjusted_rand_score(typ[sub][ok], hl[ok])) if ok.sum() > 1 else np.nan,
           "hdb_vs_consensus_ari": float(adjusted_rand_score(lab[sub][ok], hl[ok])) if ok.sum() > 1 else np.nan,
           "secs": time.time() - t0}
    if scen.startswith("rare_"):
        r = typ == 3; best = np.bincount(lab[r], minlength=lab.max() + 1).argmax()
        L = lab == best
        row["rare_found"] = bool((L & r).sum() >= 0.5 * r.sum() and (L & r).sum() >= 0.5 * L.sum())
        row["rare_possible"] = len(poss) > 0
    return row, per_tree, poss, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    cfg = load_config(); od = out_dir(cfg, "reports", "synth_types")
    logf = open(od / "progress.log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    DIP.null_table()
    if a.time:
        for scen in ("none_gauss", "clear4"):
            t0 = time.time(); row = job((scen, 0))[0]
            log(f"time {scen}: {time.time() - t0:.0f}s, {row}")
        return
    scens = a.only or (NULL + OTHER)
    jobs = [(s, d) for s in scens for d in range(N_DATA[s])]
    rows, trees, poss, t0 = [], [], [], time.time()
    with Pool(a.workers) as pool:
        for i, (row, pt, ps, kept) in enumerate(pool.imap_unordered(job, jobs)):
            rows.append(row); trees += pt; poss += [{"scen": row["scen"], "data": row["data"], **p} for p in ps]
            log(f"[{i + 1}/{len(jobs)}] {row['scen']} #{row['data']}: tree pass rate {row['tree_any_pass_rate']:.2f}, "
                f"consensus leaves {row['consensus_leaves']} (true {row['true_types']}), ARI "
                f"{row['consensus_ari']:.2f}, possible {row['possible_types']}, HDBSCAN {row['hdb_clusters']} "
                f"({row['secs']:.0f}s; {time.time() - t0:.0f}s total)")
            pd.DataFrame(rows).to_csv(od / "per_dataset.csv", index=False)
            pd.DataFrame(trees).to_csv(od / "per_tree.csv", index=False)
            (od / "possible.json").write_text(json.dumps(poss, default=str, indent=0))
    write_report(od, pd.DataFrame(rows), log)


def stop_check(R):
    out = {}
    for s in NULL:
        g = R[R.scen == s]
        if g.empty:
            continue
        m, se = g.tree_any_pass_rate.mean(), g.tree_any_pass_rate.std(ddof=1) / np.sqrt(len(g))
        k = int((g.consensus_leaves > 1).sum())
        rate_fail = (m - 1.645 * se > 0.05) or (m > 0.10)
        cons_fail = binom.sf(k - 1, len(g), 0.05) < 0.05 if k > 0 else False
        out[s] = {"datasets": len(g), "tree_pass_rate": round(m, 4), "se": round(se, 4),
                  "datasets_with_types": k, "rate_fail": bool(rate_fail), "consensus_fail": bool(cons_fail),
                  "STOP": bool(rate_fail or cons_fail)}
    return out


def write_report(od, R, log):
    sc = stop_check(R)
    stop = any(v["STOP"] for v in sc.values())
    agg = R.groupby("scen", sort=False).agg(
        datasets=("data", "size"), n=("n", "mean"), true_types=("true_types", "first"),
        tree_pass_rate=("tree_any_pass_rate", "mean"), consensus_leaves=("consensus_leaves", "mean"),
        consensus_leaves_max=("consensus_leaves", "max"), consensus_ari=("consensus_ari", "mean"),
        possible=("possible_types", "mean"), holdup=("mean_holdup", "mean"), hdb_clusters=("hdb_clusters", "mean"),
        hdb_noise=("hdb_noise", "mean"), hdb_ari=("hdb_ari_nonnoise", "mean"),
        hdb_vs_cons=("hdb_vs_consensus_ari", "mean"), secs=("secs", "mean"))
    L = ["# Made-up data: types by splitting", "",
         f"{DIM} dims ({NSIGNED} signed), {PLAYERS} players in {len(GROUP_SIZES)} groups, ~{SEG_PER_PLAYER} segments "
         f"per player, plays of {SEG_PER_PLAY}; player offsets SD {TAU} (styles: 1.0 / 2.0), play offsets SD "
         f"{PLAY_SD}; every segment mirrored at random. Separations in within-type Mahalanobis SD. "
         f"{N_HALVINGS} halvings x 2 = 20 trees per dataset.", "",
         f"## Stop rules (R4): **{'STOP' if stop else 'pass'}**", "", pd.DataFrame(sc).T.to_markdown(), "",
         "## All scenarios", "", agg.round(3).to_markdown(), ""]
    (od / "report.md").write_text("\n".join(L) + "\n")
    log("\n".join(L))


if __name__ == "__main__":
    main()
