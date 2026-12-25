"""v3.0 features, step 2: the numbers worked out again with separate code (LOG.md, 2026-12-24): plain pandas, from step 0's saved windows.

    .venv/bin/python -m p1.feat3_related_check     -> out/reports/v3/features/step2/checks.csv"""
from itertools import combinations
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .splits import load_splits

STOP = {"16", "18", "25", "26", "32", "42", "43", "66"}


def rank(v, w):
    t = w.groupby(v).sum().sort_index(); return v.map((t.cumsum() - t / 2) / w.sum())


def cov_r(p, q, w): M = np.cov(p, q, aweights=w); return M[0, 1] / np.sqrt(M[0, 0] * M[1, 1])


def explained(p, q, w, fold):
    """20 groups of p, averages from the other four folds, scored on the fifth, one fold at a time."""
    g = (p * 20).astype(int).clip(upper=19); miss = tot = 0.
    for f in range(5):
        a, b = fold != f, fold == f; s = (q * w)[a].groupby(g[a]).sum() / w[a].groupby(g[a]).sum(); m = np.average(q[a], weights=w[a]); miss += (w[b] * (q[b] - g[b].map(s).fillna(m)) ** 2).sum(); tot += (w[b] * (q[b] - m) ** 2).sum()
    return 1 - miss / tot


def pair(a):
    X, key = a; X = X.dropna(); u, v, w, f = X.iloc[:, 0], X.iloc[:, 1], X.w, X.fold; r = lambda s: (s / s.std() * 1e5).round(); p, q = rank(r(u), w), rank(r(v), w); return key, len(X), cov_r(p, q, w), cov_r(rank(r(u.abs()), w), rank(r(v.abs()), w), w), explained(p, q, w, f), explained(q, p, w, f)


def main():
    cfg = load_config(); d = out_dir(cfg, "reports", "v3", "features"); od = d / "step2"; X = pd.read_parquet(d / "setup/windows.parquet", filters=[("shift", "==", 0)]); X = X[~X.is_still & ~X.is_LB].reset_index(drop=True); w = 1 / X.groupby(["data", "position"]).id.transform("size"); X["w"] = w / w.groupby(X.data).transform("sum") / 2; P = pd.read_csv(od / "pairs.csv").query("kind == 'back to back'"); C = []
    note = lambda c, bad, of, more="": (C.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more))
    names = list(pd.read_csv(d / "setup/features.csv").feature); keep = [n for n in names if n.split()[0] not in STOP]; every = {frozenset(q) for q in combinations(keep, 2)}; note("pairs missing, there twice, or with a feature that stopped", sum(len(every ^ {frozenset(q) for q in zip(g.a, g.b)}) + len(g) - len(every) for _, g in P.groupby("group")), 3 * len(every))
    q = pd.concat([P[P.group == g].sample(n, random_state=4) for g, n in (("both", 40), ("games", 20), ("combine", 20))] + [P[(P.group == "both") & (P.close.between(.88, .92))]]); J = [(X.loc[(X.data == r.group) if r.group != "both" else X.index, [r.a, r.b, "w", "fold"]].astype(float), i) for i, r in q.iterrows()]
    with Pool(6) as pool: R = pool.map(pair, J, chunksize=2)
    off = np.array([[abs(n - q.loc[k].windows), abs(o - q.loc[k].order), abs(s - q.loc[k].sizes), abs(ab - q.loc[k].a_tells_b), abs(ba - q.loc[k].b_tells_a)] for (k, n, o, s, ab, ba), k in zip(R, [r[0] for r in R])] if q.index.is_unique else [[np.nan] * 5])
    for j, c in enumerate(("windows with both values", "rank correlation", "rank correlation of the sizes", "how much A tells about B", "how much B tells about A")): note(f"{c}, {len(q)} pairs", (~(off[:, j] < 2e-4)).sum(), len(off), f"largest difference {np.nanmax(off[:, j]):.1e}")
    F = pd.read_csv(od / "families.csv"); A = pd.read_csv(od / "pairs.csv").query("group == 'both'"); weak = twice = more = n = 0
    for (k, l), g in F.groupby(["kind", "line"]):
        c = {frozenset(z): v for *z, v in A.loc[A.kind == k, ["a", "b", "close"]].itertuples(index=False)}; T = [list(x.feature) for _, x in g.groupby("family")]; twice += g.feature.duplicated().sum() + g.feature.str.startswith("58").sum(); own = T + [[x] for x in keep if x not in set(g.feature) and not x.startswith("58")]
        for t in T: z = [c[frozenset(y)] for y in combinations(t, 2)]; weak += sum(v < l for v in z); n += len(z)
        more += sum(all(c[frozenset((x, y))] >= l for x in s for y in t) for s, t in combinations(own, 2))
    note("pairs in a family under its line", weak, n); note("features in two families, or 58 in one", twice, len(F)); note("families that could still be joined", more, len(F))
    sp = load_splits(cfg).set_index("nfl_id").split; note("test players", (sp.reindex(X.player.unique()).fillna("test") == "test").sum(), X.player.nunique()); pd.DataFrame(C).to_csv(od / "checks.csv", index=False); assert not any(c["wrong"] for c in C), "something differs"


if __name__ == "__main__":
    main()
