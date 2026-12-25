"""v3.0 features, step 3: a sample of the numbers worked out again with separate code (LOG.md, 2026-12-24): plain pandas, from step 0's saved windows, with other learning windows and one fold at a time.

    .venv/bin/python -m p1.feat3_adds_check     -> out/reports/v3/features/step3/checks.csv"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from .common import load_config, out_dir
from .splits import load_splits

SPEED, ANGLE = "1 7 9 10 15 17 36 41a".split(), "20 24 34 36 38 53".split()
OUT = {"16", "18", "25", "26", "32", "42", "43", "66", "58"}
NEAR = {"trees": .015, "line": .01}                         # other learning windows, so not exactly the same
W = {}


def rank(v, w):
    t = w.groupby(v).sum().sort_index(); return v.map((t.cumsum() - t / 2) / w.sum())


def start(X): W["X"] = X


def again(a):
    """One feature from others with the saved folds. -> share explained in all, games, combine."""
    key, target, inputs, model = a; X = W["X"]; v = X[target].abs() if target.startswith("19 ") else X[target]; ok = v.notna(); X, v = X[ok], v[ok]; y = rank((v / v.std() * 1e5).round(), X.w); I = W["X"][inputs].copy()
    for c in inputs: I[c] = I[c].abs() if c.startswith("19 ") else I[c]
    if model == "line": I = I.apply(lambda c: rank((c / c.std() * 1e5).round(), W["X"].w.where(c.notna(), 0))); I = pd.concat([I.fillna(.5), I.isna().astype(float).add_prefix("blank ")], axis=1)
    I = I[ok]; p = pd.Series(0., X.index)       # ranked once, on every window that has a value, as in the main code
    for f in range(5):
        L = X[X.fold != f].sample(frac=1, random_state=100 + f).groupby(["data", "position"]).head(2667).index; m = LinearRegression() if model == "line" else HistGradientBoostingRegressor(max_iter=200, learning_rate=.1, max_leaf_nodes=31, min_samples_leaf=50, early_stopping=False, random_state=f); b = X.fold == f; p[b] = m.fit(I.loc[L].to_numpy(), y[L]).predict(I[b].to_numpy())
    out = []
    for g in ("both", "games", "combine"): q = slice(None) if g == "both" else X.data == g; w = X.w[q]; out.append(1 - (w * (y[q] - p[q]) ** 2).sum() / (w * (y[q] - np.average(y[q], weights=w)) ** 2).sum())
    return key, model, out


def main():
    cfg = load_config(); d = out_dir(cfg, "reports", "v3", "features"); od = d / "step3"; X = pd.read_parquet(d / "setup/windows.parquet", filters=[("shift", "==", 0)]); X = X[~X.is_still & ~X.is_LB].reset_index(drop=True); w = 1 / X.groupby(["data", "position"]).id.transform("size"); X["w"] = w / w.groupby(X.data).transform("sum") / 2; C = []
    note = lambda c, bad, of, more="": (C.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more))
    A, O, B = (pd.read_csv(od / f"{f}.csv") for f in ("adds", "order", "rebuilt")); names = list(pd.read_csv(d / "setup/features.csv").feature); num = lambda c: c.split()[0]; col = {num(n): n for n in names}; lay = {"speed": [col[k] for k in SPEED], "angle": [col[k] for k in ANGLE]}; both = [n for n in names if n in lay["speed"] + lay["angle"]]; rebuilt = [n for n in names if num(n) not in OUT]
    # the lists
    bad = 0
    for (k, l), g in A.groupby(["kind", "layer"]): bad += set(g.feature) != set(lay[l]) or len(g) != len(lay[l]) * 6
    note("layers in the main table that aren't the user's lists", bad, 4)
    bad = n = 0
    for (k, l, s), g in O.groupby(["kind", "layer", "order_of_seed"]):
        now = set(lay[l])
        for _, z in g.groupby("step"):
            n += 1; e = z.loc[z[f"seed_{s}"].idxmax()]; bad += set(z.feature) != now or (z.goes.sum() != (len(z) > 3)) or (len(z) > 3 and not e.goes); now -= set(z.feature[z.goes])
        bad += len(now) != 3
    note("steps in the order where the wrong feature goes, or the list is wrong", bad, n)
    bad = 0; groups = B.groupby(["list", "order_of_seed", "features_in", "side"])
    for (l, o, k, _), g in groups: want = set(both) if l == "both" else set(O[(O.kind == "back") & (O.layer == l) & (O.order_of_seed == o) & (O.features_in == k)].feature); bad += set(g.feature) != set(rebuilt) or set(g.feature[g.in_list]) != want or not (g.loc[g.in_list, ["seed_1", "seed_2"]] == 1).all(axis=None)
    note("lists in the rebuilding table with a wrong feature, or a kept one under 100%", bad, len(groups))
    z = A[A.side == "both"].merge(O[O.step == 0].drop_duplicates(["kind", "layer", "feature"]), on=["kind", "layer", "feature"]); note("main table and first step of the order differ", (abs(z.replaceable - np.where(z.seed == 1, z.seed_1, z.seed_2)) > 1e-9).sum(), len(z)); note("numbers outside their own range", (~A.replaceable.between(A.low, A.high)).sum(), len(A))
    # models again
    F = A[(A.kind == "back") & (A.seed == 1)]; J = [(("adds", l, c), c, [x for x in lay[l] if x != c], m) for l in lay for c in lay[l] for m in ("trees", "line")]
    b = B[(B.side == "both") & ~B.in_list]; q = pd.concat([b[b.list == "both"].sample(10, random_state=3), b[b.list != "both"].sample(12, random_state=3)]); J += [(("rebuilt", r.list, r.order_of_seed, r.features_in, r.feature), r.feature, list(B[(B.list == r.list) & (B.order_of_seed == r.order_of_seed) & (B.features_in == r.features_in) & (B.side == "both") & B.in_list].feature), "trees") for r in q.itertuples()]
    with Pool(9, start, (X,)) as pool: R = pool.map(again, J, chunksize=1)
    off = {"trees": [], "line": [], "rebuilt": []}
    for k, m, v in R:
        for g, x in zip(("both", "games", "combine"), v): off["rebuilt" if k[0] == "rebuilt" else m].append(abs(x - (F[(F.layer == k[1]) & (F.feature == k[2]) & (F.side == g)]["replaceable" if m == "trees" else "line"].iloc[0] if k[0] == "adds" else B[(B.list == k[1]) & (B.order_of_seed == k[2]) & (B.features_in == k[3]) & (B.feature == k[4]) & (B.side == g)].seed_1.iloc[0])))
    for k, t in (("trees", "main table, boosted trees"), ("line", "main table, straight line"), ("rebuilt", "rebuilding, 22 random ones")): lim = NEAR.get(k, NEAR["trees"]); note(f"{t}: more than {100 * lim:g} points apart with other learning windows", (~(np.array(off[k]) < lim)).sum(), len(off[k]), f"largest difference {100 * max(off[k]):.2f} points")
    sp = load_splits(cfg).set_index("nfl_id").split; note("test players", (sp.reindex(X.player.unique()).fillna("test") == "test").sum(), X.player.nunique()); pd.DataFrame(C).to_csv(od / "checks.csv", index=False); assert not any(c["wrong"] for c in C), "something differs"


if __name__ == "__main__":
    main()
