"""v3.0 features, step 1: the noisy features and the main numbers worked out again with separate code (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.feat3_trust_check     -> out/reports/v3/features/step1/checks.csv

Windows: 60 per version, from the saved noisy x and y, with the plain code of feat3_setup_check. The grid is made here again. Numbers: from the saved tables, with pandas."""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .common import load_config, out_dir, raw
from .feat3_setup_check import again
from .splits import load_splits

EACH, KEY = 60, ["data", "id"]
EXACT = 1e-4


def window(a):
    x, y, before, first, lb = a; o, edge = again(((x, y, before), first, lb), float); return o, edge


def main():
    cfg = load_config(); d = out_dir(cfg, "reports", "v3", "features"); od = d / "step1"; X = pd.read_parquet(d / "setup/windows.parquet", filters=[("shift", "==", 0)]); X = X[~X.is_still & ~X.is_LB]; N = pd.read_parquet(od / "noisy_back.parquet"); names = [c for c in N.columns if c not in (*KEY, "first_frame", "version")]; C = []
    note = lambda c, bad, of, more="": (C.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more))
    # the noisy windows
    lb = pd.read_csv(raw(cfg, "combine_results.csv")).set_index("nfl_id").combine_weight; Z = pd.read_parquet(d.parent.parent / "phase1_check/setup/noisy.parquet"); who = X.set_index([*KEY, "first_frame"]).player
    for v in ("0.5x", "1x", "grid"):
        q = N[(N.version == v) & ((N.data == "games") | (v != "grid"))].sample(EACH, random_state=5); J = []
        for r in q.itertuples():
            z = Z[(Z.data == r.data) & (Z.id == r.id)]; k = z.k.to_numpy()
            if v == "grid": o = np.random.default_rng([20261231, r.id]).uniform(0, 1 / 30, 2); x, y = np.rint((z.x.to_numpy() + o[0]) * 30) / 30, np.rint((z.y.to_numpy() + o[1]) * 30) / 30
            else: s = {"0.5x": "05", "1x": "1"}[v]; x, y = z[f"x_{s}"].to_numpy(), z[f"y_{s}"].to_numpy()
            J.append((x, y, int((k < 0).sum()), r.first_frame, lb[who[r.data, r.id, r.first_frame]]))
        with Pool(6) as pool: R = pool.map(window, J)
        bad = tie = 0; worst = set()
        for j, (o, edge) in zip(q.index, R):
            for c in names:
                k = c.split()[0]; a, b = N.at[j, c] if N.index.is_unique else None, o[k]; same = pd.isna(a) if b is None else (not pd.isna(a) and abs(a - b) <= EXACT * max(abs(b), 1))
                if not same: bad += k not in edge; tie += k in edge; worst |= {c} if k not in edge else set()
        note(f"{v}: {EACH} windows made again, all 47 features", bad, EACH * len(names), f"{tie} tied" + (f" {worst}" if worst else ""))
    # the numbers
    X = X.reset_index(drop=True); own = X.groupby(["data", "position"]).id.transform("size"); w = 1 / own; w = w / w.groupby(X.data).transform("sum") / 2; F = pd.read_csv(od / "features.csv").query("kind == 'back to back'").set_index("feature"); O = pd.read_csv(od / "noise.csv").query("kind == 'back to back'").set_index(["feature", "version", "group"])
    def rank(v, u): t = u.groupby(v).sum().sort_index(); return v.map(t.cumsum() - t / 2)
    V = {v: N[N.version == v].reset_index(drop=True) for v in ("0.5x", "1x", "grid")}; note("noisy windows in another order than the clean ones", sum((V[v][[*KEY, "first_frame"]] != X[[*KEY, "first_frame"]]).any(axis=1).sum() for v in V), 3 * len(X)); b1, b2, b3, off = 0, 0, 0, []; n = 0
    for c in names:
        a = X[c].astype(float); ok = a.notna(); m = np.average(a[ok], weights=w[ok]); sd = np.sqrt(np.average((a[ok] - m) ** 2, weights=w[ok])); r = lambda s: (s.astype(float) / sd * 1e5).round(); b1 += abs(100 * w[~ok].sum() - F.blank[c]) > .001; t = w[ok].groupby(r(a[ok])).sum(); b2 += abs(100 * t.max() / t.sum() - F.most_common[c]) > .01
        for v, g, q in (("0.5x", "both", None), ("1x", "under 2", X["1 average speed"] < 2), ("grid", "games", X.data == "games")):
            z = V[v][c]; q = ok & z.notna() & (True if q is None else q); u = w[q]; M = np.cov(rank(r(a[q]), u), rank(r(z[q]), u), aweights=u); x = M[0, 1] / np.sqrt(M[0, 0] * M[1, 1]) if M[0, 0] * M[1, 1] > 0 else np.nan; e = O.order[c, v, g]; n += 1; df = 0 if np.isnan(x) and np.isnan(e) else abs(x - e); off.append(df); b3 += not df < 1e-4
    note("share blank", b1, len(names)); note("share with the most common value", b2, len(names)); note("order kept: 0.5x both, 1x under 2 yd/s, grid games", b3, n, f"largest difference {np.nanmax(off):.1e}")
    sp = load_splits(cfg).set_index("nfl_id").split; note("test players", (sp.reindex(X.player.unique()).fillna("test") == "test").sum(), X.player.nunique()); mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; note("marked plays", N[N.data == "games"].id.isin(mark).sum(), len(mark)); pd.DataFrame(C).to_csv(od / "checks.csv", index=False); assert not any(c["wrong"] for c in C), "something differs"


if __name__ == "__main__":
    main()
