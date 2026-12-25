"""v3.0 features, step 4: a sample worked out again with separate code (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.feat3_useful_check     -> out/reports/v3/features/step4/checks.csv

The windows come from step 0's separate code on the raw csv files, the scaling, the gaps and the scores from plain numpy and pandas, one play at a time."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import check1_setup as K, feat3_setup as S3, feat3_useful as U, feat3_useful_run as R
from .check1_setup_check import tracks
from .common import load_config, out_dir
from .feat3_setup_check import again
from .phase2_check import smooth_all
from .splits import load_splits

LISTS = {"speed list": "1 7 9 17 36", "angle list": "20 24 34 36 53", "both lists": "1 7 9 17 36 20 24 34 53", "speed list with 41a in place of 9": "1 7 41a 17 36", "speed list without 36": "1 7 9 17", "angle list without 24": "20 34 36 53", "both lists without 17": "1 7 9 36 20 24 34 53", "53 alone": "53", "speed, all after step 2": "1 7 9 17 36 10 15 41a", "angle list with 38 added back": "20 24 34 36 53 38", "speed list, 7 from the whole play": "1 7w 9 17 36"}
LOGGED, WITH_SIGN = {"15", "20", "34", "36"}, {"9", "10", "17", "24", "41a"}
D = {}


def window(a):
    """One window from the raw track: whole = smoothed on the whole play, 7 up to the end that counts; cut = nothing after that end is known."""
    (x, y, before), i, use, cut = a; o, edge = again(((x[:before + use + 1], y[:before + use + 1], before) if cut else (x, y, before), i, 200.)); v = [np.hypot(q[2], q[3]) for q in smooth_all(*(np.asarray(z, np.float32).astype(float) for z in (x, y)))[before:]]; held = lambda s: max(min(s[j:j + 3]) for j in range(len(s) - 2)); o["7w"] = 100 * o["1"] / held(v); o["7"] = o["7"] if cut else 100 * o["1"] / held(v[:use + 1]); return o, edge


def scale(v, w, k, floor):
    """A feature as it goes in, from every saved moving window: centre, spread and the two ends."""
    f = (lambda u: np.log(u.clip(0) + floor)) if k in LOGGED else (lambda u: np.where(u < 0, -1, 1) * np.log((np.abs(u) + floor) / floor)) if k in WITH_SIGN else (lambda u: u); q = v.notna(); u, w = pd.Series(f(v[q].to_numpy(float))), w[q].reset_index(drop=True); s = u.sort_values(); c = w[s.index].cumsum() / w.sum(); lo, hi = s[c >= .001].iloc[0], s[c >= .999].iloc[0]; u = u.clip(lo, hi); m = np.average(u, weights=w); return lambda z: (np.clip(f(z), lo, hi) - m) / np.sqrt(np.average((u - m) ** 2, weights=w))


def one(a):
    """How often a same-label partner is closer than a different-label partner from a third player, for one play: every pair of players counts the same."""
    test, row, me = a; Z, W, col, one_still = D["Z"], D["W"][test == "position"], D["col"], D["still"]; I = D["rows"][test]; lab = Z.position if test == "position" else Z.label; use = Z.use; k = [col[c] for c in LISTS[row].split()]; A = W[me]; G = []
    for j in I:
        if Z.player[j] == Z.player[me] or min(use[j], use[me]) < .8 * max(use[j], use[me]) - 1e-9: continue
        B = W[j]; g = []
        for p, q in zip(A, B):
            if p[0] or q[0]: g.append(0. if p[0] and q[0] else one_still[row]); continue
            d = (p[1][k] - q[1][k]) ** 2; d = d[~np.isnan(d)]
            if len(d): g.append(np.sqrt(d.mean()))
        G.append((Z.player[j], lab[j] == lab[me], np.round(np.mean(g), 6) if g else np.nan))
    G = pd.DataFrame(G, columns=["player", "same", "gap"]); G.gap = G.gap.astype("float32"); s, d = {p: v.gap.to_numpy() for p, v in G[G.same].groupby("player")}, {p: v.gap.to_numpy() for p, v in G[~G.same].groupby("player")}; r = [((x[:, None] < y).mean() + (x[:, None] == y).mean() / 2) for p, x in s.items() for q, y in d.items() if p != q]; return a, float(np.mean(r)), bool(G.gap.isna().any())


def start(d): D.update(d)


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "v3", "features", "step4"); C = []; note = lambda c, bad, of, more="": (C.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more, flush=True))
    Z, T, _ = R.choose(False); w = np.load(od / "work.npz"); res = pd.read_csv(od / "results.csv"); rng = np.random.default_rng(11); Y = K.load("noisy"); Y = Y if isinstance(Y, pd.DataFrame) else Y[0]; g = Y.groupby(["data", "id"], sort=False).indices; J = [(*(Y[c].to_numpy()[g[d, i]] for c in "kxy"), u, d == "games") for d, i, u in zip(Z.data, Z.id, Z.use)]
    with Pool(9) as pool: out = pool.map(R.w_play, J, chunksize=60)
    # windows
    pick = [(m, c) for t, c in (("routes", False), ("position", True), ("WR", False), ("OL", False), ("DB", False)) for m in rng.choice(T[t], 40, replace=False)]; raw_ = tracks(cfg, pd.DataFrame({"data": [Z.data[m] for m, _ in pick], "id": [Z.id[m] for m, _ in pick]}).drop_duplicates()); jobs, mine = [], []
    for m, c in pick:
        V = out[m]["cut" if c else "whole"]; mv = [i for i in range(0, len(V[1]), 4) if (V[0][i:i + 5, 2] >= .5).any()]
        if mv: i = int(rng.choice(mv)); jobs.append((raw_[Z.data[m], Z.id[m]][:3], i, int(Z.use[m]), c)); mine.append(V[1][i])
    with Pool(9) as pool: new = pool.map(window, jobs)
    bad = [(j, k, a[q], o.get(k)) for j, (a, (o, e)) in enumerate(zip(mine, new)) for q, k in enumerate(U.USED) if k not in e and not ((np.isnan(a[q]) and o[k] is None) or (o[k] is not None and abs(a[q] - o[k]) <= 1e-3 * max(1, abs(o[k]))))]; print(bad[:5]); note(f"windows from the raw csv files, {len(jobs)} windows x {len(U.USED)} numbers", len(bad), len(jobs) * len(U.USED), "7 up to the throw and from the whole play are both in it")
    # scaling
    X = S3.load("back"); sj = json.loads((od / "scaling.json").read_text()); f = {}; off = []
    for k, s in zip(sj["features"], sj["scale"]): n = "7" if k == "7w" else k; f[k] = scale(X[S3.COL[n]], X.weight, n, s["floor"]); z = np.quantile(X[S3.COL[n]].dropna(), np.linspace(0, 1, 50)); a, b = f[k](z), U.scaled(z, s); off += list(np.abs((a - a[25]) - (b - b[25])))
    note("scaled values, 50 per feature", (np.array(off) > 1e-4).sum(), len(off), f"largest difference {max(off):.1e}")
    # gaps and scores
    col = {k: j for j, k in enumerate(U.USED)}; W = {c: [[((o[v][0][i:i + 5, 2] < .5).all(), S) for i, S in zip(range(0, u - 3, 4), np.stack([f[k](o[v][1][::4, j]) for j, k in enumerate(U.USED)], 1))] for o, u in zip(out, Z.use) for v in ("cut" if c and "cut" in o else "whole",)] for c in (False, True)}; d = {"Z": Z, "W": W, "col": col, "still": sj["gap with one still window"], "rows": T}; A = []
    for t, n in (("routes", 3), ("position", 3), ("WR", 2), ("TE", 2), ("OL", 2), ("EDGE", 2)):
        for r in LISTS:
            if t not in ("routes", "position") and "7w" in LISTS[r]: continue
            v = w[f"{t}|{r}"]; ok = np.flatnonzero(np.isfinite(v)); A += [((t, r, int(T[t][i])), v[i]) for i in rng.choice(ok, n, replace=False)]
    with Pool(9, start, (d,)) as pool: B = pool.map(one, [a for a, _ in A], chunksize=1)
    e = np.array([abs(b[1] - v) for b, (_, v) in zip(B, A) if not b[2]]); note(f"how often the same label is closer, {len(e)} plays and rows", (e > 2e-3).sum(), len(e), f"largest difference {100 * e.max():.2f} points")
    # averages
    bad = n = 0
    for k in w.files:
        t, r = k.split("|")
        if t == "rows": continue
        v = pd.Series(w[k]); I = T[t]; p = v.groupby(Z.player.to_numpy()[I]).mean(); m = p.groupby(Z.position.to_numpy()[[I[np.flatnonzero(Z.player.to_numpy()[I] == q)[0]] for q in p.index]]).mean().mean() if t == "position" else p.mean(); bad += abs(100 * m - res[(res.check == "main") & (res.test == t) & (res.row == r) & (res.what == "closer")].value.iloc[0]) > 1e-3; n += 1
    note("averages over players (and positions)", bad, n); same = pd.read_csv(od / "same_as_before.csv"); note("rows from before that don't come out again", (same.difference > .01).sum(), len(same), f"value and both ends of the range, largest difference {same.difference.max():.1e}"); s = res[(res.check == "labels shuffled") & (res.what == "closer") & res.test.isin(["routes", "drills", "position"])]; note("shuffled labels more than 2 points from 50%", (abs(s.value - 50) > 2).sum(), len(s), f"{s.value.min():.1f} to {s.value.max():.1f}%")
    sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; allr = np.unique(np.concatenate(list(T.values()))); note("test players", (sp.reindex(Z.player[allr].unique()).fillna("test") == "test").sum(), Z.player[allr].nunique()); note("plays to mark", (Z.id[allr][Z.data[allr] == "games"].isin(mark)).sum(), len(allr)); note("LB", (Z.position[allr] == "LB").sum(), len(allr)); pd.DataFrame(C).to_csv(od / "checks.csv", index=False); assert not any(c["wrong"] for c in C), "something differs"


if __name__ == "__main__":
    main()
