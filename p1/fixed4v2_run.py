"""Layer 4, round 2: six sets of types from fewer features, and the checks (LOG.md, 2026-12-23). Round 1's files are only read.

    .venv/bin/python -m p1.fixed4v2_run                 -> out/reports/layers/fixed4_v2/
    .venv/bin/python -m p1.fixed4v2_run sample IN OUT   round 1's small sample in the folder IN
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, fixed4 as F, fixed4_run as R, fixed4v2 as V, speedcombine_grid as SG, speedshared as H
from .common import load_config, out_dir
from .together_run import tracking

NEW = [(v, l) for v in "CD" for l in F.LIMITS]
LIKE = [(f"A like {v}", l) for v, l in NEW]                 # version A, stopped at the number of types of the new set
OLD = [("A", l) for l in F.LIMITS]
SHOWN, DRAWS, PAIRS = 12, 20, 200000


def where():
    a = sys.argv
    if "sample" in a:
        i = a.index("sample"); d = Path(a[i + 2]); d.mkdir(parents=True, exist_ok=True); return Path(a[i + 1]), d
    r = load_config()["paths"]["out"] / "reports/layers"; return r / "fixed4", out_dir(load_config(), "reports", "layers", "fixed4_v2")


def _init(q):
    global D
    D = q


def w_make(a):
    """version, what (as in round 1), wants -> the types at every stop."""
    v, what, wants = a; k = what[0]
    if k == "shift": Z, g, side = D[f"Z{what[1]}"], D[f"g{what[1]}"], D[f"side{what[1]}"]; seed = 0
    else:
        m = np.isin(D["player"], D["half"][what[1]]) == what[2] if k == "half" else np.ones(len(D["Z"]), bool); Z, g, side = D["Z"][m], D["g"][m], D["side"][m]; seed = {"all": 0, "seed": 100, "half": 1 + (what[1] if k == "half" else 0)}[k]
    return v, what, V.make(F.stretched(Z, V.weights(v)), H.weights(g, side), seed, wants)


def make_types(P, z, sc, plays, say):
    q = P.used.to_numpy(); side = (P.data == "combine").to_numpy(int); g = P.position.to_numpy(str); pl = P.player.to_numpy(); G = {"Z": F.scaled(P[list(F.NAMES)].to_numpy()[q], sc), "g": g[q], "side": side[q], "player": pl[q], "half": H.halves(pd.DataFrame({"g": g, "side": side, "nfl": pl}))}; z["order"] = np.where(plays.pieces > 0, np.cumsum(plays.pieces > 0) - 1, -1); rows = {s: R.moved_rows(P, z, s) for s in R.SHIFTS}
    for s in R.SHIFTS: i = rows[s]; ok = (z[f"slow{s}"] <= 1) & (g[i] != "LB"); G[f"Z{s}"], G[f"g{s}"], G[f"side{s}"] = F.scaled(z[f"shift{s}"][ok], sc), g[i][ok], side[i][ok]
    what = [("all",), ("seed",), *(("shift", s) for s in R.SHIFTS), *(("half", r, h) for r in range(len(G["half"])) for h in (True, False))]; M = {}
    with Pool(R.WORKERS, initializer=_init, initargs=(G,)) as pool:
        for v, w, o in pool.imap_unordered(w_make, [(v, w, {l: (l, None) for l in F.LIMITS}) for w in what for v in "CD"], chunksize=1): M[v, w] = o
        say("C and D: " + ", ".join(f"{v} {l:g}: {len(M[v, ('all',)][l])}" for v, l in NEW))
        for _, w, o in pool.imap_unordered(w_make, [("A", w, {(v, l): (l, len(M[v, w][l])) for v, l in NEW}) for w in what], chunksize=1):
            for v in "CD": M[f"A like {v}", w] = {l: o[v, l] for l in F.LIMITS}
    say("A at the same numbers"); return M, G["half"], rows


def w_set(a):
    """Round 1's files and checks for one set, plus the averages of the features it doesn't use."""
    od, v, l = a
    with np.errstate(invalid="ignore", divide="ignore"): o = R.one_set(a)           # features with weight 0 come out blank here and are filled below
    S = R._S; P, sc = S["P"], S["sc"]; d = od / "types" / R.tag(v, l); q = P.used.to_numpy(); lab = pd.read_parquet(d / "piece_types.parquet").type.to_numpy(float, na_value=0).astype(int)[q] - 1; f = V.weights(v); C = S["M"][v, ("all",)][l]; A = V.averages(F.scaled(P[list(F.NAMES)].to_numpy()[q], sc), lab, P.weight.to_numpy()[q], len(C)); A[:, f > 0] = C[:, f > 0] / np.sqrt(f[f > 0]); np.savez(d / "averages.npz", scaled=A, features=np.array(F.NAMES), in_the_gap=f > 0); return o


# ---------------------------------------------------------------- years
def w_grid(t):
    return F.features(F.cut(F.frames(t["k"], *SG.on_grid(t["x"], t["y"], [20261226, int(t["id"])]))))


def on_grid_2025(P, say):
    """Features of the 2025 reps after rounding their positions to the 1/30 yd grid, in the order of P."""
    cfg = load_config(); i = np.flatnonzero((P.draft_year == 2025).fillna(False)); r = data.drill_reps(cfg); r = r[r.rep_id.isin(P.id.to_numpy()[i])].assign(drill=""); tr = tracking(cfg, data.game_units(cfg).iloc[:0], r)
    with Pool(R.WORKERS) as pool: out = dict(zip([t["id"] for t in tr], pool.map(w_grid, tr, chunksize=50)))
    ids = P.id.to_numpy()[i]; first = np.r_[True, ids[1:] != ids[:-1]]; G = P[list(F.NAMES)].to_numpy().copy(); G[i] = np.concatenate([out[k] for k in ids[first]]); say(f"{len(tr):,} reps of 2025 on the grid"); return G


def years(od, P, sc, sets, say):
    """sets: {name: (averages stretched, feature weights, columns in the gap)}"""
    c = P.used.to_numpy() & (P.data == "combine").to_numpy(); U = P[c]; late = (U.draft_year == 2025).to_numpy(bool); C = V.cells(U.drill, U.position, late); pl, k = np.unique(U.player, return_inverse=True); yr = np.zeros(len(pl), bool); yr[k] = late; Z, Zg = F.scaled(U[list(F.NAMES)].to_numpy(), sc), F.scaled(on_grid_2025(P, say)[c], sc); rng = np.random.default_rng(0); S = [V.cells(U.drill, U.position, m[k]) for m in (rng.permutation(yr) for _ in range(DRAWS))]; T_, W_ = [], []
    for name, (A, f, cols) in sets.items():
        n = len(A); ty = lambda q: F.nearest(F.stretched(q, f), A)[0]; x = ty(Z); now = V.apart(x, C, n); fake = [V.apart(x, s, n) for s in S]; xg = ty(Zg); every = V.apart(ty(V.matched(Z, C, cols)), C, n); T_.append({"set": name, "types": n, "drills and positions": len(C), "2023-24 against 2025, %": now, "years shuffled": np.mean(fake), "years shuffled, highest": max(fake), "2025 on the grid": V.apart(xg, C, n), "all features matched": every})
        for j in cols: W_.append({"set": name, "feature": F.NAMES[j], "difference now": now, "this feature matched": V.apart(ty(V.matched(Z, C, [j])), C, n), "all but this matched": V.apart(ty(V.matched(Z, C, [i for i in cols if i != j])), C, n), "all matched": every})
    ck = R.sub(od, "checks"); pd.DataFrame(T_).to_csv(ck / "years.csv", index=False); pd.DataFrame(W_).to_csv(ck / "years_by_feature.csv", index=False); m = lambda Q, i: np.median(Q[i], 0); pd.DataFrame({"feature": F.NAMES, "2023-24 minus 2025, SD": np.mean([m(Z, e) - m(Z, o) for e, o in C], 0) if C else np.nan, "2023-24 minus 2025 on the grid, SD": np.mean([m(Z, e) - m(Zg, o) for e, o in C], 0) if C else np.nan}).to_csv(ck / "years_features.csv", index=False)


# ---------------------------------------------------------------- what is lost, and neighbors
def lost(od, P, z, sc, sets):
    q = P.used.to_numpy() & ~P.draft_year.isin([2023, 2024]).fillna(False).to_numpy(bool); Z = F.scaled(P[list(F.NAMES)].to_numpy()[q], sc); w = P.weight.to_numpy()[q]; pl = P.player.to_numpy()[q]; ck = R.sub(od, "checks"); rows, each, pr = [], [], []; N = F.scaled(z["noise0.5"][q], sc); line = F.quantile(V.rms(Z[:, V.SUDDEN], N[:, V.SUDDEN]), w, .95); rng = np.random.default_rng(1); a, b = rng.integers(len(Z), size=(2, PAIRS)); o = pl[a] != pl[b]; a, b = a[o], b[o]; d = V.rms(Z[a][:, V.SUDDEN], Z[b][:, V.SUDDEN]); pr.append({"set": "all pieces", "pairs": len(d), "middle difference": np.median(d), "noise line": line, "over the noise line, %": 100 * np.mean(d > line)})
    for name, (A, f, cols) in sets.items():
        x = F.nearest(F.stretched(Z, f), A)[0]; s, e = V.inside(Z, x, w, len(A)); rows.append({"set": name, "types": len(A), **dict(zip(F.NAMES, s))}); each.append(pd.DataFrame(e, columns=F.NAMES).assign(set=name, type=np.arange(1, len(A) + 1))); a, b = V.random_pairs(x, pl, PAIRS, rng); d = V.rms(Z[a][:, V.SUDDEN], Z[b][:, V.SUDDEN]); pr.append({"set": name, "pairs": len(d), "middle difference": np.median(d), "noise line": line, "over the noise line, %": 100 * np.mean(d > line)})
    pd.DataFrame(rows).to_csv(ck / "spread_inside.csv", index=False); pd.concat(each).to_csv(ck / "spread_inside_each_type.csv", index=False); pd.DataFrame(pr).to_csv(ck / "suddenness_pairs.csv", index=False)
    # ---- the pairs to draw, C at 0.75
    A, f, _ = sets["C 0.75"]; x = F.nearest(F.stretched(Z, f), A)[0]; at = np.flatnonzero(q); out = []
    for t in range(min(SHOWN, len(A))):
        i = np.flatnonzero(x == t); S_ = Z[i][:, V.SUDDEN]
        if len(i) < 20: continue
        a, b = V.most_apart(S_, pl[i]); u, v = rng.integers(len(i), size=(2, 6000)); o = pl[i][u] != pl[i][v]; u, v = u[o], v[o]; d = V.rms(S_[u], S_[v]); lo, hi = np.quantile(d, (.9, .95)); k = np.flatnonzero((d >= lo) & (d <= hi))[0]
        for kind, a, b in (("most different", a, b), ("90 to 95th percentile", u[k], v[k])): a, b = sorted((a, b), key=lambda j: S_[j].sum()); out.append({"kind": kind, "type": t + 1, "calm": at[i[a]], "sudden": at[i[b]], "difference": V.rms(S_[a], S_[b])})
    pd.DataFrame(out).to_csv(ck / "suddenness_drawn.csv", index=False)


def neighbors(od, P, sc, sets):
    """The 5 closest pairs of types at 0.75: how much farther apart are pieces across the pair than inside a type?"""
    q = P.used.to_numpy(); Z = F.scaled(P[list(F.NAMES)].to_numpy()[q], sc); rng = np.random.default_rng(2); rows = []
    for name in ("A 0.75", "C 0.75", "D 0.75"):
        A, f, cols = sets[name]; X = F.stretched(Z, f); x = F.nearest(X, A)[0]; G = F.between(A)
        for i, j in V.closest_pairs(G):
            a, b = (np.flatnonzero(x == t) for t in (i, j)); g = lambda u, v: np.median(np.sqrt(((X[rng.choice(u, 4000)] - X[rng.choice(v, 4000)]) ** 2).sum(1))); d = np.nan_to_num(np.abs((A[i] - A[j])[f > 0] / np.sqrt(f[f > 0]))); o = np.argsort(-d)[:2]; names = [F.NAMES[c] for c in np.flatnonzero(f > 0)]
            rows.append({"set": name, "type a": i + 1, "type b": j + 1, "gap": G[i, j], "pieces inside, typical gap": (g(a, a) + g(b, b)) / 2, "pieces across, typical gap": g(a, b), "differ most in": ", ".join(f"{names[c]} ({d[c]:.1f} SD)" for c in o)})
    pd.DataFrame(rows).to_csv(R.sub(od, "checks") / "neighbors.csv", index=False)


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); old, od = where(); P, z, sc, fw = R.load(old); z = {k: z[k] for k in z.files if k != "frames"}; plays = pd.read_parquet(old / "work/plays.parquet"); say(f"{len(P):,} pieces, {P.used.sum():,} used"); M, half, rows = make_types(P, z, sc, plays, say); np.savez(R.sub(od, "work") / "all_types.npz", **{f"{v}|{'-'.join(map(str, w))}|{l:g}": c for (v, w), o in M.items() for l, c in o.items()})
    f = {v: V.weights(v) for v in ("A", "C", "D", "A like C", "A like D")}; assert np.allclose(f["A"], fw["A"])
    with Pool(6, initializer=R._init2, initargs=({"P": P, "z": z, "sc": sc, "fw": f, "M": M, "half": half, "rows": rows},)) as pool: out = pool.map(w_set, [(od, v, l) for v, l in NEW + LIKE], chunksize=1)
    ck = R.sub(od, "checks"); keep = lambda n: pd.read_csv(old / "checks" / n).query("set in ['A_0.5', 'A_0.75', 'A_1']"); pd.concat([keep("sets.csv"), pd.DataFrame([o[0] for o in out])]).to_csv(ck / "sets.csv", index=False); pd.concat([keep("keeps_its_type.csv"), pd.DataFrame([x for o in out for x in o[1]])]).to_csv(ck / "keeps_its_type.csv", index=False); say("checks")
    sets = {f"A {l:g}": (F.stretched(np.load(old / "types" / R.tag("A", l) / "averages.npz")["scaled"], f["A"]), f["A"], V.columns("A")) for _, l in OLD} | {f"{v} {l:g}": (M[v, ("all",)][l], f[v], V.columns(v)) for v, l in NEW + LIKE}
    years(od, P, sc, sets, say); say("years"); lost(od, P, z, sc, sets); neighbors(od, P, sc, sets); say("what is lost, neighbors")


if __name__ == "__main__":
    main()
