"""v3.0 features, step 1: is anything broken, flat or noisy? (CLAUDE_v3.0_features.md section 5, LOG.md 2026-12-24)

    .venv/bin/python -m p1.feat3_trust sample FOLDER     every 40th play
    .venv/bin/python -m p1.feat3_trust                   -> out/reports/v3/features/step1/"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import check1_setup as C1, feat3_setup as S, speedshared as H
from .common import load_config, out_dir
from .speedcombine_grid import on_grid

SEED, KEY, NAMES = 20261231, S.KEY, S.NAMES
VERSIONS = ("0.5x", "1x", "grid")
FEW = {S.COL[k] for k in ("8", "25", "42", "43", "44")}      # only a few possible values
YEARS = ("games", "combine 2023-24", "combine 2025")
SPEEDS = ("under 2", "2 to 4", "4 to 6", "over 6")
LINES = {"blank": 20., "wild": 5., "common": 50., "values": 5, "order": .9}


# ================================================================ the numbers
def ranks(v, w):
    """Weighted rank: the weight under a value plus half of its own, equal values the same."""
    _, i = np.unique(v, return_inverse=True); own = np.bincount(i, w); return (np.cumsum(own) - own / 2)[i] / w.sum()


def spread(v, w):
    m = w @ v / w.sum(); return np.sqrt(w @ (v - m) ** 2 / w.sum())


def order_kept(a, b, w):
    """Weighted rank correlation of two versions of the same windows. Blank with fewer than 3 windows or only one value."""
    if len(a) < 3: return np.nan
    p, q = ranks(a, w), ranks(b, w); p, q = p - w @ p / w.sum(), q - w @ q / w.sum(); s = np.sqrt((w @ p ** 2) * (w @ q ** 2)); return w @ (p * q) / s if s > 1e-15 else np.nan


def middle(v, w): return S.F.quantile(v, w, .5) if len(v) else np.nan


def wild(v, w):
    """99.9% value, 99% value and how many times larger, sizes only."""
    a = np.abs(v); hi, lo = S.F.quantile(a, w, .999), S.F.quantile(a, w, .99); return hi, lo, hi / lo if lo > 0 else np.inf


def flat(v, w, few=False):
    """% of windows with the most common value, how many values (few) or hundredths of the 1 to 99% range hold 90% of the windows."""
    _, i = np.unique(v, return_inverse=True); own = np.bincount(i, w); top = 100 * own.max() / w.sum()
    if not few: lo, hi = S.F.quantile(v, w, .01), S.F.quantile(v, w, .99); own = np.bincount(np.clip(((v - lo) / max(hi - lo, 1e-12) * 100).astype(int), 0, 99), w)
    return top, S.F.holding(own)


def one_feature(a):
    """Every number of one feature on one kind of windows."""
    name, kind, V, w, pos, year, sp = a; v = V[0]; sd = spread(v[~np.isnan(v)], w[~np.isnan(v)]); V = np.round(V / (sd * 1e-5)) * (sd * 1e-5); v = V[0]; ok = ~np.isnan(v); base = {"kind": kind, "feature": name}; hi, lo, x = wild(v[ok], w[ok]); top, n90 = flat(v[ok], w[ok], name in FEW)
    A = {**base, "blank": 100 * w[~ok].sum() / w.sum(), "value_999": hi, "value_99": lo, "wild": x, "most_common": top, "values_90": n90, "sd": sd}; combine = year != "games"; B, N = [], []; yw = {y: H.weights(pos[q], np.zeros(q.sum(), int)) for y in YEARS if (q := year == y).any()}
    for g, q in [("both", np.ones(len(v), bool)), ("games", ~combine), ("combine", combine), *[(s, sp == j) for j, s in enumerate(SPEEDS)], *[(f"{d} {p}", (pos == p) & (combine == (d == "combine"))) for d in ("games", "combine") for p in np.unique(pos)]]: B.append({**base, "group": g, "windows": int(q.sum()), "blank": 100 * w[q & ~ok].sum() / w[q].sum() if q.any() else np.nan})
    for k, z in zip(VERSIONS, V[1:]):
        G = [("games", year == "games", yw["games"])] + ([] if k == "grid" else [("both", np.ones(len(v), bool), w), *[(y, year == y, yw[y]) for y in YEARS[1:] if y in yw]])
        G += [(s, (sp == j) & (~combine if k == "grid" else True), None) for j, s in enumerate(SPEEDS)]
        for g, q, u in G:
            u = w[q] if u is None else u; p, r = v[q], z[q]; both = ~np.isnan(p) & ~np.isnan(r); d = np.abs(r - p)[both]; ub = u[both]
            N.append({**base, "version": k, "group": g, "windows": int(both.sum()), "order": order_kept(p[both], r[both], ub), "size": middle(d, ub) / sd if len(d) else np.nan, "blank_changes": 100 * u[np.isnan(p) != np.isnan(r)].sum() / u.sum() if len(u) else np.nan, "another_value": 100 * ub[d > .01 * sd].sum() / ub.sum() if name in FEW and len(d) else np.nan, "middle_clean": middle(p[both], ub), "middle_version": middle(r[both], ub)})
    return A, B, N


# ================================================================ making it
def w_play(a):
    """Features of one play at 0.5x, 1x and (games) on the grid."""
    d, i, k, x, y, kg, noisy = a; q = [(noisy[0], noisy[1]), (noisy[2], noisy[3])]; g = on_grid(x, y, [SEED, int(i)]) if d == "games" else None
    out = [S.play(k, *z, kg)[1].astype("float32") for z in q]; out.append(S.play(k, *g, kg)[1].astype("float32") if g is not None else np.full_like(out[0], np.nan)); return out


def jobs(cfg, D):
    J = S.tracks(cfg, D); c = ["x_05", "y_05", "x_1", "y_1"]; Z = pd.read_parquet(out_dir(cfg, "reports", "phase1_check", "setup") / "noisy.parquet", columns=[*KEY, *c]); g = Z.groupby(KEY, sort=False).indices; z = Z[c].to_numpy(); return [(*j, z[g[j[0], j[1]]].T) for j in J]


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); sample = "sample" in sys.argv; od = Path(sys.argv[sys.argv.index("sample") + 1]) if sample else out_dir(cfg, "reports", "v3", "features", "step1"); od.mkdir(parents=True, exist_ok=True)
    D = C1.load("plays"); D = D[::40].reset_index(drop=True) if sample else D; J = jobs(cfg, D)
    with Pool(9) as pool: out = pool.map(w_play, J, chunksize=50)
    N = [np.concatenate([o[j] for o in out]) for j in range(3)]; del out, J; say("features built on every version")
    X = pd.read_parquet(out_dir(cfg, "reports", "v3", "features", "setup") / "windows.parquet"); X = X[pd.MultiIndex.from_frame(X[KEY]).isin(pd.MultiIndex.from_frame(D[KEY]))].reset_index(drop=True) if sample else X; assert len(X) == len(N[0]), "not the same windows"
    use = (~X.is_still & ~X.is_LB).to_numpy(); A, B, O, E = [], [], [], []; jump = pd.read_parquet(cfg["paths"]["out"] / "reports/layers/fixed4_v1_final/pieces.parquet", columns=[*KEY, "first_frame", "tracking_jump"])
    for kind, q in (("back to back", use & (X["shift"] == 0).to_numpy()), ("sliding", use)):
        i = np.flatnonzero(q); pos, year = X.position.to_numpy(str)[i], X.years.to_numpy(str)[i]; w = H.weights(pos, (year != "games").astype(int)); sp = np.digitize(X[S.COL["1"]].to_numpy()[i], (2, 4, 6))
        with Pool(9) as pool: R = pool.map(one_feature, ((c, kind, np.stack([X[c].to_numpy(float)[i], *[n[i, j].astype(float) for n in N]]), w, pos, year, sp) for j, c in enumerate(NAMES)), chunksize=1)
        A += [r[0] for r in R]; B += [b for r in R for b in r[1]]; O += [n for r in R for n in r[2]]; say(f"{kind}: {len(i):,} windows")
        if kind == "back to back":
            Y = X.iloc[i]
            for r in A:
                if r["wild"] > LINES["wild"]: v = Y[r["feature"]].abs(); z = Y.loc[v.nlargest(5).index, [*KEY, "player", "position", "years", "first_frame", S.COL["1"], S.COL["2"], S.COL["6"], S.COL["21"], r["feature"]]]; z = z.loc[:, ~z.columns.duplicated()]; E.append(z.assign(feature=r["feature"], value=z[r["feature"]]).merge(jump, on=[*KEY, "first_frame"], how="left")[["feature", "value", *KEY, "player", "position", "years", "first_frame", S.COL["1"], S.COL["2"], S.COL["6"], S.COL["21"], "tracking_jump"]])
            pd.concat([X.loc[i, [*KEY, "first_frame"]].reset_index(drop=True).assign(version=k, **dict(zip(NAMES, n[i].T))) for k, n in zip(VERSIONS, N)]).to_parquet(od / "noisy_back.parquet", index=False, compression="zstd")
    A = pd.DataFrame(A); O = pd.DataFrame(O); A = marks(A, O); A.to_csv(od / "features.csv", index=False); pd.DataFrame(B).to_csv(od / "blanks.csv", index=False); O.to_csv(od / "noise.csv", index=False); (pd.concat(E) if E else pd.DataFrame()).to_csv(od / "largest.csv", index=False); say("saved")


def marks(A, O):
    """One row per feature: order kept in the groups that count, and what stands out. Worst first."""
    P = O.pivot_table(index=["kind", "feature"], columns=["version", "group"], values="order", dropna=False); R = []
    for r in A.to_dict("records"):
        g = lambda v, s: P.loc[(r["kind"], r["feature"])].get((v, s), np.nan); low = np.nanmin([g("0.5x", y) for y in YEARS]); m = []
        if r["blank"] >= LINES["blank"]: m.append("blank")
        if r["wild"] > LINES["wild"]: m.append("wild")
        if r["most_common"] >= LINES["common"] or r["values_90"] <= LINES["values"]: m.append("flat")
        if low < LINES["order"]: m.append("noisy")
        if g("0.5x", SPEEDS[0]) < LINES["order"]: m.append("slow")
        if g("grid", "games") < LINES["order"]: m.append("grid")
        R.append({**r, "order_05": g("0.5x", "both"), "order_05_lowest": low, "order_05_slow": g("0.5x", SPEEDS[0]), "order_1": g("1x", "both"), "order_grid": g("grid", "games"), "marks": len(m), "what": ", ".join(m)})
    return pd.DataFrame(R).sort_values(["kind", "marks", "order_05"], ascending=[True, False, True], kind="stable")


if __name__ == "__main__":
    main()
