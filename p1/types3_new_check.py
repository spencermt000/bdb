"""v3.0 analyses 6, parts 5 and 6 worked out again with separate code (LOG.md, 2026-12-25).

    V3_PREP=new .venv/bin/python -m p1.types3_new_check     -> out/reports/v3/analyses/6_new_types/checks.csv"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import check1_setup as S1, feat3_final_check as C3, types3_make as K
from .common import load_config, out_dir
from .feat3_final import new_play, new_prep, scaling
from .feat3_setup import weighted
from .feat3_useful import random_gap
from .feat3_useful_run import choose
from .splits import load_splits
from .types3_new import MIX
from .types3_runs_check import average
from .types3_squeeze_check import LIST, prep

HOW = {"20": "larger floor", "9": "no squeeze"}


def ready(V, k, sc): return prep(np.asarray(V, float), k, HOW.get(k, "as now"), sc[k])


def w_plays(a):
    sc, J = a; O = []
    for key, k, x, y in J: P = new_play(k, x, y, sc); c = [q for q in P.columns if q[0].isdigit() and "(prepared)" not in q and q != "19 side"]; O.append(pd.DataFrame({**{q.split()[0]: P[q].to_numpy() for q in c}, "still": P.is_still.to_numpy(), "side": np.where(P["19 side"] == "left", -1, 1), "first_frame": P.first_frame.to_numpy(), "data": key[0], "play": key[1]}))
    return pd.concat(O)


def closest(D, C, l, sc):
    Z = np.stack([ready(D[k], k, sc) for k in LIST[l]], 1); G = np.stack([np.nanmean((Z - c) ** 2, 1) for c in C], 1); return np.where(D.still, 0, np.nan_to_num(G, nan=9e9).argmin(1) + 1)


def main():
    np.seterr(invalid="ignore", divide="ignore"); assert new_prep(); cfg = load_config(); base, _ = K.where(); O = []; note = lambda c, bad, of, more="": (O.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more, flush=True)); sc = scaling(); T = pd.read_csv(base / "5_slow_types/types.csv"); G = pd.read_csv(base / "6_same_label_closer/scores.csv"); types = np.load(base / "setup/types.npz"); tried = np.load(base.parent / "5_squeeze/types_tried.npz")
    fin = out_dir(cfg, "reports", "v3", "features", "final"); F = pd.read_parquet(fin / "windows.parquet"); name = {c.split()[0]: c for c in F.columns if c[0].isdigit() and "prepared" not in c and c != "19 side"}; A = F[~F.is_LB].reset_index(drop=True); sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; note("test players", (sp.reindex(A.player.unique()).fillna("test") == "test").sum(), A.player.nunique()); note("plays to mark", A[A.data == "games"].play.isin(mark).sum(), len(A))
    bad = n = 0
    for l, v in (("speed", "no squeeze"), ("angle", "larger floor")):
        for r in ("fixed", "sliding"):
            for q in ("0.5", "0.75", "1"): bad += not np.array_equal(types[f"{l}|{r}|{q}"], tried[f"{v}|{l}|{r}|{float(q)}|same limit"]); n += 1
    note("fixed and sliding types equal analysis 5's", bad, n)
    Y = S1.load("noisy").set_index(["data", "id"]); ix = Y.groupby(level=[0, 1], sort=False).indices; k = Y.k.to_numpy(); P = A[["data", "play"]].drop_duplicates(); keys = [(d, i) for d, i in zip(P.data, P.play)]; D = pd.DataFrame({**{q: A[name[q]] for q in sc}, "still": A.is_still, "side": np.where(A["19 side"].astype(str) == "left", -1, 1)}).assign(**A[["data", "play", "player", "position", "first_frame", "shift"]]); bad = n = 0; far = 0.
    with Pool(9) as pool:
        for nz, c in (("0.5x", "05"), ("1x", "1")):
            x, y = Y[f"x_{c}"].to_numpy(), Y[f"y_{c}"].to_numpy(); N = pd.concat(pool.map(w_plays, [(sc, [(q, k[ix[q]], x[ix[q]], y[ix[q]]) for q in keys[i:i + 300]]) for i in range(0, len(keys), 300)])); N = D[["data", "play", "first_frame"]].merge(N, on=["data", "play", "first_frame"], how="left", validate="1:1")
            for l in LIST:
                for r in ("fixed", "sliding"):
                    m = (D["shift"] == 0).to_numpy() if r == "fixed" else np.ones(len(D), bool); d, e = D[m].reset_index(drop=True), N[m].reset_index(drop=True); C = types[f"{l}|{r}|0.75"]; a, b = closest(d, C, l, sc), closest(e, C, l, sc); gid = d.groupby(["data", "play"], sort=False); at = gid.ngroup().to_numpy(); U = gid[["player", "position"]].first().reset_index(); w = 1 / (~d.still).groupby([d.data, d.play]).transform("sum").to_numpy(); per = lambda z: np.bincount(at, z, len(U))
                    w = w / d.groupby(["data", "player"]).play.transform("nunique").to_numpy() / d.groupby(["data", "position"]).player.transform("nunique").to_numpy(); t = T[(T["types from"] == "new") & (T.layer == l) & (T.reading == r) & (T.limit == .75)].set_index("type"); f = "20" if l == "angle" else "9"; p, q = (z[f].to_numpy(float) * (z.side.to_numpy() if l == "angle" else 1) for z in (d, e)); ch = np.abs(p - q); ch = np.degrees(np.abs(np.angle(np.exp(1j * np.radians(p - q))))) if l == "angle" else ch
                    for j in t.index[t["slow type"]]:
                        g = a == j; got = {f"{nz} keeps, %": average(U, per((g & (b == j)) * 1.), per(g * 1.)), "under 2 yd/s, %": 100 * w[g & (d["1"] < 2)].sum() / w[g].sum(), f"{nz} flips, %": 100 * w[g & ((p < 0) != (q < 0))].sum() / w[g].sum(), f"{nz} change, middle": None}; o = np.argsort(ch[g]); got[f"{nz} change, middle"] = ch[g][o][(np.cumsum(w[g][o]) >= .5 * w[g].sum()).argmax()]
                        for z, v in got.items(): u = abs(v - t.at[j, z]); far = max(far, u); bad += u > .05; n += 1; u > .05 and print('   off:', nz, l, r, j, z, v, t.at[j, z])
    note("slow types at 0.75: keeps its type, share under 2 yd/s, flips and change, 0.5x and 1x", bad, n, f"largest difference {far:.1e}")
    # both lists together, one position's drills
    Z, rows, _ = choose(False); I = rows["OL"]; pl, lb, us = (Z[c].to_numpy()[I] for c in ("player", "label", "use")); keep = []
    for i in range(len(I)): q = (pl != pl[i]) & (10 * np.minimum(us, us[i]) >= 8 * np.maximum(us, us[i])); s = q & (lb == lb[i]); keep.append(q.sum() >= 20 and s.sum() < q.sum() and len(set(pl[s])) >= 5)
    S = F.merge(pd.DataFrame({"data": Z.data[I], "play": Z.id[I]}), on=["data", "play"]); ks = list(sc); V = np.stack([ready(S[name[q]], q, sc) for q in ks], 1); X = pd.read_parquet(out_dir(cfg, "reports", "v3", "features", "setup") / "windows.parquet", filters=[("shift", "==", 0)]); X = weighted(X[~X.is_still & ~X.is_LB]); B = np.stack([ready(X[name[q]], q, sc) for q in ks], 1); gap = {"both lists": random_gap(B[:, [ks.index(q) for q in C3.LISTS["both lists"]]], X.weight.to_numpy())}; st = S.is_still.to_numpy(); W = {q: (st[i], V[i]) for q, i in S.groupby(["data", "play"]).indices.items()}
    with Pool(9, C3.start, ({"Z": Z, "W": W, "cols": {q: j for j, q in enumerate(ks)}, "gap": gap, "rows": rows},)) as pool: R = pool.map(C3.one, [("back to back", "OL", "both lists", i) for i in I[np.array(keep)]], chunksize=8)
    e = abs(100 * pd.DataFrame([(Z.player[a[3]], v) for a, v in R], columns=["p", "v"]).groupby("p").v.mean().mean() - G[(G.kind == "back to back") & (G.test == "OL") & (G.list == "both lists") & (G.version == MIX) & (G.what == "closer")].value.iloc[0]); note("same label closer with both lists, one position's drills", int(e > .001), 1, f"difference {e:.1e}"); pd.DataFrame(O).to_csv(base / "checks.csv", index=False); assert not any(o["wrong"] for o in O), "something differs"


if __name__ == "__main__":
    main()
