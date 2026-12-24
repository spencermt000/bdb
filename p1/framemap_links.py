"""Frame map: what links the layers? Real frames against slid ones, two layers or one kind of value at a time (LOG.md, 2026-12-23). Needs p1.framemap_final.

    .venv/bin/python -m p1.framemap_links     -> out/reports/layers/frame_map/links_*.csv
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
from sklearn.metrics import roc_auc_score

from . import framemap as F, framemap_fit as H, together as G
from .common import load_config, out_dir
from .framemap_final import folds
from .turning_run import SIX

OD = out_dir(load_config(), "reports", "layers", "frame_map")
MOST, KINDS = 4000, ("type", "position", "length")
SETS = {"all nine": [(l, k) for l in G.LAYERS for k in KINDS], **{f"{a} and {b}": [(l, k) for l in (a, b) for k in KINDS] for a, b in (("path", "speed"), ("path", "angle"), ("speed", "angle"))}, **{f"only {k}s": [(l, k) for l in G.LAYERS] for k in KINDS}}


def _init(wk):
    global D
    H._init(wk); D = H.D; D.first = H.first_pieces()


def sample(v, inner):
    """Frames of one version, the same number from each of the 12 cells, and their values (coordinates, position, length)."""
    D.rows(max(v, 1), D.fit[:1]); at = np.arange(D.n)[:, None].repeat(3, 1) if v == 0 else D.slid[v]; i = np.flatnonzero(D.use & (D.position != "LB")); i = i[~D.first[at[i], np.arange(3)].any(1)] if inner else i; c = (D.B.data + D.B.position).to_numpy()[D.play[i]]; rng = np.random.default_rng([71, v]); i = np.sort(np.concatenate([rng.permutation(i[c == d + p])[:MOST] for d in ("games", "combine") for p in SIX])); s = F.Space("B9", *D.rows(0, D.fit), D.dist); X = s.vectors(*D.rows(v, i)); b = s.blocks(); return i, X, b


def alone(run, v, js):
    """How often the cluster is guessed right from one layer, with the clusters made on the same version (real or slid)."""
    r = D.rows(v, D.fit); s, b = F.Space(run, *r, D.dist), F.Space("B" + run[1], *r, D.dist); K = len(np.load(OD / "model.npz")[f"centers|{run}"]); lab = s.nearest(*r, H.fit(s.vectors(*r), K)[0])[0][:, 0]; Z = b.vectors(*r); q = b.blocks(); Z = Z[:, np.concatenate([c for k, c in q.items() if k.split()[0] == G.LAYERS[js]])]; f = folds(D.player[D.fit]); g = np.zeros(len(lab), int)
    for k in range(3): g[f == k] = HC(max_iter=60, random_state=0).fit(Z[f != k], lab[f != k]).predict(Z[f == k])
    return "alone", {"run": run, "guessed from": G.LAYERS[js], "slid": v, "right, %": 100 * (g == lab).mean()}


def job(a):
    if a[0] == "alone": return alone(*a[1:])
    kind, v, inner, name = a; where = "no layer in its first piece" if inner else "all"; i, X, b = sample(v, inner)
    if kind == "apart": j, Y, _ = sample(0, inner); c = np.concatenate([b[f"{l} {k}"] for l, k in SETS[name]]); Z = np.concatenate([Y[:, c], X[:, c]]); lab = np.r_[np.ones(len(Y)), np.zeros(len(X))]; f = folds(np.r_[D.player[j], D.player[i]]); return kind, {"frames": where, "values": name, "slid": v, "told apart, %": 100 * np.mean([roc_auc_score(lab[f == q], HC(max_iter=100, random_state=0).fit(Z[f != q], lab[f != q]).predict_proba(Z[f == q])[:, 1]) for q in range(3)])}
    l, k = name; y = X[:, b[f"{l} {k}"]]; Z = np.delete(X, np.concatenate([b[f"{l} {q}"] for q in KINDS]), 1); ok = D.rows(v, i)[0][:, 2] != F.HELD if l == "angle" else np.ones(len(X), bool); y, Z = y[ok], Z[ok]; f = folds(D.player[i][ok]); g = np.zeros(y.shape)
    for q in range(3):
        for d in range(y.shape[1]): g[f == q, d] = HR(max_iter=80, random_state=0).fit(Z[f != q], y[f != q, d]).predict(Z[f == q])
    return kind, {"frames": where, "layer": l, "value": k, "slid": v, "known from the other two layers, %": 100 * (1 - ((y - g) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())}


def main():
    t0 = time.time(); od = out_dir(load_config(), "reports", "layers", "frame_map"); jobs = [("apart", v, n, s) for v in (1, 2) for n in (False, True) for s in SETS] + [("known", v, n, (l, k)) for v in (0, 1) for n in (False, True) for l in G.LAYERS for k in KINDS] + [("alone", q, v, j) for q in F.RUNS for v in (0, 1) for j in range(3)]
    with Pool(9, initializer=_init, initargs=(od / "work",)) as pool: out = pool.map(job, jobs, chunksize=1)
    A = pd.DataFrame([o for k, o in out if k == "apart"]).groupby(["frames", "values"], sort=False)["told apart, %"].mean().unstack(0).reset_index(); B = pd.DataFrame([o for k, o in out if k == "known"]); B["slid"] = B.slid.map({0: "real", 1: "slid"}); B = B.pivot(index=["layer", "value"], columns=["frames", "slid"], values="known from the other two layers, %").reindex(pd.MultiIndex.from_product([G.LAYERS, KINDS])); B.columns = [f"{a}: {b}" for a, b in B.columns]; B = B.rename_axis(["layer", "value"]).reset_index()
    C = pd.DataFrame([o for k, o in out if k == "alone"]); C["slid"] = C.slid.map({0: "real, right %", 1: "slid, right %"}); C = C.pivot(index=["run", "guessed from"], columns="slid", values="right, %").reset_index(); C.to_csv(od / "links_one_layer.csv", index=False, float_format="%.2f"); print(C.round(1).to_string())
    A.to_csv(od / "links_told_apart.csv", index=False, float_format="%.2f"); B.to_csv(od / "links_known.csv", index=False, float_format="%.2f"); print(A.round(1).to_string(), "\n", B.round(1).to_string(), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
