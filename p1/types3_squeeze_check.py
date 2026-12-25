"""v3.0 analyses 5, worked out again with separate code (LOG.md, 2026-12-25).

    .venv/bin/python -m p1.types3_squeeze_check     -> out/reports/v3/analyses/5_squeeze/checks.csv"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import feat3_final_check as C3
from .common import load_config, out_dir
from .feat3_useful_run import choose
from .splits import load_splits
from .types3_runs_check import average

LIST = {"speed": ["1", "7", "9", "36"], "angle": ["20", "34", "36", "53"]}; NEW = ("larger floor", "square root", "no squeeze")


def prep(v, k, version, s):
    """One feature prepared, written out by hand."""
    if k == "20": u = {"larger floor": np.log(v + 8.6), "square root": np.sqrt(v), "no squeeze": v, "as now": np.log(v + s["floor"])}[version]; return (np.minimum(np.maximum(u, s["low"]), s["high"]) - s["mean"]) / s["sd"]
    if k == "9": f = {"larger floor": .17, "as now": s["floor"]}.get(version); u = np.sign(v) * np.log((np.abs(v) + f) / f) if f else np.where(v < 0, -1, 1) * np.abs(v) ** .5 if version == "square root" else v; return (np.minimum(np.maximum(u, s["low"]), s["high"]) - (0 if f else s["mean"])) / s["sd"]
    u = np.log(v + s["floor"]) if s["how"] == "log" else v; return (np.minimum(np.maximum(u, s["low"]), s["high"]) - s["mean"]) / s["sd"]


def main():
    np.seterr(invalid="ignore", divide="ignore")      # blank 53 and the versions not asked for
    cfg = load_config(); od = out_dir(cfg, "reports", "v3", "analyses", "5_squeeze"); O = []; note = lambda c, bad, of, more="": (O.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more, flush=True)); SC = json.loads((od / "scaling_tried.json").read_text()); types = np.load(od / "types_tried.npz"); T = pd.read_csv(od / "types.csv"); R = pd.read_csv(od / "sharp_and_noise.csv"); G = pd.read_csv(od / "scores.csv")
    F = pd.read_parquet(out_dir(cfg, "reports", "v3", "features", "final") / "windows.parquet"); name = {c.split()[0]: c for c in F.columns if c[0].isdigit() and "prepared" not in c and c != "19 side"}; A = F[~F.is_LB].reset_index(drop=True); sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; note("test players", (sp.reindex(A.player.unique()).fillna("test") == "test").sum(), A.player.nunique()); note("plays to mark", A[A.data == "games"].play.isin(mark).sum(), len(A))
    old = json.loads((out_dir(cfg, "reports", "v3", "features", "final") / "scaling.json").read_text())["features"]; note("prepared other than now: only 20 and 9", sum(SC[v][k] != old[k] for v in NEW for k in old if k not in ("20", "9")) + sum(SC["as now"][k] != old[k] for k in old), 4 * len(old)); saved = np.load(od.parent / "setup" / "types.npz"); n = bad = 0
    for l in LIST:
        for r in ("fixed", "sliding"):
            for q in ("0.5", "0.75", "1"): a, b = saved[f"{l}|{r}|{q}"], types[f"as now|{l}|{r}|{float(q)}|same limit"]; bad += a.shape != b.shape or not np.array_equal(a, b); n += 1
    note("version 1's types equal the saved ones", bad, n); nb = pd.Series([k.split("|") for k in types.files]).tolist(); note("same number of types as version 1", sum(len(types["|".join(k)]) != len(types[f"as now|{k[1]}|{k[2]}|{k[3]}|same limit"]) for k in nb if k[4] == "same number"), sum(k[4] == "same number" for k in nb))
    # types of every window, how wide the types are, and where the sharp ones go
    w1 = wb = nw = 0; far = [0., 0.]; bads = ns = 0
    for r, D in (("sliding", A), ("fixed", A[A["shift"] == 0].reset_index(drop=True))):
        g = D.groupby(["data", "play"], sort=False); size = g.is_still.transform("size"); D = D.assign(w=1 / size); D["w"] /= D.groupby(["data", "player"]).play.transform("nunique"); D["w"] /= D.groupby(["data", "position"]).player.transform("nunique"); U = g[["player", "position"]].first().reset_index(); at = g.ngroup().to_numpy(); go = ~D.is_still.to_numpy(); per = lambda m: np.bincount(at[go], m, len(U))
        for l, f, nm in (("angle", "20", "turn"), ("speed", "9", "speed change")):
            for v in ("as now", *NEW):
                Z = np.stack([prep(D.loc[go, name[k]].to_numpy(float), k, v, SC[v][k]) for k in LIST[l]], 1); C = types[f"{v}|{l}|{r}|0.75|same limit"]; best, t = np.full(len(Z), np.inf), np.zeros(len(Z), int)
                for j, c in enumerate(C):
                    d = (Z - c) ** 2; b = np.isfinite(d); e = np.where(b, d, 0).sum(1) / b.sum(1); q = e < best; best[q], t[q] = e[q], j
                x, w = D.loc[go, name[f]].to_numpy(float), D.w.to_numpy()[go]; tab = T[(T.version == v) & (T.layer == l) & (T.reading == r) & (T.limit == .75) & (T["mode"] == "same limit")].sort_values("type"); wide = np.zeros(len(C)); sharp_t = {}
                for j in range(len(C)):
                    e = t == j; o = np.sort(x[e]); s = np.argsort(x[e]); c = np.cumsum(w[e][s]) / w[e].sum(); lo, hi = o[(c >= .1).argmax()], o[(c >= .9).argmax()]; wide[j] = hi - lo; z = tab.iloc[j]; e = max(abs(z[f"{nm}, 10%"] - lo), abs(z[f"{nm}, 90%"] - hi)); far[0] = max(far[0], e); wb += e > .02; nw += 1
                B = {"30 to 60": ((x >= 30) & (x < 60), x < 30), "over 90": (x >= 90, x < 30)} if l == "angle" else {"lost": (x <= -1.5, x > -1.5), "gained": (x >= 1.5, x < 1.5)}
                for b, (s, m) in B.items():
                    y = np.array([(w * m)[t == j].sum() > .5 * w[t == j].sum() for j in range(len(C))]); res = R[(R.version == v) & (R.layer == l) & (R.reading == r) & (R.limit == .75) & (R["mode"] == "same limit") & (R.side == "both") & (R.windows == "all") & (R.band == b)].set_index("what").value
                    for what, num in (("in a mild type, line, %", y[t] * 1.), ("width of the type it is in", wide[t])): e = abs(average(U, per(num * s), per(s * 1.)) / (1 if "%" in what else 100) - res[what]); far[1] = max(far[1], e); bads += e > .05; ns += 1
    note("10 and 90% of turn and speed change in every type, limit 0.75", wb, nw, f"largest difference {far[0]:.1e}"); note("where sharp windows go, limit 0.75", bads, ns, f"largest difference {far[1]:.1e}")
    # same label closer: all plays of one drill test, with the separate code of the final features' check
    Z, rows, _ = choose(False); I = rows["OL"]; pl, lb, us = (Z[c].to_numpy()[I] for c in ("player", "label", "use")); keep = []
    for i in range(len(I)): q = (pl != pl[i]) & (10 * np.minimum(us, us[i]) >= 8 * np.maximum(us, us[i])); s = q & (lb == lb[i]); keep.append(q.sum() >= 20 and s.sum() < q.sum() and len(set(pl[s])) >= 5)      # the score's own rule: enough partners
    ask = I[np.array(keep)]; k0 = list(old); M = pd.DataFrame({"data": Z.data[I], "play": Z.id[I]}); S = F.merge(M, on=["data", "play"]); st = S.is_still.to_numpy(); ix = S.groupby(["data", "play"]).indices; X = pd.read_parquet(out_dir(cfg, "reports", "v3", "features", "setup") / "windows.parquet", filters=[("shift", "==", 0)]); X = X[~X.is_still & ~X.is_LB]; bad = n = 0; big = 0.
    from .feat3_setup import weighted
    from .feat3_useful import random_gap
    X = weighted(X)
    for v in ("square root", "no squeeze"):
        V = np.stack([prep(S[name[k]].to_numpy(float), k, v, SC[v][k]) for k in k0], 1); B = np.stack([prep(X[name[k]].to_numpy(float), k, v, SC[v][k]) for k in k0], 1); gap = {a: random_gap(B[:, [k0.index(k) for k in c]], X.weight.to_numpy()) for a, c in C3.LISTS.items()}; W = {k: (st[i], V[i]) for k, i in ix.items()}
        with Pool(9, C3.start, ({"Z": Z, "W": W, "cols": {k: j for j, k in enumerate(k0)}, "gap": gap, "rows": rows},)) as pool: D = pool.map(C3.one, [("back to back", "OL", a, i) for a in ("speed list", "angle list") for i in ask], chunksize=8)
        q = pd.DataFrame([(a[2], Z.player[a[3]], y) for a, y in D], columns=["list", "player", "y"]).dropna()
        for a in ("speed list", "angle list"): e = abs(100 * q[q.list == a].groupby("player").y.mean().mean() - G[(G.kind == "back to back") & (G.test == "OL") & (G.list == a) & (G.version == v) & (G.what == "closer")].value.iloc[0]); big = max(big, e); bad += e > .001; n += 1
    note("same label closer, one position's drills, two new versions (within 0.001 points)", bad, n, f"{len(ask)} of {len(I)} plays have enough partners, largest difference {big:.1e}"); note("shares that aren't numbers", R[R.what.str.contains("mild|keeps") & (R.windows == "all")].value.isna().sum() + G.value.isna().sum(), len(R) + len(G)); pd.DataFrame(O).to_csv(od / "checks.csv", index=False); assert not any(o["wrong"] for o in O), "something differs"


if __name__ == "__main__":
    main()
