"""Frame map, step 3: the final clusters, every frame placed, and every table (LOG.md, 2026-12-23). Needs p1.framemap_fit.

    .venv/bin/python -m p1.framemap_final [sample]     -> out/reports/layers/frame_map/*.csv, model.npz, work/frames_placed.parquet
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import set_num_threads
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import adjusted_mutual_info_score as ami, adjusted_rand_score as ari

from . import framemap as F, framemap_fit as H, together as G, turnv1 as V
from .common import load_config, out_dir
from .turning_run import SIX

LEAST, SUBSETS = 200, {"own type": lambda j: ([j], [], []), "own type and position": lambda j: ([j], [j], []), "all six values": lambda j: ([0, 1, 2], [0, 1, 2], []), "all six and the other two lengths": lambda j: ([0, 1, 2], [0, 1, 2], [k for k in range(3) if k != j])}


def _init(wk, K):
    global D, KN
    warnings.simplefilter("ignore"); set_num_threads(1); D = H.Data(wk); KN = K


def folds(player, k=3, seed=5):
    u = np.unique(player); m = dict(zip(np.random.default_rng(seed).permutation(u), np.arange(len(u)) % k)); return np.array([m[p] for p in player])


def job(a):
    kind, run, *o = a; r = D.rows(0, D.fit); K = KN[run]; pl = D.player[D.fit]
    if kind == "final": s = F.Space(run, *r, D.dist); X = s.vectors(*r); C = H.fit(X, K, 0, 20)[0]; lab = s.nearest(*r, C)[0][:, 0]; o_ = F.by_size(lab, K); return a, C[o_]
    if kind == "weights":                                   # another weight for position and length
        wp, wl = o; s, m = F.Space(run, *r, D.dist, wp, wl), F.Space(run, *r, D.dist); X, Y = s.vectors(*r), m.vectors(*r); C = H.fit(X, K)[0]; c, d = s.nearest(*r, C)[0][:, 0], m.nearest(*r, H.fit(Y, K)[0])[0][:, 0]; q = np.random.default_rng(3).permutation(len(pl))[:1500]; u, v = s.nearest(*[x[q] for x in r], X, 16)[0], m.nearest(*[x[q] for x in r], Y, 16)[0]; two = []
        for h in range(2):
            inA = np.isin(pl, D.half[h]); two.append(ari(*[(z := F.Space(run, *[x[w] for x in r], D.dist, wp, wl)).nearest(*r, H.fit(z.vectors(*[x[w] for x in r]), K)[0])[0][:, 0] for w in (inA, ~inA)]))
        return a, {"run": run, "clusters": K, "position weight": wp, "length weight": wl if run[1] == "9" else "-", "same clusters as the middle weights (1 = the same)": ari(c, d), "same 15 nearest frames, %": 100 * np.mean([len(np.intersect1d(x, y)) / 16 for x, y in zip(u, v)]), "halves of the players agree": np.mean(two), **{f"{b}, explained %": 100 * e for b, e in explained(s, r, c).items()}}
    if kind == "length":                                    # one layer's length left out of the nine, or added to the six
        j, way = o; use = tuple((k != j) if way == "left out" else (k == j) for k in range(3)); s, m = F.Space(run[0] + "9", *r, D.dist, length=use), F.Space(run[0] + ("9" if way == "left out" else "6"), *r, D.dist); X, Y = s.vectors(*r), m.vectors(*r); c, d, e = (z.nearest(*r, H.fit(W, K, k)[0])[0][:, 0] for z, W, k in ((s, X, 0), (m, Y, 0), (m, Y, 1))); return a, {"run": run, "layer": G.LAYERS[j], "its length is": way, "clusters": K, "same clusters with and without it": ari(c, d), "same clusters when only the start of k-means changes": ari(d, e)}
    if kind == "known":                                     # how much of a layer's length is known already (players not seen)
        j, name = o; s = F.Space("B9", *r, D.dist); ts, ps, ls = SUBSETS[name](j); ok = r[0][:, 2] != F.HELD if j == 2 else np.ones(len(pl), bool); X = np.concatenate([s.U[k][r[0][:, k] - 1] for k in ts] + [r[1][:, ps], r[2][:, ls]], 1)[ok]; y = r[2][ok, j]; f = folds(pl[ok]); g = np.zeros(len(y))
        for k in range(3): g[f == k] = HistGradientBoostingRegressor(random_state=0).fit(X[f != k], y[f != k]).predict(X[f == k])
        return a, {"layer": G.LAYERS[j], "known from": name, "share of its length known, %": 100 * (1 - ((y - g) ** 2).sum() / ((y - y.mean()) ** 2).sum()), "typical miss, factor": float(np.exp(np.median(np.abs(y - g))))}
    if kind == "alone":                                     # can the cluster be guessed from one layer? and one layer's own clusters
        C, js = o; s = F.Space(run, *r, D.dist); lab = s.nearest(*r, C)[0][:, 0]; b = F.Space("B" + run[1], *r, D.dist); Z = b.numbers(r[1], r[2]); L = [k for k in range(3) if b.length[k]]; X = np.concatenate([b.U[k][r[0][:, k] - 1] for k in js] + [Z[:, list(js)]] + [Z[:, [3 + k for k in js if k in L]]], 1); f = folds(pl); g = np.zeros(len(lab), int)
        for k in range(3): g[f == k] = HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(X[f != k], lab[f != k]).predict(X[f == k])
        from sklearn.cluster import KMeans
        own = KMeans(K, n_init=3, random_state=0).fit_predict(X); return a, {"run": run, "guessed from": " and ".join(G.LAYERS[k] for k in js), "right, %": 100 * (g == lab).mean(), "most common cluster, %": 100 * np.bincount(lab).max() / len(lab), "same as clusters of these layers alone (AMI, 1 = the same)": ami(lab, own)}


def explained(s, r, lab):
    """Share of each value's spread that the clusters explain."""
    X = s.vectors(*r); X = np.asarray(X.todense()) if hasattr(X, "todense") else X; n = np.bincount(lab); out = {}
    for b, c in s.blocks().items(): Y = X[:, c] - X[:, c].mean(0); M = np.stack([np.bincount(lab, y, len(n)) for y in Y.T], 1) / np.maximum(n, 1)[:, None]; out[b] = float((n[:, None] * M ** 2).sum() / max((Y ** 2).sum(), 1e-12))
    return out


def step(s, T, P, S, a, b):
    """Distance in full values between frames a and b."""
    Z = s.numbers(P, S); d = ((Z[a] - Z[b]) ** 2).sum(1)
    for j, U in enumerate(s.U): d = d + ((U[T[a, j] - 1] - U[T[b, j] - 1]) ** 2).sum(1)
    return np.sqrt(d)


def type_facts():
    """What a type looks like, for reading the clusters: path bend (% of length lost), speed level and change (% of his max), angle amount and slope."""
    d = load_config()["paths"]["out"] / "reports"; C = np.load(d / "path/step4/average_shapes.npz")["C yards|few|4%"]; Z = np.load(d / "speed/types_shared/average_curves.npz")["plain_rule"]; M = V.middle(V.types()); return 100 * (1 - np.hypot(C[:, 19], C[:, 39])), Z[:, :20].mean(1), Z[:, 19] - Z[:, 0], np.r_[M[:, 0], np.nan], np.r_[M[:, 1], np.nan]


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); warnings.simplefilter("ignore"); small = "sample" in sys.argv; od = out_dir(load_config(), "reports", "layers", "frame_map"); wk = od / ("work_sample" if small else "work"); od = wk if small else od; save = lambda t, n: (x := pd.DataFrame(t), x.to_csv(od / f"{n}.csv", index=False, float_format="%.4f"))[0]
    cu = pd.read_csv(wk / "curves.csv"); m = cu.groupby(["run", "slid", "clusters"]).agree.mean().reset_index(); K = {r: F.number(z.clusters, z.agree) for r in F.RUNS for z in [m[(m.run == r) & (m.slid == 0)]]}; say(f"clusters: {K}"); D = H.Data(wk); r = D.rows(0, D.fit)
    two = lambda j: [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
    with Pool(10, initializer=_init, initargs=(wk, K)) as pool:
        C = {a[1]: c for a, c in pool.imap_unordered(job, [("final", q) for q in F.RUNS])}; say("final clusters")
        jobs = [("weights", q, wp, wl) for q in F.RUNS for wp in F.WEIGHTS for wl in (F.WEIGHTS if q[1] == "9" else ("middle",))] + [("length", q, j, w) for q in F.RUNS for j in range(3) for w in [("left out" if q[1] == "9" else "added")]] + [("known", "B9", j, n) for j in range(3) for n in SUBSETS] + [("alone", q, C[q], js) for q in F.RUNS for js in two(0)]; out = pool.map(job, jobs, chunksize=1)
    for k, n in (("weights", "weights"), ("length", "length_clusters"), ("known", "length_known"), ("alone", "one_layer_alone")): save([o for a, o in out if a[0] == k], n)
    say("weights, length, one layer alone"); mp = np.load(wk / "maps.npz"); mi = mp["rows"]; ok = (D.T > 0).all(1); at_all = np.flatnonzero(ok); SP = {q: F.Space(q, *r, D.dist) for q in F.RUNS}; lab, xy = {}, {}
    for q, s in SP.items():
        full = (D.T[at_all], D.P[at_all], D.S[at_all]); l = np.zeros(D.n, np.int16); l[at_all] = s.nearest(*full, C[q])[0][:, 0] + 1; lab[q] = l; m_ = s.vectors(*D.rows(0, mi)); at, far = s.nearest(*full, m_, 5); p = np.full((D.n, 2), np.nan, np.float32); p[at_all] = F.on_map(at, far, mp[f"{q}|0"]); xy[q] = p
    say("every frame placed"); np.savez(od / "model.npz", fit_T=r[0], fit_P=r[1], fit_S=r[2], map_T=D.T[mi], map_P=D.P[mi], map_S=D.S[mi], **{f"map|{q}": mp[f"{q}|0"] for q in F.RUNS}, **{f"centers|{q}": C[q] for q in F.RUNS})
    B, z = D.B, D.z; pl = D.play; O = z["O"]; fr = pd.DataFrame({"data": B.data.to_numpy()[pl], "id": B.id.to_numpy()[pl], "player": D.player, "position": D.position, "route": B.route.to_numpy()[pl], "drill": B.drill.to_numpy()[pl], "frame": z["frame"], "time_s": z["frame"] / 10, "speed": z["speed"], "acceleration": z["acceleration"], "turning_rate": z["turning_rate"], "direction": z["direction"], "start": z["start"], "slow": z["slow"], "held": D.T[:, 2] == F.HELD, **{f"{l}_cut_off": O[:, j] for j, l in enumerate(G.LAYERS)}, "used_to_build": np.isin(np.arange(D.n), D.fit), "placed_afterward": ~D.use})
    for j, l in enumerate(G.LAYERS): fr[f"{l}_type"], fr[f"{l}_position"], fr[f"{l}_frames"] = D.T[:, j], D.P[:, j], np.exp(D.S[:, j]).round().astype(np.float32)
    for q in F.RUNS: fr[f"cluster_{q}"] = lab[q]; fr[f"map_x_{q}"], fr[f"map_y_{q}"] = xy[q].T
    for c in ("data", "position", "route", "drill"): fr[c] = fr[c].astype("category")
    fr.to_parquet(wk / "frames_placed.parquet", index=False); say("frames saved")
    # ---- weights: every cell (position x games, combine) the same
    good = D.use & (D.position != "LB"); cell = (fr.data.astype(str) + " " + fr.position.astype(str)).to_numpy(); cells = [f"{d} {p}" for d in ("games", "combine") for p in SIX]; w = np.zeros(D.n)
    for c in cells: m = good & (cell == c); w[m] = 1 / m.sum() / 12
    off = good & False | (~D.use & (D.position != "LB")); bend, level, change, amount, slope = type_facts(); ex = np.arange(D.n); noisy = np.load(wk / "frames.npz"); NT, NP, NS, NO = (noisy[f"noisy_{k}"] for k in "TPSO"); NU = ~NO.any(1) & (NT > 0).all(1); O1, O2, O3, O4, O5, O6, O7 = [], [], [], [], [], [], []; fp = H.first_pieces.__globals__; fp["D"] = D
    for v in (0, 1): D.rows(v, D.fit)
    for q in F.RUNS:
        s, l, k = SP[q], lab[q].astype(int) - 1, K[q]; W = np.bincount(l[good], w[good], k)
        # noise, real and slid with the same shifts
        for v in (0, 1):
            i = np.flatnonzero(good)[::3]; src = np.repeat(i[:, None], 3, 1) if v == 0 else D.slid[v][i]; m = np.array([NU[src[:, j]] for j in range(3)]).all(0); src = src[m]; c = np.arange(3)
            if v == 0: a, Cx, sx = l[src[:, 0]], C[q], s
            else: rv = D.rows(v, D.fit); sx = F.Space(q, *rv, D.dist); Cx = H.fit(sx.vectors(*rv), k)[0]; a = sx.nearest(D.T[src, c], D.P[src, c], D.S[src, c], Cx)[0][:, 0]
            b = sx.nearest(NT[src, c], NP[src, c], NS[src, c], Cx)[0][:, 0]; ww = w[i[m]] / w[i[m]].sum(); pa, pb = np.bincount(a, ww, k), np.bincount(b, ww, k); O1.append({"run": q, "layers": "slid" if v else "real", "clusters": k, "frames": len(a), "same cluster after 0.5x noise, %": 100 * ww[a == b].sum(), "by luck, %": 100 * (pa * pb).sum(), "agree (ARI)": ari(a, b)})
        # what the clusters are made of
        e = explained(s, r, s.nearest(*r, C[q])[0][:, 0]); rv = D.rows(1, D.fit); sx = F.Space(q, *rv, D.dist); e1 = explained(sx, rv, sx.nearest(*rv, H.fit(sx.vectors(*rv), k)[0])[0][:, 0]); O2 += [{"run": q, "value": b, "explained by the clusters, %": 100 * e[b], "slid layers, %": 100 * e1[b]} for b in e]
        # real clusters, slid frames
        src = D.slid[1]; i = np.flatnonzero(good); c = np.arange(3); ls = s.nearest(D.T[src[i], c], D.P[src[i], c], D.S[src[i], c], C[q])[0][:, 0]; Ws = np.bincount(ls, w[i], k)
        # order
        N, Ns = F.next_counts(l[i], pl[i], k), F.next_counts(ls, pl[i], k); came = N.sum(0)
        for a in range(k):
            ch = np.where(np.arange(k) == a, 0, came); ch = ch / max(ch.sum(), 1); p, ps = N[a] / max(N[a].sum(), 1), Ns[a] / max(Ns[a].sum(), 1); O3 += [{"run": q, "cluster": a + 1, "next": b + 1, "times": int(N[a, b]), "share, %": 100 * p[b], "by how common it is, %": 100 * ch[b], "slid layers, %": 100 * ps[b]} for b in range(k) if b != a]
        # each cluster
        cnt = pd.DataFrame({"l": l[i], "w": w[i]})
        for a in range(k):
            m = i[l[i] == a]; ww = w[m] / w[m].sum(); med = lambda x: float(np.quantile(x[np.isfinite(x)], .5, weights=ww[np.isfinite(x)], method="inverted_cdf")) if np.isfinite(x).any() else np.nan; row = {"run": q, "cluster": a + 1, "share of frames, %": 100 * W[a], "slid frames that land here, %": 100 * Ws[a], "real / slid": W[a] / max(Ws[a], 1e-12), "frames": len(m), "players": len(np.unique(D.player[m])), "games, % of its weight": 100 * ww[fr.data.to_numpy()[m] == "games"].sum(), "speed, yd/s": med(z["speed"][m]), "acceleration, yd/s²": med(z["acceleration"][m]), "turning, °/s": med(z["turning_rate"][m]), "time in the play, s": med(z["frame"][m] / 10), "start piece, %": 100 * ww[z["start"][m]].sum(), "slow piece, %": 100 * ww[z["slow"][m]].sum(), "held, %": 100 * ww[D.T[m, 2] == F.HELD].sum(), "path bend, % lost": med(bend[D.T[m, 0] - 1]), "speed piece: level, % of max": med(level[D.T[m, 1] - 1]), "speed piece: change, % of max": med(change[D.T[m, 1] - 1]), "angle piece: amount, °": med(amount[D.T[m, 2] - 1]), "angle piece: slope, °/s": med(slope[D.T[m, 2] - 1]), **{f"{x} position": med(D.P[m, j]) for j, x in enumerate(G.LAYERS)}, **{f"{x} piece, s": med(np.exp(D.S[m, j]) / 10) for j, x in enumerate(G.LAYERS)}}
            for j, x in enumerate(G.LAYERS): t = np.bincount(D.T[m, j], ww, F.N_TYPES[j] + 1); o = np.argsort(-t)[:4]; row[f"{x} types"] = ", ".join(f"{'held' if j == 2 and u == F.HELD else u} ({100 * t[u]:.0f}%)" for u in o if t[u] >= .03); row[f"{x}: most common type, %"] = 100 * t.max(); u = int(t.argmax()); alls = np.bincount(D.T[i, j], w[i], F.N_TYPES[j] + 1)[u]; row[f"{x}: share of that type's frames in here, %"] = 100 * t.max() * W[a] / alls
            row["share of cut-off frames placed here, %"] = 100 * (l[off & ok] == a).mean(); O4.append(row)
        # where each group's frames are
        for name, col, mask in (("position", cell, good), ("route", fr.route.astype(str).to_numpy(), good & (D.position == "WR") & (fr.data == "games").to_numpy() & (z["frame"] <= B.throw.to_numpy()[pl])), ("drill", fr.drill.astype(str).to_numpy(), good & (fr.data == "combine").to_numpy())):
            t = pd.crosstab(col[mask], l[mask] + 1, normalize="index") * 100; n = pd.Series(col[mask]).value_counts()
            for g, x in t.iterrows():
                if n[g] >= LEAST and g not in ("", "NONE"): O5 += [{"run": q, "by": name, "group": g, "frames": int(n[g]), "cluster": int(c_), "share of its frames, %": y} for c_, y in x.items()]
        # jumps at cuts
        a = i[:-1][(i[1:] == i[:-1] + 1) & (pl[i[1:]] == pl[i[:-1]])]; b = a + 1; new = (D.P[b] < D.P[a]) | (D.T[b] != D.T[a]); d, dm = step(s, D.T, D.P, D.S, a, b), np.hypot(*(xy[q][b] - xy[q][a]).T); width = np.sqrt(((xy[q][i[::50]] - xy[q][i[::50]].mean(0)) ** 2).sum(1).mean()); none = ~new.any(1); ww = w[a]; med = lambda x, m: float(np.quantile(x[m], .5, weights=ww[m], method="inverted_cdf"))
        for name, m in [("no cut", none), ("any cut", ~none)] + [(f"{x} cut only", new[:, j] & (new.sum(1) == 1)) for j, x in enumerate(G.LAYERS)] + [("two or three layers cut", new.sum(1) > 1)]: O6.append({"run": q, "step": name, "steps": int(m.sum()), "full values: middle": med(d, m), "times a normal step": med(d, m) / med(d, none), "map: middle, % of the map's width": 100 * med(dm, m) / width, "map: times a normal step": med(dm, m) / max(med(dm, none), 1e-9), "goes to another cluster, %": 100 * np.average(l[a[m]] != l[b[m]], weights=ww[m])})
        say(f"{q} described")
    for t, n in ((O1, "noise"), (O2, "made_of"), (O3, "order"), (O4, "clusters"), (O5, "where"), (O6, "jumps")): save(t, n)
    inf = [{"layer": l, **i} for l, i in zip(G.LAYERS, SP["B9"].info)]; save(inf, "distances_kept"); save([{"runs": f"{a}, {b}", "same clusters (ARI)": ari(lab[a][good][::20], lab[b][good][::20])} for x, a in enumerate(F.RUNS) for b in F.RUNS[x + 1:]], "runs_compared")
    n = {"frames": D.n, "usable": int(D.use.sum()), "cut off, %": 100 * float((~D.use).mean()), **{f"cut off in {l}, %": 100 * float(O[:, j].mean()) for j, l in enumerate(G.LAYERS)}, "held, usable": int((D.use & (D.T[:, 2] == F.HELD)).sum()), "not placed": int((~ok).sum()), "fitting frames": len(D.fit), "per cell": int(D.cell), "plays with no usable frame, %": 100 * float((B.usable == 0).mean()), "usable frames per play: middle": float(B.usable.median()), "clusters": K, "LB frames": int((D.position == "LB").sum())}; (od / "facts.json").write_text(json.dumps(n, indent=1)); say("tables")


if __name__ == "__main__":
    main()
