"""Frame map, round 2, step 3: final clusters of both fixes, every frame placed, the tables and the pictures (LOG.md, 2026-12-23). Needs p1.framemap2_fit.

    .venv/bin/python -m p1.framemap2_final [sample]     -> out/reports/layers/frame_map_2/
    .venv/bin/python -m p1.framemap2_final pictures
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, TwoSlopeNorm

from . import framemap as F, framemap2 as M, framemap_fit as H, framemap_plots as Q, together as G
from .framemap2_cut import folder, old
from .framemap2_fit import CELLS, NEW, Data
from .framemap_final import LEAST, explained, step, type_facts
from .framemap_view import colors
from .speed_explore import INK, INK2, plt, save

N_JUMP, CHAIN = 4000, (6, 10, 11)


def when(D):
    """Where in the play every frame is: 0 = snap or first frame, 1 = last frame."""
    n = D.B.frames.to_numpy()[D.play]; return D.z["frame"] / np.maximum(n - 1, 1)


def middle(v, w): v = np.asarray(v, float); ok = np.isfinite(v); return float(np.quantile(v[ok], .5, weights=np.asarray(w)[ok], method="inverted_cdf")) if ok.any() else np.nan


def main(od, wk, small):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:4.0f} s  {s}", flush=True); D = Data(od, small); K = json.loads((wk / "clusters.json").read_text()); mp = np.load(wk / "maps.npz"); O1 = pd.read_parquet(old() / "work" / "frames_placed.parquet", columns=["cluster_B9", "map_x_B9", "map_y_B9"]); lab, xy, SP, CE = {"old": O1.cluster_B9.to_numpy().astype(int)}, {"old": O1[["map_x_B9", "map_y_B9"]].to_numpy()}, {}, {}; i = np.flatnonzero(D.ok); sv = {}
    for v in NEW:
        r = D.rows(v, 0, D.fit["new"]); s = SP[v] = D.space(v, r); C = H.fit(s.vectors(*r), K[v], 0, 20)[0]; l0 = s.nearest(*r, C)[0][:, 0]; C = CE[v] = C[F.by_size(l0, K[v])]; q = D.rows(v, 0, i); l = np.zeros(D.n, int); l[i] = s.nearest(*q, C)[0][:, 0] + 1; lab[v] = l; mi = mp[f"rows|{v}|0"]; X = s.vectors(*D.rows(v, 0, mi)); p = np.full((D.n, 2), np.nan, np.float32); p[i] = F.on_map(*s.nearest(*q, X, 5), mp[f"{v}|0"]); xy[v] = p; mr = D.rows(v, 0, mi); sv |= {f"{v}|fit_{k}": a for k, a in zip("TPS", r)} | {f"{v}|map_{k}": a for k, a in zip("TPS", mr)} | {f"{v}|map": mp[f"{v}|0"], f"{v}|centers": C}; say(f"{v} placed")
    z_ = np.load(old() / "model.npz"); SP["old"] = F.Space("B9", *(z_[f"fit_{k}"] for k in "TPS"), D.dist); CE["old"] = z_["centers|B9"]; np.savez(od / "model.npz", **sv); short = json.loads((folder()[0] / "too_short.json").read_text()); z, B, pl, O, good = D.z, D.B, D.play, D.O, D.good; W = when(D); C_ = M.so_far(D.P, D.S); last = B.off.to_numpy() + B.frames.to_numpy() - 1; end = C_[last][pl]
    f = pd.DataFrame({"data": B.data.to_numpy()[pl], "id": B.id.to_numpy()[pl], "player": D.player, "position": D.position, "route": B.route.to_numpy()[pl], "drill": B.drill.to_numpy()[pl], "frame": z["frame"], "place_in_play": W.astype(np.float32), "speed": z["speed"], "acceleration": z["acceleration"], "turning_rate": z["turning_rate"], "direction": z["direction"], "start": z["start"], "slow": z["slow"], "held": D.T[:, 2] == F.HELD, "used_before": D.used, "placed_afterward": ~D.ok})
    for j, l in enumerate(G.LAYERS): f[f"{l}_type"], f[f"{l}_so_far"], f[f"{l}_position"], f[f"{l}_frames"], f[f"{l}_cut_off"] = D.T[:, j], C_[:, j].astype(np.float32), D.V["fill"][1][:, j], np.exp(D.V["fill"][2][:, j]), O[:, j]; f[f"{l}_too_short"] = O[:, j] & (end[:, j] < (short[l] or 1e9))
    for v in (*NEW, "old"): f[f"cluster_{v}"], f[f"map_x_{v}"], f[f"map_y_{v}"] = lab[v].astype(np.int16), xy[v][:, 0], xy[v][:, 1]
    for c in ("data", "position", "route", "drill"): f[c] = f[c].astype("category")
    f.to_parquet(wk / "frames_placed.parquet", index=False); say("saved"); w = np.zeros(D.n)
    for c in CELLS: m = good & (D.cell == c); w[m] = 1 / m.sum() / 12
    # ---- how evenly the play is covered
    cover = []
    for name, i in (("all frames", np.flatnonzero(good)), ("old map", D.fit["old"]), ("new maps", D.fit["new"])):
        b = np.minimum((W[i] * 10).astype(int), 9); c = D.cell[i]; ww = 1 / pd.Series(c).map(pd.Series(c).value_counts()).to_numpy(); cover += [{"frames": name, "part of the play": f"{10 * k} to {10 * k + 10}%", "share, %": 100 * ww[b == k].sum() / ww.sum()} for k in range(10)]
    cv = pd.DataFrame(cover); cv.to_csv(od / "2_cover.csv", index=False, float_format="%.2f")
    # ---- clusters, order, where
    bend, level, change, amount, slope = type_facts(); i = np.flatnonzero(good); g = pl[i]; at = D.where(1, "all")[i]; c3 = np.arange(3); late = ~D.used; third = W >= 2 / 3; T1, T2, T3, T4 = [], [], [], []
    for v in (*NEW, "old"):
        k, s = len(CE[v]), SP[v]; l = lab[v] - 1; Vv = D.V[v]; ls = s.nearest(Vv[0][at, c3], Vv[1][at, c3], Vv[2][at, c3], CE[v])[0][:, 0]; Wr, Ws = np.bincount(l[i], w[i], k), np.bincount(ls, w[i], k); N, Ns = F.next_counts(l[i], g, k), F.next_counts(ls, g, k); came = N.sum(0)
        for a in range(k):
            ch = np.where(np.arange(k) == a, 0, came); T2 += [{"run": v, "cluster": a + 1, "next": b + 1, "times": int(N[a, b]), "share, %": 100 * N[a, b] / max(N[a].sum(), 1), "by how common it is, %": 100 * ch[b] / max(ch.sum(), 1), "slid layers, %": 100 * Ns[a, b] / max(Ns[a].sum(), 1)} for b in range(k) if b != a]; m = i[l[i] == a]; ww = w[m] / w[m].sum(); md = lambda x: middle(x[m], ww); av = lambda x: 100 * float(ww[x[m]].sum())
            row = {"run": v, "cluster": a + 1, "share of frames, %": 100 * Wr[a], "slid frames that land here, %": 100 * Ws[a], "real / slid": Wr[a] / max(Ws[a], 1e-12), "frames": len(m), "players": len(np.unique(D.player[m])), "games, %": av(np.char.startswith(D.cell, "games")), "recovered now, %": av(late), "last third of the play, %": av(third), "place in the play": md(W), "speed, yd/s": md(z["speed"]), "acceleration, yd/s²": md(z["acceleration"]), "turning, °/s": md(z["turning_rate"]), "time, s": md(z["frame"] / 10), "held, %": av(D.T[:, 2] == F.HELD), "path bend, % lost": middle(bend[D.T[m, 0] - 1], ww), "speed piece: change, % of max": middle(change[D.T[m, 1] - 1], ww), "angle piece: slope, °/s": middle(slope[D.T[m, 2] - 1], ww)}
            for j, x in enumerate(G.LAYERS): row[f"{x} so far, s"] = md(C_[:, j] / 10); row[f"{x} position"] = md(D.V["fill"][1][:, j]); row[f"{x} piece, s"] = md(np.exp(D.V["fill"][2][:, j]) / 10); row[f"{x} cut off, %"] = av(O[:, j]); t = np.bincount(D.T[m, j], ww, F.N_TYPES[j] + 1); o = np.argsort(-t)[:4]; row[f"{x} types"] = ", ".join(f"{'held' if j == 2 and u == F.HELD else u} ({100 * t[u]:.0f}%)" for u in o if t[u] >= .03)
            T1.append(row)
        for by, col, mask in (("position", (f.data.astype(str) + " " + f.position.astype(str)).to_numpy(), good), ("route", f.route.astype(str).to_numpy(), good & (D.cell == "gamesWR") & (z["frame"] <= B.throw.to_numpy()[pl])), ("drill", f.drill.astype(str).to_numpy(), good & (f.data == "combine").to_numpy())):
            t = pd.crosstab(col[mask], l[mask] + 1, normalize="index") * 100; n = pd.Series(col[mask]).value_counts(); T3 += [{"run": v, "by": by, "group": gg, "frames": int(n[gg]), "cluster": int(c), "share of its frames, %": y} for gg, x in t.iterrows() if n[gg] >= LEAST and gg not in ("", "NONE") for c, y in x.items()]
        # jumps, real and slid, random plays
        some = np.isin(pl, np.random.default_rng(93).permutation(np.unique(pl[good]))[:N_JUMP]) & good & (D.used if v == "old" else True); a0 = np.flatnonzero(some); a0 = a0[(a0 + 1 < D.n)]; a0 = a0[some[a0 + 1] & (pl[np.minimum(a0 + 1, D.n - 1)] == pl[a0])]
        for real, X in (("real", np.arange(D.n)[:, None].repeat(3, 1)), ("slid", D.where(1, "before" if v == "old" else "all"))):
            u, y = X[a0], X[a0 + 1]; flow = (y == u + 1).all(1); a, u, y = a0[flow], u[flow], y[flow]; pick = lambda e: (Vv[0][e, c3], Vv[1][e, c3], Vv[2][e, c3]); A, E = pick(u), pick(y); new = C_[y, c3] == 1; new[:, 2] |= (D.T[u[:, 2], 2] == F.HELD) != (D.T[y[:, 2], 2] == F.HELD); q = tuple(np.concatenate([p1, p2]) for p1, p2 in zip(A, E)); n = len(a); d = step(s, *q, np.arange(n), np.arange(n, 2 * n)); la, le = (s.nearest(*e, CE[v])[0][:, 0] for e in (A, E)); ww = w[a]; none = ~new.any(1); base = middle(d[none], ww[none])
            T4 += [{"run": v, "layers": real, "step": nm, "steps": int(m.sum()), "share of steps, %": 100 * ww[m].sum() / ww.sum(), "distance, full values": middle(d[m], ww[m]), "times a normal step": middle(d[m], ww[m]) / base, "goes to another cluster, %": 100 * np.average(la[m] != le[m], weights=ww[m])} for nm, m in [("no cut", none), ("any cut", ~none), *[(f"{x} cut only", new[:, j] & (new.sum(1) == 1)) for j, x in enumerate(G.LAYERS)], ("two or three layers cut", new.sum(1) > 1)] if m.any()]
        say(f"{v} described")
    sv_ = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f"); sv_(T1, "clusters"); sv_(T2, "order"); sv_(T3, "where"); sv_(T4, "2_jumps")
    # ---- slow, turn, go: the old clusters followed into the new ones
    ch, od_ = [], pd.DataFrame(T2)
    for v in NEW:
        to = [int(np.bincount(lab[v][good & D.used & (lab["old"] == c)], w[good & D.used & (lab["old"] == c)]).argmax()) for c in CHAIN]; hold = [100 * float(w[good & D.used & (lab["old"] == c) & (lab[v] == t)].sum() / w[good & D.used & (lab["old"] == c)].sum()) for c, t in zip(CHAIN, to)]
        for (a, b), (x, y) in zip(((0, 1), (1, 2)), ((to[0], to[1]), (to[1], to[2]))): e = od_[(od_.run == v) & (od_.cluster == x) & (od_.next == y)]; ch.append({"run": v, "old step": f"{CHAIN[a]} to {CHAIN[b]}", "new step": f"{x} to {y}", "old frames held, %": f"{hold[a]:.0f} and {hold[b]:.0f}", **(e[["times", "share, %", "slid layers, %"]].iloc[0].to_dict() if len(e) else {})})
        L = lab[v][i]; q = np.r_[False, (L[1:] != L[:-1]) & (g[1:] == g[:-1])]; e = q & (L == to[1]); ch.append({"run": v, "old step": "arrivals in 10", "new step": str(to[1]), "times": int(e.sum()), "in recovered frames, %": 100 * float(late[i][e].mean()), "recovered, all frames, %": 100 * float(late[i].mean())})
    sv_(ch, "2_slow_turn_go"); print(pd.DataFrame(ch).round(1).to_string())
    # ---- new ground: how far from the nearest used-before frame of other players
    nov, rng = [], np.random.default_rng(94)
    for v in NEW:
        s = SP[v]; A = np.isin(D.player, D.half[0]); base = np.flatnonzero(good & D.used & A); base = np.sort(np.concatenate([rng.permutation(base[D.cell[base] == c])[:1000] for c in CELLS])); X = s.vectors(*D.rows(v, 0, base)); d, ids = {}, {}
        for nm, m in (("before", D.used), ("recovered", ~D.used)): e = np.flatnonzero(good & ~A & m); e = np.sort(np.concatenate([rng.permutation(e[D.cell[e] == c])[:2000] for c in CELLS])); ids[nm] = e; d[nm] = s.nearest(*D.rows(v, 0, e), X)[1][:, 0]
        line = np.quantile(d["before"], .95); e = ids["recovered"]; far = d["recovered"] > line; row = {"run": v, "used before, over the line, %": 100 * (d["before"] > line).mean(), "recovered, over the line, %": 100 * far.mean()}
        for nm, m in (("far", far), ("near", ~far)): row |= {f"{nm}: speed, yd/s": np.nanmedian(z["speed"][e[m]]), f"{nm}: place in the play": np.median(W[e[m]]), f"{nm}: combine, %": 100 * np.mean(np.char.startswith(D.cell[e[m]], "combine")), **{f"{nm}: {x} so far, s": np.nanmedian(C_[e[m], j]) / 10 for j, x in enumerate(G.LAYERS)}, f"{nm}: slow piece, %": 100 * z["slow"][e[m]].mean()}
        cc = np.bincount(lab[v][e[far]], minlength=K[v] + 1) / max(far.sum(), 1); row["clusters of the far ones"] = ", ".join(f"{c} ({100 * cc[c]:.0f}%)" for c in np.argsort(-cc)[:4]); nov.append(row)
    sv_(nov, "2_new_ground"); print(pd.DataFrame(nov).T.round(2).to_string()); [D.where(1, p) for p in ("before", "recovered", "all")]; sh = D.shift; far_ = {p: float(np.median(M.apart(s_[:, 1], 0, np.maximum(k_, 1))[k_ >= 8])) for p, (s_, k_) in sh.items()}
    rng = np.random.default_rng([61, 1]); m_ = B.usable.to_numpy(); s1 = np.where(m_ > 1, 1 + np.floor(rng.random(len(B)) * np.maximum(m_ - 1, 1)), 0); O_ = {"old, inside the used part": float(np.median(M.apart(s1, 0, np.maximum(m_, 1))[m_ >= 8]))}
    (od / "facts.json").write_text(json.dumps({"frames": D.n, "in the build pool": int(D.ok.sum()), "used before": int((D.used & D.ok).sum()), "clusters": K, "slid by, frames: middle": far_ | O_, "cut-off pieces too short, %": {l: 100 * float(f[f"{l}_too_short"].to_numpy()[last][D.position[last] != "LB"].mean()) for l in G.LAYERS}, "frames in a too short piece, %": {l: 100 * float(w[f[f"{l}_too_short"].to_numpy()].sum()) for l in G.LAYERS} | {"any": 100 * float(w[f[[f"{l}_too_short" for l in G.LAYERS]].any(axis=1).to_numpy()].sum())}, "explained by k-means, real and slid": {v: [float(e_.explained[(e_.run == v) & (e_.clusters == K[v]) & ((e_.slid > 0) == s_)].mean()) for s_ in (False, True)] for e_ in [pd.read_csv(wk / "explained.csv")] for v in NEW}, "same clusters": {f"{a}, {b}": float(H.ari(lab[a][i][::20], lab[b][i][::20])) for a, b in (("count", "fill"), ("count", "old"), ("fill", "old"))}}, indent=1)); say("tables")


def colored(a):
    v, od, wk = a; d = pd.read_parquet(wk / "frames_placed.parquet"); d = d[(d.position != "LB") & ~d.placed_afterward]; x, y = d[f"map_x_{v}"].to_numpy(), d[f"map_y_{v}"].to_numpy(); c = d[f"cluster_{v}"].to_numpy(int); k = c.max(); ext = (x.min(), x.max(), y.min(), y.max()); ok = np.ones(len(d), bool); fig, ax = plt.subplots(3, 4, figsize=(17, 12.5), layout="constrained"); ax = ax.ravel(); i = np.random.default_rng(0).permutation(len(d))[:40000]; ax[0].scatter(x[i], y[i], s=2, c=np.array(colors(k))[c[i] - 1], lw=0); Q.bare(ax[0], "clusters (numbers = cluster)")
    for j in range(1, k + 1): m = c[i] == j; H_, xe, ye = np.histogram2d(x[i][m], y[i][m], bins=40, range=[ext[:2], ext[2:]]); p, q = np.unravel_index(H_.argmax(), H_.shape); ax[0].text(xe[p], ye[q], j, fontsize=11, fontweight="bold", ha="center", va="center", bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.8))
    def hexa(b, val, t, **kw): m = np.isfinite(val) & ok; h = b.hexbin(x[m], y[m], val[m], gridsize=75, extent=ext, mincnt=3, linewidths=0, **({"reduce_C_function": np.median} | kw)); fig.colorbar(h, ax=b, shrink=.7, **({"format": "%g"} if "norm" in kw and isinstance(kw["norm"], LogNorm) else {})); Q.bare(b, t)
    hexa(ax[1], 100. * ~d.used_before.to_numpy(), "recovered now, % of frames", reduce_C_function=np.mean, cmap=Q.BOTH, norm=TwoSlopeNorm(50, 0, 100)); hexa(ax[2], d.place_in_play.to_numpy(float), "place in the play (0 = snap, 1 = end)", cmap=Q.BLUE, vmin=0, vmax=1); hexa(ax[3], 100. * (d.data == "combine").to_numpy(), "combine, % of frames", reduce_C_function=np.mean, cmap=Q.BOTH, norm=TwoSlopeNorm(50, 0, 100)); hexa(ax[4], d.speed.to_numpy(float), "speed, yd/s", cmap=Q.BLUE, vmin=0, vmax=8); hexa(ax[5], d.turning_rate.to_numpy(float), "turning rate, °/s", cmap=Q.BLUE, vmin=0, vmax=200)
    for j, l in enumerate(G.LAYERS):
        if v == "count": hexa(ax[8 + j], d[f"{l}_so_far"].to_numpy(float) / 10, f"{l}: so far in the piece, s", cmap=Q.ONE[l], norm=LogNorm(.1, 5))
        else: hexa(ax[6 + j if j < 2 else 8], d[f"{l}_position"].to_numpy(float), f"{l}: position (estimated if cut off)", cmap=Q.ONE[l], vmin=0, vmax=1); hexa(ax[9 + j], d[f"{l}_frames"].to_numpy(float) / 10, f"{l}: length, s (estimated if cut off)", cmap=Q.ONE[l], norm=LogNorm(.3, 5))
    [b.axis("off") for b in ax if not b.has_data()]; fig.suptitle(f"{M.VERSIONS[v]}: every frame from the snap to the end, without LB. For looking only: gaps and distances can mislead"); save(fig, od / f"map_{v}.png", 80)


def pictures(a):
    od, wk, K = a; cv = pd.read_csv(od / "2_cover.csv"); fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    for n, c, st in (("all frames", "#a9a9a5", "--"), ("old map", "#eb6834", "-"), ("new maps", "#257de0", "-")): v = cv[cv.frames == n]["share, %"].to_numpy(); ax.plot(np.arange(5, 100, 10), v, st, color=c, lw=2.2, marker="o", ms=4, label={"all frames": "all frames", "old map": "used to build the old map", "new maps": "used to build the new maps"}[n])
    ax.set_ylim(0); ax.set_xticks(range(0, 101, 10)); ax.set_xlabel("how far into the play, %"); ax.set_ylabel("% of the frames"); ax.legend(frameon=False); ax.set_title("Which part of the play are the maps built on?", loc="left"); save(fig, od / "2_cover.png", 100)
    A, L = pd.read_csv(od / "1_type.csv"), pd.read_csv(od / "1_length.csv"); fig, ax = plt.subplots(3, 3, figsize=(15, 10), layout="constrained"); names = ["1-2", "3-5", "6-10", "11-15", "16-20", "21-30", "31+"]
    for j, l in enumerate(G.LAYERS):
        x = A[(A.layer == l) & (A.by == "frames so far")]; p = [names.index(g) for g in x.group]; b = ax[0, j]; b.plot(p, x["same or close, %"], "-o", color=Q.SHADE[l][0], label="same or close"); b.plot(p, x["luck, same or close, %"], "--", color=Q.SHADE[l][0], lw=1.2, label="luck"); b.plot(p, x["same type, %"], "-s", color=Q.SHADE[l][1], ms=4, label="same type"); b.plot(p, x["luck, same, %"], ":", color=Q.SHADE[l][1], lw=1.4, label="luck"); b.axhline(50, color=INK2, lw=.7); b.set_ylim(0, 100); b.set_title(l, loc="left"); b.legend(frameon=False, fontsize=8)
        for r, (col, t) in enumerate((("length: typical miss, factor", "length: typical miss (1.5 = half again)"), ("position at the end: typical miss", "position: typical miss")), 1):
            b = ax[r, j]
            for way, c, st in (("fill in", "#257de0", "-"), ("one typical length", "#7d7d79", "--"), ("cut-off length as real", "#eb6834", "-")): y = L[(L.layer == l) & (L.by == "frames so far") & (L.way == way)]; b.plot([names.index(g) for g in y.group], y[col], st, marker="o", ms=4, color=c, label=way)
            b.set_ylim(1 if r == 1 else 0, 3.2 if r == 1 else 1); j == 0 and (b.set_ylabel(t), b.legend(frameon=False, fontsize=8))
        for b in ax[:, j]: b.set_xticks(range(7), names)
        ax[2, j].set_xlabel("frames so far when it was cut short")
    ax[0, 0].set_ylabel("% of shortened pieces"); fig.suptitle("Finished pieces cut short on purpose: is the type right (top), and how far off are length and position?"); save(fig, od / "1_cut_short.png", 90)
    cu, ex = pd.read_csv(wk / "curves.csv"), pd.read_csv(wk / "explained.csv"); fig, ax = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
    for j, v in enumerate(NEW):
        for r, (t, c) in enumerate(((cu, "agree"), (ex, "explained"))): m = t[t.run == v].groupby(["slid", "clusters"])[c].mean().unstack(0); b = ax[r, j]; [b.plot(m.index, m[s], color="#a9a9a5", lw=1.4, label="layers slid (3 draws)" if s == 1 else None) for s in (1, 2, 3)]; b.plot(m.index, m[0], "-o", color="#257de0", ms=4, label="real"); b.axvline(K[v], color=INK2, ls=":", lw=.8); b.set_ylim(0, 1); r == 0 and (b.axhline(.8, color=INK2, lw=.8), b.set_title(M.VERSIONS[v], loc="left")); r and b.set_xlabel("number of clusters")
    ax[0, 0].set_ylabel("two halves of the players agree"); ax[1, 0].set_ylabel("share of differences explained"); ax[0, 0].legend(frameon=False); save(fig, od / "how_many_clusters.png", 90); Z = np.load(wk / "pca.npz"); fig, ax = plt.subplots(2, 2, figsize=(9.5, 8), layout="constrained", height_ratios=(1, 1.2)); rows = []
    for j, v in enumerate(NEW):
        e, L, nm = (Z[f"{v}|0|{x}"] for x in ("share", "loads", "names")); nm = [str(n).replace("position", "so far") if v == "count" else str(n) for n in nm]; b = ax[0, j]; b.bar(range(1, 11), 100 * e[:10], color="#257de0", width=.7); [b.plot(range(1, 11), 100 * Z[f"{v}|{s}|share"][:10], "_", color=INK, ms=11, label="slid" if s == 1 else None) for s in (1, 2, 3)]; b.set_title(M.VERSIONS[v], loc="left"); b.legend(frameon=False); b = ax[1, j]; b.imshow(100 * L[:, :4], cmap=Q.BLUE, vmin=0, vmax=100, aspect="auto"); b.set_yticks(range(len(nm)), nm); b.set_xticks(range(4), [f"part {q + 1}" for q in range(4)]); b.grid(False); [b.text(q, u, f"{100 * L[u, q]:.0f}", ha="center", va="center", fontsize=9, color="white" if L[u, q] > .55 else INK) for u in range(len(nm)) for q in range(4)]; rows += [{"run": v, "part": q + 1, "holds, %": 100 * e[q], "slid layers, %": 100 * np.mean([Z[f"{v}|{s}|share"][q] for s in (1, 2, 3)]), **{f"{x}, %": 100 * L[u, q] for u, x in enumerate(nm)}} for q in range(6)]
    ax[0, 0].set_ylabel("% of all differences it holds"); save(fig, od / "pca.png", 90); pd.DataFrame(rows).to_csv(od / "pca.csv", index=False, float_format="%.2f"); m = np.load(wk / "maps.npz"); mo = np.load(old() / "work" / "maps.npz"); fig, ax = plt.subplots(2, 3, figsize=(13, 8.4), layout="constrained")
    for j, v in enumerate((*NEW, "old")):
        for r in range(2): p = mo[f"B9|{r}"] if v == "old" else m[f"{v}|{r}"]; ax[r, j].scatter(*p.T, s=1.4, color="#7d7d79" if r else "#257de0", lw=0, alpha=.45); Q.bare(ax[r, j], f"{M.VERSIONS[v]}, {'layers slid' if r else 'real'}")
    save(fig, od / "maps_real_and_slid.png", 85)


def _do(a): a[0](a[1])


if __name__ == "__main__":
    warnings.simplefilter("ignore"); small = "sample" in sys.argv; od, wk = folder(small); od = wk if small else od
    if "pictures" not in sys.argv: main(od, wk, small)
    K = json.loads((wk / "clusters.json").read_text())
    with Pool(7) as pool: pool.map(_do, [(pictures, (od, wk, K)), *[(colored, (v, od, wk)) for v in NEW], *[(Q.moments, (v, wk, od, K[v])) for v in NEW], *[(Q.tables, (v, od, K[v])) for v in NEW]], chunksize=1)
