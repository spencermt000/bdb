"""Noise check and cross-player check of sliding K-core matching (rules in LOG.md, 2026-12-22). No grouping.

    .venv/bin/python -m p1.fixedlen_check run [--plays N]     # -> out/reports/fixedlen/check/ (subset: check/pilot/)
"""
import argparse
import time
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd

from . import cutnoise, data, fixedlen as X, fixedlen_align as G, fixedlen_an as A
from .common import load_config, out_dir
from .preprocess import prep_params

V_STOP = 1.0                                              # yd/s entering speed: below = "from a near stop"
MULTS = {"no noise": 0.0, "0.5x noise": 0.5, "1x noise": 1.0}
CONDS = {f"{w}, {n}": (f, m, True) for n, m in MULTS.items() for w, f in (("faster", 0.8), ("slower", 1.2))}
SIZE, SIZE_N = [-1, 1, 2, 4, np.inf], ["<1", "1-2", "2-4", ">=4"]
SPEED, SPEED_N = [-1, 2, 3, 5, 7, 99], ["<2", "2-3", "3-5", "5-7", ">=7"]
ROUTE, ROUTE_N = [-1, 3, 6, 10, 15, 999], ["0-3", "3-6", "6-10", "10-15", ">=15"]
WITHIN, KS, MIN_CAND, MIN_CELL = 1.0, (1, 10, 50), 50, 200
hit = lambda r: r <= 0.01 * G.N_RANDOM


# ================================================================ setup
def fit_scale(F, g):
    w = A.group_weights(g); sc = A.Scale(A.KSETS["K-core"]).fit(F.astype(float), w); Z = sc(F.astype(float))
    val, P = A.pca(A.moment(Z, G.SG, w)); return sc, val, P


def rep_setup(K, F, fold):
    use = K.ok.to_numpy() & (K.pos_group != "LB").to_numpy(); near = K.v_in.to_numpy() < V_STOP; g = K.pos_group.to_numpy(); S = {}
    L = ["## 1. Setup: Ks from a near stop in their own set", "", f"{(use & near).sum():,} of {use.sum():,} usable Ks ({near[use].mean():.1%}) are entered under {V_STOP:g} yd/s. "
         f"{K.first[use & near].mean():.0%} of them are the first K of a play; {(near & use & K.first).sum() / (use & K.first).sum():.0%} of first Ks are in the set.", ""]
    rows, load = [], []
    for nm, m in (("the rest", use & ~near), ("from a near stop", use & near)):
        sc, val, P = fit_scale(F[m], g[m]); S[nm] = sc; cv = A.cv_dims(F[m].astype(float), A.KSETS["K-core"], g[m], fold[m]).mean(0)
        rows.append({"set": nm, "Ks": f"{m.sum():,}", "SD of turn": f"{sc.sd[0]:.3f}", "SD of speed change": f"{sc.sd[4]:.3f}", "mean speed change, steps 1-4": " / ".join(f"{x:.2f}" for x in sc.mu[4:]),
                     "dimensions for 80 / 90 / 95%": " / ".join(f"{x:.1f}" for x in cv)})
        load += [{"set": nm, "dim": i + 1, "variance": G.pct(val[i] / val.sum()), "largest loadings": ", ".join(f"{G.CORE[j]} {P[j, i]:+.2f}" for j in np.argsort(-np.abs(P[:, i]))[:5] if abs(P[j, i]) > 0.15)} for i in range(4)]
    return L + [A.md(pd.DataFrame(rows), index=False), "", A.md(pd.DataFrame(load), index=False), ""], S


# ================================================================ 1. noise
def sizes(K, eff):
    """|net turn| and |net dlogv| over the noise threshold at the K's average speed."""
    v = K.v_avg.to_numpy()
    return np.abs(K.net_turn.to_numpy()) / np.interp(v, eff[:, 0], eff[:, 1]), np.abs(K.net_dlogv.to_numpy()) / np.interp(v, eff[:, 0], eff[:, 2])


def noise_ranks(D, m, sc):
    """Ranks of the rows m (all usable) against random Ks from the same rows. -> table, LB left out"""
    d = D["slide"]; z = lambda a: sc(a.astype(float).reshape(-1, 8)).reshape(a.shape); pl = d["K"].nfl_id.to_numpy()
    good = m & np.isfinite(d["pool"]).all(axis=(1, 2))
    r = G.tries_rank(sc(d["F"][m].astype(float)), pl[m], {c: z(d["part"][c][m]) for c in CONDS}, z(d["pool"][good]), pl[good])
    R = d["K"][m].reset_index(drop=True)
    for c in CONDS:
        R[c] = np.where(d["test"][c][m], r[c], np.nan)
    return R[R.pos_group != "LB"].reset_index(drop=True)


def found(d, n):
    """Share found, faster and slower averaged."""
    v = [hit(d[f"{w}, {n}"].dropna()).mean() for w in ("faster", "slower")]; return float(np.mean(v))


def grid(R, n, a, b):
    """Found share by two banded columns (rows a, columns b), and the number of Ks."""
    P = R.groupby([a, b], observed=False)[[a]].size().unstack(); H = pd.DataFrame({y: {x: found(g, n) if len(g) else np.nan for x, g in R[R[b] == y].groupby(a, observed=False)} for y in P.columns}).T
    return H.T.reindex(index=P.index, columns=P.columns), P


def spread_rule(H, N):
    """Mean spread across size bands (within a speed band) and across speed bands (within a size band)."""
    H = H.where(N >= MIN_CELL); sp = lambda ax: (H.max(axis=ax) - H.min(axis=ax))[H.notna().sum(axis=ax) >= 2].mean()
    a, b = sp(1), sp(0)
    return a, b, "size, not speed, is what matters" if a >= 2 * b else "speed matters more" if a <= b / 2 else "both matter"


def show(H, N):
    return pd.DataFrame({c: [f"{G.pct(H.loc[i, c], 0)} ({int(N.loc[i, c]):,})" if N.loc[i, c] >= 20 else "-" for i in H.index] for c in H.columns}, index=H.index)


def rep_noise(R, near, eff, S):
    L = ["## 2. Noise", "", "Found = the true partner is in the closest 1%, faster and slower replays averaged unless shown apart. Start moved 0-2 yd. Number of Ks in brackets.", ""]
    rows = []
    for c in CONDS:
        r = {"replay": c}
        for k in A.CLASSES:
            r[k] = G.pct(hit(R.loc[R["class"] == k, c].dropna()).mean())
        q = near[near[c].notna()]
        r["from a near stop"] = f"{G.pct(hit(q[c]).mean())} ({len(q):,})"; r["of these, first Ks"] = G.pct(q["first"].mean(), 0); rows.append(r)
    L += [A.md(pd.DataFrame(rows), index=False), ""]
    for n in ("1x noise", "0.5x noise"):
        t, s = sizes(R, eff[n]); Q = R.assign(turn=pd.cut(t, SIZE, labels=SIZE_N, right=False), dspd=pd.cut(s, SIZE, labels=SIZE_N, right=False), size=pd.cut(np.maximum(t, s), SIZE, labels=SIZE_N, right=False),
                                              speed=pd.cut(R.v_avg, SPEED, labels=SPEED_N, right=False), low_t=t < 1, low_s=s < 1, low=np.maximum(t, s) < 1)
        L += [f"### {n}", "", "Found by average speed (yd/s) and class:", "", A.md(show(*grid(Q, n, "speed", "class"))[A.CLASSES]), "",
              "Slower replays only:", "", A.md(pd.DataFrame({k: {b: G.pct(hit(g[f"slower, {n}"].dropna()).mean(), 0) for b, g in Q[Q["class"] == k].groupby("speed", observed=False)} for k in A.CLASSES})), "",
              "Found by size of turn (rows) and size of speed change (columns), as multiples of the threshold:", "", A.md(show(*grid(Q, n, "turn", "dspd"))), ""]
        H, N = grid(Q, n, "speed", "size"); a, b, v = spread_rule(H, N); alls = pd.Series({x: found(g, n) for x, g in Q.groupby("size", observed=False)}); usable = next((x for i, x in enumerate(SIZE_N) if (alls.iloc[i:] >= 0.5).all()), "none")
        L += ["Found by average speed (rows) and size, the larger of the two (columns):", "", A.md(show(H, N)), "", "All speeds: " + ", ".join(f"{x} {G.pct(y)}" for x, y in alls.items()) + ".", "",
              f"**Reading rule: {v}** (average spread across size bands {100 * a:.0f} points, across speed bands {100 * b:.0f} points). **Smallest usable size: {usable}.**", "",
              "Share of Ks below the threshold:", ""]
        rows = [{"Ks": k, "n": f"{len(g):,}", "turn below": G.pct(g.low_t.mean()), "speed change below": G.pct(g.low_s.mean()), "both below": G.pct(g.low.mean())} for k, g in [(k, Q[Q["class"] == k]) for k in A.CLASSES] + [("all", Q)]]
        L += [A.md(pd.DataFrame(rows), index=False), "", "Both below, by average speed:", "", A.md(Q.pivot_table(index="class", columns="speed", values="low", observed=False).reindex(A.CLASSES).map(lambda x: G.pct(x))), ""]
        S[n] = {"size": alls, "rule": v, "usable": usable, "a": a, "b": b, "H": H, "N": N}
    return L


# ================================================================ 2. cross-player
def nearest_window(dist, play):
    """For every item, the interval of query distances for which it is the nearest item of its play (rows sorted by play,
    distance), cut at WITHIN."""
    s = play[1:] == play[:-1]; mid = (dist[1:] + dist[:-1]) / 2
    lo = np.r_[-np.inf, np.where(s, mid, -np.inf)]; hi = np.r_[np.where(s, mid, np.inf), np.inf]
    return np.maximum(lo, dist - WITHIN), np.minimum(hi, dist + WITHIN)


def cross(Z, pool, dist, play, player, label, kmax=max(KS), chunk=150, threads=6):
    """Items sorted by play, distance. -> neighbours (n, method, kmax) as item numbers (-1 = none), candidates per query
    and same-label candidates per query. Methods: 0 = snap-only (try 0 of `pool`), 1 = best of all tries but the first."""
    lo, hi = nearest_window(dist, play); o = np.argsort(dist, kind="stable"); sd = dist[o]; n = len(Z)
    NN = np.full((n, 2, kmax), -1); cand, same = np.zeros(n, int), np.zeros(n, int); k = pool.shape[1]

    def one(a):
        q = o[a:a + chunk]; c = o[np.searchsorted(sd, dist[q].min() - WITHIN): np.searchsorted(sd, dist[q].max() + WITHIN, "right")]
        ok = (dist[q][:, None] >= lo[c]) & (dist[q][:, None] < hi[c]) & (player[q][:, None] != player[c])
        cand[q] = ok.sum(1); same[q] = (ok & (label[q][:, None] == label[c])).sum(1)
        D = A.dist2(Z[q], pool[c].reshape(-1, pool.shape[2]), G.SG).reshape(len(q), len(c), k)
        for j, E in enumerate((D[:, :, 0], D[:, :, 1:].min(2))):
            E = np.where(ok, E, np.inf); m = min(kmax, len(c)); i = np.argpartition(E, m - 1, axis=1)[:, :m]; e = np.take_along_axis(E, i, 1); s = np.argsort(e, 1)
            NN[q, j, :m] = np.where(np.isfinite(np.take_along_axis(e, s, 1)), c[np.take_along_axis(i, s, 1)], -1)
    with ThreadPool(threads) as tp:
        tp.map(one, range(0, n, chunk))
    return NN, cand, same


def boot_mean(x, player, seed=0, n=2000):
    """Mean of x and its 95% interval, resampling players."""
    u, i = np.unique(player, return_inverse=True); a, b = np.bincount(i, x), np.bincount(i)
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), n)
    return x.mean(), *np.quantile((w @ a) / (w @ b), [0.025, 0.975])


def cross_table(K, Z, pool, units, main=True):
    """One row per query with share, chance for every k and method; the item table; the neighbours."""
    m = (K.pos_group == "WR") & K.ok & (K.v_in >= V_STOP) & np.isfinite(pool).all(axis=(1, 2)); u = units.set_index("unit_id")
    route = K.id.map(u.route_ran); m &= route.notna()
    if main:
        m &= (K.u1 <= K.id.map(u.pass_fi - u.snap_fi)).to_numpy()
    T = K[m].assign(route=route[m]); o = np.lexsort((T.dist, T.id)); T = T.iloc[o]; i = T.index.to_numpy(); T = T.reset_index(drop=True); lab = pd.factorize(T.route)[0]
    P = np.concatenate([Z[i][:, None], pool[i]], 1).astype(np.float32)                                      # try 0 = the item itself
    NN, cand, same = cross(Z[i].astype(np.float32), P, T.dist.to_numpy(), T.id.to_numpy(), T.nfl_id.to_numpy(), lab)
    use = cand >= MIN_CAND; T["chance"] = same / np.maximum(cand, 1); T["cand"] = cand
    for j, mt in enumerate(("snap", "slide")):
        for k in KS:
            T[f"{mt}{k}"] = share(lab, NN[:, j, :k])
    return T, NN, lab, use


def share(lab, nn):
    return ((lab[nn] == lab[:, None]) & (nn >= 0)).sum(1) / np.maximum((nn >= 0).sum(1), 1)


def null_check(T, NN, use, reps=20, seed=0):
    """share - chance for the 10 closest after shuffling the route labels across plays, on up to 1,500 queries.
    -> (reps, 2): snap-only, sliding"""
    rng = np.random.default_rng(seed); plays, pi = np.unique(T.id, return_inverse=True); lab0 = pd.factorize(T.groupby("id").route.first().reindex(plays))[0]; out = []
    lo, hi = nearest_window(T.dist.to_numpy(), T.id.to_numpy()); d = T.dist.to_numpy(); pl = T.nfl_id.to_numpy(); q = rng.choice(np.flatnonzero(use), min(1500, use.sum()), replace=False)
    ok = (d[q][:, None] >= lo) & (d[q][:, None] < hi) & (pl[q][:, None] != pl)
    for _ in range(reps):
        lab = rng.permutation(lab0)[pi]; same = lab[q][:, None] == lab
        out.append([(share_at(lab, NN[q, j, :10], q) - (ok & same).sum(1) / ok.sum(1)).mean() for j in (0, 1)])
    return np.array(out)


def share_at(lab, nn, q):
    return (lab[nn] == lab[q][:, None]).mean(1)


def summarise(T):
    """share, chance, share - chance and the paired difference with 95% intervals, k = 10."""
    p = T.nfl_id.to_numpy(); c = T.chance.to_numpy(); a, b = T.snap10.to_numpy(), T.slide10.to_numpy()
    return {"chance": c.mean(), "snap": a.mean(), "slide": b.mean(), "snap_gain": boot_mean(a - c, p), "slide_gain": boot_mean(b - c, p), "diff": boot_mean(b - a, p)}


def rep_cross(K, Z, pool, units, S):
    f = lambda t, d=1: f"{100 * t[0]:+.{d}f} ({100 * t[1]:+.{d}f} to {100 * t[2]:+.{d}f})"
    L = ["## 3. Cross-player: do matches share the route?", ""]; M = {}
    for nm, main in (("to the throw", True), ("whole play", False)):
        T, NN, lab, use = cross_table(K, Z, pool, units, main); M[nm] = (T[use].reset_index(drop=True), T, NN, use)
    T, T0, NN, use = M["to the throw"]; s = summarise(T); S["cross"] = s
    yes = {m: s[f"{m}_gain"][1] > 0 for m in ("snap", "slide")}; d = s["diff"]
    L += [f"{len(T):,} WR Ks from {T.nfl_id.nunique()} players and {T.id.nunique():,} plays; median {T.cand.median():.0f} candidate plays per K. {(~use).sum():,} Ks had under {MIN_CAND} candidates and were dropped.", "",
          f"**More than chance? Snap-only: {'yes' if yes['snap'] else 'not shown'}. Sliding: {'yes' if yes['slide'] else 'not shown'}. Sliding vs. snap-only: {'better' if d[1] > 0 else 'worse' if d[2] < 0 else 'no difference shown'}** "
          f"(paired difference {f(d, 2)} points).", ""]
    rows = []
    for nm, (t, *_ ) in M.items():
        for k in KS:
            c = t.chance.to_numpy(); p = t.nfl_id.to_numpy(); a, b = t[f"snap{k}"].to_numpy(), t[f"slide{k}"].to_numpy()
            rows.append({"Ks": nm, "closest": k, "chance": G.pct(c.mean()), "snap-only": G.pct(a.mean()), "sliding": G.pct(b.mean()), "snap-only - chance": f(boot_mean(a - c, p)), "sliding - chance": f(boot_mean(b - c, p)),
                         "sliding - snap-only": f(boot_mean(b - a, p), 2), "lift, sliding": f"{b.mean() / c.mean():.2f}"})
    z = null_check(T0, NN, use); L += [A.md(pd.DataFrame(rows), index=False), "", f"Null check (labels shuffled across plays, 20 times): share - chance {100 * z[:, 0].mean():+.2f} points snap-only, {100 * z[:, 1].mean():+.2f} sliding "
                                      f"(range {100 * z.min():+.2f} to {100 * z.max():+.2f}).", ""]
    T["band"] = pd.cut(T.dist, ROUTE, labels=ROUTE_N, right=False); S["wr"] = T
    for col, nm in (("class", "class"), ("band", "yards into the route"), ("route", "route")):
        rows = []
        for x, g in T.groupby(col, observed=True):
            if len(g) >= 100:
                r = summarise(g); rows.append({nm: x, "Ks": f"{len(g):,}", "chance": G.pct(r["chance"]), "snap-only": G.pct(r["snap"]), "sliding": G.pct(r["slide"]), "sliding - chance": f(r["slide_gain"]), "sliding - snap-only": f(r["diff"]), "lift, sliding": f"{r['slide'] / r['chance']:.2f}"})
        L += [f"By {nm} (10 closest, to the throw):", "", A.md(pd.DataFrame(rows), index=False), ""]
    g = T.pivot_table(index="class", columns="band", values=["slide10", "chance"], observed=True); n = T.pivot_table(index="class", columns="band", values="id", aggfunc="size", observed=True)
    L += ["Sliding share / chance (lift), by class and yards into the route:", "", A.md(pd.DataFrame({b: {k: f"{g['slide10'].loc[k, b] / g['chance'].loc[k, b]:.2f} ({int(n.loc[k, b]):,})" if n.loc[k, b] >= 100 else "-" for k in A.CLASSES} for b in ROUTE_N})), ""]
    return L


# ================================================================ figure and run
def draw(S, path):
    plt, _ = A._plt(); fig, axs = plt.subplots(1, 2, figsize=(12, 4)); ax = axs[0]
    for n, col, off in (("0.5x noise", "#257de0", 0.12), ("1x noise", "#f47230", -0.12)):
        for i, (x, v) in enumerate(S[n]["size"].items()):
            y = -i + off; ax.plot([0, 100 * v], [y, y], color=A.GRID, lw=2, zorder=1); ax.plot(100 * v, y, "o", ms=9, color=col, mec=A.SURF, label=n if i == 0 else None); ax.annotate(f"{100 * v:.0f}%", (100 * v, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=A.INK2)
    ax.set_yticks([-i for i in range(4)], [f"{x} x threshold" for x in SIZE_N]); ax.set_xlim(0, 110); ax.set_xlabel("Found on the replay, % of Ks"); ax.set_title("Noise: larger movements are found again", loc="left", fontsize=10); ax.legend(frameon=False, loc="upper right")
    ax = axs[1]; T = S["wr"]; g = T.groupby("band", observed=True)[["chance", "snap10", "slide10"]].mean() * 100
    for c, col, lab in (("chance", "#8a8984", "Chance"), ("snap10", "#257de0", "Snap-only"), ("slide10", "#f47230", "Sliding")):
        ax.plot(range(len(g)), g[c], "-o", lw=2, ms=8, color=col, mec=A.SURF, label=lab)
    ax.set_xticks(range(len(g)), g.index); ax.set_ylim(0, None); ax.set_xlabel("Yards into the route"); ax.set_ylabel("Same route, % of 10 closest"); ax.set_title("WR: matches from other players on the same route", loc="left", fontsize=10); ax.legend(frameon=False); ax.grid(axis="y", color=A.GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def thresholds(cfg, workers):
    nm = cutnoise.noise_model(cfg)
    with Pool(workers) as pool:
        return {n: X.effort_thresholds(dict(nm, sd=nm["sd"] * m), prep_params(cfg), pool=pool)["dist"] for n, m in MULTS.items() if m}


def run(cfg, plays, workers):
    od = out_dir(cfg, "reports", "fixedlen", "check", *(["pilot"] if plays else [])); t0 = time.time(); say = lambda s: print(f"{time.time() - t0:6.0f} s  {s}", flush=True)
    lev, cuts = G.levels(cfg); units = cutnoise.real_units(cfg, cutnoise.N_REAL_PER_PLAYER)
    if plays:
        units = units[units.unit_id.isin(np.random.default_rng(0).permutation(np.sort(units.unit_id))[:plays])]
    trs = data.game_trajectories(units, cfg, pre_snap=True); X.assert_dev(trs); fold = {t["nfl_id"]: t["split"] for t in trs}
    eff = thresholds(cfg, workers); say("thresholds")
    D = G.build(trs, cfg, lev, workers, ["slide"], CONDS); say("windows built"); d = D["slide"]; K = d["K"]; K["class"] = G.classes(d["F"], cuts); K["first"] = ~K.id.duplicated()
    setup, sc = rep_setup(K, d["F"], K.nfl_id.map(fold).to_numpy()); say("scaling")
    use, near = K.ok.to_numpy(), K.v_in.to_numpy() < V_STOP; S = {}
    R = noise_ranks(D, use & ~near, sc["the rest"]); N = noise_ranks(D, use & near, sc["from a near stop"]); say("ranked")
    noise = rep_noise(R, N, eff, S); a = sc["the rest"]; Z = a(d["F"].astype(float)); pool = a(d["pool"].astype(float).reshape(-1, 8)).reshape(d["pool"].shape)
    xp = rep_cross(K, Z, pool, units, S); say("cross-player"); draw(S, od / "check.png")
    e = pd.DataFrame({"speed yd/s": eff["1x noise"][:, 0], **{f"{n}: {w}": (np.rad2deg(x[:, i]) if i == 1 else x[:, i]) for n, x in eff.items() for i, w in ((1, "net turn, deg"), (2, "net dlogv"))}})
    L = ["# Noise check and cross-player check: distance version, K-core, sliding matches", "", f"{D['plays']:,} plays, development players only. Rules and settings: LOG.md, 2026-12-22.", "", "<!-- SUMMARY -->", "", "![check](check.png)", "",
         *setup, *noise, *xp, "## 4. Noise thresholds", "", A.md(e, ".3g", False), "", f"Run time {time.time() - t0:.0f} s.", ""]
    (od / "report.md").write_text("\n".join(L))
    if not plays:
        R.to_parquet(od / "noise_ranks.parquet", index=False); S["wr"].to_parquet(od / "wr_matches.parquet", index=False)
    say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["run"]); ap.add_argument("--plays", type=int); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    run(load_config(), a.plays, a.workers)
