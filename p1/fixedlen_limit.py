"""Upper limit on sideways tracking noise from 40-yd sprints, and a look at turning Ks (rules in LOG.md, 2026-12-22).

    .venv/bin/python -m p1.fixedlen_limit run     # -> out/reports/fixedlen/limit/
"""
import argparse
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, data, fixedlen as X, fixedlen_align as G, fixedlen_an as A
from .common import load_config, out_dir
from .preprocess import DEFAULTS, prep_params, smooth

V_START, TOP, MIN_N = 3.0, 0.97, 20
LENS, MAIN_LEN, LAGS = (5, 10, 20), 10, (1, 2, 3, 5, 8)
VB, VB_N = [3, 5, 7, 9, 99], ["3-5", "5-7", "7-9", ">=9"]
TB, TB_N = [-1, 2, 3, 5, 7, 99], ["<2", "2-3", "3-5", "5-7", ">=7"]
SRC = ["sprint", "rounding only", "0.5x model", "1x model"]
MULT = {"rounding only": 0.0, "0.5x model": 0.5, "1x model": 1.0}
DRAWS, DRILL_GRID, MIN_WIN = 5, 1 / 30, 200


# ================================================================ 1. sprints
def used_part(x, y, p, v0=V_START):
    """(first, last) frame of the part between the start and the slowing down, and the S1 speed; None if too short."""
    _, _, vx, vy, *_ = smooth(x, y, p=dict(DEFAULTS, **(p or {}))); v = np.hypot(vx, vy); a = np.flatnonzero(v >= v0); b = np.flatnonzero(v >= TOP * v.max())
    return (int(a[0]), int(b[-1]), v) if len(a) and b[-1] - a[0] + 1 >= MIN_N else None


def line(P):
    """Perpendicular least-squares line. -> progress along it, signed drift from it (left of the running direction > 0)"""
    c = P - P.mean(0); d = np.linalg.svd(c, full_matrices=False)[2][0]; d = d * np.sign(d @ (P[-1] - P[0]))
    return c @ d, c @ np.array([-d[1], d[0]]), d


def lagged(e, lags=LAGS):
    """(len(e), 3 * lags): e[i] * e[i + lag], then e[i]^2 and e[i + lag]^2 of the same pairs; NaN past the end"""
    return np.stack([np.r_[z(e[:-k], e[k:]), np.full(k, np.nan)] for z in (lambda a, b: a * b, lambda a, b: a * a, lambda a, b: b * b) for k in lags], 1)


def carry(sums):
    """Correlation per lag from the summed columns of `lagged`: each pair is scaled by its own two frames' sizes, so a
    drift that grows along the sprint cannot push it past 1."""
    c, a, b = np.reshape(sums, (3, -1)); return c / np.sqrt(a * b)


def window_ss(P, n):
    """Residual sum of squares / (n - 2) of a line refitted to each run of n frames."""
    W = np.lib.stride_tricks.sliding_window_view(P, n, axis=0).transpose(0, 2, 1); W = W - W.mean(1, keepdims=True)
    return np.linalg.eigvalsh(np.einsum("wij,wik->wjk", W, W))[:, 0].clip(0) / (n - 2)


def turns(x, y, a, b, p):
    """Net turn and average speed of every sliding 2-yd window that lies between frames a and b (the K pipeline)."""
    tr = {"kind": "drill", "id": 0, "x": x, "y": y}; T = X.track(tr, p); i0 = len(x) - len(T.f); run = np.r_[0, np.cumsum(T.ds)]; out = []
    for c in G.curves(T):
        s = G.starts(c, "slide", None)
        if len(s):
            W = G.windows(T, c, s); u0, u1 = W["u0"], W["u1"]; k = (u0 + i0 >= a) & (u1 + i0 <= b); i = np.arange(len(run))
            out.append(np.c_[W["F"][:, :X.M].sum(1) * G.STEP, (np.interp(u1, i, run) - np.interp(u0, i, run)) / (u1 - u0) / X.DEFAULTS["dt"]][k])
    return np.concatenate(out) if out else np.zeros((0, 2))


_G = {}


def _init(p, nm, v0):
    _G.update(p=p, nm=nm, v0=v0)


def w_sprint(tr):
    """-> {source: {frames, windows, turns}} for one sprint; None if the used part is too short"""
    p = _G["p"]; x, y = tr["x"], tr["y"]; u = used_part(x, y, p, _G["v0"])
    if u is None:
        return None
    a, b, v = u; P = np.c_[x, y]; sl = slice(a, b + 1); n = b - a + 1; s, e, d = line(P[sl]); mean = P[sl].mean(0)
    base = mean + ((P - mean) @ d)[:, None] * d                               # every frame on his own line
    rng = np.random.default_rng([11, tr["id"]]); q = lambda z: np.round(z / DRILL_GRID) * DRILL_GRID
    runs = [("sprint", P)]
    for _ in range(DRAWS):
        N = np.c_[cutnoise.ar_noise(len(x), _G["nm"], 1.0, rng), cutnoise.ar_noise(len(x), _G["nm"], 1.0, rng)]; off = rng.uniform(0, DRILL_GRID, 2)
        runs += [(k, q(base + off + m * N)) for k, m in MULT.items()]
    out = {k: {"frames": [], "win": {w: [] for w in LENS}, "turn": []} for k in SRC}; vs = v[sl]
    for k, Q in runs:
        e = line(Q[sl])[1] * np.sqrt(n / (n - 2)); out[k]["frames"].append(np.c_[vs, e ** 2, lagged(e)])
        for w in LENS:
            out[k]["win"][w].append(np.c_[np.lib.stride_tricks.sliding_window_view(vs, w).mean(1), window_ss(Q[sl], w)])
        out[k]["turn"].append(turns(Q[:, 0], Q[:, 1], a, b, p))
    return {"nfl_id": tr["nfl_id"], "n": n, "len": s[-1] - s[0], "top": v.max(), **{k: {"frames": np.concatenate(o["frames"]), "win": {w: np.concatenate(z) for w, z in o["win"].items()}, "turn": np.concatenate(o["turn"])} for k, o in out.items()}}


def stack(res, get):
    """Rows of get(result) over all sprints with a player index."""
    Z = [get(r) for r in res]; return np.concatenate(Z), np.repeat(np.unique([r["nfl_id"] for r in res], return_inverse=True)[1], [len(z) for z in Z])


def band_sums(res, get, col=1):
    """(bands + all, players, 2): sum of the column and count, per speed band"""
    Z, p = stack(res, get); n = len({r["nfl_id"] for r in res}); out = []
    for lo, hi in list(zip(VB[:-1], VB[1:])) + [(VB[0], VB[-1])]:
        m = (Z[:, 0] >= lo) & (Z[:, 0] < hi) & np.isfinite(Z[:, col]); out.append(np.c_[np.bincount(p[m], Z[m, col], n), np.bincount(p[m], minlength=n)])
    return np.array(out)


def limit(S, seed=0, boots=2000):
    """S: source -> band_sums of squared drift. -> multiple of the 1x model per band, with 95% intervals"""
    n = S["sprint"].shape[1]; w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), boots).T
    def m(W):
        v = {k: (S[k][:, :, 0] @ W) / (S[k][:, :, 1] @ W) for k in ("sprint", "rounding only", "1x model")}
        return np.sqrt(np.maximum(v["sprint"] - v["rounding only"], 0) / (v["1x model"] - v["rounding only"]))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                      # a band with no windows gives NaN
        return m(np.ones((n, 1)))[:, 0], np.nanquantile(m(w), [0.025, 0.975], axis=1).T


def verdict(ci, n):
    hi = ci[:-1, 1][n[:-1] >= MIN_WIN]                                       # bands only, not "all"
    if (hi < 0.5).all():
        return "both 1x and 0.5x are too large for running"
    return "1x is too large for running; 0.5x is not ruled out in every band" if (hi < 1).all() else "no general statement: 1x is not ruled out in every band"


def sd_table(res, get):
    S = {k: band_sums(res, lambda r: get(r[k])) for k in SRC}; m, ci = limit(S); n = S["sprint"][:, :, 1].sum(1)
    sd = {k: np.sqrt(S[k][:, :, 0].sum(1) / np.maximum(S[k][:, :, 1].sum(1), 1)) for k in SRC}
    T = pd.DataFrame([{"speed yd/s": b, "n": f"{int(n[i]):,}", **{k: f"{sd[k][i]:.4f}" for k in SRC}, "limit, x 1x model": f"{m[i]:.2f} ({ci[i][0]:.2f} to {ci[i][1]:.2f})"}
                      for i, b in enumerate(VB_N + ["all"]) if n[i] >= 50])
    return T, m, ci, n


def rep_sprints(res, res5, total, S):
    n = [r["n"] for r in res]
    L = ["## 1. Noise limit from 40-yard sprints", "", f"{len(res)} of {total} sprints used, {len({r['nfl_id'] for r in res})} players. Used part: median {np.median(n):.0f} frames and {np.median([r['len'] for r in res]):.0f} yd; median top speed {np.median([r['top'] for r in res]):.1f} yd/s.", "",
         "All sizes are SDs of sideways drift in yards. \"Limit\" = the multiple of the 1x noise model that would give the sprint's drift, after taking out rounding.", ""]
    for w in (MAIN_LEN, 5, 20):
        T, m, ci, k = sd_table(res, lambda r: r["win"][w]); L += [f"### Line refitted to every {w} frames ({(w - 1) / 10:.1f} s)" + (" (main)" if w == MAIN_LEN else ""), "", A.md(T, index=False), ""]
        if w == MAIN_LEN:
            S.update(m=m, ci=ci, verdict=verdict(ci, k)); L += [f"**By the rule fixed in advance: {S['verdict']}.**", ""]
    T, S["m_all"], S["ci_all"], _ = sd_table(res, lambda r: r["frames"]); L += ["### One line for the whole sprint", "", "Includes slow curving and sway over the full run.", "", A.md(T, index=False), ""]
    T = sd_table(res5, lambda r: r["win"][MAIN_LEN])[0]; L += [f"### Check: sprint used from 5 yd/s on, {MAIN_LEN} frames", "", A.md(T, index=False), ""]
    L += ["### How drift carries over from frame to frame", "", "Correlation of drift with drift 1, 2, 3, 5 and 8 frames later (whole-sprint line).", ""]; rows = []; S["acf"] = {}
    B = {k: np.array([band_sums(res, lambda r: r[k]["frames"], 2 + j).sum(1) for j in range(3 * len(LAGS))]) for k in SRC}
    for i, b in enumerate(VB_N + ["all"]):
        for k in SRC:
            c = B[k][:, i]; r = np.where(c[:len(LAGS), 1] >= 50, carry(c[:, 0]), np.nan)
            rows.append({"speed yd/s": b, "source": k, **{f"{g} frames": "-" if np.isnan(q) else f"{q:.2f}" for g, q in zip(LAGS, r)}}); S["acf"][(b, k)] = r
    L += [A.md(pd.DataFrame(rows), index=False), "", "### What it does to a K", "", "95th percentile of |net turn| in degrees over 2-yd windows, through the same smoothing and steps as K. A perfectly straight run would give 0.", ""]; rows = []
    Z = {k: np.concatenate([r[k]["turn"] for r in res]) for k in SRC}; S["turn"] = {}
    for b, lo, hi in zip(VB_N, VB[:-1], VB[1:]):
        r = {k: np.abs(z[(z[:, 1] >= lo) & (z[:, 1] < hi), 0]) for k, z in Z.items()}
        if len(r["sprint"]) >= 50:
            q = {k: np.rad2deg(np.quantile(v, 0.95)) for k, v in r.items()}; S["turn"][b] = q; rows.append({"speed yd/s": b, "sprint windows": f"{len(r['sprint']):,}", **{k: f"{v:.1f}" for k, v in q.items()}})
    return L + [A.md(pd.DataFrame(rows), index=False), "", "![sprints](sprints.png)", ""]


# ================================================================ 2. turning Ks
def w_turn(tr):
    T = X.track(tr, _G["p"]); return (tr["id"], tr["pos_group"], 0.0 if T is None else float(np.abs(T.turn[T.s0:]).sum()))


def load_ks(cfg):
    t = pd.read_parquet(out_dir(cfg, "data") / "fixedlen_dist.parquet", columns=["kind", "id", "pos_group", "still", "mostly_filled", "class", "speed_in", "speed_out", "speed_avg", "abs_turn", "total_turn", "net_turn", "net_dlogv", "u0", "u1", "sec", "k_num"])
    t = t[t.kind == "game"].copy(); t["band"] = pd.cut(t.speed_avg, TB, labels=TB_N, right=False); t["a_side"] = t.speed_avg * t.total_turn / t.sec
    t["set"] = np.select([t.still, t.mostly_filled, t.speed_in < 1], ["Still rows", "left-out Ks", "near-stop Ks"], "main"); return t


def rep_turning(t, tot, S):
    k = t[(t.set == "main") & (t["class"] == "turning")]; order = A.GROUPS + ["LB"]; ns = t[(t.set == "near-stop Ks") & (t["class"] == "turning")]; allt = tot.turn.sum(); by = tot.groupby("pos_group").turn.sum()
    C = pd.crosstab(k.pos_group, k.band, dropna=False).reindex(order); main = t[t.set == "main"].groupby("pos_group").size().reindex(order); held = k.groupby("pos_group").abs_turn.sum().reindex(order) / by.reindex(order)
    T = C.assign(all=C.sum(axis=1)); T.loc["ALL"] = T.sum(); T = T.map(lambda v: f"{int(v):,}"); T["share of his Ks"] = [G.pct(v) for v in np.r_[C.sum(axis=1) / main, len(k) / main.sum()]]; T["share of all turning"] = [G.pct(v) for v in np.r_[held, k.abs_turn.sum() / allt]]; T["near-stop turning Ks"] = [f"{v:,}" for v in [*(ns.pos_group == g for g in order)] for v in [int(v.sum())]] + [f"{len(ns):,}"]
    L = ["## 2. Turning Ks", "", f"{len(k):,} turning Ks (entering speed 1 yd/s or more). Counts by position and average speed (yd/s):", "", A.md(T), "", "Where all turning after the snap sits:", ""]; rows = []; m = t[t.set == "main"]
    for c in A.CLASSES:
        g = m[m["class"] == c]; rows.append((f"{c} Ks", len(g), g.abs_turn.sum()))
    for c in ("near-stop Ks", "left-out Ks", "Still rows"):
        g = t[t.set == c]; rows.append((c, len(g), g.abs_turn.sum()))
    rows.append(("leftovers", np.nan, allt - sum(r[2] for r in rows))); S["where"] = {r[0]: r[2] / allt for r in rows}
    L += [A.md(pd.DataFrame([{"in": a, "number": "-" if np.isnan(n) else f"{int(n):,}", "share of all turning": G.pct(v / allt)} for a, n, v in rows]), index=False), "", "Turning held by each class, by average speed (share of the turning in the main set at that speed), and the turning Ks' share of the Ks:", ""]
    P = m.pivot_table(index="class", columns="band", values="abs_turn", aggfunc="sum", observed=False).reindex(A.CLASSES); P = (P / P.sum()).map(lambda v: G.pct(v, 0)); P.loc["turning Ks, share of Ks"] = [G.pct((g["class"] == "turning").mean(), 1) for _, g in m.groupby("band", observed=False)]
    return L + [A.md(P), ""]


def picks(t, seed=0, n=10):
    rng = np.random.default_rng(seed); k = t[(t.set == "main") & (t["class"] == "turning")]; out = []
    for b in TB_N:
        g = k[k.band == b]; out.append((b, g.iloc[np.sort(rng.choice(len(g), min(n, len(g)), replace=False))]))
    s = t[(t.set == "main") & (t["class"] == "straight") & (t.speed_avg >= 5) & (t.pos_group != "LB")]
    return out, s.sort_values("total_turn", ascending=False).head(n), s


def draw_ks(rowsets, trs, p, path, title, cols=10):
    plt, _ = A._plt(); n = len(rowsets); fig, axs = plt.subplots(n, cols, figsize=(2.05 * cols, 2.5 * n + 0.8), squeeze=False)
    for r, (lab, d) in enumerate(rowsets):
        for c in range(cols):
            ax = axs[r, c]; ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal"); ax.set_xlim(-2.4, 3.6); ax.set_ylim(-3, 3)
            if c == 0:
                ax.set_ylabel(lab, fontsize=9)
            if c >= len(d):
                ax.axis("off"); continue
            k = d.iloc[c]; T = X.track(trs[k.id], p); u = np.arange(len(T.f)) - T.s0; x, y, psi = (T.f[z].to_numpy(float) for z in ("x", "y", "psi")); at = lambda z, w: np.interp(w, u, z)
            x0, y0, h = at(x, k.u0), at(y, k.u0), at(psi, k.u0); rot = lambda X_, Y_: ((X_ - x0) * np.cos(h) + (Y_ - y0) * np.sin(h), -(X_ - x0) * np.sin(h) + (Y_ - y0) * np.cos(h))
            m = (u >= k.u0 - 10) & (u <= k.u1 + 10); raw = np.arange(len(trs[k.id]["x"]))[m]; ax.plot(*rot(trs[k.id]["x"][raw], trs[k.id]["y"][raw]), ".", color="#8a8984", ms=4)
            w = np.linspace(max(k.u0 - 10, u[0]), min(k.u1 + 10, u[-1]), 80); ax.plot(*rot(at(x, w), at(y, w)), "-", color="#c3c2b7", lw=1.2, zorder=0)
            w = np.linspace(k.u0, k.u1, 40); ax.plot(*rot(at(x, w), at(y, w)), "-", color=A.BLUE, lw=3, alpha=0.75); ax.plot(0, 0, "o", ms=6, mfc=A.SURF, mec=A.INK)
            ax.set_title(f"{k.pos_group} {k.speed_in:.1f} to {k.speed_out:.1f} yd/s\nturn {np.rad2deg(k.net_turn):+.0f}°, {k.a_side:.0f} yd/s²", fontsize=7.5, color=A.INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11); fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / (2.5 * n + 0.8))); fig.savefig(path, dpi=75); plt.close(fig)


def draw_sprints(res, S, trs, p, path):
    plt, _ = A._plt(); fig, axs = plt.subplots(1, 3, figsize=(15, 4)); C = dict(zip(SRC, ["#257de0", "#8a8984", "#00b894", "#f47230"])); ax = axs[0]
    for i, tr in enumerate(np.random.default_rng(0).choice(len(trs), 6, replace=False)):
        a, b, _ = used_part(trs[tr]["x"], trs[tr]["y"], p); s, e, _ = line(np.c_[trs[tr]["x"], trs[tr]["y"]][a:b + 1]); ax.axhline(-0.6 * i, color=A.GRID, lw=1); ax.plot(s - s[0], e - 0.6 * i, "-", color=C["sprint"], lw=1.5)
    ax.set_yticks([-3.2, -2.95], ["", ""]); ax.plot([41, 41], [-3.0, -2.8], color=A.INK, lw=2); ax.text(41.6, -2.9, "0.2 yd", va="center", fontsize=8); ax.set_yticks([]); ax.set_xlim(0, 46); ax.set_xlabel("Yards along the sprint"); ax.set_title("Drift from a straight line, 6 random sprints", loc="left", fontsize=10)
    ax = axs[1]; sd = {k: np.sqrt([z[:, 0].sum() / z[:, 1].sum() if z[:, 1].sum() >= 50 else np.nan for z in band_sums(res, lambda r: r[k]["win"][MAIN_LEN])[:-1]]) for k in SRC}
    for k in SRC:
        ax.plot(range(4), sd[k], "-o", color=C[k], lw=2, ms=8, mec=A.SURF, label=k.capitalize())
    ax.set_xticks(range(4), VB_N); ax.set_ylim(0, None); ax.set_xlabel("Speed, yd/s"); ax.set_ylabel("SD of drift, yd"); ax.set_title(f"Size over {MAIN_LEN}-frame windows", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", color=A.GRID)
    ax = axs[2]
    for k in SRC:
        ax.plot(LAGS, S["acf"][("all", k)], "-o", color=C[k], lw=2, ms=8, mec=A.SURF, label=k.capitalize())
    ax.axhline(0, color="#c3c2b7", lw=1); ax.set_xticks(LAGS); ax.set_xlabel("Frames apart"); ax.set_ylabel("Correlation of drift"); ax.set_title("Carry-over, whole-sprint line", loc="left", fontsize=10); ax.grid(axis="y", color=A.GRID)
    fig.tight_layout(); fig.savefig(path, dpi=85); plt.close(fig)


def run(cfg, workers):
    od = out_dir(cfg, "reports", "fixedlen", "limit"); t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); p, nm = prep_params(cfg), cutnoise.noise_model(cfg); S = {}
    D = data.drill_trajectories(data.drill_reps(cfg, drills=["FORTY_YARD_DASH"]), cfg); X.assert_dev(D); R = {}
    for v0 in (V_START, 5.0):
        with Pool(workers, initializer=_init, initargs=(p, nm, v0)) as pool:
            R[v0] = [r for r in pool.imap(w_sprint, D, chunksize=8) if r is not None]
    say("sprints"); one = rep_sprints(R[V_START], R[5.0], len(D), S); draw_sprints(R[V_START], S, [d for d in D if used_part(d["x"], d["y"], p)], p, od / "sprints.png"); say(S["verdict"])
    trs = data.game_trajectories(cutnoise.real_units(cfg, cutnoise.N_REAL_PER_PLAYER), cfg, pre_snap=True); X.assert_dev(trs)
    with Pool(workers, initializer=_init, initargs=(p, nm, V_START)) as pool:
        tot = pd.DataFrame(list(pool.imap(w_turn, trs, chunksize=100)), columns=["id", "pos_group", "turn"])
    say("all turning"); t = load_ks(cfg); two = rep_turning(t, tot, S); sets, st, pool_s = picks(t); by = {z["id"]: z for z in trs}
    draw_ks([(f"{b} yd/s", d) for b, d in sets], by, p, od / "turning.png", "Random turning Ks by average speed. Blue = the K, white dot = its start, dots = raw positions 1 s before to 1 s after; 6 x 6 yd, entering to the right")
    draw_ks([("5+ yd/s", st)], by, p, od / "straight.png", "The 10 \"straight\" Ks at 5+ yd/s with the most turning (same drawing)")
    fast = t[(t.set == "main") & (t.speed_avg >= 5) & (t.pos_group != "LB")]
    q = fast.groupby("class").apply(lambda g: pd.Series({"Ks": f"{len(g):,}", "median total turn, deg": f"{np.rad2deg(g.total_turn.median()):.1f}", "turn 8 deg or more": f"{(g.total_turn >= np.deg2rad(8)).sum():,} ({G.pct((g.total_turn >= np.deg2rad(8)).mean())})",
                                                         "median sideways acceleration, yd/s2": f"{g.a_side.median():.1f}", "share of the turning at 5+": G.pct(g.abs_turn.sum() / fast.abs_turn.sum())}), include_groups=False).reindex(A.CLASSES)
    L = ["# Noise limit from sprints, and a look at turning Ks", "", "Development players only. Rules and settings: LOG.md, 2026-12-22.", "", "<!-- SUMMARY -->", "", *one, *two, "![turning](turning.png)", "",
         "### \"Straight\" Ks at 5+ yd/s with the most turning", "", "![straight](straight.png)", "",
         A.md(st.assign(turn=np.rad2deg(st.net_turn).round(1), total=np.rad2deg(st.total_turn).round(1), v=[f"{a:.1f} to {b:.1f}" for a, b in zip(st.speed_in, st.speed_out)], a=st.a_side.round(1))[["pos_group", "id", "k_num", "v", "turn", "total", "a"]].rename(columns={"pos_group": "position", "id": "play", "k_num": "K", "v": "speed yd/s", "turn": "net turn, deg", "total": "total turn, deg", "a": "sideways acceleration, yd/s2"}).astype({"play": str, "K": str}), ".1f", False), "",
         "All Ks at 5+ yd/s (main set, LB left out):", "", A.md(q), "", f"Run time {time.time() - t0:.0f} s.", ""]
    (od / "report.md").write_text("\n".join(L)); say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["run"]); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    run(load_config(), a.workers)
