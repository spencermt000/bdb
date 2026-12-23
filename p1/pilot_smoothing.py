"""Milestone 2: preprocessing pilot, extended (spec §4.3, §4.8, §9.2; user 2026-12-21).

    .venv/bin/python -m p1.pilot_smoothing [--workers N]

Options compared: R1 (raw x / y, central differences), R2 (raw x / y, interpolating cubic spline derivatives),
S1 (Savitzky-Golay 5 / 2), S2 (smoothing spline, GCV). S0 (vendor s / dir) is a reference only: it ignores x / y changes,
so it is not tempo- or noise-tested and can never be chosen.

Data: development players only. Drills: every development rep. Games: 20 players x 30 plays per group (§5.3).

Measures
 a. Shuttle pass rate (layout far points; see shuttle_check) on all reps and on complete reps (far-point span >= 6 yd; user 2026-12-21, was 9).
 b. Tempo: raw x / y warped by 0.8 and 1.2 (time_warp), prep rerun; original step at clock t is matched to the warped
    steps at clock f * t (linear interpolation in time, within one moving piece). Pearson correlation, pooled over
    trajectories, of turn per step (dpsi) and change in log(speed + 1) per step.
 c. Noise: the same correlations after add_noise (sd 0.01 and 0.03 yd, then rounding to 1/30 yd), matched at equal clock.
 d. Mean |speed - vendor s| per frame, by speed band.
 Drills and games reported separately; correlations also split by original step speed < 2 / >= 2 yd/s.

Selection rule (fixed before running, user 2026-12-21). Applied per fold on the other 4 folds' players:
 - shuttle: full-rep pass rate >= best (over R1, R2, S1, S2) - 0.02;
 - every one of the 16 rule cells (4 perturbations x 2 features x {drills, games}, all speeds pooled): correlation
   >= best in that cell - 0.02. Low-speed splits are reported, not used by the rule;
 - pick the lightest qualifying option in the order R1, R2, S1, S2. None qualifies -> reported, nothing chosen.
Writes out/reports/pilot_smoothing/ (report.md, shuttle.csv, corr_stats.parquet, speed_bands.csv, fold_choice.csv,
figs/). The first pilot (S0 / S1 / S2 only) is kept in v1/.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data
from .common import load_config, out_dir
from .preprocess import add_noise, prep, time_warp

CHOOSE = ["R1", "R2", "S1", "S2"]          # lightest first
REF = ["S0"]
PERTURB = [("warp0.8", "warp", 0.8), ("warp1.2", "warp", 1.2), ("noise0.01", "noise", 0.01), ("noise0.03", "noise", 0.03)]
FEATS = ["turn", "dlogv"]
LOW = 2.0                                   # yd/s, low-speed split (reported only)
FULL_SPAN = 6.0                             # yd, complete shuttle rep (user 2026-12-21; see LOG.md). Also test 1.
SHUTTLE_TOL = 0.02
CORR_TOL = 0.02
TURN_MIN = np.deg2rad(135)
STRAIGHT_MAX = np.deg2rad(45)
TURN_WIN_YD = 2.0
NEAR_S = 0.4
BANDS = [0, 0.5, 2, 4, 6, 8, 12]


# ---------------------------------------------------------------- shuttle (unchanged from the first pilot)
def far_points(x, y):
    X = np.c_[x - x.mean(), y - y.mean()]
    u = X @ np.linalg.svd(X, full_matrices=False)[2][0]
    i, j = int(np.argmin(u)), int(np.argmax(u))
    return sorted([i, j]), float(u.max() - u.min())


def shuttle_check(tr, pr):
    (i1, i2), span = far_points(tr["x"], tr["y"])
    f, s = pr.frames, pr.steps
    res = {"span": span, "ok_layout": span > 6 and i2 - i1 >= 5}
    if not res["ok_layout"] or len(s) == 0:
        return res | {"pass": False}
    t_far = np.array([i1, i2]) * 0.1
    tf = f.t.to_numpy(); sp = f.speed.to_numpy(); st = s.t.to_numpy()
    turns, mins = [], []
    for tk in t_far:
        idx = np.flatnonzero(np.abs(tf - tk) <= NEAR_S)
        if len(idx) == 0:
            turns.append(0.0); mins.append(False); continue
        k = idx[np.argmin(sp[idx])]
        mins.append(bool(0 < k < len(sp) - 1 and sp[k] <= sp[k - 1] and sp[k] <= sp[k + 1]))
        jc = np.argmin(np.abs(st - tf[k]))
        w = (s.piece == s.piece.iloc[jc]) & (np.abs(s.p - s.p.iloc[jc]) <= TURN_WIN_YD)
        turns.append(abs(np.nansum(s.dpsi[w])))
    c1 = s.p.iloc[np.argmin(np.abs(st - t_far[0]))]; c2 = s.p.iloc[np.argmin(np.abs(st - t_far[1]))]
    mid = (s.p > c1 + TURN_WIN_YD) & (s.p < c2 - TURN_WIN_YD)
    mid_turn = abs(np.nansum(s.dpsi[mid])) if mid.any() else np.nan
    res |= {"turn1": np.degrees(turns[0]), "turn2": np.degrees(turns[1]), "min1": mins[0], "min2": mins[1],
            "mid_turn": np.degrees(mid_turn)}
    res["pass"] = bool(all(mins) and min(turns) >= TURN_MIN and mid.any() and mid_turn < STRAIGHT_MAX)
    return res


# ---------------------------------------------------------------- per-step features and matching
def step_feats(steps):
    s = steps
    if not len(s):
        return None
    sp = s.speed.to_numpy(float)
    lv = np.log1p(sp)
    nxt = s.groupby("piece").cumcount(ascending=False).to_numpy() > 0      # has a next step in the same piece
    dlogv = np.full(len(s), np.nan)
    dlogv[nxt] = np.r_[lv[1:], np.nan][nxt] - lv[nxt]
    return {"t": s.t.to_numpy(float), "piece": s.piece.to_numpy(), "speed": sp,
            "turn": s.dpsi.to_numpy(float), "dlogv": dlogv}


def match(o, q, f):
    """Values of q's features at clock f * o.t, linearly interpolated between two steps of the same piece."""
    tq = o["t"] * f
    i1 = np.searchsorted(q["t"], tq)
    ok = (i1 > 0) & (i1 < len(q["t"]))
    i1c = np.clip(i1, 1, len(q["t"]) - 1); i0 = i1c - 1
    ok &= q["piece"][i0] == q["piece"][i1c]
    dt = q["t"][i1c] - q["t"][i0]
    w = np.where(dt > 0, (tq - q["t"][i0]) / np.where(dt > 0, dt, 1), 0.0)
    out = {}
    for k in FEATS:
        out[k] = np.where(ok, q[k][i0] * (1 - w) + q[k][i1c] * w, np.nan)
    return out


def suff(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    return {"n": int(m.sum()), "sx": a.sum(), "sy": b.sum(), "sxx": (a * a).sum(), "syy": (b * b).sum(),
            "sxy": (a * b).sum()}


# ---------------------------------------------------------------- one trajectory (worker)
def process(tr):
    start = "move" if tr["kind"] == "drill" else "first"
    key = {"kind": tr["kind"], "id": tr["id"], "nfl_id": tr["nfl_id"], "pos_group": tr["pos_group"],
           "split": tr["split"], "drill_type": tr.get("drill_type")}
    corr, shut, band = [], [], []
    rng = np.random.default_rng(int(tr["id"]) * 7 + (0 if tr["kind"] == "drill" else 1))
    noisy = {sd: add_noise(tr["x"], tr["y"], sd=sd, rng=rng) for _, kind, sd in PERTURB if kind == "noise"}
    warped = {f: time_warp(tr["x"], tr["y"], f) for _, kind, f in PERTURB if kind == "warp"}
    for o in CHOOSE + REF:
        P = {"smoothing": o}
        pr = prep(tr["x"], tr["y"], tr["s"], tr["dir"], start=start, p=P)
        f = pr.frames
        if len(f):
            vs = tr["s"][-len(f):]
            d = np.abs(f.speed.to_numpy() - vs)
            for b, g in pd.Series(d).groupby(pd.cut(vs, BANDS, right=False), observed=True):
                band.append(key | {"option": o, "band": str(b), "n": len(g), "abs_sum": float(g.sum())})
        if tr.get("drill_type") == "SHORT_SHUTTLE":
            shut.append(key | {"option": o} | shuttle_check(tr, pr))
        if o in REF:
            continue
        of = step_feats(pr.steps)
        if of is None:
            continue
        low = of["speed"] < LOW
        for name, kind, v in PERTURB:
            if kind == "warp":
                xq, yq = warped[v]; fac = v
            else:
                xq, yq = noisy[v]; fac = 1.0
            q = step_feats(prep(xq, yq, start=start, p=P).steps)
            if q is None or len(q["t"]) < 2:
                continue
            m = match(of, q, fac)
            for ft in FEATS:
                for sc, mask in (("low", low), ("high", ~low)):
                    corr.append(key | {"option": o, "test": name, "feat": ft, "speed": sc}
                                | suff(of[ft][mask], m[ft][mask]))
    return corr, shut, band


# ---------------------------------------------------------------- pooling
def pooled_r(d):
    n = d.n.sum()
    if n < 3:
        return np.nan
    sx, sy, sxx, syy, sxy = (d[c].sum() for c in ["sx", "sy", "sxx", "syy", "sxy"])
    cov = sxy - sx * sy / n; vx = sxx - sx * sx / n; vy = syy - sy * sy / n
    return float(cov / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else np.nan


def corr_table(C, by):
    return C.groupby(by).apply(pooled_r, include_groups=False)


def fold_choice(C, S, n_folds):
    rows = []
    for f in range(n_folds):
        tr = C[C.split != f"fold{f}"]
        sh = S[(S.split != f"fold{f}") & (S.span >= FULL_SPAN) & S.option.isin(CHOOSE)]
        sp = sh.groupby("option")["pass"].mean().reindex(CHOOSE)
        cells = corr_table(tr, ["kind", "test", "feat", "option"]).unstack("option").reindex(columns=CHOOSE)
        gap = cells.max(axis=1).to_numpy()[:, None] - cells.to_numpy()          # best - option, per cell
        worst_gap = pd.Series(np.nanmax(gap, axis=0), index=CHOOSE)
        ok_sh = sp >= sp.max() - SHUTTLE_TOL
        ok_c = worst_gap <= CORR_TOL
        q = [o for o in CHOOSE if ok_sh[o] and ok_c[o]]
        for o in CHOOSE:
            rows.append({"fold": f, "option": o, "full_shuttle_pass": sp[o], "shuttle_ok": bool(ok_sh[o]),
                         "worst_corr_gap": worst_gap[o],
                         "worst_cell": cells.index[np.nanargmax(gap[:, CHOOSE.index(o)])] if np.isfinite(gap[:, CHOOSE.index(o)]).any() else None,
                         "corr_ok": bool(ok_c[o]), "chosen": q[0] == o if q else False})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
KNOWN = [("SHORT_SHUTTLE", 5), ("THREE_CONE_DRILL", 4), ("FORTY_YARD_DASH", 2), ("SLANT_ROUTE_LEFT", 1),
         ("SPEED_OUT_ROUTE_LEFT", 1), ("CURL_ROUTE_RIGHT", 1), ("COMEBACK_ROUTE_RIGHT", 1), ("CORNER_ROUTE", 1),
         ("BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL", 1), ("W_DRILL", 1)]
COLS = {"S0": "#999999", "R1": "#2ca02c", "R2": "#9467bd", "S1": "#1f77b4", "S2": "#d62728"}


def pick_known(drills, games):
    """The 20 known movements (seeded); shared with p1.plot_candidates so both use the same reps."""
    rng = np.random.default_rng(1)
    pick = []
    for name, n in KNOWN:
        c = [t for t in drills if t["drill_name"] == name or t["drill_type"] == name]
        pick += [c[i] for i in rng.permutation(len(c))[:n]]
    wrdb = [g for g in games if g["pos_group"] in ("WR", "DB")]
    pick += [wrdb[i] for i in rng.permutation(len(wrdb))[:2]]
    return pick


def plot_known(drills, games, od):
    pick = pick_known(drills, games)
    figs = od / "figs"; figs.mkdir(exist_ok=True)
    for n, tr in enumerate(pick):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        start = "move" if tr["kind"] == "drill" else "first"
        ax[0].plot(tr["x"], tr["y"], ".", color="k", ms=3, label="raw")
        for o in REF + CHOOSE:
            pr = prep(tr["x"], tr["y"], tr["s"], tr["dir"], start=start, p={"smoothing": o})
            f, s = pr.frames, pr.steps
            ls = ":" if o in REF else "-"
            ax[0].plot(f.x, f.y, ls, color=COLS[o], lw=1, label=o)
            ax[1].plot(f.t, f.speed, ls, color=COLS[o], lw=1, label=o)
            if len(s):
                ax[2].plot(s.p, np.degrees(s.dpsi), ls, color=COLS[o], lw=1, label=o)
        ax[0].set_aspect("equal"); ax[0].legend(fontsize=7); ax[2].legend(fontsize=7)
        ax[0].set_title("path"); ax[1].set_title("speed (yd/s) vs clock (s); S0 = vendor s")
        ax[2].set_title("turn per 0.5-yd step (deg) vs progress (yd)")
        name = tr.get("drill_name") or f"game {tr['pos_group']} {tr.get('route_ran', '')}"
        fig.suptitle(f"{n + 1:02d} {name} (id {tr['id']}, {tr['pos_group']})")
        fig.tight_layout(); fig.savefig(figs / f"{n + 1:02d}.png", dpi=90); plt.close(fig)
    return len(pick)


# ---------------------------------------------------------------- main
def run(trs, workers):
    C, S, B = [], [], []
    t0 = time.time(); n = len(trs)
    with Pool(workers) as pool:
        for i, (c, s, b) in enumerate(pool.imap_unordered(process, trs, chunksize=8), 1):
            C += c; S += s; B += b
            if i % 250 == 0 or i == n:
                el = time.time() - t0
                print(f"  {i}/{n} trajectories, {el:.0f}s elapsed, ~{el / i * (n - i):.0f}s left", flush=True)
    return pd.DataFrame(C), pd.DataFrame(S), pd.DataFrame(B)


def fmt_corr(C, kind):
    c = C[C.kind == kind]
    allspd = corr_table(c, ["test", "feat", "option"]).unstack("option")
    out = []
    for sc in ("low", "high"):
        t = corr_table(c[c.speed == sc], ["test", "feat", "option"]).unstack("option")
        out.append((sc, t))
    return allspd, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    cfg = load_config(); od = out_dir(cfg, "reports", "pilot_smoothing")
    print("loading development drills and game sample ...", flush=True)
    reps = data.drill_reps(cfg)
    drills = data.drill_trajectories(reps, cfg)
    games = data.game_trajectories(data.game_sample(cfg, per_group=20, plays=30, seed=0), cfg)
    assert not any(t["split"] == "test" for t in drills + games)
    print(f"{len(drills)} drill reps, {len(games)} game plays, {len({t['nfl_id'] for t in drills + games})} players; "
          f"{len(CHOOSE) + 1} options x (1 + {len(PERTURB)}) preps each", flush=True)
    C, S, B = run(drills + games, a.workers)
    C.to_parquet(od / "corr_stats.parquet", index=False)
    S.to_csv(od / "shuttle.csv", index=False)
    print("figures ...", flush=True)
    n_fig = plot_known(drills, games, od)

    # tables
    S["full"] = S.span >= FULL_SPAN
    sh = S.groupby("option").agg(reps=("pass", "size"), pass_all=("pass", "mean"),
                                 full_reps=("full", "sum"))
    sh["pass_full"] = S[S.full].groupby("option")["pass"].mean()
    sh = sh.reindex(CHOOSE + REF)
    B2 = B.groupby(["kind", "option", "band"]).agg(n=("n", "sum"), abs_sum=("abs_sum", "sum"))
    B2["mean_abs_diff"] = B2.abs_sum / B2.n
    B2.reset_index().to_csv(od / "speed_bands.csv", index=False)
    fc = fold_choice(C, S, cfg["splits"]["n_folds"])
    fc.to_csv(od / "fold_choice.csv", index=False)
    chosen = {int(f): (g.option[g.chosen].iloc[0] if g.chosen.any() else None) for f, g in fc.groupby("fold")}

    L = ["# Milestone 2: smoothing pilot (extended)", "",
         f"Development players only: {len(drills)} drill reps, {len(games)} game plays (20 players x 30 plays per "
         "group). Options R1, R2, S1, S2 can be chosen; S0 (vendor s / dir) is a reference and is not tempo- or "
         "noise-tested.", "",
         "Rule (fixed before running): per fold, on the other 4 folds: full-rep shuttle pass rate within "
         f"{SHUTTLE_TOL:.2f} of the best, and correlation within {CORR_TOL} of the best in each of the 16 cells "
         "(4 perturbations x 2 features x drills / games, all speeds); lightest of R1, R2, S1, S2. Low-speed splits "
         "are reported, not used.", "",
         f"## Choice per fold", "", f"**Chosen: {chosen}**", "", fc.round(4).to_markdown(index=False), "",
         "## a. Shuttle pass rate (all development reps)", "",
         f"Complete rep = far-point span >= {FULL_SPAN} yd (same rule as acceptance test 1): "
         f"{int(S[S.option == 'S1'].full.sum())} of {int((S.option == 'S1').sum())} reps complete, "
         f"{int((~S[S.option == 'S1'].full).sum())} excluded.", "", sh.round(4).to_markdown(), ""]
    for kind in ("drill", "game"):
        allspd, splits = fmt_corr(C, kind)
        L += [f"## b-c. Correlation with the original, {kind}s, all speeds (rule cells)", "",
              allspd.reindex(columns=CHOOSE).round(4).to_markdown(), ""]
        for sc, t in splits:
            lab = f"speed < {LOW} yd/s" if sc == "low" else f"speed >= {LOW} yd/s"
            L += [f"### {kind}s, {lab} (reported only)", "", t.reindex(columns=CHOOSE).round(4).to_markdown(), ""]
    for kind in ("drill", "game"):
        t = B2.loc[kind].mean_abs_diff.unstack("option").reindex(columns=CHOOSE + REF)
        t = t.reindex([str(b) for b in pd.cut([0], BANDS, right=False).categories if str(b) in t.index])
        L += [f"## d. Mean |speed - vendor s| (yd/s) by vendor-speed band, {kind}s", "", t.round(4).to_markdown(), ""]
    L += ["## Figures", "", f"{n_fig} known movements in figs/ (dotted grey = S0 reference)."]
    (od / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(json.dumps({"chosen": chosen}))


if __name__ == "__main__":
    main()
