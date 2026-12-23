"""Part 2: window-length experiment (design logged in LOG.md before running; user said go 2026-12-21).

    .venv/bin/python -m p1.winlen --time     # time estimate, stop
    .venv/bin/python -m p1.winlen            # full run

Three FS5 versions on A-D: every windowed feature at 1.5, 3 or 5 yd (FS1 drops left out; A5 out of the 5-yd version).
For each version and fold, the carried set is the direction (forward / backward) with the higher training score.
Types: training players' game sample plays segmented by the small M1 at 3 segments per 10 yd (penalty calibrated on
those plays), descriptors (columns at 5 points + log length) z-scored over both orientations, weighted k-means K = 8
with mirrored matching, weights balancing position groups, 20 inits. Held-out players' plays: segmented at the
training penalty, nearest type (as is or mirrored). Targets per step: turn (dpsi) and change in log(max(speed, 0.5)),
first step of a piece excluded. Prediction = the type's mean training curve (20 points over relative position)
stretched to the segment; turn negated if mirrored. Error = SSE / SSE of the training mean, per target and group,
pooled over folds (each player held out once), averaged over targets and groups.
Pick: the lowest error; versions within one paired SE (player bootstrap) are tied, ties to the higher fold agreement;
nothing is picked if no version's error is below 1 by more than one SE. Held-out segment rates are reported; if the
versions differ by > 5% the held-out penalty is recalibrated to 3.0 per 10 yd (counts only).
-> out/reports/winlen/ (report.md, fs5 chosen/paths csv, errors.csv, progress.log)
"""
import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import features as F, fs5
from .common import load_config, out_dir
from .fs5 import FS5, MINLEN, base, calibrate, rows_of, segment
from .scoring import assign, mirror_kmeans, mirror_z

LENGTHS = (1.5, 3.0, 5.0)
G = 20
N_BOOT = 1000
TGT = ("turn", "dlv")


def version_cols(surv, L):
    cols, out = [], []
    for b, win in F.BASE.items():
        if b[0] not in "ABCD":
            continue
        if not win:
            if b in surv:
                cols.append(b)
            continue
        c = F.wname(b, L)
        if b == "A5" and L == 5.0:
            out.append(f"{c} (duplicates A4_w5; FS5 rule)")
        elif c in surv:
            cols.append(c)
        else:
            out.append(f"{c} (FS1 drop)")
    return cols + [fs5.RAND], out


# ---------------------------------------------------------------- segments, types, reconstruction
def segs(X, S, cs, m, beta, Z):
    pa, pb = S["pa"][m], S["pb"][m]
    segment(Z, pa, pb, beta, MINLEN, S["starts"])
    V, sgn, segid = X.describe(S, cs, pa, pb)
    rows = rows_of(pa, pb); st = S["starts"][rows]
    first = np.flatnonzero(st); last = np.r_[first[1:] - 1, len(rows) - 1]
    pc = np.repeat(np.flatnonzero(m), pb - pa)[first]
    unit = S["p_unit"][pc]
    return {"V": V, "sgn": sgn, "a": rows[first], "b": rows[last], "rows": rows, "segid": segid, "unit": unit,
            "player": S["p_player"][pc], "g": X.U.g.to_numpy()[unit], "piece": pc}


def prog_of(X, S, m):
    return X.U.prog.to_numpy()[np.unique(S["p_unit"][m])].sum()


def type_curves(S, sg, lab, flip, w, K):
    grid = np.linspace(0, 1, G)
    acc = np.zeros((K, 2, G)); ws = np.zeros((K, 2, 1))
    for i in range(len(lab)):
        a, b = sg["a"][i], sg["b"][i]
        idx = np.arange(a, b + 1); r = (idx - a) / max(b - a, 1)
        for t, key in enumerate(TGT):
            y = S[key][idx]; ok = np.isfinite(y)
            if not ok.any():
                continue
            yi = np.full(G, y[ok][0]) if ok.sum() == 1 else np.interp(grid, r[ok], y[ok])
            if key == "turn" and flip[i]:
                yi = -yi
            acc[lab[i], t] += w[i] * yi; ws[lab[i], t] += w[i]
    return acc / np.maximum(ws, 1e-12)


def predict_rows(sg, lab, flip, curves):
    """Predicted targets at every row of the segmented pieces -> (rows, 2)."""
    s = sg["segid"]; a, b = sg["a"][s], sg["b"][s]
    r = (sg["rows"] - a) / np.maximum(b - a, 1)
    pos = r * (G - 1); lo = np.clip(np.floor(pos).astype(int), 0, G - 2); w = pos - lo
    k = lab[s]
    out = curves[k, :, lo] * (1 - w)[:, None] + curves[k, :, lo + 1] * w[:, None]
    out[:, 0] = np.where(flip[s], -out[:, 0], out[:, 0])
    return out


class Model:
    """Types fitted on one fold's training games for one feature set."""

    def __init__(self, X, S, cs, K=8, rate=3.0, seed=0):
        self.cs, self.K = cs, K
        self.Z = X.zmat(cs, S)
        trp = np.flatnonzero(S["trp"])
        self.tr_m = (S["p_role"] == 2) & np.isin(S["p_player"], trp)
        self.beta, self.rate = calibrate(self.Z, S["pa"][self.tr_m], S["pb"][self.tr_m], prog_of(X, S, self.tr_m),
                                         S["starts"], rate, 1.0 * self.Z.shape[1])
        sg = segs(X, S, cs, self.tr_m, self.beta, self.Z)
        Zd, self.mu, self.sd = mirror_z(sg["V"], sg["sgn"]); self.sgn = sg["sgn"]
        gs, cnt = np.unique(sg["g"], return_counts=True); wg = dict(zip(gs, 1.0 / cnt))
        w = np.array([wg[g] for g in sg["g"]])
        self.C, lab, flip, _ = mirror_kmeans(Zd, self.sgn, K, w=w, n_init=20, seed=seed)
        self.curves = type_curves(S, sg, lab, flip, w, K)
        rows = rows_of(S["pa"][self.tr_m], S["pb"][self.tr_m])
        self.mean = np.array([np.nanmean(S[k][rows]) for k in TGT])

    def apply(self, X, S, m, beta=None):
        sg = segs(X, S, self.cs, m, self.beta if beta is None else beta, self.Z)
        lab, flip, _ = assign((sg["V"] - self.mu) / self.sd, self.C, self.sgn)
        return sg, lab, flip


def accumulate(X, S, sg, lab, flip, model, A, gix, stretch=None):
    """Add per-player per-group SSE and baseline SSE (A: players x groups x targets x 2)."""
    pred = predict_rows(sg, lab, flip, model.curves)
    y = np.c_[S["turn"][sg["rows"]], S["dlv"][sg["rows"]]]
    seg = sg["segid"]
    player = sg["player"][seg]; g = np.array([gix[x] for x in sg["g"]])[seg]
    if stretch:
        prow = np.repeat(np.arange(len(sg["a"])), 0)                    # placeholder (unused)
        piece = sg["piece"][seg]
        start = np.r_[0, np.flatnonzero(np.diff(piece) != 0) + 1]
        off = np.arange(len(piece)) - np.repeat(start, np.diff(np.r_[start, len(piece)]))
        key = piece * 10000 + off // stretch
        ok = np.isfinite(y)
        df = pd.DataFrame({"key": key, "p": player, "g": g, "y0": np.where(ok[:, 0], y[:, 0], 0),
                           "y1": np.where(ok[:, 1], y[:, 1], 0), "q0": np.where(ok[:, 0], pred[:, 0], 0),
                           "q1": np.where(ok[:, 1], pred[:, 1], 0), "n0": ok[:, 0], "n1": ok[:, 1]})
        s = df.groupby("key").agg(p=("p", "first"), g=("g", "first"), y0=("y0", "sum"), y1=("y1", "sum"),
                                  q0=("q0", "sum"), q1=("q1", "sum"), n0=("n0", "sum"), n1=("n1", "sum"))
        for t in range(2):
            yy, qq, nn = s[f"y{t}"].to_numpy(), s[f"q{t}"].to_numpy(), s[f"n{t}"].to_numpy()
            np.add.at(A, (s.p.to_numpy(), s.g.to_numpy(), t, 0), (yy - qq) ** 2)
            np.add.at(A, (s.p.to_numpy(), s.g.to_numpy(), t, 1), (yy - model.mean[t] * nn) ** 2)
        return
    for t in range(2):
        ok = np.isfinite(y[:, t])
        np.add.at(A, (player[ok], g[ok], t, 0), (y[ok, t] - pred[ok, t]) ** 2)
        np.add.at(A, (player[ok], g[ok], t, 1), (y[ok, t] - model.mean[t]) ** 2)


def error(A, w):
    s = np.einsum("p,pgtk->gtk", w, A)
    present = s[:, :, 1].min(1) > 0
    return float((s[present, :, 0] / s[present, :, 1]).mean())


def by_group(A, groups):
    s = A.sum(0)
    return pd.DataFrame({f"{g}": {t: s[i, k, 0] / s[i, k, 1] if s[i, k, 1] > 0 else np.nan
                                  for k, t in enumerate(TGT)} for i, g in enumerate(groups)}).T


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); od = out_dir(cfg, "reports", "winlen")
    logf = open(od / "progress.log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    surv = [c for c in fs5.columns(cfg) if not base(c).startswith("E")]
    vers, left = {}, {}
    for L in LENGTHS:
        vers[f"L{L:g}"], left[f"L{L:g}"] = version_cols(surv, L)
        log(f"version L{L:g}: {len(vers[f'L{L:g}'])} columns {vers[f'L{L:g}']}; left out {left[f'L{L:g}']}")
    allc = list(dict.fromkeys(c for v in vers.values() for c in v if c != fs5.RAND)) + [fs5.RAND]
    X = FS5(cfg, a.workers, cols=allc)
    nf = X.nf
    groups = sorted(X.U[X.U.kind == "game"].g.unique()); gix = {g: i for i, g in enumerate(groups)}

    if a.time:
        S = X.fold(0)
        X.train_score(["A1"], S)
        cand = vers["L3"]; t0 = time.time()
        for c in cand:
            X.train_score([c], S)
        t1e = (time.time() - t0) / len(cand)
        t0 = time.time(); X.train_score(cand[:10], S); t10 = time.time() - t0
        t0 = time.time(); X.train_score(cand, S); tall = time.time() - t0
        cs = cand[:5]
        X.fold_agreement(cs[:2], S)
        t0 = time.time(); X.fold_agreement(cs, S); tfa = time.time() - t0
        Model(X, S, cs[:2])
        t0 = time.time(); M = Model(X, S, cs); M.apply(X, S, (S["p_role"] == 2) & ~S["trp"][S["p_player"]])
        trec = time.time() - t0
        n = len(cand); nb = len({base(c) for c in cand})
        tk = lambda k: float(np.interp(k, [1, 10, n], [t1e, t10, tall]))
        per_vf = (sum((n - s) * tk(s + 1) for s in range(10)) + sum(k * tk(k - 1) for k in range(nb, 1, -1))
                  + 25 * tk(6) + 2 * 3 * tfa)
        total = len(LENGTHS) * nf * (per_vf + 9 * trec)
        tim = {"forward_step_1_s": t1e * n, "eval_s": {"1": t1e, "10": t10, str(n): tall}, "fold_agreement_s": tfa,
               "types_fit_and_apply_s": trec, "projected_total_h": total / 3600}
        (od / "timing.json").write_text(json.dumps(tim, indent=1)); log(json.dumps(tim, indent=1))
        return

    # ---- FS5 per version
    P, C = fs5.run(X, vers, list(range(nf)), od, log)
    C["carried"] = False
    for (f, v), g in C.groupby(["fold", "arm"]):
        best = g.sort_values(["train_score", "direction"], ascending=[False, False]).index[0]   # forward wins ties
        C.loc[best, "carried"] = True
    C.to_csv(od / "chosen.csv", index=False)
    sets = {(r.fold, r.arm): r.set.split() for _, r in C[C.carried].iterrows()}

    # ---- reconstruction
    npl = len(X.players)
    keys = ["main", "K4", "K16", "rate2", "rate4", "drills", "stretch4", "stretch10", "recal"]
    A = {(v, k): np.zeros((npl, len(groups), 2, 2)) for v in vers for k in keys}
    hold_seg, hold_prog, rates_tr, labels = {v: 0 for v in vers}, {v: 0.0 for v in vers}, [], {v: {} for v in vers}
    models = {}
    t0 = time.time()
    for f in range(nf):
        S = X.fold(f)
        held_g = (S["p_role"] == 2) & ~S["trp"][S["p_player"]]
        held_d = S["p_role"] == 3
        all_g = S["p_role"] == 2
        for v in vers:
            cs = sets[(f, v)]
            M = Model(X, S, cs); models[(f, v)] = M
            rates_tr.append({"fold": f, "version": v, "train_rate": M.rate, "set": " ".join(cs)})
            sg, lab, flip = M.apply(X, S, held_g)
            accumulate(X, S, sg, lab, flip, M, A[(v, "main")], gix)
            for st, k in ((4, "stretch4"), (10, "stretch10")):
                accumulate(X, S, sg, lab, flip, M, A[(v, k)], gix, stretch=st)
            hold_seg[v] += len(sg["a"]); hold_prog[v] += prog_of(X, S, held_g)
            sgd, labd, flipd = M.apply(X, S, held_d)
            accumulate(X, S, sgd, labd, flipd, M, A[(v, "drills")], gix)
            # fold agreement: label all game sample steps with this fold's model
            sga, laba, _ = M.apply(X, S, all_g)
            labels[v][f] = pd.Series(laba[sga["segid"]], index=S["rows"][sga["rows"]])
            for K, k in ((4, "K4"), (16, "K16")):
                Mk = Model(X, S, cs, K=K); s2, l2, f2 = Mk.apply(X, S, held_g)
                accumulate(X, S, s2, l2, f2, Mk, A[(v, k)], gix)
            for rt, k in ((2.0, "rate2"), (4.0, "rate4")):
                Mr = Model(X, S, cs, rate=rt); s2, l2, f2 = Mr.apply(X, S, held_g)
                accumulate(X, S, s2, l2, f2, Mr, A[(v, k)], gix)
            log(f"  reconstruction fold {f} {v}: set {cs}, train rate {M.rate:.2f}, {time.time() - t0:.0f}s")
    hrate = {v: 10 * hold_seg[v] / hold_prog[v] for v in vers}
    recal = max(hrate.values()) / min(hrate.values()) > 1.05
    log(f"held-out segments per 10 yd: {hrate}; recalibrate: {recal}")
    if recal:
        for f in range(nf):
            S = X.fold(f)
            held_g = (S["p_role"] == 2) & ~S["trp"][S["p_player"]]
            for v in vers:
                M = models[(f, v)]
                bh, _ = calibrate(M.Z, S["pa"][held_g], S["pb"][held_g], prog_of(X, S, held_g), S["starts"], 3.0,
                                  M.beta)
                sg, lab, flip = M.apply(X, S, held_g, beta=bh)
                accumulate(X, S, sg, lab, flip, M, A[(v, "recal")], gix)
    primary = "recal" if recal else "main"

    # ---- fold agreement (step-level ARI over fold pairs)
    fa = {}
    for v in vers:
        L = labels[v]; common = None
        for s in L.values():
            common = s.index if common is None else common.intersection(s.index)
        fa[v] = float(np.mean([adjusted_rand_score(L[i].loc[common], L[j].loc[common])
                               for i, j in itertools.combinations(sorted(L), 2)]))

    # ---- errors, SE, pick
    pl = np.flatnonzero(A[(list(vers)[0], primary)].sum((1, 2, 3)) > 0)
    rng = np.random.default_rng(0)
    W = np.zeros((N_BOOT, npl))
    for b in range(N_BOOT):
        np.add.at(W[b], rng.choice(pl, len(pl)), 1.0)
    one = np.ones(npl)
    E = {v: error(A[(v, primary)], one) for v in vers}
    Eb = {v: np.array([error(A[(v, primary)], w) for w in W]) for v in vers}
    se = {v: float(Eb[v].std()) for v in vers}
    best = min(E, key=E.get)
    tied = [v for v in vers if E[v] - E[best] <= float((Eb[v] - Eb[best]).std())]
    useful = [v for v in vers if 1 - E[v] > se[v]]
    pick = None if not useful else max(tied, key=lambda v: (round(fa[v], 3), -LENGTHS[list(vers).index(v)]))
    if pick is not None and pick not in useful:
        pick = None
    rows = []
    for v in vers:
        r = {"version": v, "error": E[v], "se": se[v], "diff_vs_best": E[v] - E[best],
             "se_diff_vs_best": float((Eb[v] - Eb[best]).std()), "fold_agreement": fa[v],
             "heldout_segments_per_10yd": hrate[v]}
        for k in keys:
            if k != primary and A[(v, k)].sum() > 0:
                r[f"error_{k}"] = error(A[(v, k)], one)
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(od / "errors.csv", index=False)
    write_report(od, vers, left, C, R, best, tied, useful, pick, primary, recal, hrate, rates_tr,
                 {v: by_group(A[(v, primary)], groups) for v in vers}, sets, nf)
    log(f"pick: {pick}")


def write_report(od, vers, left, C, R, best, tied, useful, pick, primary, recal, hrate, rates_tr, bg, sets, nf):
    L = ["# Part 2: window-length experiment", "",
         "Design logged before running (LOG.md). Development players only; each player is held out once. "
         "Error = SSE / SSE of the training mean, per target (turn per step, change in log(max(speed, 0.5)) per "
         "step) and position group, averaged. Lower is better; 1 = no better than the training mean.", "",
         "## Versions", ""]
    for v in vers:
        L.append(f"- {v}: {', '.join(vers[v])}. Left out: {', '.join(left[v]) or 'none'}.")
    L += ["", "## FS5 chosen sets (A-D), per fold and direction; carried = higher training score", "",
          C[["fold", "arm", "direction", "size", "set", "train_score", "se", "held_score", "held_drill",
             "held_cross", "held_match", "fold_agreement_rate3", "carried"]].round(3).to_markdown(index=False), "",
          "## Held-out segments per 10 yd (target 3.0)", "",
          pd.Series(hrate).round(3).rename("held-out rate").to_frame().to_markdown(), "",
          f"Versions differ by more than 5%: **{recal}**. "
          + ("Held-out penalties were recalibrated to 3.0 per 10 yd (counts only); the recalibrated errors are "
             "primary." if recal else "No recalibration."), "",
          "Training rates per fold and version:", "", pd.DataFrame(rates_tr).round(3).to_markdown(index=False), "",
          f"## Result ({'recalibrated' if recal else 'main'} errors)", "",
          R.round(4).to_markdown(index=False), "",
          f"- Lowest error: **{best}**. Within one paired SE of it: {tied}.",
          f"- Versions with error below 1 by more than one SE: {useful or 'none'}.",
          f"- **Pick: {pick if pick else 'none (no version is below 1 by more than one SE)' if not useful else pick}**"
          ]
    if pick in ("L1.5", "L5"):
        L.append("- The winner is at the edge of the tested range, so the best length may lie outside it.")
    L += ["", "## Error by position group and target", ""]
    for v in vers:
        L += [f"### {v}", "", bg[v].round(4).to_markdown(), ""]
    ov = []
    for f in range(nf):
        b = {v: {base(c) for c in sets[(f, v)] if c != fs5.RAND} for v in vers}
        for v1, v2 in itertools.combinations(vers, 2):
            ov.append({"fold": f, "pair": f"{v1}-{v2}", "jaccard": len(b[v1] & b[v2]) / max(len(b[v1] | b[v2]), 1)})
    L += ["## Overlap of the carried feature sets (bases, Jaccard)", "",
          pd.DataFrame(ov).pivot(index="fold", columns="pair", values="jaccard").round(2).to_markdown(), "",
          "Report-only columns in the result table: error_K4 / error_K16 (types), error_rate2 / error_rate4 "
          "(segments per 10 yd), error_stretch4 / error_stretch10 (sums over 2-yd and 5-yd stretches), error_drills "
          "(held-out drill reps at the games' penalty)" + (", error_main (before recalibration)." if recal else ".")]
    (od / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
