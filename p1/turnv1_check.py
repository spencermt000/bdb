"""Angle layer: the two checks on grid B, 15 degrees, x1.5 (LOG.md, 2026-12-23). Saves tables only, no types.

    .venv/bin/python -m p1.turnv1_check          -> out/reports/angle/v1_final/checks/
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import angle_path as A, speedshared as H, turntypes_run as TR, turnv1 as G, useful as U, useful_run as UR
from .common import load_config, out_dir

NOISE, WHERE, SETS = ("0.5x", "1x"), ("same type", "touching type", "farther"), ("types only", "types with direction")
rg = lambda x: tuple(np.quantile(x[1:], (.025, .975))); tx = lambda x, f="{:.1f} to {:.1f}": f.format(*rg(x))


def init(d):
    global D
    D = d


def shares(hit, side, g, player, W, at):
    """hit: pieces x answers. Mean per side and position, every one counted equally. W: draws x players. -> draws x answers."""
    out = []
    for s in np.unique(side):
        for p in np.unique(g):
            m = (side == s) & (g == p); i = np.searchsorted(at, player[m]); c = np.bincount(i, minlength=len(at)); S = np.stack([np.bincount(i, h, len(at)) for h in hit[m].T.astype(float)], 1); out.append(100 * (W @ S) / (W @ c)[:, None])
    return np.mean(out, 0)


def w_fit(a):
    """One fold of one repeat -> the test plays guessed right. Types come from everyone else's pieces."""
    q, s, sh, rep, k = a; d, F = D[q], D["pieces"]; h = G.SHIFTS[sh]; f = d["fold"][rep]; tr = f != k; m = ~np.isin(F["player"], d["nfl"][~tr]); t = G.make(F["V"][m], F["g"][m], F["side"][m], h); L = d["L"]; lab = G.give(L.angle[:, [1, 0]], t, h)[0]
    use = ("number of pieces",) + (("angle at start", "angle at end") if s == SETS[1] else ()); X = np.concatenate([d["types"], d["plain"], d["way"], U.labels(lab, L.ai, L.n).astype(np.float32)] + [d["angle"][n] for n in use], 1).astype(np.float32); m = LogisticRegression(C=D["C"], max_iter=400, class_weight="balanced" if q == TR.Q2 else None)
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); return a, np.flatnonzero(~tr), m.fit(X[tr], d["y"][tr]).predict(X[~tr]) == d["y"][~tr]


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); an = out_dir(cfg, "reports", "angle"); od = an / "v1_final/checks"; od.mkdir(parents=True, exist_ok=True); save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f")
    P = TR.load(an); F = P[P.finished & ~P.LB].reset_index(drop=True); d = TR.arrays(F); V, g, side, pl = d["V"], d["g"], d["side"], d["player"]; old = pd.read_csv(an / "types/versions/B_15deg_x1.5/types.csv"); at, one = np.unique(pl, return_index=True); W = np.r_[np.ones((1, len(at))), U.redraw(g[one], UR.DRAWS, np.random.default_rng(8))]; N = {n: np.abs(F[[f"n_amount_{n}", f"n_slope_{n}"]].to_numpy(float)) for n in NOISE}
    O, T, base = [], [], {}; quiet = ~F.slow.to_numpy(); al = np.ones(len(F), bool)
    for name, h in G.SHIFTS.items():
        t = G.make(V, g, side, h); lab, fit = G.give(V, t, h); w = H.weights(g, side); s = np.sort(np.bincount(lab, w))[::-1]; T.append({"borders": name, "types": len(t), "hold 90%": int(np.searchsorted(np.cumsum(s), .9 - 1e-12) + 1), "largest type, % of pieces": 100 * s[0], "under 10 players": int((pd.Series(pl).groupby(lab).nunique() < 10).sum()), "fit, %": 100 * w @ fit})
        if name == "as it is": assert np.allclose(G.middle(t), old[["amount turned, °", "slope, deg/s"]], atol=1e-3)
        for n in NOISE:
            ok = np.isfinite(N[n]).all(1); l2 = np.zeros(len(F), int); l2[ok] = G.give(N[n][ok], t, h)[0]; far = G.apart(t[lab], t[l2]); hit = np.c_[far == 0, far == 1, far > 1, far <= 1]
            for what, k in (("all pieces", al), ("without slow pieces", quiet)):
                m = ok & k; X = shares(hit[m], side[m], g[m], pl[m], W, at); ww = H.weights(g[m], side[m]); a, b = (np.bincount(q[m], ww, len(t)) for q in (lab, l2)); far2 = G.apart(t[:, None], t[None]); lu = [100 * a @ z @ b for z in (far2 == 0, far2 == 1, far2 > 1, far2 <= 1)]; r = {"borders": name, "noise": n, "pieces": what, "number": int(m.sum())}
                for j, c in enumerate((*WHERE, "same or touching")): r |= {f"{c}, %": X[0, j], f"{c}, range": tx(X[:, j]), f"{c}, by luck, %": lu[j]}
                if name == "as it is":
                    base[n, what] = X
                    for u in (0, 1): z = m & (side == u); r[f"same or touching, {TR.SIDES[u]}, %"] = shares(hit[z], side[z], g[z], pl[z], W[:1], at)[0, 3]
                else: r["kept, change"] = (X - base[n, what])[0, 0]; r["kept, change, range"] = tx((X - base[n, what])[:, 0], "{:+.1f} to {:+.1f}")
                O.append(r)
    save(O, "noise"); save(T, "types_when_borders_move"); z = pd.DataFrame(O); print(z.drop(columns=[c for c in z if c.startswith("kept")]).iloc[:4].round(1).T.to_string()); print(z[["borders", "noise", "pieces", "same type, %", "same type, by luck, %", "same or touching, %", "kept, change", "kept, change, range"]].round(1).to_string()); print(pd.DataFrame(T).round(1).to_string()); say("noise done")
    us = an / "turns/useful"; B, Kr, wr, og, oc, ot, LL, rep, _ = UR.load(cfg, us, say, False); fz = lambda v: pd.factorize(v)[0]; w = B[wr]; X = {"C": json.loads((us / "picked.json").read_text())["strength"], "pieces": d}
    for q, L, z, y, gg in ((TR.Q1, LL(ot), w, fz(w.route), np.full(len(w), "WR")), (TR.Q2, LL(og), B, fz(B.position.to_numpy().astype(str)), B.position.to_numpy().astype(str))): m = UR.make(L, None, None, (0,)); X[q] = {"types": m["types"], "plain": m["plain"], "way": m["way"], "angle": m["angle"][0], "L": L, "y": y, "g": gg, "nfl": z.player.to_numpy(), "fold": [A.folds(fz(z.player), gg, 100 + r, UR.FOLDS) for r in range(UR.REPS)]}
    jobs = [(q, s, sh, r, k) for q in (TR.Q2, TR.Q1) for s in SETS for sh in G.SHIFTS for r in range(UR.REPS) for k in range(UR.FOLDS)]; hit = {}
    with Pool(11, initializer=init, initargs=(X,)) as pool:
        for (q, s, sh, r, k), i, h in pool.imap_unordered(w_fit, jobs, chunksize=1): hit.setdefault((q, s, sh), np.zeros((UR.REPS, len(X[q]["y"]))))[r, i] = h
    O = []
    for q in (TR.Q1, TR.Q2):
        for s in SETS:
            S = {}
            for sh in G.SHIFTS: gg, r, c = UR.score_rows({q: {"x": X[q]}}, q, {"x": hit[q, s, sh].mean(0)}); WW = np.r_[np.ones((1, len(gg))), U.redraw(gg, UR.DRAWS, np.random.default_rng(8))]; S[sh] = UR.by_draw(gg, r, c, WW).mean(axis=1); y = S[sh] - S["as it is"]; O.append({"question": q, "set": s, "borders": sh, "score, %": S[sh][0], "95% range": tx(S[sh]), "change": y[0], "change, range": tx(y, "{:+.2f} to {:+.2f}"), "clear": bool(sh != "as it is" and (rg(y)[0] > 0 or rg(y)[1] < 0))})
    save(O, "scores_when_borders_move"); O = pd.DataFrame(O); print(O.round(2).to_string()); a = base["0.5x", "all pieces"][0, 3]; v = {"same or touching at 0.5x, %": a, "check 1 passes": bool(a >= 90), "clear changes": int(O.clear.sum()), "check 2 passes": bool(not O.clear.any())}; (od / "verdict.json").write_text(json.dumps(v, indent=1)); say(json.dumps(v))


if __name__ == "__main__":
    main()
