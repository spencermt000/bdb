"""Phase 1 check, step 1: main numbers worked out again with separate code (LOG.md, 2026-12-24). Cuts of changed plays come from the plain code in check1_setup_check, matching and averages are written again here.

    .venv/bin/python -m p1.check1_pieces_check     -> out/reports/phase1_check/step1/checks.csv"""
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import check1_made as M, speedfix as X
from .check1_setup import load
from .check1_setup_check import better_nearby, path, speed_cuts
from .common import load_config, out_dir
from .phase2_check import facing, smooth_all

AGAIN, SOME = 30, 400                                       # plays cut again per kind of data; cuts whose other plays are all counted
CHANGE = {"noise 0.5x": 0, "noise 1x": 0, "first 5 frames removed": 5, "first 10 frames removed": 10, "last 5 frames removed": -5, "last 10 frames removed": -10, "last third removed": "third"}


def pairs(a, b, tol=2):
    """All pairs within tol, sorted by distance, each cut used once. -> {number in a: number in b}."""
    P = sorted((abs(u - v), i, j) for i, u in enumerate(a) for j, v in enumerate(b) if abs(u - v) <= tol); got, used = {}, set()
    for _, i, j in P:
        if i not in got and j not in used: got[i] = j; used.add(j)
    return got


def edges(change, n):
    r = CHANGE[change]
    if r == "third": return 0, n - 1 - round(n / 3)
    return (r, n - 1) if r >= 0 else (0, n - 1 + r)


def w_again(a):
    """One play: every change made on raw x and y, cut by the plain code, against the saved cuts."""
    k, x, y, noisy, saved, v, T = a; n = int((k >= 0).sum()); O = []
    for c in CHANGE:
        lo, hi = edges(c, n); xx, yy = noisy.get(c, (x, y)); q = (k <= hi) & ((k >= lo) if lo else np.ones(len(k), bool)); kk, xx, yy = k[q] - lo, xx[q], yy[q]
        if hi - lo + 1 < 6: continue
        z = int((kk < 0).sum()); S = smooth_all(xx, yy); s = np.hypot(S[z:, 2], S[z:, 3]); mine = {"path": [q[0] + lo for q in path(S[z:, :2], v, T)[1:]], "speed": [f + lo for f in speed_cuts(s)]}
        for r, m in mine.items():
            b = saved[c, r]; tie = len(m) == len(b) and all(u == w or (r == "speed" and abs(s[u - lo] - s[w - lo]) < 1e-5) for u, w in zip(m, b)); O.append((r, c, list(m) != list(b) and not tie, 1))
        d, h = facing(S, z)
        if len(saved[c, "angle"]): O.append(("angle", c, better_nearby(d[h:] - d[h], [0, *[f - lo - h for f in saved[c, "angle"]], len(d) - 1 - h]) > 1e-4, 1))
    return O


def average(d, col):
    """Plain averages: cuts inside a player, players inside a position, positions."""
    return 100 * d.groupby(["position", "player"])[col].mean().groupby("position").mean().mean()


def main():
    t0 = time.time(); od = out_dir(load_config(), "reports", "phase1_check", "step1"); rep = load_config()["paths"]["out"] / "reports"; D, Z = load("plays", "noisy"); C = pd.read_parquet(od / "cuts.parquet"); T = pd.read_csv(od / "cuts_back.csv"); K = pd.read_parquet(od / "scored.parquet"); O = []; say = lambda n, bad, of, more="": (O.append({"check": n, "wrong": int(bad), "of": int(of), "note": more}), print(f"{time.time() - t0:4.0f} s  {'ok ' if not bad else 'BAD'} {n}: {bad:,} of {of:,} {more}", flush=True))
    # 1. an unchanged play keeps every cut, by the same scoring
    say("unchanged plays: cuts that don't come back", sum(len(pairs(q, q)) != len(q) for q in C[C.change == "unchanged"].groupby(["row", "play"]).frame.apply(list).sample(3000, random_state=0)), 3000)
    # 2. changed plays cut again by plain code
    rng = np.random.default_rng(4); pick = np.concatenate([rng.choice(np.flatnonzero(D.years == w), AGAIN, replace=False) for w in ("games", "combine 2023-24", "combine 2025")]); by = {k: v for k, v in Z[Z.id.isin(D.id[pick])].groupby(["data", "id"])}; cs = {k: v.frame.tolist() for k, v in C[C.play.isin(pick)].groupby(["play", "change", "row"])}; v = json.loads((rep / "path/step2/settings.json").read_text())["C yards, few"]; shapes = np.load(rep / "path/step4/average_shapes.npz")["C yards|few|4%"]; jobs = []
    for i in pick: q = by[D.data[i], D.id[i]]; jobs.append((q.k.to_numpy(), q.x.to_numpy(), q.y.to_numpy(), {"noise 0.5x": (q.x_05.to_numpy(), q.y_05.to_numpy()), "noise 1x": (q.x_1.to_numpy(), q.y_1.to_numpy())}, {(c, r): cs.get((i, c, r), []) for c in CHANGE for r in ("path", "speed", "angle")}, v, shapes))
    with Pool(9) as pool: R = pd.DataFrame([o for q in pool.map(w_again, jobs, chunksize=2) for o in q], columns=["row", "change", "wrong", "of"])
    for r, q in R.groupby("row"): say(f"{r}: changed plays cut again" + (" (weaker: no small change to a cut fits better)" if r == "angle" else ""), q.wrong.sum(), len(q), f"{len(pick)} plays")
    # 3. came back: matched again from the saved cuts, all plays, averages by hand
    L = {c: D[c].to_numpy() for c in ("player", "position", "data", "years")}
    for c in ("noise 1x", "first 10 frames removed", "last third removed"):
        for r in ("path", "path corner", "speed", "angle"):
            q = K[(K.change == c) & (K.row == r)]; new = C[(C.change == c) & (C.row == r)].groupby("play").frame.apply(list); hit = []
            for i, f in q.groupby("play", sort=False).frame: g = pairs(f.tolist(), new.get(i, [])); hit += [j in g for j in range(len(f))]
            q = q.assign(again=hit, **{k: w[q.play] for k, w in L.items()}); q = q[q.fits & (q.position != "LB") & (q.others >= 5)]
            for s in ("games", "combine"): old = T[(T.table == "main") & (T.row == r) & (T.change == c) & (T.data == s)].iloc[0]; z = q[q.data == s]; g = average(z, "again"); say(f"{r}, {c}, {s}: came back", abs(g - old["came back"]) > .05 or len(z) != old.cuts, 1, f"{g:.1f} and {old['came back']:.1f}%")
    # 4. other plays: every other play counted, not 20 drawn
    n = D.frames.to_numpy()
    for c in ("noise 0.5x", "last third removed"):
        new = {r: {i: sorted(f) for i, f in C[(C.change == c) & (C.row == r)].groupby("play").frame} for r in ("path", "speed", "angle")}; end = np.array([edges(c, m)[1] for m in n])
        for r in new:
            q = K[(K.change == c) & (K.row == r) & K.fits & (K.others >= 5)].sample(SOME, random_state=3); mine = {i: f.tolist() for i, f in K[(K.change == c) & (K.row == r) & K.play.isin(q.play)].groupby("play").frame}; full, wrong = [], 0
            for t in q.itertuples():
                i, f = t.play, t.frame; w = np.flatnonzero((L["data"] == L["data"][i]) & (L["position"] == L["position"][i]) & (D.drill.to_numpy() == D.drill[i]) & (L["player"] != L["player"][i]) & (np.minimum(n, n[i]) >= .8 * np.maximum(n, n[i]) - 1e-9) & (end >= f) & (n - 1 >= f)); wrong += len(w) != t.others; A = mine[i]; full.append(np.mean([A.index(f) in pairs(A, new[r].get(j, [])) for j in w]))
            d = 100 * (q.other.to_numpy() - np.array(full)); say(f"{r}, {c}: how many other plays", wrong, SOME); say(f"{r}, {c}: 20 drawn against every other play, average", abs(d.mean()) > 2.5, 1, f"{100 * q.other.mean():.1f} and {100 * np.mean(full):.1f}%")
    # 5. made-up plays: right answers of set B by going through the curve, and found again from the drawings' cuts
    bad = tot = 0
    for i in range(M.PLAYS): cur = M.speed_plan(np.random.default_rng([M.SEED_B, i]), i % 6); A, _ = M.right_points(cur); f = X.found(cur, .4); bad += not (len(f) == len(A) and all(a - 1e-9 <= u <= b for u, (a, b, *_) in zip(f, A))); tot += 1
    say("set B: right highs and lows found another way", bad, tot, "plays"); qb, zb, qa, za = (pd.read_parquet(od / f"{f}.parquet") for f in ("made_b_plays", "made_b_answers", "made_a_plays", "made_a_answers")); say("set B: rows that don't add up", ((qb.made - qb.extra_small - qb.extra_elsewhere).sum() != zb.found.sum()) + (qb.right.sum() != len(zb)), 2); say("set A: rows that don't add up", ((qa.made - qa.extra_inside - qa.extra_outside).sum() != za.found.sum()) + (qa.right.sum() != len(za)), 2)
    # turns: the slope of the planned direction changes at the start and at the end, and nowhere else outside the turns
    from . import turncut as T_
    bad = 0
    for i in range(1000):
        r = np.random.default_rng([9, i]); p = T_.plan(r, i % 5); n_ = T_.needs(p) + int(r.integers(2, 40)); d, t = T_.lay(r, p, np.full(n_, 5.), 0, False); s = np.r_[np.nan, np.diff(d)]; j = np.flatnonzero(np.abs(np.diff(s[1:])) > 1e-9) + 1; ends = {*t[:, 0].tolist(), *t[:, 1].tolist()}; bad += any(u not in ends and not ((t[:, 0] < u) & (u < t[:, 1])).any() for u in j)
    say("set A: changes of slope that are no start, end or part of a turn", bad, 1000, "plays"); pd.DataFrame(O).to_csv(od / "checks.csv", index=False); print("ALL OK" if not any(o["wrong"] for o in O) else "SOMETHING DIFFERS")


if __name__ == "__main__":
    main()
