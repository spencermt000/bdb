"""Phase 2, A1: his own numbers against the types' averages, on one frame.

    .venv/bin/python -m p1.phase2_own sample    1 play in 40, times only
    .venv/bin/python -m p1.phase2_own           -> out/reports/phase2/A1
    .venv/bin/python -m p1.phase2_own added     then fill B without direction, on the same frames (added to the same tables)"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import together4 as T4
from .common import load_config, out_dir
from .phase2_frequency import slid_rows, slides, weigh
from .phase2_rows import DRAWS, FULL, LAYERS, PAST, SEED, SETS, SIDES, Rows

EACH, SHORTEST, LEAST = 5, 8, 10
ROWS = (*FULL, "past only", "positions and lengths")
NO4, ADDED = LAYERS[:3], "fill B, no direction"


def pick(play, ok, rng, n=EACH):
    """n random rows of every play, among ok."""
    i = np.flatnonzero(ok); i = i[np.argsort(rng.random(len(i)))]; k = pd.Series(play[i]).groupby(play[i]).cumcount().to_numpy(); return np.sort(i[k < n])


def slid(play, ok, rng, shortest=SHORTEST):
    """play: play number per row, rows of a play together and in order. ok: rows of the stretch. -> rows of the stretches that are long enough, and per row the row each of the four layers takes its value from."""
    i = np.flatnonzero(ok); p = play[i]; new = np.r_[True, p[1:] != p[:-1]]; st = np.flatnonzero(new); n = np.diff(np.r_[st, len(p)]); h = slides(n, rng); at = np.stack([i[slid_rows(st, n, h[:, j])] for j in range(4)], 1); keep = np.repeat(n >= shortest, n); return i[keep], at[keep]


def trees(X, y, w, fold, K):
    """Chances of y for players not learned from. Each fold: the next fold decides when to stop, the other three are learned from. -> chances, plain shares."""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    p, b = np.zeros((len(y), K)), np.zeros((len(y), K))
    for f in range(5):
        n, v = fold == f, fold == (f + 1) % 5; t = ~n & ~v
        if not n.any(): continue
        m = np.bincount(y[~n], w[~n], K) + 1e-3 * w[~n].sum() / K; m /= m.sum(); b[n] = m; v = v & np.isin(y, np.unique(y[t])); h = H(learning_rate=.1, max_leaf_nodes=31, min_samples_leaf=40, max_iter=200, l2_regularization=10., early_stopping=True, n_iter_no_change=10, random_state=0).fit(X[t], y[t], sample_weight=w[t], X_val=X[v], y_val=y[v], sample_weight_val=w[v]); q = np.zeros((n.sum(), K)); q[:, h.classes_] = h.predict_proba(X[n]); p[n] = .999 * q + .001 * m
    return p, b


def w_job(a):
    """One question, one row. -> scores over redraws: all positions the same, and each position."""
    t0 = time.time(); key, file, cols = a; q = np.load(file.with_suffix(".npz")); X = np.load(file.with_suffix(".npy"), mmap_mode="r")[:, cols]; po, pl, fold = q["position"], q["player"], q["fold"]; lv, y = np.unique(q["y"], return_inverse=True); p, b = trees(np.asarray(X), y, weigh(po), fold, len(lv)); up, who = np.unique(pl, return_inverse=True); pos = po[np.unique(who, return_index=True)[1]]; D = T4.redraws(pos, DRAWS, SEED); r = np.arange(len(y)); Z = T4.per_player(np.c_[-np.log(p[r, y]), -np.log(b[r, y]), p.argmax(1) == y, b.argmax(1) == y], who, len(up)); S = {"all": T4.over_positions(Z, pos, D)}
    for g in np.unique(pos): m = pos == g; S[g] = T4.over_positions(Z[m], pos[m], D[:, m])
    return key, S, {"used": len(y), "players": len(up), "answers": len(lv)}, time.time() - t0


def tasks(R, side, s, d, rng):
    """Every question of a side and set: its rows saved once, and one job per row."""
    Z = R.Z; ok = (Z.data == side).to_numpy() & R.used(s); play = np.unique(Z.data + Z.id.astype(str), return_inverse=True)[1]; J = []; every = list(dict.fromkeys(c for r in ROWS for c in R.columns(r, side))); at = {c: i for i, c in enumerate(every)}
    def save(name, rows, y, extra=None):
        f = Path(d) / f"{side}_{SETS.index(s)}_{name.replace(' ', '_')}"; M = R.raw(every, rows)
        if extra is not None: M = np.c_[M, extra]
        np.save(f.with_suffix(".npy"), M); one = rows if rows.ndim == 1 else rows[:, 0]; np.savez(f.with_suffix(".npz"), y=y, **{c: Z[c].to_numpy()[one].astype(str if c == "position" else int) for c in ("position", "player", "fold")}); return f
    r = pick(play, ok, rng); asks = [("position", r, Z.position.to_numpy(str)[r]), ("moment", r, Z.moment.to_numpy(str)[r])]
    lab, m = ("route", pick(play, ok & Z.before.to_numpy() & (Z.route != "").to_numpy(), rng)) if side == "games" else ("drill", r); e = Z[lab].to_numpy(str)[m]; c = pd.Series(Z.player.to_numpy()[m]).groupby(e).nunique(); k = np.isin(e, c[c >= LEAST].index) & (e != ""); asks.append((lab, m[k], e[k]))
    for n, i, y in asks:
        if len(np.unique(y)) < 2: continue
        f = save(n, i, y, Z.sec.to_numpy()[i]); J += [((side, s, n, q), f, [at[c] for c in R.columns(q, side)]) for q in (*ROWS, ADDED)] + ([((side, s, n, "time since snap alone"), f, [len(every)])] if n != "moment" else [])
    i, to = slid(play, ok & ~Z.held.to_numpy(), rng); w = np.isin(np.arange(len(i)), pick(play[i], np.ones(len(i), bool), rng)); x = np.isin(np.arange(len(i)), pick(play[i], np.ones(len(i), bool), rng)); rows = np.r_[np.repeat(i[w][:, None], 4, 1), to[x]]; f = save("real or slid", rows, np.r_[np.ones(w.sum(), int), np.zeros(x.sum(), int)])
    # the player of a slid row is the player of its play: every layer comes from the same play
    J += [((side, s, "real or slid", q), f, [at[c] for c in R.columns(q, side)]) for q in ROWS] + [((side, s, "real or slid, without layer 4", q), f, [at[c] for c in R.columns(q, side, NO4)]) for q in (*FULL, "positions and lengths")]
    return J


def main():
    small, added = "sample" in sys.argv, "added" in sys.argv; t0 = time.time(); od = out_dir(load_config(), "reports", "phase2", "A1"); R = Rows(40 if small else 1); rng = np.random.default_rng([SEED, 20]); O, clock = [], []
    with tempfile.TemporaryDirectory() as d:
        J = [j for g in SIDES for s in SETS for j in tasks(R, g, s, d, rng)]; J = [j for j in J if (j[0][3] in (ADDED, "fill A") and not j[0][2].startswith("real"))] if added else [j for j in J if j[0][3] != ADDED]; print(f"{time.time() - t0:.0f} s  {len(J)} jobs", flush=True); J.sort(key=lambda j: (j[0][2] != "drill", j[0][3] != "fill A and B", j[0][0])); t1 = time.time()
        with Pool(12) as pool:
            for k, S, info, sec in pool.imap_unordered(w_job, J, chunksize=1):
                O.append((k, S, info)); clock.append({"side": k[0], "frames": k[1], "guessed": k[2], "row": k[3], "seconds": sec})
                if len(O) % 25 == 0: print(f"{time.time() - t0:.0f} s  {len(O)} done", flush=True)
        print(f"{time.time() - t1:.0f} s for the jobs, {sum(c['seconds'] for c in clock):.0f} processor seconds", flush=True)
    c = pd.DataFrame(clock)
    if small: print(c.groupby(["side", "guessed"]).seconds.agg(["sum", "max"]).round(1).to_string()); return
    if not added: c.to_csv(od / "times.csv", index=False)
    got = {k: S for k, S, _ in O}; info = {k: i for k, _, i in O}; rg = lambda v: (v[0], *np.quantile(v[1:], (.025, .975))); un = lambda v: 100 * (1 - v[:, 0] / v[:, 1]); T, G = [], []
    for k in sorted(got):
        for p, v in got[k].items():
            a, b = rg(un(v)), rg(100 * v[:, 2]); base = dict(zip(("data", "frames", "guessed", "row"), k)) | {"position": p}; T.append(base | info[k] | {"uncertainty gone, %": a[0], "low": a[1], "high": a[2], "guessed right, %": b[0], "right, low": b[1], "right, high": b[2], "always the most common, %": 100 * v[0, 3]})
            for x in ("fill A", "positions and lengths", "time since snap alone"):
                o = got.get((*k[:3], x), {}).get(p)
                if o is not None and x != k[3]: g, h = rg(un(v) - un(o)), rg(100 * (v[:, 2] - o[:, 2])); G.append(base | {"minus": x, "uncertainty gone, points": g[0], "low": g[1], "high": g[2], "guessed right, points": h[0], "right, low": h[1], "right, high": h[2]})
    T, G = pd.DataFrame(T), pd.DataFrame(G)
    if added:
        old = pd.read_csv(od / "scores.csv"); k = ["data", "frames", "guessed", "row", "position"]; m = T[T.row == "fill A"].merge(old, on=k); assert len(m) and np.allclose(m["guessed right, %_x"], m["guessed right, %_y"]), "not the same frames"; T = pd.concat([old[old.row != ADDED], T[T.row == ADDED]]); o = pd.read_csv(od / "differences.csv"); G = pd.concat([o[o.row != ADDED], G[G.row == ADDED]])
    T.to_csv(od / "scores.csv", index=False); G.to_csv(od / "differences.csv", index=False); print(f"{time.time() - t0:.0f} s  saved")


if __name__ == "__main__":
    main()
