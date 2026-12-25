"""v3.0 features, step 3: what does each feature add that the others in its layer don't? (CLAUDE_v3.0_features.md section 7, LOG.md 2026-12-24)

    .venv/bin/python -m p1.feat3_adds sample FOLDER     every 10th play, learning on 6,000 windows
    .venv/bin/python -m p1.feat3_adds                   -> out/reports/v3/features/step3/"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import feat3_related as R, feat3_setup as S
from .common import load_config, out_dir

SEEDS, FOLDS, LEARN, STOP, DRAWS = (20261231, 20261232), 5, 40000, 3, 1000
LAYERS = {"speed": [S.COL[k] for k in ("1", "7", "9", "10", "15", "17", "36", "41a")], "angle": [S.COL[k] for k in ("20", "24", "34", "36", "38", "53")]}
BOTH = [n for n in S.NAMES if n in {c for v in LAYERS.values() for c in v}]
SIZE, BESIDE = S.COL["19"], [S.COL["59"], S.COL["60"]]      # only its size is rebuilt; saved beside, out of the averages
SIDES = ("both", "games", "combine")
D = {}                                                      # in every worker: the shared arrays


# ================================================================ one model
def deal(player, position, seed):
    """Players into 5 folds, inside each position. -> fold of every row."""
    rng = np.random.default_rng(seed); u, i = np.unique(player, return_index=True); f = np.zeros(len(u), int)
    for p in np.unique(position[i]): q = np.flatnonzero(position[i] == p); f[q[rng.permutation(len(q))]] = (np.arange(len(q)) + rng.integers(FOLDS)) % FOLDS
    return f[np.searchsorted(u, player)]


def pick(cell, n, seed):
    """Rows to learn from: the same number of every cell (position and side), or all of a cell that has fewer."""
    rng = np.random.default_rng([seed, 1]); c = np.unique(cell); m = n // len(c); return np.sort(np.concatenate([rng.permutation(np.flatnonzero(cell == k))[:m] for k in c]))


def straight(A, y, B):
    """Ordinary least squares on ranks. Blank = the average, with a column that says so."""
    f = lambda M: np.c_[np.ones(len(M)), np.where(np.isnan(M), .5, M), np.isnan(M)]; return f(B) @ np.linalg.lstsq(f(A), y, rcond=None)[0]


def guess(a):
    """One feature guessed from others, one seed, one fold. -> key, squared misses per player and side."""
    kind, target, inputs, s, fold, model = a; Z = D[kind]; y, f = Z["ranks"][:, target], Z["folds"][s]; learn = Z["learn"][s]; a_ = learn[(f[learn] != fold) & ~np.isnan(y[learn])]; b = np.flatnonzero((f == fold) & ~np.isnan(y)); X = Z["ranks" if model == "line" else "values"]
    A, B, i = X[a_][:, inputs], X[b][:, inputs], Z["who"][b]
    p = straight(A, y[a_], B) if model == "line" else HistGradientBoostingRegressor(max_iter=200, learning_rate=.1, max_leaf_nodes=31, min_samples_leaf=50, early_stopping=False, random_state=[*SEEDS][s] % 2 ** 31).fit(A, y[a_]).predict(B); return (kind, target, inputs, s, model), np.bincount(i, Z["w"][b] * (y[b] - p) ** 2, 2 * Z["players"])


def start(folder):
    for f in Path(folder).glob("*.npy"): k, n = f.stem.split("|"); D.setdefault(k, {})[n] = np.load(f, mmap_mode="r" if n in ("values", "ranks") else None)
    for Z in D.values(): Z["players"] = int(Z["players"])


# ================================================================ scores
def spread(y, w, who, n):
    """Per player and side: weight, weighted sum and sum of squares of a feature's ranks."""
    q = ~np.isnan(y); return np.stack([np.bincount(who[q], w[q] * y[q] ** k, 2 * n) for k in range(3)])


def share(miss, T, side, draw=None):
    """1 - misses / spread around the side's own average. miss: 2 x players (games, combine), T: 3 x 2 x players. draw: draws x players, how often each player is drawn."""
    k = slice(None) if side == "both" else [SIDES.index(side) - 1]; one = np.ones((1, miss.shape[1])) if draw is None else draw; m = one @ miss[k].sum(0); a, b, c = (one @ T[j][k].sum(0) for j in range(3)); v = 1 - m / (c - b ** 2 / a); return float(v[0]) if draw is None else v


def redraws(position, n=DRAWS, seed=SEEDS[0]):
    """How often each player is drawn, inside positions."""
    rng = np.random.default_rng(seed); out = np.zeros((n, len(position)))
    for p in np.unique(position): q = np.flatnonzero(position == p); out[:, q] = rng.multinomial(len(q), np.full(len(q), 1 / len(q)), n)
    return out


class Models:
    """Runs every model once and keeps its misses."""
    def __init__(self, pool): self.pool, self.done = pool, {}

    def need(self, jobs):
        """jobs: (kind, target, inputs, seed number, model)."""
        new = [j for j in dict.fromkeys(jobs) if j not in self.done]; got = {}
        for k, m in self.pool.imap_unordered(guess, [(*j[:4], f, j[4]) for j in new for f in range(FOLDS)], chunksize=2): got[k] = got.get(k, 0) + m
        self.done |= {k: v.reshape(2, -1) for k, v in got.items()}; return len(new)


def take_out(M, kind, layer, T, say):
    """The order for each seed: the most replaceable one goes, until 3 are left. -> rows: seed that chose, step, who is in, who goes, and what both seeds say about everyone."""
    path = {s: tuple(R.NAMES.index(c) for c in LAYERS[layer]) for s in range(len(SEEDS))}; O = []; left = lambda L, c: tuple(x for x in L if x != c)
    for step in range(len(LAYERS[layer]) - STOP + 1):
        M.need([(kind, c, left(L, c), s, "trees") for L in set(path.values()) for c in L for s in range(len(SEEDS))])
        for s, L in path.items():
            v = {(c, z): share(M.done[kind, c, left(L, c), z, "trees"], T[c], "both") for c in L for z in range(len(SEEDS))}; out = max(L, key=lambda c: v[c, s]) if len(L) > STOP else -1
            O += [{"kind": kind, "layer": layer, "order_of_seed": s + 1, "step": step, "features_in": len(L), "feature": R.NAMES[c], "seed_1": v[c, 0], "seed_2": v[c, 1], "goes": c == out} for c in L]; path[s] = left(L, out)
        say(f"{kind}, {layer}: step {step}")
    return O


# ================================================================ making it
def shared(X, folder, kind, learn):
    """The arrays every worker reads."""
    V = X[R.NAMES].to_numpy(float).copy(); V[:, R.NAMES.index(SIZE)] = np.abs(V[:, R.NAMES.index(SIZE)]); w = X.weight.to_numpy(); Q = np.full_like(V, np.nan)
    for j, v in enumerate(V.T): ok = ~np.isnan(v); Q[ok, j] = R.ranks(R.codes(v)[ok], w[ok])
    u, i = np.unique(X.player.to_numpy(), return_inverse=True); com = (X.data == "combine").to_numpy(int); pos = X.position.to_numpy(str); cell = np.char.add(pos, com.astype(str)); folds = np.stack([X.fold.to_numpy(int), deal(X.player.to_numpy(), pos, SEEDS[1])]); who = com * len(u) + i
    Z = {"values": V, "ranks": Q, "w": w, "who": who, "folds": folds, "learn": np.stack([pick(cell, learn, s) for s in SEEDS]), "players": np.array(len(u))}
    for n, z in Z.items(): np.save(Path(folder) / f"{kind}|{n}.npy", z)
    return [spread(q, w, who, len(u)).reshape(3, 2, -1) for q in Q.T], pos[np.unique(X.player.to_numpy(), return_index=True)[1]]


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); sample = "sample" in sys.argv; od = Path(sys.argv[sys.argv.index("sample") + 1]) if sample else out_dir(cfg, "reports", "v3", "features", "step3"); od.mkdir(parents=True, exist_ok=True); learn = 6000 if sample else LEARN; T, P = {}, {}; ix = R.NAMES.index
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("back", "sliding"): X = S.load(kind); X = X[X.id % 10 == 0].reset_index(drop=True) if sample else X; T[kind], P[kind] = shared(X, tmp, kind, learn); say(f"{kind}: {len(X):,} windows")
        del X
        with Pool(10, start, (tmp,)) as pool:
            M = Models(pool); O, A, B = [], [], []
            for kind in T:
                for l in LAYERS: O += take_out(M, kind, l, T[kind], say)
            M.need([(k, ix(c), tuple(ix(x) for x in L if x != c), s, "line") for k in T for L in LAYERS.values() for c in L for s in range(len(SEEDS))])
            for k in T:
                draw = redraws(P[k])
                for l, L in LAYERS.items():
                    for c in L:
                        for s in range(len(SEEDS)):
                            m = {q: M.done[k, ix(c), tuple(ix(x) for x in L if x != c), s, q] for q in ("trees", "line")}
                            for g in SIDES: lo, hi = np.quantile(share(m["trees"], T[k][ix(c)], g, draw), (.025, .975)); A.append({"kind": k, "layer": l, "feature": c, "seed": s + 1, "side": g, "replaceable": share(m["trees"], T[k][ix(c)], g), "low": lo, "high": hi, "line": share(m["line"], T[k][ix(c)], g)})
            pd.DataFrame(O).to_csv(od / "order.csv", index=False); pd.DataFrame(A).to_csv(od / "adds.csv", index=False); say(f"main tables, {len(M.done):,} models of 5 folds")
            # what is lost
            sets = {("both", 0, len(BOTH)): tuple(ix(c) for c in BOTH)}
            for r in O:
                if r["kind"] == "back": z = (r["layer"], r["order_of_seed"], r["features_in"]); sets[z] = (*sets.get(z, ()), ix(r["feature"]))
            targets = [ix(c) for c in R.LIST]; n = M.need([("back", c, L, s, "trees") for L in sets.values() for c in targets if c not in L for s in range(len(SEEDS))]); say(f"rebuilding: {n:,} models of 5 folds")
            for (l, o, k), L in sets.items():
                for c in targets:
                    for g in SIDES: B.append({"list": l, "order_of_seed": o, "features_in": k, "feature": R.NAMES[c], "in_list": c in L, "side": g, **{f"seed_{s + 1}": 1. if c in L else share(M.done["back", c, L, s, "trees"], T["back"][c], g) for s in range(len(SEEDS))}})
            pd.DataFrame(B).to_csv(od / "rebuilt.csv", index=False)
    say("saved")


if __name__ == "__main__":
    main()
