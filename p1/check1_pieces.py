"""Phase 1 check, step 1: do the cuts come back when a real play is changed? (CLAUDE_phase1_check.md section 4, LOG.md 2026-12-24)

    .venv/bin/python -m p1.check1_pieces sample FOLDER    every 40th play
    .venv/bin/python -m p1.check1_pieces                  -> out/reports/phase1_check/step1/

Every frame number is on the original play's clock (0 = snap or first frame of the rep)."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from . import check1_setup as S, pathcut as C, pathcut_step2 as P2, pieces as P, speedfix as X, speedhold as H, together as G
from .common import load_config, out_dir
from .phase2_agree import corners

SEED, DRAWS, SWAPS, LEAST = 20261227, 20, 20, 6
NOISE = {"noise 0.5x": "05", "noise 1x": "1"}
FIRST = {"first 5 frames removed": 5, "first 10 frames removed": 10}
LAST = {"last 5 frames removed": lambda n: 5, "last 10 frames removed": lambda n: 10, "last third removed": lambda n: round(n / 3)}
CHANGES = (*NOISE, *FIRST, *LAST)
ROWS = ("path", "path corner", "speed", "angle")
SIZE = {"path": ((0, 30, 60, 90, 135, 181), "degrees"), "speed": ((0, .8, 1.6, 3, 99), "yd/s"), "angle": ((0, 30, 60, 120, 1e9), "deg/s")}
SPEEDS = (0, 2, 4, 6, 99)
EDGE = ("under 0.5 s", "0.5 to 1 s", "over 1 s")


def where():
    if "sample" in sys.argv: d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "phase1_check", "step1"), False


# ---------------------------------------------------------------- one version of a play
def cut(k, x, y):
    """The cuts of path (saved and corner), speed and angle, and what is needed to describe them."""
    L = G.path_layer(k, x, y, G.settled()[0]); s, _, e = G.speed_layer(k, x, y); _, h, kn, v, _ = G.angle_layer(k, x, y); return {"n": len(s), "s": s, "L": L, "hold": h, "e": e, "kn": kn, "v": v, "path": np.asarray(L["frame"][1:-1], int), "path corner": np.asarray(corners(L)[0], int), "speed": np.asarray(e[1:-1], int), "angle": np.asarray(kn[1:-1], int)}


def sizes(c):
    """How big the change is at every cut: path = how sharp the corner is (degrees), speed = the smaller change beside it (yd/s), angle = change of slope (deg/s)."""
    L, e = c["L"], c["L"]["e"]; d = lambda i, j: np.hypot(*(L["P"][j] - L["P"][i]).T); p = C.turn_deg(d(e[:-2], e[1:-1]), d(e[1:-1], e[2:]), d(e[:-2], e[2:])) if len(e) > 2 else np.zeros(0); sl = np.diff(c["v"]) / np.diff(c["kn"]) * 10 if len(c["kn"]) > 1 else np.zeros(0)
    return {"path": p, "path corner": p, "speed": X.sides(c["s"], c["speed"]).min(1) if len(c["speed"]) else np.zeros(0), "angle": np.abs(np.diff(sl))}


def versions(k, x, y, noisy):
    """{change: (k, x, y, first frame left, last frame left)}, on the original clock before cutting. None if under LEAST frames are left."""
    n = int((k >= 0).sum()); out = {}
    for c, l in NOISE.items(): out[c] = (k, *noisy[l], 0, n - 1)
    for c, r in FIRST.items(): q = k >= r; out[c] = (k[q] - r, x[q], y[q], r, n - 1) if n - r >= LEAST else None
    for c, f in LAST.items(): r = f(n); q = k < n - r; out[c] = (k[q], x[q], y[q], 0, n - 1 - r) if n - r >= LEAST else None
    return out


def came(a, b):
    """Partner within 0.3, and one to one within 0.1, 0.2 and 0.3 s. -> hits (cuts x 3), frames moved within 0.2 s (blank if gone), cuts of b with no partner within 0.2 s."""
    j = [S.came_back(a, b, w)[0] for w in (.1, .2, .3)]; m = np.full(len(a), np.nan); q = j[1] >= 0
    if q.any(): m[q] = b[j[1][q]] - a[q]
    return np.stack([v >= 0 for v in j], 1) if len(a) else np.zeros((0, 3), bool), m, len(b) - int(q.sum())


@njit(cache=True)
def share(a, F, off, js, tol):
    """How often each cut of a has a partner, one to one, in the plays js (their cuts: F[off[j]:off[j + 1]])."""
    z = np.zeros(len(a))
    for j in js: z += P.pair(a, F[off[j]:off[j + 1]], tol) >= 0
    return z / max(len(js), 1)


def random_like(c, row, rng, draws=DRAWS):
    """draws x (as many random cuts as version c has), each layer's smallest piece kept, on c's own clock."""
    m = len(c[row]); n = c["n"]
    if not m: return np.zeros((draws, 0))
    if row in ("path", "path corner"): y = c["L"]["yards"]; return G.reach(y, P2.random_cuts(m, y[-1], "C yards", rng, draws)).astype(float)
    if row == "speed": H_seed(int(rng.integers(2 ** 31))); return np.stack([H.random_cuts(m, n) for _ in range(draws)]).astype(float)
    return np.sort(P.random_places(rng, c["hold"], n - 1, m, draws), 1).astype(float)


@njit(cache=True)
def H_seed(s): np.random.seed(s)


def fits(row, change, f, base, lo, hi):
    """Would the layer's own rule allow a cut here in what is left?"""
    if change in NOISE: return np.ones(len(f), bool)
    if row in ("path", "path corner"): y = base["L"]["yards"]; return y[f] - y[lo] >= 1 - 1e-6 if change in FIRST else np.ones(len(f), bool)
    return (f - lo >= H.C.MIN_LEN) & (hi - f >= H.C.MIN_LEN) if row == "speed" else np.ones(len(f), bool)


def w_play(a):
    i, k, x, y, noisy = a; b = cut(k, x, y); z = sizes(b); rng = np.random.default_rng([SEED, i]); V = versions(k, x, y, noisy); O, Q, F = [], [], {("unchanged", r): b[r] for r in ROWS}; y0 = b["L"]["yards"]
    for c, v in V.items():
        if v is None: continue
        *q, lo, hi = v; w = cut(*q); assert w["n"] == hi - lo + 1
        for r in ROWS:
            f, g = b[r], w[r] + lo; full = b["path"] if r == "path corner" else f; inside = (f > lo) & (f < hi) & (full < hi); a_ = f[inside]; F[c, r] = g; hit, mv, new = came(a_, g); R = random_like(w, r, rng) + lo; old = np.full(len(a_), np.nan)
            if r == "path" and c in NOISE and len(a_):       # the old rule: yards along the original path, nearest cut within 0.5 yd
                kk = np.arange(w["n"]); at = np.interp(np.interp(w["L"]["at"][1:-1], w["L"]["yards"], kk), np.arange(b["n"]), y0); old = P2.nearest(b["L"]["at"][1:-1][inside], at) <= .5
            d = (a_ - lo if c in FIRST else hi - a_) if c not in NOISE else np.full(len(a_), -1)
            Q.append((i, c, r, inside.sum(), len(g), new)); ln = np.arange(len(a_)); chance = share(a_.astype(float), R.ravel(), np.arange(DRAWS + 1) * R.shape[1], np.arange(DRAWS), 2.) if len(a_) else np.zeros(0)
            O.append(pd.DataFrame({"play": i, "change": c, "row": r, "frame": a_, "nth": ln, "size": z[r][inside], "speed": b["s"][a_], "fits": fits(r, c, full[inside], b, lo, hi), "from_edge": d, "hit1": hit[:, 0], "hit": hit[:, 1], "hit3": hit[:, 2], "moved": mv / 10, "random": chance, "old_rule": old.astype(float)}))
    return pd.concat(O, ignore_index=True) if O else None, Q, F, {c: (-1 if v is None else v[4]) for c, v in V.items()}


# ---------------------------------------------------------------- the main chance: other players' plays with the same change
def _init(D, F, last): global _D, _F, _L; _D, _F, _L = D, F, last


def w_others(a):
    """Cuts given as (play, change number, row, frame, nth, all frames scored in that play and change). -> share of other plays that have it, how many there are."""
    seed, T = a; rng = np.random.default_rng([SEED, 7, seed]); who, _, _ = S.others(_D, np.array([t[3] / 10 for t in T]), rows=np.array([t[0] for t in T])); out = np.full((len(T), 2), np.nan)
    for u, ((i, c, r, f, nth, A), w) in enumerate(zip(T, who)):
        w = w[_L[c][w] >= f]; out[u, 1] = len(w)
        if len(w): out[u, 0] = share(A, *_F[c, r], w if len(w) <= SWAPS else w[rng.choice(len(w), SWAPS, replace=False)], 2.)[nth]
    return out


def chance(D, K, F, last, pool_size=9):
    tasks = []
    for (i, c, r), q in K.groupby(["play", "change", "row"], sort=False): A = q.frame.to_numpy(float); tasks += [(i, c, r, f, n, A) for n, f in enumerate(A)]
    m = 1500; parts = [(j, tasks[j:j + m]) for j in range(0, len(tasks), m)]
    with Pool(pool_size, initializer=_init, initargs=(D, F, last)) as pool: return np.concatenate(pool.map(w_others, parts, chunksize=2))


# ---------------------------------------------------------------- tables
def score(a):
    """One line of a table. q: cuts with player, position, hit, other, random. -> values with 95% ranges, in %."""
    head, q, few_in = a; q = q[q.others >= (1 if few_in else 5)]; n = {"cuts": len(q), "players": q.player.nunique(), "plays": q.play.nunique()}
    if not len(q): return {**head, **n}
    Z = S.ranges(100 * np.c_[q.hit, q.other, q.random, q.hit1, q.hit3, q.hit - q.other, q.hit - q.random], q.player, q.position, every=True); Z = np.c_[Z, S.gain(Z[:, 0], Z[:, 1]), S.gain(Z[:, 0], Z[:, 2])]; lo, hi = np.nanquantile(Z[1:], (.025, .975), 0); N = ("came back", "other plays", "random cuts", "within 0.1 s", "within 0.3 s", "minus other plays", "minus random cuts", "gain over other plays", "gain over random cuts"); v = q.moved.dropna()
    return {**head, **n, **{f"{a}{b}": z[j] for j, a in enumerate(N) for b, z in (("", Z[0]), (", low", lo), (", high", hi))}, "same frame, % of those back": 100 * (v == 0).mean(), "moved, s (middle size)": v.abs().median(), "moved, s (average, + = later)": v.mean()}


def tables(K, Q, D, od, say):
    L = {c: D[c].to_numpy() for c in ("player", "position", "data", "years")}
    for c, v in L.items(): K[c] = v[K.play]; Q[c] = v[Q.play]
    def groups(z):
        for c, q in z.groupby("change", sort=False):
            for s in ("games", "combine"): yield c, s, q[q.data == s]
            if c in NOISE:
                for s in ("combine 2023-24", "combine 2025"): yield c, s, q[q.years == s]
    six = K[K.position != "LB"]; J = []; add = lambda t, z, few=False, **h: J.append(({"table": t, **h}, z, few))
    for r, z in six.groupby("row", sort=False):
        for c, s, q in groups(z):
            h = {"row": r, "change": c, "data": s}; w = q[q.fits]; add("main", w, **h); add("main, few others in", w, True, **h)
            if c not in NOISE:
                add("every cut left", q, **h)
                for g, n in enumerate(EDGE): e = np.where(q.from_edge < 5, 0, np.where(q.from_edge <= 10, 1, 2)); add("from the edge", q[e == g], **h, group=n)
            for p, v in w.groupby("position"): add("position", v, **h, group=p)
            b = np.digitize(w.speed, SPEEDS[1:-1])
            for g in range(len(SPEEDS) - 1): add("speed at the cut", w[b == g], **h, group=name(SPEEDS, g, "yd/s"))
            E, unit = SIZE[r.split()[0]]; b = np.where(np.isfinite(w["size"]), np.digitize(w["size"], E[1:-1]), -1)
            for g in range(len(E) - 1): add("size", w[b == g], **h, group=name(E, g, unit))
    with Pool(9) as pool: T = pd.DataFrame(pool.map(score, J, chunksize=4))
    T.to_csv(od / "cuts_back.csv", index=False); O = []
    for r, z in Q[Q.position != "LB"].groupby("row", sort=False):
        for c, s, q in groups(z): v = S.ranges(q[["before", "after", "new"]], q.player, q.position); O.append({"row": r, "change": c, "data": s, "plays": len(q), **{f"{a}{b}": v[i, j] for j, a in enumerate(("cuts before", "cuts after", "new cuts")) for i, b in enumerate(("", ", low", ", high"))}})
    pd.DataFrame(O).to_csv(od / "new_cuts.csv", index=False); w = six[(six.row == "path") & six.change.isin(NOISE) & (six.data == "games")]; pd.DataFrame([{"change": c, "cuts": len(q), "within 0.5 yd, %": 100 * q.old_rule.mean(), "old report, %": o} for (c, q), o in zip(w.groupby("change", sort=False), (96.47, 92.15))]).to_csv(od / "path_old_rule.csv", index=False)
    n = K[K.fits & (K.position != "LB")]; n.assign(few=n.others < 5).groupby(["row", "change", "data"], sort=False).few.agg(["size", "sum"]).reset_index().rename(columns={"size": "cuts", "sum": "left out: fewer than 5 others"}).to_csv(od / "left_out.csv", index=False); return T


def name(E, g, unit): return f"under {E[1]:g} {unit}" if g == 0 else f"{E[g]:g} {unit} and over" if g == len(E) - 2 else f"{E[g]:g} to {E[g + 1]:g} {unit}"


def counts(D, K, C):
    """Per play, change and row: cuts before, after and new, from the saved cuts. Plays with under LEAST frames left are out."""
    n = D.frames.to_numpy(); at = pd.MultiIndex.from_product([np.arange(len(D)), CHANGES, ROWS], names=["play", "change", "row"]); g = K.groupby(["play", "change", "row"]).hit; Q = pd.DataFrame({"before": g.size().reindex(at, fill_value=0), "after": C[C.change != "unchanged"].groupby(["play", "change", "row"]).size().reindex(at, fill_value=0), "back": g.sum().reindex(at, fill_value=0)}).reset_index()
    gone = Q.change.map({c: FIRST[c] for c in FIRST}).fillna(0).to_numpy(float).copy()
    for c, f in LAST.items(): q = (Q.change == c).to_numpy(); gone[q] = np.array([f(m) for m in n])[Q.play[q]]
    Q = Q[n[Q.play] - gone >= LEAST].reset_index(drop=True); Q["new"] = Q.after - Q.back; return Q.drop(columns="back")


def again():
    """Only the tables, from the saved cuts and scores."""
    od, _ = where(); D = S.load("plays"); D = D if isinstance(D, pd.DataFrame) else D[0]; K = pd.read_parquet(od / "scored.parquet"); tables(K, counts(D, K, pd.read_parquet(od / "cuts.parquet")), D, od, print)


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); od, sample = where(); D, X_, Z = S.load("plays", "pieces", "noisy")
    if sample: D = D.iloc[::40].reset_index(drop=True); Z = Z.merge(D[S.KEY], on=S.KEY)
    at = pd.MultiIndex.from_frame(D[S.KEY]); i = at.get_indexer(pd.MultiIndex.from_frame(Z[S.KEY])); o = np.flatnonzero(np.r_[True, i[1:] != i[:-1], True]); assert len(o) - 1 == len(D) and (i >= 0).all(); A = {c: Z[c].to_numpy() for c in ("k", "x", "y", "x_05", "y_05", "x_1", "y_1")}; jobs = [(int(i[a]), A["k"][a:b], A["x"][a:b], A["y"][a:b], {l: (A[f"x_{l}"][a:b], A[f"y_{l}"][a:b]) for l in NOISE.values()}) for a, b in zip(o[:-1], o[1:])]; jobs.sort(key=lambda j: j[0]); say(f"{len(jobs):,} plays read")
    with Pool(9) as pool: out = pool.map(w_play, jobs, chunksize=40)
    say("every play changed and cut again"); K = pd.concat([o[0] for o in out if o[0] is not None], ignore_index=True); Q = pd.DataFrame([q for o in out for q in o[1]], columns=["play", "change", "row", "before", "after", "new"]); F = {(c, r): (np.concatenate([np.asarray(o[2].get((c, r), ()), float) for o in out]), np.r_[0, np.cumsum([len(o[2].get((c, r), ())) for o in out])]) for c in ("unchanged", *CHANGES) for r in ROWS}; last = {c: np.array([o[3][c] for o in out]) for c in CHANGES}
    # the unchanged cuts are the saved ones
    B = X_[X_.finished & X_.layer.isin(("path", "speed", "angle"))].merge(D[S.KEY].assign(play=np.arange(len(D))), on=S.KEY).sort_values(["play", "piece"], kind="stable"); bad = 0
    for l in ("path", "speed", "angle"): q = B[B.layer == l]; f, off = F["unchanged", l]; bad += not (np.array_equal(q.last_frame.to_numpy(float), f) and np.array_equal(np.bincount(q.play, minlength=len(D)), np.diff(off)))
    q = B[B.layer == "path"]; bad += not np.array_equal(q.corner_frame.to_numpy(float), F["unchanged", "path corner"][0]); assert not bad, "cuts before the change are not the saved ones"; say("cuts before the change equal the saved ones")
    K[["other", "others"]] = chance(D, K, F, last); say(f"{len(K):,} cuts compared with other plays"); left = pd.DataFrame([{"change": c, "plays with under 6 frames left": int((v < 0).sum())} for c, v in last.items()]); left.to_csv(od / "too_short.csv", index=False)
    pd.concat([pd.DataFrame({"play": np.repeat(np.arange(len(D)), np.diff(off)), "change": c, "row": r, "frame": f.astype(int)}) for (c, r), (f, off) in F.items()]).to_parquet(od / "cuts.parquet", index=False); K.to_parquet(od / "scored.parquet", index=False); T = tables(K, Q, D, od, say); say("tables saved")
    if sample: print(T[T.table == "main"][["row", "change", "data", "cuts", "came back", "other plays", "random cuts"]].round(1).to_string())


if __name__ == "__main__":
    again() if "tables" in sys.argv else main()
