"""Phase 1 check, step 1: made-up plays with known cuts (CLAUDE_phase1_check.md section 4, LOG.md 2026-12-24). Set A: known turns, for path and angle. Set B: known speed changes, for speed.

    .venv/bin/python -m p1.check1_made sample FOLDER    150 plays a set
    .venv/bin/python -m p1.check1_made                  -> out/reports/phase1_check/step1/"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit

from . import check1_setup as S, cutnoise as N, pieces as P, turncut as T
from .check1_pieces import DRAWS, SIZE, cut, name, random_like, where
from .common import load_config
from .speed import speed_accel

SEED_A, SEED_B, PLAYS, LINE = 20261228, 20261229, 6000, .4
LEVELS = {"no noise": 0., "0.5x": .5, "1x": 1.}
SIZES, LENGTHS, LEVEL, FASTEST, SPEED = (.1, .2, .3, .5, .8, 1.5, 3., 5.), (3, 5, 8, 12, 20, 30), (0, 5, 10, 20), 7., (1., 9.5)
SIX = ("WR", "TE", "DB", "EDGE", "DL", "OL")


# ---------------------------------------------------------------- matching
@njit(cache=True)
def meet(lo, hi, c, tol=2.):
    """Right answers (anywhere from lo to hi, frames) and cuts c, one to one, closest first. -> for every answer its cut, or -1."""
    to, used = np.full(len(lo), -1), np.zeros(len(c), np.bool_)
    while True:
        best, p, q = tol + 1e-9, -1, -1
        for i in range(len(lo)):
            if to[i] >= 0: continue
            for j in range(len(c)):
                d = max(lo[i] - c[j], c[j] - hi[i], 0.)
                if not used[j] and d < best: best, p, q = d, i, j
        if p < 0: return to
        to[p] = q; used[q] = True


@njit(cache=True)
def luck(lo, hi, R):
    """Share of the draws (rows of R) in which each answer is met."""
    z = np.zeros(len(lo))
    for r in R: z += meet(lo, hi, r) >= 0
    return z / len(R)


# ---------------------------------------------------------------- set B: the plan and its right answers
def speed_plan(rng, changes):
    """Speed at every frame: level, change, level, ... -> curve."""
    v = [float(rng.uniform(1.5, 9.))]
    if not changes: return np.full(int(rng.integers(30, 81)), v[0])
    v += [v[0]] * int(rng.choice(LEVEL))
    for _ in range(changes):
        while True:
            d = rng.choice(SIZES) * rng.uniform(.9, 1.1) * rng.choice((-1, 1)); L = int(rng.choice([l for l in LENGTHS if abs(d) / l * 10 <= FASTEST])); d = d if SPEED[0] <= v[-1] + d <= SPEED[1] else -d
            if SPEED[0] <= v[-1] + d <= SPEED[1]: break
        a = v[-1]; v += list(a + d * np.cumsum(T.shape(int(rng.integers(2)), L))); v[-1] = a + d; v += [v[-1]] * int(rng.choice(LEVEL))
    return np.array(v + [v[-1]] * max(30 - len(v), 0))


def knots(v):
    """Highs and lows of a curve without noise, with both ends: first and last frame of the level stretch, speed."""
    e = np.r_[0, np.flatnonzero(np.abs(np.diff(v)) > 1e-9) + 1, len(v)]; R = [(a, b - 1, v[a]) for a, b in zip(e[:-1], e[1:])]; return [r for i, r in enumerate(R) if i in (0, len(R) - 1) or (r[2] - R[i - 1][2]) * (R[i + 1][2] - r[2]) < 0]


def right_points(v, line=LINE):
    """Highs and lows between changes of `line` or more. A smaller change inside a bigger one doesn't end it: the smallest change goes first, with both of its ends, until none is under the line.
    -> rows (first frame, last frame, smaller change beside it, frames of that change), and the highs and lows that don't count."""
    K = knots(v); all_ = K[1:-1]
    while len(K) > 1:
        d = [abs(b[2] - a[2]) for a, b in zip(K[:-1], K[1:])]; j = int(np.argmin(d))
        if d[j] >= line: break
        K = K[1:] if j == 0 else K[:-1] if j == len(d) - 1 else K[:j] + K[j + 2:]          # at an end only the end itself goes
    out = []
    for a, b, c in zip(K[:-2], K[1:-1], K[2:]): z = [(abs(b[2] - a[2]), b[0] - a[1]), (abs(c[2] - b[2]), c[0] - b[1])]; out.append((b[0], b[1], *min(z)))
    return np.array(out, float).reshape(-1, 4), np.array([k[:2] for k in all_ if k not in K[1:-1]], float).reshape(-1, 2)


def fit_turns(rng, n, turns):
    """Turns that fit in a play of n frames; one fewer if 200 tries don't."""
    while turns:
        for _ in range(200):
            p = T.plan(rng, turns)
            if T.needs(p) <= n - 1: return p
        turns -= 1
    return T.plan(rng, 0)


# ---------------------------------------------------------------- one play
def w_a(a):
    """Set A. -> rows per right answer, per play and layer, for the drawings."""
    i, speed, first, nt, slow, seed, nm = a; rng = np.random.default_rng([SEED_A, seed]); p = T.plan(rng, nt); assert T.needs(p) <= len(speed) - first; d, t = T.lay(rng, p, speed, first, slow); k, x, y = T.positions(speed, d, rng.uniform(0, 360)); C = P.true_cuts(p, t); C = C[C[:, 3] < 2]; drift = np.abs(p[4]); Z, Q, pic = [], [], {}
    for w, m in LEVELS.items():
        xn, yn = N.add_tracking_noise(x, y, nm, m, np.random.default_rng([SEED_A, 1, i])); c = cut(k, xn, yn); r = np.random.default_rng([SEED_A, 2, i]); pic[w] = (xn, yn, c["angle"], c["path corner"], c["path"])
        inside = lambda f: np.array([((t[:, 0] < g) & (g < t[:, 1])).any() for g in f], bool); bend = lambda f: np.array([drift[(t[:, 0] < g).sum()] > 0 for g in f], bool)
        # angle: start and end of every turn whose slope changes, after the hold at the start
        q = C[C[:, 0] > c["hold"]]; f = c["angle"].astype(float); to = meet(q[:, 0], q[:, 0], f); R = random_like(c, "angle", r); u = np.setdiff1d(np.arange(len(f)), to); io = inside(f[u]); Q.append((i, w, "angle", nt, drift.max(), len(q), len(f), io.sum(), (~io).sum(), 0, 2 * nt - len(C), len(C) - len(q), luck(q[:, 0], q[:, 0], R).sum()))
        for j, z in enumerate(q): n = int(z[4]); Z.append((i, w, "angle", ("start", "end")[int(z[3])], abs(p[0][n]), p[1][n], int(p[2][n]), abs(z[2] - z[1]), to[j] >= 0, (f[to[j]] - z[0]) / 10 if to[j] >= 0 else np.nan, np.nan, 0.)); 
        for j, v in enumerate(luck(q[:, 0], q[:, 0], R)): Z[len(Z) - len(q) + j] = (*Z[len(Z) - len(q) + j][:-1], v)
        # path: one cut per turn, its corner in the turn or 0.2 s from it
        lo, hi = t[:, 0].astype(float), t[:, 1].astype(float); f, g = c["path corner"].astype(float), c["path"]; to = meet(lo, hi, f); R = random_like(c, "path corner", r); l = luck(lo, hi, R); u = np.setdiff1d(np.arange(len(f)), to); io = inside(f[u]); Q.append((i, w, "path", nt, drift.max(), nt, len(f), io.sum(), (~io).sum(), (~io & bend(f[u])).sum(), 0, 0, l.sum()))
        Z += [(i, w, "path", "turn", abs(p[0][j]), p[1][j], int(p[2][j]), np.nan, to[j] >= 0, (g[to[j]] - hi[j]) / 10 if to[j] >= 0 else np.nan, (g[to[j]] - f[to[j]]) / 10 if to[j] >= 0 else np.nan, l[j]) for j in range(nt)]
    return Z, Q, (pic, t, d, speed) if i < 400 else None


def w_b(a):
    """Set B."""
    i, nm = a; rng = np.random.default_rng([SEED_B, i]); v = speed_plan(rng, i % 6); A, small = right_points(v); nt = int(rng.integers(1, 4)) if (i // 6) % 2 else 0; p = fit_turns(rng, len(v), nt); d, t = T.lay(rng, p, v, 0, False) if nt else (np.zeros(len(v)), np.zeros((0, 2))); k, x, y = T.positions(v, d, rng.uniform(0, 360)); Z, Q, pic = [], [], {}
    for w, m in LEVELS.items():
        xn, yn = N.add_tracking_noise(x, y, nm, m, np.random.default_rng([SEED_B, 1, i])); c = cut(k, xn, yn); f = c["speed"].astype(float); to = meet(A[:, 0], A[:, 1], f); R = random_like(c, "speed", np.random.default_rng([SEED_B, 2, i])); l = luck(A[:, 0], A[:, 1], R); u = np.setdiff1d(np.arange(len(f)), to); near = np.array([((small[:, 0] - 2 <= g) & (g <= small[:, 1] + 2)).any() for g in f[u]], bool); turning = np.array([((t[:, 0] - 2 <= g) & (g <= t[:, 1] + 2)).any() for g in f[u]], bool); pic[w] = (c["s"], f)
        Q.append((i, w, nt > 0, i % 6, len(A), len(f), near.sum(), (~near).sum(), (~near & turning).sum(), len(small), l.sum())); late = lambda j: max(f[to[j]] - A[j, 1], 0) + min(f[to[j]] - A[j, 0], 0); Z += [(i, w, nt > 0, A[j, 2], A[j, 3], A[j, 1] > A[j, 0], to[j] >= 0, late(j) / 10 if to[j] >= 0 else np.nan, l[j]) for j in range(len(A))]
    return Z, Q, (pic, v, A) if i < 400 else None


# ---------------------------------------------------------------- tables
def ratio(top, under, draws=1000, seed=0):
    """Sum of top over sum of under, plays redrawn. -> value, low, high."""
    top, under = np.asarray(top, float), np.asarray(under, float); n = len(top)
    if not under.sum(): return (np.nan,) * 3
    W = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), draws); z = (W @ top) / np.where((b := W @ under) > 0, b, np.nan); return top.sum() / under.sum(), *np.nanquantile(z, (.025, .975))


def line(q, z, head):
    """q: plays, z: right answers. -> found, luck, invented, with ranges."""
    n = len(q); one = np.ones(n); f = z.groupby("play").found.sum().reindex(q.play).fillna(0).to_numpy(); o = dict(head, plays=n, **{"right cuts": int(q.right.sum()), "cuts made": int(q.made.sum())})
    for k, (a, b) in {"found, %": (100 * f, q.right), "found by random cuts, %": (100 * q.luck, q.right), "invented per play": (q.made - f, one), "invented per play by random cuts": (q.made - q.luck, one)}.items(): v = ratio(a, b); o |= {k: v[0], f"{k}, low": v[1], f"{k}, high": v[2]}
    return o


def by(z, a, b, A, B):
    """Found and luck by size (a) and length (b)."""
    O = []
    for (h, u, v), q in z.assign(size_group=A(z[a]), length_group=B(z[b])).groupby(["what", "size_group", "length_group"], observed=True): O.append({"what": h, "size": u, "length": v, "right cuts": len(q), "found, %": 100 * q.found.mean(), "by random cuts, %": 100 * q.luck.mean(), "late, s (average)": q.late.mean()})
    return O


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); od, sample = where(); n = 150 if sample else PLAYS; nm = N.noise_model(load_config()); D, Z = S.load("plays", "noisy"); D = D[(D.data == "games") & ~D.is_LB].reset_index(drop=True); Z = Z[(Z.data == "games") & Z.id.isin(D.id)]
    G = {i: (k, x, y) for i, k, x, y in ((int(q.id.iloc[0]), q.k.to_numpy(), q.x.to_numpy(), q.y.to_numpy()) for _, q in Z.groupby("id", sort=False))}; rng = np.random.default_rng(SEED_A); hold = S.load("pieces"); hold = hold[(hold.layer == "angle") & (hold.piece == 1) & (hold.data == "games")].set_index("id").first_frame; D = D[D.id.isin(hold.index)].reset_index(drop=True); free = (D.frames - hold.reindex(D.id).to_numpy()).to_numpy(); pool_ = {p: np.flatnonzero(D.position == p) for p in SIX}; jobs = []
    for i in range(n):
        nt, p, seed = i % 5, SIX[rng.integers(6)], i
        while True:                                         # the plan is made again inside from the same seed
            a = pool_[p]; a = a[free[a] >= T.needs(T.plan(np.random.default_rng([SEED_A, seed]), nt)) + 2]
            if len(a) >= 5: break
            seed += PLAYS
        j = int(D.id[a[rng.integers(len(a))]]); k, x, y = G[j]; jobs.append((i, speed_accel(x, y)[0][k >= 0], int(hold[j]), nt, bool(rng.random() < .5), seed, nm))
    say("set A planned")
    with Pool(9) as pool: A = pool.map(w_a, jobs, chunksize=25); say("set A cut"); B = pool.map(w_b, [(i, nm) for i in range(n)], chunksize=25)
    say("set B cut"); za = pd.DataFrame([r for o in A for r in o[0]], columns=["play", "noise", "row", "what", "size", "frames", "shape", "slope_change", "found", "late", "after_corner", "luck"]); qa = pd.DataFrame([r for o in A for r in o[1]], columns=["play", "noise", "row", "turns", "drift", "right", "made", "extra_inside", "extra_outside", "extra_in_a_bend", "no_change", "in_the_hold", "luck"]); zb = pd.DataFrame([r for o in B for r in o[0]], columns=["play", "noise", "with_turns", "size", "frames", "level", "found", "late", "luck"]); qb = pd.DataFrame([r for o in B for r in o[1]], columns=["play", "noise", "with_turns", "changes", "right", "made", "extra_small", "extra_elsewhere", "extra_in_a_turn", "small_points", "luck"])
    for f, z in (("made_a_answers", za), ("made_a_plays", qa), ("made_b_answers", zb), ("made_b_plays", qb)): z.to_parquet(od / f"{f}.parquet", index=False)
    M, E, W = [], [], []
    for (r, w), q in qa.groupby(["row", "noise"], sort=False): z = za[(za.row == r) & (za.noise == w)]; f = z[z.found]; M.append(line(q, z, {"set": "A", "row": r, "noise": w, "plays with": "all"}) | {"invented inside a turn": q.extra_inside.mean(), "invented outside": q.extra_outside.mean(), "of these in a slow bend": q.extra_in_a_bend.mean() if r == "path" else np.nan, "late, s: average": f.late.mean(), "late, s: middle": f.late.median(), "late, s: 90%": f.late.quantile(.9), "after its corner, s: average": f.after_corner.mean(), "after its corner, s: middle": f.after_corner.median(), "left out: no change of slope": q.no_change.sum(), "left out: in the hold": q.in_the_hold.sum()})
    for (w, h), q in [*((((w, "all"), q)) for w, q in qb.groupby("noise", sort=False)), *(((w, "with turns" if h else "without turns"), q) for (w, h), q in qb.groupby(["noise", "with_turns"], sort=False))]: z = zb[(zb.noise == w) & zb.play.isin(q.play)]; f = z[z.found]; M.append(line(q, z, {"set": "B", "row": "speed", "noise": w, "plays with": h}) | {"invented at a small change": q.extra_small.mean(), "invented elsewhere": q.extra_elsewhere.mean(), "of these in a turn": q.extra_in_a_turn.mean(), "late, s: average": f.late.mean(), "late, s: middle": f.late.median(), "late, s: 90%": f.late.quantile(.9)})
    pd.DataFrame(M).to_csv(od / "made_main.csv", index=False)
    for (r, w), q in qa[qa.turns == 0].groupby(["row", "noise"], sort=False):
        for d, v in q.groupby("drift"): e = ratio(v.made, np.ones(len(v))); E.append({"set": "A", "row": r, "noise": w, "plays": f"no turns, drift {d:g} deg/s", "number": len(v), "invented per play": e[0], "low": e[1], "high": e[2], "plays with one, %": 100 * (v.made > 0).mean(), "by random cuts": e[0]})
    for (w, h), q in qb[qb.changes == 0].groupby(["noise", "with_turns"], sort=False): e = ratio(q.made, np.ones(len(q))); E.append({"set": "B", "row": "speed", "noise": w, "plays": "one speed, " + ("with turns" if h else "straight"), "number": len(q), "invented per play": e[0], "low": e[1], "high": e[2], "plays with one, %": 100 * (q.made > 0).mean(), "by random cuts": e[0]})
    pd.DataFrame(E).drop(columns="by random cuts").to_csv(od / "made_nothing.csv", index=False)
    s_, l_ = (lambda v: v.astype(int)), (lambda v: v.map("{:.1f} s".format, na_action=None) if False else (v / 10)); sb = lambda v: pd.Categorical([name(SIZE["speed"][0], g, "yd/s") for g in np.digitize(v, SIZE["speed"][0][1:-1])], [name(SIZE["speed"][0], g, "yd/s") for g in range(4)], ordered=True); LB = ("0.5 s or less", "0.6 to 1.2 s", "1.3 to 3 s", "over 3 s"); lb = lambda v: pd.Categorical([LB[g] for g in np.digitize(v, (5.5, 12.5, 30.5))], LB, ordered=True)
    for (r, w), z in za.groupby(["row", "noise"], sort=False):
        W += [{"set": "A", "row": r, "noise": w, "plays with": "all"} | o for o in by(z, "size", "frames", s_, l_)]
        if r == "angle": sc = lambda v: pd.Categorical([name(SIZE["angle"][0], g, "deg/s") for g in np.digitize(v, SIZE["angle"][0][1:-1])], [name(SIZE["angle"][0], g, "deg/s") for g in range(4)], ordered=True); W += [{"set": "A", "row": "angle, by change of slope", "noise": w, "plays with": "all"} | o for o in by(z.assign(what="start or end"), "slope_change", "frames", sc, lambda v: np.zeros(len(v)))]
    for w, z in zb.groupby("noise", sort=False):
        for h, q in (("all", z), ("with turns", z[z.with_turns]), ("without turns", z[~z.with_turns])): W += [{"set": "B", "row": "speed", "noise": w, "plays with": h} | o for o in by(q.assign(what="high or low"), "size", "frames", sb, lb)]
    pd.DataFrame(W).to_csv(od / "made_by_size.csv", index=False); say("tables saved"); draw(od, A, B); say("drawn")
    if sample: print(pd.DataFrame(M).iloc[:, :14].round(2).to_string()); print(pd.DataFrame(E).round(2).to_string())


def draw(od, A, B):
    """Three plays of each set at 0.5x noise: the known answers and the cuts."""
    from .speed_explore import BLUE, INK2, ORANGE, plt
    fig, ax = plt.subplots(3, 3, figsize=(15, 12), layout="constrained")
    for j, i in enumerate((22, 63, 104)):
        pic, t, d, v = A[i][2]; x, y, an, co, pa = pic["0.5x"]; b = len(x) - len(v); x, y = x[b:], y[b:]; a = ax[0, j]; a.plot(x, y, color=INK2, lw=1.5)
        for u, w in t: a.plot(x[u:w + 1], y[u:w + 1], color=ORANGE, lw=5, alpha=.5)
        a.plot(x[co], y[co], "o", color=BLUE, ms=8, label="path cut, at its corner"); a.plot(x[pa], y[pa], "x", color=BLUE, ms=8, label="path cut, as saved"); a.set_aspect("equal", "datalim"); a.set_title(f"Set A, play {i}: turns in orange"); a.plot(x[0], y[0], "k^"); j or a.legend(fontsize=8)
        a = ax[1, j]; a.plot(np.arange(len(d)) / 10, d, color=INK2)
        for u, w in t: a.axvspan(u / 10, w / 10, color=ORANGE, alpha=.3)
        for c in an: a.axvline(c / 10, color=BLUE, lw=1)
        a.set_title("Same play: direction, angle cuts in blue"); a.set_xlabel("s"); a.set_ylabel("degrees turned")
        pic, v, R = B[(10, 22, 53)[j]][2]; s, c = pic["0.5x"]; a = ax[2, j]; a.plot(np.arange(len(v)) / 10, v, color=INK2, label="planned speed"); a.plot(np.arange(len(s)) / 10, s, color=BLUE, lw=1, alpha=.7, label="speed after noise and smoothing")
        for u, w, *_ in R: a.axvspan(u / 10 - .05, w / 10 + .05, color=ORANGE, alpha=.3)
        for u in c: a.axvline(u / 10, color=BLUE, lw=1)
        a.set_title(f"Set B, play {(10, 22, 53)[j]}: right answers in orange, cuts in blue"); a.set_xlabel("s"); a.set_ylabel("yd/s"); j or a.legend(fontsize=8)
    fig.savefig(od / "made_examples.png", dpi=90); plt.close(fig)


if __name__ == "__main__":
    main()
