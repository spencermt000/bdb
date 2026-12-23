"""Path strategy step 3 (CLAUDE.md): do segments repeat across players? Reports only; no choices, no grouping."""
import argparse
import time
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd
from numba import njit

from . import cutnoise, data, pathcut as C, pathcut_step1 as S1
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import BLUE, INK, INK2, SURF, _plt, group_weights, md, wquantile

ST = C.Settings()
METHODS, LEVELS, SIZES = ("E", "D yards", "C yards"), ("few", "medium"), ("same size", "real yards")
POS = ("WR", "TE", "DB", "EDGE", "DL", "OL")              # in the totals; LB is shown only
N_PT, N_JOIN, K, N_RAND, N_SIM, N_QUERY, N_SHUF, BOOT = 20, 40, 5, 50, 100, 1500, 3, 1000
SIM_LEN, SIM_STRAY, SIM_FLOOR, N_CELL = 1.2, 1.2, 0.05, 5
K_ROUTE, N_LAB = 10, 20
THREADS = 6


# ---------------------------------------------------------------- segments and shapes
@njit(cache=True)
def shapes(F, off, play, i0, i1, n, closed_yd):
    """-> (m, 2n) x then y of n evenly spaced points, start at 0, end (closed: farthest point) to the right; line; stray."""
    m = len(play); X = np.zeros((m, 2 * n)); line = np.zeros(m); st = np.zeros(m)
    for q in range(m):
        P = F[off[play[q]] + i0[q]: off[play[q]] + i1[q] + 1]; L = len(P) - 1; dx, dy = P[L, 0] - P[0, 0], P[L, 1] - P[0, 1]
        line[q] = np.hypot(dx, dy); st[q] = C.stray(P)
        if line[q] < closed_yd:
            b = -1.0
            for k in range(L + 1):
                d = np.hypot(P[k, 0] - P[0, 0], P[k, 1] - P[0, 1])
                if d > b:
                    b = d; dx, dy = P[k, 0] - P[0, 0], P[k, 1] - P[0, 1]
        r = max(np.hypot(dx, dy), 1e-12); c, s = dx / r, dy / r
        for k in range(n):
            u = k * L / (n - 1); a = min(int(u), L - 1); w = u - a
            x = (1 - w) * P[a, 0] + w * P[a + 1, 0] - P[0, 0]; y = (1 - w) * P[a, 1] + w * P[a + 1, 1] - P[0, 1]
            X[q, k] = c * x + s * y; X[q, n + k] = -s * x + c * y
    return X, line, st


def shuffle(T, rng, differ=False):
    """T: play, i0, i1 sorted by play, i0. Each play's lengths in random order (differ: never the real order if avoidable)."""
    p = T.play.to_numpy(); L = (T.i1 - T.i0).to_numpy(); first = np.r_[True, p[1:] != p[:-1]]; start = np.flatnonzero(first)[np.cumsum(first) - 1]
    i0 = T.i0.to_numpy().copy(); new = L.copy(); todo = np.ones(len(T), bool)
    for _ in range(60 if differ else 1):
        o = np.lexsort((rng.random(len(p)), p)); new[todo] = L[o][todo]
        c = np.r_[0, np.cumsum(new)[:-1]]; i0 = c - c[start]
        if not differ:
            break
        same = np.bincount(p, new != L, minlength=p.max() + 1) == 0; todo = same[p]
        if not todo.any():
            break
    return pd.DataFrame({"play": p, "i0": i0, "i1": i0 + new})


class Data:
    """Paths of step 1 as one flat array, and one row of facts per play."""

    def __init__(self, cfg, plays=None, seed=0):
        d = out_dir(cfg, "data"); s = pd.read_parquet(d / "path_segments.parquet", columns=["method", "level", "id", "i0", "i1", "yd", "nfl_id", "pos_group"],
                                                      filters=[("method", "in", [*METHODS, "A"]), ("level", "in", LEVELS)])
        ids = np.sort(s.id.unique())
        if plays:
            ids = np.sort(np.random.default_rng(seed).permutation(ids)[:plays]); s = s[s.id.isin(ids)]
        u = data.game_units(cfg).set_index("unit_id").reindex(ids); assert u.nfl_id.notna().all(), "a play is not a development play"
        pts = pd.read_parquet(d / "path_points.parquet"); pts = pts[pts.id.isin(ids)].sort_values(["id", "i"]); n = pts.groupby("id").size().reindex(ids).to_numpy()
        self.F = pts[["x", "y"]].to_numpy(); self.off = np.r_[0, np.cumsum(n)]; f = s.drop_duplicates("id").set_index("id").reindex(ids)
        assert (f.nfl_id == u.nfl_id).all()
        self.h = (f.yd / (f.i1 - f.i0)).to_numpy(); self.ids = ids; self.player = pd.factorize(u.nfl_id)[0]; self.g = u.pos_group.to_numpy().astype(str)
        self.game = pd.factorize(u.game_id.astype(str) + "_" + u.play_id.astype(str))[0]; self.route = u.route_ran.to_numpy(object); self.throw = (u.pass_fi - u.snap_fi).to_numpy(float)
        s["play"] = np.searchsorted(ids, s.id); self.cuts = {(m, l): t.sort_values(["play", "i0"])[["play", "i0", "i1"]].reset_index(drop=True) for (m, l), t in s.groupby(["method", "level"])}

    def segs(self, T):
        """Adds facts and the two shape tables (yards; divided by path length)."""
        T = T.reset_index(drop=True); p = T.play.to_numpy(); X, line, st = shapes(self.F, self.off, p, T.i0.to_numpy(), T.i1.to_numpy(), N_PT, ST.closed_yd)
        T = T.assign(yd=(T.i1 - T.i0) * self.h[p], line=line, stray=st, player=self.player[p], game=self.game[p], g=self.g[p], last=np.r_[p[1:] != p[:-1], True])
        return T, {"real yards": X, "same size": X / T.yd.to_numpy()[:, None]}


# ---------------------------------------------------------------- gaps
def gap(A, B):
    """Root mean square distance between matching points, as is or mirrored, whichever is closer."""
    n = A.shape[-1] // 2; x = ((A[..., :n] - B[..., :n]) ** 2).sum(-1); a, b = A[..., n:], B[..., n:]
    return np.sqrt((x + np.minimum(((a - b) ** 2).sum(-1), ((a + b) ** 2).sum(-1))) / n)


def closest(X, q, player, game, k=K):
    """The k closest rows of X for rows q, from other players and other game plays: indices and gaps, nearest first."""
    n = X.shape[1] // 2; Z = X.astype(np.float32); a, b = Z[:, :n], Z[:, n:]; sq = (Z ** 2).sum(1); m = min(2 * k + 2, len(X) - 1)

    def one(s):
        r = q[s:s + 200]; D = sq[r][:, None] + sq[None] - 2 * (a[r] @ a.T + np.abs(b[r] @ b.T)); D[(player[r][:, None] == player) | (game[r][:, None] == game)] = np.inf
        i = np.argpartition(D, m - 1, axis=1)[:, :m]; e = gap(X[r][:, None], X[i]); e[np.isinf(np.take_along_axis(D, i, 1))] = np.inf     # exact, in float64
        o = np.argsort(e, 1)[:, :k]; return np.take_along_axis(i, o, 1), np.take_along_axis(e, o, 1)
    with ThreadPool(THREADS) as tp:
        r = tp.map(one, range(0, len(q), 200))
    return np.concatenate([x for x, _ in r]), np.concatenate([y for _, y in r])


def random_gap(X, q, player, game, rng, n=N_RAND):
    i = rng.integers(len(X), size=(len(q), n)); ok = (player[i] != player[q][:, None]) & (game[i] != game[q][:, None]); out = np.zeros(len(q))
    for s in range(0, len(q), 1000):
        w = ok[s:s + 1000]; out[s:s + 1000] = (gap(X[q[s:s + 1000]][:, None], X[i[s:s + 1000]]) * w).sum(1) / np.maximum(w.sum(1), 1)
    return out


@njit(cache=True)
def similar(q, yd, st, player, game, n, seed):
    """n random candidates per query of similar length and stray (-1 if there are fewer than n)."""
    np.random.seed(seed); out = np.full((len(q), n), -1); buf = np.zeros(len(yd), np.int64)
    for r in range(len(q)):
        a = q[r]; c = 0
        for j in range(len(yd)):
            if yd[j] <= yd[a] * SIM_LEN and yd[a] <= yd[j] * SIM_LEN and player[j] != player[a] and game[j] != game[a] and \
                    (abs(st[j] - st[a]) <= SIM_FLOOR or (st[j] <= st[a] * SIM_STRAY and st[a] <= st[j] * SIM_STRAY)):
                buf[c] = j; c += 1
        if c >= n:
            for k in range(n):
                w = np.random.randint(k, c); buf[k], buf[w] = buf[w], buf[k]; out[r, k] = buf[k]
    return out


def pick_queries(T, rng, n=N_QUERY):
    out = []
    for g in (*POS, "LB"):
        i = np.flatnonzero((T.g == g).to_numpy()); out.append(np.sort(rng.permutation(i)[:n]))
    return np.concatenate(out)


def measure(T, X, seed, full=True):
    """One row per query. T, X: the candidates; queries are drawn from them."""
    rng = np.random.default_rng(seed); q = pick_queries(T, rng); pl, gm = T.player.to_numpy(), T.game.to_numpy(); yd = T.yd.to_numpy(); R = T.iloc[q].reset_index(drop=True); nn = {}
    if full:
        s = similar(q, yd, T.stray.to_numpy(), pl, gm, N_SIM, seed); ok = s[:, 0] >= 0
    for z in SIZES:
        i, d = closest(X[z], q, pl, gm); nn[z] = i; R[f"close {z}"] = d.mean(1); R[f"rand {z}"] = random_gap(X[z], q, pl, gm, np.random.default_rng(seed + 1))
        if full:
            e = np.full((len(q), N_SIM), np.nan)
            for c in range(0, len(q), 1000):
                e[c:c + 1000] = gap(X[z][q[c:c + 1000]][:, None], X[z][s[c:c + 1000]])
            e[~ok] = np.nan; R[f"sim close {z}"] = np.sort(e, 1)[:, :K].mean(1); R[f"sim rand {z}"] = e.mean(1)
    if full:
        a, b = nn[SIZES[0]], nn[SIZES[1]]; R["both"] = (a[:, :, None] == b[:, None]).any(2).mean(1)
        for z in SIZES:
            r = yd[nn[z]] / yd[q][:, None]; R[f"size ratio {z}"] = np.exp(np.abs(np.log(r)).mean(1)); R[f"within 25% {z}"] = (np.maximum(r, 1 / r) <= 1.25).mean(1)
    return R, q, nn


# ---------------------------------------------------------------- totals with equal positions, and intervals
class Boot:
    """Resamples players within position; the same draws for every table."""

    def __init__(self, player, g, seed=0, n=BOOT):
        rng = np.random.default_rng(seed); self.n = player.max() + 1; self.W = np.ones((n + 1, self.n)); pg = pd.Series(g).groupby(player).first(); self.of = {}
        for k in (*POS, "LB"):
            i = pg.index[pg == k].to_numpy(); self.of[k] = i
            if len(i):
                self.W[1:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), n)

    def mean(self, R, col, w=None):
        """{position or 'all': row 0 = the value, then the resamples}"""
        v = R[col].to_numpy(float); w = np.ones(len(R)) if w is None else np.asarray(w, float); ok = np.isfinite(v) & (w > 0); p = R.player.to_numpy()[ok]; out = {}
        a, b = np.bincount(p, v[ok] * w[ok], self.n), np.bincount(p, w[ok], self.n)
        for k, i in self.of.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                out[k] = (self.W[:, i] @ a[i]) / (self.W[:, i] @ b[i]) if len(i) else np.full(len(self.W), np.nan)
        out["all"] = np.mean([out[k] for k in POS], 0); return out

    def ratio(self, R, a, b, w=None):
        x, y = self.mean(R, a, w), self.mean(R, b, w); return {k: 100 * x[k] / y[k] for k in x}


def ci(v, f=".1f"):
    lo, hi = np.nanquantile(v[1:], [.025, .975]); return f"{lo:{f}} to {hi:{f}}"


def match_mix(R, B):
    """Weights that give baseline queries B the method queries' (R) mix of length and stray within each position."""
    cut = lambda c, v: np.searchsorted(np.quantile(R[c], np.linspace(0, 1, N_CELL + 1)[1:-1]), v)
    key = lambda T: pd.Series(list(zip(T.g, cut("yd", T.yd), cut("stray", T.stray))), index=T.index)
    ok = lambda T: T["sim close real yards"].notna()
    a, b = key(R).where(ok(R)), key(B).where(ok(B)); na, nb = a.value_counts(), b.value_counts(); both = na.index.intersection(nb.index)
    return a.isin(both).to_numpy(float), b.map((na.reindex(both) / nb.reindex(both)).to_dict()).fillna(0).to_numpy(float), a.isin(both)


# ---------------------------------------------------------------- noise yardstick
def _init(nm):
    global _NM
    _NM = nm


def w_noise(a):
    """Shapes of the pieces between the same two moments after 0.5x noise (the step 2 draw), and yards at the throw."""
    tr, y0, y1, throw = a; k0, s0, _ = C.frame_yards(tr, ST); rng = np.random.default_rng([20261222, int(tr["id"])]); seed = int(rng.integers(2 ** 31))
    x, y = cutnoise.add_tracking_noise(np.asarray(tr["x"]), np.asarray(tr["y"]), _NM, 0.5, np.random.default_rng(seed)); k, s, q = C.frame_yards(dict(tr, x=x, y=y), ST)
    f = lambda v: np.interp(np.interp(v, s0, k0), k, s); out = np.full((len(y0), 2 * N_PT + 1), np.nan)
    for r, (u, w) in enumerate(zip(f(y0), f(y1))):
        c = C.crop(q, u, w, ST)
        if c is not None:
            P, h = c; z = np.zeros(1, int); X, _, _ = shapes(P, z, z, z, np.array([len(P) - 1]), N_PT, ST.closed_yd); out[r] = np.r_[X[0], (len(P) - 1) * h]
    return out, float(np.interp(throw, k0, s0)) if np.isfinite(throw) and throw <= k0[-1] else np.nan


# ---------------------------------------------------------------- routes
def route_table(D, T, yd_throw, z, joined, lab, n_lab=N_LAB, seed=0):
    """T: play, i0, i1, last. Share of the 10 closest other plays with the same route, chance, and the shuffled-label check."""
    T = T.sort_values(["play", "i0"]); p = T.play.to_numpy(); a, b, l = T.i0.to_numpy(), T.i1.to_numpy(), T["last"].to_numpy()
    if joined:
        nx = (p[1:] == p[:-1]) & ~l[1:]; p, a, b, l = p[:-1][nx], a[:-1][nx], b[1:][nx], l[:-1][nx]
    keep = (lab[p] >= 0) & ~l & (b * D.h[p] <= yd_throw[p] + 1e-6); p, a, b = p[keep], a[keep], b[keep]
    if len(p) == 0:
        return None
    X, _, _ = shapes(D.F, D.off, p, a, b, N_JOIN if joined else N_PT, ST.closed_yd)
    if z == "same size":
        X = X / ((b - a) * D.h[p])[:, None]
    plays, first, at = np.unique(p, return_index=True, return_inverse=True); n = X.shape[1] // 2; sq = (X ** 2).sum(1); U, V = X[:, :n], X[:, n:]
    ok = (D.player[plays][:, None] != D.player[plays]) & (D.game[plays][:, None] != D.game[plays]); k = min(K_ROUTE, len(plays) - 1)

    def one(s):
        r = slice(s, s + 300); E = np.minimum.reduceat(sq[r][:, None] + sq - 2 * (U[r] @ U.T + np.abs(V[r] @ V.T)), first, axis=1); E[~ok[at[r]]] = np.inf
        return np.argpartition(E, k - 1, axis=1)[:, :k]
    with ThreadPool(THREADS) as tp:
        nn = np.concatenate(tp.map(one, range(0, len(X), 300)))
    c = ok.sum(1); rng = np.random.default_rng(seed); L = lab[plays]; f = lambda L: ((L[nn] == L[at][:, None]).mean(1), (((L[:, None] == L) & ok).sum(1) / np.maximum(c, 1))[at])
    share, chance = f(L); null = [np.subtract(*f(rng.permutation(L))).mean() for _ in range(n_lab)]
    return pd.DataFrame({"play": p, "player": D.player[p], "g": "WR", "share": share, "chance": chance, "gain": share - chance}), np.array(null)


def wr_mean(B, R, col):
    return B.mean(R, col)["WR"]


# ---------------------------------------------------------------- drawings
def draw_matches(a):
    T, X, idx, z, title, f = a
    plt, _ = _plt(); fig, axs = plt.subplots(10, 6, figsize=(15, 17)); n = N_PT
    for r in range(len(idx)):
        Y = X[r]; lim = np.abs(Y).max() * 1.08; side = max(np.abs(Y[:, n:]).max() * 1.2, lim * 0.3)
        for c in range(6):
            ax = axs[r, c]; x, y = Y[c, :n], Y[c, n:]
            if c and Y[0, n:] @ y < 0:
                y = -y
            ax.plot(x, y, "-", color=BLUE if c == 0 else INK2, lw=2); ax.plot(0, 0, "o", ms=7, mfc=SURF, mec=INK); lo = min(Y[:, :n].min() * 1.1, -lim * 0.08)
            ax.set_xlim(lo, lim); ax.set_ylim(-side, side); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); t = T.iloc[idx[r][c]]
            ax.set_title(f"{'Segment' if c == 0 else f'match {c}, gap ' + (f'{100 * gap(Y[0], Y[c]):.1f}%' if z == 'same size' else f'{gap(Y[0], Y[c]):.2f} yd')}: {t.g}, {t.yd:.1f} yd", fontsize=8, color=INK2)
    fig.suptitle(f"{title}: 10 random segments (blue) and their 5 closest matches from other players\nStart = white dot, end to the right, mirrored matches flipped back; "
                 + ("all drawn at the same size" if z == "same size" else "each row on one yard scale"), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(f, dpi=70); plt.close(fig)


def pca(X, w):
    """Each segment as is and mirrored. -> first 3 dimensions of both versions, share of variance."""
    n = X.shape[1] // 2; Y = np.r_[X, X * np.r_[np.ones(n), -np.ones(n)]]; w = np.r_[w, w] / 2; Y = Y - w @ Y; v, V = np.linalg.eigh((Y * w[:, None]).T @ Y)
    return Y @ V[:, ::-1][:, :3], v[::-1] / v.sum()


def draw_density(a):
    lev, z, rows, od = a
    plt, cm = _plt(); from matplotlib.colors import LogNorm
    def hx(ax, Y, w, i, j, lim, var, t):
        q = (Y[:, i] >= lim[i][0]) & (Y[:, i] <= lim[i][1]) & (Y[:, j] >= lim[j][0]) & (Y[:, j] <= lim[j][1]) & (w > 0)
        ax.hexbin(Y[q, i], Y[q, j], C=w[q], reduce_C_function=np.sum, gridsize=55, cmap=cm, norm=LogNorm(), linewidths=0.1, extent=(*lim[i], *lim[j]))
        ax.set_title(t, fontsize=10); ax.set_xlabel(f"dim {i + 1} ({var[i]:.0%})"); ax.set_ylabel(f"dim {j + 1} ({var[j]:.0%})")
    fig, axs = plt.subplots(len(METHODS), 6, figsize=(24, 11)); fig2, ax2 = plt.subplots(len(METHODS), 7, figsize=(26, 11))
    for r, m in enumerate(METHODS):
        for c0, (nm, X, g) in enumerate(((m, *rows[m, "real"]), (f"{m} shuffled", *rows[m, "shuffled"]))):
            w = group_weights(g); Y, var = pca(X, w); lim = [tuple(np.quantile(Y[:, i], [.002, .998])) for i in range(3)]; ww, gg = np.r_[w, w], np.r_[g, g]
            for c, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
                hx(axs[r, 3 * c0 + c], Y, ww, i, j, lim, var, nm)
            if c0 == 0:
                for c, k in enumerate((*POS, "LB")):
                    s = gg == k
                    if s.any():
                        hx(ax2[r, c], Y[s], np.full(s.sum(), 1.0), 0, 1, lim, var, f"{m}, {k}")
    t = f"{lev}, {z}: density of segments (log color), each as is and mirrored"
    for f, n in ((fig, ""), (fig2, "_by_position")):
        f.suptitle(t, fontsize=13); f.tight_layout(rect=(0, 0, 1, 0.97)); f.savefig(od / f"density_{lev}_{z.replace(' ', '_')}{n}.png", dpi=55); plt.close(f)


# ---------------------------------------------------------------- tables
UNIT = {"same size": (100, "% of length"), "real yards": (1, "yd")}


def compare(B, R, S, z, pre=""):
    """Row pieces for a method (R) against its shuffled baseline (S)."""
    a, b = f"{pre}close {z}", f"{pre}rand {z}"; wr, ws = (None, None) if not pre else match_mix(R, S)[:2]
    r, s = B.ratio(R, a, b, wr), B.ratio(S, a, b, ws); m = lambda T, c, w: UNIT[z][0] * B.mean(T, c, w)["all"][0]
    return r, s, [m(R, a, wr), m(R, b, wr), m(S, a, ws), m(S, b, ws)]


def closeness(B, res, z, pre="", shuf="shuffled"):
    rows, pos = [], []; u = UNIT[z][1]; rn = "average of 100" if pre else "random"
    for l in LEVELS:
        for m in METHODS:
            r, s, v = compare(B, res[m, l, "real"], res[m, l, shuf], z, pre); d = r["all"] - s["all"]
            row = {"level": l, "method": m, f"closest 5, {u}": v[0], f"{rn}, {u}": v[1], "closest / random %": r["all"][0], "95%": ci(r["all"]),
                   f"shuffled closest, {u}": v[2], f"shuffled {rn}, {u}": v[3], "shuffled closest / random %": s["all"][0], "method - shuffled": d[0], "95% ": ci(d)}
            if pre:
                w = match_mix(res[m, l, "real"], res[m, l, shuf])[2]; row["queries used %"] = 100 * w.mean()
            rows.append(row); pos.append({"level": l, "method": m, **{k: f"{r[k][0]:.1f} ({s[k][0]:.1f})" for k in (*POS, "LB")}})
        A = res["A", l, "real"]; r = B.ratio(A, f"{pre}close {z}", f"{pre}rand {z}"); w = UNIT[z][0]
        row = {"level": l, "method": "A", f"closest 5, {u}": w * B.mean(A, f"{pre}close {z}")["all"][0], f"{rn}, {u}": w * B.mean(A, f"{pre}rand {z}")["all"][0], "closest / random %": r["all"][0], "95%": ci(r["all"])}
        rows.append(row | ({"queries used %": 100 * A[f"{pre}close {z}"].notna().mean()} if pre else {})); pos.append({"level": l, "method": "A", **{k: f"{r[k][0]:.1f}" for k in (*POS, "LB")}})
    return pd.DataFrame(rows), pd.DataFrame(pos)


def show(t, f=".2f"):
    return md(t.astype(object).where(t.notna(), "-"), f, False)


def variety(segs):
    rows, pos = [], []
    for (m, l, k), T in segs.items():
        if k not in ("real", "shuffled 1"):
            continue
        T = T[~T["last"]]; w = group_weights(T.g.to_numpy()); s = (T.yd <= 1.02 * T.line).to_numpy(float); nm = m + ("" if k == "real" else " shuffled")
        q = lambda c: wquantile(T[c].to_numpy(), w, [.1, .5, .9]); a, b = q("yd"), q("stray"); rows.append({"level": l, "segments of": nm, "count": len(T), "length p10": a[0], "median": a[1], "p90": a[2],
                                                                                             "stray p10": b[0], "median ": b[1], "p90 ": b[2], "almost straight %": 100 * w @ s})
        g = T.assign(s=100 * s).groupby("g").agg(y=("yd", "median"), r=("stray", "median"), s=("s", "mean")); pos.append({"level": l, "segments of": nm, **{p: f"{g.y[p]:.1f} / {g.r[p]:.2f} / {g.s[p]:.0f}" for p in (*POS, "LB") if p in g.index}})
    o = lambda t: pd.DataFrame(t).assign(k=lambda d: d.level.map({"few": 0, "medium": 1})).sort_values("k", kind="stable").drop(columns="k")
    return o(rows), o(pos)


# ---------------------------------------------------------------- run
def run(cfg, plays, workers):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); od = out_dir(cfg, "reports", "path", "step3", *(["pilot"] if plays else []))
    D = Data(cfg, plays); B = Boot(D.player, D.g); say(f"{len(D.ids)} plays loaded")
    sets, seed = {}, 100; unchanged = []
    for l in LEVELS:
        for m in (*METHODS, "A"):
            sets[m, l, "real"] = D.cuts[m, l]
            for k in ([] if m == "A" else [*(f"shuffled {i + 1}" for i in range(N_SHUF)), "always different"]):
                seed += 1; sets[m, l, k] = S = shuffle(D.cuts[m, l], np.random.default_rng(seed), k == "always different")
                key = lambda t: t.play.to_numpy() * 100000 + t.i0.to_numpy(); a, b = key(S[S.i0 > 0]), key(D.cuts[m, l][D.cuts[m, l].i0 > 0])
                unchanged.append({"level": l, "method": m, "k": k, "u": 100 * np.isin(a, b).mean()})
    segs, X = {}, {}
    for s, T in sets.items():
        segs[s], X[s] = D.segs(T)
    say("segments and shapes"); res, near, drawn = {}, {}, {}
    for i, (s, T) in enumerate(segs.items()):
        q = np.flatnonzero(~T["last"].to_numpy()); t = T.iloc[q].reset_index(drop=True); x = {z: X[s][z][q] for z in SIZES}; res[s], qi, nn = measure(t, x, 1000 + i, s[2] != "always different")
        if s[2] == "real" and s[0] != "A":
            c = pd.DataFrame({"r": np.arange(len(qi)), "p": t.player.to_numpy()[qi], "g": t.g.to_numpy()[qi]}); c = c[c.g != "LB"].sample(frac=1, random_state=i); c["o"] = c.groupby("g").cumcount()
            r = c.sort_values("o", kind="stable").drop_duplicates("p").head(10).r.to_numpy()
            drawn[s] = [(t.iloc[ix.ravel()].reset_index(drop=True), x[z][ix], np.arange(ix.size).reshape(ix.shape), z) for z in SIZES for ix in [np.c_[qi[r], nn[z][r]]]]
    pool3 = lambda R, k: pd.concat([R[k[0], k[1], f"shuffled {i + 1}"] for i in range(N_SHUF)], ignore_index=True)
    for l in LEVELS:
        for m in METHODS:
            res[m, l, "shuffled"] = pool3(res, (m, l))
    say("closest matches"); full = {}
    for i, (s, T) in enumerate(segs.items()):
        if s[2] != "always different":
            full[s] = measure(T, X[s], 2000 + i, False)[0]
    for l in LEVELS:
        for m in METHODS:
            full[m, l, "shuffled"] = pool3(full, (m, l))
    say("again with last segments in")
    trs = data.game_trajectories(data.game_units(cfg).query("unit_id in @D.ids"), cfg, pre_snap=True); assert_dev(trs); trs = {t["id"]: t for t in trs}; assert len(trs) == len(D.ids)
    ys = [s for s in segs if s[2] in ("real", "shuffled 1")]; J = pd.concat([res[s].assign(set=i, row=np.arange(len(res[s]))) for i, s in enumerate(ys)], ignore_index=True).sort_values("play", kind="stable")
    p = J.play.to_numpy(); a = (J.i0 * D.h[p]).to_numpy(); b = (J.i1 * D.h[p]).to_numpy(); at = np.searchsorted(p, np.arange(len(D.ids) + 1))
    with Pool(workers, initializer=_init, initargs=(cutnoise.noise_model(cfg),)) as pool:
        r = pool.map(w_noise, [(trs[i], a[at[n]:at[n + 1]], b[at[n]:at[n + 1]], D.throw[n]) for n, i in enumerate(D.ids)], chunksize=50)
    N = np.concatenate([x for x, _ in r]); yd_throw = np.array([y for _, y in r]); Y, _, _ = shapes(D.F, D.off, p, J.i0.to_numpy(), J.i1.to_numpy(), N_PT, ST.closed_yd)
    J["noise real yards"] = gap(Y, N[:, :-1]); J["noise same size"] = gap(Y / J.yd.to_numpy()[:, None], N[:, :-1] / N[:, -1:])
    for i, s in enumerate(ys):
        j = J[J.set == i].sort_values("row")
        for z in SIZES:
            res[s][f"noise {z}"] = j[f"noise {z}"].to_numpy()
    say("noise yardstick"); lab = np.where((D.g == "WR") & pd.notna(D.route), pd.factorize(D.route)[0], -1); routes = {}
    for s, T in segs.items():
        if s[2] != "always different":
            for z in SIZES:
                for j in (False, True):
                    routes[*s, z, j] = route_table(D, T, yd_throw, z, j, lab)
    say("routes")
    L = ["# Path strategy, step 3: do segments repeat across players?", "", f"{len(D.ids):,} game plays, {len(set(D.player))} development players. Settings: LOG.md, 2026-12-22. No pass mark, no winner, no grouping.", "", "<!-- SUMMARY -->", "",
         "Gap = average distance between matching points of two segments. **Closest / random: lower = segments repeat more.** Shuffled = the same lengths in random order. Totals weigh WR, TE, DB, EDGE, DL and OL equally; LB (2 players) is only shown by position.", "",
         "## 1. How close are the closest matches from other players?", ""]
    P = []
    for z in SIZES:
        t, q = closeness(B, res, z); L += [f"### {z[0].upper() + z[1:]}", "", show(t), ""]; P += [f"### Closest / random %, {z} (shuffled in brackets)", "", show(q), ""]
    L += ["A's segments all have the same length. In real yards that removes every difference in length between it and its matches, so its real-yard numbers look better for that reason alone. At the same size it helps less: only by keeping bends of one scale together.", "",
          "### Among segments with similar length and similar stray", "", f"For each segment, {N_SIM} random candidates within a factor {SIM_LEN} in length and in stray (or {SIM_FLOOR} yd). Shuffled segments are weighted to the method's own mix of length and stray. A is not weighted.", ""]
    for z in SIZES:
        t, q = closeness(B, res, z, "sim "); L += [f"**{z[0].upper() + z[1:]}**", "", show(t), ""]; P += [f"### Similar length and stray: closest / average %, {z} (shuffled in brackets)", "", show(q), ""]
    un = pd.DataFrame(unchanged); un["k"] = np.where(un.k == "always different", "always different", "random order"); un = un.groupby(["level", "method", "k"]).u.mean().unstack().reset_index()
    L += ["### Shuffles that never keep the real order", "", "A random order sometimes puts a cut back in its real place. Share of shuffled cuts that sit exactly on a real cut, %:", "", show(un, ".1f"), "", "Closest / random % when the order always differs (where a play allows it):", ""]
    ad = []
    for z in SIZES:
        t, _ = closeness(B, res, z, shuf="always different"); ad.append(t[t.method != "A"][["level", "method", "closest / random %", "shuffled closest / random %", "method - shuffled", "95% "]].assign(size=z))
    L += [show(pd.concat(ad)), "", "### Main table again with last segments in", ""]
    for z in SIZES:
        t, q = closeness(B, full, z); L += [f"**{z[0].upper() + z[1:]}**", "", show(t), ""]
    rows, pr = [], []
    for z in SIZES:
        w, u = UNIT[z]
        for s in ys:
            n, c, x = (B.mean(res[s], f"{k} {z}") for k in ("noise", "close", "rand")); nm = s[0] + ("" if s[2] == "real" else " shuffled"); f = lambda k: c[k] / n[k]
            rows.append({"size": z, "level": s[1], "segments of": nm, "unit": u, "itself after 0.5x noise": w * n["all"][0], "median of that": w * wquantile(*(lambda q: (q[f"noise {z}"].to_numpy(), group_weights(q.g.to_numpy())))(res[s][res[s][f"noise {z}"].notna()]), [.5])[0],
                         "closest 5": w * c["all"][0], "random": w * x["all"][0], "closest / noise": f("all")[0], "95%": ci(f("all"), ".2f")}); pr.append({"size": z, "level": s[1], "segments of": nm, **{k: f"{f(k)[0]:.2f}" for k in (*POS, "LB")}})
    L += ["## 2. Yardstick: a segment against itself after 0.5x noise", "", "Closest / noise near 1 = the closest matches are about as close as tracking noise allows us to tell.", "", show(pd.DataFrame(rows)), ""]
    P += ["### Closest gap / noise gap", "", show(pd.DataFrame(pr)), ""]
    t, q = variety(segs); L += ["## 3. How varied are the segments?", "", "Yards. Almost straight = path within 2% of the straight line.", "", show(t), ""]; P += ["### Median length, yd / median stray, yd / almost straight, %", "", show(q), ""]
    rows = []
    for j in (False, True):
        for z in SIZES:
            for l in LEVELS:
                for m in (*METHODS, "A"):
                    r = routes[m, l, "real", z, j]
                    if r is None:
                        continue
                    R, null = r; g = wr_mean(B, R, "gain"); row = {"segments": "two joined" if j else "single", "size": z, "level": l, "method": m, "count": len(R), "plays": R.play.nunique(), "same route %": 100 * R.share.mean(), "chance %": 100 * R.chance.mean(),
                                                         "above chance": 100 * g[0], "95%": ci(100 * g)}
                    if m != "A":
                        q = [routes[m, l, f"shuffled {i + 1}", z, j] for i in range(N_SHUF)]; S = pd.concat([x[0] for x in q if x is not None]); h = wr_mean(B, S, "gain"); row |= {"shuffled above chance": 100 * h[0], "method - shuffled": 100 * (g - h)[0], "95% ": ci(100 * (g - h))}
                    rows.append(row | {"shuffled labels": f"{100 * null.mean():+.2f} ({100 * null.min():+.1f} to {100 * null.max():+.1f})"})
    L += ["## 4. WR: do the closest matches run the same route?", "", f"Segments that end by the throw. Every other play counts once, by its closest segment. Same route = share of the {K_ROUTE} closest plays with the same route label; the rest is in percentage points.", "", show(pd.DataFrame(rows)), "",
          "## 5. One smooth cloud or separate groups?", "", "Look only. Left half of each picture = the method, right half = its shuffled baseline, each with its own dimensions.", ""]
    for l in LEVELS:
        for z in SIZES:
            f = f"density_{l}_{z.replace(' ', '_')}"; L += [f"![{l}, {z}]({f}.png)", "", f"[{l}, {z}, by position]({f}_by_position.png)", ""]
    rows, pr = [], []
    for l in LEVELS:
        for m in (*METHODS, "A"):
            R = res[m, l, "real"]; a = lambda c: B.mean(R, c); o = a("both"); s = a("size ratio same size"); w = a("within 25% same size"); v = a("within 25% real yards")
            med = wquantile(R["size ratio same size"].to_numpy(), group_weights(R.g.to_numpy()), [.5, .9])
            rows.append({"level": l, "method": m, "same matches in both %": 100 * o["all"][0], "95%": ci(100 * o["all"]), "same size: longer / shorter, median": med[0], "90%": med[1], "same size: within 25% in length %": 100 * w["all"][0], "real yards: within 25% in length %": 100 * v["all"][0]})
            pr.append({"level": l, "method": m, **{k: f"{100 * o[k][0]:.1f} / {s[k][0]:.2f}" for k in (*POS, "LB")}})
    L += ["## 6. Same size against real yards", "", "Same matches = share of a segment's 5 closest that both ways pick. Longer / shorter = how many times longer one is than its match (average over its 5).", "", show(pd.DataFrame(rows)), ""]
    P += ["### Same matches in both, % / longer to shorter ratio of same-size matches", "", show(pd.DataFrame(pr)), ""]
    names = [f"matches_{s[1]}_{s[0].replace(' ', '_')}_{v[3].replace(' ', '_')}.png" for s in drawn for v in drawn[s]]
    L += ["## 7. By position", "", *P, "## Drawings", "", "10 random segments next to their 5 closest matches: " + ", ".join(f"[{n[8:-4]}]({n})" for n in names) + ".", ""]
    (od / "report.md").write_text("\n".join(L)); say("tables")
    jobs = [(v[0], v[1], v[2], v[3], f"{s[0]}, {s[1]}, {v[3]}", od / f"matches_{s[1]}_{s[0].replace(' ', '_')}_{v[3].replace(' ', '_')}.png") for s in drawn for v in drawn[s]]
    dens = []
    for l in LEVELS:
        for z in SIZES:
            r = {}
            for m in METHODS:
                for k, n in (("real", "real"), ("shuffled", "shuffled 1")):
                    q = ~segs[m, l, n]["last"].to_numpy(); r[m, k] = (X[m, l, n][z][q], segs[m, l, n].g.to_numpy()[q].astype(str))
            dens.append((l, z, r, od))
    with Pool(min(workers, 8)) as pool:
        x = pool.map_async(draw_matches, jobs, chunksize=1); y = pool.map_async(draw_density, dens, chunksize=1); x.get(); y.get()
    pd.concat([v.assign(method=k[0], level=k[1], set=k[2]) for k, v in res.items() if k[2] != "shuffled"], ignore_index=True).to_parquet(od / "queries.parquet", index=False); say("drawings, done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plays", type=int); ap.add_argument("--workers", type=int, default=9); a = ap.parse_args()
    run(load_config(), a.plays, a.workers)
