"""State models, what every experiment shares (CLAUDE_state_models.md section 4, LOG.md 2027-01-01): the three inputs of a play, and the scorecard. The v3.0 types are only read.

Every play has one row per frame that is the middle of a 0.4 s window: frames 2 to n - 3. The first and last 2 frames are left over.
A stay = frames in a row in the same state. Plays are lists, one array per play. Nothing here fits a model."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from . import check1_setup as S1, fixed4 as F, seq_setup as Q, v3final as V
from .angle import direction, turn_rate
from .speed import speed_accel

EDGE, SLOW, FLOOR, SHIFT = 2, .5, 21.5, .05                # frames left over at each end; yd/s; deg/s (feature 20's floor, per second); random shift, share of the spread
INPUTS = {"AB": "labels and closeness", "C": "features", "D": "plain frame"}
LABELS = (12, 18)                                           # sliding speed and angle types, and 0 = still
SEVEN = (("speed", 0), ("speed", 1), ("speed", 2), ("speed", 3), ("angle", 0), ("angle", 1), ("angle", 3))      # 36 is in both layers
GROUPS = {"1 to 4": (1, 4), "5 to 9": (5, 9), "10 to 14": (10, 14), "15 or more": (15, 10 ** 6)}
FEW, LUCK, TINY = 20, 200, 10
POSITIONS = ("WR", "DB")


# ================================================================ inputs
def gaps(Z, C):
    """Gap of every window to every type: the rule of v3final.closest."""
    Z = np.asarray(Z, float); ok = np.isfinite(Z); D = (np.where(ok, Z, 0)[:, None] - C[None]) ** 2 * ok[:, None]; return np.sqrt(D.sum(2) / np.maximum(ok.sum(1), 1)[:, None])


def measure(k, x, y):
    """One play from its raw track -> numbers per row, not scaled yet: D (speed, speed change, log size of turn), C (7), gaps (28), labels (2), and `see`: speed change and size of turn, for the rebuild row."""
    W = V.measured(k, x, y); p = V.preparation(); Z = {l: V.prepare(W[[V.COL[q] for q in V.LAYERS[l]]].to_numpy(np.float32), l, p) for l in V.LAYERS}; still = W.is_still.to_numpy(bool); G = {l: gaps(Z[l], V.types(f"{l} sliding")["averages"]) for l in V.LAYERS}
    s, a = speed_accel(x, y); q = np.asarray(k) >= 0; t = np.nan_to_num(turn_rate(direction(x, y))); i = slice(EDGE, q.sum() - EDGE); s, a, t = s[q][i], a[q][i], t[q][i]; size = np.where(s < SLOW, 0, np.abs(t)); assert len(s) == len(W)
    return {"D": np.c_[s, a, np.log(size + FLOOR)], "C": np.nan_to_num(np.stack([Z[l][:, j] for l, j in SEVEN], 1)).astype(float), "gaps": np.c_[G["speed"], G["angle"]], "labels": np.stack([np.where(still, 0, G[l].argmin(1) + 1) for l in V.LAYERS], 1), "see": np.c_[a, size], "turn": t}


def scaling(M, w):
    """M: measured plays, w: weight of every play's frames. -> cut-offs (0.5 and 99.5%), average and spread for D and the gaps."""
    O = {}
    for c in ("D", "gaps"):
        X = np.concatenate([m[c] for m in M]); u = np.repeat(w, [len(m[c]) for m in M]); lo, hi = ([F.quantile(X[:, j], u, p) for j in range(X.shape[1])] for p in (.005, .995)); X = np.clip(X, lo, hi); m = np.average(X, 0, u); O[c] = {"low": lo, "high": hi, "mean": m.tolist(), "sd": np.sqrt(np.average((X - m) ** 2, 0, u)).tolist()}
    return O


def ready(m, scale, seed):
    """A measured play -> the three inputs as the models see them. Every number gets a small random shift; labels don't."""
    rng = np.random.default_rng(seed); f = lambda c: (np.clip(m[c], scale[c]["low"], scale[c]["high"]) - scale[c]["mean"]) / scale[c]["sd"]; n = lambda v: v + SHIFT * rng.normal(size=v.shape); return {"D": n(f("D")), "C": n(m["C"]), "AB": np.c_[n(f("gaps")), m["labels"]]}


def labels_of(which): return LABELS if which == "AB" else ()


@lru_cache
def real():
    """WR and DB development plays as in v3.0: one row per play, and their raw tracks."""
    _, U = Q.load(); U = U[U.position.isin(POSITIONS)].reset_index(drop=True); Y = S1.load("noisy").set_index(["data", "id"]); g = Y.groupby(level=[0, 1], sort=False).indices; k, x, y = (Y[c].to_numpy() for c in ("k", "x", "y")); return U, [(k[q], x[q], y[q]) for a, i in zip(U.data, U.play) for q in (g[a, i],)]


def equal_groups(U):
    """Weight of a frame of every play: WR and DB the same, games and combine half each."""
    g = U.data.astype(str) + U.position.astype(str); return (1 / g.map(U.frames.groupby(g).sum())).to_numpy()


# ================================================================ stays
def offsets(Z): return np.r_[0, np.cumsum([len(z) for z in Z])]


def stays(Z):
    """-> one row per stay: play, state, start (row in the play), length, first and last of its play, rows left in the play from its start."""
    o = offsets(Z); z = np.concatenate(Z); play = np.repeat(np.arange(len(Z)), np.diff(o)); i = np.flatnonzero(np.r_[True, (z[1:] != z[:-1]) | (play[1:] != play[:-1])]); n = np.diff(np.r_[i, len(z)]); p = play[i]; return pd.DataFrame({"play": p, "state": z[i], "start": i - o[p], "length": n, "first": i == o[p], "last": i + n == o[p + 1], "left": o[p + 1] - i})


def border_list(Z):
    """-> every border (between two rows), all plays one after the other, and where each play's start. In rows, moved by 2.5 as seq_setup.back has it."""
    s = stays(Z); s = s[~s["first"]]; return s.start.to_numpy() - 1 + 2.5, Q.offsets(s.play.to_numpy(), len(Z))


def lengths_row(s):
    n = s.length.to_numpy(); q = np.quantile(n, (.5, .1, .9)); return {"stays per play": len(s) / s.play.nunique(), "length, middle": q[0], "length, 10%": q[1], "length, 90%": q[2], **{f"time in {g}, %": 100 * n[(n >= a) & (n <= b)].sum() / n.sum() for g, (a, b) in GROUPS.items()}}


def states_row(s, player):
    t = s.groupby("state").length.sum().sort_values(ascending=False); w = s.assign(who=np.asarray(player)[s.play]).groupby("state").who.nunique(); return {"states used": len(t), "hold 90% of time": int((t.cumsum() < .9 * t.sum()).sum() + 1), "tiny": int((w < TINY).sum())}


# ================================================================ a length of its own
def goes_on(n, done, top):
    """n: lengths, done: did the stay end by itself (if not, it is only known to be this long or longer). -> share that goes on past 1, 2, ... top frames, and how many could still be watched there."""
    d = np.arange(1, top + 1); risk = np.array([(n >= j).sum() for j in d]); end = np.bincount(n[done], minlength=top + 1)[1:top + 1]; return np.cumprod(1 - end / np.maximum(risk, 1)), risk


def own_length(s, seed=0, draws=LUCK):
    """Per state: how often a stay goes on, next to one fixed chance to go on. A play's first stay is left out, because nobody saw it start.

    gap: largest difference between the two, in points. spread: spread of the finished stays / the same from a coin in the same places (1 = a coin, smaller = a length of its own).
    The coin: every stay ends by the same chance, and is cut off where its play ends. beyond: neither number is one that 97.5% of the coins stay under (gap) or over (spread)."""
    rng = np.random.default_rng(seed); O = []
    for k, g in s[~s["first"]].groupby("state"):
        n, done, left = g.length.to_numpy(), ~g["last"].to_numpy(), g.left.to_numpy(); e = done.sum(); row = {"state": k, "stays": len(g), "finished": int(e), "time": n.sum()}
        if e < FEW: O.append(row); continue
        p = e / n.sum()
        if p == 1: O.append(row | {"average": 1., "sd": 0.}); continue          # every stay is 1 frame: a coin can't be told from a length
        ranks = np.sort(n)[::-1]; top = max(int(ranks[min(FEW, len(n)) - 1]), 1); d = np.arange(1, top + 1); coin = (1 - p) ** d; gap = lambda a, b: np.abs(goes_on(a, b, top)[0] - coin).max(); L = rng.geometric(p, (draws, len(n))); cut = L >= left; cut &= left > 0; A = np.minimum(L, left); D = ~cut
        # a stay whose last row is the play's last counts as cut off, in the real stays and in the coins
        gs, sd = np.array([gap(a, b) for a, b in zip(A, D)]), np.array([a[b].std() if b.sum() > 1 else np.nan for a, b in zip(A, D)]); mine = n[done].std(); row |= {"average": n[done].mean(), "sd": mine, "gap": 100 * gap(n, done), "gap, coins": 100 * np.quantile(gs, .975), "spread": mine / np.nanmean(sd), "spread, coins": np.nanquantile(sd, .025) / np.nanmean(sd)}; row["beyond"] = row["gap"] > row["gap, coins"] and row["spread"] < row["spread, coins"]; O.append(row)
    return pd.DataFrame(O, columns=["state", "stays", "finished", "time", "average", "sd", "gap", "gap, coins", "spread", "spread, coins", "beyond"])


def own_row(t):
    q = t[t.gap.notna()]; w = q.time / q.time.sum() if len(q) else q.time; return {"spread against a coin": (w * q.spread).sum() if len(q) else np.nan, "gap, points": (w * q.gap).sum() if len(q) else np.nan, "gap of coins, points": (w * q["gap, coins"]).sum() if len(q) else np.nan, "time in states with own length, %": 100 * w[q.beyond.astype(bool)].sum() if len(q) else np.nan}


# ================================================================ the other rows
def same(A, B):
    """Do two readings put the same frames together? 1 = the same, 0 = chance."""
    return adjusted_rand_score(np.concatenate(A), np.concatenate(B))


def rebuild(Z, see, Z_new, see_new):
    """Each state's average speed change and size of turn, from the fitted plays, used on new plays. -> % of the squared error of always guessing the average that is gone."""
    z, v, u, t = np.concatenate(Z), np.concatenate(see), np.concatenate(Z_new), np.concatenate(see_new); k = max(z.max(), u.max()) + 1; n = np.bincount(z, minlength=k); m = v.mean(0); O = []
    for j in range(v.shape[1]): a = np.where(n > 0, np.bincount(z, v[:, j], k) / np.maximum(n, 1), m[j]); O.append(100 * (1 - ((t[:, j] - a[u]) ** 2).sum() / ((t[:, j] - m[j]) ** 2).sum()))
    return O


def borders_back(Z, Y, draws=20, seed=0):
    """Borders of Z that Y also has within 0.2 s, and the same for as many borders at random places. -> %, % by luck."""
    Q.seed(seed); a, ao = border_list(Z); b, bo = border_list(Y); O = Q.back(a, ao, b, bo, np.array([len(z) for z in Z]), 1, 0, draws).sum(0); return 100 * O[1] / O[0] if O[0] else np.nan, 100 * O[2] / O[0] if O[0] else np.nan


def keeps(Z, Y): return 100 * (np.concatenate(Z) == np.concatenate(Y)).mean()


def narrows(a, b):
    """How much knowing a narrows down b, % of everything there is to know about b."""
    k = max(a.max(), b.max()) + 1; J = np.bincount(a * k + b, minlength=k * k).reshape(k, k) / len(a); h = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum(); return 100 * (h(J.sum(0)) + h(J.sum(1)) - h(J.ravel())) / h(J.sum(0)) if h(J.sum(0)) > 0 else np.nan


def follows(s, seed=0, draws=20):
    """From one stay to the next, and the stays of each play in random order. Two neighbors in the same state are left out: that can't happen in a real order."""
    rng = np.random.default_rng(seed); off = Q.offsets(s.play.to_numpy(), s.play.max() + 1); p = s.play.to_numpy(); ok = p[1:] == p[:-1]
    def one(t): q = ok & (t[1:] != t[:-1]); return narrows(t[:-1][q], t[1:][q]) if q.sum() > 1 else np.nan
    t = s.state.to_numpy(); return one(t), float(np.nanmean([one(Q.shuffled(t, off, rng)) for _ in range(draws)]))


# ================================================================ next to a known answer
def matched(Z, T, K):
    """Found states Z and true states T on the same frames. -> one to one (found -> true, -1 = no partner), and for every found state the true state it mostly is."""
    z, t = np.concatenate(Z), np.concatenate(T); k = t.max() + 1; J = np.bincount(z * k + t, minlength=K * k).reshape(K, k); i, j = linear_sum_assignment(-J); one = np.full(K, -1); one[i] = j; return one, np.where(J.sum(1) > 0, J.argmax(1), -1)


def right(Z, T, to): return 100 * (to[np.concatenate(Z)] == np.concatenate(T)).mean()
