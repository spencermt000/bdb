"""v3.0 analyses 3: what does a play look like when sliding windows read it? (CLAUDE_v3.0_analyses.md section 7, LOG.md 2026-12-24.) Run types3_make first. About the reading.

    .venv/bin/python -m p1.types3_runs            -> out/reports/v3/analyses/3_reading_a_play/
    .venv/bin/python -m p1.types3_runs pictures   -> the 12 plays

A run = the same type in windows that follow each other. Nothing is joined, smoothed or dropped."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool

import numba
import numpy as np
import pandas as pd
from numba import njit, prange

from . import check1_setup as S1, feat3_final as X3, fixed4 as F, pieces as P1, together4 as T4, types3_make as K, types3_miss as X2
from .common import load_config
from .feat3_setup import COL

LAGS, PARTNERS, DRAWS, MOVES, NEAR = 15, 100, 1000, 20, 2.
BINS = {"1 frame": (1, 1), "2 frames": (2, 2), "3 frames": (3, 3), "4 to 7 frames": (4, 7), "8 or more": (8, 10 ** 6)}
WITHOUT = {"speed": ("1", "9", "36"), "angle": ("20", "34", "36")}
NO = "sliding, without 7 and 53"
SIDES = ("both", "games", "combine")


# ================================================================ runs
def runs(t, off):
    """t: the type of every window, plays one after the other (off: where each starts, and the end). -> first window, length and type of every run, and its play."""
    new = np.r_[True, t[1:] != t[:-1]]; new[off[:-1]] = True; a = np.flatnonzero(new); n = np.diff(np.r_[a, len(t)]); return a, n, t[a], np.searchsorted(off, a, side="right") - 1


def short(n, ty, play):
    """For every run: flicker (1 or 2 frames, the same type on both sides), passing through (1 or 2 frames, two different types)."""
    m = len(n); b = np.zeros(m, bool); b[1:-1] = (play[1:-1] == play[:-2]) & (play[1:-1] == play[2:]) & (n[1:-1] <= 2); same = np.zeros(m, bool); same[1:-1] = ty[:-2] == ty[2:]; return b & same, b & ~same


@njit(cache=True)
def joined(n, ty, D, most):
    """One play's runs: the shortest run of at most `most` frames takes the closer neighbor's type, and so on. -> how many are left."""
    n, ty, m = n.copy(), ty.copy(), len(n)
    while m > 1:
        i = 0
        for j in range(1, m):
            if n[j] < n[i]: i = j
        if n[i] > most: break
        if i == 0: j = 1
        elif i == m - 1: j = i - 1
        else: j = i - 1 if D[ty[i], ty[i - 1]] <= D[ty[i], ty[i + 1]] else i + 1
        ty[i] = ty[j]; k = 0
        for j in range(1, m):
            if ty[j] == ty[k]: n[k] += n[j]
            else: k += 1; n[k] = n[j]; ty[k] = ty[j]
        m = k + 1
    return m


@njit(cache=True)
def left_over(n, ty, start, D, most):
    return np.array([joined(n[start[i]:start[i + 1]], ty[start[i]:start[i + 1]], D, most) for i in range(len(start) - 1)])


def apart(C):
    """Gaps between types, still (0) farther than any."""
    D = np.full((len(C) + 1, len(C) + 1), 1e9); D[1:, 1:] = F.between(C / np.sqrt(C.shape[1])); D[0, 0] = 0; return D


# ================================================================ the same type later
def partners(D, rng):
    """Up to PARTNERS other players' plays for every play. -> plays x PARTNERS, how many."""
    W, m, _ = S1.others(D, 0.); O = np.full((len(D), PARTNERS), -1); n = np.minimum(m, PARTNERS)
    for i, w in enumerate(W): O[i, :n[i]] = w if len(w) <= PARTNERS else rng.choice(w, PARTNERS, replace=False)
    return O, n


@njit(parallel=True, cache=True)
def later(t, off, O, k, lags, few):
    """Per play and lag: windows with the same type so many frames later, the same for other plays (their share), and how many windows count."""
    m = len(off) - 1; A, B, N = np.zeros((m, lags)), np.zeros((m, lags)), np.zeros((m, lags))
    for i in prange(m):
        a, n = off[i], off[i + 1] - off[i]
        for l in range(1, lags + 1):
            for w in range(n - l):
                c = e = 0
                for q in range(k[i]):
                    j = O[i, q]
                    if off[j + 1] - off[j] > w + l: c += 1; e += t[off[j] + w + l] == t[a + w]
                if c >= few: N[i, l - 1] += 1; A[i, l - 1] += t[a + w + l] == t[a + w]; B[i, l - 1] += e / c
    return A, B, N


# ================================================================ borders
def borders(t, off, step=1):
    """Frame of every border and where each play's borders start. step 4: fixed windows."""
    a, _, _, p = runs(t, off); q = a > off[p]; return step * (a[q] - off[p[q]] - 1) + (F.M + step) / 2, np.r_[0, np.cumsum(np.bincount(p[q], minlength=len(off) - 1))]


@njit(cache=True)
def seed(s): np.random.seed(s)


@njit(cache=True)
def back(a, ao, b, bo, n, step, draws):
    """Per play: borders of a, those that come back in b, the same by luck, borders of b, those of b that are new. n: windows per play."""
    O = np.zeros((len(n), 5))
    for i in range(len(n)):
        x, y = a[ao[i]:ao[i + 1]], b[bo[i]:bo[i + 1]]; O[i, 0], O[i, 3] = len(x), len(y); hit = 0
        if len(x) and len(y):
            hit = (P1.pair(x, y, NEAR) >= 0).sum(); O[i, 1] = hit; z = 0
            for _ in range(draws): z += (P1.pair(x, np.sort(np.random.choice(n[i] - 1, len(y), replace=False)) * step + (4. + step) / 2, NEAR) >= 0).sum()
            O[i, 2] = z / draws
        O[i, 4] = len(y) - hit
    return O


@njit(cache=True)
def close_by(x, y, tol):
    """How many of x have some y within tol."""
    c = 0
    for v in x:
        for w in y:
            if abs(v - w) <= tol: c += 1; break
    return c


@njit(cache=True)
def where_cuts(a, ao, c, co, n, step, draws):
    """Per play: borders, those near a cut, by luck, cuts, those near a border, by luck. Luck = all borders moved round by the same number of windows."""
    O = np.zeros((len(n), 6))
    for i in range(len(n)):
        x, y = a[ao[i]:ao[i + 1]], c[co[i]:co[i + 1]]; O[i, 0], O[i, 3] = len(x), len(y); lo = (4. + step) / 2; g = np.round((x - lo) / step)
        O[i, 1], O[i, 4] = close_by(x, y, NEAR), close_by(y, x, NEAR)
        if len(x) and len(y):
            for _ in range(draws): z = (g + np.random.randint(0, n[i] - 1)) % (n[i] - 1) * step + lo; O[i, 2] += close_by(z, y, NEAR) / draws; O[i, 5] += close_by(y, z, NEAR) / draws
    return O


# ================================================================ workers
def w_without(layer):
    W = K.windows(); Z = W[[COL[k] + X3.PREPARED for k in WITHOUT[layer]]].to_numpy(float); return layer, K.make(Z, W, np.ones(len(W), bool), 0)


def w_noisy(a):
    scale, L = a; return [(lambda N: (N.is_still.to_numpy(), N[[COL[k] + X3.PREPARED for k in X3.FINAL]].to_numpy(float)))(X3.new_play(k, x, y, scale)) for k, x, y in L]


class Sums:
    """Shares from per-play counts: summed per player and side, then players the same inside positions, positions the same, games and combine half each."""

    def __init__(self, player, position, games):
        o = np.lexsort((~games, player)); u, first = np.unique(player[o], return_index=True); self.pl = np.searchsorted(u, player); self.pos = position[o][first]; self.games = games; self.D = T4.redraws(self.pos, DRAWS, K.HALF_SEED)

    def draws(self, num, den):
        """plays x columns each -> side: draws x columns."""
        num, den = (np.asarray(v, float).reshape(len(self.pl), -1) for v in (num, den)); den = np.broadcast_to(den, num.shape); O = {}
        for s, m in (("games", self.games), ("combine", ~self.games)):
            f = lambda v: np.stack([np.bincount(self.pl[m], c, len(self.pos)) for c in v[m].T], 1); a, b = f(num), f(den); O[s] = T4.over_positions(np.where(b > 0, a / np.where(b > 0, b, 1), np.nan), self.pos, self.D)
        O["both"] = (O["games"] + O["combine"]) / 2; return O

    def weight(self):
        """What each play counts in those averages (sum 1)."""
        w = np.zeros(len(self.pl))
        for m in (self.games, ~self.games): n = np.bincount(self.pl[m], minlength=len(self.pos)); per = pd.Series(self.pos[n > 0]).value_counts(); w[m] = 1 / (n[self.pl[m]] * per[self.pos[self.pl[m]]].to_numpy() * len(per) * 2)
        return w


def ends(z): return dict(zip(("value", "low", "high"), (z[0], *np.nanquantile(z[1:], (.025, .975)))))


def load():
    """Windows in play order, their types in every set, and one row per play."""
    A, T, M, play, first = X2.load(); off = np.r_[np.flatnonzero(first == 0), len(A)]; U = A.iloc[off[:-1]][["data", "play", "player", "position"]].reset_index(drop=True); D = S1.load("plays").rename(columns={"id": "play"})[["data", "play", "drill", "frames"]]; U = U.merge(D, on=["data", "play"], how="left", validate="1:1"); assert (U.frames.to_numpy() - F.M == np.diff(off)).all()
    return A, T, M, first, off, U


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:4.0f} s  {z}", flush=True); numba.set_num_threads(10); od, _ = K.where("3_reading_a_play"); A, T, M, first, off, U = load(); n = np.diff(off); S = Sums(U.player.to_numpy(), U.position.to_numpy(str), (U.data == "games").to_numpy()); pw = S.weight(); say(f"{len(U):,} plays")
    Y = S1.load("noisy").set_index(["data", "id"]); g = Y.groupby(level=[0, 1], sort=False).indices; k, x, y = (Y[c].to_numpy() for c in ("k", "x_05", "y_05")); J = [(k[q], x[q], y[q]) for d, i in zip(U.data, U.play) for q in (g[d, i],)]; scale = X3.scaling()
    with Pool(9) as pool: no = pool.map_async(w_without, K.LAYERS, chunksize=1); N = [q for o in pool.imap(w_noisy, [(scale, J[i:i + 200]) for i in range(0, len(J), 200)]) for q in o]; say("noisy copies measured"); no = dict(no.get()); say("types without 7 and 53: " + str({l: [len(c) for c in v.values()] for l, v in no.items()}))
    np.savez(od / "types_without_7_and_53.npz", **{f"{l}|{q:g}": c for l, v in no.items() for q, c in v.items()}); Ns, NZ = np.concatenate([q[0] for q in N]), np.concatenate([q[1] for q in N]); assert len(Ns) == len(A); go, still = ~A.is_still.to_numpy(), A.is_still.to_numpy(); fixed = first % F.M == 0; foff = np.r_[0, np.cumsum(np.add.reduceat(fixed, off[:-1]))]
    O, H, L, B, V = [], [], [], [], []; oth = S1.load("pieces"); oth = oth[oth.layer.isin(K.LAYERS) & (oth.piece > 1)]; key = pd.MultiIndex.from_frame(U[["data", "play"]]); pr, npr = partners(U.rename(columns={"play": "id"}), np.random.default_rng(K.PICK_SEED)); seed(K.PICK_SEED); say(f"other plays: middle {np.median(npr):.0f}, {(npr < S1.FEW).sum()} plays with under {S1.FEW}")
    def add(table, head, num, den, scale_=100.):
        for s, z in S.draws(num, den).items(): table.append({**head, "side": s, **ends(scale_ * z[:, 0])})
    for l in K.LAYERS:
        c = oth[oth.layer == l]; at = key.get_indexer(pd.MultiIndex.from_frame(c[["data", "id"]])); c = c[at >= 0].assign(at=at[at >= 0]).sort_values(["at", "first_frame"]); cut, co = c.first_frame.to_numpy(float), np.r_[0, np.cumsum(np.bincount(c["at"], minlength=len(U)))]; use = [X3.FINAL.index(q) for q in K.LAYERS[l]]
        for q in K.LIMITS:
            for kind, step in (("sliding", 1), ("fixed", F.M)):
                C = M[l, kind, q]; m = np.ones(len(A), bool) if step == 1 else fixed; o = off if step == 1 else foff; t = T[l][f"{kind} {q:g} type"].to_numpy()[m].astype(np.int64); a, ln, ty, p = runs(t, o); head = {"layer": l, "limit": q, "reading": kind}; per = lambda v: np.bincount(p, v, len(U)); one = np.ones(len(U)); nr = per(None); nw = np.diff(o)
                add(O, {**head, "what": "runs per play"}, nr, one, 1.); add(O, {**head, "what": "windows per play"}, nw, one, 1.); add(O, {**head, "what": "v1.0 pieces per play"}, np.diff(co) + 1, one, 1.); fr = ln * step
                for b, (lo, hi) in BINS.items(): z = (fr >= lo) & (fr <= hi); add(O, {**head, "what": f"time in runs of {b}"}, per(ln * z), nw); add(O, {**head, "what": f"runs of {b}"}, per(z * 1.), nr)
                w = pw[p]; H.append({**head, "types": len(C), **{f"{int(100 * f)}%": v for f, v in zip((.1, .5, .9), F.quantile(fr.astype(float), w, np.array([.1, .5, .9])))}, "average": np.average(fr, weights=w)})
                if step == 1:
                    for nm, z in zip(("flicker", "passing through"), short(ln, ty, p)): add(O, {**head, "what": f"{nm}, share of runs"}, per(z * 1.), nr); add(O, {**head, "what": f"{nm}, share of time"}, per(ln * z), nw)
                    Dt = apart(C); st = np.r_[np.searchsorted(p, np.arange(len(U))), len(p)]
                    for most in (1, 2): add(O, {**head, "what": f"runs left if runs of {'1 frame' if most == 1 else '1 and 2 frames'} joined"}, left_over(ln, ty, st, Dt, most), one, 1.)
                # noise
                tn = np.zeros(m.sum(), np.int64); r = ~Ns[m]; tn[r] = K.give(NZ[m][r][:, use], C)[0] + 1; a_, ao = borders(t, o, step); b_, bo = borders(tn, o, step); R = back(a_, ao, b_, bo, nw, step, MOVES); add(B, {**head, "what": "came back, %"}, R[:, 1], R[:, 0]); add(B, {**head, "what": "by luck, %"}, R[:, 2], R[:, 0]); add(B, {**head, "what": "new ones, share of the noisy copy's, %"}, R[:, 4], R[:, 3]); add(B, {**head, "what": "borders per play"}, R[:, 0], one, 1.); add(B, {**head, "what": "borders per play, noisy"}, R[:, 3], one, 1.); add(B, {**head, "what": "windows that keep their type, %"}, np.add.reduceat((t == tn).astype(float), o[:-1]), nw)
                z1, z2 = S.draws(R[:, 1], R[:, 0]), S.draws(R[:, 2], R[:, 0]); [B.append({**head, "what": "gain over luck, %", "side": s, **ends(S1.gain(100 * z1[s][:, 0], 100 * z2[s][:, 0]))}) for s in SIDES]
                # v1.0 cuts
                R = where_cuts(a_, ao, cut, co, nw, step, MOVES)
                for w1, i in (("borders near a cut", 0), ("cuts near a border", 3)): add(V, {**head, "what": f"{w1}, %"}, R[:, i + 1], R[:, i]); add(V, {**head, "what": f"{w1}, by luck, %"}, R[:, i + 2], R[:, i]); d1, d2 = S.draws(R[:, i + 1], R[:, i]), S.draws(R[:, i + 2], R[:, i]); [V.append({**head, "what": f"{w1}, minus luck", "side": s, **ends(100 * (d1[s] - d2[s])[:, 0])}) for s in SIDES]
            for name in ("sliding", NO):
                if name == NO: C = no[l][q]; t = np.zeros(len(A), np.int64); t[go] = K.give(A[[COL[z] + X3.PREPARED for z in WITHOUT[l]]].to_numpy(float)[go], C)[0] + 1
                else: C = M[l, "sliding", q]; t = T[l][f"sliding {q:g} type"].to_numpy().astype(np.int64)
                a1, b1, n1 = later(t, off, pr, npr, LAGS, S1.FEW); r1, r2 = S.draws(a1, n1), S.draws(b1, n1)
                for s in SIDES:
                    for j in range(LAGS): L.append({"layer": l, "limit": q, "types from": name, "types": len(C), "frames later": j + 1, "side": s, **{f"same{e}": v for e, v in zip(("", " low", " high"), ends(100 * r1[s][:, j]).values())}, "luck": 100 * r2[s][0, j], **{f"minus luck{e}": v for e, v in zip(("", " low", " high"), ends(100 * (r1[s] - r2[s])[:, j]).values())}, "gain": S1.gain(100 * r1[s][0, j], 100 * r2[s][0, j])})
            say(f"{l} {q:g}")
    for f, v in (("runs", O), ("lengths", H), ("same_later", L), ("noise", B), ("cuts", V)): pd.DataFrame(v).to_csv(od / f"{f}.csv", index=False)
    say("saved")


# ================================================================ pictures
def pictures():
    from .speed_explore import BLUE, INK, INK2, ORANGE, RAMP, plt
    od, _ = K.where("3_reading_a_play"); A, T, _, first, off, U = load(); rng = np.random.default_rng(K.PICK_SEED); used, pick = set(), []
    for p in ("WR", "TE", "DB", "EDGE", "DL", "OL"):
        q = U[(U.position == p) & ~U.player.isin(used)]; q = q.iloc[rng.permutation(len(q))].drop_duplicates("player").head(2); used |= set(q.player); pick += q.index.tolist()
    Y = S1.load("noisy"); val = {"speed": (COL["1"], 0, 9, "average speed, yd/s"), "angle": (COL["20"], 0, 60, "net turn, °")}; go = ~A.is_still; mid = {(l, s, k): A[go].groupby(T[l].loc[go, f"{s} {k:g} type"])[val[l][0]].median() for l in K.LAYERS for s in K.SAVED for k in K.LIMITS}
    for page in range(3):
        fig = plt.figure(figsize=(18, 17)); G = fig.add_gridspec(4, 3, width_ratios=(1, 2.1, 2.1), hspace=.34, wspace=.16, left=.04, right=.985, top=.925, bottom=.06); fig.suptitle(f"How a play is read: 4 of 12 plays picked at random ({page + 1} of 3)", x=.04, ha="left", fontsize=15, color=INK); fig.text(.04, .947, "Each strip is one reading, each block one run (the same type in windows that follow each other). Darker = the type has more speed (middle) or more turn (right). Grey = still.\nNumbers = trial types, shown in runs that are wide enough. A type has its own number at each limit.", fontsize=10, color=INK2)
        for r, i in enumerate(pick[4 * page:4 * page + 4]):
            u = U.loc[i]; y = Y[(Y.data == u.data) & (Y.id == u.play)]; f = F.frames(y.k.to_numpy(), y.x.to_numpy(), y.y.to_numpy()); a = fig.add_subplot(G[r, 0]); x0, y0 = f[:, 0] - f[0, 0], f[:, 1] - f[0, 1]; a.plot(x0, y0, color="#b5b4ae", lw=1.6); a.plot(x0[::10], y0[::10], "o", color=BLUE, ms=5, label="every second"); a.plot(0, 0, "o", mfc="white", mec=ORANGE, mew=2, ms=9, label="start"); a.set_aspect("equal", "datalim"); a.margins(.1); a.grid(alpha=.25); a.tick_params(labelsize=8); a.set_xlabel("yd", fontsize=8); a.set_title(f"{u.position}, {'play' if u.data == 'games' else 'rep'} {u.play}" + (f", {u.drill.lower().replace('_', ' ')[:26]}" if u.drill else ", games"), loc="left", fontsize=10.5)
            if r == 0: a.legend(fontsize=8, frameon=False)
            for c, l in enumerate(K.LAYERS):
                a = fig.add_subplot(G[r, c + 1]); col, lo, hi, word = val[l]; w = np.arange(off[i], off[i + 1])
                for m, k in enumerate(K.LIMITS):
                    for h, s in enumerate(("fixed", "sliding")):
                        t = T[l][f"{s} {k:g} type"].to_numpy()[w]; st = 1
                        if s == "fixed": t, st = t[::F.M], F.M
                        b, n, ty, _ = runs(t, np.array([0, len(t)])); yy = m * 2.5 + h * 1.02
                        for b0, n0, z in zip(b, n, ty):
                            sh = 0 if z == 0 else np.clip((mid[l, s, k][z] - lo) / (hi - lo), 0, 1); left = b0 * st + (0 if st == F.M else 1.5); a.add_patch(plt.Rectangle((left, yy), n0 * st, .92, fc="#dcdbd5" if z == 0 else RAMP(.08 + .84 * sh), ec="#fcfcfb", lw=1.2))
                            if n0 * st >= max(len(w) / 28, 3): a.text(left + n0 * st / 2, yy + .48, z, ha="center", va="center", fontsize=7.5, color="white" if z and sh > .5 else INK)
                a.set_xlim(0, len(w) + 4); a.set_ylim(7.1, -.15); a.set_yticks([m * 2.5 + h * 1.02 + .46 for m in range(3) for h in range(2)], [f"{s}, {k:g}" for k in K.LIMITS for s in ("fixed", "sliding")], fontsize=8); a.tick_params(labelsize=8, length=0); a.set_xlabel("frame", fontsize=8); a.set_title(f"{l.capitalize()} types (shade: {word}, {lo} to {hi})", loc="left", fontsize=10)
                for z in a.spines.values(): z.set_visible(False)
        fig.savefig(od / f"plays_{page + 1}.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    pictures() if "pictures" in sys.argv else main()
