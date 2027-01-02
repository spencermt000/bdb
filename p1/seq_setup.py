"""Trial sequences, the shared setup (CLAUDE_sequences.md section 4, LOG.md 2027-01-01). The v3.0 types are only read.

    .venv/bin/python -m p1.seq_setup     -> out/reports/seq/setup/

A reading = every play as a list of items. Own time: window j of a fixed reading owns frames 4j to 4j + 3, a sliding window its first frame. The last 1 to 4 frames of a play are left over."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from . import check1_setup as S1, pieces as P1, types3_make as K, types3_runs as X, v3final as V
from .common import load_config, out_dir

M, NEAR, DRAWS_LUCK, FEW, MANY = 4, 2., 20, 5, 10
READINGS = ("speed fixed", "angle fixed", "speed sliding", "angle sliding", "pairs fixed")
GROUPS = {"1 to 4": (1, 4), "5": (5, 5), "6 to 9": (6, 9), "10 to 14": (10, 14), "15 or more": (15, 10 ** 6)}
SIDES = ("both", "games", "combine")
POSITIONS = ("WR", "TE", "DB", "EDGE", "DL", "OL")
KEY = ["data", "play"]


def where(*more):
    """-> folder, is it the sample. "again FOLDER": everything, written somewhere else."""
    if "again" in sys.argv: d = Path(sys.argv[sys.argv.index("again") + 1]).joinpath(*more); d.mkdir(parents=True, exist_ok=True); return d, False
    if "sample" in sys.argv: d = Path(sys.argv[sys.argv.index("sample") + 1]).joinpath(*more); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "seq", *more), False


# ================================================================ readings
@dataclass
class Reading:
    """t: item of every window, plays one after the other. off: where each play starts, and the end. step: frames a window owns. start: frame of a play's first window."""
    name: str
    t: np.ndarray
    off: np.ndarray
    step: int
    start: int = 0


def pair(speed, angle, angles=18):
    """Speed and angle type of one window -> one number, 1 and up. 0 = still (both are still at the same time)."""
    s, a = np.asarray(speed, np.int64), np.asarray(angle, np.int64); assert ((s == 0) == (a == 0)).all(); return np.where(s == 0, 0, (s - 1) * angles + a)


def unpair(p, angles=18):
    p = np.asarray(p); return np.where(p == 0, 0, (p - 1) // angles + 1), np.where(p == 0, 0, (p - 1) % angles + 1)


def offsets(play, n):
    return np.r_[0, np.cumsum(np.bincount(play, minlength=n))]


def every_fourth(W, c, shift, n):
    """Windows at frames shift, shift + 4, ... -> their column c (or the pair), and offsets."""
    q = (W["first_frame"].to_numpy() - shift) % M == 0; q &= W["first_frame"].to_numpy() >= shift; z = W[q]
    return (pair(z[c[0]], z[c[1]]) if isinstance(c, tuple) else z[c].to_numpy(np.int64)), offsets(z["at"].to_numpy(), n)


def readings(W, n, noisy=False, shift=0, which=READINGS):
    """W: every sliding window with its types by all four sets. -> name: Reading. shift: the fixed windows start that many frames later."""
    e = " noisy" if noisy else ""; O = {}
    for r in which:
        if r.endswith("sliding"): O[r] = Reading(r, W[r + e].to_numpy(np.int64), offsets(W["at"].to_numpy(), n), 1); assert not shift
        else: O[r] = Reading(r, *every_fourth(W, ("speed fixed" + e, "angle fixed" + e) if r == "pairs fixed" else r + e, shift, n), M, shift)
    return O


def load(sample=False):
    """-> every sliding window with its types (`at` = its play), one row per play. "fixed" columns: the fixed types for a window at any frame."""
    d = out_dir(load_config(), "reports", "seq", "setup"); W, U = pd.read_parquet(d / "windows.parquet"), pd.read_parquet(d / "plays.parquet")
    if sample:
        q = U.player.isin(np.unique(U.player)[::10]).to_numpy(); new = np.cumsum(q) - 1; W = W[q[W["at"].to_numpy()]].reset_index(drop=True); W["at"] = new[W["at"].to_numpy()]; U = U[q].reset_index(drop=True)
    return W, U


def per_frame(v, R, frames):
    """One value per window -> one per frame of every play, by own time. -1 = left over. All plays one after the other."""
    fo = np.r_[0, np.cumsum(frames)]; O = np.full(fo[-1], -1, np.int64); play = np.repeat(np.arange(len(frames)), np.diff(R.off)); w = np.arange(len(R.t)) - R.off[play]
    for j in range(R.step): O[fo[play] + R.start + w * R.step + j] = v
    return O, fo


# ================================================================ holds up: borders and numbers
@njit(cache=True)
def seed(s): np.random.seed(s)


@njit(cache=True)
def back(a, ao, b, bo, nb, step, start, draws):
    """Per play: borders of a, those that come back in b, by luck, borders of b. Luck = as many borders as b has, at random places b could have them (nb: its windows)."""
    O = np.zeros((len(nb), 4))
    for i in range(len(nb)):
        x, y = a[ao[i]:ao[i + 1]], b[bo[i]:bo[i + 1]]; O[i, 0], O[i, 3] = len(x), len(y)
        if len(x) and len(y):
            O[i, 1] = (P1.pair(x, y, NEAR) >= 0).sum(); z = 0
            for _ in range(draws): z += (P1.pair(x, np.sort(np.random.choice(nb[i] - 1, len(y), replace=False)) * step + (4. + step) / 2 + start, NEAR) >= 0).sum()
            O[i, 2] = z / draws
    return O


def borders(new, R):
    """new: does a sequence start at this window? -> frame of every border (halfway between the middles of the two windows) and where each play's start."""
    play = np.repeat(np.arange(len(R.off) - 1), np.diff(R.off)); i = np.flatnonzero(new); i = i[i > R.off[play[i]]]
    return R.step * (i - R.off[play[i]] - 1) + (M + R.step) / 2 + R.start, offsets(play[i], len(R.off) - 1)


def kept(first, last, number, other):
    """Sequences from frame `first` up to `last` (not included), on the frames of all plays. other: number per frame in the other copy (-1 = none). -> at least half the same, can be compared."""
    c = lambda q: np.r_[0, np.cumsum(q)]; n = c(other >= 0); ok = n[last] - n[first]; same = np.zeros(len(first), np.int64)
    for j in np.unique(number): q = number == j; s = c(other == j); same[q] = s[last[q]] - s[first[q]]
    return (ok > 0) & (2 * same >= ok), ok > 0


# ================================================================ luck
def shuffled(t, off, rng):
    """The windows of every play in random order."""
    play = np.repeat(np.arange(len(off) - 1), np.diff(off)); return t[np.lexsort((rng.random(len(t)), play))]


@njit(parallel=True, cache=True)
def still_in_it(t, off, O, k, go_on, K_, few):
    """Per play and number of windows more (0 to K_): windows that have so many after them and at least `few` other plays; those whose item goes on without a break; the share of other plays in that item from there on; pairs only.

    O, k: the other plays and how many. go_on: windows -> chance to go on, by item."""
    m = len(off) - 1; R = np.zeros((4, m, K_ + 1))
    for i in prange(m):
        n = off[i + 1] - off[i]
        for w in range(n):
            a = t[off[i] + w]; most = min(K_, n - 1 - w); run = 0
            while run < most and t[off[i] + w + run + 1] == a: run += 1
            c, e = np.zeros(K_ + 2), np.zeros(K_ + 2)
            for q in range(k[i]):
                j = O[i, q]; h = min(off[j + 1] - off[j] - 1 - w, most)
                if h < 0: continue
                c[h] += 1; z = -1
                while z < h and t[off[j] + w + z + 1] == a: z += 1
                if z >= 0: e[z] += 1
            for l in range(most, -1, -1): c[l] += c[l + 1]; e[l] += e[l + 1]
            for l in range(most + 1):
                if c[l] < few: break
                R[0, i, l] += 1; R[1, i, l] += run >= l; R[2, i, l] += e[l] / c[l]; R[3, i, l] += go_on[off[i] + w] ** l
    return R


def same_by_shuffle(t, off, l):
    """Per play: chance that l + 1 windows picked at random from it are all the same item."""
    play = np.repeat(np.arange(len(off) - 1), np.diff(off)); n = np.diff(off).astype(float); u, c = np.unique(play * 1000 + t, return_counts=True); num = np.ones(len(c)); den = np.ones(len(n))
    for j in range(l + 1): num *= np.maximum(c - j, 0); den *= np.maximum(n - j, 0)
    return np.where(den > 0, np.bincount(u // 1000, num, len(n)) / np.where(den > 0, den, 1), 0.)


def chance_to_go_on(R, w, games):
    """Window -> how often its item goes on into the next window: one number per item, games and combine apart. w: weight of every play."""
    play = np.repeat(np.arange(len(R.off) - 1), np.diff(R.off)); i = np.flatnonzero(play[1:] == play[:-1]); n = np.diff(R.off); u = (w / np.maximum(n - 1, 1))[play[i]]; g = R.t * 2 + games[play]; k = g.max() + 1; a = np.bincount(g[i], u * (R.t[i] == R.t[i + 1]), k); b = np.bincount(g[i], u, k)
    return np.where(b > 0, a / np.where(b > 0, b, 1), 0.)[g]


def far_apart(R, frames=12):
    """Per play: pairs of windows that start so many frames apart, those with the same item, the same by luck (two random windows of the play)."""
    d = frames // R.step; play = np.repeat(np.arange(len(R.off) - 1), np.diff(R.off)); i = np.flatnonzero(play[d:] == play[:-d]); n = len(R.off) - 1; c = np.bincount(play[i], minlength=n).astype(float)
    return c, np.bincount(play[i], R.t[i] == R.t[i + d], n), c * same_by_shuffle(R.t, R.off, 1)


# ================================================================ making it
def w_noisy(L):
    O = {s: [] for s in V.SETS}
    for k, x, y in L:
        for s, d in V.windows_and_types(k, x, y).items(): O[s].append(d.type.to_numpy(np.int16))
    return {s: np.concatenate(v) for s, v in O.items()}


def pictures_of(U):
    """12 plays, 2 per position, 12 players: the same seed and rule as analysis 3."""
    rng = np.random.default_rng(K.PICK_SEED); used, pick = set(), []
    for p in POSITIONS: q = U[(U.position == p) & ~U.player.isin(used)]; q = q.iloc[rng.permutation(len(q))].drop_duplicates("player").head(2); used |= set(q.player); pick += q.index.tolist()
    return pick


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:4.0f} s  {z}", flush=True); od, _ = where("setup"); A = {s: pd.read_parquet(V.folder(s.replace(" ", "_")) / "windows.parquet") for s in V.SETS}; A = {s: d[~d.is_LB].reset_index(drop=True) for s, d in A.items()}; S = A["speed sliding"]; assert (S[[*KEY, "first_frame"]].to_numpy() == A["angle sliding"][[*KEY, "first_frame"]].to_numpy()).all()
    at = S.groupby(KEY, sort=False).ngroup().to_numpy(); n = at[-1] + 1; assert (np.diff(at) >= 0).all(); off = offsets(at, n); U = S.iloc[off[:-1]][[*KEY, "player", "position"]].reset_index(drop=True); U = U.merge(S1.load("plays").rename(columns={"id": "play"})[[*KEY, "drill", "frames"]], on=KEY, how="left", validate="1:1"); assert (U.frames.to_numpy() - M == np.diff(off)).all()
    W = S[[*KEY, "first_frame"]].copy(); W.insert(0, "at", at); still = S.is_still.to_numpy(); fixed = S.first_frame.to_numpy() % M == 0
    for s, (l, r) in V.SETS.items():
        if r == "sliding": W[s] = A[s].type.to_numpy(); continue
        D = A[f"{l} sliding"]; c = [c for c in D.columns if c.endswith(V.PREPARED)]; assert [x.removesuffix(V.PREPARED) for x in c] == [V.COL[q] for q in V.LAYERS[l]]; W[s] = np.where(still, 0, V.closest(D[c], V.types(s)["averages"])[0]).astype(np.int16)
        assert (W[s].to_numpy()[fixed] == A[s].type.to_numpy()).all() and (W[["at", "first_frame"]].to_numpy()[fixed][:, 1] == A[s].first_frame.to_numpy()).all(), "start 0 has to give the saved fixed types"
    say(f"{n:,} plays, {len(W):,} windows, all four sets at every frame"); Y = S1.load("noisy").set_index(["data", "id"]); g = Y.groupby(level=[0, 1], sort=False).indices; k, x, y = (Y[c].to_numpy() for c in ("k", "x_05", "y_05")); L = [(k[q], x[q], y[q]) for a, i in zip(U.data, U.play) for q in (g[a, i],)]
    with Pool(9) as pool: N = pool.map(w_noisy, [L[i:i + 200] for i in range(0, n, 200)], chunksize=1)
    for s, (_, r) in V.SETS.items():
        v = np.concatenate([o[s] for o in N])
        if r == "fixed": z = np.full(len(W), -1, np.int16); z[fixed] = v; v = z          # noisy fixed types only for windows from frame 0
        W[s + " noisy"] = v
    say("noisy copies typed"); W.to_parquet(od / "windows.parquet", index=False, compression="zstd"); U.to_parquet(od / "plays.parquet", index=False); U.loc[pictures_of(U)].rename_axis("at").reset_index().to_csv(od / "plays_for_pictures.csv", index=False); say("saved")


if __name__ == "__main__":
    main()
