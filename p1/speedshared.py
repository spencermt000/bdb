"""Speed layer: one shared set of types from games and combine (LOG.md, 2026-12-23). This part gets the segments and makes the types; speedshared_run compares them.
The 121 types and every earlier result are only read. Run speedstart first.

    .venv/bin/python -m p1.speedshared          -> out/reports/speed/types_shared/work/
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # first: it sets the thread limits

import numpy as np
import pandas as pd

from . import cutnoise, data, pathcut_types as T, speedcombine as B, speedcombine_grid as G, speedfix as X, speedfull as W, speedtypes as Q, typesplit as TS
from .common import load_config, out_dir
from .fixedlen_an import group_weights
from .pathcut_step4 import HALVINGS, REPS

GAME, COMBINE = 0, 1
BIG = 10                                                    # players a side needs to count by itself
SETS = ("the 121", "shared", "plain rule")
MORE = "games only, more types"                             # games only, stopped at the shared set's number


class Shared(Q.Slicer):
    """Splits a group while over 5% of it doesn't fit, or over 5% of a side (games, combine) with 10 or more players in it. Both sides big: the whole follows from the two sides."""

    def __init__(self, Z, w, side, player, seed=0):
        self.side, self.player = np.asarray(side), np.asarray(player); super().__init__(Z, w, seed)

    def shares(self, path, limit):
        """Share outside the limits: whole group, games, combine (nan = under 10 players)."""
        idx, _, g = self.nodes[path]; w, s, out = self.w[idx], self.side[idx], g > limit; r = [w[out].sum() / w.sum()]
        for k in (GAME, COMBINE):
            m = s == k; r.append(w[m & out].sum() / w[m].sum() if len(np.unique(self.player[idx[m]])) >= BIG else np.nan)
        return r

    def _key(self, path, limit):
        return (0, -self.outside(path, limit)[0], path) if np.nanmax(self.shares(path, limit)) > T.SHARE else (1, -self.far[path], path)


def weights(g, side):
    """Positions equal inside games and inside combine, then each side half (one side alone: all of it)."""
    w = np.zeros(len(g)); s = np.unique(side)
    for k in s:
        w[side == k] = group_weights(np.asarray(g)[side == k]) / len(s)
    return w


def make(name, Z, g, side, player, seed, number=None):
    """Types of one set from these rows: scaled averages (types x 40), largest first."""
    if name in ("the 121", MORE):
        m = side == GAME; Z, g, side, player = Z[m], g[m], side[m], player[m]
    w = weights(g, side); S = Shared(Z, w, side, player, seed) if name == "shared" else Q.Slicer(Z, w, seed); S.full = Z; return Q.make(S, w, W.LIMIT, number, "both")[1]


def w_play(a):
    """Speed and acceleration from the snap on: as tracked, and with 0.5x and 1x noise (the same draws as before)."""
    t, nm = a; k = t["k"] >= 0; s, v = G.speed_accel(t["x"], t["y"]); return [(s[k].copy(), v[k].copy()), *R.w_noise((t["id"], t["k"], t["x"], t["y"], nm))]


def _init(q):
    global D
    D = q


def w_make(a):
    """name, halving (None = all players), which half, seed, number."""
    name, r, first, seed, number = a; m = np.ones(len(D["Z"]), bool) if r is None else np.isin(D["player"], D["half"][r]) == first; return a, make(name, D["Z"][m], D["g"][m], D["side"][m], D["player"][m], seed, number)


def segments(cfg, od):
    """Every game and combine segment (one table), its 40 scaled numbers, and the noisy numbers of the game segments."""
    ids = np.sort(pd.read_parquet(od.parent / "types_fixed/segment_types.parquet", columns=["play"]).play.unique()); u = data.game_units(cfg).set_index("unit_id").reindex(ids); tr = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); G.assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); nm = cutnoise.noise_model(cfg)
    with Pool(9) as pool:
        out = pool.map(w_play, [({k: t[k] for k in ("id", "k", "x", "y")}, nm) for t in tr], chunksize=200)
    sa = [o[0] for o in out]; cuts = [X.cut(s) for s, _ in sa]; t, Z = B.segments(sa, cuts); i = t.rep.to_numpy(); jump = [W.jumps(q["x"], q["y"], q["s"])[q["k"] >= 0] for q in tr]
    gm = t.assign(side=GAME, id=ids[i], nfl=u.nfl_id.to_numpy()[i].astype(int), g=u.pos_group.to_numpy()[i].astype(str), drill="", year=0, start="", position_jump=[bool(jump[j][max(a - 2, 0):b + 3].any()) for j, a, b in zip(i, t.i0, t.i1)])
    N = []
    for m in (1, 2):
        N.append(np.concatenate([Q.numbers(s, a, e[:-1], e[1:], np.full(len(e) - 1, s.max())) for c, o in zip(cuts, out) for s, a in [o[m]] for e in [np.r_[0, c, len(s) - 1]]]) / Q.SCALE)
    r, ct, sc, cc = G.reps_ready(cfg); t, Zc = B.segments(sc, cc); i = t.rep.to_numpy(); st = pd.read_csv(od / "starts.csv").set_index("rep_id").verdict; jump = [W.jumps(q["x"], q["y"], q["s"]) for q in ct]
    co = t.assign(side=COMBINE, id=r.rep_id.to_numpy()[i], nfl=r.nfl_id.to_numpy()[i].astype(int), g=r.pos_group.to_numpy()[i].astype(str), drill=r.drill.to_numpy()[i], year=r.draft_year.to_numpy()[i], start=st.reindex(r.rep_id).fillna("").to_numpy()[i], position_jump=[bool(jump[j][max(a - 2, 0):b + 3].any()) for j, a, b in zip(i, t.i0, t.i1)])
    seg = pd.concat([gm, co], ignore_index=True); seg["left_out"] = (seg.segment == 0) & seg.start.isin(["not real", "can't tell"]) & (seg.kind == "finished") & (seg.g != "LB"); seg["used"] = (seg.kind == "finished") & (seg.g != "LB") & ~seg.left_out; return seg, np.concatenate([Z, Zc]), N


def halves(seg):
    """The same player halves for every set, games and combine together, by position (the game position first)."""
    p = seg[seg.g != "LB"].sort_values("side", kind="stable").drop_duplicates("nfl"); p = p.sort_values("nfl"); ids, g = p.nfl.to_numpy(), p.g.to_numpy(str); rng = np.random.default_rng(4); return [ids[TS.halves(ids, g, rng)] for _ in range(HALVINGS)][:REPS]


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "types_shared"); wk = od / "work"; wk.mkdir(exist_ok=True); seg, Z, N = segments(cfg, od); half = halves(seg); say(f"{len(seg):,} segments, {seg.used.sum():,} used, {seg.left_out.sum()} left out")
    seg.to_parquet(wk / "segments.parquet", index=False); np.savez(wk / "numbers.npz", Z=Z, half_noise=N[0], full_noise=N[1]); m = seg.used.to_numpy(); q = {"Z": Z[m], "g": seg.g.to_numpy(str)[m], "side": seg.side.to_numpy()[m], "player": seg.nfl.to_numpy()[m], "half": half}; jobs = [(n, None, True, 0, None) for n in SETS[1:]] + [(n, r, h, 1 + r, None) for n in SETS[1:] for r in range(REPS) for h in (True, False)] + [("the 121", None, True, 0, None)] + [("the 121", r, h, 1 + r, None) for r in range(REPS) for h in (True, False)]
    with Pool(10, initializer=_init, initargs=(q,)) as pool:
        A = {a[:3]: v for a, v in pool.imap_unordered(w_make, jobs, chunksize=1)}; say("the three sets"); A.update({a[:3]: v for a, v in pool.imap_unordered(w_make, [(MORE, r, h, 1 + r, len(A["shared", r, h])) for r in range(REPS) for h in (True, False)], chunksize=1)})
    old = np.load(od.parent / "types_fixed/average_curves.npz"); assert np.allclose(A["the 121", None, True] * Q.SCALE, old[old.files[0]], atol=1e-9), "the 121 are not the saved ones"
    np.savez(wk / "types.npz", **{f"{n}|{'all' if r is None else r}|{int(h)}": v for (n, r, h), v in sorted(A.items(), key=str)}, **{f"half|{r}": h for r, h in enumerate(half)}); say(", ".join(f"{n}: {len(A[n, None, True])}" for n in SETS))


if __name__ == "__main__":
    main()
