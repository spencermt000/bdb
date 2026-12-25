"""Phase 2, A2: do frames that are close in the row share position, moment, route, drill and outcome?

    .venv/bin/python -m p1.phase2_near sample    1 play in 40, times only
    .venv/bin/python -m p1.phase2_near           -> out/reports/phase2/A2"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import pandas as pd

from . import together4 as T4
from .common import load_config, out_dir
from .phase2_rows import DRAWS, FULL, LAYERS, POSITIONS, SEED, SETS, SIDES, Rows

ASK, NEAR, WINDOW, CHUNK = 2000, 20, 3, 64
VIEWS = [(f, "all four") for f in FULL] + [("past only", "past only")] + [(f, l) for l in LAYERS for f in FULL]
# what is compared -> (frames it is searched among, side, kind)
FACTORS = {"position": ("everyone", None, "same"), "moment": ("everyone", None, "same"), "drill": ("everyone", "combine", "same"), "route": ("route", "games", "same"), "target": ("target", "games", "yes"), "separation at the throw": ("target", "games", "number"), "pressure allowed": ("pressure", "games", "yes"), "expected points added": ("everyone", "games", "number")}
COLUMN = {"position": "position", "moment": "moment", "drill": "drill", "route": "route", "target": "outcome_target", "separation at the throw": "outcome_separation_at_pass_forward", "pressure allowed": "outcome_pressure_allowed", "expected points added": "outcome_expected_points_added"}


@nb.njit(nogil=True, cache=True)
def nearest(D, first, player_q, play_q, player, play, pool, k):
    """D: asked x frames, squared distances. pool: groups x frames, True where a frame may be chosen. -> groups x asked x k: the nearest frames of other players and other plays, nearest first, ties at random (-1 = too few)."""
    G, Q, N = pool.shape[0], D.shape[0], D.shape[1]; out = np.full((G, Q, k), -1, np.int64); best = np.empty((G, k))
    for q in range(Q):
        best[:] = np.inf
        for n in range(N):
            d = D[q, n] + 1e-4 * ((((first + q) * 2654435761 + n * 40503) * 2246822519 >> 7) % 65536) / 65536.
            for g in range(G):
                if d < best[g, k - 1] and pool[g, n] and player[n] != player_q[q] and play[n] != play_q[q]:
                    j = k - 1
                    while j > 0 and best[g, j - 1] > d: best[g, j] = best[g, j - 1]; out[g, q, j] = out[g, q, j - 1]; j -= 1
                    best[g, j] = d; out[g, q, j] = n
    return out


def pools(Z):
    """Which frames each kind of comparison may use."""
    b = Z.before.to_numpy(); no = (Z.phase == "no throw").to_numpy(); return {"everyone": np.ones(len(Z), bool), "route": b & (Z.route != "").to_numpy(), "target": b & Z.outcome_target.notna().to_numpy(), "pressure": (b | no) & Z.outcome_pressure_allowed.notna().to_numpy()}


def search(X, q, m, P, player, play, workers=10):
    """X: every frame of the side. q: asked rows. m: rows that may be found. P: pool per name. -> name -> asked x NEAR rows."""
    i = np.flatnonzero(m); Y = X[i]; y2 = (Y ** 2).sum(1); po = np.stack([v[i] for v in P.values()]); pl, gp = player[i], play[i]
    def go(a): z = X[q[a:a + CHUNK]]; D = -2 * z @ Y.T; D += y2; D += (z ** 2).sum(1)[:, None]; np.maximum(D, 0, out=D); return nearest(D, a, player[q[a:a + CHUNK]], play[q[a:a + CHUNK]], pl, gp, po, NEAR)
    with ThreadPoolExecutor(workers) as ex: o = np.concatenate(list(ex.map(go, range(0, len(q), CHUNK))), 1)
    return {n: np.where(o[j] >= 0, i[o[j]], -1) for j, n in enumerate(P)}


def lucky(q, ok, Z, how, rng, k=NEAR):
    """k random rows among ok, other player and other play: any ("random"), within 0.3 s ("same time"), or that and his position ("same time and position"). -1 where there is none."""
    fr, pl, gp, po = (Z[c].to_numpy() for c in ("frame", "player", "play", "position")); fr = fr.astype(int); out = np.full((len(q), k), -1); groups = {None: np.flatnonzero(ok)} if how != "same time and position" else {p: np.flatnonzero(ok & (po == p)) for p in np.unique(po[q])}
    for p, i in groups.items():
        a = np.flatnonzero(po[q] == p) if p is not None else np.arange(len(q)); i = i[np.argsort(fr[i], kind="stable")]; f = fr[i]; lo, hi = (np.zeros(len(a), int), np.full(len(a), len(i))) if how == "random" else (np.searchsorted(f, fr[q[a]] - WINDOW), np.searchsorted(f, fr[q[a]] + WINDOW, "right")); todo = np.repeat((hi > lo)[:, None], k, 1); got = np.full((len(a), k), -1)
        for _ in range(60):
            if not todo.any(): break
            r, c = np.nonzero(todo); x = i[lo[r] + (rng.random(len(r)) * (hi - lo)[r]).astype(int)]; fine = (pl[x] != pl[q[a[r]]]) & (gp[x] != gp[q[a[r]]]); got[r[fine], c[fine]] = x[fine]; todo[r[fine], c[fine]] = False
        out[a] = got
    return out


def agree(kind, own, other):
    """Per asked frame: share (%) with the same label or answer, or the average difference. other: asked x k, blank where there is none."""
    ok = other != "" if other.dtype.kind in "UT" else np.isfinite(other); d = 100. * (other == own[:, None]) if kind != "number" else np.abs(other - own[:, None]); return np.where(ok.any(1), np.where(ok, d, 0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)


def score(Z, q, found, side, kinds, D, up, pos):
    """found: pool -> rows. -> list of (factor, position or all, value over redraws, frames)."""
    O = []; who = np.searchsorted(up, Z.player.to_numpy()[q]); P = pools(Z)
    for f, (pool, s, kind) in FACTORS.items():
        if s not in (None, side) or pool not in found or f not in kinds: continue
        v = Z[COLUMN[f]].to_numpy(str if kind == "same" else float); n = found[pool]; ot = v[np.maximum(n, 0)]; ot = np.where(n >= 0, ot, "" if kind == "same" else np.nan); m = P[pool][q] & (v[q] != "" if kind == "same" else np.isfinite(v[q])); a = agree(kind, v[q], ot); parts = [(f, m)] + ([(f"{f}, plays with a yes", m & (v[q] == 1))] if kind == "yes" else [])
        for name, u in parts:
            u = u & np.isfinite(a)
            if not u.any(): continue
            A = T4.per_player(a[u], who[u], len(up)); have = np.unique(pos[np.isfinite(A[:, 0])])
            for g in ("all", *have): j = np.isin(pos, have) if g == "all" else pos == g; x = T4.over_positions(A[j], pos[j], D[:, j])[:, 0]; O.append((name, g, x, int((u & (Z.position.to_numpy()[q] == g)).sum()) if g != "all" else int(u.sum())))
    return O


def lines(base, got, luck):
    """Table rows with ranges, also of the difference with frames of the same time (and position): same asked frames, same redraws."""
    O = []; rg = lambda x: (x[0], *np.nanquantile(x[1:], (.025, .975)))
    for f, g, x, n in got:
        o = base | {"factor": f, "position": g, **dict(zip(("value", "low", "high"), rg(x))), "asked": n}
        for how in ("same time", "same time and position"):
            if how != base["row"] and (how, f, g) in luck: o |= dict(zip((f"minus {how}", f"minus {how}, low", f"minus {how}, high"), rg(x - luck[how, f, g])))
        O.append(o)
    return O


def main():
    small = "sample" in sys.argv; t0 = time.time(); od = out_dir(load_config(), "reports", "phase2", "A2"); R = Rows(40 if small else 1); T, keep = [], {}; say = lambda s: print(f"{time.time() - t0:.0f} s  {s}", flush=True); say("loaded"); W = {}
    for side in SIDES:
        i = np.flatnonzero((R.Z.data == side).to_numpy()); Z = R.Z.iloc[i].reset_index(drop=True); player, play, po = Z.player.to_numpy(), Z.play.to_numpy(), Z.position.to_numpy(str); up = np.unique(player); pos = np.array([po[np.argmax(player == p)] for p in up]); D = T4.redraws(pos, DRAWS, SEED); P = pools(Z) if side == "games" else {"everyone": np.ones(len(Z), bool)}; ask, U, luck = {}, {}, {s: {} for s in SETS}
        for j, s in enumerate(SETS):
            rng = np.random.default_rng([SEED, 21, j]); U[s] = R.used(s)[i]; ask[s] = np.concatenate([rng.permutation(np.flatnonzero(U[s] & (po == p)))[:ASK] for p in POSITIONS]); keep[side, s] = {"asked": i[ask[s]]}
            for how in ("random", "same time", "same time and position"):
                F = {n: lucky(ask[s], U[s] & m, Z, how, rng) for n, m in P.items()}; got = score(Z, ask[s], F, side, FACTORS, D, up, pos); luck[s] |= {(how, f, g): x for f, g, x, _ in got}; T += lines({"data": side, "frames": s, "row": how, "block": "luck"}, got, luck[s])
        for row, block in VIEWS:
            X = R.scaled(row, side, LAYERS if block in ("all four", "past only") else (block,)); t1 = time.time()
            for s in SETS:
                F = search(X, ask[s], U[s], P, player, play); e = F["everyone"]; n = float(np.mean([len(np.unique(play[r[r >= 0]])) for r in e])); T += lines({"data": side, "frames": s, "row": row, "block": block, "plays among the 20": n}, score(Z, ask[s], F, side, FACTORS, D, up, pos), luck[s]); W[side, s] = W.get((side, s), 0) + len(ask[s]) * int(U[s].sum())
                if s == SETS[0] and row in ("fill A and B", "past only") and block in ("all four", "past only"): keep[side, s][row] = np.where(e >= 0, i[np.maximum(e, 0)], -1)
            say(f"{side}, {row}, {block}: {X.shape[1]} columns, {time.time() - t1:.1f} s to search and score")
    if small: say(f"compared {sum(W.values()):,} pairs of frames"); return
    pd.DataFrame(T).to_csv(od / "agreement.csv", index=False); np.savez_compressed(od / "found.npz", **{f"{a}|{b}|{c}": v for (a, b), q in keep.items() for c, v in q.items()}); say("saved")


if __name__ == "__main__":
    main()
