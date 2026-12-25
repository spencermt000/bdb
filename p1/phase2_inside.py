"""Phase 2, C8 and C9: how differently players do the same type, and what the other layers do meanwhile (PHASE2.md, LOG.md 2026-12-24).

    .venv/bin/python -m p1.phase2_inside [C8 C9]   -> out/reports/phase2/C8, C9
    .venv/bin/python -m p1.phase2_inside sample    1 play in 40, only the time"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import together4 as T4
from .common import load_config, out_dir

LAYERS, SIDES, POSITIONS = ("path", "speed", "angle", "layer4"), ("games", "combine"), ("DB", "DL", "EDGE", "OL", "TE", "WR")
NUMBERS = {"path": ["path_yards", "path_gap"], "speed": ["speed_his_max", "speed_start_speed", "speed_end_speed", "speed_gap_together"], "angle": ["angle_amount_turned", "angle_slope", "angle_length_s"], "layer4": ["layer4_net_turn", "layer4_bulge", "layer4_sideways_acceleration", "layer4_speed_range", "layer4_speed_variation", "layer4_net_speed_change", "layer4_average_speed"]}
SIZE = {"path": 182, "speed": 157, "angle": 49, "layer4": 19}
PLAYERS, PIECES, HALVES, DRAWS, SEED = 20, 100, 10, 1000, 20261224
SETS = ("no cut-off layer", "all frames")
INFO = ["speed kept, %", "frames per piece", "dip, % of frames", "rise and fall, % of frames", "direction, degrees"]


# ---------------------------------------------------------------- C8
def deal(player, unit, rng):
    """Every player's units (games or reps) into two halves of the same size. -> half per row."""
    k, i = np.unique(np.c_[player, unit], axis=0, return_inverse=True); o = np.lexsort((rng.random(len(k)), k[:, 0])); first = np.r_[True, np.diff(k[o, 0]) != 0]; at = np.arange(len(k)) - np.maximum.accumulate(np.where(first, np.arange(len(k)), 0)); flip = rng.integers(0, 2, first.sum())[np.cumsum(first) - 1]; h = np.empty(len(k), int); h[o] = (at + flip) % 2; return h[i.ravel()]


def shares(V, who, unit, D, rng, halves=HALVES):
    """V: pieces x numbers; who: player from 0; D: draws x players. -> between-player share per draw and number (0 to 1, can be below 0 by luck)."""
    n = D.shape[1]; V = V - V.mean(0); q = V.shape[1]; tot = lambda Z, m=slice(None): np.stack([np.bincount(who[m], c[m], n) for c in Z.T], 1); N = np.bincount(who, minlength=n).astype(float); S, S2 = tot(V), tot(V ** 2); W = S2 - S ** 2 / np.maximum(N, 1)[:, None]
    dof = D @ np.maximum(N - 1, 0); within = (D @ W) / np.maximum(dof, 1)[:, None]; between = np.zeros((len(D), q))
    for _ in range(halves):
        h = deal(who, unit, rng); a, b = (np.stack([np.bincount(who[h == j], c[h == j], n) for c in V.T], 1) for j in (0, 1)); na, nb = (np.bincount(who[h == j], minlength=n).astype(float) for j in (0, 1)); ok = (na > 0) & (nb > 0); a, b = (np.where(ok[:, None], x / np.maximum(m, 1)[:, None], 0) for x, m in ((a, na), (b, nb))); w = np.where(ok, na * nb / np.maximum(na + nb, 1), 0)
        s = np.maximum(D @ w, 1e-12)[:, None]; cov = (D @ (w[:, None] * a * b)) / s - (D @ (w[:, None] * a)) / s * ((D @ (w[:, None] * b)) / s); between += cov / np.maximum(1 - (D @ w ** 2)[:, None] / s ** 2, 1e-6) / halves
    return between / np.maximum(between + within, 1e-12)


def minus_group(V, player, group, least=10):
    """V minus the average of its group. Rows of groups with fewer than `least` players are blank."""
    g = np.unique(group, return_inverse=True)[1]; n = np.bincount(g); m = np.stack([np.bincount(g, c) for c in V.T], 1) / n[:, None]; k = np.bincount(np.unique(np.c_[g, player], axis=0)[:, 0], minlength=len(n)); out = V - m[g]; out[k[g] < least] = np.nan; return out


def one_type(a):
    """One type at one position: three versions (as it is, minus his lined-up position, luck)."""
    key, V, player, unit, role, seed = a; rng = np.random.default_rng(seed); O = []; versions = {"main": V, "luck": V}
    if key[0] == "games": versions["minus lined-up position"] = minus_group(V, player, role)
    for v, Z in versions.items():
        ok = np.isfinite(Z).all(1); Z, p, u = Z[ok], player[ok], unit[ok]; who = np.unique(p, return_inverse=True)[1]
        if who.max(initial=-1) + 1 < PLAYERS or len(p) < PIECES: continue
        if v == "luck": k, i = np.unique(np.c_[who, u], axis=0, return_inverse=True); who = np.unique(rng.permutation(k[:, 0])[i.ravel()], return_inverse=True)[1]
        n = who.max() + 1; D = np.r_[np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), DRAWS)].astype(float); s = shares(Z, who, u, D, rng); s = np.c_[s, s.mean(1)]; lo, hi = np.quantile(s[1:], (.025, .975), 0)
        for j, c in enumerate([*NUMBERS[key[1]], "average"]): O.append({"data": key[0], "layer": key[1], "position": key[2], "type": key[3], "version": v, "number": c, "between players, %": 100 * s[0, j], "low": 100 * lo[j], "high": 100 * hi[j], "players": n, "pieces": len(p)})
    return O


def c8(cfg, pool, od, step, say):
    c = ["data", "id", "player", "position", "layer", "type", "cut_off", "game_id", "lined_up_position", "drill_merged"]; P = pd.read_parquet(od / "pieces.parquet", columns=[*c, *sum(NUMBERS.values(), [])]); P = P[(P.position != "LB") & ~P.cut_off]; P = P[P.id % step == 0]; J = []
    for s in SIDES:
        for l in LAYERS:
            q = P[(P.data == s) & (P.layer == l) & (P.type > 0)].dropna(subset=NUMBERS[l]); 
            if s == "combine": q = q.copy(); q[NUMBERS[l]] = minus_group(q[NUMBERS[l]].to_numpy(float), q.player.to_numpy(), (q.position.astype(str) + "|" + q.type.astype(str) + "|" + q.drill_merged.astype(str)).to_numpy(str)); q = q.dropna(subset=NUMBERS[l])
            for (p, t), z in q.groupby(["position", "type"]):
                if z.player.nunique() >= PLAYERS and len(z) >= PIECES: J.append(((s, l, p, int(t)), z[NUMBERS[l]].to_numpy(float), z.player.to_numpy(), z.game_id.to_numpy() if s == "games" else z.id.to_numpy(), z.lined_up_position.astype("string").fillna("").to_numpy(str), SEED + len(J)))
    T = pd.DataFrame([o for q in pool.imap_unordered(one_type, J, chunksize=4) for o in q]); say(f"C8: {len(J)} types at a position")
    if step > 1: return
    out = out_dir(cfg, "reports", "phase2", "C8"); T = T.sort_values(["version", "data", "layer", "position", "type", "number"]); T.to_csv(out / "between_players.csv", index=False)


# ---------------------------------------------------------------- C9
def one_condition(a):
    """One type of one layer on one side and set of frames. X: others' types at its frames; per position, players redrawn."""
    key, who, pos, codes, base, num, own, length = a; O, N = [], []; rng = np.random.default_rng(SEED + key[3]); P = {}
    for p in np.unique(pos):
        m = pos == p; q = who[m]; u, i = np.unique(q, return_inverse=True); pc = np.bincount(length[0][length[1] == p]) if (length[1] == p).any() else np.zeros(1)
        if len(u) < PLAYERS or len(length[2][length[1] == p]) < PIECES: continue
        P[p] = (m, i, len(u), np.r_[np.ones((1, len(u))), rng.multinomial(len(u), np.full(len(u), 1 / len(u)), DRAWS)].astype(float))
    if not P: return O, N
    for l, (ty, rows) in codes.items():
        K = SIZE[l]; R, L = [], []
        for p, (m, i, n, D) in P.items():
            C = np.bincount(i * K + ty[m], minlength=n * K).reshape(n, K).astype(float); B = np.zeros((n, K)); u, c = np.unique(rows[m] * n + i, return_counts=True); np.add.at(B, u % n, base[l][u // n] * c[:, None]); t = np.maximum(D @ C.sum(1), 1e-12)[:, None]; r, b = D @ C / t, D @ B / t; R.append(r); L.append(b); O += top5(key, l, p, r, b, n, int(m.sum()))
        O += top5(key, l, "all", np.mean(R, 0), np.mean(L, 0), sum(v[2] for v in P.values()), int(sum(v[0].sum() for v in P.values())))
    A = {}
    for p, (m, i, n, D) in P.items():
        for j, name in enumerate(INFO):
            if name.startswith("frames"):
                z = length[1] == p; w = np.unique(length[0][z], return_inverse=True)[1]; k = w.max() + 1; E = np.r_[np.ones((1, k)), rng.multinomial(k, np.full(k, 1 / k), DRAWS)].astype(float); v = (E @ np.bincount(w, length[2][z], k)) / (E @ np.bincount(w, minlength=k)); b = np.full(len(v), np.nan)
            else: f = lambda x: D @ np.bincount(i, np.where(ok, x, 0)[m], n); x, d = num[j]; ok = np.isfinite(x) & np.isfinite(d); xb, db = own[j]; v, b = (f(y) / np.maximum(f(e), 1e-9) * (1 if j == 4 else 100) for y, e in ((x, d), (xb, db)))
            A[p, name] = (v, b); N.append(row(key, p, name, v, b, n))
    for name in INFO: v, b = (np.mean([A[p, name][k] for p in P], 0) for k in (0, 1)); N.append(row(key, "all", name, v, b, sum(z[2] for z in P.values())))
    return O, N


def row(key, p, name, v, b, n):
    q = lambda z: np.nanquantile(z[1:], (.025, .975)) if np.isfinite(z).any() else (np.nan, np.nan); (lo, hi), (dl, dh) = q(v), q(v - b); return {"data": key[0], "frames": key[1], "layer": key[2], "type": key[3], "position": p, "number": name, "value": v[0], "low": lo, "high": hi, "shuffled": b[0], "minus shuffled": v[0] - b[0], "minus, low": dl, "minus, high": dh, "players": n}


def top5(key, l, p, r, b, n, frames):
    o = np.argsort(-r[0], kind="stable")[:5]; d = np.quantile(r[1:, o] - b[1:, o], (.025, .975), 0); x = np.quantile(r[1:, o], (.025, .975), 0); return [{"data": key[0], "frames": key[1], "layer": key[2], "type": key[3], "position": p, "other layer": l, "rank": k + 1, "other type": int(j), "share, %": 100 * r[0, j], "low": 100 * x[0, k], "high": 100 * x[1, k], "shuffled, %": 100 * b[0, j], "minus, low": 100 * d[0, k], "minus, high": 100 * d[1, k], "players": n, "frames counted": frames} for k, j in enumerate(o) if r[0, j] > 0]


def by_play(ty, play, n, K):
    """Share of each type in every play."""
    c = np.bincount(play * K + ty, minlength=n * K).reshape(n, K).astype(float); return c / np.maximum(c.sum(1, keepdims=True), 1)


def play_mean(x, play, n):
    ok = np.isfinite(x); s, m = np.bincount(play[ok], x[ok], n), np.bincount(play[ok], minlength=n); return s / np.maximum(np.bincount(play, minlength=n), 1), m / np.maximum(np.bincount(play, minlength=n), 1)


def c9(cfg, pool, od, step, say):
    F = pd.read_parquet(od / "frames.parquet", columns=["data", "id", "player", "position", "frame", "path_type", "speed_type", "angle_type", "layer4_has_piece", "layer4_type", "layer4_games_direction", "layer4_combine_direction", "still", "any_cut_off"]); F = F[(F.position != "LB") & F.layer4_has_piece & (F.id % step == 0)].reset_index(drop=True); F[["path_type", "speed_type", "angle_type", "layer4_type"]] = F[["path_type", "speed_type", "angle_type", "layer4_type"]].fillna(0).clip(lower=0).astype(int)
    P = pd.read_parquet(od / "pieces.parquet", columns=["data", "id", "player", "position", "layer", "first_frame", "last_frame", "type", "cut_off", "speed_start_speed", "speed_end_speed", "layer4_is_rise_and_fall", "layer4_is_dip"]); P = P[(P.position != "LB") & (P.id % step == 0)]; F["data"], P["data"] = F.data.astype(str), P.data.astype(str); F["frame"], P["first_frame"] = F.frame.astype("int64"), P.first_frame.astype("int64"); key = ["data", "id"]
    for l, cols in (("speed", ["speed_start_speed", "speed_end_speed"]), ("layer4", ["layer4_is_rise_and_fall", "layer4_is_dip"])): z = P[P.layer == l][[*key, "first_frame", *cols]].rename(columns={"first_frame": "frame"}).sort_values("frame"); F = pd.merge_asof(F.sort_values("frame"), z, on="frame", by=key)
    F = F.sort_values([*key, "frame"], kind="stable").reset_index(drop=True); J = []
    for s in SIDES:
        for st in SETS:
            f = F[(F.data == s) & (~F.any_cut_off if st == SETS[0] else True)].reset_index(drop=True); play = np.unique(f.id, return_inverse=True)[1]; n = play.max() + 1; who, pos = f.player.to_numpy(), f.position.to_numpy(str); T = {l: f[f"{l}_type"].to_numpy() for l in LAYERS}; B = {l: by_play(T[l], play, n, SIZE[l]).astype(np.float32) for l in LAYERS}; one = np.ones(len(f)); fl = lambda c: f[c].astype("boolean").fillna(False).to_numpy(float); a, b = f.speed_start_speed.to_numpy(float), f.speed_end_speed.to_numpy(float); d = np.where(f.still, np.nan, f["layer4_games_direction" if s == "games" else "layer4_combine_direction"].to_numpy(float)); X = [(b, a), None, (fl("layer4_is_dip"), one), (fl("layer4_is_rise_and_fall"), one), (d, one * np.isfinite(d))]; Y = [None if x is None else tuple(play_mean(np.where(np.isfinite(z), z, 0), play, n)[0] for z in x) for x in X]; X = [None if x is None else tuple(np.nan_to_num(z) for z in x) for x in X]
            for l in LAYERS:
                q = P[(P.data == s) & (P.layer == l) & (P.type > 0)]; q = q[~q.cut_off] if st == SETS[0] else q; G = {t: (z.player.to_numpy(int), z.position.to_numpy(str), (z.last_frame - z.first_frame).to_numpy(float)) for t, z in q.groupby("type") if len(z) >= PIECES and z.player.nunique() >= PLAYERS}; order = np.argsort(T[l], kind="stable"); at = np.searchsorted(T[l][order], np.arange(SIZE[l] + 1))
                for t in G:
                    i = order[at[t]:at[t + 1]]
                    if not len(i): continue
                    pu, pi = np.unique(play[i], return_inverse=True); J.append(((s, st, l, int(t)), who[i], pos[i], {o: (T[o][i], pi) for o in LAYERS if o != l}, {o: B[o][pu] for o in LAYERS if o != l}, [None if x is None else (x[0][i], x[1][i]) for x in X], [None if y is None else (y[0][play[i]], y[1][play[i]]) for y in Y], G[t]))
    say(f"C9: {len(J)} types to do"); R = list(pool.imap_unordered(one_condition, sorted(J, key=lambda j: -len(j[1])), chunksize=1)); say("C9: done")
    if step > 1: return
    out = out_dir(cfg, "reports", "phase2", "C9"); k = ["frames", "data", "layer", "type", "position"]; pd.DataFrame([o for r in R for o in r[0]]).sort_values([*k, "other layer", "rank"]).to_csv(out / "other_types.csv", index=False); pd.DataFrame([o for r in R for o in r[1]]).sort_values([*k, "number"]).to_csv(out / "numbers.csv", index=False)


def least(a, b):
    global PLAYERS, PIECES; PLAYERS, PIECES = a, b


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "phase2"); step = 40 if "sample" in sys.argv else 1; w = [x for x in sys.argv[1:] if x != "sample"] or ["C8", "C9"]
    size = (5, 10) if step > 1 else (PLAYERS, PIECES); least(*size)
    with Pool(8, least, size) as pool:
        if "C8" in w: c8(cfg, pool, od, step, say)
        if "C9" in w: c9(cfg, pool, od, step, say)
    say("saved" if step == 1 else "sample done, nothing kept")


if __name__ == "__main__":
    main()
