"""Phase 1 check, step 0: 200 random plays worked out again from the raw csv files with separate code (LOG.md, 2026-12-24). Nothing here comes from the layers' own cutting or typing functions; smoothing, standing still and direction come from the separate code in phase2_check.

    .venv/bin/python -m p1.check1_setup_check     -> out/reports/phase1_check/setup/checks_plays.csv
    ... check1_setup_check SEED                    another 200 plays, only printed"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv

from .common import load_config, out_dir, raw
from .phase2_check import facing, fold, smooth_all, walked
from .units import DRILL_KEYS, KEYS

SEED, EACH, NEAR_TIE = 11, 100, 1e-3
DEFENSE = ("DB", "DL", "EDGE", "LB")


# ---------------------------------------------------------------- raw tracks
def read(a):
    """Rows of one csv for these numbers of `key`, only the columns needed."""
    path, cols, key, ids = a; t = pv.read_csv(path, parse_options=pv.ParseOptions(newlines_in_values="player_play" in path), convert_options=pv.ConvertOptions(include_columns=cols)); return t.filter(pc.is_in(t[key], pc.cast(pa.array(ids), t[key].type))).to_pandas()


def tracks(cfg, D):
    """(data, id) -> x, y, frames before the snap, play goes left."""
    d = out_dir(cfg, "data"); g, c = D[D.data == "games"], D[D.data == "combine"]; U = pd.read_parquet(d / "game_units.parquet").set_index("unit_id").loc[g.id].reset_index(); r = pd.read_parquet(d / "drill_reps.parquet").set_index("rep_id").loc[c.id].reset_index(); end = pd.read_parquet(d / "game_end.parquet").set_index("unit_id").end_k; out = {}
    jobs = [(str(raw(cfg, f"game_tracking_{y}.csv")), [*KEYS, "time", "x", "y", "event"], "nfl_id", U.nfl_id.unique().tolist()) for y in cfg["units"]["seasons"]] + [(str(raw(cfg, "combine_tracking.csv")), [*DRILL_KEYS, "entity_type", "time", "x", "y"], "nfl_id", r.nfl_id.unique().tolist()), (str(raw(cfg, "player_play.csv")), [*KEYS, "play_direction"], "nfl_id", U.nfl_id.unique().tolist())]
    with Pool(3) as pool: *G, C, W = pool.map(read, jobs, chunksize=1)
    left = W.merge(U[[*KEYS, "unit_id"]], on=KEYS).set_index("unit_id").play_direction
    for t in G:
        for i, p in t.merge(U[[*KEYS, "unit_id"]], on=KEYS).groupby("unit_id"): p = p.assign(time=pd.to_datetime(p.time)).sort_values("time"); snap = int(np.argmax(p.event.to_numpy() == "ball_snap")); a = max(snap - 10, 0); b = len(p) if not np.isfinite(end[i]) else int(snap + end[i] + 1); out["games", i] = p.x.to_numpy(float)[a:b], p.y.to_numpy(float)[a:b], snap - a, left[i] == "left"
    t = C.merge(r[[*DRILL_KEYS, "rep_id", "n"]], on=DRILL_KEYS); t = t[t.x.notna() & t.y.notna() & (t.entity_type == "PLAYER")]
    for i, p in t.groupby("rep_id"):
        p = p.assign(time=pd.to_datetime(p.time)).sort_values("time")
        if len(p) == p.n.iloc[0]: out["combine", i] = p.x.to_numpy(float), p.y.to_numpy(float), 0, None
    return out


# ---------------------------------------------------------------- the layers, in plain code
def closest(v, C):
    """-> type from 1, and whether a second one is as good as tied."""
    d = np.sqrt(((C - v) ** 2).mean(1)); o = np.argsort(d); return int(o[0]) + 1, d[o[1]] - d[o[0]] < NEAR_TIE


def path(p, v, T):
    """Going forward: cut once the path since the last cut is v yards longer than the straight line, and at least 1 yd."""
    at, pts, d = walked(p); L = d[-1]
    if L < .1: return []
    n = max(int(round(L / .1)), 1); h = L / n; g = np.linspace(0, L, n + 1); Q = np.array([[np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])] for s in g]); cuts, i = [0], 0
    for j in range(1, n):
        if (j - i) * h >= 1 - 1e-6 * h and (j - i) * h - np.linalg.norm(Q[j] - Q[i]) > v + 1e-9: cuts.append(j); i = j
    out = []; cuts.append(n)
    for a, b in zip(cuts[:-1], cuts[1:]):
        w = np.linspace(a, b, 20); S = np.stack([np.interp(w, np.arange(n + 1), Q[:, c]) for c in (0, 1)], 1) - Q[a]; e = S[-1]
        if np.linalg.norm(e) < .5: B = Q[a:b + 1] - Q[a]; e = B[np.linalg.norm(B, axis=1).argmax()]
        z = np.conj(complex(*e)) / abs(complex(*e)); S = (S[:, 0] + 1j * S[:, 1]) * z / ((b - a) * h); both = [closest(np.r_[S.real, k * S.imag], T) for k in (1, -1)]; gap = [((T[t - 1] - np.r_[S.real, k * S.imag]) ** 2).sum() for (t, _), k in zip(both, (1, -1))]; k = int(np.argmin(gap)); f = lambda j: 0 if j == 0 else len(at) - 1 if j == n else int(np.flatnonzero(at >= j * h - 1e-6)[0]); out.append((f(a), f(b), *both[k]))
    return out


def speed_cuts(s, line=.4):
    """A high counts once speed is `line` under it, a low once speed is `line` over it. The first move only sets the way."""
    c, up, i0 = [], None, 0; best = lambda a, b, w: a + int(np.flatnonzero(np.isclose(s[a:b + 1], w(s[a:b + 1]), rtol=0, atol=1e-9))[0])
    for i in range(1, len(s)):
        hi, lo = best(i0, i, np.max), best(i0, i, np.min)
        if up is not False and s[hi] - s[i] >= line - 1e-9:
            if up: c.append(hi)
            up, i0 = False, i
        elif up is not True and s[i] - s[lo] >= line - 1e-9:
            if up is False: c.append(lo)
            up, i0 = True, i
    c = [i for i in c if i >= 3 and len(s) - 1 - i >= 3]
    while True:
        near = [(abs(s[b] - s[a]), a, b) for a, b in zip(c[:-1], c[1:]) if b - a < 3]
        if not near: return c
        _, a, b = min(near); c = [i for i in c if i not in (a, b)]


def speed(S, z, T):
    v = np.hypot(S[:, 2], S[:, 3]); n = len(v); a = np.array([(v[min(i + 1, n - 1)] - v[max(i - 1, 0)]) * 10 / (min(i + 1, n - 1) - max(i - 1, 0)) for i in range(n)])[z:]; s = v[z:]; e = [0, *speed_cuts(s), len(s) - 1]; f = np.arange(len(s)); return [(i, j, *closest(np.r_[100 * np.interp(np.linspace(i, j, 20), f, s) / s.max() / 12.5, np.interp(np.linspace(i, j, 20), f, a) / 1.25], T)) for i, j in zip(e[:-1], e[1:])]


def bent(r, knots, cost=200.):
    """Best connected straight lines with these knots: squared misfit + cost per cut, and the lines' values at the knots."""
    x = np.arange(len(r)); B = np.stack([np.interp(x, knots, np.eye(len(knots))[i]) for i in range(len(knots))], 1); v = np.linalg.lstsq(B, r, rcond=None)[0]; return ((r - B @ v) ** 2).sum() + cost * (len(knots) - 2), v


def better_nearby(r, knots, moved=3):
    """How much cheaper the best neighbor is (one cut taken out, put in, or moved)."""
    now = bent(r, knots)[0]; k = list(knots); tries = [k[:i] + k[i + 1:] for i in range(1, len(k) - 1)] + [sorted(k + [j]) for j in range(1, len(r) - 1) if j not in k]
    for i in range(1, len(k) - 1): tries += [k[:i] + [k[i] + m] + k[i + 1:] for m in range(-moved, moved + 1) if m and k[i - 1] < k[i] + m < k[i + 1]]
    return now - min([bent(r, t)[0] for t in tries], default=np.inf)


def angle_type(amount, slope, Q):
    """Row: 30 degrees each. Column: middle = 10 deg/s or 1.5 times past the lower border, the same again to the upper border. No type there: the nearest one, in steps of the limit. -> type, close to a border."""
    edge, mid = [0.], []
    while len(mid) <= max(Q[:, 1].max(), 0) or edge[-1] <= slope: mid.append(max(edge[-1] + 10, edge[-1] * 1.5)); edge.append(max(mid[-1] + 10, mid[-1] * 1.5))
    row, col = int(amount // 30), int(np.searchsorted(edge, slope, "right") - 1); hit = np.flatnonzero((Q == (row, col)).all(1)); tie = min(abs(amount - 30 * round(amount / 30)) if amount > 15 else 1, np.abs(np.array(edge[1:]) - slope).min()) < 1e-3
    if len(hit): return int(hit[0]) + 1, tie
    u = lambda s: s / 10 if s <= 10 / np.log(1.5) else 1 / np.log(1.5) + np.log(s * np.log(1.5) / 10) / np.log(1.5); d = [np.hypot((30 * i + 15 - amount) / 15, u(mid[j]) - u(slope)) for i, j in Q]; o = np.argsort(d); return int(o[0]) + 1, tie or d[o[1]] - d[o[0]] < NEAR_TIE


def layer4(S, z, a, zero, T):
    """Every 4 moves: 6 numbers, the type, and the group of the straight line's direction."""
    P, s = S[z:, :2], np.hypot(S[z:, 2], S[z:, 3]); out = []; q = [i for i, n in enumerate(T["features"]) if T["weights"][i] > 0]; names = [T["features"][i] for i in q]; f0, lo, hi, sd0 = T["net_speed_change_scaling"]
    for i in range(0, len(s) - 4, 4):
        p, w = P[i:i + 5], s[i:i + 5]; edge = (np.abs(w - .5) < 1e-9).any()   # exactly on the border of still
        if (w < .5).all(): out.append((i, i + 4, 0, edge, 0, edge)); continue
        t = np.diff(a[i:i + 5]); t = (t + 180) % 360 - 180; side = (w[1:] + w[:-1]) / 2 * np.radians(t) * 10; e = p[4] - p[0]; far = np.linalg.norm(np.diff(p, axis=0), axis=1).sum(); u = np.clip((p - p[0]) @ e / max(e @ e, 1e-24), 0, 1); m = w.mean(); val = {"net turn": abs(t.sum()), "bulge": np.linalg.norm(p - p[0] - u[:, None] * e, axis=1).max() / far, "speed range": w.max() - w.min(), "speed variation": w.std() / m if m >= 1e-6 else 0, "sideways acceleration": np.abs(side).max()}; x = []
        for j, n in zip(q, names):
            if n == "net speed change": c = w[4] - w[0]; x.append(np.clip(np.sign(c) * np.log(1 + abs(c) / f0), lo, hi) / sd0)
            else: x.append((np.clip(np.log(val[n] + T["floor"][j]), T["low"][j], T["high"][j]) - T["mean"][j]) / T["sd"][j])
        d = np.sort(g := np.sqrt((((np.array(x) * np.sqrt(T["weights"][q]))[None] - T["averages"][:, q]) ** 2).sum(1))); y = fold(np.degrees(np.arctan2(*e)) - zero); out.append((i, i + 4, int(g.argmin()) + 1, edge or d[1] - d[0] < NEAR_TIE, 1 + sum(y >= b for b in (22.5, 67.5, 112.5, 157.5)), min(abs(y - b) for b in (22.5, 67.5, 112.5, 157.5)) < .01 or edge))
    return out


def one(a):
    """One play: every number that differs from the saved table."""
    key, pos, (x, y, z, left), P, T = a; S = smooth_all(x, y); d, h = facing(S, z); O = []; n = len(S) - z
    if left is None:
        q = S[:, :2][min(h, n - 1):]; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; e = np.array([np.interp(2, t, q[:, c]) for c in (0, 1)]) if t[-1] >= 2 else q[np.linalg.norm(q - q[0], axis=1).argmax()]; zero = np.degrees(np.arctan2(*(e - q[0])))
    else: zero = 270. if left != (pos in DEFENSE) else 90.
    def say(what, bad, of, tie=0): O.append((*key, what, int(bad), int(of), int(tie)))
    def compare(l, new):
        s = P[P.layer == l]; b = list(zip(s.first_frame, s.last_frame)); m = [(int(q[0]), int(q[1])) for q in new]; ok = b == m
        same = not ok and l == "speed" and len(b) == len(m) and all(abs(v[p[1]] - v[q[1]]) < 1e-5 for p, q in zip(b, m)); say(f"{l}: first and last frames", not (ok or same), 1, same)     # two frames equally fast: positions are saved rounded to 0.000004 yd, and that decides
        if ok: df = [q[2] != t for q, t in zip(new, s.type)]; tie = [k and q[3] for k, q in zip(df, new)]; say(f"{l}: types", sum(df) - sum(tie), len(df), sum(tie))
    v = np.hypot(S[z:, 2], S[z:, 3]); compare("path", path(S[z:, :2], T["v"], T["path"])); compare("speed", speed(S, z, T["speed"]))
    e = np.where(v < 1e-6, np.nan, np.degrees(np.arctan2(S[z:, 2], S[z:, 3]))); ok = np.flatnonzero(np.isfinite(e)); e = e[ok[np.maximum(np.searchsorted(ok, np.arange(n), "right") - 1, 0)]] if len(ok) else np.zeros(n); F = layer4(S, z, e, zero, T["four"]); compare("layer 4", F); g = P[P.layer == "direction"].type.to_numpy()
    if len(g) == len(F): df = [q[4] != t for q, t in zip(F, g)]; tie = [k and q[5] for k, q in zip(df, F)]; say("direction: groups", sum(df) - sum(tie), len(df), sum(tie))
    s = P[P.layer == "average speed"]; w = np.array([v[i:i + 5].mean() for i in s.first_frame]); say("average speed: groups", sum(1 + (T["groups"][1:] <= m).sum() != t and np.abs(T["groups"][1:] - m).min() > 1e-6 for m, t in zip(w, s.type)), len(s))
    s = P[P.layer == "angle"]
    if len(s):
        r = d[h:] - d[h]; k = [int(s.first_frame.iloc[0]) - h, *(s.last_frame - h)]; say("angle: first and last frame of the play", k[0] != 0 or k[-1] != len(r) - 1, 1); say("angle: a cut added, removed or moved fits better", better_nearby(r, k) > 1e-4, 1); u = bent(r, k)[1]; new = [angle_type(abs(r[j] - r[i]), abs(q - p) / (j - i) * 10, T["angle"]) for i, j, p, q in zip(k[:-1], k[1:], u[:-1], u[1:])]; df = [q[0] != t for q, t in zip(new, s.type)]; tie = [m and q[1] for m, q in zip(df, new)]; say("angle: types", sum(df) - sum(tie), len(df), sum(tie))
    return O


def main():
    t0 = time.time(); seed = int(sys.argv[1]) if len(sys.argv) > 1 else SEED; cfg = load_config(); od = out_dir(cfg, "reports", "phase1_check", "setup"); r = cfg["paths"]["out"] / "reports"; D = pd.read_parquet(od / "plays.parquet"); D = pd.concat([q.sample(EACH, random_state=seed) for _, q in D.groupby("data")]); X = pd.read_parquet(od / "pieces.parquet"); by = {k: v for k, v in X[X.id.isin(D.id)].groupby(["data", "id"])}
    T = {"v": json.loads((r / "path/step2/settings.json").read_text())["C yards, few"], "path": np.load(r / "path/step4/average_shapes.npz")["C yards|few|4%"], "speed": np.load(r / "speed/types_shared/average_curves.npz")["plain_rule"] / np.repeat((12.5, 1.25), 20), "angle": pd.read_csv(r / "angle/v1_final/types.csv")[["row", "column"]].to_numpy(), "four": dict(np.load(r / "layers/fixed4_v1_final/types.npz")), "groups": pd.read_csv(od / "speed_groups.csv")["from"].to_numpy()}
    R = tracks(cfg, D); print(f"{time.time() - t0:.0f} s  raw tracks of {len(R)} plays", flush=True); jobs = [((p.data, p.id), p.position, R[p.data, p.id], by[p.data, p.id], T) for p in D.itertuples() if (p.data, p.id) in R]
    with Pool(9) as pool: out = [o for q in pool.map(one, jobs, chunksize=4) for o in q]
    N = pd.read_parquet(od / "noisy.parquet"); N = {k: v for k, v in N[N.id.isin(D.id)].groupby(["data", "id"])}
    for (a, i), (x, y, z, _) in R.items(): q = N[a, i]; same = len(q) == len(x) and np.allclose(q.x, x) and np.allclose(q.y, y) and (q.k == np.arange(len(x)) - z).all(); out.append((a, i, "raw x and y beside the noisy copies", int(not same), 1, 0))
    O = pd.DataFrame(out, columns=["data", "id", "check", "wrong", "of", "tie"]); G = O.groupby(["data", "check"], sort=False)[["wrong", "of", "tie"]].sum().reset_index().rename(columns={"tie": "differ but tied"}); G["plays not found in the csv"] = G.data.map({w: EACH - sum(k[0] == w for k in R) for w in ("games", "combine")}); seed != SEED or G.to_csv(od / "checks_plays.csv", index=False); print(G.to_string()); print(O[O.wrong > 0].head(20).to_string()); print(f"{time.time() - t0:.0f} s"); assert len(R) == 2 * EACH, "plays missing"; assert not O.wrong.any(), "something differs"


if __name__ == "__main__":
    main()
