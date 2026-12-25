"""Phase 2: checks of the two saved tables (LOG.md, 2026-12-23). Reads the files again and works random frames out from the raw csv with separate code (nothing from the layers' smoothing, path, speed or angle functions).

    .venv/bin/python -m p1.phase2_check [sample]     -> out/reports/phase2/checks.csv"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import phase2_tables as T
from .common import load_config, out_dir, raw
from .splits import load_splits
from .units import DRILL_KEYS, KEYS

SEED, FRAMES, REFERENCE = 20261223, 200, 90


# ---------------------------------------------------------------- separate code for one frame
def fit(v, i, d=0):
    """Smoothed v (or its slope per second) at frame i: a parabola through the 5 frames around it, the first or last 5 at the ends."""
    n = len(v)
    if n < 5: raise ValueError("too short")
    a = min(max(i - 2, 0), n - 5); t = (np.arange(a, a + 5) - i) / 10; p = np.polyfit(t, v[a:a + 5], 2); return p[2] if d == 0 else p[1]


def smooth_all(x, y): return np.array([[fit(x, i), fit(y, i), fit(x, i, 1), fit(y, i, 1)] for i in range(len(x))])


def stops(p):
    """Standing-still stretches: 5 or more frames within 0.25 yd of the first."""
    out, i = [], 0
    while i < len(p):
        far = np.hypot(*(p[i:] - p[i]).T) > .25; j = i + (int(np.argmax(far)) if far.any() else len(p) - i)
        if j - i >= 5: out.append((i, j)); i = j
        else: i += 1
    return out


def walked(p):
    """Yards traveled at every frame, and the corner points of the path."""
    of, pts, i, s = np.zeros(len(p), int), [], 0, dict(stops(p))
    while i < len(p):
        j = s.get(i, i + 1); pts.append(p[i:j].mean(0)); of[i:j] = len(pts) - 1; i = j
    pts = np.array(pts); d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]; return d[of], pts, d


def facing(S, z):
    """Direction in degrees at every frame after the snap, unwrapped, and the frames he holds still at the start."""
    v = np.hypot(S[:, 2], S[:, 3]); a = np.where(v < 1e-6, np.nan, np.degrees(np.arctan2(S[:, 2], S[:, 3]))); s = stops(S[z:, :2]); h = s[0][1] if s and s[0][0] == 0 else 0
    if h: a = a[z:]; a[:h] = np.nan
    ok = np.flatnonzero(np.isfinite(a))
    if not len(ok): return np.full(len(S) - z, np.nan), h
    a = np.interp(np.arange(len(a)), ok, np.degrees(np.unwrap(np.radians(a[ok])))); return (a if h else a[z:]), h


def fold(a): return abs((a + 180) % 360 - 180)


def again(x, y, z, f, row, first, zero):
    """One frame worked out from raw x and y. z: frames before the snap. first: first frame of his path, speed, angle and layer 4 piece. zero: the direction that counts as 0 (combine: None)."""
    S = smooth_all(x, y); v = np.hypot(S[:, 2], S[:, 3]); s = v[z:]; acc = np.array([(v[min(i + 1, len(v) - 1)] - v[max(i - 1, 0)]) / ((min(i + 1, len(v) - 1) - max(i - 1, 0)) / 10) for i in range(len(v))])[z:]; yd, pts, d = walked(S[z:, :2]); a, h = facing(S, z); o = {"speed_yds": s[f], "speed_pct_of_play_max": 100 * s[f] / s.max(), "acceleration": acc[f]}
    if zero is None:
        P = S[z:, :2][min(h, len(s) - 1):]; t = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; e = np.array([np.interp(2, t, P[:, c]) for c in (0, 1)]) if t[-1] >= 2 else P[np.hypot(*(P - P[0]).T).argmax()]; zero = np.degrees(np.arctan2(*(e - P[0]))); o["combine_direction_from_his_first_direction"] = fold(a[f] - zero)
    else: o["games_direction_from_his_own_way"] = fold(a[f] - zero)
    i = first["speed"]; u = np.interp(np.linspace(i, f, 20), np.arange(len(s)), s); o |= {f"speed_so_far_{j + 1}": 100 * u[j] / s.max() for j in (0, 7, 13, 19)}
    if first["angle"] >= 0: i = first["angle"]; o["angle_turned_so_far"] = abs(a[f] - a[i]); o["angle_slope_so_far"] = 10 * abs(a[f] - a[i]) / max(f - i, 1)
    if first["layer4"] >= 0:
        i = first["layer4"]; q = s[i:i + 5]; p = S[z + i:z + i + 5, :2]; w = np.hypot(*np.diff(p, axis=0).T).sum(); o |= {"layer4_speed_range": q.max() - q.min(), "layer4_net_speed_change": q[4] - q[0], "layer4_average_speed": q.mean(), "layer4_speed_variation": q.std() / q.mean() if q.mean() >= 1e-6 else 0.}
        c = p[4] - p[0]; g = np.clip(((p - p[0]) @ c) / max(c @ c, 1e-24), 0, 1); o["layer4_bulge"] = np.hypot(*(p - p[0] - g[:, None] * c).T).max() / w if w > 1e-9 else 0.
    y0 = yd[f] - row["path_yards_in"]                       # where his piece starts, in yards; must be the start of a piece
    if row["path_yards_in"] >= 1.2 and row["path_line"] >= .7:
        at = np.linspace(y0, yd[f], 20); q = np.stack([np.interp(at, d, pts[:, c]) for c in (0, 1)], 1); q -= q[0]; e = q[-1]
        if np.hypot(*e) >= .7: r = np.hypot(*e); X = np.stack([q @ e, e[0] * q[:, 1] - e[1] * q[:, 0]], 1) / r / (yd[f] - y0); o |= {f"path_shape_x{j + 1}": X[j, 0] for j in (6, 12, 19)} | {f"|path_shape_y{j + 1}|": abs(X[j, 1]) for j in (6, 12, 19)}
    if z + f >= 4:                                          # only frames up to now
        n = z + f + 1; S = smooth_all(x[:n], y[:n]); v = np.hypot(S[:, 2], S[:, 3]); a, h = facing(S, z); o |= {"past_speed": v[-1], "past_max_speed": v[z:].max(), "past_speed_pct": 100 * v[-1] / v[z:].max() if v[z:].max() > 1e-6 else 0., "past_acceleration": (v[-1] - v[-2]) * 10, "past_yards": walked(S[z:, :2])[0][-1]}
        if h < len(a) and np.isfinite(a).all(): o["past_net_turn"] = abs(a[-1] - a[h])
        if "games_direction_from_his_own_way" in o: o["past_direction"] = fold(a[-1] - zero)
    return o


def raw_tracks(cfg, q):
    """Raw x and y straight from the csv files for the plays in q. -> (data, id) -> x, y, frames before the snap."""
    out = {}; g = q[q.data == "games"]; u = pd.read_parquet(out_dir(cfg, "data") / "game_units.parquet").set_index("unit_id").loc[g.id.unique()].reset_index(); end = pd.read_parquet(out_dir(cfg, "data") / "game_end.parquet").set_index("unit_id").end_k; left = pd.read_csv(raw(cfg, "player_play.csv"), usecols=[*KEYS, "play_direction"]).merge(u[[*KEYS, "unit_id"]], on=KEYS).set_index("unit_id").play_direction
    for yr in cfg["units"]["seasons"]:
        t = pd.read_csv(raw(cfg, f"game_tracking_{yr}.csv"), usecols=[*KEYS, "time", "x", "y", "event"]).merge(u[[*KEYS, "unit_id"]], on=KEYS)
        for i, p in t.groupby("unit_id"): p = p.assign(time=pd.to_datetime(p.time)).sort_values("time"); snap = int(np.argmax(p.event.to_numpy() == "ball_snap")); a = max(snap - 10, 0); b = len(p) if not np.isfinite(end[i]) else int(snap + end[i] + 1); out["games", i] = p.x.to_numpy(float)[a:b], p.y.to_numpy(float)[a:b], snap - a, left[i] == "left"
    c = q[q.data == "combine"]; r = pd.read_parquet(out_dir(cfg, "data") / "drill_reps.parquet").set_index("rep_id").loc[c.id.unique()].reset_index(); t = pd.read_csv(raw(cfg, "combine_tracking.csv"), usecols=[*DRILL_KEYS, "entity_type", "time", "x", "y"], low_memory=False).merge(r[[*DRILL_KEYS, "rep_id", "n"]], on=DRILL_KEYS); t = t[t.x.notna() & t.y.notna()]
    for i, p in t.groupby("rep_id"):
        p = p.assign(time=pd.to_datetime(p.time)).sort_values("time")
        if len(p) == p.n.iloc[0]: out["combine", i] = p.x.to_numpy(float), p.y.to_numpy(float), 0, None
    return out


def w_reference(t):
    """The largest difference between the saved past-only numbers' function and the layers' own functions on the cut play."""
    k, x, y, left, d = t["k"], t["x"], t["y"], t["left"], t["defense"]; slow = lambda *q: T.past(*q, left, d); a = T.past(k, x, y, left, d); b = T.fast(k, x, y, None if left is None else T.D.own_way(left, d), slow); return t["data"], t["id"], a, b


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "phase2"); wd = od / "work_sample" if "sample" in sys.argv else od; Z = pd.read_parquet(wd / "frames.parquet"); P = pd.read_parquet(wd / "pieces.parquet"); rep = cfg["paths"]["out"] / "reports"; O = []; say = lambda n, bad, of, note="": (O.append({"check": n, "wrong": int(bad), "of": int(of), "note": note}), print(f"{'ok ' if not bad else 'BAD'} {n}: {bad:,} wrong of {of:,} {note}", flush=True))
    Z["data"] = Z.data.astype(str); K = ["data", "id"]; n = Z.groupby(K, sort=False).size()
    # who is in it
    sp = load_splits(cfg).set_index("nfl_id").split; say("test players", (sp.reindex(Z.player.unique()) == "test").sum() + sp.reindex(Z.player.unique()).isna().sum(), Z.player.nunique()); mk = pd.read_csv(rep / "angle/turns/cutting/plays_to_mark.csv").play; say("marked plays", Z[Z.data == "games"].id.drop_duplicates().isin(mk).sum(), len(mk)); say("LB building", (Z.building & (Z.position == "LB")).sum(), (Z.position == "LB").sum())
    # against the saved frame map and the saved pieces
    f = pd.read_parquet(rep / "layers/frame_map_2/work/frames_placed.parquet", columns=[*K, "frame", *[f"{l}_{c}" for l in T.G.LAYERS for c in ("type", "position", "frames", "cut_off", "too_short")], "held", "speed", "acceleration", "direction"]); f["data"] = f.data.astype(str); m = Z.merge(f, on=[*K, "frame"], how="left", suffixes=("", "_old"), validate="1:1"); say("frames missing in the frame map", m.speed.isna().sum(), len(m))
    if wd == od: say("frames of the frame map missing here", len(f) - len(Z), len(f))
    for l in T.G.LAYERS:
        t = m[f"{l}_type_old"].where(m[f"{l}_type_old"] != 49, 0) if l == "angle" else m[f"{l}_type_old"]; say(f"{l}: type per frame", (t != m[f"{l}_type"]).sum(), len(m)); say(f"{l}: cut-off mark", (m[f"{l}_cut_off"] != m[f"{l}_cut_off_old"]).sum(), len(m)); say(f"{l}: too-short mark", (m[f"{l}_too_short"] != m[f"{l}_too_short_old"]).sum(), len(m))
    say("speed and acceleration", ((m.speed - m.speed_yds).abs() > 1e-4).sum() + ((m.acceleration - m.acceleration_old).abs() > 1e-4).sum(), 2 * len(m)); g = m.data == "games"; say("games direction", ((m.direction.abs() - m.games_direction_from_his_own_way).abs()[g] > .01).sum(), g.sum())
    # pieces add up, and frames say what the pieces say
    q = P.assign(moves=P.last_frame - P.first_frame).groupby([*K, "layer"]).moves.sum().unstack().reindex(n.index).fillna(0); hold = Z[Z.held].groupby(K).size().reindex(n.index).fillna(0); w = n - 1; one = (P[P.layer == "path"].groupby(K).size().reindex(n.index).fillna(0) > 0); say("path: moves add up", ((q.path != w) & one).sum(), len(n)); say("speed: moves add up", (q.speed != w).sum(), len(n)); has = q.angle > 0; say("angle: moves plus the hold", ((q.angle + hold != w) & has).sum(), has.sum(), f"{(~has).sum()} plays without an angle piece"); say("layer 4: moves plus leftovers", (~(w - q.layer4).between(0, 3)).sum(), len(n))
    for l in T.LAYERS:
        a = P[P.layer == l][[*K, "first_frame", "last_frame", "type"]].sort_values([*K, "first_frame"]); at = Z[[*K, "frame", f"{l}_type"]].merge(a.rename(columns={"first_frame": "frame"}), on=[*K, "frame"], how="inner"); say(f"{l}: every piece starts at its frame with its type", (at.type != at[f"{l}_type"]).sum() + len(a) - len(at), len(a))
    if wd == od:
        k = Z[(Z.position != "LB") & Z.layer4_has_piece]
        for d, x, half in (("games", 90281, 3707), ("combine", 35524, 854)): c = np.sort(k[k.data == d].assign(a=lambda z: z.angle_type.where(~z.held, 49)).groupby(["path_type", "speed_type", "a", "layer4_type"]).size())[::-1]; say(f"combinations, {d}: the known {x:,} and {half:,}", abs(len(c) - x) + abs(int((np.cumsum(c) < c.sum() / 2).sum()) + 1 - half), x)
    # context against the csv, 2,000 random plays
    a = P[P.data == "games"].drop_duplicates("id"); a = a.sample(min(2000, len(a)), random_state=1); u = pd.read_parquet(out_dir(cfg, "data") / "game_units.parquet"); b = u[u.unit_id.isin(a.id)].merge(pd.read_csv(raw(cfg, "player_play.csv"), usecols=[*KEYS, "down", "route_ran", "target", "expected_points_added", "blitzing"], low_memory=False), on=KEYS).set_index("unit_id").loc[a.id]; bad = (a.player.to_numpy() != b.nfl_id.to_numpy()).sum() + (a.down.to_numpy() != b.down.to_numpy()).sum() + (~np.isclose(a.outcome_expected_points_added.astype(float), b.expected_points_added, equal_nan=True)).sum() + (a.route_ran.fillna("").to_numpy() != b.route_ran_y.fillna("").to_numpy()).sum() + (a.outcome_target.astype(str).to_numpy() != b.target.astype(str).to_numpy()).sum(); say("context against the csv", bad, 5 * len(a))
    # scaling: every block counts the same
    J = json.loads((wd / "scaling.json").read_text()); say("scaling: a block's weights add up to 1", sum(abs(sum(c["weight"] ** 2 for c in J[r][l].values()) - 1) > 1e-6 for r in ("fill_a", "fill_b") for l in T.LAYERS), 8)
    # random frames from raw x and y
    r = Z.iloc[np.sort(np.random.default_rng(SEED).choice(len(Z), min(FRAMES, len(Z)), replace=False))]; R = raw_tracks(cfg, r); W, miss = [], 0; line = P[P.layer == "path"].set_index([*K, "first_frame"]).path_line; own = lambda left, pos: 270. if left != (pos in T.R.__dict__.get("DEFENSE", ("DB", "DL", "EDGE", "LB"))) else 90.
    for _, c in r.iterrows():
        if (c.data, c.id) not in R: miss += 1; continue
        x, y, z, left = R[c.data, c.id]; fr = int(c.frame); first = {l: fr - int(c[f"{l}_frames_in"]) + 1 for l in ("speed", "path")} | {"angle": -1 if c.held or not np.isfinite(c.angle_turned_so_far) else fr - int(c.angle_frames_in) + 1, "layer4": fr - int(c.layer4_place) + 1 if c.layer4_has_piece else -1}
        try: o = again(x, y, z, fr, c.to_dict() | {"path_line": line.get((c.data, c.id, first["path"]), 0.)}, first, None if c.data == "combine" else own(left, c.position))
        except ValueError: miss += 1; continue
        W += [(c.data, c.id, fr, k, v, abs(c[k.strip("|")]) if k[0] == "|" else c[k]) for k, v in o.items()]
    W = pd.DataFrame(W, columns=[*K, "frame", "number", "again", "saved"]); tol = W.number.map(lambda k: .05 if "path_shape" in k else .05 if "yards" in k else .05 if any(s in k for s in ("direction", "turn", "angle")) else .01); W["off"] = (W.again - W.saved).abs(); turn = W.number.isin(["past_net_turn", "angle_turned_so_far"]); half = turn & (W.off > tol) & np.minimum(np.abs((W.again - W.saved + 180) % 360 - 180), np.abs((W.again + W.saved + 180) % 360 - 180)).le(tol); W["wrong"] = ~(W.off <= tol) & ~half & ~(W.again.isna() & W.saved.isna()); W.to_csv(wd / "checks_frames.csv", index=False); say("random frames from raw x and y, separate code", W.wrong.sum(), len(W), f"{W.groupby([*K, 'frame']).ngroups} frames, {miss} not possible, {int(half.sum())} differ by a full circle (an exact half turn, either side is right)")
    if W.wrong.any(): print(W[W.wrong].sort_values("off", ascending=False).head(25).to_string())
    # the past-only numbers against the layers' own functions on the cut play
    u, d = T.allowed(cfg); s = Z[K].drop_duplicates().sample(REFERENCE, random_state=2); tr = T.tracking(cfg, u[u.unit_id.isin(s[s.data == "games"].id)], d[d.rep_id.isin(s[s.data == "combine"].id)])
    with Pool(9) as pool: out = pool.map(w_reference, tr, chunksize=2)
    bad = sum((~np.isclose(a, b, atol=1e-5, equal_nan=True)).sum() for *_, a, b in out); at = {i: v for i, v in Z[Z.id.isin(s.id)].groupby(K)}; bad2 = sum((~np.isclose(at[i, j][list(T.PAST)].to_numpy(float), a, atol=1e-2, equal_nan=True)).sum() for i, j, a, _ in out); say("past-only: saved numbers against the layers' functions on the play cut at that frame", bad + bad2, sum(a.size for *_, a, _ in out), f"{len(tr)} plays")
    O = pd.DataFrame(O); O.to_csv(wd / "checks.csv", index=False); print("ALL OK" if not O.wrong.any() else f"{(O.wrong > 0).sum()} CHECKS FAILED")


if __name__ == "__main__":
    main()
