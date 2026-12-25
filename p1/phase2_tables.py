"""Phase 2, the two tables (PHASE2.md section 2, LOG.md 2026-12-23): every piece of the four layers with its context, and every frame with all four layers side by side. The settled layers are only read.

    .venv/bin/python -m p1.phase2_tables sample     every 40th play, times only -> out/reports/phase2/work_sample/
    .venv/bin/python -m p1.phase2_tables            -> out/reports/phase2/pieces.parquet, frames.parquet, fill_a.npz, scaling.json

Frame = frames since the snap (combine: since the rep's first frame), 10 per second. A border belongs to the piece that starts there."""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import fixed4dir as D, framemap as F, pathcut as C, pathcut_step3 as S3, speedshared as H, together as G
from .angle import STILL
from .angle_cut import curves
from .common import load_config, out_dir, raw
from .phase2_past import fast
from .speed import speed_accel
from .together_run import allowed, check, tracking
from .units import KEYS

LAYERS = ("path", "speed", "angle", "layer4")
N_PT, M, SHORT_YD = 20, 4, 1.
TOO_SHORT = {"path": 16, "speed": 31, "angle": 3}
ARRIVE = ("pass_arrived", "pass_outcome_caught", "pass_outcome_incomplete", "pass_outcome_interception", "pass_outcome_touchdown", "dropped_pass")
PAST = ("past_speed", "past_max_speed", "past_speed_pct", "past_acceleration", "past_yards", "past_net_turn", "past_direction")
ASKED = ["lined_up_position", "route_ran", "coverage_assignment_at_snap", "in_motion_at_ball_snap", "blitzing", "pass_rushers_encountered"]
PLAY = ["down", "yards_to_go", "offense_formation", "receiver_alignment", "team_coverage_man_zone", "team_coverage_type", "cushion", "pass_length", "dropback_duration"]
OUTCOME = ["target", "separation_at_pass_forward", "yards_after_catch", "expected_points_added", "pressure_allowed", "time_to_pressure_allowed", "peak_pressure_probability_allowed", "player_get_off", "time_to_pressure", "sack", "tackle", "tackle_for_loss"]
FEATURES = ["net_turn", "bulge", "sideways_acceleration", "speed_range", "speed_variation", "net_speed_change"]


# ---------------------------------------------------------------- one play, only frames up to now
def past(k, x, y, left=None, defense=None):
    """The reference (phase2_past.fast gives the same, sooner). Frames x PAST. Every row comes from the play cut at that frame: nothing later is ever passed on."""
    k, x, y = np.asarray(k), np.asarray(x, float), np.asarray(y, float); z = int((k < 0).sum()); out = np.full((len(k) - z, len(PAST)), np.nan); zero = None if left is None else D.own_way(left, defense)
    for f in range(len(out)):
        q = slice(0, z + f + 1); kq, xq, yq = k[q], x[q], y[q]
        if len(kq) < 2: continue
        s, a = speed_accel(xq, yq); top = s[z:].max(); c = curves(kq, xq, yq); h = int(c["held"].sum()); t, d = c["turned"], c["direction"][-1]
        yd = C.frame_yards({"k": kq, "x": xq, "y": yq}, G.ST)[1][-1]
        out[f] = s[-1], top, 100 * s[-1] / top if top > STILL else 0., a[-1], yd, abs(t[-1] - t[h]) if h < len(t) and np.isfinite(t).all() else 0., np.nan if zero is None else abs((d - zero + 180) % 360 - 180)
    return out


# ---------------------------------------------------------------- one play, whole pieces
def stretch_so_far(v, first, n=N_PT):
    """v at n even moments from the first frame of its piece to every frame."""
    at = np.arange(len(v)); u = first[:, None] + (at - first)[:, None] * np.linspace(0, 1, n); a = np.minimum(np.floor(u + 1e-9).astype(int), np.maximum(at[:, None] - 1, first[:, None])); b = np.minimum(a + 1, at[:, None]); w = u - a; return v[a] * (1 - w) + v[b] * w


def path_so_far(L, flip):
    """His path piece from its start to every frame: 40 numbers (x then y) on the types' scale, yards so far, yards of the whole piece."""
    n = len(L["yards"]); e, h = L["e"], L["h"]
    if len(e) < 2: return np.zeros((n, 2 * N_PT)), np.zeros(n), np.zeros(n)
    i = np.searchsorted(L["frame"][:-1], np.arange(n), "right") - 1; so = np.clip(L["yards"] - e[i] * h, 0, np.diff(e)[i] * h); m = np.clip(np.rint(L["yards"] / h).astype(int), e[i], e[i + 1]); X = np.zeros((n, 2 * N_PT)); ok = so >= SHORT_YD - 1e-9
    if ok.any():
        X[ok] = S3.shapes(L["P"], np.array([0, len(L["P"])]), np.zeros(ok.sum(), int), e[i][ok], m[ok], N_PT, G.ST.closed_yd)[0] / ((m - e[i])[ok] * h)[:, None]; X[ok & flip[i], N_PT:] *= -1
    return X, so, np.diff(e)[i] * h


def w_play(a):
    """One play -> its frame columns (dict of arrays), its path, speed and angle pieces, seconds for the past-only columns and for the rest."""
    t = a; t0 = time.perf_counter(); k, x, y = t["k"], t["x"], t["y"]; T, P, S, O, q = F.values(k, x, y, t["left"], t["defense"]); n = len(T); L, A, s, e = q["L"], q["A"], q["speed"], q["e"]; key = {"data": t["data"], "id": t["id"]}; game = t["data"] == "games"
    flip = G.path_types(L)[1]; X, so, tot = path_so_far(L, flip); c = curves(np.asarray(k), np.asarray(x, float), np.asarray(y, float)); size = np.rint(np.exp(S)); inn = np.rint(P * size); fr = {"frame": np.arange(n, dtype=np.int16)}
    for j, l in enumerate(G.LAYERS):
        fr |= {f"{l}_type": T[:, j], f"{l}_frames_in": inn[:, j], f"{l}_frames_total": size[:, j], f"{l}_position": P[:, j], f"{l}_cut_off": O[:, j], f"{l}_too_short": O[:, j] & (size[:, j] < TOO_SHORT[l])}
    held = T[:, 2] == F.HELD; fr["held"] = held; fr["angle_type"] = np.where(held, 0, T[:, 2]).astype(np.int16); fr |= {"path_yards_in": so, "path_yards_total": tot, "path_shape_too_short": so < SHORT_YD - 1e-9} | {f"path_shape_{c_}{i + 1}": X[:, j * N_PT + i] for j, c_ in enumerate("xy") for i in range(N_PT)}
    top = s.max(); first = e[np.searchsorted(e[:-1], np.arange(n), "right") - 1]; Z = 100 * stretch_so_far(s, first) / top; fr |= {"speed_pct_of_play_max": 100 * s / top, "acceleration": q["acc"], "speed_yds": s} | {f"speed_so_far_{i + 1}": Z[:, i] for i in range(N_PT)}
    am, sl = np.full(n, np.nan), np.full(n, np.nan)
    if len(A): j = np.searchsorted(A.first_frame, np.arange(n), "right") - 1; ok = j >= 0; f0 = A.first_frame.to_numpy()[np.maximum(j, 0)]; am = np.where(ok, np.abs(c["turned"] - c["turned"][f0]), np.nan); sl = np.where(ok, am / np.maximum(np.arange(n) - f0, 1) * 10, np.nan)
    zero = D.own_way(t["left"], t["defense"]) if game else D.first_way(k, x, y); d = np.abs((c["direction"] - zero + 180) % 360 - 180); no = np.full(n, np.nan); fr |= {"angle_turned_so_far": am, "angle_slope_so_far": sl, "games_direction_from_his_own_way": d if game else no, "combine_direction_from_his_first_direction": no if game else d}
    E, PP = L["e"], L["P"]; m = len(E) - 1; ln = lambda i, j: np.hypot(*(PP[j] - PP[i]).T) if m > 0 else np.zeros(0); nx = np.full(max(m, 0), np.nan); bo = nx.copy()
    if m > 1: nx[:-1] = ln(E[1:-1], E[2:]); bo[:-1] = ln(E[:-2], E[2:])
    pc = {"path": pd.DataFrame({"i0": E[:-1], "i1": E[1:], "first_frame": L["frame"][:-1], "last_frame": L["frame"][1:], "type": q["pt"], "mirrored": flip, "path_yards": np.diff(E) * L["h"], "path_line": ln(E[:-1], E[1:]) if m > 0 else nx, "path_next_line": nx, "path_line_over_both": bo}).assign(**key), "speed": pd.DataFrame({"i0": e[:-1], "i1": e[1:], "type": q["st"]}).assign(**key), "angle": A[["first_frame", "last_frame", "type"]].assign(**key)}
    t1 = time.perf_counter(); Q = fast(k, x, y, zero if game else None, lambda *q: past(*q, t["left"], t["defense"])); fr |= {c_: Q[:, i] for i, c_ in enumerate(PAST)}; return {c_: (v.astype(np.float32) if np.asarray(v).dtype.kind == "f" else v) for c_, v in fr.items()}, pc, t1 - t0, time.perf_counter() - t1


# ---------------------------------------------------------------- events
def events(cfg, u):
    """Every event tag after the snap: id, frame, event. The same frame count as units.py and game_end.py."""
    out = []; g = u[KEYS + ["unit_id", "snap_fi"]]
    for yr in cfg["units"]["seasons"]:
        t = pd.read_csv(raw(cfg, f"game_tracking_{yr}.csv"), usecols=KEYS + ["time", "event"]).merge(g, on=KEYS, how="inner"); t["time"] = pd.to_datetime(t["time"]); t = t.sort_values(KEYS + ["time"]); t["frame"] = t.groupby(KEYS, sort=False).cumcount() - t.snap_fi; t = t[t.event.notna() & (t.event != "NA") & (t.frame >= 0)]; out.append(t[["unit_id", "frame", "event"]].rename(columns={"unit_id": "id"}).astype({"frame": int}))
    return pd.concat(out, ignore_index=True)


def arrivals(ev, throw):
    """First arrival event after the throw, per play. throw: Series id -> frame."""
    e = ev[ev.event.isin(ARRIVE)]; e = e[e.frame > e.id.map(throw)]; return e.groupby("id").frame.min()


def phases(frame, throw, arrive):
    """frame, throw and arrival (blank = none) -> phase of each row."""
    f, t, a = (np.asarray(v, float) for v in (frame, throw, arrive)); return np.where(np.isnan(t), "no throw", np.where(f < t, "before throw", np.where(np.isnan(a) | (f < a), "in the air", "after arrival")))


# ---------------------------------------------------------------- the pieces table
def context(cfg, u, r):
    """One row per play and rep: what he was asked to do, the play, how it went, the drill."""
    w = u[["unit_id", *KEYS, "pass_fi", "snap_fi"]].merge(pd.read_csv(raw(cfg, "player_play.csv"), usecols=[*KEYS, *ASKED, *PLAY, *OUTCOME], low_memory=False), on=KEYS, how="left", validate="1:1"); w["throw_frame"] = w.pass_fi - w.snap_fi; g = w.rename(columns={"unit_id": "id", **{c: f"outcome_{c}" for c in OUTCOME}}).drop(columns=["nfl_id", "pass_fi", "snap_fi"]).assign(data="games")
    c = r[["rep_id", "drill_type", "drill_name", "drill", "attempt", "draft_year"]].rename(columns={"rep_id": "id", "drill": "drill_merged"}).assign(data="combine"); o = pd.concat([g, c], ignore_index=True)
    for z in o.columns:
        if o[z].dtype == object: o[z] = o[z].astype("string")
    return o


def stack(cfg, made, info):
    """All four layers' pieces under each other, each with its own numbers. info: data, id, player, position per play."""
    rep = cfg["paths"]["out"] / "reports"; K = ["data", "id"]; out = []
    p = made["path"].copy(); g = pd.read_parquet(rep / "path/step4/segment_types.parquet", filters=[("method", "==", "C yards"), ("level", "==", "few"), ("limit", "==", .04)]).assign(data="games")[[*K, "i0", "i1", "gap", "second_gap", "last_segment"]]; c = pd.read_parquet(rep / "path/step6/combine_segments.parquet").assign(data="combine")[[*K, "i0", "i1", "gap181", "last"]].rename(columns={"gap181": "gap", "last": "last_segment"})
    n = len(p); p = p.merge(pd.concat([g, c]), on=[*K, "i0", "i1"], how="left", validate="1:1"); assert len(p) == n and p.last_segment.notna().all(); out.append(p.drop(columns=["i0", "i1"]).rename(columns={"gap": "path_gap", "second_gap": "path_second_gap", "mirrored": "path_mirrored", "last_segment": "cut_off"}).assign(layer="path"))
    s = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet"); s["data"] = s.side.map({"game": "games", "combine": "combine"}); s["cut_off"] = s.kind != "finished"; s = s.rename(columns={"play_or_rep": "id", "start_frame": "first_frame", "end_frame": "last_frame", "type_plain": "type", **{c: f"speed_{c}" for c in ("his_max", "start_speed", "end_speed", "kind", "position_jump", "left_out_slow_start")}, "speed_gap_pct_plain": "speed_gap_pct", "acceleration_gap_plain": "speed_acceleration_gap", "gap_together_plain": "speed_gap_together", "fits_plain": "speed_fits", "second_type_plain": "speed_second_type", "second_gap_together_plain": "speed_second_gap_together"}); out.append(s[[*K, "first_frame", "last_frame", "type", "cut_off", *[c for c in s if c.startswith("speed_")]]].loc[:, lambda z: ~z.columns.duplicated()].pipe(lambda z: z[[c for c in z if not c.endswith(("_shared", "_121"))]]).assign(layer="speed"))
    a = pd.read_parquet(rep / "angle/v1_final/pieces.parquet"); keep = ["amount_turned", "slope", "length_s", "variance", "games_direction_at_start_from_his_own_way", "games_direction_at_end_from_his_own_way", "is_start_piece", "is_slow_piece"]; out.append(a.rename(columns={"cut_off_by_the_end": "cut_off", **{c: f"angle_{c}" for c in keep}})[[*K, "first_frame", "last_frame", "type", "cut_off", *[f"angle_{c}" for c in keep]]].assign(layer="angle"))
    f = pd.read_parquet(rep / "layers/fixed4_v1_final/pieces.parquet"); keep = [*FEATURES, "average_speed", "games_direction_from_his_own_way", "combine_direction_from_his_first_direction", "gap_to_type", "second_type", "gap_to_second_type", "is_still", "is_slow_piece", "is_rise_and_fall", "is_dip", "tracking_jump", "first_direction_uncertain"]; f["direction"] = f.games_direction_group + f.combine_direction_group; out.append(f[[*K, "first_frame", "last_frame", "type", "direction", *keep]].rename(columns={c: f"layer4_{c}" for c in keep}).assign(layer="layer4", cut_off=False))
    B = info[["data", "id", "player", "position"]]; O = []
    for z in out: z = z.merge(B, on=K, how="inner", validate="m:1").sort_values([*K, "first_frame"], kind="stable"); z["piece"] = z.groupby(K).cumcount() + 1; O.append(z)
    Z = pd.concat(O, ignore_index=True); Z["cut_off"] = Z.cut_off.astype(bool); Z["direction"] = Z.direction.fillna(0).astype(np.int8); Z["is_LB"] = Z.position == "LB"
    for b in [c for c in Z if c.rsplit("_", 1)[0] and Z[c].dtype == object and c not in ("data", "position", "layer", "speed_kind")]: Z[b] = Z[b].astype("boolean")
    head = [*K, "player", "position", "layer", "piece", "first_frame", "last_frame", "type", "direction", "cut_off", "is_LB"]; return Z[head + [c for c in Z if c not in head]]


# ---------------------------------------------------------------- fill A and scaling
def fill_a(cfg):
    """The average of every type; row 1 = type 1."""
    rep = cfg["paths"]["out"] / "reports"; f = pd.read_csv(rep / "layers/fixed4_v1_final/types.csv").sort_values("type"); a = pd.read_csv(rep / "angle/v1_final/types.csv").sort_values("type")
    return {"path": np.load(rep / "path/step4/average_shapes.npz")["C yards|few|4%"], "speed": np.load(rep / "speed/types_shared/average_curves.npz")["plain_rule"], "angle": a[["amount turned, ° middle", "slope, deg/s middle"]].to_numpy(float), "layer4": f[[f"middle_{c}" for c in FEATURES]].to_numpy(float), "layer4_features": np.array(FEATURES)}


FILL_B = {"path": [f"path_shape_{c}{i + 1}" for c in "xy" for i in range(N_PT)], "speed": ["speed_pct_of_play_max", "acceleration", *[f"speed_so_far_{i + 1}" for i in range(N_PT)]], "angle": ["angle_turned_so_far", "angle_slope_so_far", "games_direction_from_his_own_way", "combine_direction_from_his_first_direction"], "layer4": [*[f"layer4_{c}" for c in FEATURES], "layer4_average_speed", "layer4_games_direction", "layer4_combine_direction"]}


def spread(X, w):
    """Weighted average and spread of each column, blanks left out."""
    X = np.asarray(X, float); ok = np.isfinite(X); W = ok * np.asarray(w, float)[:, None]; n = np.maximum(W.sum(0), 1e-300); m = (W * np.where(ok, X, 0)).sum(0) / n; return m, np.sqrt((W * (np.where(ok, X, 0) - m) ** 2).sum(0) / n)


def scaling(Z, A):
    """Per column: average, spread, and the weight that makes the blocks equal (number = (value - average) / spread * weight). Columns that never change get weight 0."""
    b = Z.building.to_numpy(); q = Z[b]; w = H.weights(q.position.to_numpy(str), (q.data == "combine").to_numpy().astype(int)); out = {"building_frames": int(b.sum()), "fill_a": {}, "fill_b": {}, "past_only": {}}
    def block(parts):
        O, live = {}, []
        for names, X in parts:
            m, s = spread(X, w); use = s > 1e-9; live.append(use.any()); O |= {n: [float(a), float(c), bool(k), len(live) - 1, int(use.sum())] for n, a, c, k in zip(names, m, s, use)}
        return {n: {"average": a, "spread": c, "weight": float(np.sqrt(1 / sum(live) / k)) if u else 0.} for n, (a, c, u, _, k) in O.items()}
    for l in LAYERS:
        ps = [([f"{l}_position"], q[[f"{l}_position"]]), ([f"{l}_log_frames"], np.log(q[[f"{l}_frames_total"]].to_numpy(float)))]; ty = q[f"{l}_type"].to_numpy(int); a = np.where((ty > 0)[:, None], A[l][np.maximum(ty, 1) - 1], np.nan); B = q[FILL_B[l]].to_numpy(float)
        out["fill_a"][l] = block([([f"{l}_a{i + 1}" for i in range(a.shape[1])], a), *ps]); out["fill_b"][l] = block([(FILL_B[l], B), *ps])
    out["past_only"] = block([([c], q[[c]]) for c in PAST]); return out


# ---------------------------------------------------------------- everything
def frames_table(tr, out, f4):
    """All plays' frames under each other, with layer 4 and the marks."""
    n = np.array([len(o[0]["frame"]) for o in out]); Z = {"data": pd.Categorical(np.repeat([t["data"] for t in tr], n)), **{c: np.repeat([t[c] for t in tr], n) for c in ("id", "player")}, "position": pd.Categorical(np.repeat([t["position"] for t in tr], n)), **{c: np.concatenate([o[0][c] for o in out]) for c in out[0][0]}}; Z = pd.DataFrame(Z)
    k4 = f4[["data", "id", "first_frame", "type", "direction_group", *FEATURES, "average_speed", "games_direction_from_his_own_way", "combine_direction_from_his_first_direction", "is_still", "is_slow_piece", "tracking_jump", "first_direction_uncertain"]].rename(columns={"type": "layer4_type", "direction_group": "layer4_direction_group", **{c: f"layer4_{c}" for c in (*FEATURES, "average_speed")}, "games_direction_from_his_own_way": "layer4_games_direction", "combine_direction_from_his_first_direction": "layer4_combine_direction", "is_still": "still", "is_slow_piece": "slow"}); at = {(d, i, a): j for j, (d, i, a) in enumerate(zip(k4.data, k4.id, k4.first_frame))}
    j = np.array([at.get(q, -1) for q in zip(Z.data.astype(str), Z.id, Z.frame.astype(int) // M * M)]); has = j >= 0; Z["layer4_has_piece"] = has
    for c in k4.columns[3:]:
        v = k4[c].to_numpy(); Z[c] = np.where(has, v[j].astype(bool), False) if c in ("still", "slow", "tracking_jump", "first_direction_uncertain") else (np.where(has, v[j], 0).astype(np.int8) if v.dtype.kind == "i" else np.where(has, v[j], np.nan).astype(np.float32))
    Z["layer4_place"] = np.where(has, Z.frame % M + 1, 0).astype(np.int8); Z["layer4_position"] = np.where(has, Z.layer4_place / M, np.nan).astype(np.float32); Z["layer4_frames_total"] = np.where(has, M + 1, np.nan).astype(np.float32); Z["layer4_type"] = np.where(has, Z.layer4_type, -1).astype(np.int8); Z["is_LB"] = (Z.position == "LB").to_numpy(); Z["any_cut_off"] = Z.path_cut_off | Z.speed_cut_off | Z.angle_cut_off; Z["building"] = ~Z.any_cut_off & ~Z.still & ~Z.is_LB & has; return Z


def main():
    small = "sample" in sys.argv; T0 = time.time(); clock = {}; cfg = load_config(); od = out_dir(cfg, "reports", "phase2"); od = out_dir(cfg, "reports", "phase2", "work_sample") if small else od
    def lap(name): clock[name] = time.time() - T0 - sum(clock.values()); print(f"{time.time() - T0:5.0f} s  {name}", flush=True)
    u, r = allowed(cfg); tr = tracking(cfg, u, r); full = sum(int((t["k"] >= 0).sum()) for t in tr); print(f"{len(u):,} plays, {len(r):,} reps, {full:,} frames"); tr = tr[::40] if small else tr; lap("loading the plays")
    if small: ids = {d: [t["id"] for t in tr if t["data"] == d] for d in ("games", "combine")}; u, r = u[u.unit_id.isin(ids["games"])], r[r.rep_id.isin(ids["combine"])]
    with Pool(9) as pool: out = pool.map(w_play, tr, chunksize=20)
    lap("every play"); rest, pst = sum(o[2] for o in out), sum(o[3] for o in out); m = {l: pd.concat([o[1][l] for o in out], ignore_index=True) for l in G.LAYERS}
    Q = check(cfg, m); print(Q.to_string()); assert Q["every cut the same"].all() and not Q["pieces with another type"].any(), "not the saved layers"; info = pd.DataFrame([{c: t[c] for c in ("data", "id", "player", "position", "throw")} for t in tr])
    ev = events(cfg, u); lap("event tags"); arr = arrivals(ev, info[info.data == "games"].set_index("id").throw); info["arrive"] = np.where(info.data == "games", info.id.map(arr), np.nan)
    P = stack(cfg, m, info); I = info.set_index(["data", "id"]); q = pd.MultiIndex.from_frame(P[["data", "id"]]); th, ar = I.throw.reindex(q).to_numpy(), I.arrive.reindex(q).to_numpy(); P["t0"] = P.first_frame / 10; P["before_throw"] = np.where(np.isnan(th), False, P.last_frame <= th); P["phase"] = np.where(P.data == "games", phases((P.first_frame + P.last_frame) / 2, th, ar), "drill"); P["arrival_frame"] = ar; P = P.merge(context(cfg, u, r), on=["data", "id"], how="left", validate="m:1"); P.to_parquet(od / "pieces.parquet", index=False, compression="zstd"); lap("pieces table")
    f4 = pd.read_parquet(cfg["paths"]["out"] / "reports/layers/fixed4_v1_final/pieces.parquet"); f4["direction_group"] = f4.games_direction_group + f4.combine_direction_group; f4 = f4.merge(info[["data", "id"]], on=["data", "id"]); Z = frames_table(tr, out, f4); del out
    I2 = info.assign(d=info.data).set_index(["data", "id"]); n = Z.groupby(["data", "id"], sort=False, observed=True).size().to_numpy(); assert n.sum() == len(Z); th, ar = np.repeat(info.throw.to_numpy(float), n), np.repeat(info.arrive.to_numpy(float), n); Z["phase"] = pd.Categorical(np.where(Z.data == "games", phases(Z.frame, th, ar), "drill")); e = ev.drop_duplicates(["id", "frame"]).set_index(["id", "frame"]).event; k = pd.MultiIndex.from_arrays([Z.id.to_numpy(), Z.frame.to_numpy(int)]); Z["event"] = pd.Categorical(np.where(Z.data == "games", e.reindex(k).fillna("").to_numpy(str), "")); del I2
    A = fill_a(cfg); np.savez(od / "fill_a.npz", **A); (od / "scaling.json").write_text(json.dumps(scaling(Z, A), indent=1)); Z.to_parquet(od / "frames.parquet", index=False, compression="zstd"); lap("frames table")
    clock |= {"past-only columns, processor seconds": pst, "the rest of every play, processor seconds": rest, "frames": len(Z), "frames in the full run": full}; (od / "times.json").write_text(json.dumps(clock, indent=1)); print(json.dumps(clock, indent=1)); print(f"{len(P):,} pieces, {len(Z):,} frames, {Z.building.sum():,} building, {Z.shape[1]} columns")
    if small:
        g = full / len(Z); w = clock["every play"] * g; share = pst / (pst + rest); fixed = clock["loading the plays"] + clock["event tags"]; print(f"FULL RUN: past-only columns about {w * share / 60:.1f} min. Everything else about {(w * (1 - share) + fixed + g * (clock['pieces table'] + clock['frames table'])) / 60:.1f} min.")


if __name__ == "__main__":
    main()
