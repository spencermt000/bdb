"""Milestone 1a: game units (player-plays) for all seven groups, and combine drill reps.

    .venv/bin/python -m p1.units [--force]

Game units: a port of V3's build (codebase_v2/purpose_built/v3_units.py, read 2026-12-21), unchanged rules:
seasons / REG+POST, a snap is required, >= 15 post-snap and >= 9 pre-snap frames, frames kept from snap - 10 to the
end of tracking, units with NaN or a time gap dropped, D39 glitch filter (s > 12, |I2| > 20, x/y step > 1.5,
|dis - step| > 0.5, from k = -9). Population: WR / DB per-player rule (route_ran / coverage_assignment_at_snap set),
every other group (TE, OL, DL, EDGE, LB) on charted plays. Only change: LB (ILB, MLB) is added as a seventh group, and
no v1 split file is joined (phase 1 draws its own split).
Regression: the six V3 groups must reproduce V3's out/v3/data units and frame values exactly.

Drill reps: combine_tracking PLAYER rows, one rep per (event_id, nfl_id, attempt), sorted by time. Dropped: NaN x / y,
time gaps, fewer than combine.min_frames frames, and the V3 glitch rules s / a / step (a = vendor s difference / dt).
The dis_step rule is skipped because combine dis is not on the x / y scale.

Writes out/data/: game_units.parquet, game_frames.parquet, drill_reps.parquet, drill_frames.parquet,
regression_v3.json, units_report.json.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import group_map, lag, load_config, out_dir, positions, raw

KEYS = ["game_id", "play_id", "nfl_id"]
RAW_COLS = ["x", "y", "s", "dis", "o", "dir"]
CAT_COLS = ["lined_up_position", "route_ran", "coverage_assignment_at_snap", "team_coverage_type"]
DRILL_KEYS = ["event_id", "nfl_id", "attempt"]


# ---------------------------------------------------------------- game population (V3 port)
def charted_plays(pp):
    ok = pp.route_ran.notna() | pp.coverage_assignment_at_snap.notna()
    return pp.loc[ok, ["game_id", "play_id"]].drop_duplicates()


def select_population(pp, per_player_rule):
    ch = charted_plays(pp).assign(_charted=True)
    pp = pp.merge(ch, on=["game_id", "play_id"], how="left")
    keep = pd.Series(False, index=pp.index)
    for g, col in per_player_rule.items():
        keep |= (pp.pos_group == g) & pp[col].notna()
    other = pp.pos_group.notna() & ~pp.pos_group.isin(list(per_player_rule))
    keep |= other & pp._charted.fillna(False).astype(bool)
    pop = pp[keep].drop(columns="_charted").copy()
    pop.loc[pop.pos_group == "DB", "route_ran"] = "NONE"
    pop.loc[pop.pos_group == "WR", "coverage_assignment_at_snap"] = "NONE"
    for c in CAT_COLS:
        pop[c] = pop[c].fillna("NONE")
    return pop


def population(cfg):
    u = cfg["units"]
    pl = pd.read_csv(raw(cfg, "players.csv"), usecols=["nfl_id", "nfl_position"])
    pl["pos_group"] = pl.nfl_position.map(group_map(cfg))
    pl = pl[pl.pos_group.notna()]
    games = pd.read_csv(raw(cfg, "games.csv"), usecols=["game_id", "season", "season_type"])
    pp = pd.read_csv(raw(cfg, "player_play.csv"), usecols=KEYS + CAT_COLS)
    pp = pp.merge(pl, on="nfl_id", how="left").merge(games, on="game_id", how="left")
    pp = pp[pp.season_type.isin(u["season_types"]) & pp.season.isin(u["seasons"])]
    return select_population(pp, u["per_player_rule"]).reset_index(drop=True)


# ---------------------------------------------------------------- unit rules (V3 port)
def load_season(cfg, yr, keys):
    tr = pd.read_csv(raw(cfg, f"game_tracking_{yr}.csv"), usecols=KEYS + ["time"] + RAW_COLS + ["event"])
    tr = tr.merge(keys, on=KEYS, how="inner")
    tr["time"] = pd.to_datetime(tr["time"])
    return tr.sort_values(KEYS + ["time"]).reset_index(drop=True)


def filter_season(cfg, tr, rep):
    d = cfg["units"]
    g = tr.groupby(KEYS, sort=False)
    tr["u"] = g.ngroup().to_numpy()
    tr["fi"] = g.cumcount().to_numpy()
    n = g.size().to_numpy()
    snap = tr[tr.event == "ball_snap"].groupby("u")["fi"].min()
    pas = tr[tr.event == "pass_forward"].groupby("u")["fi"].min()
    U = tr.loc[tr.fi == 0, ["u"] + KEYS + ["pos_group"]].set_index("u").sort_index()
    U["n"] = n
    U["snap_fi"] = snap.reindex(U.index)
    U["pass_fi"] = pas.reindex(U.index)

    def drop(mask, name):
        for pg, c in U[mask].groupby("pos_group").size().items():
            rep[pg][name] = rep[pg].get(name, 0) + int(c)
        return U[~mask]

    for pg, c in U.groupby("pos_group").size().items():
        rep[pg]["tracked"] = rep[pg].get("tracked", 0) + int(c)
    U = drop(U.snap_fi.isna(), "no_snap")
    U = drop((U.n - U.snap_fi) < d["post_snap_min"], "post_lt15")
    U = drop(U.snap_fi < d["pre_snap_min"], "pre_lt9")
    lo = (U.snap_fi - d["pre_snap_keep"]).clip(lower=0)
    lo_row = lo.reindex(tr.u).to_numpy()
    keep = np.isfinite(lo_row) & (tr.fi.to_numpy() >= lo_row)
    t = tr[keep].copy()
    nan = t[RAW_COLS].isna().any(axis=1)
    dt_s = t.groupby("u")["time"].diff().dt.total_seconds()
    gap = dt_s.notna() & ((dt_s - d["dt"]).abs() > 0.011)
    bad_nan = nan.groupby(t.u).any().reindex(U.index, fill_value=False)
    bad_gap = gap.groupby(t.u).any().reindex(U.index, fill_value=False)
    U = drop(bad_nan.to_numpy(), "nan_in_window")
    U = drop(bad_gap.reindex(U.index).to_numpy(), "gap_in_window")
    t = t[t.u.isin(U.index)]
    t["k"] = t.fi - U.snap_fi.reindex(t.u).to_numpy()
    t["pass_k"] = (U.pass_fi - U.snap_fi).reindex(t.u).to_numpy()
    return t, U


def signed_accel(unit, s, dt):
    s = np.asarray(s, np.float64)
    pos, _ = positions(unit)
    a = (s - lag(s, pos, 1)) / dt
    a[pos < 1] = 0.0
    return a


def glitch_flags(unit, k, x, y, s, dis, a, n_units, p, rules=("s", "a", "step", "dis_step")):
    """V3 / v1 glitch_flags (D39); `rules` picks which rules apply (drills skip dis_step)."""
    unit = np.asarray(unit); k = np.asarray(k)
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    step = np.hypot(np.diff(x, prepend=np.nan), np.diff(y, prepend=np.nan))
    step[np.r_[True, unit[1:] != unit[:-1]]] = np.nan
    win = k >= p["from_k"]
    allr = {"s": lambda: np.asarray(s, np.float64) > p["s_max"],
            "a": lambda: np.abs(np.asarray(a, np.float64)) > p["a_max"],
            "step": lambda: np.nan_to_num(step) > p["step_max"],
            "dis_step": lambda: np.nan_to_num(np.abs(np.asarray(dis, np.float64) - step)) > p["dis_step_max"]}
    out = {r: np.bincount(unit[allr[r]() & win], minlength=n_units) > 0 for r in rules}
    out["any"] = np.any([out[r] for r in rules], 0)
    return out


def build_games(cfg):
    d = cfg["units"]; t0 = time.time()
    pop = population(cfg)
    rep = {g: {"population": int((pop.pos_group == g).sum())} for g in cfg["groups"]}
    frames, units = [], []
    for yr in d["seasons"]:
        keys = pop.loc[pop.season == yr, KEYS + ["pos_group"]]
        tr = load_season(cfg, yr, keys)
        t, U = filter_season(cfg, tr, rep)
        frames.append(t[KEYS + ["k", "pass_k"] + RAW_COLS])
        units.append(U.reset_index(drop=True)[KEYS + ["snap_fi", "pass_fi", "n"]])
        print(f"{yr}: {len(U)} units, {len(t)} frames, {time.time() - t0:.0f}s", file=sys.stderr)
        del tr, t
    units = pd.concat(units, ignore_index=True).merge(pop, on=KEYS, how="left")
    units = units.sort_values(["season", "game_id", "play_id", "nfl_id"]).reset_index(drop=True)
    units["unit_id"] = np.arange(len(units), dtype=np.int32)
    fr = pd.concat(frames, ignore_index=True).merge(units[KEYS + ["unit_id"]], on=KEYS)
    fr = fr.sort_values(["unit_id", "k"]).reset_index(drop=True)

    unit = fr.unit_id.to_numpy(); k = fr.k.to_numpy()
    out = pd.DataFrame({"unit_id": unit, "k": k.astype(np.int16)})
    for c in RAW_COLS:
        out[c] = fr[c].to_numpy(np.float32)
    out["I2"] = signed_accel(unit, fr.s.to_numpy(), d["dt"]).astype(np.float32)
    out["pass_k"] = fr.pass_k.to_numpy(np.float32)
    del fr

    gl = glitch_flags(out.unit_id, out.k, out.x, out.y, out.s, out.dis, out.I2, len(units), d["glitch"])
    bad = gl["any"]
    rep["glitch"] = {"by_rule": {r: int(v.sum()) for r, v in gl.items() if r != "any"},
                     "by_group": units.pos_group[bad].value_counts().to_dict()}
    new_id = np.cumsum(~bad) - 1
    out = out[~bad[out.unit_id.to_numpy()]].copy()
    out["unit_id"] = new_id[out.unit_id.to_numpy()].astype(np.int32)
    units = units[~bad].reset_index(drop=True)
    units["unit_id"] = np.arange(len(units), dtype=np.int32)
    for g in cfg["groups"]:
        rep[g]["kept"] = int((units.pos_group == g).sum())
    print(f"games done {time.time() - t0:.0f}s: {len(units)} units, {len(out)} frames", file=sys.stderr)
    return units, out.reset_index(drop=True), rep


# ---------------------------------------------------------------- drills
def build_drills(cfg):
    c = cfg["combine"]; d = cfg["units"]
    ct = pd.read_csv(raw(cfg, "combine_tracking.csv"))
    ct = ct[ct.entity_type == "PLAYER"].drop(columns="entity_type")
    ct["time"] = pd.to_datetime(ct["time"])
    ct = ct.sort_values(DRILL_KEYS + ["time"]).reset_index(drop=True)
    g = ct.groupby(DRILL_KEYS, sort=False)
    ct["rep_id"] = g.ngroup().to_numpy()
    reps = ct.drop_duplicates("rep_id")[["rep_id"] + DRILL_KEYS + ["draft_year", "drill_type", "drill_name"]]
    reps = reps.set_index("rep_id").sort_index()
    reps["n"] = g.size().to_numpy()
    rep = {"reps_raw": int(len(reps))}

    bad_nan = ct[["x", "y", "s", "dir"]].isna().any(axis=1).groupby(ct.rep_id).any()
    dts = ct.groupby("rep_id")["time"].diff().dt.total_seconds()
    bad_gap = (dts.notna() & ((dts - d["dt"]).abs() > 0.011)).groupby(ct.rep_id).any()
    short = reps.n < c["min_frames"]
    unit = ct.rep_id.to_numpy()
    a = signed_accel(unit, ct.s.to_numpy(), d["dt"])
    gl = glitch_flags(unit, np.zeros(len(ct)), ct.x, ct.y, ct.s, ct.dis, a, len(reps),
                      dict(d["glitch"], from_k=0), rules=tuple(c["glitch_rules"]))
    drop = {"nan": bad_nan.to_numpy(), "gap": bad_gap.to_numpy(), "short": short.to_numpy(), "glitch": gl["any"]}
    rep["dropped"] = {k: int(v.sum()) for k, v in drop.items()}
    rep["glitch_by_rule"] = {r: int(v.sum()) for r, v in gl.items() if r != "any"}
    rep["glitch_by_drill"] = reps.drill_name[gl["any"]].value_counts().to_dict()
    bad = np.any(list(drop.values()), 0)
    reps = reps[~bad].reset_index()
    new = pd.Series(np.arange(len(reps), dtype=np.int32), index=reps.rep_id)
    fr = ct[ct.rep_id.isin(reps.rep_id)].copy()
    fr["rep_id"] = new.reindex(fr.rep_id).to_numpy()
    reps["rep_id"] = np.arange(len(reps), dtype=np.int32)
    fr["i"] = fr.groupby("rep_id").cumcount().astype(np.int16)
    fr = fr[["rep_id", "i", "x", "y", "s", "dir"]].astype({k: np.float32 for k in ["x", "y", "s", "dir"]})

    pl = pd.read_csv(raw(cfg, "players.csv"), usecols=["nfl_id", "nfl_position"])
    pl["pos_group"] = pl.nfl_position.map(group_map(cfg))
    reps = reps.merge(pl, on="nfl_id", how="left")
    rep["reps_excluded_position"] = reps[reps.pos_group.isna()].nfl_position.value_counts(dropna=False).to_dict()
    keep_ids = reps.rep_id[reps.pos_group.notna()]
    reps = reps[reps.pos_group.notna()].reset_index(drop=True)
    fr = fr[fr.rep_id.isin(keep_ids)]
    new = pd.Series(np.arange(len(reps), dtype=np.int32), index=reps.rep_id)
    reps["rep_id"] = new.to_numpy(); fr = fr.assign(rep_id=new.reindex(fr.rep_id).to_numpy())
    rep["reps_kept"] = int(len(reps))
    return reps, fr.sort_values(["rep_id", "i"]).reset_index(drop=True), rep


# ---------------------------------------------------------------- regression vs V3
def regress_v3(cfg, units, frames):
    v3 = cfg["paths"]["v3_data"]
    u3 = pd.read_parquet(v3 / "units.parquet", columns=KEYS + ["unit_id", "snap_fi", "n", "pos_group"])
    u = units[units.pos_group != "LB"]
    res = {"units_v3": len(u3), "units_p1_six_groups": len(u)}
    m = u.merge(u3, on=KEYS, how="outer", suffixes=("", "_3"), indicator=True)
    res["only_p1"] = int((m._merge == "left_only").sum()); res["only_v3"] = int((m._merge == "right_only").sum())
    b = m[m._merge == "both"]
    for c in ["snap_fi", "n", "pos_group"]:
        res[f"mismatch_{c}"] = int((b[c] != b[f"{c}_3"]).sum())
    idmap = pd.Series(b.unit_id.to_numpy(), index=b.unit_id_3.to_numpy())
    cols = ["unit_id", "k"] + RAW_COLS + ["I2"]
    f3 = pq.read_table(v3 / "frames.parquet", columns=cols).to_pandas()
    f3 = f3[f3.unit_id.isin(idmap.index)]
    f3["unit_id"] = idmap.reindex(f3.unit_id).to_numpy()
    f3 = f3.sort_values(["unit_id", "k"]).reset_index(drop=True)
    f1 = frames[frames.unit_id.isin(idmap.to_numpy())].sort_values(["unit_id", "k"]).reset_index(drop=True)
    res["frames_v3"], res["frames_p1"] = len(f3), len(f1)
    if len(f1) == len(f3):
        for c in cols:
            a, bb = f1[c].to_numpy(), f3[c].to_numpy()
            res[f"frame_mismatch_{c}"] = int((~((a == bb) | (pd.isna(a) & pd.isna(bb)))).sum())
    else:
        res["frame_mismatch_rows"] = abs(len(f1) - len(f3))
    res["pass"] = all(v == 0 for k, v in res.items() if "mismatch" in k or k.startswith("only_"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); od = out_dir(cfg, "data")
    if a.force or not (od / "game_units.parquet").exists():
        units, frames, rep_g = build_games(cfg)
        units.to_parquet(od / "game_units.parquet", index=False)
        frames.to_parquet(od / "game_frames.parquet", index=False)
    else:
        units = pd.read_parquet(od / "game_units.parquet"); frames = pd.read_parquet(od / "game_frames.parquet")
        rep_g = json.loads((od / "units_report.json").read_text())["games"]
    reps, dfr, rep_d = build_drills(cfg)
    reps.to_parquet(od / "drill_reps.parquet", index=False)
    dfr.to_parquet(od / "drill_frames.parquet", index=False)
    res = regress_v3(cfg, units, frames)
    (od / "regression_v3.json").write_text(json.dumps(res, indent=1))
    (od / "units_report.json").write_text(json.dumps({"games": rep_g, "drills": rep_d}, indent=1, default=int))
    print(json.dumps({"regression_pass": res["pass"], "drills": rep_d,
                      "units_by_group": units.pos_group.value_counts().to_dict()}, indent=1, default=int))
    if not res["pass"]:
        print(json.dumps(res, indent=1)); sys.exit(3)


if __name__ == "__main__":
    main()
