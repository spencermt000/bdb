"""Loading trajectories for phase 1. Test players are filtered out here unless `allow_test=True` (milestone 8 only).

A trajectory dict: {kind: 'drill'|'game', id, nfl_id, pos_group, split, x, y, s, dir, label fields...}.
Games: frames from the snap (k >= 0) to the end of tracking (§3: snap to end of play, no pre-snap motion).
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .common import load_config, out_dir, unit_bounds
from .splits import load_splits


def _split_filter(df, cfg, allow_test, folds):
    sp = load_splits(cfg)[["nfl_id", "split"]]
    df = df.merge(sp, on="nfl_id", how="left")
    assert df.split.notna().all()
    if not allow_test:
        df = df[df.split != "test"]
    if folds is not None:
        df = df[df.split.isin([f"fold{f}" for f in folds])]
    return df


def drill_reps(cfg=None, drills=None, folds=None, allow_test=False):
    cfg = cfg or load_config(); d = out_dir(cfg, "data")
    reps = pd.read_parquet(d / "drill_reps.parquet")
    if drills is not None:
        reps = reps[reps.drill_name.isin(drills) | reps.drill_type.isin(drills)]
    return _split_filter(reps, cfg, allow_test, folds).reset_index(drop=True)


def drill_trajectories(reps, cfg=None):
    cfg = cfg or load_config(); d = out_dir(cfg, "data")
    fr = pd.read_parquet(d / "drill_frames.parquet", filters=[("rep_id", "in", reps.rep_id.tolist())])
    fr = fr.sort_values(["rep_id", "i"])
    a, b = unit_bounds(fr.rep_id.to_numpy())
    meta = reps.set_index("rep_id")
    out = []
    for i0, i1 in zip(a, b):
        g = fr.iloc[i0:i1]; rid = int(g.rep_id.iloc[0]); m = meta.loc[rid]
        out.append({"kind": "drill", "id": rid, "nfl_id": int(m.nfl_id), "pos_group": m.pos_group, "split": m.split,
                    "drill_type": m.drill_type, "drill_name": m.drill_name,
                    "x": g.x.to_numpy(float), "y": g.y.to_numpy(float), "s": g.s.to_numpy(float),
                    "dir": g.dir.to_numpy(float)})
    return out


def game_units(cfg=None, folds=None, allow_test=False):
    cfg = cfg or load_config()
    u = pd.read_parquet(out_dir(cfg, "data") / "game_units.parquet")
    return _split_filter(u, cfg, allow_test, folds).reset_index(drop=True)


def game_sample(cfg=None, per_group=20, plays=30, seed=0, folds=None):
    """Spec §5.3: up to `per_group` development players per group (all if fewer), `plays` units each (all if fewer)."""
    cfg = cfg or load_config(); rng = np.random.default_rng(seed)
    u = game_units(cfg, folds=folds)
    keep = []
    for g, ug in u.groupby("pos_group"):
        ids = np.sort(ug.nfl_id.unique())
        ids = ids[rng.permutation(len(ids))[:per_group]]
        for pid in ids:
            up = ug[ug.nfl_id == pid].unit_id.to_numpy()
            keep += list(np.sort(up)[rng.permutation(len(up))[:plays]])
    return u[u.unit_id.isin(keep)].reset_index(drop=True)


def game_trajectories(units, cfg=None, pre_snap=False, clip_end=True):
    """clip_end: end each clip at its play-ending event (p1/game_end.py; user decision 2026-12-21). Frames after a
    catch are kept; clips without such an event are kept whole."""
    cfg = cfg or load_config()
    fr = pq.read_table(out_dir(cfg, "data") / "game_frames.parquet",
                       filters=[("unit_id", "in", units.unit_id.astype(int).tolist())]).to_pandas()
    if not pre_snap:
        fr = fr[fr.k >= 0]
    if clip_end:
        end = pd.read_parquet(out_dir(cfg, "data") / "game_end.parquet").set_index("unit_id").end_k
        ek = end.reindex(fr.unit_id.to_numpy()).to_numpy()
        fr = fr[~(np.isfinite(ek) & (fr.k.to_numpy() > ek))]
    fr = fr.sort_values(["unit_id", "k"])
    a, b = unit_bounds(fr.unit_id.to_numpy())
    meta = units.set_index("unit_id")
    out = []
    for i0, i1 in zip(a, b):
        g = fr.iloc[i0:i1]; uid = int(g.unit_id.iloc[0]); m = meta.loc[uid]
        pk = g.pass_k.iloc[0]
        out.append({"kind": "game", "id": uid, "nfl_id": int(m.nfl_id), "pos_group": m.pos_group, "split": m.split,
                    "route_ran": m.route_ran, "x": g.x.to_numpy(float), "y": g.y.to_numpy(float),
                    "s": g.s.to_numpy(float), "dir": g.dir.to_numpy(float), "o": g.o.to_numpy(float),
                    "pass_i": int(pk) if np.isfinite(pk) else None,
                    "k": g.k.to_numpy(int)})                         # frame number, 0 = snap
    return out
