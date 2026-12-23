"""Config, paths and per-unit array helpers shared by every phase 1 module."""
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    cfg = yaml.safe_load(Path(path or ROOT / "config.yaml").read_text())
    p = cfg["paths"]
    for k, v in p.items():
        q = Path(v)
        p[k] = q if q.is_absolute() else ROOT / q
    return cfg


def out_dir(cfg, *parts):
    d = Path(cfg["paths"]["out"]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def raw(cfg, name):
    return Path(cfg["paths"]["raw"]) / name


def group_map(cfg):
    """nfl_position -> group; each position in at most one group."""
    m = {}
    for g, poss in cfg["groups"].items():
        for p in poss:
            assert p not in m, f"{p} in two groups"
            m[p] = g
    return m


def positions(unit):
    """(pos, pos_end): index of each row within its unit, counted from the start and from the end.
    Rows must be sorted by unit. Ported from codebase_v2/shared/frame_ops.py."""
    unit = np.asarray(unit)
    start = np.r_[True, unit[1:] != unit[:-1]]
    idx = np.arange(len(unit))
    first = np.maximum.accumulate(np.where(start, idx, 0))
    end = np.r_[unit[1:] != unit[:-1], True]
    last = np.minimum.accumulate(np.where(end, idx, len(unit))[::-1])[::-1]
    return idx - first, last - idx


def lag(v, pos, n=1, fill=0.0):
    v = np.asarray(v, dtype=np.float64)
    out = np.full(len(v), fill, dtype=np.float64)
    ok = pos >= n
    out[ok] = v[np.flatnonzero(ok) - n]
    return out


def unit_bounds(unit):
    """Start and stop row index of each unit (rows sorted by unit)."""
    unit = np.asarray(unit)
    cut = np.flatnonzero(np.r_[True, unit[1:] != unit[:-1], True])
    return cut[:-1], cut[1:]
