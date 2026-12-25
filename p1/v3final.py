"""v3.0 types (LOG.md, 2026-12-25): windows of 4 moves (0.4 s), typed for speed and for angle, back to back (fixed) and from every frame (sliding). Four sets, each with its own type numbers.

    from p1.v3final import windows_and_types, distance
    windows_and_types(k, x, y)          one play or rep -> {"speed fixed": one row per window, "speed sliding": ..., "angle fixed": ..., "angle sliding": ...}
    distance("angle fixed", 3, 12)      gap between two types of a set

Type 0 = still (all 5 frames under 0.5 yd/s). Not here, because x and y don't say it: player, position and LB. They are added when saving."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import feat3_setup as S3, feat3_useful as U, fixed4 as F
from .common import load_config, out_dir
from .feat3_setup import COL

LIMIT, SLOW = .75, 2.
LAYERS = {"speed": ("1", "7", "9", "36"), "angle": ("20", "34", "36", "53")}
SETS = {f"{l} {r}": (l, r) for l in LAYERS for r in ("fixed", "sliding")}
FEATURES, BESIDE, SIDE, PREPARED = tuple(dict.fromkeys(LAYERS["speed"] + LAYERS["angle"])), ("58", "59", "60"), "19 side", " (prepared, new)"


def folder(*more): return out_dir(load_config(), "reports", "v3", "final", *more)


@lru_cache
def preparation():
    """Feature number -> how it is prepared (as saved)."""
    return json.loads((folder() / "preparation.json").read_text())["features"]


@lru_cache
def types(name):
    """averages (types x 4 prepared features) and gaps (types x types) of a set."""
    z = np.load(folder(name.replace(" ", "_")) / "averages.npz"); return {k: z[k] for k in z.files}


def distance(name, a, b):
    """Gap between two types of one set, numbers from 1. Still (0) has no average, so no gap."""
    g = types(name)["gaps"]; a, b = np.asarray(a), np.asarray(b); assert (np.minimum(a, b) >= 1).all() and (np.maximum(a, b) <= len(g)).all(), "types go from 1 up"; return g[a - 1, b - 1]


def prepare(V, layer, prep):
    """windows x the layer's 4 features as they are (float32) -> prepared (float32). Blank stays blank."""
    return np.stack([U.scaled(np.asarray(V[:, j], float), prep[c]) for j, c in enumerate(LAYERS[layer])], 1).astype(np.float32)


def closest(Z, C):
    """-> closest type (from 1), its gap, second closest, its gap. Gap = root mean square difference over the features that aren't blank."""
    Z = np.asarray(Z, float); D, n = np.zeros((len(Z), len(C))), np.isfinite(Z).sum(1)
    for j in range(Z.shape[1]): d = (Z[:, j][:, None] - C[:, j]) ** 2; D += np.where(np.isfinite(d), d, 0)
    D = np.sqrt(D / np.maximum(n, 1)[:, None]); o = np.argsort(D, 1, kind="stable")[:, :2]; r = np.arange(len(Z)); return o[:, 0] + 1, D[r, o[:, 0]], o[:, 1] + 1, D[r, o[:, 1]]


def typed(W, name, prep, C):
    """W: windows with first_frame, is_still, the features as they are, 19 side, 58, 59, 60 -> the rows of one set."""
    layer, reading = SETS[name]; W = W[W.first_frame % F.M == 0] if reading == "fixed" else W; W = W.reset_index(drop=True); c = [COL[q] for q in LAYERS[layer]]; V = W[c].to_numpy(np.float32); Z = prepare(V, layer, prep); still = W.is_still.to_numpy(bool); a, g, b, h = closest(Z, C); no = lambda v: np.where(still, np.nan, v).astype(np.float32); zero = lambda v: np.where(still, 0, v).astype(np.int16)
    return pd.DataFrame({"first_frame": W.first_frame.to_numpy(np.int16), "type": zero(a), "gap_to_type": no(g), "fits": ~still & (g <= LIMIT), "second_type": zero(b), "gap_to_second_type": no(h), SIDE: W[SIDE].astype(str).to_numpy(object), **{COL[q]: W[COL[q]].to_numpy(np.float32) for q in BESIDE}, "is_still": still, "is_under_2_yds": W[COL["1"]].to_numpy(np.float32) < SLOW, "is_53_blank": ~np.isfinite(W[COL["53"]].to_numpy(float)), **{n: V[:, j] for j, n in enumerate(c)}, **{n + PREPARED: Z[:, j] for j, n in enumerate(c)}})


def measured(k, x, y):
    """One play from its raw track -> every window with the 7 features as they are and what is saved beside them."""
    first, V, _ = S3.play(np.asarray(k), np.asarray(x, float), np.asarray(y, float), 1.); ix = S3.NAMES.index; net = V[:, ix(COL["19"])]
    return pd.DataFrame({"first_frame": first, "is_still": V[:, ix(COL["8"])] == 1, **{COL[q]: V[:, ix(COL[q])].astype(np.float32) for q in (*FEATURES, *BESIDE)}, SIDE: np.where(net > 0, "right", np.where(net < 0, "left", "none"))})


def windows_and_types(k, x, y, prep=None, averages=None):
    """One play, one player. k: frames since the snap, 10 per second (under 0 = before the snap; a combine rep starts at 0). x, y: tracked position in yards, not smoothed. Give the whole play: feature 7 needs its top speed.
    53 is blank if he runs under 0.2 yd in the window, 7 if he never holds 0.5 yd/s for 3 frames in the play (never in the saved windows). The type then comes from the other 3 features.
    -> set name -> one row per window, in order. A play under 5 frames has no windows."""
    W = measured(k, x, y); prep = prep or preparation(); return {s: typed(W, s, prep, types(s)["averages"] if averages is None else averages[s]) for s in SETS}
