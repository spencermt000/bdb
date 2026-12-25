"""Phase 2: the frame row as numbers, for A4, A1 and A2 (PHASE2.md, LOG.md 2026-12-23). Reads only the saved tables."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json

import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .splits import load_splits

LAYERS, SIDES, POSITIONS = ("path", "speed", "angle", "layer4"), ("games", "combine"), ("DB", "DL", "EDGE", "OL", "TE", "WR")
SETS = ("no cut-off layer", "any cut-off layer", "all frames")
FULL = ("fill A", "fill B", "fill A and B")
PAST = {"past_speed": 1, "past_max_speed": 1, "past_speed_pct": 1, "past_acceleration": 1, "past_yards": 0, "past_net_turn": 2, "past_direction": 2}   # which layer it moves with
SEED, DRAWS = 20261223, 1000
CONTEXT = ["game_id", "play_id", "route_ran", "drill_merged", "outcome_target", "outcome_separation_at_pass_forward", "outcome_pressure_allowed", "outcome_expected_points_added"]


class Rows:
    """Z: one line per frame (keys, context, marks). V: column -> its numbers. blocks[fill][layer]: its columns. scale[fill][column]: average, spread, weight."""

    def __init__(self, every=1):
        cfg = load_config(); od = out_dir(cfg, "reports", "phase2"); Z = pd.read_parquet(od / "frames.parquet"); Z = Z[(Z.position != "LB") & Z.layer4_has_piece]
        if every > 1: k = Z[["data", "id"]].drop_duplicates().iloc[::every]; Z = Z.merge(k, on=["data", "id"])
        Z = Z.reset_index(drop=True); s = json.loads((od / "scaling.json").read_text()); A = np.load(od / "fill_a.npz"); V, self.blocks, self.scale = {}, {"fill A": {}, "fill B": {}, "past only": {"past only": list(PAST)}}, {"fill A": {}, "fill B": {}, "past only": s["past_only"]}
        for l in LAYERS:
            ty = Z[f"{l}_type"].to_numpy(int); M = np.vstack([np.zeros(A[l].shape[1]), A[l]]).astype(np.float32)[np.maximum(ty, 0)]; V |= {f"{l}_a{i + 1}": M[:, i] for i in range(M.shape[1])} | {f"{l}_position": Z[f"{l}_position"].to_numpy(np.float32), f"{l}_log_frames": np.log(Z[f"{l}_frames_total"].to_numpy(np.float32))}
            for f, k in (("fill A", "fill_a"), ("fill B", "fill_b")): self.scale[f] |= s[k][l]; self.blocks[f][l] = [c for c, q in s[k][l].items() if q["weight"] > 0]
            for c in self.blocks["fill B"][l]:
                if c not in V: V[c] = Z[c].to_numpy(np.float32)
        held = Z.held.to_numpy()
        for c in ("angle_turned_so_far", "angle_slope_so_far"): V[c] = np.where(held, np.float32(0), V[c])
        V |= {c: Z[c].to_numpy(np.float32) for c in PAST} | {c: Z[c].to_numpy(np.float32) for c in ("path_yards_in", "path_yards_total")}; self.V = V
        P = pd.read_parquet(od / "pieces.parquet", columns=["data", "id", *CONTEXT]).drop_duplicates(["data", "id"]); K = Z[["data", "id", "player", "position", "frame", "held", "still", "any_cut_off", "phase"]].copy()
        for c in ("data", "position", "phase"): K[c] = K[c].astype(str)
        n = len(K); K = K.merge(P, on=["data", "id"], how="left", validate="m:1"); assert len(K) == n; K["fold"] = K.player.map(load_splits(cfg).set_index("nfl_id").split).str[-1].astype(int); K["sec"] = K.frame / 10
        t = lambda c: K[c].astype("string").fillna("").to_numpy(str); K["moment"] = np.where(K.sec < 1, "1", np.where(K.sec < 2, "2", "3")); K["route"] = np.where(K.position.isin(["WR", "TE"]), t("route_ran"), ""); K["drill"] = t("drill_merged"); K["before"] = K.phase == "before throw"
        for c, p in (("outcome_target", ("WR", "TE")), ("outcome_pressure_allowed", ("OL",))): K[c] = K[c].astype("string").str.lower().map({"true": 1., "false": 0.}).astype(float); K.loc[~K.position.isin(p), c] = np.nan
        K.loc[~K.position.isin(["WR", "TE"]), "outcome_separation_at_pass_forward"] = np.nan; K["play"] = np.unique(np.c_[(K.data == "combine").to_numpy(int), np.where(K.data == "games", K.game_id.astype(float).fillna(0), 0), np.where(K.data == "games", K.play_id.astype(float).fillna(0), K.id)], axis=0, return_inverse=True)[1].ravel(); self.Z = K

    def used(self, s):
        c = self.Z.any_cut_off.to_numpy(); return ~c if s == SETS[0] else c if s == SETS[1] else np.ones(len(c), bool)

    def columns(self, row, side=None, blocks=LAYERS):
        """Columns of a row, in order, each with the number of the layer it moves with. side: leaves out the other side's direction."""
        other = {"games": ("combine_",), "combine": ("games_", "past_direction")}.get(side, ()); ok = lambda c: not (c.startswith(other) or any(f"_{o}" in c for o in other if o.endswith("_"))) if other else True
        if row == "past only": q = list(PAST.items())
        elif row == "positions and lengths": q = [(c, j) for j, l in enumerate(LAYERS) if l in blocks for c in self.blocks["fill A"][l] if c.endswith(("_position", "_log_frames"))]
        elif row == "fill B, no direction": q = [(c, j) for c, j in self.columns("fill B", side, blocks) if "direction" not in c]
        else: q = list(dict.fromkeys((c, j) for f in (("fill A", "fill B") if row == "fill A and B" else (row,)) for j, l in enumerate(LAYERS) if l in blocks for c in self.blocks[f][l]))
        return [(c, j) for c, j in q if ok(c)]

    def raw(self, cols, at):
        """Numbers of these columns. at: row numbers, one list, or one per layer (frames x 4) when the layers are slid."""
        return np.stack([self.V[c][at if at.ndim == 1 else at[:, j]] for c, j in cols], 1)

    def scaled(self, row, side, blocks=LAYERS):
        """The row for distances: every number minus its average, over its spread, times its weight. Blanks count as the average."""
        parts = [("fill A", .5 ** .5), ("fill B", .5 ** .5)] if row == "fill A and B" else [(row, 1.)]; X, i = [], np.flatnonzero((self.Z.data == side).to_numpy())
        for f, m in parts:
            for c, _ in self.columns(f, side, blocks): s = self.scale[f][c]; X.append(np.nan_to_num((self.V[c][i] - np.float32(s["average"])) * np.float32(m * s["weight"] / s["spread"])))
        return np.ascontiguousarray(np.stack(X, 1), np.float32)


def flags(side, frames):
    """Columns the clock explains for more than half (A4), over both sides or inside this side, for this set of frames."""
    q = pd.read_csv(out_dir(load_config(), "reports", "phase2", "A4") / "columns.csv"); q = q[q.frames == frames]; return set(q.column[(q[f"explained, both, %"] > 50) | (q[f"explained, {side}, %"] > 50)])
