"""Layer 4: saves v1.0 (LOG.md, 2026-12-23). Needs parts 1 and 2 first and stops if a check failed.

    .venv/bin/python -m p1.layer4v1_save        -> out/reports/layers/fixed4_v1_final/
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import fixed4 as F, fixed4an_run as N, fixed4dir as D, fixed4seq as Q, fixed4v3 as E, layer4v1 as V
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, plt, save
from .together_run import allowed, tracking

TEXT = ("data", "position", "route", "drill")


def w_play(a):
    t, T = a; return V.cut_and_type(t["k"], t["x"], t["y"], t["left"], t["defense"], T)


def usual(P, Z, T):
    """The usual shape of each type, for drawings only: path (start at 0, first direction up, turned to the right, distance = 1) and speed since the start, weighted averages of the pieces that made the types."""
    q = P.made_the_types.to_numpy(); z, w, a = Z[q], P.weight.to_numpy()[q], P.type.to_numpy()[q]; h = np.radians(z[:, 0, 3])[:, None]; d = z[:, :, :2] - z[:, :1, :2]; up, sd = d[:, :, 0] * np.sin(h) + d[:, :, 1] * np.cos(h), d[:, :, 0] * np.cos(h) - d[:, :, 1] * np.sin(h); s = np.where(P.signed_net_turn.to_numpy()[q] < 0, -1, 1)[:, None]; r = np.maximum(P.distance_yd.to_numpy()[q], 1e-9)[:, None]; M = np.c_[sd * s / r, up / r, z[:, :, 2] - z[:, :1, 2]]
    A = np.array([w[a == k] @ M[a == k] / w[a == k].sum() for k in range(1, 19)]); return A[:, :5], A[:, 5:10], A[:, 10:]


def picture(od, Y, sx, sy, sv):
    fig, ax = plt.subplots(6, 6, figsize=(15, 13.5), layout="constrained", height_ratios=(1.5, 1) * 3)
    for j in range(18):
        a, v = ax[2 * (j // 6), j % 6], ax[2 * (j // 6) + 1, j % 6]; t = Y.iloc[j]; a.plot(sx[j], sy[j], "-o", color=BLUE, lw=2.4, ms=4); a.plot(0, 0, "o", ms=7, mfc="white", mec=INK, zorder=5); a.set_xlim(-.35, .85); a.set_ylim(-.1, 1.1); a.set_aspect("equal", "box"); a.set_title(f"{j + 1}   {t.share_pct:.1f}%", loc="left", fontweight="bold"); v.plot(np.arange(5) / 10, sv[j], "-o", color=ORANGE, lw=2.2, ms=4); v.axhline(0, color=INK2, lw=.8); v.set_ylim(-2.2, 2.2); v.set_title(f"turn {t.middle_net_turn:.0f}°, average {t.middle_average_speed:.1f} yd/s", loc="left", fontsize=8.5)
        if j % 6 == 0: a.set_ylabel("share of the distance"); v.set_ylabel("speed change, yd/s")
        if j > 11: v.set_xlabel("seconds")
    fig.suptitle("Layer 4 v1.0: the 18 types. Average path from the empty circle, all at the same size, first direction up, turned to the right. Below: average change of speed since the start. % = share of pieces"); save(fig, od / "types.png", 95)


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); rep = cfg["paths"]["out"] / "reports/layers"; dr = rep / "fixed4_direction"; assert pd.read_csv(dr / "tables/same_18_types.csv")["the 18 match"].all(); S = pd.read_csv(dr / "tables/keeps_its_direction.csv"); q = S[(S.change == "0.5x noise") & S["slow frames"].isin(["no slow frame", "at most one"])]["same or touching group"]; assert len(q) == 6 and (q >= 90).all(), "part 2 did not pass"
    od = out_dir(cfg, "reports", "layers", "fixed4_v1_final"); (od / "checks").mkdir(exist_ok=True); sc, sn, C = N.references(rep / "fixed4", rep / "fixed4_v3"); G = np.load(rep / "fixed4_sequences/work/gap_tables.npz")["type"]; assert np.allclose(G[1:, 1:], F.between(C))
    T = {"averages": C, "features": np.array(E.ALL), "weights": E.weights("E"), **sc, "net_speed_change_scaling": np.array([sn[k] for k in ("floor", "low", "high", "sd")]), "limit": np.array(V.LIMIT), "gaps_with_still": G, "still_gap": np.array(G[0, 1]), "direction_borders": D.EDGES, "direction_gaps": D.gap_table()}; np.savez(od / "types.npz", **T); u, r = allowed(cfg); tr = tracking(cfg, u, r); say(f"{len(u):,} plays, {len(r):,} reps"); cores = max(os.cpu_count() - 4, 2)
    with Pool(cores) as pool:
        out = pool.map(w_play, [(t, T) for t in tr], chunksize=50); n = [len(o) for o in out]; at = np.repeat(np.arange(len(tr)), n); info = pd.DataFrame({"data": [t["data"] for t in tr], "id": [t["id"] for t in tr], "player": [t["player"] for t in tr], "position": [t["position"] for t in tr], "route": [t["route"] for t in tr], "drill": [t["drill"] for t in tr], "throw_frame": [t["throw"] for t in tr]}); P = pd.concat([info.iloc[at].reset_index(drop=True), pd.concat(out, ignore_index=True)], axis=1); say(f"{len(P):,} pieces")
        # ---- the marks x and y don't give, and everything against rounds 1 and 3 and part 2
        old = pd.read_parquet(rep / "fixed4/pieces.parquet"); ty = pd.read_parquet(rep / "fixed4_v3/types/E_0.75/piece_types.parquet"); di = pd.read_parquet(dr / "work/piece_directions.parquet"); key = ["data", "id", "piece"]; assert all((P[k] == z[k]).all() for z in (old, ty, di) for k in key); P["is_LB"] = P.position == "LB"; P["tracking_jump"] = old.position_jump; P["made_the_types"] = old.used; P["weight"] = old.weight; P["draft_year"] = old.draft_year
        same = lambda a, b: bool(np.allclose(np.asarray(a, float), np.asarray(b, float), atol=1e-9, equal_nan=True)); g = (P.data == "games").to_numpy(); C_ = V.COLUMNS; A = {"types equal round 3's": same(P.type, ty.type.to_numpy(float, na_value=0)), "gaps equal round 3's": same(P.gap_to_type, ty.gap), "second types equal round 3's": same(P.second_type, ty.second_type.to_numpy(float, na_value=0)), "the 6 features equal round 1's": all(same(P[f.replace(" ", "_")], old[f] if f in old else old.net_speed_change) for f in V.FEATURES), "directions equal part 2's": same(np.where(g, P[C_[True][0]], P[C_[False][0]]), di.angle) and same(np.where(g, P[C_[True][1]], P[C_[False][1]]), di.group), "games and combine directions never in one column": bool(P.loc[~g, C_[True][0]].isna().all() and P.loc[g, C_[False][0]].isna().all())}
        P.drop(columns="weight").to_parquet(od / "pieces.parquet", index=False); V.types.cache_clear(); saved = pd.read_parquet(od / "pieces.parquet"); again = pd.concat(pool.map(w_play, [(t, None) for t in tr], chunksize=50), ignore_index=True); cols = list(again.columns); bad = [c for c in cols if not again[c].equals(saved[c].astype(again[c].dtype))]; A |= {"plays and reps run again with the saved types": len(tr), "columns compared": len(cols), "columns that differ anywhere": len(bad)}
    pd.DataFrame([A]).T.reset_index().set_axis(["check", "result"], axis=1).to_csv(od / "checks/checks.csv", index=False); print(A, bad); assert not bad and all(v for v in A.values() if isinstance(v, bool)), "v1.0 does not match"; say("the function gives exactly the saved pieces")
    # ---- tables and the picture
    m = P[P.made_the_types]; w = m.weight; by = m.groupby("type"); H = G[1:, 1:] + np.where(np.eye(18, dtype=bool), np.inf, 0); feat = [f.replace(" ", "_") for f in V.FEATURES]; Y = pd.DataFrame({"type": range(1, 19), "share_pct": 100 * by.weight.sum().to_numpy() / w.sum(), "pieces_that_made_it": by.size().to_numpy(), "all_pieces": np.bincount(P.type, minlength=19)[1:], "players": by.player.nunique().to_numpy(), "closest_type": H.argmin(1) + 1, "gap_to_closest": H.min(1), "slow_pieces_pct": 100 * P[(P.type > 0) & ~P.is_LB].groupby("type").is_slow_piece.mean().to_numpy(), "middle_average_speed": by.average_speed.median().to_numpy(), **{f"middle_{f}": by[f].median().to_numpy() for f in feat}}); Y.to_csv(od / "types.csv", index=False)
    pd.DataFrame(G, index=["still", *range(1, 19)], columns=["still", *range(1, 19)]).to_csv(od / "gaps_between_types.csv"); pd.DataFrame({"group": range(1, 6), "from": [0, *D.EDGES], "to": [*D.EDGES, 180], "middle": 45 * np.arange(5)}).to_csv(od / "direction_groups.csv", index=False)
    X = P[(P.type > 0) & ~P.is_LB]; W = []
    for s in (True, False): d = X[X.data == V.SIDES[s][0]]; c = d.groupby(C_[s][2]).agg(pieces=("type", "size"), players=("player", "nunique"), type=("type", "first"), direction_group=(C_[s][1], "first")).rename_axis("type_with_direction").reset_index(); W.append(c.assign(data=V.SIDES[s][0], tiny=c.players < 10))
    pd.concat(W).sort_values(["data", "type", "direction_group"]).to_csv(od / "types_with_direction.csv", index=False); arr = np.load(rep / "fixed4/work/arrays.npz"); off = arr["offset"][:-1][at] + P.first_frame.to_numpy(); Z = arr["frames"][off[:, None] + np.arange(5)]; sx, sy, sv = usual(P, Z, T); np.savez(od / "usual_shapes.npz", sideways=sx, forward=sy, speed_change=sv); picture(od, Y, sx, sy, sv); print(Y.round(2).to_string()); un = P[(P.data == "combine") & (P.piece == 1) & ~P.is_LB]; print("uncertain reps", un.first_direction_uncertain.mean(), "farthest", un.first_direction_to_farthest_point.sum(), "jumps", P.tracking_jump.sum(), "slow", P.is_slow_piece.sum(), "still", P.is_still.sum(), "rise/dip", P.is_rise_and_fall.sum(), P.is_dip.sum()); say("done")


if __name__ == "__main__":
    main()
