"""Phase 2, D12: numbers worked out again with separate, slow code.    .venv/bin/python -m p1.phase2_cost_check"""
from . import speedtypes_run as R0  # noqa: F401

import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .splits import load_splits


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "phase2"); O = []; add = lambda n, d, tol: O.append({"check": n, "numbers": len(d), "wrong": int(np.sum(~(np.abs(d) <= tol))), "largest difference": float(np.max(np.abs(d)))}); Q = pd.read_parquet(od / "D12/cuts.parquet"); sp = load_splits(cfg).set_index("nfl_id").split; mark = set(pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play)
    add("test players used", np.array([int(sp[w] == "test") for w in Q.player.unique()]), 0); add("LB or marked plays used", np.array([int((Q.position == "LB").sum()), int(Q[Q.data == "games"].id.isin(mark).sum())]), 0)
    F = pd.read_parquet(od / "frames.parquet", columns=["data", "id", "frame", "speed_yds"]); F["data"] = F.data.astype(str); P = pd.read_parquet(od / "pieces.parquet", columns=["data", "id", "layer", "piece", "type", "first_frame", "last_frame", "cut_off", "position", "angle_amount_turned", "layer4_is_dip"]); P["data"] = P.data.astype(str); S = pd.concat([Q[(Q.data == s) & (Q.layer == l)].sample(60, random_state=4) for s in ("games", "combine") for l in ("path", "speed", "angle", "layer4")]); F = F[F.id.isin(S.id)]; P2 = P[P.id.isin(S.id)]; d = {k: [] for k in ("lost", "recover", "types", "dip", "turned", "blank", "type")}
    for _, r in S.iterrows():
        v = F[(F.data == r.data) & (F.id == r.id)].sort_values("frame").speed_yds.tolist(); p = P2[(P2.data == r.data) & (P2.id == r.id)]; c = int(r.frame); d["lost"].append(r["speed lost, yd/s"] - (v[c - 5] - min(v[c:c + 11]))); under, got = False, None
        for f in range(c, c + 21):
            if f >= len(v): got = None if under else 0; break
            if v[f] < .9 * v[c - 5]: under = under or f <= c + 10
            elif under: got = f - c; break
            if f == c + 20: got = 20 if under else 0
        (d["blank"].append(0. if np.isnan(r["frames to recover"]) else 1.) if got is None else d["recover"].append(r["frames to recover"] - got))
        q = p[p.layer == "layer4"].sort_values("piece"); types = set(); dip = False
        for f in range(c - 5, c + 11):
            z = q[(q.first_frame <= f) & (q.last_frame > f)]; z = z if len(z) else q[q.last_frame == f]
            if len(z): types.add(int(z.type.iloc[-1])); dip |= bool(z.layer4_is_dip.iloc[-1])
        d["types"].append(r["layer 4 types passed"] - len(types)); d["dip"].append(r["dip, %"] - 100 * dip); a = p[p.layer == "angle"]; ov = (np.minimum(a.last_frame, c + 10) - np.maximum(a.first_frame, c - 5)).clip(lower=0); d["turned"].append(r["amount turned, degrees"] - (a.angle_amount_turned * ov / (a.last_frame - a.first_frame)).sum()); z = p[p.layer == r.layer].sort_values("piece"); i = z.first_frame.tolist().index(c); d["type"].append(float(z.type.iloc[i - 1] != r["from"] or z.type.iloc[i] != r.to or z.type.iloc[i] == z.type.iloc[i - 1] or z.cut_off.iloc[i] or z.cut_off.iloc[i - 1]))
    for k, n, t in (("type", "types before and after, both finished and different", 0), ("lost", "speed lost", 1e-4), ("recover", "frames to recover", 0), ("types", "layer 4 types passed", 0), ("dip", "dip", 0), ("turned", "amount turned", .05)): add(n, np.array(d[k], float), t)
    if d["blank"]: add("not known because the play ends", np.array(d["blank"]), 0)
    U = pd.read_csv(od / "D12/usual_cost.csv"); q = U[U.position != "all"].sample(40, random_state=5); e = []
    for _, r in q.iterrows(): z = Q[(Q.data == r.data) & (Q.layer == r.layer) & (Q["from"] == r["from"]) & (Q.to == r.to) & (Q.position == r.position)][r.number].dropna(); e += [r.average - z.mean(), r.middle - z.median()]
    add("usual cost: average and middle", np.array(e), 1e-6); T = pd.read_csv(od / "D12/players.csv"); e = []; rng = np.random.default_rng(9)
    for s, l, p, c in (("games", "layer4", "OL", "never recovers, %"), ("games", "layer4", "WR", "amount turned, degrees"), ("games", "angle", "DB", "speed lost, yd/s"), ("combine", "layer4", "DB", "speed lost, yd/s")):
        z = Q[(Q.data == s) & (Q.layer == l) & (Q.position == p)].copy(); z["x"] = z[c] - z.groupby(["from", "to"])[c].transform("mean"); z.loc[z.groupby(["from", "to"]).player.transform("nunique") < 10, "x"] = np.nan; z = z.dropna(subset=["x"]); z["u"] = z.game_id if s == "games" else z.id; R = []
        for _ in range(60):
            h = {}
            for w, g in z.groupby("player").u: u = rng.permutation(g.unique()); k = len(u) // 2 + (len(u) % 2) * int(rng.integers(2)); h |= {(w, x): int(j < k) for j, x in enumerate(u)}
            y = z.assign(h=[h[a] for a in zip(z.player, z.u)]).groupby(["player", "h"]).x.agg(["mean", "size"]).unstack().dropna(); y = y[(y["size"] >= 5).all(axis=1)]["mean"]; R.append(np.corrcoef(y[0], y[1])[0, 1])
        e.append(np.mean(R) - T[(T.data == s) & (T.layer == l) & (T.position == p) & (T.number == c) & (T.version == "main")]["halves, correlation"].iloc[0])
    add("two halves, 60 other deals (within 0.1)", np.array(e), .1); R = pd.DataFrame(O); R.to_csv(od / "checks_step5.csv", index=False); print(R.to_string()); print("ALL OK" if (R.wrong == 0).all() else "SOMETHING IS WRONG")


if __name__ == "__main__":
    main()
