"""Phase 2: the main numbers of B5, B6, B7 and T2 worked out a second time from the saved tables, with separate code (pandas and plain Python, nothing from phase2_frequency or phase2_combinations).

    .venv/bin/python -m p1.phase2_freq_check     -> out/reports/phase2/checks_step2.csv"""
import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .splits import load_splits

O = []


def say(name, again, saved, tol):
    bad = ~np.isclose(np.asarray(again, float), np.asarray(saved, float), atol=tol, equal_nan=True); O.append({"check": name, "numbers": bad.size, "wrong": int(bad.sum()), "largest difference": float(np.nanmax(np.abs(np.asarray(again, float) - np.asarray(saved, float))))}); print(O[-1], flush=True)


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "phase2"); P = pd.read_parquet(od / "pieces.parquet"); P = P[P.position != "LB"]; g = P[(P.data == "games") & ~P.cut_off]
    # B5: route and coverage assignment without NO_ASSIGNMENT
    for lab, col, rows in (("route", "route_ran", g[g.position.isin(["WR", "TE"]) & g.before_throw]), ("coverage assignment, without NO_ASSIGNMENT", "coverage_assignment_at_snap", g[g.coverage_assignment_at_snap.notna() & (g.coverage_assignment_at_snap != "NO_ASSIGNMENT")]), ("coverage assignment", "coverage_assignment_at_snap", g[g.coverage_assignment_at_snap.notna()])):
        q = rows[(rows.layer == "layer4") & rows[col].notna()].copy(); q["lev"] = q[col].astype(str); n = q.groupby(["position", "lev"]).player.transform("nunique"); q = q[n >= 10]; q = q[q.groupby("position").lev.transform("nunique") >= 2]; S = pd.read_csv(od / "B5/ratios_layer4.csv", low_memory=False); S = S[(S.data == "games") & (S.factor == lab) & S.reported]; new = []
        for r in S.itertuples():
            a, b = [], []
            for p, z in q.groupby("position"):
                l = z[z.lev == r.level]
                if len(l): a.append((l.type == r.type).mean()); b.append((z.type == r.type).mean())
            new.append(np.mean(a) / np.mean(b))
        say(f"B5, layer 4 ratios, {lab}", new, S.ratio, 1e-6)
    # B6: type from position and position from type, speed, plain counting with the weight that was best
    fold = load_splits(cfg).set_index("nfl_id").split.str[-1]; U = pd.read_csv(od / "B6/uncertainty.csv"); q = g[g.layer == "speed"][["player", "position", "type"]].copy(); q["fold"] = q.player.map(fold); q["w"] = 1 / q.groupby("position").type.transform("size"); q["w"] *= len(q) / q.w.sum()
    for src, tgt, way, k in (("position", "type", "type from the factor", 157), ("type", "position", "factor from the type", 6)):
        best = []
        for lean in (20, 100, 500, 2500):
            rows = []
            for f, te in q.groupby("fold"):
                tr = q[q.fold != f]; base = tr.groupby(tgt).w.sum(); base = base.reindex(range(k) if tgt == "type" else base.index).fillna(0) + 1e-3 * tr.w.sum() / k; base /= base.sum(); c = tr.pivot_table(index=src, columns=tgt, values="w", aggfunc="sum").reindex(columns=base.index).fillna(0); m = (c + lean * base).div(c.sum(axis=1) + lean, axis=0).stack(); i = pd.MultiIndex.from_frame(te[[src, tgt]]); pr = m.reindex(i).to_numpy(); bs = base.reindex(te[tgt]).to_numpy(); pr = np.where(np.isnan(pr), bs, pr); rows.append(te.assign(a=-np.log(pr), b=-np.log(bs)))
            z = pd.concat(rows).groupby(["position", "player"])[["a", "b"]].mean().groupby("position").mean().mean(); best.append(100 * (1 - z.a / z.b))
        s = U[(U.data == "games") & (U.layer == "speed") & (U.factor == "position") & (U.way == way)]["uncertainty gone, %"].iloc[0]; say(f"B6, speed, {way}, position", max(best), s, .15)
    # B7: ratios of angle and layer 4, and of path and speed
    Z = pd.read_parquet(od / "frames.parquet", columns=["data", "id", "player", "position", "frame", "held", "layer4_has_piece", "path_type", "speed_type", "angle_type", "layer4_type", "path_cut_off", "speed_cut_off", "angle_cut_off"]); Z["data"] = Z.data.astype(str); Z["position"] = Z.position.astype(str); Z = Z[(Z.position != "LB") & Z.layer4_has_piece]; R = pd.read_csv(od / "B7/pairs.csv")
    for d, a, b, cut in (("games", "angle", "layer4", ["angle_cut_off"]), ("combine", "path", "speed", ["path_cut_off", "speed_cut_off"])):
        q = Z[(Z.data == d) & ~Z.held & ~Z[cut].any(axis=1)]; s = R[(R.data == d) & (R["first"] == a) & (R["second"] == b)]; num = den = 0
        for _, z in q.groupby("position"): t = pd.crosstab(z[f"{a}_type"], z[f"{b}_type"], normalize=True); e = pd.DataFrame(np.outer(t.sum(axis=1), t.sum(axis=0)), t.index, t.columns); i = pd.MultiIndex.from_arrays([s.a, s.b]); num = num + t.stack().reindex(i).fillna(0).to_numpy(); den = den + e.stack().reindex(i).fillna(0).to_numpy()
        say(f"B7, {d}, {a} and {b}, ratios", num / den, s.ratio, 1e-6); who = q.groupby([f"{a}_type", f"{b}_type"]).player.nunique(); say(f"B7, {d}, {a} and {b}, pairs with 20 players", (who >= 20).sum(), len(s), 0)
    # T2, version 1 on the combine, plain Python sets
    r = cfg["paths"]["out"] / "reports"; q = Z[Z.data == "combine"].copy(); q["a"] = q.angle_type.where(~q.held, 0); w = 1 / q.groupby("position").id.transform("size"); K = q.assign(w=w).groupby(["path_type", "speed_type", "a", "layer4_type"]).w.sum().reset_index(); K["key"] = K.a.where(K.a > 0, 49); K["w"] = K.w.round(15); K = K.sort_values(["w", "path_type", "speed_type", "key", "layer4_type"], ascending=[False, True, True, True, True])
    pg = pd.read_csv(r / "path/step5/gaps_between_types_best_turn.csv", index_col=0).to_numpy(); near = {"p": {i + 1: set(np.flatnonzero(pg[i] <= 4) + 1) for i in range(181)}}; sg = pd.read_csv(r / "speed/types_shared/gaps_between_types_plain.csv"); sg = sg[(sg.speed_gap_pct <= 12.5) & (sg.acceleration_gap <= 1.25)]; ag = pd.read_csv(r / "angle/v1_final/gaps_between_types.csv"); ag = ag[ag.squares_apart <= 1]; near["s"] = {i: {i} for i in range(1, 157)}; near["a"] = {i: {i} for i in range(49)}
    for n, t in (("s", sg), ("a", ag)):
        for i, j in zip(t.type_a, t.type_b): near[n][i].add(j); near[n][j].add(i)
    lg = pd.read_csv(r / "layers/fixed4_v1_final/gaps_between_types.csv", index_col=0).to_numpy(); near["l"] = {i: ({0} if i == 0 else {j for j in range(1, 19) if lg[i, j] <= .75}) for i in range(19)}
    first, at, big = [], {}, []
    for p, s, a, l, x in K[["path_type", "speed_type", "a", "layer4_type", "w"]].itertuples(index=False):
        c = [at[p2, a2, l2] for p2 in near["p"][p] for a2 in near["a"][a] for l2 in near["l"][l] if (p2, a2, l2) in at]; hit = min((t for d in c for s2, t in d.items() if s2 in near["s"][s]), default=None)
        if hit is None: hit = len(first); first.append((p, s, a, l)); at.setdefault((p, a, l), {})[s] = hit; big.append(0.)
        big[hit] += x
    big = np.sort(big)[::-1] / np.sum(big); T = pd.read_csv(od / "T2/types.csv"); t = T[(T["made on"] == "combine") & (T.types == "version 1")].iloc[0]; say("T2, combine, version 1: number of types", len(first), t["number of types"], 0); say("T2, combine, version 1: largest and 10 largest, %", [100 * big[0], 100 * big[:10].sum()], [t["largest, %"], t["10 largest, %"]], 1e-6); say("T2, combine, version 1: types for half of the frames", (np.cumsum(big) < .5).sum() + 1, t["types for 50% of frames"], 0)
    O_ = pd.DataFrame(O); O_.to_csv(od / "checks_step2.csv", index=False); print("ALL OK" if not O_.wrong.any() else "SOMETHING DIFFERS")


if __name__ == "__main__":
    main()
