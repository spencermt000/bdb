"""All three layers on the same plays: every play once, checked against the saved layers (LOG.md, 2026-12-23). The settled files are only read.

    .venv/bin/python -m p1.together_run           -> out/reports/layers/together/work/, then the tables
    .venv/bin/python -m p1.together_run tables    only the tables
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, data, together as G, turnv1 as V
from .angle import DEFENSE
from .common import load_config, out_dir, raw
from .fixedlen import assert_dev
from .fs4b import MERGE
from .turning_run import SIX

SEED = 20261224
SPEED_NOISE = 20261223                                      # the settled seed of the speed noise


# ---------------------------------------------------------------- the plays
def allowed(cfg):
    """Every development play and rep with all three layers saved, without the 60 plays to mark. -> game rows, rep rows."""
    rep = cfg["paths"]["out"] / "reports"; mark = pd.read_csv(rep / "angle/turns/cutting/plays_to_mark.csv").play; ids = np.sort(pd.read_parquet(rep / "path/step4/segment_types.parquet", columns=["id"]).id.unique()); ids = ids[~np.isin(ids, mark)]
    u = data.game_units(cfg).set_index("unit_id").reindex(ids).reset_index(); assert u.nfl_id.notna().all(), "a play is not a development play"; r = data.drill_reps(cfg); r = r[r.rep_id.isin(pd.read_parquet(rep / "angle/v1_final/pieces.parquet", columns=["data", "id"]).query("data == 'combine'").id)].reset_index(drop=True); r["drill"] = r.drill_name.replace(MERGE); return u, r


def tracking(cfg, u, r):
    """One dict per play and rep: data, id, player, position, k, x, y, left, defense, throw, route, drill. Only development players can get here."""
    out = []
    if len(u):
        key = ["game_id", "play_id", "nfl_id"]; w = u.merge(pd.read_csv(raw(cfg, "player_play.csv"), usecols=[*key, "play_direction"]), on=key, how="left", validate="1:1"); assert w.play_direction.isin(["left", "right"]).all(); w = w.set_index("unit_id"); tr = data.game_trajectories(u, cfg, pre_snap=True); assert_dev(tr); assert len(tr) == len(u)
        for t in tr: m = w.loc[t["id"]]; out.append({"data": "games", "id": t["id"], "player": t["nfl_id"], "position": t["pos_group"], "k": t["k"], "x": t["x"], "y": t["y"], "left": bool(m.play_direction == "left"), "defense": t["pos_group"] in DEFENSE, "throw": float(m.pass_fi - m.snap_fi), "route": m.route_ran if t["pos_group"] == "WR" and isinstance(m.route_ran, str) else "", "drill": ""})
    if len(r):
        ct = data.drill_trajectories(r, cfg); assert_dev(ct); assert len(ct) == len(r); d = r.set_index("rep_id").drill
        for t in ct: out.append({"data": "combine", "id": t["id"], "player": t["nfl_id"], "position": t["pos_group"], "k": np.arange(len(t["x"])), "x": t["x"], "y": t["y"], "left": None, "defense": None, "throw": np.nan, "route": "", "drill": d[t["id"]]})
    return out


# ---------------------------------------------------------------- one play
def w_play(a):
    """Every number of one play: the layers' borders and types, moments and chance, turns, path delay."""
    t, nm = a; k, x, y = t["k"], t["x"], t["y"]; key = {"data": t["data"], "id": t["id"]}; info = {**key, "player": t["player"], "position": t["position"]}; seed = int(t["id"]) + (10 ** 6 if t["data"] == "combine" else 0)
    L = G.path_layer(k, x, y, G.settled()[0]); s, acc, e = G.speed_layer(k, x, y); c, h, kn, v, r = G.angle_layer(k, x, y); A = V.cut_and_type(k, x, y, t["left"], t["defense"]); n = len(s); pt, flip = G.path_types(L); st = G.speed_types(s, acc, e); assert np.array_equal(kn[:-1], A.first_frame) and len(L["yards"]) == n == len(c["speed"])
    made = {"path": pd.DataFrame({"i0": L["e"][:-1], "i1": L["e"][1:], "type": pt, "mirrored": flip}).assign(**key), "speed": pd.DataFrame({"i0": e[:-1], "i1": e[1:], "type": st}).assign(**key), "angle": A[["first_frame", "last_frame", "type", "amount_turned", "slope", "is_slow_piece", "is_start_piece", "cut_off_by_the_end"]].assign(**key)}
    cuts = G.cuts_of(L["frame"], e, kn); e0 = L["e"]; back = np.array([G.corner(L["P"], i, j) for i, j in zip(e0[:-2], e0[1:-1])], int); bf = G.reach(L["yards"], back * L["h"]); draws = [G.tally(cuts), *G.chance(cuts, h, n, seed), G.tally((np.sort(bf), *cuts[1:])), G.chance((bf, *cuts[1:]), h, n, seed)[0]]
    M = {**info, "frames": n, "hold": h, **{f"cuts, {l}": len(q) for l, q in zip(G.LAYERS, cuts)}, **{f"{w}{j}": z[j] for w, z in zip(("real", "random", "moved", "corner", "corner_random"), draws) for j in range(1, 8)}}
    late = [{**info, "cut_frame": f, "yards": (j - b) * L["h"], "seconds": (f - g) / 10, "length_yd": (j - i) * L["h"], "speed": s[f]} for f, g, i, j, b in zip(cuts[0], bf, e0[:-2], e0[1:-1], back)]
    # ---- turns
    D = G.slowdowns(s, e); top = s.max(); big = A[A.amount_turned >= G.TURN]; T = []
    if len(big):
        xn, yn = cutnoise.add_tracking_noise(x, y, nm, .5, np.random.default_rng([SPEED_NOISE, t["id"]])); s2, _, e2 = G.speed_layer(k, xn, yn); D2 = G.slowdowns(s2, e2); N = V.cut_and_type(k, xn, yn, t["left"], t["defense"])
    for p in big.itertuples():
        a_, b_ = int(p.first_frame), int(p.last_frame); w = b_ - a_; g, i, m = G.sort_turn(s, D, a_, b_); lo = a_ + int(s[a_:b_ + 1].argmin()); d = D[i] if i >= 0 else np.array([-1, -1, -1]); near = [l for _, l, _ in D if a_ - 10 <= l < a_ - G.SAME]; nx = cuts[0][cuts[0] >= a_]
        o = {**info, "piece": p.piece, "first_frame": a_, "last_frame": b_, "frames": w, "type": p.type, "row": p.row, "column": p.column, "amount": p.amount_turned, "slope": p.slope, "start": p.is_start_piece, "slow": p.is_slow_piece, "cut_off": p.cut_off_by_the_end, "route": t["route"], "drill": t["drill"], "throw": t["throw"], "group": g, "usable": m, "group_last": G.sort_turn(s, D, a_, b_, True)[0], "slowing_starts": d[0], "lowest": d[1], "speeds_up": d[2],
             "ended_before": bool(near), "lowest_in_turn": lo, "speed_in": 100 * s[a_] / top, "speed_low": 100 * s[lo] / top, "speed_out": 100 * s[b_] / top, "yds_in": s[a_], "drop": s[d[0]] - s[d[1]] if i >= 0 else np.nan, "path_cut_after_start": nx[0] - a_ if len(nx) else np.nan, "path_cut_after_end": nx[0] - b_ if len(nx) else np.nan}
        z = np.zeros(4) if p.cut_off_by_the_end else G.places(s, D, a_, b_, h, bool(p.is_start_piece), bool(p.is_slow_piece)); o |= {f"chance{j}": z[j] for j in range(4)}; z = np.zeros(4) if p.cut_off_by_the_end else G.places(s, D, a_, b_, h, bool(p.is_start_piece), bool(p.is_slow_piece), .1 * top); o |= {f"same_speed{j}": z[j] for j in range(4)}
        kf, xf, yf, af, bf_ = G.even_turn(s[a_], p.amount_turned, w); sf, _, ef = G.speed_layer(kf, xf, yf); o |= {"fake_group": G.sort_turn(sf, G.slowdowns(sf, ef), af, bf_)[0], "fake_drop": s[a_] - sf[5:-5].min()}
        fast = s[d[0]] if g in (G.BEFORE, G.DURING) else s[max(a_ - 10, 0):b_ + 1].max(); kf, xf, yf, af, bf_ = G.even_turn(fast, p.amount_turned, w); sf, _, ef = G.speed_layer(kf, xf, yf); o |= {"fast": fast, "fake_group_fast": G.sort_turn(sf, G.slowdowns(sf, ef), af, bf_)[0], "fake_drop_fast": fast - sf[5:-5].min()}
        q = np.minimum(N.last_frame, b_) - np.maximum(N.first_frame, a_) if len(N) else np.zeros(0); j = int(np.argmax(q)) if len(q) and q.max() > 0 else -1; o["noisy_amount"] = N.amount_turned.iloc[j] if j >= 0 else np.nan; o["noisy_group"] = G.sort_turn(s2, D2, int(N.first_frame.iloc[j]), int(N.last_frame.iloc[j]))[0] if j >= 0 else -1; o["noisy_first"], o["noisy_last"] = (int(N.first_frame.iloc[j]), int(N.last_frame.iloc[j])) if j >= 0 else (-1, -1); T.append(o)
    return made, M, late, T


def check(cfg, made):
    """Cuts and types made here against the saved files. -> table; stops on any difference in a cut."""
    rep = cfg["paths"]["out"] / "reports"; O = []; f = lambda l, w: (z := made[l][made[l].data == w]).sort_values(["id", "i0" if l != "angle" else "first_frame"], kind="stable").reset_index(drop=True)
    p = pd.read_parquet(rep / "path/step4/segment_types.parquet", filters=[("method", "==", "C yards"), ("level", "==", "few"), ("limit", "==", .04)]); q = pd.read_parquet(rep / "path/step6/combine_segments.parquet"); s = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet").rename(columns={"play_or_rep": "id", "start_frame": "i0", "end_frame": "i1", "type_plain": "type"}); a = pd.read_parquet(rep / "angle/v1_final/pieces.parquet")
    for l, w, z, cols in (("path", "games", p, ["i0", "i1"]), ("path", "combine", q, ["i0", "i1"]), ("speed", "games", s[s.side == "game"], ["i0", "i1"]), ("speed", "combine", s[s.side == "combine"], ["i0", "i1"]), ("angle", "games", a[a.data == "games"], ["first_frame", "last_frame"]), ("angle", "combine", a[a.data == "combine"], ["first_frame", "last_frame"])):
        m = f(l, w); z = z[z.id.isin(m.id)].sort_values(["id", cols[0]], kind="stable").reset_index(drop=True); same = len(m) == len(z) and np.array_equal(m.id, z.id); c = same and all(np.array_equal(m[k], z[k]) for k in cols); y = (m.type.to_numpy() == z.type.to_numpy()) if same else np.zeros(1); O.append({"layer": l, "data": w, "plays": m.id.nunique(), "pieces made here": len(m), "pieces saved": len(z), "every cut the same": c, "pieces with another type": int((~y.astype(bool)).sum())})
    return pd.DataFrame(O)


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "layers", "together"); wk = od / "work"; wk.mkdir(exist_ok=True)
    if "tables" not in sys.argv:
        u, r = allowed(cfg); tr = tracking(cfg, u, r); nm = cutnoise.noise_model(cfg); say(f"{len(u):,} plays, {len(r):,} reps"); tr = tr if "sample" not in sys.argv else tr[::40]
        with Pool(9) as pool: out = pool.map(w_play, [(t, nm) for t in tr], chunksize=50)
        say("every play"); made = {l: pd.concat([o[0][l] for o in out], ignore_index=True) for l in G.LAYERS}; C = check(cfg, made); print(C.to_string()); assert C["every cut the same"].all(), "cuts are not the saved ones"; C.to_csv(od / "check.csv", index=False)
        pd.DataFrame([o[1] for o in out]).to_parquet(wk / "plays.parquet", index=False); pd.DataFrame([q for o in out for q in o[2]]).to_parquet(wk / "path_delay.parquet", index=False); pd.DataFrame([q for o in out for q in o[3]]).to_parquet(wk / "turns.parquet", index=False); say("saved")
    from .together_tables import tables; tables(od, say)


if __name__ == "__main__":
    main()
