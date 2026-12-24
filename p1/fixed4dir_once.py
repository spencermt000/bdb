"""Layer 4 with direction, part 2: a quick once-over of the types with direction (LOG.md, 2026-12-23). Everything saved before is only read.

    .venv/bin/python -m p1.fixed4dir_once                -> out/reports/layers/fixed4_direction/
    .venv/bin/python -m p1.fixed4dir_once sample OUT     every 15th play
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, fixed4 as F, fixed4an as A, fixed4an_run as N, fixed4dir as D, fixed4v2 as V, fixed4v3 as E, speedshared as H
from .common import load_config
from .fixed4dir_run import where
from .speed_explore import BLUE, INK, INK2, ORANGE, plt, save
from .together_run import SPEED_NOISE, allowed, tracking

SIDES, PHASES = ("games", "combine"), ("ends by the throw", "crosses it", "after it")
SLOW = ("no slow frame", "one", "2 to 4")
CHANGES = ("0.5x noise", "1x noise", "moved 1 frame")


def zero_of(t, k, x, y):
    return D.own_way(t["left"], t["defense"]) if t["data"] == "games" else D.first_way(k, x, y)


def w_play(a):
    """One play: exact angle of every piece, clean, noisy and moved by 1 frame, with the pieces' frames. Types come later, all at once."""
    t, nm = a; k, x, y = t["k"], t["x"], t["y"]; f = F.frames(k, x, y); z = zero_of(t, k, x, y); P = F.cut(f); o = {"clean": (P, D.angle(P, z))}
    for m in (.5, 1.): xn, yn = cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng([SPEED_NOISE, t["id"]])); Q = F.cut(F.frames(k, xn, yn)); o[f"{m:g}x noise"] = Q, D.angle(Q, zero_of(t, k, xn, yn))
    Q = F.cut(f, 1); o["moved 1 frame"] = Q, D.angle(Q, z); return o


def w_first(t):
    """One rep: its first direction and how sure it is."""
    z, short, one, turn = D.first_way(t["k"], t["x"], t["y"], True); P = F.cut(F.frames(t["k"], t["x"], t["y"])); fast = P[:, :, 2].mean(1) >= 6; b = np.abs(D.short_way(D.way(P[fast]) - z)); return {"rep": t["id"], "player": t["player"], "position": t["position"], "drill": t["drill"], "first_direction": z, "to_farthest_point": short, "from_first_yard": one, "turns_inside": turn, "uncertain": bool(one > 22.5), "fast part from it": np.median(b) if len(b) else np.nan}


def first_directions(pool, tr, tb, wk):
    """By drill: turning inside the first 2 yards, against the line over the first yard, marks; and the forties."""
    T = pd.DataFrame(pool.map(w_first, [t for t in tr if t["data"] == "combine"], chunksize=50)); T.to_parquet(wk / "first_directions.parquet", index=False); T = T[T.position != "LB"]; row = lambda n, d: {"drill": n, "reps": len(d), "players": d.player.nunique(), "never 2 yards": int(d.to_farthest_point.sum()), "turns over 22.5 inside, %": 100 * (d.turns_inside > 22.5).sum() / d.turns_inside.notna().sum(), "from the first yard, middle": d.from_first_yard.median(), "from the first yard, 90%": d.from_first_yard.quantile(.9), "uncertain, %": 100 * d.uncertain.mean()}
    O = pd.DataFrame([row("all", T), *[row(n, d) for n, d in T.groupby("drill")]]); O = pd.concat([O[:1], O[1:].sort_values("uncertain, %", ascending=False)]); O.to_csv(tb / "first_direction_by_drill.csv", index=False); f = T[(T.drill == "FORTY_YARD_DASH") & T["fast part from it"].notna()]; pd.DataFrame([{"forties": len(f), "middle angle to the fast part": f["fast part from it"].median(), "over 22.5 off, %": 100 * (f["fast part from it"] > 22.5).mean(), "over 67.5 off, %": 100 * (f["fast part from it"] > 67.5).mean()}]).to_csv(tb / "first_direction_forties.csv", index=False); print(O.round(1).to_string()); print(pd.read_csv(tb / "first_direction_forties.csv").round(1).to_string())


def touching(a, b, w, side):
    """% in the same group, and in the same or a touching one, with luck inside each side (then averaged by the sides' weights)."""
    n = D.GROUPS; near = D.gap_table() / D.STEP; O = []
    for s in np.unique(side): m = side == s; O.append((w[m].sum(), F.kept(a[m] - 1, b[m] - 1, w[m], near, 1.)))
    t = sum(v for v, _ in O); return {k: sum(v * q[k] for v, q in O) / t for k in O[0][1]} if n else None


def same(a, b, w, side, n):
    """% with the same label, and luck."""
    O = [(w[side == s].sum(), F.kept(a[side == s], b[side == s], w[side == s], np.zeros((n, n)), -1.)) for s in np.unique(side)]; t = sum(v for v, _ in O); return tuple(sum(v * q[k] for v, q in O) / t for k in ("same", "same_luck"))


def remade(rep, od, say):
    """The 18 types made again from the scaled pieces with round 3's splitting, against the saved ones."""
    P = pd.read_parquet(rep / "fixed4/pieces.parquet", columns=[*F.NAMES, "net_speed_change", "used", "weight"]); q = P.used.to_numpy(); sc, sn, C = N.references(rep / "fixed4", rep / "fixed4_v3"); X = F.stretched(E.scaled(P.loc[q, list(F.NAMES)].to_numpy(), P.net_speed_change.to_numpy()[q], sc, sn), E.weights("E")); M = V.make(X, P.weight.to_numpy()[q], 0, {.75: (.75, None)})[.75]
    s = np.load(rep / "fixed4_v3/types/E_0.75/averages.npz"); f = E.weights("E"); saved = s["scaled"][:, f > 0] * np.sqrt(f[f > 0]); return {"types": len(M), "largest difference, made again against round 3": float(np.abs(M - C).max()) if M.shape == C.shape else np.inf, "largest difference, saved averages against round 3": float(np.abs(saved - C[:, f > 0]).max())}


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od, sample = where(); tb, wk = od / "tables", od / "work"; tb.mkdir(exist_ok=True); wk.mkdir(exist_ok=True); rep = cfg["paths"]["out"] / "reports/layers"; ref = N.references(rep / "fixed4", rep / "fixed4_v3"); cores = max(os.cpu_count() - 4, 2)
    L = pd.read_parquet(rep / "fixed4/work/plays.parquet"); keep = np.arange(len(L)) % 15 == 0 if sample else np.ones(len(L), bool); of = np.repeat(keep, L.pieces); L = L[keep].reset_index(drop=True); u, r = allowed(cfg); u, r = u[u.unit_id.isin(L.id[L.data == "games"])], r[r.rep_id.isin(L.id[L.data == "combine"])]; tr = {(t["data"], t["id"]): t for t in tracking(cfg, u, r)}; tr = [tr[k] for k in zip(L.data, L.id)]; nm = cutnoise.noise_model(cfg)
    with Pool(cores) as pool: made = pool.apply_async(remade, (rep, od, None)); out = pool.map(w_play, [(t, nm) for t in tr], chunksize=50); first_directions(pool, tr, tb, wk); say("every play, clean, noisy and moved"); R = made.get()
    P = pd.read_parquet(rep / "fixed4/pieces.parquet")[of].reset_index(drop=True); K = {k: (np.concatenate([o[k][0] for o in out]), np.concatenate([o[k][1] for o in out])) for k in out[0]}; old = pd.read_parquet(rep / "fixed4_v3/types/E_0.75/piece_types.parquet").type.to_numpy(float, na_value=0).astype(int)[of]
    T = {k: N.typed(v[0], ref)[0] for k, v in K.items()}; R["pieces typed again"] = len(old); R["pieces with another type than round 3's"] = int((T["clean"] != old).sum()); ok18 = R["types"] == 18 and max(R["largest difference, made again against round 3"], R["largest difference, saved averages against round 3"]) < 1e-9 and not R["pieces with another type than round 3's"]; R["the 18 match"] = ok18; pd.DataFrame([R]).to_csv(tb / "same_18_types.csv", index=False); print(R); say("types")
    P["type"] = T["clean"]; still = P.is_still.to_numpy(); assert np.array_equal(still, T["clean"] == 0); a = np.where(still, np.nan, K["clean"][1]); P["angle"], P["group"] = a, D.group(a); P["name"] = D.name(P.type.to_numpy(), P.group.to_numpy()); P["none"] = ~still & (P.group == 0); side = (P.data == "combine").to_numpy(int); P["throw"] = np.where(side == 0, P.id.map(pd.Series((u.pass_fi - u.snap_fi).to_numpy(float), u.unit_id)), np.nan); P["phase"] = np.where((side == 0) & np.isfinite(P.throw), A.phase(P.first_frame.to_numpy(), P.last_frame.to_numpy(), P.throw.to_numpy()), -1)
    # ---- how many types
    M = P[(P.type > 0) & ~P.is_LB & ~P.none].reset_index(drop=True); w = H.weights(M.position.to_numpy(str), (M.data == "combine").to_numpy(int)); M["w"] = w; rows, cnt = [], []
    for s in SIDES: m = M[M.data == s]; g = m.groupby("name").agg(type=("type", "first"), group=("group", "first"), pieces=("name", "size"), players=("player", "nunique"), positions=("position", "nunique"), share=("w", "sum")).reset_index(); g["share"] *= 100 / g.share.sum(); g["tiny"] = g.players < 10; g = g.sort_values("share", ascending=False); cnt.append(g.assign(data=s)); rows.append({"data": s, "types with direction": len(g), "hold 90%": F.holding(g.share.to_numpy()), "largest, %": g.share.max(), "tiny": int(g.tiny.sum()), "pieces in tiny types": int(g.pieces[g.tiny].sum()), "18 types, hold 90%": F.holding(np.bincount(m.type, m.w)[1:]), "pieces": len(m), "pieces with no direction": int((P.none & (P.data == s)).sum())})
    C = pd.concat(cnt); C.to_csv(tb / "types_with_direction.csv", index=False); Y = pd.DataFrame(rows); Y.to_csv(tb / "how_many_types.csv", index=False); print(Y.to_string()); gs = pd.DataFrame([{"data": s, **{D.NAMES[g - 1]: 100 * M.w[(M.data == s) & (M.group == g)].sum() / M.w[M.data == s].sum() for g in range(1, 6)}} for s in SIDES]); gs.to_csv(tb / "group_shares.csv", index=False)
    # ---- noise and moving
    n1 = np.array([len(o["moved 1 frame"][0]) for o in out]); nn = L.pieces.to_numpy(); st = np.r_[0, np.cumsum(nn)][:-1]; row1 = np.repeat(st, n1) + np.arange(n1.sum()) - np.repeat(np.cumsum(n1) - n1, n1); S = []; slow = np.select([P.slow_frames == 0, P.slow_frames == 1], [0, 1], 2)
    for c in CHANGES:
        i = row1 if c == CHANGES[2] else np.arange(len(P)); t, g = T[c], D.group(K[c][1]); 
        if c != CHANGES[2]: Z = K[c][0]; t = np.where(t == 0, F.nearest(F.stretched(E.scaled(F.features(Z), F.beside(Z)["net_speed_change"], ref[0], ref[1]), E.weights("E")), ref[2])[0] + 1, t)
        q = (P.type.to_numpy()[i] > 0) & ~P.is_LB.to_numpy()[i] & (P.group.to_numpy()[i] > 0) & (g > 0) & (t > 0); i, t, g = i[q], t[q], g[q]; t0_, g0, sd = P.type.to_numpy()[i], P.group.to_numpy()[i], side[i]; pos = P.position.to_numpy(str)[i]; sl = slow[i]
        for name, m in (("all", sl >= 0), (SLOW[0], sl == 0), ("at most one", sl <= 1), (SLOW[1], sl == 1), (SLOW[2], sl == 2)):
            for where_, m2 in (("both", m), ("games", m & (sd == 0)), ("combine", m & (sd == 1))):
                ww = H.weights(pos[m2], sd[m2]); e = touching(g0[m2], g[m2], ww, sd[m2]); a1, a2 = same(t0_[m2] - 1, t[m2] - 1, ww, sd[m2], 18); b1, b2 = same((t0_[m2] - 1) * 5 + g0[m2] - 1, (t[m2] - 1) * 5 + g[m2] - 1, ww, sd[m2], 90); S.append({"change": c, "slow frames": name, "data": where_, "pieces": int(m2.sum()), "same type": a1, "luck, type": a2, "same type and group": b1, "luck, both": b2, "same group": e["same"], "luck, group": e["same_luck"], "same or touching group": e["close"], "luck, touching": e["close_luck"]})
    S = pd.DataFrame(S); S.to_csv(tb / "keeps_its_direction.csv", index=False); print(S[S.data == "both"].round(1).to_string()); q = S[(S.change == CHANGES[0]) & (S.data == "both") & S["slow frames"].isin([SLOW[0], "at most one"])]["same or touching group"]; stop = not ok18 or bool((q < 90).any()); print("STOP" if stop else "goes on", q.round(2).tolist())
    # ---- where the groups are
    def shares(m, by):
        z = m.groupby([by, "player", "group"]).size().unstack(fill_value=0).reindex(columns=range(1, 6), fill_value=0); z = z.div(z.sum(axis=1), axis=0); o = 100 * z.groupby(level=0).mean(); o.columns = D.NAMES; k = m.groupby(by).agg(pieces=("group", "size"), players=("player", "nunique")); return pd.concat([o, k], axis=1).rename_axis("which").reset_index()
    G = M[M.data == "games"]; W = G[(G.position == "WR") & (G.route != "")]; rt = W.groupby("route").player.nunique(); W = W[W.route.isin(rt.index[rt >= (5 if sample else 20)])]; O = [shares(G[G.phase == p], "position").assign(what="position", part=PHASES[p]) for p in (0, 2)] + [shares(W[W.phase == p], "route").assign(what="route", part=PHASES[p]) for p in (0, 2)] + [shares(M[M.data == "combine"], "position").assign(what="position", part="combine, from his first direction")]
    pd.concat(O)[["what", "part", "which", *D.NAMES, "pieces", "players"]].to_csv(tb / "groups_by_position_and_route.csv", index=False); say("shares"); P[["data", "id", "piece", "type", "angle", "group", "slow_frames", "phase"]].to_parquet(wk / "piece_directions.parquet", index=False); drawings(od, M, C, K["clean"][0], P, tr, L, sample); say("done")


def drawings(od, M, C, Z, P, tr, L, sample):
    """One page: 8 random pieces of the 12 most common types with direction, games and combine apart."""
    rng = np.random.default_rng(20261223); row = {k: i for i, k in enumerate(zip(P.data, P.id, P.piece))}; by = {(t["data"], t["id"]): t for t in tr}; fig = plt.figure(figsize=(17, 11)); blocks = fig.subfigures(1, 2)
    for b, s in zip(blocks, SIDES):
        ax = b.subplots(6, 4, height_ratios=(2, 1) * 3, gridspec_kw={"left": .06, "right": .99, "top": .9, "bottom": .05, "hspace": .5, "wspace": .25}); m = M[M.data == s]
        for j, c in enumerate(C[C.data == s].head(12).itertuples()):
            a, v = ax[2 * (j // 4), j % 4], ax[2 * (j // 4) + 1, j % 4]; q = m[m.name == c.name]; pl = rng.permutation(np.sort(q.player.unique()))[:8]
            for p in pl:
                i = q.index[q.player == p]; t = q.loc[rng.choice(i)]; f = Z[row[t.data, t.id, t.piece]]; T_ = by[t.data, t.id]; z = np.radians(zero_of(T_, T_["k"], T_["x"], T_["y"])); d = f[:, :2] - f[0, :2]; up = d @ [np.sin(z), np.cos(z)]; sd = d @ [np.cos(z), -np.sin(z)]; sd = sd * (-1 if sd[-1] < 0 else 1); a.plot(sd, up, "-", color=BLUE if s == "games" else ORANGE, lw=1.6, alpha=.75); v.plot(np.arange(5) / 10, f[:, 2], color=BLUE if s == "games" else ORANGE, lw=1.3, alpha=.75)
            a.plot(0, 0, "o", ms=5, mfc="white", mec=INK, zorder=5); a.set_title(f"{c.name}   {c.share:.1f}%", fontsize=11, loc="left", fontweight="bold"); a.set_xlim(-.8, 4.2); a.set_ylim(-2.2, 4.2) if s == "games" and c.group < 3 else a.set_ylim(-3.6, 2.8) if s == "games" else a.set_ylim(-3.2, 4.2); a.set_aspect("equal", "box"); v.set_ylim(0, 10); a.tick_params(labelsize=7); v.tick_params(labelsize=7)
            if j % 4 == 0: a.set_ylabel("yards"); v.set_ylabel("yd/s")
            if j > 7: v.set_xlabel("seconds")
        b.suptitle("Games: up = his own way" if s == "games" else "Combine: up = his first direction (first 2 yards)", fontsize=13, y=.985)
    fig.text(.5, .952, "The 12 most common types with direction, 8 random pieces each from 8 players. Path from one point (sideways always to the right), speed below. % = share of moving pieces", ha="center", fontsize=9.5, color=INK2); save(fig, od / "types_with_direction.png", 95)


if __name__ == "__main__":
    main()
