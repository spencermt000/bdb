"""All three layers together: the tables of parts 1 and 2 from the saved plays, turns and path delays (LOG.md, 2026-12-23)."""
import json

import numpy as np
import pandas as pd

from . import together as G, turnv1 as V
from .turning_run import SIX, even

DRAWS, KINDS, SIDES = 1000, ("main", "start", "slow", "start and slow", "cut off by the end"), ("games", "combine")
KEYS = ("before", "during", "never", "unclear")
JUST = (30, 10)                                             # least turns and least players for a row on its own


def weights(d):
    """Positions equal inside games and inside combine (adds up to 1 on each side)."""
    k = (d.data + d.position).to_numpy().astype(str); w = even(k); s = d.data.to_numpy(); return w / pd.Series(w).groupby(s).transform("sum").to_numpy()


def draws(d, seed=7):
    """1,000 redraws of players inside position: rows x draws, how often each row's player is in. First column = everyone once."""
    u = d[["player", "position"]].drop_duplicates("player").sort_values("player"); rng = np.random.default_rng(seed); C = np.ones((len(u), DRAWS + 1), np.float32)
    for p in u.position.unique():
        i = np.flatnonzero(u.position == p); C[i, 1:] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), DRAWS).T
    return pd.Series(np.arange(len(u)), index=u.player), C


def shares(d, X, by_pos=True, dr=None):
    """Averages of the columns X (rows x values) under every redraw; by_pos: averages inside position first, then positions equal. -> draws x values."""
    ix, C = dr; pl = ix[d.player].to_numpy(); g = pd.factorize(d.position)[0] if by_pos else np.zeros(len(d), int); out = []
    for k in range(g.max() + 1):
        m = g == k; S = np.zeros((len(ix), X.shape[1] + 1)); np.add.at(S, pl[m], np.c_[X[m], np.ones(m.sum())]); z = C.T @ S
        with np.errstate(invalid="ignore", divide="ignore"): out.append(z[:, :-1] / z[:, -1:])
    if len(out) == 1: return out[0]
    return np.nanmean(out, 0)


rng_ = lambda v, f=1: f"{np.nanquantile(v[1:], .025):.{f}f} to {np.nanquantile(v[1:], .975):.{f}f}"


def group_rows(d, dr, by_pos=True, ch="chance"):
    """One row of numbers for a set of turns: share in each group, chance, difference with ranges."""
    R = np.eye(4)[d.group.to_numpy()] * 100; c = d[[f"{ch}{j}" for j in range(4)]].to_numpy(float); t = c.sum(1, keepdims=True); has = t[:, 0] > 0; c = 100 * np.divide(c, t, out=np.zeros_like(c), where=t > 0); r = shares(d, R, by_pos, dr); o = {"turns": len(d), "players": d.player.nunique()} | {f"{n}, %": r[0, j] for j, n in enumerate(KEYS)}
    if has.all(): e = shares(d, c, by_pos, dr); o |= {f"{n}, by chance, %": e[0, j] for j, n in enumerate(KEYS)} | {f"{n}, more than chance": r[0, j] - e[0, j] for j, n in enumerate(KEYS)} | {f"{n}, range": rng_(r[:, j] - e[:, j]) for j, n in enumerate(KEYS)}
    return o


def part1(od, wk):
    P = pd.read_parquet(wk / "plays.parquet"); P["position"] = P.position.astype(str); O, S, J = [], [], []; six = P[P.position != "LB"]; dr = draws(six)
    for w in SIDES:
        for p in ("all six", *SIX, "LB"):
            d = P[(P.data == w) & ((P.position == p) if p != "all six" else P.position.isin(SIX))]; mean = lambda c: d.groupby("position")[c].mean().mean(); mom = [f"real{j}" for j in range(1, 8)]; tot = d[mom].sum(axis=1); O.append({"data": w, "position": p, "plays": len(d), "seconds": (d.frames / 10).groupby(d.position).mean().mean(), **{f"{l} cuts": mean(f"cuts, {l}") for l in G.LAYERS}, "all cuts": sum(mean(f"cuts, {l}") for l in G.LAYERS), "different moments": tot.groupby(d.position).mean().mean(), "different moments, by chance": d[[f"random{j}" for j in range(1, 8)]].sum(axis=1).groupby(d.position).mean().mean()})
            row = {"data": w, "position": p}
            def split(kind, e):
                z = e[[f"{kind}{j}" for j in range(1, 8)]].groupby(e.position).sum(); z = z.div(z.sum(axis=1), axis=0).mean().to_numpy(); return np.r_[z[[0, 1, 3]].sum(), z[[2, 4, 5]].sum(), z[6], z] * 100
            r = {k: split(k, d) for k in ("real", "random", "moved", "corner", "corner_random")}; names = ("one layer", "two layers", "all three", "path only", "speed only", "path and speed", "angle only", "path and angle", "speed and angle"); S.append(row | {f"{n}, %": r["real"][i] for i, n in enumerate(names)} | {f"{n}, by chance, %": r["random"][i] for i, n in enumerate(names)})
            J += [row | {"set": t} | {n: r[k][i] for i, n in enumerate(names)} for t, k in (("real", "real"), ("chance", "random"), ("chance, spacing kept", "moved"), ("path cuts moved back to their corner", "corner"), ("chance for that", "corner_random"))]
    # ranges for the totals
    B = []
    for w in SIDES:
        d = six[six.data == w]; ix, C = dr; pl = ix[d.player].to_numpy(); acc = {k: [] for k in ("real", "random", "corner")}
        for p in SIX:
            m = (d.position == p).to_numpy()
            for k in acc: X = np.zeros((len(ix), 7)); np.add.at(X, pl[m], d.loc[m, [f"{k}{j}" for j in range(1, 8)]].to_numpy(float)); z = C.T @ X; acc[k].append(z / z.sum(1, keepdims=True))
        z = {k: 100 * np.nanmean(v, 0) for k, v in acc.items()}
        for n, i in (("one layer", [0, 1, 3]), ("two layers", [2, 4, 5]), ("all three", [6]), ("path and speed", [2]), ("path and angle", [4]), ("speed and angle", [5])): a, b, c = (z[k][:, i].sum(1) for k in acc); B.append({"data": w, "moments cut by": n, "real, %": a[0], "chance, %": b[0], "difference": a[0] - b[0], "range": rng_(a - b), "path cuts at their corner, %": c[0], "difference from chance": c[0] - b[0], "its range": rng_(c - b)})
    for t, n in ((O, "1_cuts_per_play"), (S, "1_shared_moments"), (J, "1_shared_moments_all_ways"), (B, "1_shared_moments_ranges")): pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.3f")
    # each layer's cuts near another layer's
    return pd.DataFrame(O), pd.DataFrame(B)


def load_turns(wk):
    T = pd.read_parquet(wk / "turns.parquet"); T["position"] = T.position.astype(str); T["kind"] = np.select([T.cut_off, T.start & T.slow, T.start, T.slow], KINDS[:0:-1][:1] + (KINDS[3], KINDS[1], KINDS[2]), KINDS[0]); f = lambda a, b: (T[a] - T[b]) / 10; ok = T.group < 2
    for n, a in (("slowing_starts", "slowing starts"), ("lowest", "lowest"), ("speeds_up", "speeds up")): x = T[n].where(ok & (T[n] >= 0)); T[f"{a}, s after the start"] = (x - T.first_frame) / 10; T[f"{a}, s after the end"] = (x - T.last_frame) / 10
    T["sub"] = np.select([(T.group == 0) & (T.lowest <= T.first_frame + G.SAME), T.group == 0, (T.group == 1) & (T.slowing_starts <= T.first_frame + G.SAME), T.group == 1, (T.group == 2) & T.ended_before], ["before, lowest at the start", "before, lowest later", "during, starts with the turn", "during, starts later", "never, but a slowdown ended up to 1 s before"], np.where(T.group == 2, "never, nothing in the second before", "can't tell")); return T


def cells(T):
    ea, ma, es, ms = V.lines((300., 2500.)); f = lambda e, i: f"{e[i]:.0f} to {e[i + 1]:.0f}"; return [f(ea, i) + "°" for i in range(len(ea) - 1)], [f(es, i) + "°/s" for i in range(len(es) - 1)]


def part2(od, wk):
    T = load_turns(wk); rows, cols = cells(T); out = {}; save = lambda t, n: (out.__setitem__(n, pd.DataFrame(t)), out[n].to_csv(od / f"2_{n}.csv", index=False, float_format="%.3f")); six = T[T.position != "LB"]; dr = draws(six); M = six[six.kind == "main"]; assert (M[[f"chance{j}" for j in range(4)]].sum(axis=1) > 0).all()
    save([{"data": w, "turns that are": k} | group_rows(d, dr) for w in SIDES for k in KINDS for d in [six[(six.data == w) & (six.kind == k)]]] + [{"data": w, "turns that are": "main, LB only"} | group_rows(d, draws(d)) for w in SIDES for d in [T[(T.data == w) & (T.kind == "main") & (T.position == "LB")]] if len(d)], "groups")
    grid = lambda q, by: [dict(zip(by, k if isinstance(k, tuple) else (k,))) | {"amount turned": rows[r], "speed of turning": cols[c], "row": r, "column": c} | group_rows(d, dr, False) for (*k_, r, c), d in q.groupby([*by, "row", "column"]) for k in [tuple(k_)]]
    save(grid(M, ["data"]), "by_size_and_speed"); save(grid(M, ["data", "position"]), "by_position"); save(grid(six[six.kind != "main"], ["data", "kind"]), "by_size_and_speed_other_turns")
    E_ = M[M[[f"same_speed{j}" for j in range(4)]].sum(axis=1) > 0]; save([{"data": w, "speed of turning": cols[c] if c >= 0 else "all", "turns with no such place, %": 100 * (1 - len(d) / max(n, 1))} | group_rows(d, dr, c < 0, "same_speed") for w in SIDES for c in (-1, *range(6)) for d in [E_[(E_.data == w) & ((E_.column == c) | (c < 0))]] for n in [((M.data == w) & ((M.column == c) | (c < 0))).sum()] if len(d) >= JUST[0]], "same_speed_chance")
    W = M[(M.position == "WR") & (M.route != "") & (M.route != "NONE") & np.isfinite(M.throw)]; early = W[W.last_frame <= W["throw"]]; save(grid(early, ["route"]), "by_route"); save(grid(M[M.data == "combine"], ["drill"]), "by_drill")
    # same mix of turns: every row's own mix of squares, but the average share of each square
    def fair(q, by, base):
        k = ["row", "column"]; z = np.eye(4)[base.group.to_numpy()] * 100; m = pd.DataFrame(z, columns=KEYS, index=base.index).groupby([base.row, base.column]).mean(); O = []
        for g, d in q.groupby(by):
            if len(d) < JUST[0] or d.player.nunique() < JUST[1]: continue
            e = m.reindex(pd.MultiIndex.from_frame(d[k])).to_numpy(); r = shares(d, np.eye(4)[d.group.to_numpy()] * 100, False, dr); x = shares(d, e, False, dr); O.append({"group of turns": g, "turns": len(d), "players": d.player.nunique()} | {f"{n}, %": r[0, j] for j, n in enumerate(KEYS)} | {f"{n}, against the same sizes and speeds": r[0, j] - x[0, j] for j, n in enumerate(KEYS)} | {f"{n}, range": rng_(r[:, j] - x[:, j]) for j, n in enumerate(KEYS)})
        return O
    for w in SIDES: q = M[M.data == w]; save(fair(q, "position", q), f"position_same_mix_{w}")
    save(fair(early, "route", early), "route_same_mix"); q = M[M.data == "combine"]; save(fair(q, "drill", q), "drill_same_mix")
    # when, and how fast
    O = []; val = [c for c in M.columns if ", s after the" in c] + ["speed_in", "speed_low", "speed_out"]
    for (w, r, c), d in M.groupby(["data", "row", "column"]):
        for g in range(4):
            e = d[d.group == g]
            if len(e): O.append({"data": w, "amount turned": rows[r], "speed of turning": cols[c], "row": r, "column": c, "group": G.GROUPS[g], "turns": len(e), "turn lasts, s: middle": e.frames.median() / 10} | {v: e[v].median() for v in val} | {f"{v}, from": e[v].quantile(.25) for v in val} | {f"{v}, to": e[v].quantile(.75) for v in val} | {"drop, yd/s: middle": e["drop"].median(), "lowest before the turn, %": 100 * (e.lowest < e.first_frame - G.SAME).mean() if g < 2 else np.nan, "lowest within the turn, %": 100 * ((e.lowest >= e.first_frame - G.SAME) & (e.lowest <= e.last_frame + G.SAME)).mean() if g < 2 else np.nan, "lowest after the turn, %": 100 * (e.lowest > e.last_frame + G.SAME).mean() if g < 2 else np.nan})
    save(O, "when_and_speed"); X = pd.get_dummies(M["sub"]).astype(float) * 100; O = []
    for w in SIDES: m = (M.data == w).to_numpy(); r = shares(M[m], X[m].to_numpy(), True, dr); O += [{"data": w, "kind of turn": n, "share, %": r[0, j], "range": rng_(r[:, j])} for j, n in enumerate(X.columns)]
    save(O, "finer_groups")
    # where the lowest speed falls
    B = M[M.group < 2]; Z = np.c_[B.lowest < B.first_frame - G.SAME, np.abs(B.lowest - B.first_frame) <= G.SAME, (B.lowest > B.first_frame + G.SAME) & (B.lowest < B.last_frame - G.SAME), (B.lowest > B.first_frame + G.SAME) & (np.abs(B.lowest - B.last_frame) <= G.SAME), B.lowest > B.last_frame + G.SAME] * 100.; O = []
    for (w, g), i in B.reset_index(drop=True).groupby(["data", "group"]).groups.items(): r = shares(B.iloc[i], Z[i], True, dr); O.append({"data": w, "group": G.GROUPS[g], "turns": len(i)} | dict(zip(("over 0.2 s before the turn, %", "at its start, %", "inside it, %", "at its end, %", "after it, %"), r[0])))
    save(O, "where_lowest")
    # noise
    N = M.assign(lost=~(M.noisy_amount >= G.TURN)); O = []
    def keeps(d, name):
        f = d[~d.lost]; w = weights(f); p = np.array([w[(f.group == j).to_numpy()].sum() for j in range(4)]) / w.sum(); q = np.array([w[(f.noisy_group == j).to_numpy()].sum() for j in range(4)]) / w.sum(); k = shares(f, (f.group == f.noisy_group).to_numpy()[:, None] * 100., True, dr); return name | {"turns": len(d), "no longer 30° or more, %": 100 * np.average(d.lost, weights=weights(d)), "keeps its group, %": k[0, 0], "range": rng_(k[:, 0]), "by luck, %": 100 * (p * q).sum()} | {f"{n} keeps, %": 100 * np.average(f.noisy_group[f.group == j] == j, weights=weights(f[f.group == j])) if (f.group == j).any() else np.nan for j, n in enumerate(KEYS)}
    for w in SIDES: d = N[N.data == w]; O.append(keeps(d, {"data": w, "speed of turning": "all"})); O += [keeps(z, {"data": w, "speed of turning": cols[c]}) for c, z in d.groupby("column") if len(z) >= 30]
    save(O, "noise"); f = N[~N.lost]; save([{"data": w, "group": G.GROUPS[g], **{G.GROUPS[j]: 100 * (z.noisy_group == j).mean() for j in range(4)}} for (w, g), z in f.groupby(["data", "group"])], "noise_moves")
    # smoothing
    O = []
    for (w, c), d in [*M.groupby(["data", "column"]), *(((x, -1), z) for x, z in M.groupby("data"))]:
        s = d[d.group < 2]; O.append({"data": w, "speed of turning": cols[c] if c >= 0 else "all", "turns": len(d), "made-up turn gets a slowdown, speed going in, %": 100 * (d.fake_group < 2).mean(), "with the faster speed, %": 100 * (d.fake_group_fast < 2).mean(), "made-up drop, faster speed, yd/s: middle": d.fake_drop_fast.median(), "real drop, yd/s: middle": s["drop"].median(), "real slowdowns more than smoothing, %": 100 * (s["drop"] >= s.fake_drop_fast + G.DROP).mean(), "before, of those": 100 * (s[s["drop"] >= s.fake_drop_fast + G.DROP].group == 0).mean(), "before, of all slowdowns": 100 * (s.group == 0).mean()})
    save(O, "smoothing")
    # path delay
    L = pd.read_parquet(wk / "path_delay.parquet"); L = L[L.position != "LB"]; O = []
    for (w, p), d in [*L.groupby(["data", "position"]), *(((x, "all six"), z) for x, z in L.groupby("data"))]: e = weights(d); q = lambda c: np.quantile(d[c], (.1, .25, .5, .75, .9), weights=e, method="inverted_cdf"); O.append({"data": w, "position": p, "path cuts": len(d)} | {f"{n}: {k}": v for n, c in (("yards", "yards"), ("seconds", "seconds")) for k, v in zip(("10%", "25%", "middle", "75%", "90%"), q(c))} | {"over 0.2 s, %": 100 * np.average(d.seconds > .2 + 1e-9, weights=e)})
    save(O, "path_delay"); O = []
    for (w, r, c), d in M.groupby(["data", "row", "column"]): e = d.path_cut_after_start; O.append({"data": w, "amount turned": rows[r], "speed of turning": cols[c], "turns": len(d), "a path cut inside the turn or up to 0.5 s after, %": 100 * (d.path_cut_after_end <= 5).mean() if len(d) else np.nan, "no path cut later in the play, %": 100 * e.isna().mean(), "start of the turn to the next path cut, s: middle": e.median() / 10, "end of the turn to the next path cut, s: middle": d.path_cut_after_end.median() / 10})
    save(O, "path_cut_after_turn")
    facts = {"main turns": len(M), "WR turns by the throw": len(early), "WR turns still going or later than the throw": len(W) - len(early), "of them, still going at the throw": int(((W.first_frame < W["throw"]) & (W.last_frame > W["throw"])).sum()), "more than one usable slowdown, %": 100 * (M.usable > 1).mean(), "another group with the last one, %": 100 * (M.group != M.group_last).mean(), "places in the play: middle": float(np.median(M[[f"chance{j}" for j in range(4)]].sum(axis=1))), "slowed turns that never speed up again by 0.4, %": {w: 100 * float((M[(M.data == w) & (M.group < 2)].speeds_up < 0).mean()) for w in SIDES}}
    (od / "2_facts.json").write_text(json.dumps(facts, indent=1)); return T, M, out, facts


def tables(od, say):
    wk = od / "work"; a, b = part1(od, wk); say("part 1"); T, M, out, facts = part2(od, wk); say("part 2"); return a, b, T, M, out, facts
