"""Phase 2: numbers of C8, C9, D11 and D13 worked out again with separate, slow code.    .venv/bin/python -m p1.phase2_moves_check"""
from . import speedtypes_run as R0  # noqa: F401

from collections import Counter

import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .splits import load_splits


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "phase2"); O = []; add = lambda n, d, tol: O.append({"check": n, "numbers": len(d), "wrong": int(np.sum(~(np.abs(d) <= tol))), "largest difference": float(np.max(np.abs(d)))}); P = pd.read_parquet(od / "pieces.parquet"); P["data"] = P.data.astype(str); F = pd.read_parquet(od / "frames.parquet", columns=["data", "id", "player", "position", "path_type", "speed_type", "angle_type", "layer4_type", "layer4_has_piece", "any_cut_off"]); F["data"] = F.data.astype(str); rng = np.random.default_rng(7); sp = load_splits(cfg).set_index("nfl_id").split
    # ---- players
    K = pd.read_parquet(od / "D13/cuts.parquet"); mark = set(pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play); who = set(K.player) | set(P[P.position != "LB"].player); add("test players used", np.array([int(str(sp[w]).startswith("test")) for w in who]), 0); add("marked plays used", np.array([int(i in mark) for i in K[K.data == "games"].id]), 0); add("LB used", np.array([int(p == "LB") for p in K.position]), 0)
    # ---- C8: a game-pair way: every two pieces of one player from different games, no halves
    B = pd.read_csv(od / "C8/between_players.csv").rename(columns={"between players, %": "share"}); q = B[(B.data == "games") & (B.version == "main") & (B.number != "average") & (B.pieces >= 300)].sample(12, random_state=5); d = []
    for r in q.itertuples():
        z = P[(P.data == "games") & (P.layer == r.layer) & (P.position == r.position) & (P.type == r.type) & ~P.cut_off].dropna(subset=[r.number]); v = z[r.number].to_numpy(float); v = v - v.mean(); num = den = 0.; W = n = 0.
        for _, i in z.assign(v=v).groupby("player"):
            x, g = i.v.to_numpy(), i.game_id.to_numpy(); m = g[:, None] != g[None]; k = m.sum()
            if k: w = len(x) / k; num += w * (np.outer(x, x) * m).sum(); den += len(x)
            W += ((x - x.mean()) ** 2).sum(); n += len(x) - 1
        b = num / den; d.append(r.share - 100 * b / (b + W / n))
    add("C8: share from pairs of pieces of different games instead of halves (within 4 points)", np.array(d), 4)
    # ---- C9
    T = pd.read_csv(od / "C9/other_types.csv"); q = T[(T.position != "all") & (T["rank"] <= 2)].sample(25, random_state=6); d, e = [], []
    for _, r in q.iterrows():
        f = F[(F.data == r.data) & (F.position == r.position) & F.layer4_has_piece]; f = f[~f.any_cut_off] if r.frames.startswith("no") else f; a, o = (f[f"{x}_type"].fillna(0).clip(lower=0).astype(int) for x in (r.layer, r["other layer"])); m = a == r.type; d.append(r["share, %"] - 100 * (o[m] == r["other type"]).mean()); play = (o == r["other type"]).groupby(f.id).mean(); e.append(r["shuffled, %"] - 100 * f.id[m].map(play).mean())
    add("C9: share of the other type", np.array(d), 1e-6); add("C9: the same, shuffled inside the play", np.array(e), 1e-3)
    # ---- D11: the shuffled number has an exact answer, na x nb / pieces
    Q = pd.read_csv(od / "D11/pairs.csv"); q = Q[(Q.moment == "all") & (Q.order == "finished") & (Q.layer != "speed")].sample(20, random_state=8); q = pd.concat([q, Q[(Q.moment == "all") & (Q.order == "finished") & (Q.layer == "speed")].sample(8, random_state=8)]); d, e = [], []
    for _, r in q.iterrows():
        z = P[(P.data == r.data) & (P.layer == r.layer) & (P.position == r.position) & ~P.cut_off].sort_values(["id", "piece"]); real = want = 0.; up = dict(zip(z.index, z.speed_end_speed > z.speed_start_speed))
        for _, g in z.groupby("id"):
            t = g.type.tolist(); real += sum((x, y) == (r["from"], r["to"]) for x, y in zip(t, t[1:])); m = len(t); c = Counter(t); a, b = r["from"], r["to"]
            if m < 2: continue
            if r.layer != "speed": want += c[a] * c[b] / m if a != b else c[a] * (c[a] - 1) / m
            else:
                u = [up[i] for i in g.index]; n = {s: sum(x == s for x in u) for s in (True, False)}; h = {s: Counter(x for x, y in zip(t, u) if y == s) for s in (True, False)}
                for x, y in zip(u, u[1:]): want += h[x][a] / n[x] * h[y][b] / n[y] if x != y else ((h[x][a] * h[x][b] if a != b else h[x][a] * (h[x][a] - 1)) / (n[x] * (n[x] - 1)))
        d.append(r.times - real); e.append((r.shuffled - want) / max(np.sqrt(want / 200), 1e-9))
    add("D11: how often the pair comes", np.array(d), 0); add("D11: shuffled average against the exact one, in standard errors (within 4)", np.array(e), 4)
    # ---- D13
    S = pd.read_parquet(od / "D13/per_play.parquet"); q = K.iloc[rng.choice(len(K), 400, replace=False)]; I = S.set_index(["data", "id", "version", "within"]).sort_index(); d = []
    for _, r in q.iterrows():
        for v in ("corner", "saved"):
            for w in (1, 2):
                L = sorted([(f, 0) for f in r[v]] + [(f, 1) for f in r.speed] + [(f, 2) for f in r.angle]); two = al = 0
                while L: s = L[0][0]; g = {l for f, l in L if f - s <= w}; L = [x for x in L if x[0] - s > w]; two += len(g) >= 2; al += len(g) == 3
                z = I.loc[(r.data, r.id, v, w)]; d += [z["two"] - two, z["all"] - al]
    add("D13: moments with 2 of 3 and with all 3 layers", np.array(d), 0)
    from . import together as G
    from .together_run import allowed, tracking
    u, c = allowed(cfg); u, c = u[u.pos_group != "LB"], c[c.pos_group != "LB"]; tr = tracking(cfg, u.sample(150, random_state=1), c.sample(50, random_state=1)); k = K.set_index(["data", "id"]); d = []
    for t in tr:
        L = G.path_layer(t["k"], t["x"], t["y"], G.settled()[0]); have = k.loc[(t["data"], t["id"])].corner
        for j, (a, b) in enumerate(zip(L["e"][:-2], L["e"][1:-1])): X = L["P"]; g = [np.linalg.norm(X[i] - X[a]) + np.linalg.norm(X[b] - X[i]) for i in range(a + 1, b)]; at = (a + 1 + int(np.argmax(np.round(g, 11)))) * L["h"]; f = next(i for i, y in enumerate(L["yards"]) if y >= at - 1e-6); d.append(have[j] - f)
    add("D13: corner frames, every point tried again", np.array(d), 0); M = pd.read_parquet(od / "D13/moves.parquet"); z = M.groupby(["data", "id", "version", "within"]).frames.sum().reset_index().merge(K[["data", "id", "n"]], on=["data", "id"]); add("D13: moves of a play add up to the play", (z.frames - z.n + 1).to_numpy(), 0)
    R = pd.DataFrame(O); R.to_csv(od / "checks_step4.csv", index=False); print(R.to_string()); print("ALL OK" if (R.wrong == 0).all() else "SOMETHING IS WRONG")


if __name__ == "__main__":
    main()
