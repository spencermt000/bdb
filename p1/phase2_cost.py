"""Phase 2, D12: what a change of type costs (PHASE2.md, LOG.md 2026-12-24).

    .venv/bin/python -m p1.phase2_cost            -> out/reports/phase2/D12
    .venv/bin/python -m p1.phase2_cost sample     1 play in 40, only the time"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import phase2_inside as I, together as G, together4 as T4
from .common import load_config, out_dir
from .together_run import allowed, tracking

LAYERS, SIDES, POSITIONS = I.LAYERS, I.SIDES, I.POSITIONS
BEFORE, AFTER, LONGEST, SEED, DRAWS = 5, 10, 20, 20261224, 1000
COST = ["speed lost, yd/s", "frames to recover", "never recovers, %", "layer 4 types passed", "dip, %", "amount turned, degrees", "direction change, degrees"]
OWN = {"path": (), "speed": (0, 1, 2), "angle": (5, 6), "layer4": (3, 4)}
BLOCKS = ((0, 3, 4, 5, 6), (1, 2))                          # numbers that are blank together
PAIR_PLAYERS, PAIR_CUTS, HERE, EACH, LEAST = 20, 100, 10, 5, 10


# ---------------------------------------------------------------- the cost at every frame of a play
def costs(v, turned, amount, types, dips):
    """v: speed; turned: running total of direction; amount: degrees turned in each move; types: layer 4 type per frame (-1 = none); dips: per frame. -> frames x numbers + the speed going in, blank without a whole window."""
    n = len(v); E = np.full((n, len(COST) + 1), np.nan)
    for c in range(BEFORE, n - AFTER):
        a, b = c - BEFORE, c + AFTER; w = v[c:b + 1]; t = types[a:b + 1]; r = turned[b] - turned[a]; E[c] = (v[a] - w.min(), *recover(v, c), len(np.unique(t[t >= 0])), 100. * dips[a:b + 1].any(), amount[a:b].sum(), abs((r + 180) % 360 - 180), v[a])
    return E


def recover(v, c):
    """Frames from the cut until he is back at 90% of the speed before it, and 100 if he isn't within LONGEST."""
    line = .9 * v[c - BEFORE]; low = np.flatnonzero(v[c:c + AFTER + 1] < line)
    if not len(low): return 0., 0.
    back = np.flatnonzero(v[c + low[0]:c + LONGEST + 1] >= line)
    if len(back): return float(low[0] + back[0]), 0.
    return (float(LONGEST), 100.) if c + LONGEST < len(v) else (np.nan, np.nan)


def w_play(a):
    t, (sf, sl, sm), (lf, ll, lt, ld) = a; v = G.speed_layer(t["k"], t["x"], t["y"])[0]; _, h, *_, r = G.angle_layer(t["k"], t["x"], t["y"]); n = len(v); R = np.zeros(n); R[h:h + len(r)] = r
    if not len(r): R[:] = np.nan
    amount, types, dips = np.zeros(n), np.full(n, -1), np.zeros(n, bool)
    for f, l, m in zip(sf, sl, sm): amount[f:l] = m / max(l - f, 1)
    for f, l, k, d in zip(lf, ll, lt, ld): types[f:l + 1] = k; dips[f:l + 1] = d
    return costs(v, R, amount, types, dips)


# ---------------------------------------------------------------- the cuts
def changes(P):
    """Every cut where the type changes. P: pieces in order."""
    n = P.shift(-1); ok = (n.id == P.id) & (n.layer == P.layer) & (n.data == P.data) & (n.type != P.type); return P[ok].assign(to=n.type[ok].astype(int), frame=n.first_frame[ok].astype(int), cut_off=P.cut_off[ok] | n.cut_off[ok].astype(bool)).rename(columns={"type": "from"}).drop(columns=["first_frame", "last_frame"]).reset_index(drop=True)


def same_clock(play, frame, group, who, n, rng, draws=5):
    """For every cut `draws` other plays (another player, same group) that are long enough. -> cuts x draws, -1 = none."""
    out = np.full((len(play), draws), -1); by = {g: np.flatnonzero(group == g) for g in np.unique(group)}
    for g, q in by.items():
        i = np.flatnonzero(group[play] == g)
        for d in range(draws):
            left = i
            for _ in range(30):
                if not len(left): break
                c = rng.choice(q, len(left)); ok = (who[c] != who[play[left]]) & (n[c] > frame[left] + AFTER); out[left[ok], d] = c[ok]; left = left[~ok]
    return out


def usual(V, group, player, least=HERE):
    """V minus the average of its group, column by column over what isn't blank. Groups under `least` players: blank."""
    g = np.unique(group, return_inverse=True)[1]; k = np.bincount(np.unique(np.c_[g, player], axis=0)[:, 0], minlength=g.max() + 1); out = np.full(V.shape, np.nan)
    for j in range(V.shape[1]): ok = np.isfinite(V[:, j]); m = np.bincount(g[ok], V[ok, j], len(k)) / np.maximum(np.bincount(g[ok], minlength=len(k)), 1); out[ok, j] = V[ok, j] - m[g[ok]]
    out[k[g] < least] = np.nan; return out


def without_speed(V, s, group):
    """V (already minus its group's average) minus the straight line on the speed going in, per group."""
    g = np.unique(group, return_inverse=True)[1]; n = g.max() + 1; out = V.copy()
    for j in range(V.shape[1]):
        ok = np.isfinite(V[:, j]) & np.isfinite(s); m = np.maximum(np.bincount(g[ok], minlength=n), 1); x = s - (np.bincount(g[ok], s[ok], n) / m)[g]; var = np.bincount(g[ok], x[ok] ** 2, n); b = np.bincount(g[ok], x[ok] * V[ok, j], n) / np.where(var > 1e-9, var, np.inf); out[:, j] = V[:, j] - b[g] * x
    return out


# ---------------------------------------------------------------- jobs
def traded(who, unit, rng):
    """Whole units (games, reps) handed to random players."""
    k, i = np.unique(np.c_[who, unit], axis=0, return_inverse=True); return np.unique(rng.permutation(k[:, 0])[i.ravel()], return_inverse=True)[1]


def halves(Z, who, unit, D, rng, runs=10):
    """Correlation over players between their averages in two halves of their units, `EACH` cuts or more in both. -> draws x numbers, players."""
    n = D.shape[1]; out, k = [], []
    for _ in range(runs):
        h = I.deal(who, unit, rng); N = [np.bincount(who[h == j], minlength=n) for j in (0, 1)]; ok = (N[0] >= EACH) & (N[1] >= EACH); k.append(ok.sum())
        if ok.sum() < LEAST: continue
        a, b = (np.stack([np.bincount(who[h == j], c[h == j], n) for c in Z.T], 1)[ok] / N[j][ok][:, None] for j in (0, 1)); out.append(corr(a, b, D[:, ok]))
    return (np.nanmean(out, 0) if out else np.full((len(D), Z.shape[1]), np.nan)), float(np.mean(k))


def corr(a, b, D):
    """Correlation per column over players drawn as often as in D."""
    n = np.maximum(D.sum(1), 1)[:, None]; ma, mb = D @ a / n, D @ b / n; va, vb = D @ a ** 2 / n - ma ** 2, D @ b ** 2 / n - mb ** 2; w = va * vb; return np.where(w > 1e-18, (D @ (a * b) / n - ma * mb) / np.sqrt(np.where(w > 1e-18, w, 1)), np.nan)


def w_player(a):
    """One layer at one position, one version of the numbers. -> shares and halves over draws."""
    key, Z, who, unit, seed, D0 = a; rng = np.random.default_rng(seed); O = []
    for cols in BLOCKS:
        ok = np.isfinite(Z[:, cols]).all(1); w, i = np.unique(who[ok], return_inverse=True)
        if len(w) < PAIR_PLAYERS or ok.sum() < PAIR_CUTS: continue
        u = unit[ok]; i = traded(i, u, rng) if key[3] == "players shuffled" else i; D = np.r_[np.ones((1, i.max() + 1)), rng.multinomial(i.max() + 1, np.full(i.max() + 1, 1 / (i.max() + 1)), D0)].astype(float); s = I.shares(Z[ok][:, cols], i, u, D, rng); c, k = halves(Z[ok][:, cols], i, u, D, rng)
        for j, q in enumerate(cols): O.append((key, q, s[:, j], c[:, j], len(w), int(ok.sum()), k, float(np.median(np.bincount(i)))))
    return O


def w_pair(a):
    """One pair over its positions: between-player share against 200 shuffles of the players."""
    key, Z, who, unit, seed = a; rng = np.random.default_rng(seed); O = []
    for cols in BLOCKS:
        ok = np.isfinite(Z[:, cols]).all(1); w, i = np.unique(who[ok], return_inverse=True)
        if len(w) < PAIR_PLAYERS or ok.sum() < PAIR_CUTS: continue
        z, u = Z[ok][:, cols], unit[ok]; f = lambda p: I.shares(z, p, u, np.ones((1, p.max() + 1)), rng, 4)[0]; real = f(i); luck = np.array([f(shuffle_inside(i, u, key[4][ok], rng)) for _ in range(200)]); anyone = float((luck > np.quantile(luck, .975, 0)).any(1).mean())
        for j, q in enumerate(cols): O.append({"data": key[0], "layer": key[1], "from": key[2], "to": key[3], "number": COST[q], "own layer": q in OWN[key[1]], "between players, %": 100 * real[j], "97.5% of shuffles": 100 * np.quantile(luck[:, j], .975), "above luck": bool(real[j] > np.quantile(luck[:, j], .975)), "any of the block by luck": anyone, "players": len(w), "cuts": int(ok.sum())})
    return O


def shuffle_inside(who, unit, pos, rng):
    """Units trade players inside positions."""
    k, f, i = np.unique(np.c_[who, unit], axis=0, return_index=True, return_inverse=True); p = pos[f]; new = k[:, 0].copy()
    for q in np.unique(p): m = p == q; new[m] = rng.permutation(new[m])
    return np.unique(new[i.ravel()], return_inverse=True)[1]


# ---------------------------------------------------------------- tables
def usual_table(C, V, L, K):
    """Per pair and position: the usual cost, next to random frames (L) and the same clock (K)."""
    O = []
    for (s, l, a, b), q in C.groupby(["data", "layer", "from", "to"]):
        R = []
        for p, z in q.groupby("position"):
            i = z.index.to_numpy(); w, j = np.unique(z.player, return_inverse=True)
            if len(w) < HERE: continue
            D = np.random.default_rng(SEED).multinomial(len(w), np.full(len(w), 1 / len(w)), DRAWS).astype(float)
            for c, name in enumerate(COST):
                x = V[i, c]; ok = np.isfinite(x)
                if not ok.any(): continue
                S, N = np.bincount(j[ok], x[ok], len(w)), np.bincount(j[ok], minlength=len(w)); d = (D @ S) / np.maximum(D @ N, 1); R.append((c, p, len(w), len(i), x[ok].mean(), *np.quantile(x[ok], (.5, .1, .9)), np.nanmean(L[i, c]), np.nanmean(K[i, c]) if np.isfinite(K[i, c]).any() else np.nan, d, int((~ok).sum())))
        for c, name in enumerate(COST):
            r = [x for x in R if x[0] == c]; base = {"data": s, "layer": l, "from": a, "to": b, "number": name, "own layer": c in OWN[l]}; row = lambda p, w, n, x, d, m: O.append({**base, "position": p, "players": w, "cuts": n, "average": x[0], "low": np.quantile(d, .025), "high": np.quantile(d, .975), "middle": x[1], "10%": x[2], "90%": x[3], "random frames": x[4], "same clock": x[5], "blank": m})
            if not r: continue
            for x in r: row(x[1], x[2], x[3], x[4:10], x[10], x[11])
            row("all", sum(x[2] for x in r), sum(x[3] for x in r), np.mean([x[4:10] for x in r], 0), np.mean([x[10] for x in r], 0), sum(x[11] for x in r))
    return pd.DataFrame(O)


def over_positions(R):
    """Shares and halves per position -> rows, with all positions equal."""
    O = []; by = {}
    for r in R:
        for k, q, s, c, n, m, h, md in r: by.setdefault((k[0], k[1], k[3], q), []).append((k[2], s, c, n, m, h, md))
    for (s, l, v, q), L in by.items():
        base = {"data": s, "layer": l, "version": v, "number": COST[q], "own layer": q in OWN[l]}; ps = sorted({x[0] for x in L}); M = {p: [np.mean([x[1] for x in L if x[0] == p], 0), np.nanmean([x[2] for x in L if x[0] == p], 0) if any(np.isfinite(x[2][0]) for x in L if x[0] == p) else np.full(DRAWS + 1, np.nan), *next(x[3:] for x in L if x[0] == p)] for p in ps}
        def row(p, a, b, n, m, h, md): f = lambda z, k: (k * z[0], *(k * np.nanquantile(z[1:], (.025, .975)))) if np.isfinite(z[0]) else (np.nan,) * 3; x, y = f(a, 100), f(b, 1); O.append({**base, "position": p, "players": n, "cuts": m, "middle number of cuts per player": md, "between players, %": x[0], "low": x[1], "high": x[2], "halves, correlation": y[0], "halves, low": y[1], "halves, high": y[2], "players in halves": h})
        for p in ps: row(p, *M[p])
        c = [M[p][1] for p in ps if np.isfinite(M[p][1][0])]; row("all", np.mean([M[p][0] for p in ps], 0), np.mean(c, 0) if c else np.full(DRAWS + 1, np.nan), sum(M[p][2] for p in ps), sum(M[p][3] for p in ps), sum(M[p][4] for p in ps), float(np.median([M[p][5] for p in ps])))
    return pd.DataFrame(O)


def two_sides(C, Z, rng):
    """Do players who pay less in games pay less in the combine on the same pairs? Two rules: 5 cuts of a pair on both sides, or 5 over all shared pairs."""
    O, X = [], []
    for l in LAYERS:
        q = C[C.layer == l]
        for c, name in enumerate(COST):
            z = q.assign(v=Z[q.index, c]).dropna(subset=["v"]); t = z.groupby(["data", "player", "position", "from", "to"]).v.agg(["mean", "size"]).unstack(0).reindex(columns=pd.MultiIndex.from_product([["mean", "size"], SIDES])).dropna()
            for rule in ("5 cuts of the pair on both sides", "5 cuts over all shared pairs"):
                w = t[(t["size"] >= EACH).all(axis=1)] if rule[7:9] == "of" else t
                if not len(w): O.append({"layer": l, "number": name, "own layer": c in OWN[l], "rule": rule, "players": 0}); continue
                n = np.minimum(w["size", "games"], w["size", "combine"]); u = pd.DataFrame({"g": w["mean", "games"] * n, "c": w["mean", "combine"] * n, "n": n}).groupby(level=["player", "position"]).sum(); u = u[u.n >= EACH]; k = u.groupby(level="position").n.transform("size"); u = u[k >= 3]
                base = {"layer": l, "number": name, "own layer": c in OWN[l], "rule": rule, "players": len(u), "kinds of pairs": w.groupby(level=["from", "to"]).ngroups}
                if len(u) < LEAST: O.append(base); continue
                a, b = u.g / u.n, u.c / u.n; p = u.index.get_level_values("position").to_numpy(str); mid = lambda x: (x - x.groupby(p).transform("mean")).to_numpy()[:, None]; a, b = mid(a), mid(b); D = T4.redraws(p, DRAWS, SEED); r = corr(a, b, D)[:, 0]; luck = [corr(a, b[np.lexsort((rng.random(len(p)), p))][np.argsort(np.argsort(p, kind="stable"), kind="stable")], D[:1])[0, 0] for _ in range(1000)]; O.append({**base, "correlation": r[0], "low": np.nanquantile(r[1:], .025), "high": np.nanquantile(r[1:], .975), "luck, 95% under": np.nanquantile(np.abs(luck), .95)})
                if rule[7:9] == "of": X += [{"layer": l, "number": name, "player": i[0], "position": i[1], "games": x[0], "combine": y[0], "cuts": int(m)} for i, x, y, m in zip(u.index, a, b, u.n)]
    return pd.DataFrame(O), pd.DataFrame(X)


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); small = "sample" in sys.argv; od = out_dir(cfg, "reports", "phase2", "D12"); rng = np.random.default_rng(SEED); u, r = allowed(cfg); u, r = u[u.pos_group != "LB"], r[r.pos_group != "LB"]
    if small: global PAIR_PLAYERS, PAIR_CUTS, HERE; u, r = u[::40], r[::40]
    tr = tracking(cfg, u, r); key = [(t["data"], t["id"]) for t in tr]; at = {k: i for i, k in enumerate(key)}; say(f"{len(tr):,} plays and reps")
    P = pd.read_parquet(od.parent / "pieces.parquet", columns=["data", "id", "player", "position", "layer", "piece", "first_frame", "last_frame", "type", "cut_off", "angle_amount_turned", "layer4_is_dip", "game_id", "lined_up_position", "drill_merged"]); P["data"], P["layer"], P["position"] = (P[c].astype(str) for c in ("data", "layer", "position")); P = P[P.position != "LB"]
    P["play"] = pd.MultiIndex.from_frame(P[["data", "id"]]).map(at); P = P.dropna(subset=["play"]); P["play"] = P.play.astype(int); P = P.sort_values(["layer", "play", "piece"], kind="stable").reset_index(drop=True); none = (np.zeros(0, int),) * 4
    S = {k: (q.first_frame.to_numpy(), q.last_frame.to_numpy(), q.angle_amount_turned.to_numpy(float)) for k, q in P[P.layer == "angle"].groupby("play")}; F = {k: (q.first_frame.to_numpy(), q.last_frame.to_numpy(), q.type.to_numpy(), q.layer4_is_dip.fillna(False).to_numpy(bool)) for k, q in P[P.layer == "layer4"].groupby("play")}; say("pieces")
    with Pool(8) as pool: E = pool.map(w_play, [(t, S.get(i, none[:3]), F.get(i, none)) for i, t in enumerate(tr)], chunksize=50)
    say("cost at every frame"); n = np.array([len(e) for e in E]); start = np.r_[0, np.cumsum(n)[:-1]]; M = np.array([np.nanmean(e, 0) if len(e) > BEFORE + AFTER else np.full(len(COST) + 1, np.nan) for e in E]); E = np.concatenate(E); C = changes(P.drop(columns=["angle_amount_turned", "layer4_is_dip"])); C["whole"] = (C.frame >= BEFORE) & (C.frame + AFTER < n[C.play])
    A = C.groupby(["data", "layer", "position"]).agg(changes=("id", "size"), cut_off=("cut_off", "sum"), no_window=("whole", lambda x: (~x & ~C.cut_off[x.index]).sum())); C = C[~C.cut_off & C.whole].reset_index(drop=True); g = C.groupby(["data", "layer", "from", "to"]).player.agg(["nunique", "size"]); 
    if small: PAIR_PLAYERS, PAIR_CUTS, HERE = 5, 20, 3
    good = g[(g["nunique"] >= PAIR_PLAYERS) & (g["size"] >= PAIR_CUTS)].index; A["used"] = C.groupby(["data", "layer", "position"]).size(); C = C[pd.MultiIndex.from_frame(C[["data", "layer", "from", "to"]]).isin(good)].reset_index(drop=True); A["in large pairs"] = C.groupby(["data", "layer", "position"]).size(); say(f"{len(C):,} cuts in {len(good)} pairs")
    full = E[start[C.play] + C.frame]; V, going = full[:, :-1], full[:, -1]; L = M[C.play, :-1]; who = np.array([t["player"] for t in tr]); grp = np.array([f"{t['data']}|{t['position']}|{t['drill']}" for t in tr]); other = same_clock(C.play.to_numpy(), C.frame.to_numpy(), grp, who, n, rng); K = np.stack([np.where((other[:, d] >= 0)[:, None], E[np.where(other[:, d] >= 0, start[other[:, d]] + C.frame, 0), :-1], np.nan) for d in range(5)]); 
    with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); K = np.nanmean(K, 0)
    say("luck"); U = usual_table(C, V, L, K); say("usual costs")
    gp = (C.data + "|" + C.layer + "|" + C["from"].astype(str) + "|" + C.to.astype(str) + "|" + C.position).to_numpy(str); pl = C.player.to_numpy(); Z = {"main": usual(V, gp, pl)}; Z["minus speed going in"] = without_speed(Z["main"], going, gp); Z["minus lined-up position"] = usual(V, np.char.add(gp, ("|" + C.lined_up_position.astype("string").fillna("")).to_numpy(str)), pl); Z["minus the drill"] = usual(V, np.char.add(gp, ("|" + C.drill_merged.astype("string").fillna("")).to_numpy(str)), pl); Z["players shuffled"] = Z["main"]
    for d in range(5): f = BEFORE + (rng.random(len(C)) * (n[C.play] - BEFORE - AFTER)).astype(int); Z[f"random frames {d}"] = usual(E[start[C.play] + f, :-1], gp, pl)
    unit = np.where(C.data == "games", C.game_id.fillna(-1), C.id).astype(int); J = []; PJ = []; grouped = C.groupby(["data", "layer", "position"]).indices
    for (s, l, p), i in grouped.items():
        for v, z in Z.items():
            if (v == "minus the drill") == (s == "games") and v.startswith("minus") and v != "minus speed going in": continue
            J.append(((s, l, p, v.rstrip(" 01234")), z[i], pl[i], unit[i], SEED + len(J), DRAWS))
    pos = C.position.to_numpy(str)
    for (s, l, a, b), i in C.groupby(["data", "layer", "from", "to"]).indices.items(): PJ.append(((s, l, a, b, pos[i]), Z["main" if s == "games" else "minus the drill"][i], pl[i], unit[i], SEED + len(PJ)))
    say(f"{len(J)} player jobs, {len(PJ)} pair jobs")
    size = (PAIR_PLAYERS, PAIR_CUTS)
    with Pool(8, least, size) as pool: R = pool.map(w_player, sorted(J, key=lambda j: -len(j[2])), chunksize=1); say("players"); B = [o for q in pool.map(w_pair, sorted(PJ, key=lambda j: -len(j[2])), chunksize=1) for o in q]; say("pairs")
    T = over_positions(R); W, X = two_sides(C, Z["main"], rng); say("games against combine")
    if small: say("sample done, nothing kept"); return
    A.reset_index().to_csv(od / "counts.csv", index=False); U.to_csv(od / "usual_cost.csv", index=False); T.to_csv(od / "players.csv", index=False); pd.DataFrame(B).to_csv(od / "pairs_between_players.csv", index=False); W.to_csv(od / "games_against_combine.csv", index=False); X.to_csv(od / "games_against_combine_players.csv", index=False); C.assign(**{c: V[:, j] for j, c in enumerate(COST)}, **{"speed going in": going}, **{f"{c}, minus usual": Z["main"][:, j] for j, c in enumerate(COST)}).drop(columns=["whole", "cut_off", "play"]).to_parquet(od / "cuts.parquet", index=False)
    Q = pd.DataFrame(Z["main"], columns=COST).assign(data=C.data, layer=C.layer, position=C.position, player=C.player).groupby(["data", "layer", "position", "player"]); Q.mean().join(Q.size().rename("cuts")).reset_index().to_csv(od / "per_player.csv", index=False); say("saved")


def least(a, b):
    global PAIR_PLAYERS, PAIR_CUTS; PAIR_PLAYERS, PAIR_CUTS = a, b


if __name__ == "__main__":
    main()
