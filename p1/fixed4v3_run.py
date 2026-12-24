"""Layer 4, round 3: set E, C beside it, and the checks (LOG.md, 2026-12-23). Rounds 1 and 2 are only read.

    .venv/bin/python -m p1.fixed4v3_run                      -> out/reports/layers/fixed4_v3/
    .venv/bin/python -m p1.fixed4v3_run sample IN1 IN2 OUT   the small sample of rounds 1 and 2
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import cutnoise, fixed4 as F, fixed4_run as R, fixed4v2 as V, fixed4v3 as E, pathcut_types as T, speedcombine_grid as SG, speedshared as H
from .common import load_config, out_dir
from .together_run import SPEED_NOISE, allowed, tracking

SETS = [(v, l) for v in ("E", "C", "C like E") for l in F.LIMITS]
WHAT = lambda k: [("all",), ("seed",), *(("shift", s) for s in R.SHIFTS), *(("half", r, h) for r in range(k) for h in (True, False))]
DRAWS = 20


def where():
    a = sys.argv
    if "sample" in a:
        i = a.index("sample"); d = Path(a[i + 3]); d.mkdir(parents=True, exist_ok=True); return Path(a[i + 1]), Path(a[i + 2]), d
    r = load_config()["paths"]["out"] / "reports/layers"; return r / "fixed4", r / "fixed4_v2", out_dir(load_config(), "reports", "layers", "fixed4_v3")


# ---------------------------------------------------------------- net speed change of every copy
def w_play(a):
    t, nm = a; k, x, y = t["k"], t["x"], t["y"]; f = F.frames(k, x, y); out = {"clean": f, **{f"noise{m:g}": F.frames(k, *cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng([SPEED_NOISE, t["id"]]))) for m in R.NOISE}, "grid": F.frames(k, *SG.on_grid(x, y, [20261226, int(t["id"])]))}; r = {}
    for n, g in out.items(): P = F.cut(g); r[n] = F.features(P), E.net(P), P[:, :, 2]
    for s in R.SHIFTS: P = F.cut(f, s); r[f"shift{s}"] = F.features(P), E.net(P), P[:, :, 2]
    return r


def copies(P, z, plays, say):
    """{copy: (11 features, net change)} in round 1's order, the 5 speeds, and the grid copy of every piece. Must equal what round 1 saved."""
    cfg = load_config(); u, r = allowed(cfg); u = u[u.unit_id.isin(plays.id[plays.data == "games"])]; r = r[r.rep_id.isin(plays.id[plays.data == "combine"])]; tr = {(t["data"], t["id"]): t for t in tracking(cfg, u, r)}; nm = cutnoise.noise_model(cfg); tr = [tr[k] for k in zip(plays.data, plays.id)]
    with Pool(R.WORKERS) as pool: out = pool.map(w_play, [(t, nm) for t in tr], chunksize=50)
    Q = {n: tuple(np.concatenate([o[n][j] for o in out]) for j in (0, 1)) for n in out[0]}; S = np.concatenate([o["clean"][2] for o in out]); c = (P.data == "combine").to_numpy()
    assert np.array_equal(Q["clean"][0], P[list(F.NAMES)].to_numpy(), equal_nan=True) and np.allclose(Q["clean"][1], P.net_speed_change)
    for n in (*(f"noise{m:g}" for m in R.NOISE), *(f"shift{s}" for s in R.SHIFTS)): assert np.array_equal(Q[n][0], z[n], equal_nan=True), n
    assert np.array_equal(Q["grid"][0][~c], z["grid"][~c], equal_nan=True); say("copies made again, the 11 features equal round 1's"); return Q, S


def floor_of_net(P, z, sample):
    """The same made-up steady runs as round 1 (same speeds and seeds)."""
    rng = np.random.default_rng(20261225); v = rng.choice(P.average_speed.to_numpy(), 2000 if sample else R.FAKE, p=P.weight.to_numpy()); nm = cutnoise.noise_model(load_config())
    with Pool(R.WORKERS) as pool: fake = np.concatenate(pool.starmap(F.steady, [(p, nm, .5, [20261225, i]) for i, p in enumerate(np.array_split(v, R.WORKERS))]))
    assert np.array_equal(F.features(fake), z["fake"], equal_nan=True); up, dn = E.turning_back(fake[:, :, 2]); return float(np.median(np.abs(E.net(fake)))), float(np.quantile(np.maximum(up, dn), .99))


# ---------------------------------------------------------------- types
def _init(q):
    global D
    D = q


def w_make(a):
    v, what, wants = a; k = what[0]
    if k == "shift": Z, g, side = D["shift"][what[1]]; seed = 0
    else:
        m = np.isin(D["player"], D["half"][what[1]]) == what[2] if k == "half" else np.ones(len(D["Z"]), bool); Z, g, side = D["Z"][m], D["g"][m], D["side"][m]; seed = {"all": 0, "seed": 100, "half": 1 + (what[1] if k == "half" else 0)}[k]
    return v, what, V.make(F.stretched(Z, E.weights(v)), H.weights(g, side), seed, wants)


def make_types(G, v2, say):
    what = WHAT(len(G["half"])); M = {}
    with Pool(R.WORKERS, initializer=_init, initargs=(G,)) as pool:
        for v, w, o in pool.imap_unordered(w_make, [("E", w, {l: (l, None) for l in F.LIMITS}) for w in what], chunksize=1): M[v, w] = o
        say("E: " + ", ".join(f"{l:g}: {len(c)}" for l, c in M["E", ("all",)].items()))
        for _, w, o in pool.imap_unordered(w_make, [("C", w, {("C", l): (l, None) for l in F.LIMITS} | {("C like E", l): (l, len(M["E", w][l])) for l in F.LIMITS}) for w in what], chunksize=1):
            for v in ("C", "C like E"): M[v, w] = {l: o[v, l] for l in F.LIMITS}
    old = np.load(v2 / "work/all_types.npz")
    for w in what:
        for l in F.LIMITS: assert np.allclose(M["C", w][l][:, :11], old[f"C|{'-'.join(map(str, w))}|{l:g}"], atol=1e-12), "C is not round 2's C"
    say("C equals round 2's C, and C at E's numbers"); return M


def one_set(a):
    """Files and checks of one set: round 1's, on 12 columns. od None = no files."""
    od, v, l = a; P, Z, M, half, rows, slow = (_S[k] for k in ("P", "Z", "M", "half", "rows", "slow")); f = E.weights(v); C = M[v, ("all",)][l]; n = len(C); t = R.tag(v, l); typed = ~P.is_still.to_numpy(); q = P.used.to_numpy(); w = P.weight.to_numpy()[q]; w = w / w.sum(); X = lambda z: F.stretched(z, f)
    lab, two = np.full(len(P), -1), np.full(len(P), -1); g1, g2 = np.full(len(P), np.nan), np.full(len(P), np.nan); lab[typed], g1[typed], two[typed], g2[typed] = F.nearest(X(Z["clean"][typed]), C); D_ = F.between(C); a_, U = lab[q], P[q]; W_ = np.bincount(a_, w, n); some = np.where(W_ > 0, W_, 1); by = U.assign(t=a_).groupby("t"); H_ = D_ + np.where(np.eye(n, dtype=bool), np.inf, 0)
    A = V.averages(Z["clean"][q], a_, w, n); A[:, f > 0] = C[:, f > 0] / np.sqrt(f[f > 0]); far = 100 * np.bincount(a_, w * (g1[q] > l), n) / some
    B = pd.DataFrame({"type": np.arange(1, n + 1), "share_pct": 100 * W_, "pieces_used": np.bincount(a_, minlength=n), "pieces_afterward": np.bincount(lab[typed & ~q], minlength=n), "players": by.player.nunique().reindex(range(n)).fillna(0).astype(int), "positions": by.position.nunique().reindex(range(n)).fillna(0).astype(int), "outside_pct": far, "games_pct_of_type": 100 * np.bincount(a_, w * (U.data == "games").to_numpy(), n) / some, "closest_type": H_.argmin(1) + 1, "gap_to_closest": H_.min(1)}); B["tiny"] = B.players < 10
    d = R.sub(od, "types", t); np.savez(d / "averages.npz", scaled=A, features=np.array(E.ALL), in_the_gap=f > 0); np.savez(d / "gaps.npz", gaps=D_); pd.DataFrame({"data": P.data, "id": P.id, "piece": P.piece, "type": pd.Series(np.where(typed, lab + 1, 0), dtype="Int32").mask(~typed), "gap": g1, "second_type": pd.Series(two + 1, dtype="Int32").mask(two < 0), "second_gap": g2, "fits": typed & (g1 <= l), "used": q}).to_parquet(d / "piece_types.parquet", index=False); mid = by[["average_speed", *F.NAMES, "net_speed_change"]].median().reindex(range(n)).reset_index(drop=True); mid.columns = ["middle " + c.replace("_", " ") if c == "net_speed_change" else "middle " + c for c in mid.columns]; pd.concat([B, mid], axis=1).to_csv(d / "types.csv", index=False)
    # ---- checks
    pick = lambda k: M[v, k][l]; XQ = X(Z["clean"][q]); grp = F.speed_group(P.average_speed.to_numpy()[q]); sl = P.is_slow.to_numpy(); o = {"set": t, "types": n, "hold 90%": F.holding(W_), "tiny": int(B.tiny.sum()), "in tiny, %": 100 * W_[B.tiny].sum(), "largest, %": 100 * W_.max(), "within limit, %": 100 * w[g1[q] <= l].sum(), "over 5% outside": int((B.outside_pct > 5).sum()), **{f"second within {c:g}x, %": 100 * w[g2[q] <= c * g1[q]].sum() for c in R.NEAR}, "within limit, slow, %": 100 * np.mean(g1[sl] <= l)}; pq = P.player.to_numpy()[q]; fit, ag = [], []
    for r in range(len(half)):
        k = {h: F.nearest(XQ, pick(("half", r, h))) for h in (True, False)}; inA = np.isin(pq, half[r]); fit += [100 * w[(inA != h) & (k[h][1] <= l)].sum() / w[inA != h].sum() for h in (True, False)]; ag.append(T.together(k[True][0], k[False][0]))
    o["other half within limit, %"] = np.mean(fit); o |= dict(zip(("halves ARI", "halves together, %", "halves together by chance, %"), np.mean(ag, 0)))
    for k, name in ((("seed",), "seed"), *((("shift", s), f"start +{s}") for s in R.SHIFTS)): o[f"{name} types"] = len(pick(k)); o[f"{name} ARI"] = T.together(a_, F.nearest(XQ, pick(k))[0])[0]
    keep = []
    def add(kind, amount, i, b):
        for j, name in enumerate(("all", *F.SPEEDS)): m = np.ones(len(i), bool) if j == 0 else grp[i] == j - 1; keep.append({"set": t, "change": kind, "amount": amount, "average speed": name, "pieces": int(m.sum()), **F.kept(a_[i][m], b[m], w[i][m], D_, l)})
    for m in R.NOISE: add("noise", m, np.arange(q.sum()), F.nearest(X(Z[f"noise{m:g}"][q]), C)[0])
    i = np.flatnonzero((U.data == "games").to_numpy()); add("grid", 1, i, F.nearest(X(Z["grid"][q][i]), C)[0]); pos = np.full(len(P), -1); pos[q] = np.arange(q.sum())
    for s in R.SHIFTS: i = pos[rows[s]]; ok = (slow[s] <= 1) & (i >= 0); add("moved", s, i[ok], F.nearest(X(Z[f"shift{s}"][ok]), C)[0])
    # ---- direction and shape
    S = _S["speeds"][q]; nt = S[:, 4] - S[:, 0]; r, c = E.rarer(a_, nt >= E.CLEAR, nt <= -E.CLEAR, w); sh = {"set": t, "types": n, "rarer direction, %": r, "types ignored, %": c, "types that mix directions, % of pieces": E.mixing(a_, nt >= E.CLEAR, nt <= -E.CLEAR, w)}; rng = np.random.default_rng(3); kind = (U.data + " " + U.position).to_numpy(str)
    for line in E.LINES:
        y = E.shape(S, line); r, c = E.rarer(a_, y == 1, y >= 2, w); fake = [(E.rarer(a_, p == 1, p >= 2, w)[0], E.mixing(a_, p == 1, p >= 2, w)) for p in (y[E.shuffled(kind, rng)] for _ in range(DRAWS))]; sh |= {f"line {line:g}: steady, %": 100 * w[y == 1].sum(), f"line {line:g}: rise and fall, %": 100 * w[y == 2].sum(), f"line {line:g}: dip, %": 100 * w[y == 3].sum(), f"line {line:g}: rarer shape, %": r, f"line {line:g}: types ignored, %": c, f"line {line:g}: rarer by chance, %": np.mean([x for x, _ in fake]), f"line {line:g}: in mixing types, %": E.mixing(a_, y == 1, y >= 2, w), f"line {line:g}: mixing by chance, %": np.mean([x for _, x in fake]), f"line {line:g}: rise and fall against dip, rarer, %": E.rarer(a_, y == 2, y == 3, w)[0], f"line {line:g}: bent pieces in types mostly bent, %": 100 * w[(y >= 2) & (np.bincount(a_, w * (y >= 2), n) > np.bincount(a_, w * (y == 1), n))[a_]].sum() / w[y >= 2].sum()}
    y = E.shape(S); turn = np.maximum(*E.turning_back(S)); wide = S.max(1) - S.min(1); m = (np.bincount(a_, w * (y >= 2), n) > np.bincount(a_, w * (y == 1), n))[a_]; bent = [{"set": t, "bent pieces": name, "% of bent pieces": 100 * w[k].sum() / w[y >= 2].sum(), "middle turning back, yd/s": F.quantile(turn[k], w[k], .5), "middle speed range, yd/s": F.quantile(wide[k], w[k], .5), "middle size of net change, yd/s": F.quantile(np.abs(nt[k]), w[k], .5)} for name, k in (("in types mostly bent", (y >= 2) & m), ("in types mostly steady", (y >= 2) & ~m)) if k.any()]; spread = {"set": t, "types": n, **dict(zip(E.ALL, V.inside(Z["clean"][q], a_, w, n)[0]))}
    # ---- 2 to 4 slow frames
    i, g, part, less = E.outside(Z["clean"][sl], C, f, l); low = F.stretched(Z["clean"][sl][i], f) < C[F.nearest(F.stretched(Z["clean"][sl][i], f), C)[0]]; big = part.argmax(1); out = [{"set": t, "slow pieces": int(sl.sum()), "within limit, %": 100 * np.mean(g <= l), "feature": E.ALL[j], "share of the squared gap, %": 100 * part[:, j].mean(), "largest part, % of those outside": 100 * np.mean(big == j), "inside if it fit, % of those outside": 100 * np.mean(less[:, j] <= l), "below the type's average, % of those outside": 100 * np.mean(low[:, j])} for j in np.flatnonzero(f > 0)]
    return o, keep, sh, out, bent, spread


def _init2(q):
    global _S
    _S = q


# ---------------------------------------------------------------- the new feature, years, neighbors, round 2's pairs
def feature_checks(od, P, Q, Z):
    """Noise by speed, and how much the new feature repeats the others."""
    d = R.sub(od, "features"); q = P.used.to_numpy(); w = P.weight.to_numpy()[q]; w = w / w.sum(); g = F.speed_group(P.average_speed.to_numpy()[q]); v = Q["clean"][1][q]; j = len(E.ALL) - 1; rows = []
    for m in (*R.NOISE, "grid"):
        n = "grid" if m == "grid" else f"noise{m:g}"; u = Q[n][1][q]; c = np.abs(Z["clean"][q, j] - Z[n][q, j])
        for k, name in enumerate(("all", *F.SPEEDS)):
            i = (np.ones(len(w), bool) if k == 0 else g == k - 1) & ((P.data[q] == "games").to_numpy() if m == "grid" else True); y = w[i] / w[i].sum(); big = np.abs(v[i]) >= E.CLEAR; fl = np.sign(v[i]) != np.sign(u[i]); rows.append({"change": m, "average speed": name, "pieces": int(i.sum()), "rank correlation": F.correlation(F.ranks(np.c_[v[i], u[i]]), y)[0, 1], "typical change, SD": F.quantile(c[i], y, .5), "change over 1 SD, %": 100 * y[c[i] > 1].sum(), "sign flips, all, %": 100 * y[fl].sum(), "sign flips, clear changes, %": 100 * y[fl & big].sum() / y[big].sum()})
    pd.DataFrame(rows).to_csv(d / "net_noise.csv", index=False); cols = E.columns("C"); r = F.correlation(F.ranks(np.c_[Z["clean"][q][:, cols], v, np.abs(v)]), w); s = F.correlation(Z["clean"][q][:, [*cols, j]], w); pd.DataFrame({"feature": [E.ALL[c] for c in cols], "rank correlation, signed": r[-2, :5], "rank correlation, size only": r[-1, :5], "correlation as scaled": s[-1, :5]}).to_csv(d / "net_repeats.csv", index=False)


def years(od, P, Z, M):
    c = P.used.to_numpy() & (P.data == "combine").to_numpy(); U = P[c]; late = (U.draft_year == 2025).to_numpy(bool); C = V.cells(U.drill, U.position, late); pl, k = np.unique(U.player, return_inverse=True); yr = np.zeros(len(pl), bool); yr[k] = late; z = Z["clean"][c]; zg = z.copy(); zg[late] = Z["grid"][c][late]; rng = np.random.default_rng(0); S = [V.cells(U.drill, U.position, m[k]) for m in (rng.permutation(yr) for _ in range(DRAWS))]; T_, W_ = [], []
    for v, l in SETS:
        A, f, cols = M[v, ("all",)][l], E.weights(v), E.columns(v); n = len(A); ty = lambda q: F.nearest(F.stretched(q, f), A)[0]; x = ty(z); now = V.apart(x, C, n); fake = [V.apart(x, s, n) for s in S]; every = V.apart(ty(V.matched(z, C, cols)), C, n); T_.append({"set": R.tag(v, l), "types": n, "drills and positions": len(C), "2023-24 against 2025, %": now, "years shuffled": np.mean(fake), "years shuffled, highest": max(fake), "2025 on the grid": V.apart(ty(zg), C, n), "all features matched": every}); W_ += [{"set": R.tag(v, l), "feature": E.ALL[j], "difference now": now, "this feature matched": V.apart(ty(V.matched(z, C, [j])), C, n), "all but this matched": V.apart(ty(V.matched(z, C, [i for i in cols if i != j])), C, n), "all matched": every} for j in cols]
    ck = R.sub(od, "checks"); pd.DataFrame(T_).to_csv(ck / "years.csv", index=False); pd.DataFrame(W_).to_csv(ck / "years_by_feature.csv", index=False); m = lambda q, i: np.median(q[i], 0); b = np.abs(z); bg = np.abs(zg); j = E.columns("E"); pd.DataFrame({"feature": [E.ALL[i] for i in j] + ["net speed change, size only"], "2023-24 minus 2025, SD": [*np.mean([m(z, e) - m(z, o) for e, o in C], 0)[j], np.mean([m(b, e) - m(b, o) for e, o in C], 0)[-1]], "2023-24 minus 2025 on the grid, SD": [*np.mean([m(z, e) - m(zg, o) for e, o in C], 0)[j], np.mean([m(b, e) - m(bg, o) for e, o in C], 0)[-1]]}).to_csv(ck / "years_features.csv", index=False)


def neighbors(od, P, Z, M):
    q = P.used.to_numpy(); f = E.weights("E"); A = M["E", ("all",)][.75]; X = F.stretched(Z["clean"][q], f); x = F.nearest(X, A)[0]; G = F.between(A); rng = np.random.default_rng(2); rows = []
    for i, j in V.closest_pairs(G):
        a, b = (np.flatnonzero(x == t) for t in (i, j)); g = lambda u, v: np.median(np.sqrt(((X[rng.choice(u, 4000)] - X[rng.choice(v, 4000)]) ** 2).sum(1))); d = (np.abs(A[i] - A[j])[f > 0] / np.sqrt(f[f > 0])); o = np.argsort(-d)[:2]; names = [E.ALL[c] for c in E.columns("E")]; rows.append({"set": "E 0.75", "type a": i + 1, "type b": j + 1, "gap": G[i, j], "pieces inside, typical gap": (g(a, a) + g(b, b)) / 2, "pieces across, typical gap": g(a, b), "differ most in": ", ".join(f"{names[c]} ({d[c]:.1f} SD)" for c in o)})
    pd.DataFrame(rows).to_csv(R.sub(od, "checks") / "neighbors.csv", index=False)


def old_pairs(od, v2, P, Z, S, M):
    """Round 2's most different pairs of C types: which are in different types now?"""
    t = pd.read_csv(v2 / "checks/suddenness_drawn.csv"); t = t[t.kind == "most different"].drop(columns="kind").rename(columns={"type": "C 0.75"}).reset_index(drop=True); i = t[["calm", "sudden"]].to_numpy(); y = E.shape(S)
    for n, c in (("calm", 0), ("sudden", 1)): t[f"{n} net change"] = S[i[:, c], 4] - S[i[:, c], 0]; t[f"{n} shape"] = [E.SHAPES[k] for k in y[i[:, c]]]; t[f"{n} position jump"] = P.position_jump.to_numpy()[i[:, c]]
    for v, l in SETS:
        if v == "C": continue
        a, b = (F.nearest(F.stretched(Z["clean"][i[:, c]], E.weights(v)), M[v, ("all",)][l])[0] + 1 for c in (0, 1)); t[f"{v} {l:g}, calm"], t[f"{v} {l:g}, sudden"] = a, b
    x = F.nearest(F.stretched(Z["clean"], E.weights("C")), M["C", ("all",)][.75])[0] + 1; assert (x[i[:, 0]] == t["C 0.75"]).all() and (x[i[:, 1]] == t["C 0.75"]).all(); t.to_csv(R.sub(od, "checks") / "round_2_pairs.csv", index=False)


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); v1, v2, od = where(); P, z, sc, _ = R.load(v1); plays = pd.read_parquet(v1 / "work/plays.parquet"); z = {k: z[k] for k in z.files if k != "frames"}; Q, S = copies(P, z, plays, say); fl, line = floor_of_net(P, z, "sample" in sys.argv); q = P.used.to_numpy(); sn = E.fit_net(P.net_speed_change.to_numpy()[q], P.weight.to_numpy()[q], fl); Z = {n: E.scaled(a, b, sc, sn) for n, (a, b) in Q.items()}; (od / "net_speed_change_scaling.json").write_text(json.dumps({**sn, "rule": "sign x log(1 + size / floor), capped at low and high, divided by sd; 0 stays 0", "turning back, 99% of steady runs stay under": line}, indent=1)); say(f"floor of net speed change {fl:.4f} yd/s, 99% of steady runs turn back less than {line:.3f}")
    side = (P.data == "combine").to_numpy(int); g = P.position.to_numpy(str); pl = P.player.to_numpy(); half = H.halves(pd.DataFrame({"g": g, "side": side, "nfl": pl})); z["order"] = np.where(plays.pieces > 0, np.cumsum(plays.pieces > 0) - 1, -1); rows = {s: R.moved_rows(P, z, s) for s in R.SHIFTS}; G = {"Z": Z["clean"][q], "g": g[q], "side": side[q], "player": pl[q], "half": half, "shift": {}}
    for s in R.SHIFTS: i = rows[s]; ok = (z[f"slow{s}"] <= 1) & (g[i] != "LB"); G["shift"][s] = Z[f"shift{s}"][ok], g[i][ok], side[i][ok]
    M = make_types(G, v2, say); np.savez(R.sub(od, "work") / "all_types.npz", **{f"{v}|{'-'.join(map(str, w))}|{l:g}": c for (v, w), o in M.items() for l, c in o.items()}); feature_checks(od, P, Q, Z); say("the new feature")
    with Pool(6, initializer=_init2, initargs=({"P": P, "Z": Z, "M": M, "half": half, "rows": rows, "slow": {s: z[f"slow{s}"] for s in R.SHIFTS}, "speeds": S},)) as pool: out = pool.map(one_set, [(od, v, l) for v, l in SETS], chunksize=1)
    ck = R.sub(od, "checks"); a = pd.DataFrame([o[0] for o in out]); b = pd.DataFrame([x for o in out for x in o[1]]); a.to_csv(ck / "sets.csv", index=False); b.to_csv(ck / "keeps_its_type.csv", index=False); pd.DataFrame([o[2] for o in out]).to_csv(ck / "direction_and_shape.csv", index=False); pd.DataFrame([x for o in out for x in o[3]]).to_csv(ck / "slow_pieces.csv", index=False); pd.DataFrame([x for o in out for x in o[4]]).to_csv(ck / "bent_pieces.csv", index=False); pd.DataFrame([o[5] for o in out]).to_csv(ck / "spread_inside.csv", index=False)
    old = pd.read_csv(v2 / "checks/sets.csv").set_index("set"); new = a.set_index("set"); s = [R.tag("C", l) for l in F.LIMITS]; assert np.allclose(new.loc[s].select_dtypes("number"), old.loc[s, new.select_dtypes("number").columns], atol=1e-6), "C's checks are not round 2's"; k = ["set", "change", "amount", "average speed"]; m = b[b.set.isin(s)].merge(pd.read_csv(v2 / "checks/keeps_its_type.csv"), on=k, suffixes=("", "_old")); assert len(m) == (b.set.isin(s)).sum() and np.allclose(m.same, m.same_old, atol=1e-6, equal_nan=True) and np.allclose(m.close_luck, m.close_luck_old, atol=1e-6, equal_nan=True); say("checks, and C's equal round 2's")
    years(od, P, Z, M); neighbors(od, P, Z, M); old_pairs(od, v2, P, Z, S, M); say("years, neighbors, round 2's pairs")


if __name__ == "__main__":
    main()
