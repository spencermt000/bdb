"""v3.0 features, step 4: are the lists useful? (CLAUDE_v3.0_features.md section 8, LOG.md 2026-12-24). Everything saved before is only read.

    .venv/bin/python -m p1.feat3_useful_run lost               what is lost, for the two lists
    .venv/bin/python -m p1.feat3_useful_run sample FOLDER      a quarter of the players, few draws
    .venv/bin/python -m p1.feat3_useful_run                    -> out/reports/v3/features/step4/"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from . import check1_setup as K, cutnoise, feat3_adds as A3, feat3_related as R3, feat3_setup as S3, feat3_useful as U, fixed4 as F, fixed4an as A, fixed4an_run as N, fixed4seq as Q, fixed4seq_run as S, pathneeded as W
from .common import load_config, out_dir

SEEDS, PART, DRAWS, POS = (20261231, 20261232), 2 / 3, 300, S.POS
COLS = [S3.NAMES.index(S3.COL[k]) for k in U.USED if k != U.WHOLE]; TOP7 = U.USED.index("7")
MAINS = ("routes", "position", *POS)


def where():
    if "sample" in sys.argv: d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "v3", "features", "step4"), False


# ================================================================ what is lost
def lost():
    """How well the two lists, alone and together, rebuild the 37 features (step 3's models and seeds)."""
    t0 = time.time(); od = where()[0]; ix = R3.NAMES.index; sets = {k: tuple(ix(S3.COL[q]) for q in U.rows()[k]) for k in U.MAIN}; targets = [ix(c) for c in R3.LIST]; O = []
    with tempfile.TemporaryDirectory() as tmp:
        T, _ = A3.shared(S3.load("back"), tmp, "back", A3.LEARN)
        with Pool(10, A3.start, (tmp,)) as pool: M = A3.Models(pool); M.need([("back", c, L, s, "trees") for L in sets.values() for c in targets if c not in L for s in (0, 1)])
    for l, L in sets.items():
        for c in targets:
            for g in A3.SIDES: O.append({"list": l, "feature": R3.NAMES[c], "in_list": c in L, "side": g, **{f"seed_{s + 1}": 1. if c in L else A3.share(M.done["back", c, L, s, "trees"], T[c], g) for s in (0, 1)}})
    pd.DataFrame(O).to_csv(od / "lost.csv", index=False); print(f"what is lost: {len(M.done)} models of 5 folds, {time.time() - t0:.0f} s")


# ================================================================ the plays
def w_play(a):
    """One play -> {version: (frames up to the end that counts, windows x features for every start)}. whole: smoothed on the whole play. cut: only what came before the throw."""
    k, x, y, use, games = a; O = {}; full = F.frames(k, x, y); top = S3.held(full[:, 2]); zero = np.zeros((len(k), 2))
    for v in ("whole", "cut") if games else ("whole",):
        f = full if v == "whole" else F.frames(k[k <= use], x[k <= use], y[k <= use]); f = f[:use + 1]; assert len(f) == use + 1; V = S3.measure(f, zero[:use + 1], 1.)[1][:, COLS]; s = V[:, U.USED.index("1")]
        O[v] = f, np.c_[V, 100 * s / top if top >= S3.SLOW else np.full(len(V), np.nan)]                          # f ends at `use`, so 7 only knows the frames that count
    return O


def choose(sample):
    """The saved plays of path_needed (it holds fixed4_sequences' plays too) and which test uses which."""
    cfg = load_config(); rep = cfg["paths"]["out"] / "reports"; Z = pd.read_parquet(rep / "phase1_check/path_needed/plays.parquet"); L = pd.read_parquet(rep / "layers/fixed4_sequences/work/plays.parquet"); w = np.load(rep / "phase1_check/path_needed/work.npz"); T = {t: w[f"rows|{t}"] for t in MAINS}
    row = {k: i for i, k in enumerate(zip(Z.data, Z.id))}; assert np.array_equal(T["routes"], [row["games", int(i)] for i in L.id[L.data == "games"]]); lab = L.assign(id=L.id.astype(int)).set_index(["data", "id"]).label
    G = Z[(Z.data == "games")]; P = K.load("plays"); P = P if isinstance(P, pd.DataFrame) else P[0]; G = P[(P.data == "games") & ~P.is_LB & P.throw_frame.notna()].copy(); G = G[np.minimum(G.throw_frame, G.frames - 1).astype(int) >= S.LEAST].reset_index(drop=True); rng = np.random.default_rng(20261230)
    for i in range(3): p = np.sort(G.iloc[rng.permutation(len(G))].groupby("player").head(10).id.to_numpy()); p = np.array([row["games", k] for k in p]); T[f"position, pick {i + 1}"] = p
    assert np.array_equal(T["position"], T.pop("position, pick 1")), "pick 1 is not path_needed's"; Z["label"] = [lab.get(k, "") for k in zip(Z.data, Z.id)]
    if sample: p = np.sort(Z.player.unique()); keep = Z.player.isin(np.random.default_rng(1).choice(p, len(p) // 4, replace=False)).to_numpy(); T = {t: v[keep[v]] for t, v in T.items()}
    return Z, T, L


def scales(cfg, nm):
    """Scaling of every feature from step 0's back-to-back windows, with and without logs, and the average gap for every row."""
    X = S3.load("back"); w = X.weight.to_numpy(); V = X[[S3.NAMES[c] for c in COLS]].to_numpy(float); V = np.c_[V, V[:, TOP7]]; v = np.random.default_rng(20261225).choice(X[S3.COL["1"]].to_numpy(), 2000, p=w / w.sum()); fake = np.concatenate([S3.measure(f, np.zeros((5, 2)), 1.)[1][:, COLS] for f in F.steady(v, nm)]); fake = np.c_[fake, fake[:, TOP7]]; O, C, facts = {}, {}, []
    for logs in (True, False):
        sc = [U.fit(V[:, j], w, U.way(k), np.nanmedian(np.abs(fake[:, j])) if U.way(k) != "plain" else 0, logs) for j, k in enumerate(U.USED)]; Y = np.stack([U.scaled(V[:, j], s) for j, s in enumerate(sc)], 1); O[logs] = sc; C[logs] = {r: U.random_gap(Y[:, [U.USED.index(k) for k in q]], w) for r, q in U.rows().items()}
        if logs: facts = [{"feature": U.name(k), "prepared": s["how"], "floor": s["floor"], "cut off at": s["low"], "and": s["high"], "spread": s["sd"], "skew before": U.skew(V[:, j], w), "skew after": U.skew(Y[:, j], w), "cut off, %": 100 * w[(u := U.prepare(V[:, j], s["how"], s["floor"])) < s["low"]].sum() / w.sum() + 100 * w[u > s["high"]].sum() / w.sum(), "blank, %": 100 * w[np.isnan(V[:, j])].sum() / w.sum()} for j, (k, s) in enumerate(zip(U.USED, sc)) if k != U.WHOLE]
    return O, C, facts


def windows(Z, out, version, s, sc):
    """All windows of all plays at one start: offsets, still marks, scaled features, and layer 4's codes for the rows from before."""
    f = [o[version if version in o else "whole"] for o in out]; use = Z.use.to_numpy(); n = (use - s) // F.M; at = np.repeat(np.arange(len(Z)), n); off = np.r_[0, np.cumsum(n)][:-1]; first = s + F.M * (np.arange(n.sum()) - off[at]); start = np.r_[0, np.cumsum([len(v) for _, v in f])][:-1]; V = np.concatenate([v for _, v in f])[start[at] + first]; fr = np.concatenate([q for q, _ in f]); fo = np.r_[0, np.cumsum(use + 1)][:-1]; P = fr[(fo[at] + first)[:, None] + np.arange(F.M + 1)]
    return {"off": off, "n": n, "at": at, "still": (P[:, :, 2] < F.SLOW).all(1), "raw": V, "P": P, **{f"X{int(l)}": np.stack([U.scaled(V[:, j], q) for j, q in enumerate(sc[l])], 1).astype(np.float64) for l in sc}}


# ================================================================ the run
def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od, sample = where(); rep = cfg["paths"]["out"] / "reports/layers"; ref = N.references(rep / "fixed4", rep / "fixed4_v3"); Z, tests, L = choose(sample); nm = cutnoise.noise_model(cfg); draws = 40 if sample else DRAWS; numba.set_num_threads(10)
    Y = K.load("noisy"); Y = Y if isinstance(Y, pd.DataFrame) else Y[0]; k, x, y = (Y[c].to_numpy() for c in "kxy"); g = Y.groupby(["data", "id"], sort=False).indices; J = [(k[q], x[q], y[q], u, d == "games") for d, i, u in zip(Z.data, Z.id, Z.use) for q in (g[d, i],)]
    with Pool(9) as pool: out = pool.map(w_play, J, chunksize=60)
    say(f"{len(J):,} plays measured"); sc, C, facts = scales(cfg, nm); pd.DataFrame(facts).to_csv(od / "scaling.csv", index=False); (od / "scaling.json").write_text(json.dumps({"features": U.USED, "scale": sc[True], "gap with one still window": C[True]}, indent=1)); sets = {(v, s): windows(Z, out, v, s, sc) for v, s in (("whole", 0), ("whole", 2), ("cut", 0), ("cut", 2))}; say("scaled")
    T = dict(np.load(rep / "fixed4_sequences/work/gap_tables.npz")); b18 = pd.read_csv(rep / "fixed4_sequences/tables/speed_groups.csv")["from"].to_numpy()[1:]
    for p in sets.values(): t, b, _, _ = N.typed(p["P"], ref); p["type"] = t.astype(np.int64); p["speed18"] = np.digitize(b["average_speed"], b18).astype(np.int64); p["six"] = F.stretched(S.E.scaled(F.features(p["P"]), b["net_speed_change"], ref[0], ref[1]), S.E.weights("E"))[:, S.E.columns("E")]; assert ((t == 0) == p["still"]).all()
    say("layer 4's rows"); player, position, use_ = Z.player.to_numpy(), Z.position.to_numpy(str), Z.use.to_numpy(); memo, rows, sizes, holes = {}, [], [], []; one = {}
    def counts(test, pl):
        """The old tests' redraws of players."""
        g = "position" if test.startswith("position") else test
        if g not in memo:
            a = np.unique(L.player[L.group == "games"]) if g == "routes" else np.unique(L.player[L.group == g]) if g in POS else np.unique(player[np.concatenate([v for q, v in full.items() if q.startswith("position")])]); q = pd.Series(position, player)[lambda s: ~s.index.duplicated()].reindex(a).to_numpy(str) if g == "position" else np.zeros(len(a), int); memo[g] = a, A.redraws(q, draws, seed=S.SEED).T
        a, M = memo[g]; return M[np.searchsorted(a, pl)].astype(float)
    full = choose(False)[1] if sample else tests
    def run(test, check, version, s=0, logs=True, how=U.STRICT, seed=None, only=None, shuffle=False):
        p = sets[version, s]; I = tests[test]; I = I if seed is None else np.sort(np.random.default_rng([seed, len(I)]).permutation(I)[:round(PART * len(I))]); ps = test.startswith("position"); lab_ = position[I] if ps else Z.label.to_numpy(str)[I]; lab_ = np.random.default_rng(S.SEED).permutation(lab_) if shuffle else lab_; lab = np.unique(lab_, return_inverse=True)[1]; pn, pl = np.unique(player[I], return_inverse=True); ok = Q.similar(use_[I]) & (pl[:, None] != pl[None]); use = Q.scored(ok, lab, pl); sizes.append({"check": check, "test": test, "plays": int(use.sum()), "players": len(np.unique(pl[use])), "labels": len(np.unique(lab[use]))})
        if use.sum() < 20: return
        cnt = counts(test, pn); cnt = cnt if check == "main" else cnt[:, :1]; pos = position[I]; mean = (lambda R: W.positions_equal(R[use], pl[use], pos[use], cnt)) if ps else (lambda R: Q.per_player(R[use], pl[use], cnt)); a = (p["off"][I], p["n"][I]); no = np.zeros((1, 0))
        for r, q in (*U.rows().items(), *((n, None) for n in (U.SIX, U.AVG, U.TYPES))):
            if (only and r not in only) or (test in POS and q and U.WHOLE in q): continue
            if q: X = p[f"X{int(logs)}"][:, [U.USED.index(z) for z in q]]; D = U.plays_apart(*a, p["still"], np.ascontiguousarray(X), C[logs][r], ok, how); hole = ok & np.isnan(D)
            else: old = Q.STRICT if how == U.STRICT else Q.SLIP; c, G, X = {U.SIX: ("type", "type", p["six"]), U.AVG: ("speed18", "speed18", no), U.TYPES: ("type", "type", no)}[r]; D = Q.gaps(*a, p[c], X, *a, p[c], X, T[G], ok, old); hole = np.zeros(1, bool)
            if hole.any(): D[hole] = np.nanmean(D, dtype=float); holes.append({"check": check, "test": test, "row": r, "pairs without a window to compare": int(hole.sum()), "pairs": int(ok.sum())})
            R = Q.checks(D, lab, ok, use, pl, cnt)
            for j, z in enumerate(("closer", "ten")): rows.append({"check": check, "test": test, "row": r, "what": z, "draws": mean(R[j])})
            if r == U.MAIN[0]: rows.append({"check": check, "test": test, "row": "chance", "what": "ten", "draws": mean(R[2])})
            if check == "main": one[f"{test}|{r}"] = np.where(use, R[0][:, 0], np.nan)
    ver = lambda t: "cut" if t.startswith("position") else "whole"; big = (*U.MAIN, U.SIX)
    for t in MAINS: run(t, "main", ver(t)); say(f"main, {t}")
    for i in (0, 1):
        for t in MAINS: run("position, pick %d" % (i + 2) if t == "position" else t, f"seed {i + 1}", ver(t), seed=None if t == "position" else SEEDS[i])
    say("seeds")
    for t in MAINS: run(t, "no logs", ver(t), logs=False, only=(*U.MAIN, *(r for r in U.rows() if r.endswith(tuple(f"without {k}" for k in U.ASKED))))); run(t, "start moved 2 frames", ver(t), s=2, only=big); run(t, "slip of one window", ver(t), how=U.SLIP, only=big); run(t, "labels shuffled", ver(t), shuffle=True, only=big)
    run("routes", "cut before smoothing", "cut", only=(*big, "speed list, 7 from the whole play", "both lists, 7 from the whole play")); say("checks"); R, O = finish(rows); R.to_csv(od / "results.csv", index=False); O.to_csv(od / "differences.csv", index=False); pd.DataFrame(sizes).to_csv(od / "sizes.csv", index=False); pd.DataFrame(holes, columns=["check", "test", "row", "pairs without a window to compare", "pairs"]).to_csv(od / "empty_pairs.csv", index=False); same = before(R, cfg); same.to_csv(od / "same_as_before.csv", index=False); print(same.round(4).to_string()); assert sample or same.difference.max() < .01, "an old number doesn't come out again"
    np.savez_compressed(od / "work.npz", **one, **{f"rows|{t}": v for t, v in tests.items()}); say("saved")
    q = R[(R.check == "main") & R.test.isin(["routes", "drills", "position"])]; print(q.pivot_table(index="row", columns=["what", "test"], values="value", sort=False).round(1).to_string())


def finish(rows):
    """Adds 'drills' = the six positions averaged, draw by draw. Values, and differences on the same draws."""
    B = {}
    for r in rows:
        if r["test"] in POS: B.setdefault((r["check"], r["row"], r["what"]), []).append(r)
    rows = [{**r, "test": "position" if r["test"].startswith("position") else r["test"]} for r in rows] + [{**v[0], "test": "drills", "draws": np.mean([r["draws"] for r in v], 0)} for v in B.values()]; X = {(r["check"], r["test"], r["what"], r["row"]): 100 * r["draws"] for r in rows}; e = lambda v: {"low": np.nanquantile(v[1:], .025), "high": np.nanquantile(v[1:], .975)} if len(v) > 1 else {"low": np.nan, "high": np.nan}
    R = pd.DataFrame([{"check": k[0], "test": k[1], "what": k[2], "row": k[3], "value": v[0], **e(v)} for k, v in X.items()]); O = []
    for k in dict.fromkeys(q[:3] for q in X):
        for a, b, kind in U.differences():
            if (*k, a) in X and (*k, b) in X: v = X[(*k, a)] - X[(*k, b)]; O.append({**dict(zip(("check", "test", "what"), k)), "a": a, "b": b, "kind": kind, "diff": v[0], **e(v)})
    return R, pd.DataFrame(O)


def before(R, cfg):
    """The rows known before must come out again: routes and drills from fixed4_sequences, position from path_needed."""
    a = pd.read_csv(cfg["paths"]["out"] / "reports/layers/fixed4_sequences/tables/results.csv"); a = a[(a.check == "start 0") & (a.label == "all") & (a.how == S.STR)]; b = pd.read_csv(cfg["paths"]["out"] / "reports/phase1_check/path_needed/results.csv"); b = b[(b.check == "start 0") & (b.label == "all") & (b.how == "strict") & (b.test == "position") & (b.row == "layer 4") & (b.direction == "without direction")]; O = []; get = lambda t, r, w: R[(R.check == "main") & (R.test == t) & (R.row == r) & (R.what == w)].iloc[0]
    for w in ("closer", "ten"):
        for t, g in (("routes", "games"), ("drills", "combine")):
            for r, d in ((U.SIX, S.SIX), (U.AVG, S.S18), (U.TYPES, S.L4)): o = a[(a.group == g) & (a.description == d) & (a.what == w)].iloc[0]; m = get(t, r, w); O.append({"test": t, "row": r, "what": w, "now": m.value, "before": o.value, "difference": max(abs(m.value - o.value), abs(m.low - o.low), abs(m.high - o.high))})
        o = b[b.what == w].iloc[0]; m = get("position", U.TYPES, w); O.append({"test": "position", "row": U.TYPES, "what": w, "now": m.value, "before": o.value, "difference": max(abs(m.value - o.value), abs(m.low - o.low), abs(m.high - o.high))})
    return pd.DataFrame(O)


if __name__ == "__main__":
    lost() if "lost" in sys.argv else main()
