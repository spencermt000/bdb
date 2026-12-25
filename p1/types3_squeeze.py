"""v3.0 analyses 5: do milder squeezes keep sharp and mild movements apart? (CLAUDE_v3.0_analyses.md section 12, LOG.md 2026-12-25.) Only the preparing of 20 and 9 changes. Trial types, nothing is picked.

    .venv/bin/python -m p1.types3_squeeze            types and tables -> out/reports/v3/analyses/5_squeeze/
    .venv/bin/python -m p1.types3_squeeze scores     the "same label closer" scores of the features"""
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

from . import check1_setup as S1, feat3_final as X3, feat3_setup as S3, feat3_useful as U, feat3_useful_run as R, fixed4 as F, fixed4an as A4, fixed4an_run as N4, fixed4seq as Q, fixed4seq_run as S, pathneeded as PN, types3_make as K, types3_runs as X
from .common import load_config, out_dir
from .feat3_setup import COL

FLOOR = {"20": 8.6, "9": .17}; OWN = {"angle": "20", "speed": "9"}
VERSIONS = ("as now", "larger floor", "square root", "no squeeze"); AGAIN = "as now, other start"; TREES = (*VERSIONS, AGAIN); READ, MODES = ("sliding", "fixed"), ("same limit", "same number")
BANDS = {"angle": ("30 to 60", "60 to 90", "over 90"), "speed": ("lost", "gained")}; LINES = {"angle": (30., 15.), "speed": (1.5, .75)}; SHARP = 1.5; SLOW = 2.; QS = np.array([.1, .5, .9])


# ================================================================ preparing
def root(v): return np.sign(v) * np.sqrt(np.abs(v))


def scales():
    """version -> feature -> how it is prepared. Set on fixed windows, like the saved one."""
    now = X3.scaling(new=False); B = S3.load("back"); w = B.weight.to_numpy(); O = {}
    for v in VERSIONS:
        O[v] = dict(now)
        for k in FLOOR:
            if v == "as now": continue
            x = B[COL[k]].to_numpy(float); O[v][k] = U.fit(x, w, U.way(k), FLOOR[k]) if v == "larger floor" else U.fit(root(x) if v == "square root" else x, w, "plain", 0)
    return O


def prepared(V, scale, version, features):
    """windows x features as they are -> prepared by this version. Blank stays blank."""
    return np.stack([U.scaled(root(x) if version == "square root" and k in FLOOR else x, scale[k]) for k, x in zip(features, np.asarray(V, float).T)], 1)


# ================================================================ the types
_G = {}


def start(d):
    d = Path(d); numba.set_num_threads(1); _G.update({p.stem: np.load(p, mmap_mode="r") for p in d.glob("*.npy")}); _G["U"] = pd.read_parquet(d / "U.parquet"); _G["scale"] = json.loads((d / "scale.json").read_text()); _G["S"] = X.Sums(_G["U"].player.to_numpy(), _G["U"].position.to_numpy(str), (_G["U"].data == "games").to_numpy())


def ready(l, v, raw="V"):
    """All windows, this layer's prepared features. Rounded like the saved ones."""
    L = K.LAYERS[l]; return prepared(_G[raw][:, [X3.FINAL.index(k) for k in L]], _G["scale"][v], v, L).astype(np.float32).astype(float)


def w_tree(a):
    """One tree -> the types at each limit, and at each number asked."""
    v, l, r, numbers = a; q = _G["fixed"] if r == "fixed" else np.ones(len(_G["fixed"]), bool); Z = ready(l, v)[q]; ok = np.isfinite(Z).all(1); s = np.sqrt(1 / Z.shape[1]); w = K.weights(_G["U"].iloc[_G["at"][q][ok]]); T = F.Slicer(Z[ok] * s, w, int(v == AGAIN)); O = {}
    for k in K.LIMITS:
        for m, n in (("same limit", None), ("same number", numbers and numbers[k])):
            if m == "same number" and not n: continue
            C = T.types(k, n); O[v, l, r, k, m] = C[np.argsort(-np.bincount(F.nearest(Z[ok] * s, C)[0], w, len(C)), kind="stable")] / s
    return O


# ================================================================ the tables
def bands(l, x):
    """windows x bands: is this one sharp?"""
    a = np.abs(x); return np.stack([(a >= 30) & (a < 60), (a >= 60) & (a < 90), a >= 90], 1) if l == "angle" else np.stack([x <= -SHARP, x >= SHARP], 1)


def mild(l, x, line):
    """windows x bands: is this one mild, seen from that band?"""
    return np.repeat((np.abs(x) < line)[:, None], 3, 1) if l == "angle" else np.stack([x > -line, x < line], 1)


def share_in(t, m, w, n):
    """types x columns: the weighted share of a type's windows for which m holds."""
    b = np.bincount(t, w, n); return np.stack([np.bincount(t, w * c, n) for c in m.T], 1) / np.where(b > 0, b, np.nan)[:, None]


def w_table(a):
    key, C = a; v, l, r, k, m = key; S, n = _G["S"], len(_G["U"]); q = np.flatnonzero(_G["fixed"]) if r == "fixed" else np.arange(len(_G["fixed"])); at = _G["at"][q]; Z = ready(l, v)[q]; t = K.give(Z, C)[0]; w = _G["weight"][:, int(r == "fixed")][q]; V = _G["V"][q].astype(float); x = V[:, X3.FINAL.index(OWN[l])]; slow = V[:, X3.FINAL.index("1")] < SLOW; nt = len(C); base = dict(zip(("version", "layer", "reading", "limit", "mode"), key)); per = lambda c: np.bincount(at, c, n)
    ty, wide = [], None
    for j in range(nt):
        e = t == j; row = {**base, "type": j + 1, "share, %": 100 * w[e].sum() / w.sum(), "under 2 yd/s, %": 100 * w[e & slow].sum() / max(w[e].sum(), 1e-300)}
        for c, nm in (("20", "turn"), ("9", "speed change")):
            y = V[:, X3.FINAL.index(c)]
            for s, g in (("", e), (", under 2 yd/s", e & slow), (", from 2 yd/s", e & ~slow)): row |= {f"{nm}{s}, {b}": z for b, z in zip(("10%", "50%", "90%"), F.quantile(y[g], w[g], QS) if g.any() else [np.nan] * 3)}
        ty.append(row)
    ty = pd.DataFrame(ty); nm = "turn" if l == "angle" else "speed change"; B = bands(l, x); O = []
    for s, g in (("all", np.ones(len(x), bool)), ("under 2 yd/s", slow), ("from 2 yd/s", ~slow)):
        suf = "" if s == "all" else f", {s}"; wide = (ty[f"{nm}{suf}, 90%"] - ty[f"{nm}{suf}, 10%"]).to_numpy(); den = np.stack([per((c & g) * 1.) for c in B.T], 1); W = {"width of the type it is in": np.stack([per(np.where(c & g, wide[t], 0)) for c in B.T], 1)}
        for i, line in enumerate(LINES[l]): bad = share_in(t, mild(l, x, line), w, nt)[t] > .5; W[f"in a mild type, {('line', 'half the line')[i]}, %"] = 100 * np.stack([per((c & g & bad[:, u]) * 1.) for u, c in enumerate(B.T)], 1)
        for what, num in W.items():
            for side, d in S.draws(num, den).items(): O += [{**base, "windows": s, "band": b, "what": what, "side": side, **X.ends(d[:, u])} for u, b in enumerate(BANDS[l])]
    tn = np.full(len(q), -1); go = ~_G["noisy still"][q]; tn[go] = K.give(ready(l, v, "N")[q][go], C)[0]; p, u = (np.bincount(z[z >= 0], w[z >= 0], nt) / w.sum() for z in (t, tn)); luck = 100 * p @ u
    for side, d in S.draws(100. * per((t == tn) * 1.), per(np.ones(len(q)))).items(): O.append({**base, "windows": "all", "band": "", "what": "keeps its type, %", "side": side, **X.ends(d[:, 0])})
    return ty, O, {**base, "types": nt, "largest, %": ty["share, %"].max(), "keeps by luck, %": luck}


def w_raw(a):
    return [(lambda P: (P.is_still.to_numpy(), P[[COL[k] for k in X3.FINAL]].to_numpy(np.float32)))(X3.new_play(k, x, y, sc)) for sc, q in (a,) for k, x, y in q]


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:4.0f} s  {z}", flush=True); od, _ = K.where("5_squeeze"); W = K.windows(used=False); W = W[~W.is_LB].reset_index(drop=True); first = W.first_frame.to_numpy(); off = np.r_[np.flatnonzero(first == 0), len(W)]; at = np.repeat(np.arange(len(off) - 1), np.diff(off)); P = W.iloc[off[:-1]][["data", "play", "player", "position"]].reset_index(drop=True); go = ~W.is_still.to_numpy(); fx = (W["shift"] == 0).to_numpy(); SC = scales(); SC[AGAIN] = SC[VERSIONS[0]]; Path(od / "scaling_tried.json").write_text(json.dumps(SC, indent=1)); say(f"{len(P):,} plays, {go.sum():,} windows that move")
    Y = S1.load("noisy").set_index(["data", "id"]); g = Y.groupby(level=[0, 1], sort=False).indices; k, x, y = (Y[c].to_numpy() for c in ("k", "x_05", "y_05")); rows = [g[d, i] for d, i in zip(P.data, P.play)]
    with Pool(9) as pool: N = [q for o in pool.imap(w_raw, [(SC["as now"], [(k[q], x[q], y[q]) for q in rows[i:i + 200]]) for i in range(0, len(rows), 200)]) for q in o]
    say("noisy copies"); S = X.Sums(P.player.to_numpy(), P.position.to_numpy(str), (P.data == "games").to_numpy())
    with tempfile.TemporaryDirectory() as d:
        sv = lambda f, z: np.save(Path(d) / f"{f}.npy", z); P.to_parquet(Path(d) / "U.parquet"); (Path(d) / "scale.json").write_text(json.dumps(SC)); sv("V", W[[COL[c] for c in X3.FINAL]].to_numpy(float)[go]); sv("N", np.concatenate([q[1] for q in N])[go]); sv("noisy still", np.concatenate([q[0] for q in N])[go]); sv("fixed", fx[go]); sv("at", at[go]); per = [S.weight() / np.maximum(np.bincount(at, m, len(P)), 1) for m in (np.ones(len(W)), fx * 1.)]; sv("weight", np.stack([v[at[go]] for v in per], 1)); M = {}
        with Pool(9, start, (d,)) as pool:
            for o in pool.imap_unordered(w_tree, [("as now", l, r, None) for r in READ for l in K.LAYERS]): M |= o
            say("version 1's types"); old = K.load_types(K.where("setup")[0]); off_by = max(np.abs(M["as now", l, r, q, "same limit"] - old[l, r, q]).max() if len(M["as now", l, r, q, "same limit"]) == len(old[l, r, q]) else np.inf for l in K.LAYERS for r in READ for q in K.LIMITS); say(f"version 1 against the saved types: at most {off_by:.1e} apart"); assert off_by < 1e-9; num = {(l, r): {q: len(M["as now", l, r, q, "same limit"]) for q in K.LIMITS} for l in K.LAYERS for r in READ}
            for o in pool.imap_unordered(w_tree, [(v, l, r, num[l, r]) for r in READ for v in TREES[1:] for l in K.LAYERS]): M |= o
            say("every version's types")
            np.savez(od / "types_tried.npz", **{"|".join(map(str, q)): C for q, C in M.items()}); T, O, I = zip(*pool.imap_unordered(w_table, sorted(M.items(), key=lambda q: -len(q[1])), chunksize=1))
    k0 = ["layer", "reading", "mode", "limit"]; o = lambda D, *more: D.assign(i=D.version.map(TREES.index)).sort_values([*k0, "i", *more], kind="stable").drop(columns="i"); o(pd.concat(T), "type").to_csv(od / "types.csv", index=False); o(pd.DataFrame([r for q in O for r in q])).to_csv(od / "sharp_and_noise.csv", index=False); o(pd.DataFrame(I)).to_csv(od / "sets.csv", index=False); say("saved")


# ================================================================ same label closer
def scores(od=None, more=None):
    """As feat3_final.main, its main check, with 20 and 9 prepared in 4 ways. more: other versions (name -> how every feature is prepared) next to them."""
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:4.0f} s  {z}", flush=True); od = od or K.where("5_squeeze")[0]; cfg = load_config(); rep = cfg["paths"]["out"] / "reports/layers"; ref = N4.references(rep / "fixed4", rep / "fixed4_v3"); Z, tests, L = R.choose(False); numba.set_num_threads(10); SC = {**scales(), **(more or {})}; versions = tuple(SC)
    Y = S1.load("noisy"); k, x, y = (Y[c].to_numpy() for c in "kxy"); g = Y.groupby(["data", "id"], sort=False).indices; J = [(k[q], x[q], y[q], u, d == "games") for d, i, u in zip(Z.data, Z.id, Z.use) for q in (g[d, i],)]
    with Pool(9) as pool: out = pool.map(R.w_play, J, chunksize=60)
    raw = [{"how": "plain", "floor": 0., "low": -np.inf, "high": np.inf, "mean": 0., "sd": 1.}] * len(U.USED); b18 = pd.read_csv(rep / "fixed4_sequences/tables/speed_groups.csv")["from"].to_numpy()[1:]; sets = {(v, c): X3.strings(Z, out, v, m, raw, ref, b18) for v in ("whole", "cut") for c, m in X3.KINDS.items()}; ix = [U.USED.index(q) for q in X3.FINAL]; X_ = {(s, v): prepared(p["X"][:, ix], SC[v], v, X3.FINAL) for s, p in sets.items() for v in versions}; say("strings of windows")
    B = S3.load("back"); V0 = B[[COL[q] for q in X3.FINAL]].to_numpy(float); w0 = B.weight.to_numpy(); P0 = {v: prepared(V0, SC[v], v, X3.FINAL) for v in versions}; ROW = {(r, v): [X3.FINAL.index(q) for q in c] for r, c in X3.NEW.items() for v in versions}; C = {(r, v): U.random_gap(P0[v][:, c], w0) for (r, v), c in ROW.items()}; player, position, use_ = Z.player.to_numpy(), Z.position.to_numpy(str), Z.use.to_numpy(); D_ = {}
    for kind in X3.KINDS:
        for test in R.MAINS:
            ps = test == "position"; s = ("cut" if ps else "whole", kind); p = sets[s]; I = tests[test]; lab = np.unique(position[I] if ps else Z.label.to_numpy(str)[I], return_inverse=True)[1]; pn, pl = np.unique(player[I], return_inverse=True); ok = Q.similar(use_[I]) & (pl[:, None] != pl[None]); use = Q.scored(ok, lab, pl)
            a = np.unique(L.player[L.group == "games"]) if test == "routes" else np.unique(L.player[L.group == test]) if not ps else np.unique(player[np.concatenate([v for q, v in tests.items() if q.startswith("position")])]); st = pd.Series(position, player)[lambda z: ~z.index.duplicated()].reindex(a).to_numpy(str) if ps else np.zeros(len(a), int); cnt = A4.redraws(st, R.DRAWS, seed=S.SEED).T[np.searchsorted(a, pn)].astype(float); pos = position[I]; mean = (lambda z: PN.positions_equal(z[use], pl[use], pos[use], cnt)) if ps else (lambda z: Q.per_player(z[use], pl[use], cnt))
            for (r, v), c in ROW.items(): D = U.plays_apart(p["off"][I], p["n"][I], p["still"], np.ascontiguousarray(X_[s, v][:, c]), C[r, v], ok, U.STRICT); z = Q.checks(D, lab, ok, use, pl, cnt); D_.update({(kind, test, r, v, n): 100 * mean(z[j]) for j, n in enumerate(("closer", "ten"))})
        say(kind)
    for q in [q for q in D_ if q[1] == R.POS[0]]: D_[q[0], "drills", *q[2:]] = np.mean([D_[q[0], z, *q[2:]] for z in R.POS], 0)
    O = pd.DataFrame([{**dict(zip(("kind", "test", "list", "version", "what"), q)), **X.ends(d), **{f"against now{n}": z for n, z in zip(("", " low", " high"), X.ends(d - D_[(*q[:3], "as now", q[4])]).values())}} for q, d in D_.items()]); O.to_csv(od / "scores.csv", index=False)
    old = pd.read_csv(X3.folder("check") / "results.csv"); m = O[O.version == "as now"].merge(old[old.check == "main"], left_on=["kind", "test", "list", "what"], right_on=["kind", "test", "row", "what"], suffixes=("", "_old")); d = np.abs(m[["value", "low", "high"]].to_numpy() - m[["value_old", "low_old", "high_old"]].to_numpy()).max(); say(f"{len(m)} saved scores made again, largest difference {d:.1e}"); assert len(m) == (O.version == "as now").sum() and d < 1e-6


if __name__ == "__main__":
    scores() if "scores" in sys.argv else main()
