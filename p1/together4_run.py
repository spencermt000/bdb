"""All four layers together: the numbers of part 4 (LOG.md, 2026-12-23). Everything saved before is only read.

    .venv/bin/python -m p1.together4_run               -> out/reports/layers/together_4/
    .venv/bin/python -m p1.together4_run sample OUT    every 8th player
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import fixed4v3 as E, layer4v1 as V4, together as G, together4 as T, together_tables as TT, turnv1 as V
from .common import load_config, out_dir
from .together_run import allowed, tracking

SEED, FOLDS, LAYERS = 20261223, 5, ("path", "speed", "angle")
SIZE = {"path": 182, "speed": 157, "angle": 49, "layer 4": 19}
SIDES = ("games", "combine")
CORES = max(os.cpu_count() - 4, 2)


def where():
    if "sample" in sys.argv:
        d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "layers", "together_4"), False


def w_play(t):
    """The three settled layers of one play at every frame, and their cuts."""
    k, x, y = t["k"], t["x"], t["y"]; L = G.path_layer(k, x, y, G.settled()[0]); s, a, e = G.speed_layer(k, x, y); c, h, kn, _, _ = G.angle_layer(k, x, y); A = V.cut_and_type(k, x, y, t["left"], t["defense"]); n = len(s); ty = [G.path_types(L)[0], G.speed_types(s, a, e), A.type.to_numpy()]; b = [L["frame"], e, kn]; z = [T.at_frames(q, u, n) for q, u in zip(b, ty)]; return {"types": np.stack([q[0] for q in z], 1).astype(np.int16), "last": np.stack([q[1] for q in z], 1), "far": np.stack([q[2] for q in z], 1).astype(np.float32), "cuts": G.cuts_of(*b), "hold": int(h), "list": ty}


def check_saved(rep, out, I):
    """The three layers' types against the saved files, play by play."""
    s = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet"); a = pd.read_parquet(rep / "angle/v1_final/pieces.parquet"); s = s.assign(id=s.play_or_rep, i0=s.start_frame, type=s.type_plain, data=np.where(s.side == "game", "games", "combine")); a = a.assign(i0=a.first_frame); p = pd.read_parquet(rep / "path/step4/segment_types.parquet", filters=[("method", "==", "C yards"), ("level", "==", "few"), ("limit", "==", .04)], columns=["id", "i0", "type"]).assign(data="games"); q = pd.read_parquet(rep / "path/step6/combine_segments.parquet", columns=["id", "i0", "type"]).assign(data="combine"); O = []
    for j, z in enumerate((pd.concat([p, q]), s, a)):
        z = z[["data", "id", "i0", "type"]].sort_values(["data", "id", "i0"], kind="stable"); g = {k: v.to_numpy() for k, v in z.groupby(["data", "id"]).type}; bad = sum(not np.array_equal(out[i]["list"][j], g.get(k, [])) for i, k in enumerate(zip(I.data, I.id))); O.append({"layer": LAYERS[j], "plays and reps": len(I), "with another type than saved": bad})
    return pd.DataFrame(O)


# ---------------------------------------------------------------- overlap
def _init(q):
    global D
    D = q


def shuffled(m, how, rng):
    """Row numbers that give every moment the other layers' types of another moment, inside its play or its position."""
    key = D["play"][m] if how == "play" else D["pos"][m]; o = np.argsort(key, kind="stable"); r = np.empty(len(o), int); r[o] = np.lexsort((rng.random(len(o)), key)); return r


def w_known(a):
    """One guess: target from sources, on the moments m, for players not learned from. -> per player: hit, log loss, log loss of the plain shares, always the most common."""
    name, side, rows, tgt, src, how, far = a; m = np.flatnonzero(D["side"] == side); m = m[D["done"][m] == (rows == "main")]; y, w, pl = D[tgt][m].astype(int), D["w"][m], D["player"][m]; w = w / w.mean(); X = np.stack([D[s][m] for s in src], 1).astype(int)
    if how: X = X[shuffled(m, how, np.random.default_rng(SEED))]
    K, Z, fold = SIZE[tgt], np.zeros((len(m), 4)), D["fold"][m]
    for f in range(FOLDS):
        q, n = fold != f, fold == f
        if len(src) == 1: p, base = T.lookup(X[q, 0], y[q], w[q], X[n, 0], K, SIZE[src[0]])
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier as H
            base = T.lookup(X[q, 0], y[q], w[q], X[n, 0], K, SIZE[src[0]])[1]; A = np.c_[X, D["far"][m]] if far else X; c = [i < len(src) for i in range(A.shape[1])]; h = H(max_iter=40, learning_rate=.15, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=5., categorical_features=c, early_stopping=False, random_state=0).fit(A[q], y[q], w[q]); p = np.full((n.sum(), K), 1e-6); p[:, h.classes_.astype(int)] = h.predict_proba(A[n]); p = .999 * p / p.sum(1, keepdims=True) + .001 * base
        r = np.arange(n.sum()); Z[n] = np.c_[p.argmax(1) == y[n], -np.log(p[r, y[n]]), -np.log(base[y[n]]), y[n] == base.argmax()]
    return (name, side, rows, tgt, how, far), len(m), T.per_player(Z, pl, D["P"])


def w_left(a):
    """The scaled features when the types are known: squared miss per player, and when nothing is known."""
    name, side, src, how = a; m = np.flatnonzero((D["side"] == side) & D["done"] & (D["layer 4"] > 0)); y, w, pl = D["Z"][m], D["w"][m], D["player"][m]; X = np.stack([D[s][m] for s in src], 1).astype(int); fold = D["fold"][m]; O = np.zeros((len(m), 12))
    if how: X = X[shuffled(m, how, np.random.default_rng(SEED))]
    for f in range(FOLDS):
        q, n = fold != f, fold == f; mean = w[q] @ y[q] / w[q].sum(); O[n, 6:] = (y[n] - mean) ** 2
        for j in range(6):
            if len(src) == 1: c = np.bincount(X[q, 0], w[q] / w[q].mean(), SIZE[src[0]]); g = (np.bincount(X[q, 0], w[q] / w[q].mean() * y[q, j], SIZE[src[0]]) + 20 * mean[j]) / (c + 20); O[n, j] = (y[n, j] - g[X[n, 0]]) ** 2
            else:
                from sklearn.ensemble import HistGradientBoostingRegressor as H
                O[n, j] = (y[n, j] - H(max_iter=80, learning_rate=.15, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=5., categorical_features=[True] * len(src), early_stopping=False, random_state=0).fit(X[q], y[q, j], w[q]).predict(X[n])) ** 2
    return (name, side, how), len(m), T.per_player(O, pl, D["P"])


def overlap(od, B, say):
    """B: arrays of all moments. -> tables."""
    A3 = LAYERS; J = []
    for s in SIDES:
        for r in ("main", "rest"): J += [(f"{l} types", s, r, "layer 4", (l,), None, False) for l in A3] + [("all three", s, r, "layer 4", A3, None, False)]
        J += [("all three and how far into each piece", s, "main", "layer 4", A3, None, True)]; J += [(f"{l} types", s, "main", "layer 4", (l,), h, False) for l in A3 for h in ("play", "position")] + [("all three", s, "main", "layer 4", A3, h, False) for h in ("play", "position")]; J += [("layer 4 types", s, "main", l, ("layer 4",), h, False) for l in A3 for h in (None, "play")]
    F_ = [(n, s, src, h) for s in SIDES for n, src in ((*[(f"{l} types", (l,)) for l in A3], ("all three", A3), ("layer 4's own types", ("layer 4",)))) for h in ((None, "play") if n != "layer 4's own types" else (None,))]
    J.sort(key=lambda a: (len(a[4]) == 1, a[1] != "games")); F_.sort(key=lambda a: (len(a[2]) == 1, a[1] != "games"))
    with Pool(CORES, initializer=_init, initargs=(B,)) as pool: a = pool.map_async(w_known, J, chunksize=1); b = pool.map_async(w_left, F_, chunksize=1); a, b = a.get(), b.get()
    say("overlap"); O, keep = [], {}; DR = B["draws"]; rg = lambda v: (v[0], *np.nanquantile(v[1:], (.025, .975)))
    for (name, side, rows, tgt, how, far), n, A in a:
        v = T.over_positions(A, B["pl_pos"], DR); gone = 100 * (1 - v[:, 1] / v[:, 2]); keep[name, side, rows, tgt, how] = gone, 100 * v[:, 0]; g, h = rg(gone), rg(100 * v[:, 0]); O.append({"data": side, "moments": rows, "guessed": tgt, "from": name, "shuffled": how or "", "pieces": n, "uncertainty gone, %": g[0], "low": g[1], "high": g[2], "guessed right, %": h[0], "right, low": h[1], "right, high": h[2], "always the most common, %": 100 * v[0, 3]})
    O = pd.DataFrame(O); O["above the shuffle inside the play"] = [((d := keep[r["from"], r.data, r.moments, r.guessed, None][0] - keep[k][0])[0]) if r.shuffled == "" and (k := (r["from"], r.data, r.moments, r.guessed, "play")) in keep else np.nan for _, r in O.iterrows()]; O.sort_values(["data", "guessed", "moments", "shuffled"], ascending=[False, True, True, True]).to_csv(od / "tables/1_overlap.csv", index=False); L = []
    for (name, side, how), n, A in b:
        v = T.over_positions(A, B["pl_pos"], DR); q = 100 * v[:, :6] / v[:, 6:]; q = np.c_[q, 100 * v[:, :6].sum(1) / v[:, 6:].sum(1)]; L += [{"data": side, "known": name, "shuffled": how or "", "feature": f, "pieces": n, "left, %": q[0, j], "low": np.quantile(q[1:, j], .025), "high": np.quantile(q[1:, j], .975)} for j, f in enumerate((*V4.FEATURES, "all six"))]
    pd.DataFrame(L).to_csv(od / "tables/2_features_left.csv", index=False)


# ---------------------------------------------------------------- cuts, turns, beats, combinations
def cut_table(od, I, P4, out, B, D4):
    """Does the layer 4 type change more at the other layers' cuts?"""
    rng = np.random.default_rng(SEED); names = (*LAYERS, "any of the three", "two or more"); LAG = (-2, -1, 0, 1, 2); n = len(I); acc = {}
    pl = I.pi.to_numpy()
    for i in range(n):
        t = P4[i]; J = len(t) - 1
        if J < 2: continue
        ch = np.c_[t[1:] != t[:-1], D4[t[1:], t[:-1]]].astype(float); hold, N_ = out[i]["hold"], len(out[i]["types"])
        def mark(cuts):
            H = np.zeros((3, J + 6), int)
            for j, c in enumerate(cuts): b = T.border_of(c); H[j, b[(b >= 0) & (b < J + 6)]] = 1
            return H
        def tell(kind, H):
            for q, name in enumerate(names):
                h = H[q] > 0 if q < 3 else H.sum(0) >= (1 if q == 3 else 2)
                for lag in LAG if kind == "real" else (0,):
                    b = np.arange(1, J + 1) - lag; z = np.where(b >= 0, h[np.clip(b, 0, J + 5)], False)
                    a = acc.setdefault((kind, name, lag), np.zeros((B["P"], 6))); a[pl[i]] += (z.sum(), *ch[z].sum(0), (~z).sum(), *ch[~z].sum(0))
        tell("real", mark(out[i]["cuts"]))
        for _ in range(10): lo = 1; w = max(N_ - 2, 1); tell("moved", mark([lo + (c - lo + rng.integers(w)) % w for c in out[i]["cuts"]]))
    O, DV = [], {}
    for (kind, name, lag), a in acc.items():
        ok = (a[:, 0] > 0) & (a[:, 3] > 0); s = lambda c, d: np.where(ok, a[:, c] / np.maximum(a[:, d], 1), np.nan); A = np.c_[s(1, 0), s(4, 3), s(2, 0), s(5, 3)]; A = np.c_[A, A[:, 0] - A[:, 1], A[:, 2] - A[:, 3]]
        for side in SIDES:
            m = B["pl_side"] == side; v = T.over_positions(A[m], B["pl_pos"][m], B["draws"][:, m]); r = lambda j, f=1: (f * v[0, j], *(f * np.nanquantile(v[1:, j], (.025, .975)))); c, g = r(4, 100), r(5); DV[side, name, kind, lag] = v[:, 4:6]; O.append({"data": side, "cuts": kind, "layer": name, "borders later": lag, "borders with a cut": int(a[m, 0].sum() / (10 if kind == "moved" else 1)), "changes at a cut, %": 100 * v[0, 0], "elsewhere, %": 100 * v[0, 1], "difference": c[0], "low": c[1], "high": c[2], "gap at a cut": v[0, 2], "gap elsewhere": v[0, 3], "gap difference": g[0], "gap low": g[1], "gap high": g[2]})
    pd.DataFrame(O).to_csv(od / "tables/3_cuts.csv", index=False); Y = []
    for side in SIDES:
        for name in names: d = DV[side, name, "real", 0] - DV[side, name, "moved", 0]; lo, hi = np.nanquantile(d[1:], (.025, .975), axis=0); Y.append({"data": side, "layer": name, "real minus moved, points": 100 * d[0, 0], "low": 100 * lo[0], "high": 100 * hi[0], "gap, real minus moved": d[0, 1], "gap low": lo[1], "gap high": hi[1]})
    d = pd.DataFrame(Y); d.to_csv(od / "tables/3_cuts_real_minus_moved.csv", index=False)


def turn_tables(od, I, P4, B, F_, ty):
    """Before, during and after fast turns; and the three beats in the strings of types."""
    row = {k: i for i, k in enumerate(zip(I.data, I.id))}; F_ = F_[F_.slope > 101.]; main = F_[(F_.kind == "main") & (F_.position != "LB")]; pl = I.pi.to_numpy(); PH = ("before", "during", "after"); A = {p: np.zeros((B["P"], 39)) for p in PH}; prof = np.zeros((B["P"], 9, 39)); rng = np.random.default_rng(SEED); sl, sp, tu = (ty[k] for k in ("slowing", "speeding", "turning")); Q = np.zeros((B["P"], 13)); ones = np.eye(19)
    full = lambda t, d: (tu[t[d]].any(), sl[t[max(d[0] - 2, 0):d[-1] + 1]].any(), sp[t[d[0]:d[-1] + 3]].any(), T.beats(t, sl, sp, tu)[d].any())
    for r in main.itertuples():
        i = row.get((r.data, r.id))
        if i is None: continue
        t = P4[i]; d = T.during(r.first_frame, r.last_frame, len(t))
        if not len(d): continue
        own = np.bincount(t, minlength=19) / len(t); p = pl[i]
        for ph, j in zip(PH, (np.arange(d[0] - 3, d[0]), d, np.arange(d[-1] + 1, d[-1] + 4))):
            j = j[(j >= 0) & (j < len(t))]
            if len(j): o = np.bincount(t[j], minlength=19) / len(j); A[ph][p] += (*o, *own, 1)
        mid = min(int((r.first_frame + r.last_frame) / 2 // T.M), len(t) - 1)
        for u in range(-4, 5):
            if 0 <= mid + u < len(t): prof[p, u + 4] += (*ones[t[mid + u]], *own, 1)
        e = np.mean([full(rng.permutation(t), d) for _ in range(20)], 0); rest = np.setdiff1d(np.arange(len(t)), d); k = []
        for _ in range(20): z = t.copy(); z[rest] = rng.permutation(t[rest]); k.append(full(z, d))
        Q[p] += (*full(t, d), *e, *np.mean(k, 0), 1)
    O, W = [], []; ok = lambda a, side: B["pl_side"] == side
    for side in SIDES:
        m = B["pl_side"] == side
        def go(a):
            c = np.where(a[m, -1:] > 0, a[m, :-1] / np.maximum(a[m, -1:], 1), np.nan); return 100 * T.over_positions(np.c_[c[:, :19], c[:, 19:], c[:, :19] - c[:, 19:]], B["pl_pos"][m], B["draws"][:, m])
        for ph in PH: v = go(A[ph]); lo, hi = np.nanquantile(v[1:, 38:], (.025, .975), axis=0); O += [{"data": side, "when": ph, "turns": int(A[ph][m, -1].sum()), "type": k, "share, %": v[0, k], "random order, %": v[0, 19 + k], "difference": v[0, 38 + k], "low": lo[k], "high": hi[k]} for k in range(19)]
        for u in range(9): v = go(prof[:, u]); W += [{"data": side, "pieces from the turn": u - 4, "type": k, "share, %": v[0, k], "random order, %": v[0, 19 + k]} for k in range(19)]
    pd.DataFrame(O).to_csv(od / "tables/4_fast_turns.csv", index=False); pd.DataFrame(W).to_csv(od / "tables/4_profile.csv", index=False)
    # ---- the other way: beats in every string, and whether a fast turn is there
    by = {k: [(int(a), int(b)) for a, b in zip(g.first_frame, g.last_frame)] for k, g in F_.groupby(["data", "id"])}; E_ = np.zeros((B["P"], 7))
    for i, (d, n_) in enumerate(zip(I.data, I.id)):
        t = P4[i]; m = len(t)
        if m < 3: continue
        hit = np.zeros(m + 1, bool)
        for a, b in by.get((d, n_), []):
            q = T.during(a, b, m)
            if len(q): hit[max(q[0] - 1, 0):q[-1] + 2] = True
        g = T.events(T.beats(t, sl, sp, tu)); u = T.events(tu[t]); E_[pl[i], :4] += (len(g), sum(hit[a:b + 1].any() for a, b in g), len(u), sum(hit[a:b + 1].any() for a, b in u)); f = [T.events(T.beats(rng.permutation(t), sl, sp, tu)) for _ in range(10)]; E_[pl[i], 4:] += (np.mean([len(z) for z in f]), np.mean([sum(hit[a:b + 1].any() for a, b in z) for z in f]), 1)
    S = []
    for side in SIDES:
        m = B["pl_side"] == side; ps, dr = B["pl_pos"][m], B["draws"][:, m]; q = Q[m]; v = 100 * T.over_positions(np.where(q[:, 12:] > 0, q[:, :12] / np.maximum(q[:, 12:], 1), np.nan), ps, dr); e = E_[m]; rt = lambda a, b: np.where(e[:, b] > 0, e[:, a] / np.maximum(e[:, b], 1e-9), np.nan)[:, None]; x = T.over_positions(np.c_[100 * rt(1, 0), 100 * rt(3, 2), 100 * rt(5, 4), rt(0, 6), rt(4, 6)], ps, dr); r = lambda z: dict(zip(("value", "low", "high"), (z[0], *np.nanquantile(z[1:], (.025, .975))))); N = int(q[:, 12].sum())
        for j, w in enumerate(("a turning type during the turn", "a slowing type up to 2 pieces before, or during", "a speeding-up type during, or up to 2 pieces after", "all three beats in order")): S += [{"data": side, "what": f"fast turns with {w}, %", "n": N, **r(v[:, j]), "random order": v[0, 4 + j], "turn kept, the rest in random order": v[0, 8 + j], **{f"minus that, {a}": z for a, z in (("difference", v[0, j] - v[0, 8 + j]), *zip(("low", "high"), np.nanquantile(v[1:, j] - v[1:, 8 + j], (.025, .975))))}}]
        S += [{"data": side, "what": "beats in the strings that are at a fast turn, %", "n": int(e[:, 0].sum()), **r(x[:, 0]), "random order": x[0, 2]}, {"data": side, "what": "any turning type that is at a fast turn, %", "n": int(e[:, 2].sum()), **r(x[:, 1]), "random order": np.nan}, {"data": side, "what": "beats per play or rep", "n": int(e[:, 6].sum()), **r(x[:, 3]), "random order": x[0, 4]}]
    pd.DataFrame(S).to_csv(od / "tables/4_beats.csv", index=False)


def combinations(od, B, X):
    """X: frames x (side, path, speed, angle, layer 4, direction group), LB out."""
    O = []
    for s, side in enumerate(SIDES):
        z = X[X[:, 0] == s]
        for name, c in (("path types alone", [1]), ("speed types alone", [2]), ("angle types alone", [3]), ("layer 4 types alone", [4]), ("path, speed and angle", [1, 2, 3]), ("all four", [1, 2, 3, 4]), ("all four, with direction", [1, 2, 3, 4, 5])):
            k = np.zeros(len(z), np.int64)
            for j in c: k = k * 200 + z[:, j]
            u, n = np.unique(k, return_counts=True); O.append({"data": side, "types": name, "frames": len(z), "different combinations": len(u), "hold half of the frames": T.holding(n), "hold 90%": T.holding(n, .9), "largest, % of frames": 100 * n.max() / len(z), "seen in one frame only": int((n == 1).sum())})
    pd.DataFrame(O).to_csv(od / "tables/5_combinations.csv", index=False)


# ---------------------------------------------------------------- pairs to draw
def pairs(od, m, g3, D4):
    """m: moments that may be drawn. g3: gap tables. -> 8 pairs with the same layer 4 type and very different others, 8 the other way around."""
    rng = np.random.default_rng(SEED); O = []
    for side in SIDES:
        q = m[m.data == side].reset_index(drop=True); t = q[[*LAYERS, "layer 4"]].to_numpy(); pl = q.player.to_numpy(); a, b = rng.integers(len(q), size=(2, 40000)); a, b = a[pl[a] != pl[b]], b[pl[a] != pl[b]]; av = [g3[l][t[a, j], t[b, j]].mean() for j, l in enumerate(LAYERS)]; gap = lambda a, b: sum(g3[l][t[a, j], t[b, j]] / av[j] for j, l in enumerate(LAYERS)) / 3; top3, top4 = np.quantile(gap(a, b), .9), np.quantile(D4[t[a, 3], t[b, 3]], .9); used = set(); n = 0
        while n < 4:
            i = rng.integers(len(q)); c = np.flatnonzero((t[:, 3] == t[i, 3]) & (pl != pl[i]) & (t[:, :3] != t[i, :3]).all(1)); c = c[gap(np.full(len(c), i), c) >= top3] if len(c) else c
            if not len(c) or pl[i] in used: continue
            j = rng.choice(c); used |= {pl[i], pl[j]}; O.append((side, "same layer 4, others different", n, i, j, gap(i, j), D4[t[i, 3], t[j, 3]], q)); n += 1
        key = (t[:, 0].astype(np.int64) * 1000 + t[:, 1]) * 1000 + t[:, 2]; o = np.argsort(key, kind="stable"); e = np.flatnonzero(np.diff(np.r_[-1, key[o], -1])); C = []
        for x, y in zip(e[:-1], e[1:]):
            r = o[x:y]
            if len(r) > 1: r = r if len(r) <= 200 else rng.choice(r, 200, replace=False); u, v = np.triu_indices(len(r), 1); k = (pl[r[u]] != pl[r[v]]) & (D4[t[r[u], 3], t[r[v], 3]] >= top4); C.append(np.c_[r[u[k]], r[v[k]]])
        C = np.concatenate(C); n = 0
        while n < 4:
            i, j = C[rng.integers(len(C))]
            if pl[i] in used or pl[j] in used: continue
            used |= {pl[i], pl[j]}; O.append((side, "others the same, layer 4 different", n, i, j, 0., D4[t[i, 3], t[j, 3]], q)); n += 1
        print(side, "pairs to draw from: same three types, layer 4 very different:", len(C), "lines", round(top3, 2), round(top4, 2))
    pd.DataFrame([{"data": s, "kind": k, "pair": n, **{f"{c}_{w}": q[c].iloc[z] for w, z in (("a", i), ("b", j)) for c in ("id", "player", "position", "piece", "first_frame", *LAYERS, "layer 4", "name")}, "gap in the other three (1 = average)": g, "gap in layer 4": h} for s, k, n, i, j, g, h, q in O]).to_csv(od / "tables/6_pairs.csv", index=False)


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); rep = cfg["paths"]["out"] / "reports"; od, sample = where(); (od / "tables").mkdir(exist_ok=True); (od / "work").mkdir(exist_ok=True); u, r = allowed(cfg); u, r = u[u.pos_group != "LB"], r[r.pos_group != "LB"]
    if sample: u, r = u[u.nfl_id % 8 == 0], r[r.nfl_id % 8 == 0]
    tr = tracking(cfg, u, r); P = pd.read_parquet(rep / "layers/fixed4_v1_final/pieces.parquet"); I = pd.DataFrame({k: [t[k] for t in tr] for k in ("data", "id", "player", "position")})
    with Pool(CORES) as pool: out = pool.map(w_play, tr, chunksize=50)
    C = check_saved(rep, out, I); print(C.to_string()); C.to_csv(od / "tables/check.csv", index=False); assert not C.iloc[:, 2].any(); say(f"{len(I):,} plays and reps, the three layers equal the saved ones")
    w = I.groupby(["data", "player"], sort=True).position.first().reset_index(); I["pi"] = pd.MultiIndex.from_frame(I[["data", "player"]]).map({k: i for i, k in enumerate(zip(w.data, w.player))}); row = {k: i for i, k in enumerate(zip(I.data, I.id))}; P["play"] = [row.get(k, -1) for k in zip(P.data, P.id)]; P = P[P.play >= 0].sort_values(["play", "piece"], kind="stable").reset_index(drop=True); g = P.data == "games"; P["name"] = np.where(g, P.games_type_with_direction, P.combine_type_with_direction); P["group"] = np.where(g, P.games_direction_group, P.combine_direction_group); P4 = {i: v.to_numpy() for i, v in P.groupby("play").type}; P4 = [P4.get(i, np.zeros(0, int)) for i in range(len(I))]; at = P.first_frame.to_numpy() + 2; pp = P.play.to_numpy(); off = np.r_[0, np.cumsum([len(o["types"]) for o in out])]; al = {k: np.concatenate([o[k] for o in out]) for k in ("types", "last", "far")}; z = off[pp] + at; ty, la, fa = al["types"][z], al["last"][z], al["far"][z]
    for j, l in enumerate(LAYERS): P[l] = ty[:, j]
    P["layer 4"] = P.type; P["done"] = ~la.any(1); side = P.data.to_numpy(str); fold = np.random.default_rng(SEED).permutation(len(w)) % FOLDS; pos = P.position.to_numpy(str); n_ = P.groupby(["data", "position"]).piece.transform("size").to_numpy(); arr = {k: np.asarray(V4.types()[k]) for k in ("floor", "low", "high", "mean", "sd")}; old = pd.read_parquet(rep / "layers/fixed4/pieces.parquet", columns=["data", "id", "piece", "turn variation", "turn range", "net turn", "bulge", "straight / actual", "speed range", "speed variation", "acceleration range", "sideways acceleration", "jerk", "SPARC", "net_speed_change"]); old = P[["data", "id", "piece"]].merge(old, on=["data", "id", "piece"], how="left", validate="1:1"); Z = E.scaled(old.iloc[:, 3:14].to_numpy(), old.net_speed_change.to_numpy(), arr, dict(zip(("floor", "low", "high", "sd"), V4.types()["net_speed_change_scaling"])))[:, E.columns("E")]
    pq = P.play.map(I.pi).to_numpy(); B = {"side": side, "pos": np.char.add(np.char.add(side, " "), pos), "play": pp, "player": pq, "P": len(w), "fold": fold[pq], "w": 1 / n_, "done": P.done.to_numpy(), "far": fa, "Z": np.nan_to_num(Z), **{l: P[l].to_numpy() for l in (*LAYERS, "layer 4")}, "pl_pos": (w.data + " " + w.position).to_numpy(str), "pl_side": w.data.to_numpy(str)}; B["draws"] = T.redraws(B["pl_pos"], 200 if sample else 1000, SEED)
    pd.DataFrame([{"data": s, "layer 4 pieces": int((side == s).sum()), "none cut off by the end, %": 100 * P.done[side == s].mean(), **{f"{l} piece cut off, %": 100 * la[side == s, j].mean() for j, l in enumerate(LAYERS)}} for s in SIDES]).to_csv(od / "tables/moments.csv", index=False); D4 = V4.types()["gaps_with_still"]; tb = pd.read_csv(rep / "layers/fixed4_v1_final/types.csv"); ty_ = {"slowing": np.r_[False, tb.middle_net_speed_change <= T.SLOWING], "speeding": np.r_[False, tb.middle_net_speed_change >= T.SPEEDING], "turning": np.r_[False, tb.middle_net_turn >= T.TURNING]}; print({k: np.flatnonzero(v).tolist() for k, v in ty_.items()}); say("moments")
    cut_table(od, I, P4, out, B, D4); say("cuts"); turn_tables(od, I, P4, B, TT.load_turns(rep / "layers/together/work"), ty_); say("turns and beats")
    f = np.concatenate([np.arange(len(t) * T.M) + off[i] for i, t in enumerate(P4)]); X = np.c_[np.repeat((side == "combine").astype(int), T.M), al["types"][f], np.repeat(P.type.to_numpy(), T.M), np.repeat(P.group.to_numpy(), T.M)]; combinations(od, B, X); q = P[P.done & ~P.is_slow_piece & ~P.is_still & ~P.tracking_jump & (P.path > 0) & (P.angle > 0)]; gt = np.load(rep / "layers/fixed4_sequences/work/gap_tables.npz"); pairs(od, q, {l: gt[l] for l in LAYERS}, D4); P[["data", "id", "player", "position", "piece", "first_frame", "type", "name", *LAYERS, "done"]].to_parquet(od / "work/moments.parquet", index=False); say("combinations and pairs")
    if "fast" not in sys.argv: overlap(od, B, say)
    say("done")


if __name__ == "__main__":
    main()
