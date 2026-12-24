"""Angle layer: do the pieces add anything useful to path and speed? Numbers and tables (LOG.md, 2026-12-23). Settled curves and types are only read.

    .venv/bin/python -m p1.useful_run sample     a third of the players, sets 1 and 2 only: picks the model -> out/reports/angle/turns/useful/picked.json
    .venv/bin/python -m p1.useful_run            the full run with that model
    .venv/bin/python -m p1.useful_run direction  follow-up: is it more than direction?
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from . import angle_path as A, data, useful as U
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .turning_run import SIX

STRENGTHS, FOLDS, REPS, SHUFFLES, DRAWS, SPLITS, LEAST_PLAYS = (.003, .01, .03, .1, .3, 1.), 5, 3, 3, 1000, 10, 20
QUESTIONS = ("1. WR route", "2. position", "3. drill", "4. own other half", "5. combine to field")
GAIN = dict(zip(QUESTIONS, (1, 1, 1, 3, 3)))
ONE, TWO, THREE, FOUR, FAIR, FIVE = "1. types", "2. types and plain numbers", "3. with angle", "4. with shuffled angle", "4, fair. shuffled more widely", "5. angle alone"
NUM = ("number of pieces", *U.ANGLE)
BOTH = "both angles"


def w_layers(a):
    return U.layers(*a)


def init(d):
    global D
    D = d


# ---------------------------------------------------------------- columns of a set
def columns(d, v, name, seed):
    """d: one data set with its blocks. name: a set, or ('add' / 'drop', number)."""
    ty, pl, an = d["types"], d["plain"], d["angle"].get(v); c = [ty] if name == ONE else [ty, pl]
    if name in (ONE, TWO): return np.concatenate(c, 1)
    if name[0] == "follow":                                 # (follow, direction of the path segments, which angle numbers, shuffled)
        c += [d["way"]] * name[1]; Z = [an[n] for n in an if name[2] == "all" or not n.startswith("angle at")] if name[2] else []; j = U.swap(d["wide"], np.random.default_rng([41, seed])) if name[3] else slice(None); return np.concatenate(c + [z[j] for z in Z], 1)
    if isinstance(name, tuple): out = [n for n in an if n == name[1] or (name[1] == BOTH and n.startswith("angle at"))]; use = out if name[0] == "add" else [n for n in an if n not in out]; return np.concatenate(c + [an[n] for n in use], 1)
    Z = np.concatenate(list(an.values()), 1)
    if name == FIVE: return Z
    if name != THREE: Z = Z[U.swap(d["group"] if name == FOUR else d["wide"], np.random.default_rng([41, seed]))]
    return np.concatenate(c + [Z], 1)


def w_guess(a):
    """Questions 1 to 3: is every play guessed right, by a model that never saw its player."""
    q, part, v, name, seed, rep, model = a; d = D[q][part]; X_, y = columns(d, v, name, seed).astype(np.float32), d["y"]; f = A.folds(d["player"], d["g"], 100 + rep, FOLDS); hit = np.zeros(len(y)); w = "balanced" if q == QUESTIONS[1] else None
    for k in range(FOLDS):
        tr = f != k; m = RandomForestClassifier(300, min_samples_leaf=3, class_weight=w, random_state=0) if model == "forest" else LogisticRegression(C=model, max_iter=400, class_weight=w)
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); hit[~tr] = m.fit(X_[tr], y[tr]).predict(X_[~tr]) == y[~tr]
    return a, hit


def w_half(a):
    """Question 4, one split of the games, one position: per player, top match and share beaten."""
    q, part, v, name, seed, split, weighted = a; d = D[q][part]; X_ = columns(d, v, name, seed + 10 * split); h = d["half"][split]; M = [U.profile(X_, np.where(h == k, d["who"], -1), d["n"]) for k in (0, 1)]; w = np.mean([U.steady(*m) for m in M], 0) if weighted else np.ones(X_.shape[1]); return a, np.stack(U.closest(M[0][0], M[1][0], w))


def w_field(a):
    """Question 5, one position: pairs of players."""
    q, part, v, name, seed, _, weighted = a; d = D[q][part]; X_ = columns(d, v, name, seed); n = d["n"]; gm = d["combine"] < 0; M = U.profile(X_[gm], d["who"][gm], n); s = M[0].std(0, ddof=1); G = np.where(s > 1e-9, (M[0] - M[0].mean(0)) / np.where(s > 1e-9, s, 1), 0); c = np.flatnonzero(~gm); dr, pl = d["combine"][c], d["all"][c]; key = pl * (dr.max() + 1) + dr; u, inv = np.unique(key, return_inverse=True); Y = np.zeros((len(u), X_.shape[1])); np.add.at(Y, inv, X_[c]); Y /= np.bincount(inv)[:, None]; dk, pk = u % (dr.max() + 1), u // (dr.max() + 1)
    Cd = np.zeros((n, dr.max() + 1, X_.shape[1])); has = np.zeros((n, dr.max() + 1), bool)
    for k in range(dr.max() + 1): i = dk == k; z = Y[i] - Y[i].mean(0) if i.any() else Y[i]; j = pk[i]; m = j < n; Cd[j[m], k] = z[m]; has[j[m], k] = i.sum() > 1
    return a, U.pairs(Cd, has, G, U.steady(*M) if weighted else np.ones(X_.shape[1]))


# ---------------------------------------------------------------- data
def make(L, group, wide, versions, angles=True, **k):
    ty, pl, _ = U.blocks(L); return {"types": ty.astype(np.float32), "plain": pl.astype(np.float32), "angle": {v: {n: b.astype(np.float32) for n, b in U.angle_blocks(L, v, angles).items()} for v in versions}, "group": group, "wide": wide, "way": U.scaled(U.numbers(L.path[:, 3:4], L.pi, L.n)).astype(np.float32)} | k


def load(cfg, od, say, sample):
    rep = od.parents[2]; an = od.parents[1]; B = pd.read_parquet(an / "turning/plays.parquet"); turn = np.load(an / "v1/part2/work_curves.npz")["turn"]; ids = B.play.to_numpy(); u = data.game_units(cfg).set_index("unit_id").reindex(ids); mark = pd.read_csv(od.parent / "cutting/plays_to_mark.csv").play; keep = ~np.isin(ids, mark) & (B.position != "LB").to_numpy()
    tr = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); B = B.assign(game=u.game_id.to_numpy(), route=u.route_ran.to_numpy(object), throw=(u.pass_fi - u.snap_fi).to_numpy(float), turn=turn)[keep].reset_index(drop=True); tr = [t for t, k in zip(tr, keep) if k]; assert len(B) == 17136
    K = pd.read_parquet(an / "turning/reps.parquet"); ct = {t["id"]: t for t in data.drill_trajectories(data.drill_reps(cfg).set_index("rep_id").loc[K.rep_id].reset_index(), cfg)}; assert_dev(ct.values()); assert np.isin(K.position, SIX).all()
    if sample:                                              # a third of the players, the same ones in games and combine
        rng = np.random.default_rng(7); al = pd.concat([B[["player", "position"]], K[["player", "position"]]]).drop_duplicates("player"); some = np.concatenate([rng.permutation(z.player.to_numpy())[:-(-len(z) // 3)] for _, z in al.groupby("position")]); k = B.player.isin(some); tr = [t for t, x in zip(tr, k) if x]; B = B[k].reset_index(drop=True); K = K[K.player.isin(some)].reset_index(drop=True)
    v = json.loads((rep / "path/step2/settings.json").read_text())["C yards, few"]; wr = ((B.position == "WR") & B.route.notna() & B.throw.notna()).to_numpy(); n = B[wr].route.value_counts(); wr = wr & B.route.isin(n.index[n >= (30 if not sample else 10)]).to_numpy(); jobs = [(t["k"], t["x"], t["y"], v, w) for t, w in zip(tr, B.turn)] + [(np.arange(len(ct[i]["x"])), ct[i]["x"], ct[i]["y"], v, None) for i in K.rep_id]
    for i in np.flatnonzero(wr): q = np.asarray(tr[i]["k"]) <= B.throw[i]; jobs.append((np.asarray(tr[i]["k"])[q], np.asarray(tr[i]["x"])[q], np.asarray(tr[i]["y"])[q], v, B.turn[i]))
    with Pool(10) as pool: out = pool.map(w_layers, jobs, chunksize=100)
    C0 = np.load(rep / "path/step4/average_shapes.npz")["C yards|few|4%"]; CS = np.load(rep / "speed/types_shared/average_curves.npz")["plain_rule"] / np.repeat((12.5, 1.25), 20); assert (len(C0), len(CS)) == (181, 156); say(f"{len(B):,} plays, {len(K):,} reps, {wr.sum():,} WR plays up to the throw"); return B, K, wr, out[:len(B)], out[len(B):len(B) + len(K)], out[len(B) + len(K):], lambda o: U.Layers(o, C0, CS), rep, od


def check(B, K, og, oc, LL, rep, od, say):
    """The layers made here must be the saved ones."""
    Lg, Lc = LL(og), LL(oc); s = pd.read_parquet(rep / "path/step4/segment_types.parquet", filters=[("method", "==", "C yards"), ("level", "==", "few"), ("limit", "==", .04)]).sort_values(["id", "i0"]); s = s[s.id.isin(B.play)]; q = pd.read_parquet(rep / "path/step6/combine_segments.parquet", columns=["id", "i0", "type"]).sort_values(["id", "i0"]); q = q[q.id.isin(K.rep_id)]; z = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet", columns=["side", "play_or_rep", "start_frame", "type_plain"]).sort_values(["play_or_rep", "start_frame"]); P_ = pd.read_parquet(od.parent / "pieces/pieces.parquet", columns=["data", "id", "piece", "slope", "variance"]).sort_values(["id", "piece"])
    for w, L, i, p in (("games", Lg, B.play, s), ("combine", Lc, K.rep_id, q)):
        o = np.argsort(i.to_numpy(), kind="stable"); assert (o == np.arange(len(o))).all(); sp = z[(z.side == {"games": "game"}.get(w, w)) & z.play_or_rep.isin(i)]; a = P_[(P_.data == w) & P_.id.isin(i)]; assert len(p) == len(L.pt) and len(sp) == len(L.st) and len(a) == len(L.angle), (w, len(p), len(L.pt), len(sp), len(L.st), len(a), len(L.angle)); r = [100 * (p.type.to_numpy() == L.pt + 1).mean(), 100 * (sp.type_plain.to_numpy() == L.st + 1).mean(), 100 * np.isclose(a.slope, L.angle[:, 0]).mean()]; say(f"{w}: same as saved: path types {r[0]:.2f}%, speed types {r[1]:.2f}%, angle pieces {r[2]:.2f}%"); assert min(r) > 99.9
    return Lg, Lc


def sets(B, K, wr, og, oc, ot, LL, versions, small):
    """The data of every question."""
    f = lambda v: pd.factorize(v)[0]; g = B.position.to_numpy().astype(str); w = B[wr]; Q = {QUESTIONS[0]: {"WR": make(LL(ot), np.zeros(len(w), int), np.zeros(len(w), int), versions, y=f(w.route), names=w.route.to_numpy(str), player=f(w.player), nfl=w.player.to_numpy(), g=np.full(len(w), "WR"))}, QUESTIONS[1]: {"all": make(LL(og), f(g), np.zeros(len(B), int), versions, y=f(g), names=g, player=f(B.player), nfl=B.player.to_numpy(), g=g)}, QUESTIONS[2]: {}, QUESTIONS[3]: {}, QUESTIONS[4]: {}}; T = []
    n = K.drill.value_counts(); big = n.index[n >= (30 if not small else 10)]
    for p in SIX:
        k = ((K.position == p) & K.drill.isin(big)).to_numpy(); m = K[k].drill.value_counts(); k = k & K.drill.isin(m.index[m >= (10 if not small else 5)]).to_numpy(); i = np.flatnonzero(k); z = K.iloc[i]; Q[QUESTIONS[2]][p] = make(LL([oc[j] for j in i]), f(z.drill), np.zeros(len(z), int), versions, y=f(z.drill), names=z.drill.to_numpy(str), player=f(z.player), nfl=z.player.to_numpy(), g=np.full(len(z), p))
        i = np.flatnonzero(g == p); z = B.iloc[i]; hs = [U.halves(z.game.to_numpy(), z.player.to_numpy(), np.random.default_rng([51, s])) for s in range(SPLITS)]; ok = np.logical_and.reduce([np.minimum(*[z.player.where(h == k).value_counts().reindex(z.player.unique()).fillna(0).to_numpy() for k in (0, 1)]) >= LEAST_PLAYS for h in hs]); good = z.player.unique()[ok]; r = z.player.isin(good).to_numpy(); T.append({"position": p, "players in the plays": z.player.nunique(), "with 20 plays in both halves": len(good), "their plays": int(r.sum())})
        if len(good) >= 3: j = i[r]; x = B.iloc[j]; Q[QUESTIONS[3]][p] = make(LL([og[a] for a in j]), np.zeros(len(j), int), np.zeros(len(j), int), versions, half=[h[r] for h in hs], who=f(x.player), n=len(good), nfl=pd.unique(x.player))
        if small: continue
        cp = K[K.position == p]; pl = z.player.value_counts(); both = np.sort([a for a in cp.player.unique() if pl.get(a, 0) >= LEAST_PLAYS]); T[-1] |= {"in the combine too": int(np.isin(cp.player.unique(), z.player.unique()).sum()), "and 20 game plays": len(both)}; gi, ci = i[z.player.isin(both).to_numpy()], np.flatnonzero(K.position == p); al = np.r_[both, np.setdiff1d(cp.player.unique(), both)]; at = lambda v: np.searchsorted(np.sort(al), v); o = np.argsort(np.argsort(al)); back = np.empty(len(al), int); back[o] = np.arange(len(al)); who = back[at(np.r_[B.player.to_numpy()[gi], cp.player.to_numpy()])]; assert (al[who] == np.r_[B.player.to_numpy()[gi], cp.player.to_numpy()]).all(); dr = f(cp.drill); com = np.r_[np.full(len(gi), -1), dr]
        Q[QUESTIONS[4]][p] = make(LL([og[a] for a in gi] + [oc[a] for a in ci]), np.r_[100000 + np.arange(len(gi)), dr], None, versions, False, combine=com, who=np.where(who < len(both), who, -1), all=who, n=len(both), nfl=both)
    return Q, T


# ---------------------------------------------------------------- scores
def score_rows(Q, q, hits):
    """Per player and position: right and number. -> (players' positions, right, number)."""
    n, r, c = [], [], []
    for p, d in Q[q].items():
        u, i = np.unique(d["nfl"], return_inverse=True); g = pd.Series(d["g"]).groupby(i).first().to_numpy(); n.append(g); r.append(np.bincount(i, hits[p])); c.append(np.bincount(i))
    return np.concatenate(n), np.concatenate(r), np.concatenate(c)


def by_draw(g, r, c, W):
    """Positions equal. W: draws x players. -> draws x positions."""
    return np.stack([100 * (W[:, g == p] @ r[g == p]) / np.maximum(W[:, g == p] @ c[g == p], 1e-9) for p in pd.unique(g)], 1)


FOLLOW = {"2. types and plain numbers": (0, "", 0), "2 + only the turning numbers": (0, "turning", 0), "2 + only the turning numbers, shuffled": (0, "turning", 1), "2 + direction of the path segments": (1, "", 0), "2 + direction + all angle numbers": (1, "all", 0), "2 + direction + all angle numbers, shuffled": (1, "all", 1), "2 + direction + only the turning numbers": (1, "turning", 0), "2 + direction + only the turning numbers, shuffled": (1, "turning", 1)}


def follow(Q, od, pk, say):
    """Added after the full results: is it more than direction? Questions 1, 2 and 4, all pieces."""
    q1, q2, _, q4, _ = QUESTIONS; O, V = [], []; jobs = [(w_guess, (q, p, 0, ("follow", *f), k, r, pk["strength"])) for q in (q1, q2) for f in FOLLOW.values() for k in range(SHUFFLES if f[2] else 1) for p in Q[q] for r in range(REPS)] + [(w_half, (q4, p, 0, ("follow", *f), k, h, pk["weighted"])) for f in FOLLOW.values() for k in range(SHUFFLES if f[2] else 1) for p in Q[q4] for h in range(SPLITS)]
    with Pool(11, initializer=init, initargs=(Q,)) as pool: H = {}; [H.setdefault((a[0], a[3][1:], a[1]), []).append(h) for a, h in pool.imap_unordered(go, jobs, chunksize=1)]
    for q, j, title in ((q1, None, q1), (q2, None, q2), (q4, 0, q4), (q4, 1, q4 + ", own half closer than another's")):
        S = {}
        for n, f in FOLLOW.items():
            if j is None: g, r, c = score_rows(Q, q, {p: np.mean(H[q, f, p], 0) for p in Q[q]}); W = np.r_[np.ones((1, len(g))), U.redraw(g, DRAWS, np.random.default_rng(8))]; S[n] = by_draw(g, r, c, W).mean(axis=1)
            else: S[n] = np.mean([(lambda W, z: 100 * (W @ z) / W.sum(axis=1))(np.r_[np.ones((1, d["n"])), U.redraw(np.zeros(d["n"]), DRAWS, np.random.default_rng(8))], np.mean(H[q, f, p], 0)[j]) for p, d in Q[q].items()], 0)
        rg = lambda x: tuple(np.quantile(x[1:], (.025, .975))); tx = lambda a: f"{a[0]:+.1f} to {a[1]:+.1f}"; O += [{"question": title, "set": n, "score, %": x[0]} for n, x in S.items()]
        for what, a, b in (("only the turning numbers", "2 + only the turning numbers", "2. types and plain numbers"), ("direction of the path segments", "2 + direction of the path segments", "2. types and plain numbers"), ("all angle numbers, after direction", "2 + direction + all angle numbers", "2 + direction of the path segments"), ("only the turning numbers, after direction", "2 + direction + only the turning numbers", "2 + direction of the path segments")): x = S[a] - S[b]; row = {"question": title, "added": what, "gain": x[0], "range": tx(rg(x))}; z = S[a] - S[a + ", shuffled"] if a + ", shuffled" in S else None; V.append(row | ({"against shuffled": z[0], "its range": tx(rg(z)), "verdict": U.verdict(rg(x), rg(z), GAIN[q])} if z is not None else {"against shuffled": np.nan, "its range": "-", "verdict": "-"}))
    pd.DataFrame(O).to_csv(od / "direction_scores.csv", index=False, float_format="%.4f"); pd.DataFrame(V).to_csv(od / "direction_gains.csv", index=False, float_format="%.4f"); print(pd.DataFrame(O).round(1).to_string()); print(pd.DataFrame(V).round(2).to_string()); say("done")


def go(a):
    return a[0](a[1])


def main():
    sample = "sample" in sys.argv; t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "angle", "turns", "useful"); save = lambda t, n: pd.DataFrame(t).to_csv(od / f"{n}.csv", index=False, float_format="%.4f"); B, K, wr, og, oc, ot, LL, rep, od = load(cfg, od, say, sample); q1, q2, q3, q4, q5 = QUESTIONS
    if sample:                                              # angle is never put into a set here
        Q, T = sets(B, K, wr, og, oc, ot, LL, (), True); O = []
        jobs = [(q, p, 0, s, 0, r, c) for q in (q2, q3, q1) for p in Q[q] for c in STRENGTHS[::-1] for s in (ONE, TWO) for r in range(2)]; hj = [(q4, p, 0, s, 0, h, w) for p in Q[q4] for s in (ONE, TWO) for h in range(SPLITS) for w in (False, True)]; say("sets 1 and 2 ready")
        with Pool(10, initializer=init, initargs=(Q,)) as pool: H = pool.map(w_guess, jobs, chunksize=1); say("models"); E = pool.map(w_half, hj, chunksize=4)
        for q in (q1, q2, q3):
            for s in (ONE, TWO):
                for c in STRENGTHS: g, r, n = score_rows(Q, q, {p: np.mean([h for a, h in H if a[0] == q and a[1] == p and a[3] == s and a[6] == c], 0) for p in Q[q]}); O.append({"question": q, "set": s, "strength": c, "score": by_draw(g, r, n, np.ones((1, len(g)))).mean()})
        O = pd.DataFrame(O); c = O.groupby("strength").score.mean().idxmax(); F = pd.DataFrame([{"position": a[1], "set": a[3], "weighted": a[6], "top match, %": 100 * e[0].mean(), "own half closer, %": 100 * e[1].mean()} for a, e in E]).groupby(["position", "set", "weighted"]).mean().groupby(["set", "weighted"]).mean().reset_index(); w = F.groupby("weighted")["own half closer, %"].mean(); O.to_csv(od / "sample_models.csv", index=False, float_format="%.3f"); F.to_csv(od / "sample_profiles.csv", index=False, float_format="%.3f"); (od / "picked.json").write_text(json.dumps({"strength": float(c), "weighted": bool(w[True] > w[False])}, indent=1)); print(O.pivot_table(index=["question", "set"], columns="strength", values="score").round(1).to_string()); print(F.round(1).to_string()); say((od / "picked.json").read_text()); return
    pk = json.loads((od / "picked.json").read_text()); check(B, K, og, oc, LL, rep, od, say); VS = (0,) if "direction" in sys.argv else (0, 1, 2); Q, T = sets(B, K, wr, og, oc, ot, LL, VS, False); save(T, "players"); say("sets ready")
    if "direction" in sys.argv: follow(Q, od, pk, say); return
    C_, W_ = pk["strength"], pk["weighted"]; parts = [("add", n) for n in (*NUM, BOTH)] + [("drop", n) for n in (*NUM, BOTH)]
    names = lambda q, v: ([(ONE, 0), (TWO, 0)] if v == 0 else []) + [(THREE, 0), (FIVE, 0)] + [(s, k) for s in ((FOUR, FAIR) if q in (q2, q3) else (FOUR,)) for k in range(10 if q == q5 else SHUFFLES)] + ([(x, 0) for x in parts if q != q5 or "angle" not in x[1]] if v == 0 else [])
    jobs = [(q, p, v, s, k, r, C_) for q in (q2, q1, q3) for v in VS for s, k in names(q, v) for p in Q[q] for r in range(REPS)] + [(q, p, 0, s, k, 0, "forest") for q in (q2, q1, q3) for s, k in names(q, 0) if not isinstance(s, tuple) for p in Q[q]]; hj = [(q4, p, v, s, k, h, W_) for v in VS for s, k in names(q4, v) for p in Q[q4] for h in range(SPLITS)]; fj = [(q5, p, v, s, k, 0, W_) for v in VS for s, k in names(q5, v) for p in Q[q5]]; say(f"{len(jobs)} model jobs, {len(hj)} and {len(fj)} profile jobs")
    with Pool(11, initializer=init, initargs=(Q,)) as pool:
        H = {}; [H.setdefault((a[0], a[2], a[3], a[6] == "forest", a[1]), []).append(h) for a, h in pool.imap_unordered(w_guess, jobs, chunksize=1)]; say("questions 1 to 3"); E = {}; [E.setdefault((a[2], a[3], a[1]), []).append(e) for a, e in pool.imap_unordered(w_half, hj, chunksize=4)]; say("question 4"); F = {}; [F.setdefault((a[2], a[3], a[1]), []).append(e) for a, e in pool.imap_unordered(w_field, fj, chunksize=1)]; say("question 5")
    # ---- every set as draws x positions; first draw = everybody once
    S, second, guess, rng = {}, {}, {}, np.random.default_rng(8)
    for q in (q1, q2, q3):
        W = None
        for (a, v, s, fo, p) in [k for k in H if k[0] == q and k[4] == next(iter(Q[q]))]:
            g, r, n = score_rows(Q, q, {x: np.mean(H[q, v, s, fo, x], 0) for x in Q[q]}); W = np.r_[np.ones((1, len(g))), U.redraw(g, DRAWS, np.random.default_rng(8))] if W is None else W; S[q, v, s, fo] = pd.DataFrame(by_draw(g, r, n, W), columns=pd.unique(g))
        guess[q] = {p: 100 * pd.Series(d["names"]).value_counts(normalize=True).iloc[0] for p, d in Q[q].items()}
    guess[q2] = {p: 100 / 6 for p in SIX}; g4 = {p: d for p, d in Q[q4].items()}; W4 = {p: np.r_[np.ones((1, d["n"])), U.redraw(np.zeros(d["n"]), DRAWS, np.random.default_rng(8))] for p, d in g4.items()}; guess[q4] = {p: 100 / d["n"] for p, d in g4.items()}; W5 = {p: np.r_[np.ones((1, d["n"])), U.redraw(np.zeros(d["n"]), DRAWS, np.random.default_rng(8))] for p, d in Q[q5].items() if d["n"] >= 5}; guess[q5] = {p: 50. for p in W5}
    for v, s in {k[:2] for k in E}: Z = {p: np.mean(E[v, s, p], 0) for p in g4}; S[q4, v, s, False], second[q4, v, s] = (pd.DataFrame({p: 100 * (W4[p] @ Z[p][j]) / W4[p].sum(1) for p in g4}) for j in (0, 1))
    def pairwise(p, M, ok): X_ = np.where(ok, M, 0); W = W5[p]; return 100 * np.einsum("di,ij,dj->d", W, X_, W) / np.maximum(np.einsum("di,ij,dj->d", W, ok.astype(float), W), 1e-9)
    for v, s in {k[:2] for k in F}: S[q5, v, s, False], second[q5, v, s] = (pd.DataFrame({p: np.mean([pairwise(p, e[j], e[2]) for e in F[v, s, p]], 0) for p in W5}) for j in (0, 1))
    T5 = [{"position": p, "players": Q[q5][p]["n"], "with a pair to compare": int(F[0, TWO, p][0][2].any(1).sum()), "pairs": int(F[0, TWO, p][0][2].sum() // 2)} for p in W5]; save(T5, "players_question_5")
    # ---- tables
    get = lambda q, v, s, fo=False: S[q, 0 if s in (ONE, TWO) else v, s, fo]; rg = lambda x: (np.quantile(x.iloc[1:], .025), np.quantile(x.iloc[1:], .975)); tx = lambda a: f"{a[0]:+.1f} to {a[1]:+.1f}"; O, VV, PO, NU = [], [], [], []
    def gaps(q, v, fo, get2, cols):
        m = lambda s: get2(s)[cols].mean(axis=1); a, b = m(THREE) - m(TWO), m(THREE) - m(FOUR); ra, rb = rg(a), rg(b); row = {"3 minus 2": a.iloc[0], "its range": tx(ra), "3 minus 4": b.iloc[0], "range": tx(rb), "verdict, your rule": U.verdict(ra, rb, GAIN[q])}
        if q in (q2, q3): c = m(THREE) - m(FAIR); rc = rg(c); row |= {"3 minus 4, fair": c.iloc[0], "range, fair": tx(rc), "verdict, fair": U.verdict(ra, rc, GAIN[q])}
        else: row |= {"3 minus 4, fair": np.nan, "range, fair": "same", "verdict, fair": row["verdict, your rule"]}
        return row
    for q in QUESTIONS:
        cols = list(get(q, 0, TWO).columns); gs = np.mean([guess[q][p] for p in cols])
        for fo in ((False, True) if q in (q1, q2, q3) else (False,)):
            for v in ((0,) if fo else VS):
                for s in (ONE, TWO, THREE, FOUR, FAIR, FIVE):
                    if (q, 0 if s in (ONE, TWO) else v, s, fo) in S: x = get(q, v, s, fo)[cols].mean(axis=1); O.append({"question": q, "pieces": U.VERSIONS[v], "model": "forest" if fo else "main", "set": s, "score, %": x.iloc[0], "95% range": f"{rg(x)[0]:.1f} to {rg(x)[1]:.1f}", "guessing, %": gs})
                VV.append({"question": q, "measure": "main", "pieces": U.VERSIONS[v], "model": "forest" if fo else "main"} | gaps(q, v, fo, lambda s: get(q, v, s, fo), cols))
        if q in (q4, q5):
            for v in VS: g2 = lambda s: second[q, 0 if s in (ONE, TWO) else v, s]; VV.append({"question": q, "measure": {q4: "own half closer than another's", q5: "right pairing beats swapped"}[q], "pieces": U.VERSIONS[v], "model": "main"} | gaps(q, v, False, g2, cols)); [O.append({"question": q + (", own half closer than another's" if q == q4 else ", right pairing beats swapped"), "pieces": U.VERSIONS[v], "model": "main", "set": s, "score, %": x.iloc[0], "95% range": f"{rg(x)[0]:.1f} to {rg(x)[1]:.1f}", "guessing, %": 50.}) for s in (ONE, TWO, THREE, FOUR, FIVE) for x in [g2(s)[cols].mean(axis=1)]]
        for p in (cols if len(cols) > 1 else []): x = lambda s: get(q, 0, s)[p].iloc[0]; PO.append({"question": q, "position": p, "players": {q4: lambda: g4[p]["n"], q5: lambda: Q[q5][p]["n"]}.get(q, lambda: len(np.unique(Q[q].get(p, Q[q].get("all"))["nfl"][Q[q].get(p, Q[q].get("all"))["g"] == p])))(), "guessing, %": guess[q][p], "set 2": x(TWO), "set 3": x(THREE), "set 5": x(FIVE)} | gaps(q, 0, False, lambda s: get(q, 0, s), [p]))
        for n in (*NUM, BOTH):
            for c in ([cols] + ([[p] for p in cols] if len(cols) > 1 else [])):
                if (q, 0, ("add", n), False) not in S: continue
                m = lambda s: S[q, 0, s, False][c].mean(axis=1); a, b = m(("add", n)) - m(TWO), m(THREE) - m(("drop", n)); NU.append({"question": q, "position": "all" if len(c) == len(cols) else c[0], "number": n, "added alone to set 2": a.iloc[0], "range": tx(rg(a)), "lost when taken from set 3": b.iloc[0], "its range": tx(rg(b))})
    save(O, "scores"); save(VV, "gaps"); save(PO, "by_position"); save(NU, "numbers_that_help"); RO = []
    d = Q[q1]["WR"]
    for r in np.unique(d["names"]): i = d["names"] == r; RO.append({"route": r, "plays": int(i.sum())} | {s: 100 * np.mean(H[q1, 0, s, False, "WR"], 0)[i].mean() for s in (TWO, THREE, FIVE)})
    save(RO, "routes"); save([{"question": q, "part": p, "plays or reps": len(d["y"]), "players": len(np.unique(d["nfl"])), "choices": len(np.unique(d["y"])), "columns: types": d["types"].shape[1], "plain numbers": d["plain"].shape[1], "angle": sum(b.shape[1] for b in d["angle"][0].values())} for q in (q1, q2, q3) for p, d in Q[q].items()], "sizes"); say("done")


if __name__ == "__main__":
    main()
