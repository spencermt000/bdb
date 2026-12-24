"""Layer 4, analysis 1: what the 18 types are and where they show up (LOG.md, 2026-12-23). Rounds 1 to 3 are only read.

    .venv/bin/python -m p1.fixed4an_run                 -> out/reports/layers/fixed4_analysis/
    .venv/bin/python -m p1.fixed4an_run sample OUT      a tenth of the plays, few draws
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import cutnoise, fixed4 as F, fixed4an as A, fixed4_run as R, fixed4v3 as E
from .common import load_config, out_dir
from .together_run import allowed

STARTS, POS, LUCK, HALVES, RUNS = (0, 1, 2, 3), ("WR", "TE", "OL", "DL", "EDGE", "DB"), 5, 20, 6000
AS, SPEED, BOTH = "as it is", "same speed", "same speed and time"
SHARED = ("FORTY_YARD_DASH", "SHORT_SHUTTLE", "THREE_CONE_DRILL")
SEQ = ("games, by the throw", "games, after the throw", "combine")


def where():
    if "sample" in sys.argv:
        d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "layers", "fixed4_analysis"), False


# ---------------------------------------------------------------- pieces at four starts
def typed(P, ref):
    """Pieces x 5 x 4 -> type (0 = still), and everything a piece needs here."""
    sc, sn, C = ref; b = F.beside(P); Z = E.scaled(F.features(P), b["net_speed_change"], sc, sn); S = P[:, :, 2]; up, dn = E.turning_back(S); m = E.shape(S); return np.where(b["slow_frames"] == 5, 0, F.nearest(F.stretched(Z, E.weights("E")), C)[0] + 1), b, m, np.maximum(up, dn)


def references(v1, v3):
    s = json.loads((v1 / "scaling.json").read_text()); return {k: np.array(s[k]) for k in ("floor", "low", "high", "mean", "sd")}, json.loads((v3 / "net_speed_change_scaling.json").read_text()), np.load(v3 / "work/all_types.npz")["E|all|0.75"]


def w_start(a):
    """All pieces of all plays at one start."""
    s, L, fr, off, ref = a; n = L.frames.to_numpy(); m = np.maximum(n - 1 - s, 0) // F.M; at = np.repeat(np.arange(len(L)), m); j = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m); first = s + F.M * j; t, b, mark, size = typed(fr[(off[at] + first)[:, None] + np.arange(F.M + 1)], ref); thr = L.throw.to_numpy()[at]
    return pd.DataFrame({"play": at, "piece": j + 1, "first": first, "type": t, "speed": b["average_speed"], "sg": F.speed_group(b["average_speed"]), "tg": A.time_group(first), "phase": np.where((L.data == "games").to_numpy()[at], A.phase(first, first + F.M, thr), -1), "slow": np.isin(b["slow_frames"], (2, 3, 4)), "still": t == 0, "mark": mark, "size": size, "net_turn": np.abs(b["signed_net_turn"]), "net_speed_change": b["net_speed_change"]})


def load(sample):
    cfg = load_config(); base = cfg["paths"]["out"] / "reports/layers"; v1, v3 = base / "fixed4", base / "fixed4_v3"; L = pd.read_parquet(v1 / "work/plays.parquet"); z = np.load(v1 / "work/arrays.npz"); u, r = allowed(cfg); L["throw"] = np.where(L.data == "games", L.id.map(pd.Series((u.pass_fi - u.snap_fi).to_numpy(float), u.unit_id)), np.nan); L["year"] = np.where(L.data == "combine", L.id.map(pd.Series(r.draft_year.to_numpy(float), r.rep_id)), np.nan)
    assert set(L.id[L.data == "games"]) == set(u.unit_id) and set(L.id[L.data == "combine"]) == set(r.rep_id); keep = np.random.default_rng(0).random(len(L)) < .1 if sample else np.ones(len(L), bool); off = z["offset"][:-1]; L["off"] = off; L = L[keep].reset_index(drop=True); ref = references(v1, v3); fr = z["frames"]
    with Pool(4) as pool: U = pool.map(w_start, [(s, L, fr, L.off.to_numpy(), ref) for s in STARTS], chunksize=1)
    old = pd.read_parquet(v3 / "types/E_0.75/piece_types.parquet"); P = pd.read_parquet(v1 / "pieces.parquet", columns=["data", "id", "piece", "position_jump"]); q = np.repeat(keep, pd.read_parquet(v1 / "work/plays.parquet").pieces.to_numpy()); assert np.array_equal(old.type.to_numpy(float, na_value=0).astype(int)[q], U[0].type.to_numpy()), "the types are not round 3's"
    U[0]["jump"] = P.position_jump.to_numpy()[q]; W = L.groupby(["data", "player"], sort=True).position.first().reset_index(); L["pi"] = pd.MultiIndex.from_frame(L[["data", "player"]]).map({(d, p): i for i, (d, p) in enumerate(zip(W.data, W.player))}); return L, W, U, ref, fr


def join(L, U):
    """Play facts beside every piece."""
    return U.assign(**{k: L[k].to_numpy()[U.play] for k in ("data", "position", "pi", "route", "drill", "year", "id")})


# ---------------------------------------------------------------- comparisons
def strata(q, how):
    return {AS: (np.zeros(len(q), int), 1), SPEED: (q.sg.to_numpy(), 4), BOTH: (q.sg.to_numpy() * 5 + q.tg.to_numpy(), 20)}[how]


def rows_of(info, names, o, d, slow):
    v, lo, hi, se = A.ranges(d); k = len(names); thin = (o["players"] < A.MIN_PLAYERS) | (o["pieces"] < A.MIN_PIECES); seen = o["share"] * o["pieces"][:, None]; rare = np.fmax(seen, (o["share"] - v) * o["pieces"][:, None]) < A.MIN_SEEN; return pd.DataFrame({**info, "cell": np.repeat(names, A.K), "type": np.tile(np.arange(A.K), k), "share": 100 * o["share"].ravel(), "diff": 100 * v.ravel(), "low": 100 * lo.ravel(), "high": 100 * hi.ravel(), "se": 100 * se.ravel(), "players": np.repeat(o["players"], A.K), "pieces": np.repeat(o["pieces"], A.K).astype(int), "slow_pct": slow.ravel(), "covered": 100 * np.repeat(o["covered"], A.K), "thin": (thin[:, None] | rare | (o["covered"][:, None] < .5)).ravel()})


def one(q, cell, names, C, how, extra=None):
    """One set of players: every cell against the others."""
    st, n = strata(q, how) if extra is None else extra(q, how); pi, i = np.unique(q.pi, return_inverse=True); N = A.counts(i, cell, st, q.type.to_numpy(), (len(pi), len(names), n, A.K)); a, b = np.zeros((len(names), A.K)), np.zeros((len(names), A.K)); np.add.at(a, (cell, q.type.to_numpy()), q.slow.to_numpy()); np.add.at(b, (cell, q.type.to_numpy()), 1)
    with np.errstate(invalid="ignore"): return A.compare(N, C[:, pi]), 100 * a / b


def block(info, q, cell, names, C, hows=(AS, SPEED), by_position=False, extra=None, min_players=0):
    """Findings as a long table. by_position: inside each position, then averaged over them ('all')."""
    names = np.array(names, object); out = []
    for how in hows:
        inf = {**info, "how": how}
        if not by_position: o, slow = one(q, cell, names, C, how, extra); out.append(rows_of({**inf, "position": ""}, names, o, o["d"], slow)); continue
        S = []
        for p in POS:
            m = (q.position == p).to_numpy()
            if not m.any(): continue
            c = cell[m]; has = np.array([q.pi[m][c == k].nunique() for k in range(len(names))]) if min_players else np.ones(len(names)); ok = has >= max(min_players, 1); keep = ok[c]
            if ok.sum() < 2: continue
            new = np.cumsum(ok) - 1; o, slow = one(q[m][keep], new[c[keep]], names[ok], C, how, extra); out.append(rows_of({**inf, "position": p}, names[ok], o, o["d"], slow)); full = np.full((len(o["d"]), len(names), A.K), np.nan); full[:, ok] = o["d"]; g = lambda v, z=np.nan: _fill(v, ok, z); S.append((full, g(o["share"]), g(o["players"], 0), g(o["pieces"], 0), g(o["covered"]), g(slow)))
        if not S: continue
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); mean = lambda j: np.nanmean([s[j] for s in S], 0); o = {"share": mean(1), "players": np.sum([s[2] for s in S], 0), "pieces": np.sum([s[3] for s in S], 0), "covered": mean(4)}; d, slow = mean(0), mean(5)
        ok = o["players"] > 0; out.append(rows_of({**inf, "position": "all"}, names[ok], {k: v[ok] for k, v in o.items()}, d[:, ok], slow[ok]))
    return pd.concat(out) if out else pd.DataFrame()


def _fill(v, ok, z):
    out = np.full((len(ok), *v.shape[1:]), z, float); out[ok] = v; return out


def by_drill(q, how):
    """For the drills everyone runs: compare inside the same drill (and speed)."""
    d = pd.Categorical(q.drill, SHARED).codes.astype(int); return (d, 3) if how == AS else (d * 4 + q.sg.to_numpy(), 12)


def findings(a):
    """All comparisons at one start. what: names of the parts to do."""
    s, q, C, what = a; g, c = q[(q.data == "games") & (q.position != "LB")], q[(q.data == "combine") & (q.position != "LB")]; code = lambda v, n: pd.Categorical(v, n).codes.astype(int); out = []; I = lambda part, scope: {"start": s, "part": part, "scope": scope}
    if "positions" in what:
        for scope, t in (("games, by the throw", g[g.phase == 0]), ("games, after the throw", g[g.phase == 2]), ("combine", c)): out.append(block(I("positions", scope), t, code(t.position, POS), POS, C, (AS, SPEED, BOTH)))
        t = c[c.drill.isin(SHARED)]; out.append(block(I("positions", "combine, the 3 drills everyone runs"), t, code(t.position, POS), POS, C, extra=by_drill))
    if "when" in what:
        t = g[g.phase < 3]; out.append(block(I("when", "time since the snap"), t, t.tg.to_numpy(), A.TIMES, C, by_position=True)); t = g[g.phase.isin([0, 2])]; out.append(block(I("when", "before and after the throw"), t, (t.phase == 2).to_numpy(int), ("before", "after"), C, (AS, SPEED, BOTH), by_position=True))
    if "routes" in what:
        w = g[(g.position == "WR") & (g.phase == 0) & (g.route != "")]; n = w.groupby("route").pi.nunique(); names = sorted(n.index[n >= (20 if "few" not in what else 5)]); w = w[w.route.isin(names)]; out.append(block(I("routes", "all"), w, code(w.route, names), names, C, (AS, SPEED, BOTH)))
        if "time" in what:
            for k, h in enumerate(A.TIMES): t = w[w.tg == k]; ok = [r for r in names if (t.route == r).any()]; out.append(block(I("routes", h), t, code(t.route, ok), ok, C)) if len(ok) > 1 else None
    if "drills" in what:
        names = sorted(c.drill.unique()); out.append(block(I("drills", "all"), c, code(c.drill, names), names, C, (AS, SPEED, BOTH), by_position=True, min_players=A.MIN_PLAYERS))
        if "time" in what:
            for k, h in enumerate(A.TIMES): t = c[c.tg == k]; out.append(block(I("drills", h), t, code(t.drill, names), names, C, by_position=True, min_players=A.MIN_PLAYERS))
    return pd.concat(out, ignore_index=True)


KEY = ["part", "scope", "how", "position", "cell", "type"]


def together(T, chance=0., cols=("diff", "low", "high", "se")):
    """Four starts -> one row per finding: solid or not, the values at each start."""
    I = T.set_index([*KEY, "start"]); assert I.index.is_unique; v = {c: I[c].unstack("start") for c in (*cols, "thin", "share", "players", "pieces", "slow_pct", "covered") if c in T}; d, lo, hi, se = (v[c].reindex(columns=STARTS) for c in cols); thin = v["thin"].reindex(columns=STARTS).astype(float).fillna(1) > 0; o = pd.DataFrame({"solid": A.solid(d.to_numpy().T, lo.to_numpy().T, hi.to_numpy().T, thin.to_numpy().T, chance), "same_way": ((d > chance).all(axis=1) | (d < chance).all(axis=1)), "thin": thin.any(axis=1)}, index=d.index)
    for s in STARTS: o[f"start {s}"] = d[s]
    o["low 0"], o["high 0"] = lo[0], hi[0]; o["smallest z"] = (((np.log(d.clip(lower=1 / 32)) if chance else d).abs() / (se / d.clip(lower=1 / 32) if chance else se)).min(axis=1)).where(o.same_way, 0).replace(np.inf, np.nan)
    for c in ("share", "players", "pieces", "slow_pct", "covered"):
        if c in v: o[c] = v[c][0]
    return o.reset_index()


# ---------------------------------------------------------------- luck
def w_luck(a):
    """The same counting with shuffled labels: how many solid findings does luck give?"""
    n, L, W, U, draws = a; rng = np.random.default_rng([77, n]); C = A.redraws((W.data + W.position).to_numpy(str), draws, 100 + n); X = L.copy(); w = W.position.to_numpy(object).copy(); out = []
    for d in ("games", "combine"): i = np.flatnonzero((W.data == d) & (W.position != "LB")); w[i] = w[rng.permutation(i)]
    X1 = X.assign(position=w[X.pi]); mix = lambda col, m: X[col].where(~m, X[m].groupby("pi")[col].transform(lambda v: v.to_numpy()[rng.permutation(len(v))])); X2 = X.assign(route=mix("route", (X.position == "WR") & (X.route != "") & (X.data == "games")), drill=mix("drill", X.data == "combine")); C1 = A.redraws((W.data + pd.Series(w)).to_numpy(str), draws, 100 + n)
    T = pd.concat([pd.concat([findings((s, join(X1, U[s]), C1, ("positions",))), findings((s, join(X2, U[s]), C, ("routes", "drills")))]) for s in STARTS]); o = together(T); o = o[o.position.isin(["", "all"])]; return o.groupby(["part", "scope", "how"], sort=False).agg(tested=("thin", lambda v: int((~v).sum())), solid=("solid", "sum")).reset_index().assign(shuffle=n)


# ---------------------------------------------------------------- pairs with the same label
def w_pairs(a):
    s, q, C = a; out = []; g = q[(q.data == "games") & (q.position == "WR") & (q.phase == 0) & (q.route != "")]; n = g.groupby("route").pi.nunique(); g = g[g.route.isin(n.index[n >= 20])]; c = q[q.data == "combine"]
    for what, t, col in (("same route", g, "route"), *(("same drill", c[c.position == p], "drill") for p in POS)):
        if not len(t): continue
        pi, i = np.unique(t.pi, return_inverse=True); lab, l = np.unique(t[col].to_numpy(str), return_inverse=True)
        for how in (AS, SPEED, BOTH):
            st, k = strata(t, how); r, ch, rt, ct = A.same_label(A.counts(i, l, st, t.type.to_numpy(), (len(pi), len(lab), k, A.K)), C[:, pi]); f = lambda d: dict(zip(("diff", "low", "high", "se"), A.ranges(d))); info = {"start": s, "what": what, "position": t.position.iloc[0], "how": how, "players": len(pi), "pieces": len(t)}; out.append({**info, "type": "all", "same": r[0], "chance": ch[0], **f(r - ch)}); z = f(rt - ct); np_ = np.array([t.pi[t.type == j].nunique() for j in range(A.K)]); nn = np.bincount(t.type, minlength=A.K); out += [{**info, "type": str(j), "players": np_[j], "pieces": nn[j], "same": rt[0, j], "chance": ct[0, j], **{x: v[j] for x, v in z.items()}} for j in range(A.K)]
        st = [t.sg.to_numpy(), t.tg.to_numpy()]                                       # for comparison: speed group or time group in place of the type
        for name, v in zip(("speed group", "time group"), st): r, ch, _, _ = A.same_label(A.counts(i, l, np.zeros(len(t), int), v, (len(pi), len(lab), 1, A.K)), C[:, pi]); out.append({**info, "how": f"{name} instead of the type", "type": "all", "same": r[0], "chance": ch[0], **dict(zip(("diff", "low", "high", "se"), A.ranges(r - ch)))})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- players of one position
def w_players(a):
    s, q, draws = a; g = q[(q.data == "games") & (q.phase == 0) & (q.position != "LB")]; out, sd = [], []; pi, i = np.unique(g.pi, return_inverse=True); pos = g.groupby("pi").position.first().loc[pi].to_numpy(str); plays = g.groupby("pi").play.nunique().loc[pi].to_numpy(); ok = plays >= 10; pl, j = np.unique(g.play, return_inverse=True); own = np.zeros(len(pl), int); own[j] = i; D = {h: [] for h in (AS, SPEED)}; cov = []
    for r in range(HALVES):
        o = np.lexsort((np.random.default_rng([5, r]).random(len(pl)), own)); rank = np.empty(len(pl), int); rank[o] = np.arange(len(pl)); half = (rank % 2)[j]; N = A.counts(i, half, g.sg.to_numpy(), g.type.to_numpy(), (len(pi), 2, 4, A.K)); n = N.sum(-1); sh = np.divide(N, n[..., None], out=np.zeros_like(N), where=n[..., None] > 0); T = N.sum(2); T = T / np.maximum(T.sum(-1, keepdims=True), 1); D[AS].append(A.distance(T[:, None, 0], T[None, :, 1])); mix = N.sum((0, 1, 3)) / N.sum(); use = (n[:, None, 0] >= 10) & (n[None, :, 1] >= 10); w = np.where(use, mix, 0); D[SPEED].append(np.where(w.sum(-1) > 0, (w * A.distance(sh[:, None, 0], sh[None, :, 1])).sum(-1) / np.maximum(w.sum(-1), 1e-9), np.nan)); cov.append([((T[m, 0] - T[m, 0].mean(0)) * (T[m, 1] - T[m, 1].mean(0))).sum(0) / (m.sum() - 1) if m.sum() > 1 else np.zeros(A.K) for m in ((pos == p) & ok for p in POS)])
    rng = np.random.default_rng(9); same, eye = pos[:, None] == pos[None], np.eye(len(pi), dtype=bool); good = ok[:, None] & ok[None]
    for how, M in D.items():
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); M = np.where(good, np.nanmean(M, 0), np.nan); M = (M + M.T) / 2; v = np.c_[np.diag(M), np.nanmean(np.where(same & ~eye, M, np.nan), 1), np.nanmean(np.where(~same, M, np.nan), 1)]
        for p in (*POS, "all"):
            m = np.isfinite(v).all(1) & ((pos == p) | (p == "all")); x = v[m]
            if len(x) < 5: continue
            b = x[rng.integers(len(x), size=(draws, len(x)))].mean(1); d = b[:, 1] - b[:, 0]; out.append({"start": s, "data": "games", "how": how, "position": p, "players": len(x), "himself": x[:, 0].mean(), "same position": x[:, 1].mean(), "other positions": x[:, 2].mean(), "diff": x[:, 1].mean() - x[:, 0].mean(), "low": np.quantile(d, .025), "high": np.quantile(d, .975)})
    sd = pd.DataFrame(np.sqrt(np.maximum(np.mean(cov, 0), 0)) * 100, POS, range(A.K)).rename_axis("position").reset_index().assign(start=s)
    c = q[(q.data == "combine") & (q.position != "LB")]; N = A.counts(np.unique(c.play, return_inverse=True)[1], np.zeros(len(c), int), np.zeros(len(c), int), c.type.to_numpy(), (c.play.nunique(), 1, 1, A.K))[:, 0, 0]; N /= N.sum(1, keepdims=True); f = c.groupby("play")[["pi", "position", "drill"]].first().reset_index(drop=True); own = []
    for (p, d), x in f.groupby(["position", "drill"]):
        k = x.index.to_numpy(); M = A.distance(N[k][:, None], N[k][None]); y = x.pi.to_numpy(); e = y[:, None] == y[None]; np.fill_diagonal(M, np.nan)
        for t in np.unique(y):
            m = y == t
            if m.sum() > 1 and (~m).sum() >= A.MIN_PLAYERS: own.append((p, t, np.nanmean(M[np.ix_(m, m)]), np.nanmean(M[np.ix_(m, ~m)])))
    own = pd.DataFrame(own, columns=["position", "pi", "himself", "same position"]).groupby(["position", "pi"]).mean().reset_index()
    for p in (*POS, "all"):
        x = own[(own.position == p) | (p == "all")][["himself", "same position"]].to_numpy()
        if len(x) >= 5: b = x[rng.integers(len(x), size=(draws, len(x)))].mean(1); d = b[:, 1] - b[:, 0]; out.append({"start": s, "data": "combine, two reps of one drill", "how": AS, "position": p, "players": len(x), "himself": x[:, 0].mean(), "same position": x[:, 1].mean(), "diff": x[:, 1].mean() - x[:, 0].mean(), "low": np.quantile(d, .025), "high": np.quantile(d, .975)})
    return pd.DataFrame(out), sd


# ---------------------------------------------------------------- what follows what
def sequences(q):
    """Runs of pieces: a play up to the throw, after it, or a whole rep."""
    k = np.where(q.data == "combine", 2, np.where(q.phase == 0, 0, np.where(q.phase == 2, 1, -1))); m = (k >= 0) & (q.position != "LB").to_numpy(); t = q[m]; key = t.play.to_numpy() * 3 + k[m]; cut = np.flatnonzero(np.r_[True, np.diff(key) != 0, True]); return t.type.to_numpy(), t.sg.to_numpy(), k[m], t.pi.to_numpy(), key, cut


def tables(q, players, shuffle=None):
    """(sequence, how, skip) -> observed and expected counts, players x 19 x 19."""
    ty, sg, k, pi, key, cut = sequences(q); out = {(c, h, s): (np.zeros((players, A.K, A.K)), np.zeros((players, A.K, A.K))) for c in range(3) for h in (AS, SPEED) for s in (0, 1)}
    for a, b in zip(cut[:-1], cut[1:]):
        t, g = ty[a:b], sg[a:b]
        if shuffle is not None: o = np.argsort(np.random.default_rng([shuffle, int(key[a])]).random(b - a)); t = t[o]; g = g[o]
        for h, u in ((AS, np.zeros(b - a, int)), (SPEED, g)):
            for s in (0, 1): O, X = A.follows(t, u, s); T = out[k[a], h, s]; T[0][pi[a]] += O; T[1][pi[a]] += X
    return out


def ratio_rows(info, O, X, C, pos, by_position=True):
    out = []
    for p in ("all", *(POS if by_position else ())):
        m = np.ones(len(pos), bool) if p == "all" else pos == p
        if O[m].sum() < 50: continue
        r, o, e = A.ratio(O[m], X[m], C[:, m], pos[m]); v, lo, hi, se = A.ranges(r); n, w = X[m].sum(0), (X[m] > 0).sum(0); i, j = np.meshgrid(range(A.K), range(A.K), indexing="ij"); out.append(pd.DataFrame({**info, "position": p, "cell": i.ravel(), "type": j.ravel(), "diff": v.ravel(), "low": lo.ravel(), "high": hi.ravel(), "se": se.ravel(), "share": o[0].ravel(), "expected_pct": e[0].ravel(), "pieces": n.ravel(), "players": w.ravel(), "thin": ((n < 20) | (w < A.MIN_PLAYERS)).ravel()}))
    return pd.concat(out)


def w_follow(a):
    s, q, W, C, shuffle = a; T = tables(q, len(W), shuffle); pos = W.position.to_numpy(str); return pd.concat([ratio_rows({"start": s, "part": "follows", "scope": SEQ[c], "how": h + (", one skipped" if k else "")}, O, X, C, pos, shuffle is None) for (c, h, k), (O, X) in T.items() if O.sum()])


def w_steady(a):
    """Made-up straight runs at one speed with tracking noise."""
    v, m, i, ref, nm = a; rng = np.random.default_rng([31, i, int(10 * m)]); n = 64; O = {(s, k): np.zeros((A.K, A.K)) for s in STARTS for k in (0, 1)}; X = {k: v_.copy() for k, v_ in O.items()}; f = []
    for x in v: b = rng.uniform(0, 2 * np.pi); d = x / F.FS * np.arange(n + 5); f.append(F.frames(np.arange(n + 5) - 5, *cutnoise.add_tracking_noise(50 + d * np.sin(b), 25 + d * np.cos(b), nm, m, rng)))
    share = np.zeros(A.K)
    for s in STARTS:
        t = typed(np.concatenate([F.cut(g, s) for g in f]), ref)[0].reshape(len(v), -1); share += np.bincount(t.ravel(), minlength=A.K) if s == 0 else 0
        for y in t:
            for k in (0, 1): a_, b_ = A.follows(y, np.zeros(len(y), int), k); O[s, k] += a_; X[s, k] += b_
    return m, O, X, share


# ---------------------------------------------------------------- tables that aren't comparisons
def overview(U, L, W):
    """One row per type (0 = still), games and combine."""
    q = U[(U.position != "LB")]; key = q.data + q.position; n = q.groupby("pi").play.transform("size").to_numpy(); k = key.map(q.groupby(key).pi.nunique()).to_numpy(); w = 1 / n / k / 6; out = []
    for t in range(A.K):
        for d in ("games", "combine", "both"):
            m = ((q.type == t) & ((q.data == d) | (d == "both"))).to_numpy(); b = np.ones(len(q), bool) if d == "both" else (q.data == d).to_numpy(); x, v = q[m], w[m]
            if not m.any(): continue
            mid = {f"{c} {p}": F.quantile(x[c].to_numpy(float), v, p / 100) for c in ("net_turn", "net_speed_change", "speed", "first") for p in (10, 50, 90)}; out.append({"type": t, "data": d, "share": 100 * v.sum() / w[b].sum(), "pieces": m.sum(), "players": x.pi.nunique(), "slow": 100 * v[x.slow].sum() / v.sum(), "rise and fall": 100 * v[x["mark"] == 2].sum() / v.sum(), "dip": 100 * v[x["mark"] == 3].sum() / v.sum(), "first 0.8 s": 100 * v[x.tg == 0].sum() / v.sum(), **mid})
    T = pd.DataFrame(out); T[[c for c in T if c.startswith("first ") and c != "first 0.8 s"]] /= F.FS; T = T.rename(columns={f"first {p}": f"seconds {p}" for p in (10, 50, 90)}); b = T[(T.data == "both") & (T.type > 0)].set_index("type"); g = np.digitize(b["net_turn 50"], (8, 22, 60)); o = b.assign(g=g).sort_values(["g", "net_speed_change 50"]); return T, pd.DataFrame({"type": o.index, "turn_group": o.g.to_numpy()})


def simple_shares(q, cell, names, what, C, info):
    """Shares per cell without comparing, for drawings and for the marks."""
    pi, i = np.unique(q.pi, return_inverse=True); N = A.counts(i, cell, np.zeros(len(q), int), what, (len(pi), len(names), 1, A.K)); m = 100 * A.averages(N, C[:, pi])[:, :, 0]; v, lo, hi, _ = A.ranges(m); n = N.sum((2, 3)); return pd.DataFrame({**info, "cell": np.repeat(names, A.K), "type": np.tile(np.arange(A.K), len(names)), "share": v.ravel(), "low": lo.ravel(), "high": hi.ravel(), "players": np.repeat((n > 0).sum(0), A.K), "pieces": np.repeat(n.sum(0), A.K).astype(int)})


def years(a):
    """Findings in 2023-24 and in 2025 alone, and the types whose share differs between them in the same drill and position."""
    s, q, C = a; c = q[(q.data == "combine") & (q.position != "LB")]; T = [findings((s, c[m], C, ("positions", "drills"))).assign(years=n) for n, m in (("2023-24", c.year < 2025), ("2025", c.year == 2025))]; names = sorted(c.drill.unique()); code = pd.Categorical(c.drill, names).codes.astype(int); ex = lambda t, how: (pd.Categorical(t.drill, names).codes.astype(int), len(names)); D = block({"start": s, "part": "years", "scope": "same drill"}, c, (c.year == 2025).to_numpy(int), ("2023-24", "2025"), C, (AS,), by_position=True, extra=ex); return pd.concat(T), D


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); od, sample = where(); draws = 100 if sample else A.DRAWS; ck = R.sub(od, "checks"); tb = R.sub(od, "tables"); L, W, U, ref, fr = load(sample); say(f"{len(L):,} plays, {len(W)} players, pieces at the 4 starts: {[len(u) for u in U]}"); C = A.redraws((W.data + W.position).to_numpy(str), draws); Q = [join(L, u) for u in U]; pos = W.position.to_numpy(str)
    q = Q[0]; M = q[["data", "id", "piece", "type"]].assign(phase=[(*A.PHASES, "combine")[i] for i in q.phase], rise_and_fall=q["mark"] == 2, dip=q["mark"] == 3, size=q["size"], tracking_jump=q.jump); M.to_parquet(od / "pieces_with_marks.parquet", index=False); T, order = overview(q, L, W); T.to_csv(tb / "types.csv", index=False); order.to_csv(tb / "order.csv", index=False); L.groupby("data").size(); pd.DataFrame([{"phase": A.PHASES[k], "plays": q.play[q.phase == k].nunique(), "pieces": int((q.phase == k).sum())} for k in range(4)]).to_csv(tb / "phases.csv", index=False)
    g, c = q[(q.data == "games") & (q.position != "LB")], q[(q.data == "combine") & (q.position != "LB")]; bent = lambda t: t["mark"].to_numpy(); code = lambda v, n: pd.Categorical(v, n).codes.astype(int); S, X = [], []
    for p in POS:
        t = g[(g.position == p) & (g.phase < 3)]; n = min(int(t.piece.max()), 16); t = t[t.piece <= n]; S.append(simple_shares(t, t.piece.to_numpy() - 1, range(1, n + 1), t.type.to_numpy(), C, {"what": "time", "scope": p}))
    w = g[(g.position == "WR") & (g.phase == 0) & (g.route != "")]; n = w.groupby("route").pi.nunique()
    for r in sorted(n.index): t = w[(w.route == r) & (w.piece <= 12)]; m = int(t.piece.max()); S.append(simple_shares(t, t.piece.to_numpy() - 1, range(1, m + 1), t.type.to_numpy(), C, {"what": "route by time", "scope": r}))
    for d in sorted(c.drill.unique()): t = c[(c.drill == d) & (c.piece <= 24)]; m = int(t.piece.max()); S.append(simple_shares(t, t.piece.to_numpy() - 1, range(1, m + 1), t.type.to_numpy(), C, {"what": "drill by time", "scope": d}))
    pd.concat(S).to_csv(tb / "shares_by_piece_number.csv", index=False); dr = sorted(c.drill.unique()); rt = sorted(w.route.unique())
    for scope, t, cell, names in (("position, by the throw", g[g.phase == 0], "position", POS), ("position, after the throw", g[g.phase == 2], "position", POS), ("position, combine", c, "position", POS), ("time, games", g[g.phase < 3], "tg", range(5)), ("route", w, "route", rt), ("drill", c, "drill", dr)): X.append(simple_shares(t, code(t[cell], names), names, bent(t), C, {"scope": scope}))
    X = pd.concat(X); X = X[X.type.isin([2, 3])]; X["mark"] = X.type.map({2: "rise and fall", 3: "dip"}); X.drop(columns="type").to_csv(tb / "marks.csv", index=False); say("types, marks and shares")
    parts = ("positions", "when", "routes", "drills", "time", *(("few",) if sample else ())); jobs = []
    with Pool(6) as pool:
        a = [pool.apply_async(findings, ((s, Q[s], C, parts),)) for s in STARTS]; b = [pool.apply_async(w_pairs, ((s, Q[s], C),)) for s in STARTS]; e = [pool.apply_async(w_players, ((s, Q[s], draws),)) for s in STARTS]; f = [pool.apply_async(w_follow, ((s, Q[s], W, C, None),)) for s in STARTS]; y = [pool.apply_async(years, ((s, Q[s], C),)) for s in STARTS]
        N = pd.concat([x.get() for x in a]); N.to_csv(tb / "comparisons_each_start.csv", index=False); O = together(N); O.to_csv(tb / "comparisons.csv", index=False); say(f"comparisons: {O.solid.sum()} solid of {(~O.thin).sum()} not thin"); B = pd.concat([x.get() for x in b]); B.to_csv(tb / "same_type_same_label.csv", index=False); pd.concat([x.get()[0] for x in e]).to_csv(tb / "players.csv", index=False); pd.concat([x.get()[1] for x in e]).to_csv(tb / "players_by_type.csv", index=False); say("pairs and players"); V = pd.concat([x.get() for x in f]); V.to_csv(tb / "follows_each_start.csv", index=False); FO = together(V, 1.); say("what follows what")
        Y = [x.get() for x in y]; T = pd.concat([x[0] for x in Y]); D = together(pd.concat([x[1] for x in Y])); D.to_csv(tb / "years_same_drill.csv", index=False); w = T[T.position.isin(["", "all"])].groupby([*KEY, "years"], sort=False).agg(diff=("diff", "mean"), players=("players", "min")).unstack("years"); w.columns = [f"{x} {y_}" for x, y_ in w.columns]; w = O[(O.part == "drills") | O.scope.str.startswith("combine")].merge(w.reset_index(), on=KEY, how="inner"); d4 = w[[f"start {s}" for s in STARTS]].mean(axis=1); few = (w[["players 2023-24", "players 2025"]].min(axis=1) < A.MIN_PLAYERS) | w[["diff 2023-24", "diff 2025"]].isna().any(axis=1); w["years_flag"] = np.where(few, "too few in one year group", np.where((np.sign(w["diff 2025"]) != np.sign(d4)) | (w["diff 2025"].abs() < w["diff 2023-24"].abs() / 2), "could be the rounding", "holds in 2025")); w.to_csv(tb / "combine_by_year.csv", index=False); say("years")
        nm = cutnoise.noise_model(load_config()); rng = np.random.default_rng(12); v = rng.choice(q.speed[q.type > 0].to_numpy(), 600 if sample else RUNS); st = pool.map(w_steady, [(p, m, i, ref, nm) for m in (.5, 1.) for i, p in enumerate(np.array_split(v, 6))]); rows, sh = [], []
        for m in (.5, 1.):
            z = [x for x in st if x[0] == m]; sh.append(pd.DataFrame({"noise": m, "type": range(A.K), "share": 100 * sum(x[3] for x in z) / sum(x[3].sum() for x in z)}))
            for (s, k) in z[0][1]:
                o, x = sum(y_[1][s, k] for y_ in z), sum(y_[2][s, k] for y_ in z); i, j = np.meshgrid(range(A.K), range(A.K), indexing="ij"); rows.append(pd.DataFrame({"noise": m, "start": s, "skip": k, "cell": i.ravel(), "type": j.ravel(), "ratio": np.where(x > 0, o / np.where(x > 0, x, 1), np.nan).ravel(), "expected": x.ravel()}))
        Z = pd.concat(rows); Z.to_csv(tb / "steady_runs.csv", index=False); pd.concat(sh).to_csv(tb / "steady_runs_share.csv", index=False); say("steady runs")
        lk = pool.map(w_luck, [(n, L, W, U, draws if sample else 300) for n in range(LUCK)], chunksize=1); lf = pool.starmap_async(_luck_follow, [(n, s, Q[s], W, C) for n in range(2 if sample else LUCK) for s in STARTS], chunksize=1).get()
    lk = pd.concat(lk); G = pd.concat([together(pd.concat([x for n_, x in lf if n_ == n]), 1.).assign(shuffle=n) for n in {n for n, _ in lf}]); lk = pd.concat([lk, G[G.position == "all"].groupby(["part", "scope", "how", "shuffle"], sort=False).agg(tested=("thin", lambda v: int((~v).sum())), solid=("solid", "sum")).reset_index()]); real = pd.concat([O[O.position.isin(["", "all"])], FO[FO.position == "all"]]).groupby(["part", "scope", "how"], sort=False).agg(tested=("thin", lambda v: int((~v).sum())), solid=("solid", "sum")).reset_index(); lk = real.merge(lk.groupby(["part", "scope", "how"]).solid.agg(["mean", "max"]).rename(columns={"mean": "solid by luck", "max": "most by luck"}).reset_index(), how="left"); lk.to_csv(ck / "luck.csv", index=False)
    FO = left(FO, Z); FO.to_csv(tb / "follows.csv", index=False); second(q, O, FO, B).to_csv(ck / "second_calculation.csv", index=False); say(f"luck; {int(FO.left.sum())} pairs left"); print(lk.to_string())


def second(q, O, FO, B):
    """Some numbers again, in plain code, one player and one play at a time."""
    out = []; g = q[(q.data == "games") & (q.phase == 0)]; sh = lambda t: t.groupby("pi").type.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(A.K), fill_value=0)
    for p, k in (("WR", 3), ("DB", 2), ("OL", 4)):
        m = {x: sh(g[g.position == x])[k].mean() for x in POS}; d = 100 * (m[p] - np.mean([v for x, v in m.items() if x != p])); r = O[(O.part == "positions") & (O.scope == "games, by the throw") & (O.how == AS) & (O.cell == p) & (O.type == k)].iloc[0]; out += [("share", p, k, 100 * m[p], r.share), ("difference", p, k, d, r["start 0"])]
    w = g[(g.position == "WR") & (g.route != "")]; r = O[(O.part == "routes") & (O.scope == "all") & (O.how == AS) & (O.cell == "HITCH") & (O.type == 12)].iloc[0]; out.append(("share", "HITCH", 12, 100 * sh(w[w.route == "HITCH"])[12].mean(), r.share)); rng = np.random.default_rng(0)
    for a, b in ((9, 14), (3, 2)):                                                 # random order drawn 300 times instead of worked out
        obs, exp = {}, {}
        for (p, i), t in g[g.position == "DB"].groupby(["pi", "play"]):
            y = t.type.to_numpy(); obs.setdefault(p, []).append((((y[:-1] == a) & (y[1:] == b)).sum(), len(y) - 1)); Y = y[rng.random((300, len(y))).argsort(1)] if (a in y and b in y) else None; exp.setdefault(p, []).append(((Y[:, :-1] == a) & (Y[:, 1:] == b)).sum(1).mean() if Y is not None else 0.)
        n = {p: sum(x[1] for x in v) for p, v in obs.items()}; v = np.mean([sum(x[0] for x in obs[p]) / n[p] for p in n if n[p]]) / np.mean([sum(exp[p]) / n[p] for p in n if n[p]]); r = FO[(FO.scope == SEQ[0]) & (FO.how == AS) & (FO.position == "DB") & (FO.cell == a) & (FO.type == b)].iloc[0]; out.append(("times chance, DB", a, b, v, r["start 0"]))
    out = pd.DataFrame(out, columns=["what", "cell", "type", "second", "first"]); out["difference"] = (out.second - out["first"]).abs(); assert (out.difference[~out.what.str.startswith("times")] < 1e-9).all() and (out.difference < .08 * out["first"].abs().clip(lower=.5)).all(), out.to_string(); return out


def _luck_follow(n, s, q, W, C):
    return n, w_follow((s, q, W, C[:301], 1000 + n))


def left(T, Z):
    """Which pairs of types are left after one skipped and the steady runs."""
    g = Z[Z.expected >= 20].assign(l=lambda t: np.log2(t.ratio.clip(lower=1 / 32))).groupby(["noise", "skip", "cell", "type"]).l.mean().unstack(["noise", "skip"]); base = T[T.how.isin([AS, SPEED])].copy(); sk = T[~T.how.isin([AS, SPEED])].copy(); sk["how"] = sk.how.str.replace(", one skipped", ""); m = base.merge(sk[[*KEY, "solid", "start 0", "start 1", "start 2", "start 3"]], on=KEY, how="left", suffixes=("", " skipped")); lg = np.log2(m[[f"start {s}" for s in STARTS]].clip(lower=1 / 32)).mean(axis=1); ls = np.log2(m[[f"start {s} skipped" for s in STARTS]].clip(lower=1 / 32)).mean(axis=1); m["log2"] = lg; m["log2 skipped"] = ls; at = pd.MultiIndex.from_frame(m[["cell", "type"]]); bad = np.zeros(len(m), bool)
    for n in (.5, 1.): v = g[n, 0].reindex(at).to_numpy() if (n, 0) in g else np.full(len(m), np.nan); m[f"steady {n:g}x, log2"] = v; bad |= (np.sign(v) == np.sign(lg)) & (np.abs(v) >= np.abs(lg) / 2)
    m["steady_makes_it"] = bad; m["left"] = m.solid & m["solid skipped"].fillna(False).astype(bool) & (np.sign(lg) == np.sign(ls)) & ~bad; return m


if __name__ == "__main__":
    main()
