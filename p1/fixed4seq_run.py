"""Layer 4, analysis 2: whole plays as strings of types (LOG.md, 2026-12-23). Everything saved before is only read.

    .venv/bin/python -m p1.fixed4seq_run                 -> out/reports/layers/fixed4_sequences/
    .venv/bin/python -m p1.fixed4seq_run sample OUT      a fifth of the players, few draws
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from . import cutnoise, fixed4 as F, fixed4an as A, fixed4an_run as N, fixed4seq as Q, fixed4v3 as E, speedshared as H, together as G, turnv1 as V
from .common import load_config, out_dir
from .fixed4_run import SPEED_NOISE
from .together_run import allowed, tracking

STARTS, LEAST, GROUPS, SEED = (0, 1, 2, 3), 11, 18, 20261223
POS = N.POS
COPIES = ("clean", "noise", "ended")
CODES = ("type", "speed18", "path", "speed", "angle")
STR, SL, NO = "strictly in time", "slip of one place", "no order"
L4, SH, MIX, MIXG, S18, SIX, LEN = "layer 4 types", "layer 4 types, shuffled", "how much of each type", "how much of each type, using the gaps", "average speed in 18 groups", "the 6 features", "length alone"
LAYER = {"path": "path types", "speed": "speed types", "angle": "angle types"}
WITH = {k: f"layer 4 + {v}" for k, v in LAYER.items()}
ALL3, ALL4 = "path, speed and angle types", "layer 4 + path, speed and angle types"
ORDER = (L4, SH, MIX, MIXG, S18, SIX, *LAYER.values(), *WITH.values(), ALL3, ALL4, LEN)
DIFFS = [(L4, SH), (L4, MIX), (L4, MIXG), (L4, S18), (SIX, L4), *[(L4, v) for v in LAYER.values()], *[(WITH[k], LAYER[k]) for k in LAYER], (ALL4, ALL3), (L4, ALL3), (L4, LEN)]


def where():
    if "sample" in sys.argv:
        d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "layers", "fixed4_sequences"), False


# ---------------------------------------------------------------- one play
def codes(t, k, x, y):
    """Smoothed frames, and the settled type of each layer at every frame (0 = no angle piece yet)."""
    f = F.frames(k, x, y); n = len(f); L = G.path_layer(k, x, y, G.settled()[0]); s, a, e = G.speed_layer(k, x, y); B = V.cut_and_type(k, x, y, t["left"], t["defense"]); at = np.arange(n); out = np.zeros((n, 3), np.int16); assert len(s) == n; kinds = []
    for j, (b, ty) in enumerate(((L["frame"][:-1], G.path_types(L)[0]), (e[:-1], G.speed_types(s, a, e)), (B.first_frame.to_numpy(), B.type.to_numpy()))):
        kinds.append(np.asarray(ty, int))
        if len(ty): out[:, j] = np.r_[0, ty][np.searchsorted(b, at, "right")]
    return f, out, kinds


def w_play(a):
    t, nm = a; k, x, y = t["k"], t["x"], t["y"]; o = {"clean": codes(t, k, x, y), "noise": codes(t, k, *cutnoise.add_tracking_noise(x, y, nm, .5, np.random.default_rng([SPEED_NOISE, t["id"]])))}
    if t["data"] == "games": q = k <= t["throw"]; o["ended"] = codes(t, k[q], x[q], y[q])
    return o


# ---------------------------------------------------------------- all plays
def choose(cfg, sample):
    """The plays used, with their label and usable frames."""
    L = pd.read_parquet(cfg["paths"]["out"] / "reports/layers/fixed4/work/plays.parquet"); u, r = allowed(cfg); assert set(L.id[L.data == "games"]) == set(u.unit_id) and set(L.id[L.data == "combine"]) == set(r.rep_id); g = (L.data == "games").to_numpy(); L["row"] = np.arange(len(L)); L["year"] = np.where(g, 0, L.id.map(r.set_index("rep_id").draft_year).fillna(0)).astype(int); L["throw"] = np.where(g, L.id.map(pd.Series((u.pass_fi - u.snap_fi).to_numpy(float), u.unit_id)), np.nan); L["use"] = np.where(g, np.minimum(L.throw, L.frames - 1), L.frames - 1); L["group"] = np.where(g, "games", L.position); L["label"] = np.where(g, L.route, L.drill)
    L = L[np.where(g, (L.position == "WR") & (L.route != "") & np.isfinite(L.throw), L.position != "LB")]; T = [{"step": "WR plays with a route and a throw, and reps", "games": (L.data == "games").sum(), "combine": (L.data == "combine").sum()}]; L = L[L.use >= LEAST]; T.append({"step": f"at least {LEAST} frames after the start", "games": (L.data == "games").sum(), "combine": (L.data == "combine").sum()}); n = L.groupby(["group", "label"]).player.transform("nunique"); L = L[n >= np.where(L.data == "games", 20, 10)]; T.append({"step": "routes with 20 players, drills with 10 at the position", "games": (L.data == "games").sum(), "combine": (L.data == "combine").sum()}); L["use"] = L.use.astype(int)
    if sample: p = np.sort(L.player.unique()); L = L[L.player.isin(np.random.default_rng(0).choice(p, len(p) // 4, replace=False))]
    return L.reset_index(drop=True), u, r, pd.DataFrame(T)


def pieces(L, frames, codes_, off, ref, s, most=None):
    """All pieces of all plays at one start: codes, features, average speed."""
    m = (L.use.to_numpy() - s) // F.M; at = np.repeat(np.arange(len(L)), m); first = s + F.M * (np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)); i = off[at] + first; P = frames[i[:, None] + np.arange(F.M + 1)]; t, b, _, _ = N.typed(P, ref); Z = F.stretched(E.scaled(F.features(P), b["net_speed_change"], ref[0], ref[1]), E.weights("E"))[:, E.columns("E")]; c = codes_[i + F.M // 2]
    return {"off": np.r_[0, np.cumsum(m)][:-1], "n": m, "type": t.astype(np.int64), "X": Z, "avg": b["average_speed"], **{k: c[:, j].astype(np.int64) for j, k in enumerate(("path", "speed", "angle"))}}


def tables_of_gaps(cfg, ref, largest=False):
    """Gap table per layer with group 0, the 18 speed groups. Weights: every piece of layer 4 that moves, positions equal, games and combine half each."""
    rep = cfg["paths"]["out"] / "reports"; D = {"type": np.load(rep / "layers/fixed4_v3/types/E_0.75/gaps.npz")["gaps"]}; assert np.allclose(D["type"], F.between(ref[2]))
    D["path"] = pd.read_csv(rep / "path/step5/gaps_between_types_best_turn.csv").iloc[:, 1:].to_numpy(float); g = pd.read_csv(rep / "speed/types_shared/gaps_between_types_plain.csv"); d = np.zeros((156, 156)); d[g.type_a - 1, g.type_b - 1] = d[g.type_b - 1, g.type_a - 1] = g.gap_together; D["speed"] = d; q = V.types(); D["angle"] = V.apart(q[:, None], q[None]).astype(float)
    assert [D[k].shape for k in ("type", "path", "speed", "angle")] == [(18, 18), (181, 181), (156, 156), (48, 48)] and all(np.allclose(v, v.T) for v in D.values()); return D


def shares(cfg, L):
    """Share of every type over all pieces at start 0 (every play of rounds 1 to 3, LB out), and the 18 speed groups."""
    rep = cfg["paths"]["out"] / "reports"; P = pd.read_parquet(rep / "layers/fixed4/pieces.parquet", columns=["data", "id", "position", "first_frame", "average_speed", "is_LB", "is_still"]); T = pd.read_parquet(rep / "layers/fixed4_v3/types/E_0.75/piece_types.parquet", columns=["type"]).type.to_numpy(float, na_value=0).astype(int); keep = ~P.is_LB.to_numpy(); P, T = P[keep].reset_index(drop=True), T[keep]; w = H.weights(P.position.to_numpy(str), (P.data == "combine").to_numpy(int)); mid = P.first_frame.to_numpy() + 2; out = {"type": (T, 18)}
    p = pd.read_parquet(rep / "path/step4/segment_types.parquet", filters=[("method", "==", "C yards"), ("level", "==", "few"), ("limit", "==", .04)], columns=["id", "i0", "type"]).assign(data="games"); q = pd.read_parquet(rep / "path/step6/combine_segments.parquet", columns=["id", "i0", "type"]).assign(data="combine"); s = pd.read_parquet(rep / "speed/types_shared/segment_types.parquet"); a = pd.read_parquet(rep / "angle/v1_final/pieces.parquet")
    S = {"speed": s.assign(data=np.where(s.side == "game", "games", "combine"), id=s.play_or_rep, i0=s.start_frame, type=s.type_plain), "angle": a.assign(i0=a.first_frame)}; key = P[["data", "id"]].assign(f=mid, o=np.arange(len(P)))
    for k, z in S.items(): m = pd.merge_asof(key.sort_values("f", kind="stable"), z[["data", "id", "i0", "type"]].astype({"i0": np.int64}).sort_values("i0", kind="stable"), left_on="f", right_on="i0", by=["data", "id"]).sort_values("o"); out[k] = (m.type.fillna(0).to_numpy(int), len(np.load(rep / "speed/types_shared/average_curves.npz")["plain_rule"]) if k == "speed" else 48)
    moving = ~P.is_still.to_numpy(); W = {k: np.bincount(t, w * moving, n + 1)[1:] for k, (t, n) in out.items()}; b, m = Q.equal_groups(P.average_speed.to_numpy(), w, GROUPS); return {k: v / v.sum() for k, v in W.items()}, b, m, p, q


# ---------------------------------------------------------------- distances of one group
def distances(I, Aq, Bq, T, ok, first=0, last=10 ** 6, shuffles=5, few=False):
    """Every description -> {(name, how): [matrices]}. Aq, Bq: the scored play's pieces and its partners' pieces."""
    oa, na, ob, nb = Aq["off"][I], Aq["n"][I], Bq["off"][I], Bq["n"][I]; no = np.zeros((1, 0)); D = {}
    def d(k, how, seed=0, X=False):
        g = T["type" if X else k]; return Q.gaps(oa, na, Aq["type" if X else k], Aq["X"] if X else no, ob, nb, Bq["type" if X else k], Bq["X"] if X else no, g, ok, how, seed, first, last)
    for name, how in ((STR, Q.STRICT), (SL, Q.SLIP)):
        D[L4, name] = [d("type", how)]; D[SH, name] = [d("type", how, s + 1) for s in range(shuffles)]; D[S18, name] = [d("speed18", how)]; D[SIX, name] = [d("type", how, X=True)]
        if few: continue
        for k, v in LAYER.items(): D[v, name] = [d(k, how)]; D[WITH[k], name] = [Q.together(D[L4, name][0], D[v, name][0])]
        D[ALL3, name] = [Q.together(*[D[v, name][0] for v in LAYER.values()])]; D[ALL4, name] = [Q.together(D[L4, name][0], *[D[v, name][0] for v in LAYER.values()])]
    D[MIX, NO] = [d("type", Q.SHARES)]; D[MIXG, NO] = [d("type", Q.CHEAPEST)]; return D


def run_group(name, L, Aq, Bq, T, C, info, share=.8, cells=None, least_pieces=0, label=None, first=0, last=10 ** 6, few=False, by=False, keep=False):
    """All descriptions on one group's plays. -> rows with draws. cells: which pairs may be compared (year groups)."""
    I = np.flatnonzero((L.group == name).to_numpy() & (Aq["n"] >= least_pieces) & (Bq["n"] >= least_pieces)); S = L.iloc[I]; pl, p = np.unique(S.player, return_inverse=True); names, lab = np.unique(S.label if label is None else label[I], return_inverse=True); use_ = S.use.to_numpy(); ok = Q.similar(use_, share) & (p[:, None] != p[None])
    if cells is not None: y = S.year.to_numpy() >= 2025; ok &= {"both 2023-24": ~y[:, None] & ~y, "both 2025": y[:, None] & y, "one of each": y[:, None] != y}[cells]
    use = Q.scored(ok, lab, p); out = []; none = {"rows": [], "facts": {**info, "group": name, "plays": 0, "players": 0}}
    if use.sum() < 20: return none
    cnt = C(name, pl); D = distances(I, Aq, Bq, T, ok, first, last, few=few); D[LEN, NO] = [np.where(ok, np.abs(np.log(use_[:, None] / use_[None])), np.nan).round(6).astype(np.float32)]; per = {}
    for (d, how), M in D.items():
        R = np.mean([Q.checks(m, lab, ok, use, p, cnt) for m in M], 0); per[d, how] = R[:2, :, 0]
        for j, w in enumerate(("closer", "ten")): out.append({**info, "group": name, "label": "all", "description": d, "how": how, "what": w, "draws": Q.per_player(R[j], p, cnt)})
        if d == L4 and how == STR: out.append({**info, "group": name, "label": "all", "description": "chance", "how": NO, "what": "ten", "draws": Q.per_player(R[2], p, cnt)})
        if by:
            for k, l in enumerate(names):
                m = use & (lab == k)
                if not m.any(): continue
                f = {"plays": int(m.sum()), "players": len(np.unique(p[m]))}; out += [{**info, **f, "group": name, "label": l, "description": d, "how": how, "what": w, "draws": Q.per_player(R[j][m], p[m], cnt)} for j, w in enumerate(("closer", "ten"))]
                if d == L4 and how == STR: out.append({**info, **f, "group": name, "label": l, "description": "chance", "how": NO, "what": "ten", "draws": Q.per_player(R[2][m], p[m], cnt)})
    n = ok.sum(1); n = n[use]; pairs = np.minimum(Aq["n"][I][:, None], Bq["n"][I][None])[ok & use[:, None]]; res = {"rows": out, "facts": {**info, "group": name, "plays": int(use.sum()), "players": len(np.unique(p[use])), "labels": len(np.unique(lab[use])), "partners, middle": float(np.median(n)), "shared pieces, middle": float(np.median(np.clip(np.minimum(pairs, last) - first, 0, None))), "plays not scored": int((~use).sum())}}
    if by: res["mixed"] = mixed(name, D, lab, ok, use, p, cnt, names)
    if keep: res |= {"I": I, "D": D[L4, STR][0], "ok": ok, "use": use, "per": per}
    return res


def mixed(name, D, lab, ok, use, p, cnt, names):
    """Label by label: how often the same label is closer than each other label, and which labels are among the 10 closest."""
    one = cnt[:, :min(cnt.shape[1], 101)]; O = []
    for d, how in ((L4, STR), (L4, SL), (SIX, STR), (ALL3, STR)):
        a, b = Q.closest_labels(D[d, how][0], lab, ok, use, names)
        for k2, l2 in enumerate(names):
            q = ok & (lab[:, None] != k2) & ((lab[:, None] == lab) | (lab == k2)); R = Q.checks(D[d, how][0], lab, q, use & (lab != k2), p, one)[0]
            for k, l in enumerate(names):
                m = use & (lab == k)
                if not m.any(): continue
                o = {"group": name, "description": d, "how": how, "label": l, "other": l2, "share of the 10 closest": 100 * Q.per_player(a[m][:, [k2]], p[m], cnt[:, :1])[0], "chance": 100 * Q.per_player(b[m][:, [k2]], p[m], cnt[:, :1])[0], "players": len(np.unique(p[m])), "other players": len(np.unique(p[lab == k2]))}
                if k != k2: v = 100 * Q.per_player(R[m], p[m], one); o |= {"same is closer": v[0], "low": np.nanquantile(v[1:], .025) if np.isfinite(v[1:]).any() else np.nan, "high": np.nanquantile(v[1:], .975) if np.isfinite(v[1:]).any() else np.nan}
                O.append(o)
    return pd.DataFrame(O)


# ---------------------------------------------------------------- results
def with_combine(rows):
    """Adds 'combine' = the positions averaged, draw by draw (only if all six are there)."""
    B = {}
    for r in rows:
        if r["label"] == "all" and r["group"] in POS: B.setdefault((r["check"], r["description"], r["how"], r["what"]), []).append(r)
    return rows + [{**v[0], "group": "combine", "draws": np.mean([r["draws"] for r in v], 0), "positions": len(v)} for v in B.values() if len(v) > 1]


def finish(rows):
    """Long tables: values with ranges, and differences between descriptions on the same draws."""
    T, X = [], {}
    for r in rows:
        v = 100 * r["draws"]; T.append({**{k: z for k, z in r.items() if k != "draws"}, "value": v[0], "low": np.nanquantile(v[1:], .025), "high": np.nanquantile(v[1:], .975)}); X[r["check"], r["group"], r["label"], r["what"], r["description"], r["how"]] = v
    O = []; keys = {k[:4] for k in X}
    for k in sorted(keys):
        for how in (STR, SL):
            get = lambda d: X.get((*k, d, how), X.get((*k, d, NO)))
            for a, b in DIFFS:
                u, v = get(a), get(b)
                if u is None or v is None: continue
                d = u - v; O.append({"check": k[0], "group": k[1], "label": k[2], "what": k[3], "how": how, "a": a, "b": b, "diff": d[0], "low": np.nanquantile(d[1:], .025), "high": np.nanquantile(d[1:], .975)})
        u, v = X.get((*k, L4, SL)), X.get((*k, L4, STR))
        if u is not None: d = u - v; O.append({"check": k[0], "group": k[1], "label": k[2], "what": k[3], "how": "slip minus strict", "a": L4, "b": L4, "diff": d[0], "low": np.nanquantile(d[1:], .025), "high": np.nanquantile(d[1:], .975)})
    return pd.DataFrame(T), pd.DataFrame(O)


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od, sample = where(); tb = od / "tables"; wk = od / "work"; tb.mkdir(exist_ok=True); wk.mkdir(exist_ok=True); cores = max(os.cpu_count() - 4, 2); rep = cfg["paths"]["out"] / "reports/layers"; ref = N.references(rep / "fixed4", rep / "fixed4_v3"); L, u, r, steps = choose(cfg, sample); steps.to_csv(tb / "plays.csv", index=False); draws = 40 if sample else 300
    u, r = u[u.unit_id.isin(L.id[L.data == "games"])], r[r.rep_id.isin(L.id[L.data == "combine"])]; tr = {(t["data"], t["id"]): t for t in tracking(cfg, u, r)}; tr = [tr[k] for k in zip(L.data, L.id)]; nm = cutnoise.noise_model(cfg); say(f"{len(L):,} plays")
    with Pool(cores) as pool: out = pool.map(w_play, [(t, nm) for t in tr], chunksize=40)
    say("layers at every frame, clean, noisy and ended at the throw"); z = np.load(rep / "fixed4/work/arrays.npz"); of, fr = z["offset"], z["frames"]
    for i in range(len(L)): assert np.array_equal(out[i]["clean"][0], fr[of[L.row[i]]:of[L.row[i] + 1]]), "frames are not round 1's"
    p, b, mid, sp, sq = shares(cfg, L)
    s_, a_ = pd.read_parquet(rep.parent / "speed/types_shared/segment_types.parquet"), pd.read_parquet(rep.parent / "angle/v1_final/pieces.parquet"); s_ = s_.assign(id=s_.play_or_rep, i0=s_.start_frame, type=s_.type_plain, data=np.where(s_.side == "game", "games", "combine")); a_ = a_.assign(i0=a_.first_frame)
    for d, path in (("games", sp), ("combine", sq)):                                 # every layer once more against the saved types
        i = np.flatnonzero(L.data == d)
        for j, t in enumerate((path, s_[s_.data == d], a_[a_.data == d])): g = {k: v.type.to_numpy() for k, v in t[t.id.isin(L.id.iloc[i])].sort_values(["id", "i0"], kind="stable").groupby("id")}; bad = [L.id[q] for q in i if not np.array_equal(out[q]["clean"][2][j], g.get(L.id[q], []))]; assert not bad, (d, j, len(bad), "types are not the saved ones")
    D = tables_of_gaps(cfg, ref); sets = {}
    for c in COPIES:
        J = [o.get(c, o["clean"]) for o in out]; n = np.array([len(j[0]) for j in J]); off = np.r_[0, np.cumsum(n)][:-1]; f, k = np.concatenate([j[0] for j in J]), np.concatenate([j[1] for j in J]); assert (n > L.use).all()
        for s in STARTS if c == "clean" else (0,): sets[c, s] = pieces(L, f, k, off, ref, s); sets[c, s]["speed18"] = np.digitize(sets[c, s]["avg"], b)
    old = pd.read_parquet(rep / "fixed4_analysis/pieces_with_marks.parquet", columns=["data", "id", "piece", "type"]); m = np.repeat(np.arange(len(L)), sets["clean", 0]["n"]); mine = pd.DataFrame({"data": L.data.to_numpy()[m], "id": L.id.to_numpy()[m], "piece": np.arange(len(m)) - sets["clean", 0]["off"][m] + 1, "mine": sets["clean", 0]["type"]}).merge(old, on=["data", "id", "piece"], how="left", validate="1:1"); assert (mine.mine == mine.type).all(), "types are not analysis 1's"
    c0 = sets["clean", 0]; moving = c0["type"] > 0; wt = H.weights(L.position.to_numpy(str)[m], (L.data == "combine").to_numpy(int)[m]); pp = np.bincount(c0["path"], wt * moving, 182)[1:]; p["path"] = pp / pp.sum(); T, still = {}, []
    for k in D:
        T[k], v = Q.with_still(D[k], p[k]); w = Q.with_still(D[k], p[k], True)[1]; still.append({"layer": k, "average gap (used)": v, "largest gap": w, "% of pieces in group 0, games": 100 * (c0[k] == 0)[(L.data == "games").to_numpy()[m]].mean(), "% of pieces in group 0, combine": 100 * (c0[k] == 0)[(L.data == "combine").to_numpy()[m]].mean()})
    T["speed18"] = np.abs(mid[:, None] - mid); big = {**T, "type": Q.with_still(D["type"], p["type"], True)[0]}; pd.DataFrame(still).to_csv(tb / "still.csv", index=False); pd.DataFrame({"group": np.arange(1, 19), "average speed": mid, "from": np.r_[0, b]}).to_csv(tb / "speed_groups.csv", index=False); say("pieces")
    memo = {}
    def C(name, pl):
        """Players x draws, the same draws for a player in every check."""
        if name not in memo: a = np.unique(L.player[L.group == name]); memo[name] = a, A.redraws(np.zeros(len(a), int), draws, seed=SEED).T
        a, M = memo[name]; return M[np.searchsorted(a, pl)].astype(float)
    numba.set_num_threads(cores); rows, facts, mix, kept = [], [], [], {}; names = ["games", *POS]; rng = np.random.default_rng(SEED); lab = L.label.to_numpy(str); shuf = lab.copy()
    for g in names: i = np.flatnonzero(L.group == g); shuf[i] = lab[rng.permutation(i)]
    job = lambda chk, a, b_, tab=T, which=names, **kw: [_take(run_group(g, L, a, b_, tab, C, {"check": chk}, **kw), rows, facts, mix, kept, g) for g in which]
    for s in STARTS: job(f"start {s}", sets["clean", s], sets["clean", s], by=s == 0, keep=s == 0); say(f"start {s}")
    job("start 0 against start 2", c0, sets["clean", 2]); job("0.5x noise", sets["noise", 0], sets["noise", 0]); say("start 0 against 2, noise"); job("ended at the throw", sets["ended", 0], sets["ended", 0], which=["games"]); job("length within 90%", c0, c0, share=.9); job("still: largest gap", c0, c0, tab=big, few=True); job("labels shuffled", c0, c0, label=shuf); say("throw, 90%, still, shuffled labels")
    for w, a, b_ in (("whole shared time", 0, 10 ** 6), ("pieces 1 to 3", 0, 3), ("pieces 4 to 6", 3, 6), ("piece 4 on", 3, 10 ** 6)): job(f"when: {w}", c0, c0, first=a, last=b_, least_pieces=6)
    for w in ("both 2023-24", "both 2025", "one of each"): job(f"years: {w}", c0, c0, cells=w, which=list(POS))
    say("when, years"); R, X = finish(with_combine(rows)); R.to_csv(tb / "results.csv", index=False); X.to_csv(tb / "differences.csv", index=False); pd.DataFrame(facts).to_csv(tb / "sizes.csv", index=False); pd.concat(mix).to_csv(tb / "label_against_label.csv", index=False)
    L.to_parquet(wk / "plays.parquet", index=False); np.savez_compressed(wk / "pieces.npz", **{f"{c}|{s}|{k}": v for (c, s), q in sets.items() for k, v in q.items()}); np.savez_compressed(wk / "games.npz", **{k: kept["games"][k] for k in ("I", "D", "ok", "use")}); np.savez(wk / "gap_tables.npz", **T)
    q = pd.concat([pd.DataFrame({"play": v["I"], **{f"{d}|{h}|{w}": x[j] for (d, h), x in v["per"].items() for j, w in enumerate(("closer", "ten"))}})[v["use"]] for v in kept.values()]); q.to_parquet(wk / "per_play.parquet", index=False); say("saved")
    q = R[(R.check == "start 0") & (R.label == "all") & R.group.isin(["games", "combine"])]; print(q.pivot_table(index=["description", "how"], columns=["what", "group"], values="value").reindex(pd.MultiIndex.from_product([[*ORDER, "chance"], [STR, SL, NO]])).dropna(how="all").round(1).to_string())


def _take(o, rows, facts, mix, kept, g):
    rows += o["rows"]; facts.append(o["facts"])
    if "mixed" in o: mix.append(o["mixed"])
    if "D" in o: kept[g] = {k: o[k] for k in ("I", "D", "ok", "use", "per")}


if __name__ == "__main__":
    main()
