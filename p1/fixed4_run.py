"""Layer 4, fixed 4-frame pieces: builds the pieces, features and six sets of types, and runs the checks (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.fixed4_run features          pieces, features, noise, scaling     -> out/reports/layers/fixed4/
    .venv/bin/python -m p1.fixed4_run types             the six sets and all checks on them
    ... sample OUT                                      about 1,500 plays, written to the folder OUT
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import cutnoise, data, fixed4 as F, fixed4_check as K, pathcut_types as T, speedcombine_grid as SG, speedfull as W, speedshared as H
from .common import load_config, out_dir
from .together_run import SPEED_NOISE, allowed, tracking

SHIFTS, NOISE, NEAR, WORKERS, FAKE = (1, 2, 3), (.5, 1.), (1.1, 1.25), 9, 20000
SETS = [(v, l) for v in "AB" for l in F.LIMITS]
tag = lambda v, l: f"{v}_{l:g}"


def where(argv=None):
    """Output folder, and whether this is the small sample."""
    a = sys.argv if argv is None else argv
    if "sample" in a:
        d = Path(a[a.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "layers", "fixed4"), False


def sub(od, *p):
    d = od.joinpath(*p); d.mkdir(parents=True, exist_ok=True); return d


def some(u, r, each=110):
    """Up to `each` random plays per position from games and from the combine, and one rep of every drill."""
    f = lambda t: t.groupby("pos_group", group_keys=False).sample(frac=1, random_state=0).groupby("pos_group").head(each); a = f(r); b = r.groupby("drill").head(1); return f(u).sort_values("unit_id"), pd.concat([a, b]).drop_duplicates("rep_id").sort_values("rep_id")


# ---------------------------------------------------------------- features
def w_play(a):
    """One play: frames, numbers beside each piece, features of the pieces, of moved pieces and of noisy copies."""
    t, nm = a; k, x, y = t["k"], t["x"], t["y"]; f = F.frames(k, x, y); P = F.cut(f); out = {"frames": f, "R": F.features(P), "wide": F.sparc_wide(f), "start": F.starts(len(f))[0], "left": F.starts(len(f))[1], **F.beside(P)}
    for s in SHIFTS:
        q = F.cut(f, s); out[f"shift{s}"] = F.features(q); out[f"slow{s}"] = (q[:, :, 2] < F.SLOW).sum(1)
    for m in NOISE:
        g = F.frames(k, *cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng([SPEED_NOISE, t["id"]]))); assert len(g) == len(f); out[f"noise{m:g}"] = F.features(F.cut(g))
    out["grid"] = F.features(F.cut(F.frames(k, *SG.on_grid(x, y, [20261226, int(t["id"])])))) if t["data"] == "games" else out["R"]
    return out


def vendor_jumps(cfg, tr):
    """Frames whose raw step doesn't fit the vendor's own speed, as in the speed layer. A mark only."""
    g, c = ([t["id"] for t in tr if t["data"] == w] for w in ("games", "combine")); u = data.game_units(cfg); r = data.drill_reps(cfg); out = {}
    for w, q in (("games", data.game_trajectories(u[u.unit_id.isin(g)], cfg, pre_snap=True) if g else []), ("combine", data.drill_trajectories(r[r.rep_id.isin(c)], cfg) if c else [])):
        for t in q:
            j = W.jumps(t["x"], t["y"], t["s"]); out[w, t["id"]] = j[t["k"] >= 0] if w == "games" else j
    return out


def build(cfg, od, sample, say):
    u, r = allowed(cfg); assert sample or (len(u), len(r)) == (17256, 5344); u, r = some(u, r) if sample else (u, r); tr = tracking(cfg, u, r); nm = cutnoise.noise_model(cfg); wk = sub(od, "work"); say(f"{len(u):,} plays, {len(r):,} reps")
    with Pool(WORKERS) as pool:
        out = pool.map(w_play, [(t, nm) for t in tr], chunksize=50)
    say("every play"); n = np.array([len(o["start"]) for o in out]); at = np.repeat(np.arange(len(tr)), n); j = lambda k: np.concatenate([o[k] for o in out])
    frames = np.array([len(o["frames"]) for o in out]); plays = pd.DataFrame([{k: t[k] for k in ("data", "id", "player", "position", "route", "drill")} for t in tr]).assign(frames=frames, pieces=n, left_over_moves=[o["left"] for o in out]); assert (4 * plays.pieces + plays.left_over_moves == np.maximum(plays.frames - 1, 0)).all(), "a move is missing or counted twice"
    P = plays.iloc[at][["data", "id", "player", "position", "route", "drill"]].reset_index(drop=True); P["piece"] = np.concatenate([np.arange(1, m + 1) for m in n]); P["first_frame"] = j("start"); P["last_frame"] = P.first_frame + F.M; P["seconds"] = P.first_frame / F.FS
    for k in ("average_speed", "distance", "signed_net_turn", "net_speed_change", "slow_frames"): P[k] = j(k)
    P[list(F.NAMES)] = j("R"); P["SPARC on 12 moves"] = j("wide"); st = pd.read_csv(cfg["paths"]["out"] / "reports/speed/types_shared/starts.csv").set_index("rep_id").verdict; J = vendor_jumps(cfg, tr)
    P["is_still"] = P.slow_frames == 5; P["is_slow"] = P.slow_frames.between(2, 4); P["one_slow_frame"] = P.slow_frames == 1; P["is_LB"] = P.position == "LB"; P["used"] = (P.slow_frames <= 1) & ~P.is_LB
    P["last_piece"] = P.piece == n[at]; P["doubtful_start"] = (P.data == "combine") & (P.piece == 1) & P.id.map(st).isin(["not real", "can't tell"]); P["position_jump"] = [bool(J[d, i][max(a - 2, 0):a + F.M + 3].any()) for d, i, a in zip(P.data, P.id, P.first_frame)]
    P["weight"] = 0.; q = P.used.to_numpy(); P.loc[q, "weight"] = H.weights(P.position.to_numpy(str)[q], (P.data == "combine").to_numpy(int)[q]); arr = {k: j(k) for k in (*(f"shift{s}" for s in SHIFTS), *(f"slow{s}" for s in SHIFTS), *(f"noise{m:g}" for m in NOISE), "grid")}; P["draft_year"] = pd.array(P.id.map(r.set_index("rep_id").draft_year).where(P.data == "combine"), dtype="Int32")
    for s in SHIFTS: arr[f"of{s}"] = np.repeat(np.arange(len(tr)), [len(o[f"shift{s}"]) for o in out])
    # ---- floors and scaling
    w = P.weight.to_numpy(); rng = np.random.default_rng(20261225); v = rng.choice(P.average_speed.to_numpy(), 2000 if sample else FAKE, p=w); parts = np.array_split(v, WORKERS)
    with Pool(WORKERS) as pool: fake = np.concatenate(pool.starmap(F.steady, [(p, nm, .5, [20261225, i]) for i, p in enumerate(parts)]))
    fr = F.features(fake); floor = np.median(F.small(fr), 0); floor[F.SPARC] = 0; R0 = P[list(F.NAMES)].to_numpy(); sc = F.fit_scale(R0[q], w[q], floor); Z = F.scaled(R0[q], sc); r_ = F.correlation(Z, w[q]); fw = F.feature_weights(r_)
    P.to_parquet(od / "pieces.parquet", index=False); plays.to_parquet(wk / "plays.parquet", index=False); np.savez(wk / "arrays.npz", frames=np.concatenate([o["frames"] for o in out]), offset=np.r_[0, np.cumsum(frames)], fake=fr, **arr)
    (od / "scaling.json").write_text(json.dumps({"features": F.NAMES, **{k: v.tolist() for k, v in sc.items()}, "steady SPARC": float(np.median(fr[:, F.SPARC])), "weights A": fw["A"].tolist(), "weights B": fw["B"].tolist(), "note": "straight / actual goes in as 1 - ratio. SPARC is not logged and has no floor"}, indent=1)); say(f"{len(P):,} pieces, {q.sum():,} used")
    C = K.check(tr, P, 200); C.to_csv(sub(od, "checks") / "recalculated.csv", index=False); say(f"200 pieces recalculated, largest difference {C.difference.max():.1e}"); assert C.difference.max() < 1e-6, "the second calculation disagrees"; return P, plays


def load(od):
    P = pd.read_parquet(od / "pieces.parquet"); z = np.load(od / "work/arrays.npz"); s = json.loads((od / "scaling.json").read_text()); sc = {k: np.array(s[k]) for k in ("floor", "low", "high", "mean", "sd")}; return P, z, sc, {v: np.array(s[f"weights {v}"]) for v in "AB"}


def wmid(v, w):
    return F.quantile(np.asarray(v, float), w, .5)


def feature_tables(od, P, z, sc, fw):
    """Spread, floor, repeats, and how each feature survives noise, also by average speed."""
    d = sub(od, "features"); q = P.used.to_numpy(); w = P.weight.to_numpy()[q]; w = w / w.sum(); R = P[list(F.NAMES)].to_numpy()[q]; S, Z = F.small(R), F.scaled(R, sc); g = F.speed_group(P.average_speed.to_numpy()[q]); fake = F.small(z["fake"]); rows = []
    for j, n in enumerate(F.NAMES):
        V = S[:, j]; raw = F.logged(R, sc["floor"])[:, j]; mid = np.median(fake[:, j]); at = V <= sc["floor"][j] if j != F.SPARC else np.abs(V - mid) <= np.median(np.abs(fake[:, j] - mid))
        rows.append({"feature": n + (" (1 - ratio)" if j == F.RATIO else ""), "unit": F.UNITS[j], **{f"{p:g}%": F.quantile(V, w, p / 100) for p in (5, 25, 50, 75, 95)}, "floor": sc["floor"][j] if j != F.SPARC else mid, "at or under floor, %": 100 * w[at].sum(), "capped, %": 100 * w[(raw < sc["low"][j]) | (raw > sc["high"][j])].sum(), "skew after": w @ Z[:, j] ** 3, "weight B": fw["B"][j]})
    pd.DataFrame(rows).to_csv(d / "features.csv", index=False); rk = F.correlation(F.ranks(S), w); pd.DataFrame(rk, F.NAMES, F.NAMES).to_csv(d / "rank_correlations.csv"); pd.DataFrame(F.correlation(Z, w), F.NAMES, F.NAMES).to_csv(d / "correlations_scaled.csv"); out = []
    for m in (*NOISE, "grid"):
        N = z["grid" if m == "grid" else f"noise{m:g}"][q]; SN, ZN = F.small(N), F.scaled(N, sc)
        for k, name in enumerate(("all", *F.SPEEDS)):
            i = np.ones(len(w), bool) if k == 0 else g == k - 1
            if m == "grid": i &= (P.data[q] == "games").to_numpy()
            if i.sum() < 50: continue
            v = w[i] / w[i].sum()
            for j, n in enumerate(F.NAMES):
                ok = np.isfinite(SN[i, j]); c = F.correlation(F.ranks(np.c_[S[i, j], SN[i, j]][ok]), v[ok])[0, 1]; e = np.abs(Z[i, j] - ZN[i, j])[ok]; out.append({"noise": m, "average speed": name, "feature": n, "pieces": int(i.sum()), "rank correlation": c, "typical change, SD": F.quantile(e, v[ok], .5), "change over 1 SD, %": 100 * v[ok][e > 1].sum() / v[ok].sum()})
    pd.DataFrame(out).to_csv(d / "noise.csv", index=False); U = P[q].reset_index(drop=True); late = (U.draft_year == 2025).fillna(False).to_numpy(bool); rows = []
    for (dr, po), i in U[U.data == "combine"].groupby(["drill", "position"]).groups.items():
        a, b = i[~late[i]], i[late[i]]
        if min(len(a), len(b)) >= 20: rows.append({"drill": dr, "position": po, "pieces 2023-24": len(a), "pieces 2025": len(b), **{n: np.median(Z[a, j]) - np.median(Z[b, j]) for j, n in enumerate(F.NAMES)}})
    pd.DataFrame(rows, columns=["drill", "position", "pieces 2023-24", "pieces 2025", *F.NAMES]).to_csv(d / "years.csv", index=False)


# ---------------------------------------------------------------- types
def _init(q):
    global D
    D = q


def w_make(a):
    """version, what: ('all',), ('seed',), ('half', r, first) or ('shift', s) -> types at each limit."""
    v, what = a; k = what[0]
    if k == "shift": Z, g, side = D[f"Z{what[1]}"], D[f"g{what[1]}"], D[f"side{what[1]}"]; seed = 0
    else:
        m = np.isin(D["player"], D["half"][what[1]]) == what[2] if k == "half" else np.ones(len(D["Z"]), bool); Z, g, side = D["Z"][m], D["g"][m], D["side"][m]; seed = {"all": 0, "seed": 100, "half": 1 + (what[1] if k == "half" else 0)}[k]
    return a, F.make(F.stretched(Z, D["fw"][v]), H.weights(g, side), seed)


def moved_rows(P, z, s):
    """Row of the original piece for every piece moved s frames later. All moves fit, so the moved piece number is the original one."""
    first = P.groupby(["data", "id"], sort=False).ngroup().to_numpy(); plays, start = np.unique(first, return_index=True); order = z["order"]; of = z[f"of{s}"]; n = np.bincount(of, minlength=len(order)); j = np.concatenate([np.arange(m) for m in n]) if len(of) else np.zeros(0, int); at = np.full(len(order), -1); at[order >= 0] = start[order[order >= 0]]; return at[of] + j


def make_types(od, P, z, sc, fw, say):
    q = P.used.to_numpy(); side = (P.data == "combine").to_numpy(int); g = P.position.to_numpy(str); pl = P.player.to_numpy(); G = {"Z": F.scaled(P[list(F.NAMES)].to_numpy()[q], sc), "g": g[q], "side": side[q], "player": pl[q], "fw": fw, "half": H.halves(pd.DataFrame({"g": g, "side": side, "nfl": pl}))}; plays = pd.read_parquet(od / "work/plays.parquet"); z = dict(z); z["order"] = np.where(plays.pieces > 0, np.cumsum(plays.pieces > 0) - 1, -1)
    rows = {s: moved_rows(P, z, s) for s in SHIFTS}
    for s in SHIFTS:
        i = rows[s]; ok = (z[f"slow{s}"] <= 1) & (g[i] != "LB"); assert np.array_equal(P.id.to_numpy()[i], plays.id.to_numpy()[z[f"of{s}"]]); G[f"Z{s}"], G[f"g{s}"], G[f"side{s}"] = F.scaled(z[f"shift{s}"][ok], sc), g[i][ok], side[i][ok]
    jobs = [(v, w) for w in (("all",), ("seed",), *(("shift", s) for s in SHIFTS), *(("half", r, h) for r in range(len(G["half"])) for h in (True, False))) for v in "AB"]
    with Pool(WORKERS, initializer=_init, initargs=(G,)) as pool:
        M = {}
        for a, o in pool.imap_unordered(w_make, jobs, chunksize=1): M[a] = o; say(f"{a}: " + ", ".join(f"{l:g}: {len(c)}" for l, c in o.items()))
    np.savez(od / "work/all_types.npz", **{f"{v}|{'-'.join(map(str, w))}|{l:g}": c for (v, w), o in M.items() for l, c in o.items()}); return M, G["half"], rows


def one_set(a):
    """Everything about one set: files, sizes, and its checks."""
    od, v, l = a; P, z, sc, fw = _S["P"], _S["z"], _S["sc"], _S["fw"]; M, half, rows = _S["M"], _S["half"], _S["rows"]; C = M[v, ("all",)][l]; f = fw[v]; X = lambda R: F.stretched(F.scaled(R, sc), f); t = tag(v, l); d = sub(od, "types", t); typed = ~P.is_still.to_numpy(); q = P.used.to_numpy(); w = P.weight.to_numpy()[q]; w = w / w.sum(); R0 = P[list(F.NAMES)].to_numpy()
    lab = np.full(len(P), -1); g1, g2 = np.full(len(P), np.nan), np.full(len(P), np.nan); two = np.full(len(P), -1); XX = X(R0[typed]); lab[typed], g1[typed], two[typed], g2[typed] = F.nearest(XX, C); D = F.between(C); np.savez(d / "averages.npz", scaled=C / np.sqrt(f), features=np.array(F.NAMES)); np.savez(d / "gaps.npz", gaps=D)
    pd.DataFrame({"data": P.data, "id": P.id, "piece": P.piece, "type": pd.array(np.where(typed, lab + 1, 0), dtype="Int32"), "gap": g1, "second_type": pd.array(two + 1, dtype="Int32"), "second_gap": g2, "fits": typed & (g1 <= l), "used": q}).assign(type=lambda e: e.type.mask(~typed), second_type=lambda e: e.second_type.mask(two < 0)).to_parquet(d / "piece_types.parquet", index=False)
    n = len(C); a_ = lab[q]; W_ = np.bincount(a_, w, n); far = np.bincount(a_, w * (g1[q] > l), n); U = P[q]; by = U.assign(t=a_).groupby("t"); E = D + np.where(np.eye(n, dtype=bool), np.inf, 0); T_ = pd.DataFrame({"type": np.arange(1, n + 1), "share_pct": 100 * W_, "pieces_used": np.bincount(a_, minlength=n), "pieces_afterward": np.bincount(lab[typed & ~q], minlength=n), "players": by.player.nunique().reindex(range(n)).fillna(0).astype(int), "positions": by.position.nunique().reindex(range(n)).fillna(0).astype(int), "outside_pct": 100 * far / np.where(W_ > 0, W_, 1)})
    T_["games_pct_of_type"] = 100 * np.bincount(a_, w * (U.data == "games").to_numpy(), n) / np.where(W_ > 0, W_, 1); T_["closest_type"] = E.argmin(1) + 1 if n > 1 else 0; T_["gap_to_closest"] = E.min(1); T_["tiny"] = T_.players < 10; mid = by[["average_speed", *F.NAMES]].median().reindex(range(n)).reset_index(drop=True); mid.columns = ["middle " + c for c in mid.columns]; pd.concat([T_, mid], axis=1).to_csv(d / "types.csv", index=False)
    # ---- checks
    pick = lambda k: M[v, k][l]; XQ, G = X(R0[q]), P.average_speed.to_numpy()[q]; grp = F.speed_group(G); o = {"set": t, "version": v, "limit": l, "types": n, "hold 90%": F.holding(W_), "tiny": int(T_.tiny.sum()), "in tiny, %": 100 * W_[T_.tiny].sum(), "largest, %": 100 * W_.max(), "within limit, %": 100 * w[g1[q] <= l].sum(), "over 5% outside": int((T_.outside_pct > 5).sum()), **{f"second within {c:g}x, %": 100 * w[g2[q] <= c * g1[q]].sum() for c in NEAR}, "typical gap to closest type": wmid(T_.gap_to_closest, W_ + 1e-12)}; fit, ag = [], []
    for name, m in (("LB", P.is_LB.to_numpy() & (P.slow_frames <= 1).to_numpy()), ("slow", P.is_slow.to_numpy())): o[f"within limit, {name}, %"] = 100 * np.mean(g1[m] <= l) if m.any() else np.nan
    pq = P.player.to_numpy()[q]; close_set = lambda B: float(W_ @ F.nearest(C, B)[1])
    for r in range(len(half)):
        k = {h: F.nearest(XQ, pick(("half", r, h))) for h in (True, False)}; inA = np.isin(pq, half[r])
        for h in (True, False): own = inA == h; fit.append((100 * w[~own & (k[h][1] <= l)].sum() / w[~own].sum(), 100 * w[own & (k[h][1] <= l)].sum() / w[own].sum(), len(pick(("half", r, h)))))
        ag.append(T.together(k[True][0], k[False][0]))
    o |= dict(zip(("other half within limit, %", "own half within limit, %", "types from a half"), np.mean(fit, 0))) | dict(zip(("halves ARI", "halves together, %", "halves together by chance, %"), np.mean(ag, 0)))
    for k, name in ((("seed",), "seed"), *((("shift", s), f"start +{s}") for s in SHIFTS)):
        B = pick(k); e = F.nearest(XQ, B); y = T.together(a_, e[0]); o |= {f"{name} types": len(B), f"{name} ARI": y[0], f"{name} together, %": y[1], f"{name} together by chance, %": y[2], f"{name} within limit, %": 100 * w[e[1] <= l].sum(), f"{name} average gap to its closest type": close_set(B)}
    keep = []
    def add(kind, amount, i, b):
        """i: rows among the used pieces; b: their new type."""
        for j, name in enumerate(("all", *F.SPEEDS)):
            m = np.ones(len(i), bool) if j == 0 else grp[i] == j - 1; keep.append({"set": t, "change": kind, "amount": amount, "average speed": name, "pieces": int(m.sum()), **F.kept(a_[i][m], b[m], w[i][m], D, l)})
    for m in NOISE: add("noise", m, np.arange(q.sum()), F.nearest(X(z[f"noise{m:g}"][q]), C)[0])
    i = np.flatnonzero((U.data == "games").to_numpy()); add("grid", 1, i, F.nearest(X(z["grid"][q][i]), C)[0]); pos = np.full(len(P), -1); pos[q] = np.arange(q.sum()); lost = []
    for s in SHIFTS:
        i = pos[rows[s]]; ok = (z[f"slow{s}"] <= 1) & (i >= 0); add("moved", s, i[ok], F.nearest(X(z[f"shift{s}"][ok]), C)[0]); lost.append({"moved": s, "used pieces": int(q.sum()), "run past the end": int(q.sum() - (i >= 0).sum()), "2 or more slow frames after": int(((i >= 0) & ~ok).sum()), "compared": int(ok.sum())})
    return o, keep, lost


def years(od, P, z, sc, fw, draws=20):
    """Do 2023-24 and 2025 reps get the same types in the same drill and position? Next to players with shuffled years, and to what the 1/30 yd grid does to game pieces."""
    q = P.used.to_numpy(); c = q & (P.data == "combine").to_numpy(); g = q & (P.data == "games").to_numpy(); U = P[c].reset_index(drop=True); late = (U.draft_year == 2025).to_numpy(bool); pl, k = np.unique(U.player, return_inverse=True); yr = np.zeros(len(pl), bool); yr[k] = late; assert (yr[k] == late).all(); cells = [i.to_numpy() for _, i in U.groupby(["drill", "position"]).groups.items()]; w = P.weight.to_numpy()[g]; w = w / w.sum(); rows = []
    for v, l in SETS:
        t = pd.read_parquet(od / "types" / tag(v, l) / "piece_types.parquet").type.to_numpy(float, na_value=0).astype(int); A = np.load(od / "types" / tag(v, l) / "averages.npz")["scaled"] * np.sqrt(fw[v]); n = len(A) + 1; x = t[c]
        def apart(m):
            a = b = 0.; s = 0
            for i in cells:
                e, o = i[~m[i]], i[m[i]]; j = min(len(e), len(o))
                if j >= 20: a = a + j * np.bincount(x[e], minlength=n) / len(e); b = b + j * np.bincount(x[o], minlength=n) / len(o); s += j
            return 50 * np.abs(a - b).sum() / s if s else np.nan
        rng = np.random.default_rng(0); fake = [apart(rng.permutation(yr)[k]) for _ in range(draws)]; G = F.nearest(F.stretched(F.scaled(z["grid"][g], sc), fw[v]), A)[0] + 1
        rows.append({"set": tag(v, l), "2023-24 against 2025, % of pieces": apart(late), "years shuffled": np.mean(fake), "years shuffled, highest": max(fake), "games against games on the grid": 50 * np.abs(np.bincount(t[g], w, n) - np.bincount(G, w, n)).sum()})
    pd.DataFrame(rows).to_csv(sub(od, "checks") / "years.csv", index=False)
    Zg, Zc = F.scaled(z["grid"][g], sc), F.scaled(P[list(F.NAMES)].to_numpy()[g], sc); Y = pd.read_csv(od / "features/years.csv"); pd.DataFrame({"feature": F.NAMES, "2023-24 minus 2025, same drill, SD": Y[list(F.NAMES)].mean().to_numpy(), "games on the grid minus games, SD": [F.quantile(a, w, .5) - F.quantile(b, w, .5) for a, b in zip(Zg.T, Zc.T)]}).to_csv(od / "features/grid_and_years.csv", index=False)


def _init2(q):
    global _S
    _S = q


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od, sample = where()
    if "features" in sys.argv:
        build(cfg, od, sample, say); feature_tables(od, *load(od)); say("feature tables")
    if "types" in sys.argv:
        P, z, sc, fw = load(od); z = dict(z); M, half, rows = make_types(od, P, z, sc, fw, say); z.pop("frames"); q = {"P": P, "z": z, "sc": sc, "fw": fw, "M": M, "half": half, "rows": rows}
        with Pool(6, initializer=_init2, initargs=(q,)) as pool: out = pool.map(one_set, [(od, v, l) for v, l in SETS], chunksize=1)
        ck = sub(od, "checks"); years(od, P, z, sc, fw); pd.DataFrame([o[0] for o in out]).to_csv(ck / "sets.csv", index=False); pd.DataFrame([x for o in out for x in o[1]]).to_csv(ck / "keeps_its_type.csv", index=False); pd.DataFrame(out[0][2]).to_csv(ck / "moved_left_out.csv", index=False); say("checks")


if __name__ == "__main__":
    main()
