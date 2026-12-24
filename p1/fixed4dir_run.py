"""Layer 4 with direction, part 1: the WR route test of analysis 2 again, every play ended at the throw (LOG.md, 2026-12-23). Everything saved before is only read.

    .venv/bin/python -m p1.fixed4dir_run                 -> out/reports/layers/fixed4_direction/
    .venv/bin/python -m p1.fixed4dir_run sample OUT      a third of the players, few draws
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

from . import fixed4 as F, fixed4an as A, fixed4an_run as N, fixed4dir as D, fixed4seq as Q, fixed4seq_run as S
from .common import load_config, out_dir
from .together_run import allowed, tracking

STR, SL, NO, STARTS = S.STR, S.SL, S.NO, S.STARTS
L4, S18, SIX, ALL3, ALL4 = S.L4, S.S18, S.SIX, S.ALL3, S.ALL4
DIR, EXACT, ONE = "direction alone", "direction alone, exact angle", "one part"
BASE = (L4, S18, SIX, ALL3, ALL4)
plus = lambda d: f"{d} + direction"
exact = lambda d: f"{d} + exact angle"
single = lambda d: f"{d} + direction as one equal part"
ORDER = (*[x for d in BASE for x in (d, plus(d), exact(d))], single(ALL3), single(ALL4), DIR, EXACT)
DIFFS = [*[(plus(d), d) for d in BASE], *[(exact(d), plus(d)) for d in BASE], (plus(L4), DIR), *[(plus(L4), plus(d)) for d in BASE[1:]], (plus(ALL4), plus(ALL3)), (plus(ALL4), DIR), (plus(ALL3), DIR), (plus(S18), DIR), (plus(SIX), DIR), (EXACT, DIR), (L4, DIR), (plus(L4), ALL3), (single(ALL3), plus(ALL3)), (single(ALL4), plus(ALL4))]
MIXED = (L4, plus(L4), DIR, plus(ALL4))


def where():
    if "sample" in sys.argv:
        d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "layers", "fixed4_direction"), False


def w_play(t):
    q = t["k"] <= t["throw"]; return S.codes(t, t["k"][q], t["x"][q], t["y"][q])


def with_direction(L, frames, codes, off, ref, s, zero):
    """Analysis 2's pieces, plus the direction group and the exact angle."""
    p = S.pieces(L, frames, codes, off, ref, s); at = np.repeat(np.arange(len(L)), p["n"]); i = off[at] + s + F.M * (np.arange(p["n"].sum()) - p["off"][at]); a = D.angle(frames[i[:, None] + np.arange(F.M + 1)], zero[at]); still = p["type"] == 0; p["angle_"] = np.where(still, np.nan, a); p["none"] = int((~np.isfinite(a) & ~still).sum())
    p["dir"] = D.group(p["angle_"]).astype(np.int64); p["A"] = np.nan_to_num(p["angle_"])[:, None]; return p


def distances(p, T, ok):
    """Every description -> {(name, how): matrix}."""
    no = np.zeros((1, 0)); O = {}
    def d(k, how, X=None): x = no if X is None else p[X]; return Q.gaps(p["off"], p["n"], p[k], x, p["off"], p["n"], p[k], x, T[k], ok, how)
    for h, how in ((STR, Q.STRICT), (SL, Q.SLIP)):
        one = {L4: d("type", how), S18: d("speed18", how), SIX: d("type", how, "X")}; three = [d(k, how) for k in ("path", "speed", "angle")]; one[ALL3] = Q.together(*three); one[ALL4] = Q.together(one[L4], *three); g, a = d("dir", how), d("dir", how, "A")
        for k, v in one.items(): O[k, h] = v; O[plus(k), h] = Q.together(v, g); O[exact(k), h] = Q.together(v, a)
        O[single(ALL3), h] = Q.together(*three, g); O[single(ALL4), h] = Q.together(one[L4], *three, g); O[DIR, h] = g; O[EXACT, h] = a
    return O


def test(p, T, lab, names, pl, ok, use, cnt, check, by, keep=None):
    """-> rows with draws, by route if asked, and the same for every pair of routes at start 0."""
    M = distances(p, T, ok); rows, mix = [], []
    for (d, how), m in M.items():
        R = Q.checks(m, lab, ok, use, pl, cnt)
        for l, u in [("all", use), *([(n, use & (lab == k)) for k, n in enumerate(names)] if by else [])]:
            i = {"check": check, "label": l, "plays": int(u.sum()), "players": len(np.unique(pl[u]))}; rows += [{**i, "description": d, "how": how, "what": w, "draws": Q.per_player(R[j][u], pl[u], cnt)} for j, w in enumerate(("closer", "ten"))]
            if d == L4 and how == STR: rows.append({**i, "description": "chance", "how": NO, "what": "ten", "draws": Q.per_player(R[2][u], pl[u], cnt)})
        if keep is not None and how == STR and d in (L4, plus(L4)): keep[d] = m
    if check == "start 0":
        one = cnt[:, :101]
        for d in MIXED:
            for k2, l2 in enumerate(names):
                q = ok & (lab[:, None] != k2) & ((lab[:, None] == lab) | (lab == k2)); R = Q.checks(M[d, STR], lab, q, use & (lab != k2), pl, one)[0]
                for k, l in enumerate(names):
                    if k == k2: continue
                    u = use & (lab == k); v = 100 * Q.per_player(R[u], pl[u], one); mix.append({"description": d, "label": l, "other": l2, "same is closer": v[0], "low": np.nanquantile(v[1:], .025), "high": np.nanquantile(v[1:], .975)})
    return rows, mix


def finish(rows):
    X = {(r["check"], r["label"], r["what"], r["description"], r["how"]): 100 * r["draws"] for r in rows}; r_ = lambda v: {"low": np.nanquantile(v[1:], .025), "high": np.nanquantile(v[1:], .975)}
    T = pd.DataFrame([{**{k: z for k, z in r.items() if k != "draws"}, "value": 100 * r["draws"][0], **r_(100 * r["draws"])} for r in rows]); O = [{"check": c, "label": l, "what": w, "how": h, "a": a, "b": b, "diff": (X[c, l, w, a, h] - X[c, l, w, b, h])[0], **r_(X[c, l, w, a, h] - X[c, l, w, b, h])} for c, l, w in dict.fromkeys(k[:3] for k in X) for h in (STR, SL) for a, b in DIFFS]
    O = pd.DataFrame(O); O["same way"] = np.where(O.low > 0, 1, np.where(O.high < 0, -1, 0)); st = O[O.check.str.startswith("start")]; g = st.groupby(["label", "what", "how", "a", "b"])["same way"]; c = (g.nunique().eq(1) & g.first().ne(0) & g.size().eq(len(STARTS))).rename("clear"); return T, O.merge(c.reset_index(), on=["label", "what", "how", "a", "b"], how="left")


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od, sample = where(); tb, wk = od / "tables", od / "work"; tb.mkdir(exist_ok=True); wk.mkdir(exist_ok=True); cores = max(os.cpu_count() - 4, 2); rep = cfg["paths"]["out"] / "reports/layers"; old = rep / "fixed4_sequences"; ref = N.references(rep / "fixed4", rep / "fixed4_v3")
    L = pd.read_parquet(old / "work/plays.parquet"); L = L[L.group == "games"].reset_index(drop=True); players = np.unique(L.player)                   # the redraws are analysis 2's
    if sample: L = L[L.player.isin(np.random.default_rng(1).choice(players, len(players) // 3, replace=False))].reset_index(drop=True)
    u, r = allowed(cfg); tr = {t["id"]: t for t in tracking(cfg, u[u.unit_id.isin(L.id)], r.iloc[:0])}; tr = [tr[i] for i in L.id]; assert len(tr) == len(L)
    with Pool(cores) as pool: out = pool.map(w_play, tr, chunksize=40)
    n = np.array([len(o[0]) for o in out]); off = np.r_[0, np.cumsum(n)][:-1]; f, c = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]); assert (n == L.use + 1).all(); zero = np.array([D.own_way(t["left"], t["defense"]) for t in tr]); say(f"{len(L):,} plays ended at the throw")
    T = dict(np.load(old / "work/gap_tables.npz")); b = pd.read_csv(old / "tables/speed_groups.csv")["from"].to_numpy()[1:]; sets = {}
    for s in STARTS: sets[s] = with_direction(L, f, c, off, ref, s, zero); sets[s]["speed18"] = np.digitize(sets[s]["avg"], b)
    p0 = sets[0]; share = np.bincount(p0["dir"], minlength=6)[1:]; T["dir"], still = Q.with_still(D.gap_table(), share / share.sum()); pd.DataFrame({"group": range(1, 6), "degrees": D.NAMES, "pieces": share, "% of moving pieces": 100 * share / share.sum()}).to_csv(tb / "direction_groups.csv", index=False); pd.DataFrame([{"gap of still to any direction, degrees": still, "pieces that end where they started, all starts": sum(p["none"] for p in sets.values()), "pieces at start 0": len(p0["dir"]), "still, %": 100 * (p0["type"] == 0).mean()}]).to_csv(tb / "facts.csv", index=False)
    pl_names, pl = np.unique(L.player, return_inverse=True); names, lab = np.unique(L.label, return_inverse=True); use_ = L.use.to_numpy(); ok = Q.similar(use_) & (pl[:, None] != pl[None]); use = Q.scored(ok, lab, pl); cnt = A.redraws(np.zeros(len(players), int), 40 if sample else 300, seed=S.SEED).T[np.searchsorted(players, pl_names)].astype(float); numba.set_num_threads(cores); say(f"{use.sum():,} plays scored, {len(np.unique(pl[use]))} players")
    rows, mix, keep = [], [], {}
    for s in STARTS: a, m = test(sets[s], T, lab, names, pl, ok, use, cnt, f"start {s}", True, keep if s == 0 else None); rows += a; mix += m; say(f"start {s}")
    shuf = np.random.default_rng(S.SEED).permutation(lab); rows += test(p0, T, shuf, names, pl, ok, Q.scored(ok, shuf, pl), cnt, "labels shuffled", False)[0]; say("shuffled labels")
    R, O = finish(rows); R.to_csv(tb / "results.csv", index=False); O.to_csv(tb / "differences.csv", index=False); pd.DataFrame(mix).to_csv(tb / "route_against_route.csv", index=False)
    np.savez_compressed(wk / "pieces.npz", **{f"{s}|{k}": v for s, q in sets.items() for k, v in q.items()}, use=use, lab=lab, names=names); np.savez_compressed(wk / "gaps.npz", **{"without": keep[L4], "with": keep[plus(L4)], "ok": ok}); L.to_parquet(wk / "plays.parquet", index=False)
    if not sample:                                                              # analysis 2 on plays ended at the throw must come out again
        z = pd.read_csv(old / "tables/results.csv"); z = z[(z.check == "ended at the throw") & (z.group == "games") & (z.label == "all")]; m = R[(R.check == "start 0") & (R.label == "all")].merge(z, on=["description", "how", "what"], suffixes=("", "_old")); m["difference"] = (m.value - m.value_old).abs(); m[["description", "how", "what", "value", "value_old", "low", "low_old", "difference"]].to_csv(tb / "same_as_analysis_2.csv", index=False); print("against analysis 2:", len(m), "numbers, largest difference", m.difference.max()); assert len(m) >= 20 and m.difference.max() < 1e-4
    q = R[(R.check == "start 0") & (R.label == "all")]; print(q.pivot_table(index="description", columns=["what", "how"], values="value").reindex([*ORDER, "chance"]).round(1).to_string()); print(R[(R.check == "labels shuffled") & (R.what == "closer")].value.describe().round(2).to_string()); say("saved")


if __name__ == "__main__":
    main()
