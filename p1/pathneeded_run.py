"""Can the path layer be dropped? The run (CLAUDE_phase1_check.md section 5a, LOG.md 2026-12-24). Everything saved before is only read.

    .venv/bin/python -m p1.pathneeded_run sample FOLDER    a quarter of the players, few draws
    .venv/bin/python -m p1.pathneeded_run                  -> out/reports/phase1_check/path_needed/"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from . import check1_setup as K, cutnoise, fixed4 as F, fixed4an as A, fixed4an_run as N, fixed4dir as D, fixed4seq as Q, fixed4seq_run as S, pathneeded as W, speedshared as H
from .common import load_config, out_dir
from .together_run import allowed, tracking

COPIES, POS = ("clean", "05", "1"), S.POS
SEED, PER, PICKS, DRAWS = 20261230, 10, 3, 300
HOWS = {"strict": Q.STRICT, "slip": Q.SLIP}
NAME = {"": "without direction", "d": "with direction"}


def where():
    if "sample" in sys.argv: d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "phase1_check", "path_needed"), False


def w_play(a):
    """Clean and noisy: frames, settled types at every frame, and the direction that counts as 0. Games end at the throw."""
    t, xy = a; k = t["k"]; q = k <= t["throw"] if t["data"] == "games" else np.ones(len(k), bool); O = {}
    for c, (x, y) in zip(COPIES, ((t["x"], t["y"]), *xy)): f, c_, _ = S.codes(t, k[q], x[q], y[q]); O[c] = f, c_, D.own_way(t["left"], t["defense"]) if t["data"] == "games" else D.first_way(k, x, y)
    return O


def choose(sample):
    """Routes and drills: the plays of fixed4_direction and fixed4_sequences. Position: three random picks. -> one row per play, {test: rows}."""
    old = load_config()["paths"]["out"] / "reports/layers"; L = pd.read_parquet(old / "fixed4_sequences/work/plays.parquet"); L["id"] = L.id.astype(int); P = K.load("plays"); P = P if isinstance(P, pd.DataFrame) else P[0]; G = P[(P.data == "games") & ~P.is_LB & P.throw_frame.notna()].copy(); G["use"] = np.minimum(G.throw_frame, G.frames - 1).astype(int); G = G[G.use >= S.LEAST].reset_index(drop=True); rng = np.random.default_rng(SEED); picks = []
    for _ in range(PICKS): o = rng.permutation(len(G)); picks.append(np.sort(G.iloc[o].groupby("player").head(PER).id.to_numpy()))
    year = P.set_index(["data", "id"]).draft_year; Z = pd.concat([L[["data", "id", "player", "position", "use", "label"]], G[G.id.isin(np.concatenate(picks))].assign(label="")[["data", "id", "player", "position", "use", "label"]]]).drop_duplicates(["data", "id"]).reset_index(drop=True); Z["year"] = [year.get((d, i), 0) for d, i in zip(Z.data, Z.id)]
    if sample: p = np.sort(Z.player.unique()); Z = Z[Z.player.isin(np.random.default_rng(1).choice(p, len(p) // 4, replace=False))].reset_index(drop=True)
    row = {k: i for i, k in enumerate(zip(Z.data, Z.id))}; T = {"routes": np.array([row[k] for k in zip(L.data, L.id) if k[0] == "games" and k in row])}
    for i, q in enumerate(picks): T["position" if not i else f"position, pick {i + 1}"] = np.array([row["games", k] for k in q if ("games", k) in row])
    for p in POS: T[p] = np.array([row[k] for k, g in zip(zip(L.data, L.id), L.group) if g == p and k in row], int)
    return Z, T


def build(Z, out, ref, b18, nm):
    """{(copy, start): pieces with every code and number}, gap tables, and facts about the scaling."""
    U = {}; side = (Z.data == "combine").to_numpy(int); pos = Z.position.to_numpy(str)
    for c in COPIES:
        f, code = np.concatenate([o[c][0] for o in out]), np.concatenate([o[c][1] for o in out]); n = np.array([len(o[c][0]) for o in out]); off = np.r_[0, np.cumsum(n)][:-1]; zero = np.array([o[c][2] for o in out]); assert (n == Z.use + 1).all()
        for s in S.STARTS if c == "clean" else (0,):
            p = S.pieces(Z, f, code, off, ref, s); at = np.repeat(np.arange(len(Z)), p["n"]); j = np.arange(p["n"].sum()) - p["off"][at]; i = off[at] + s + F.M * j; a = D.angle(f[i[:, None] + np.arange(F.M + 1)], zero[at]); p["dir"] = D.group(np.where(p["type"] == 0, np.nan, a)).astype(np.int64); p["at"] = at; p["speed18"] = np.digitize(p["avg"], b18)
            for l, m in W.SPANS.items(): p["raw", l] = W.lookback(f, off, at, s + F.M * (j + 1), m)
            U[c, s] = p
    c0 = U["clean", 0]; w0 = H.weights(pos[c0["at"]], side[c0["at"]]); T, facts, scale = {}, [], {}
    for l, m in W.SPANS.items():
        far, r, t, early = c0["raw", l]; q = far >= W.SHORT; v = np.random.default_rng(SEED).choice(far[q & ~early] / m * F.FS, 2000); fl = W.floors(v, nm, m); sc = scale[l] = W.fit(r[q], t[q], w0[q], fl); X = W.scaled(r[q], t[q], sc); g = W.random_gap(X, w0[q]); T["B", l] = np.array([[0, g], [g, 0]]); facts.append({"look-back": l, "floor, 1 - ratio": fl[0], "floor, turn": fl[1], "random gap": g, **{f"early, {n}, %": 100 * early[side[c0["at"]] == k].mean() for k, n in ((0, "games"), (1, "combine"))}, **{f"none, {n}, %": 100 * (~q)[side[c0["at"]] == k].mean() for k, n in ((0, "games"), (1, "combine"))}})
        if l == W.MAIN: b, G, sh = W.groups(X, w0[q]); T["BG"] = Q.with_still(G, sh)[0]
    for p in U.values():
        for l in W.SPANS: far, r, t, _ = p["raw", l]; p["has", l] = (far >= W.SHORT).astype(np.int64); p["X", l] = W.scaled(r, t, scale[l])
        p["group"] = np.where(p["has", W.MAIN] == 1, W.in_group(p["X", W.MAIN], b), 0).astype(np.int64)
    return U, T, facts


def parts(p, I, T, ok, how, first, more, tdir):
    """The distance matrix of every part."""
    no = np.zeros((1, 0)); a = (p["off"][I], p["n"][I]); g = lambda c, G, X=no: Q.gaps(*a, c, X, *a, c, X, G, ok, how, 0, first); O = {k: g(p[c], T[c]) for k, c in (("L", "type"), ("S", "speed"), ("A", "angle"), ("P", "path"))}; O["d"] = g(p["dir"], tdir)
    for k, l in (("B", "2 s"), *((("B1", "1 s"), ("B15", "1.5 s")) if more else ())): O[k] = g(p["has", l], T["B", l], p["X", l])
    if more: O["BG"] = g(p["group"], T["BG"])
    return O


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od, sample = where(); rep = cfg["paths"]["out"] / "reports/layers"; ref = N.references(rep / "fixed4", rep / "fixed4_v3"); Z, tests = choose(sample); nm = cutnoise.noise_model(cfg); draws = 40 if sample else DRAWS; numba.set_num_threads(10)
    u, r = allowed(cfg); tr = {(t["data"], t["id"]): t for t in tracking(cfg, u[u.unit_id.isin(Z.id[Z.data == "games"])], r[r.rep_id.isin(Z.id[Z.data == "combine"])])}; tr = [tr[k] for k in zip(Z.data, Z.id)]; Y = K.load("noisy"); Y = Y if isinstance(Y, pd.DataFrame) else Y[0]; Y = {k: v for k, v in Y.merge(Z[["data", "id"]], on=["data", "id"]).groupby(["data", "id"], sort=False)}; J = []
    for t in tr: y = Y[t["data"], t["id"]]; assert np.array_equal(y.k, t["k"]) and np.array_equal(y.x, t["x"]); J.append((t, [(y[f"x_{l}"].to_numpy(), y[f"y_{l}"].to_numpy()) for l in COPIES[1:]]))
    say(f"{len(J):,} plays read")
    with Pool(9) as pool: out = pool.map(w_play, J, chunksize=40)
    say("cut, clean and noisy"); T = dict(np.load(rep / "fixed4_sequences/work/gap_tables.npz")); b18 = pd.read_csv(rep / "fixed4_sequences/tables/speed_groups.csv")["from"].to_numpy()[1:]; U, TB, facts = build(Z, out, ref, b18, nm); T |= TB; pd.DataFrame(facts).to_csv(od / "lookback_facts.csv", index=False); say("pieces and look-back")
    player, position, use_, year = Z.player.to_numpy(), Z.position.to_numpy(str), Z.use.to_numpy(), Z.year.to_numpy(); memo, rows, sizes, mats = {}, [], [], {}; old = pd.read_parquet(rep / "fixed4_sequences/work/plays.parquet")
    def counts(test, pl, pos):
        """Players x draws: routes and drills as before, position inside each position."""
        g = "position" if test.startswith("position") else test
        if g not in memo:
            a = np.unique(old.player[old.group == "games"]) if g == "routes" else np.unique(old.player[old.group == g]) if g in POS else np.unique(player[np.concatenate([v for k, v in tests.items() if k.startswith("position")])]); q = pd.Series(position, player)[lambda s: ~s.index.duplicated()].reindex(a).fillna("").to_numpy(str) if g == "position" else np.zeros(len(a), int); memo[g] = a, A.redraws(q, draws, seed=S.SEED).T
        a, M = memo[g]; return M[np.searchsorted(a, pl)].astype(float)
    def run(test, check, copy="clean", s=0, hows=("strict", "slip"), more=False, by=False, first=0, year_=None, shuffle=False, keep=False):
        p = U[copy, s]; I = tests[test]; I = I[p["n"][I] > first]
        if year_: I = I[(year[I] >= 2025) == (year_ == "2025")]
        lab_ = position[I] if test.startswith("position") else Z.label.to_numpy(str)[I]; lab_ = np.random.default_rng(S.SEED).permutation(lab_) if shuffle else lab_; names, lab = np.unique(lab_, return_inverse=True); pn, pl = np.unique(player[I], return_inverse=True); ok = Q.similar(use_[I]) & (pl[:, None] != pl[None]); use = Q.scored(ok, lab, pl); info = {"check": check, "test": test}
        if use.sum() < 20: return
        cnt = counts(test, pn, None); pos = position[I]; d0 = U["clean", 0]["dir"][np.isin(U["clean", 0]["at"], tests[test] if test not in POS else np.concatenate([tests[q] for q in POS]))]; sh = np.bincount(d0, minlength=6)[1:]; tdir = Q.with_still(D.gap_table(), sh / sh.sum())[0]; sizes.append({**info, "plays": int(use.sum()), "players": len(np.unique(pl[use])), "labels": len(np.unique(lab[use]))}); mean = (lambda R, u: W.positions_equal(R[u], pl[u], pos[u], cnt)) if test.startswith("position") else (lambda R, u: Q.per_player(R[u], pl[u], cnt))
        for h in hows:
            O = parts(p, I, T, ok, HOWS[h], first, more, tdir)
            for name in (*(W.ROWS if more else W.CORE), W.DIRECTION):
                for w in ("", "d") if name != W.DIRECTION else ("",):
                    m = O["d"] if name == W.DIRECTION else W.mix(O, name); m = Q.together(m, O["d"]) if w else m; R = Q.checks(m, lab, ok, use, pl, cnt); key = {**info, "row": name, "direction": NAME[w], "how": h}
                    for j, z in enumerate(("closer", "ten")): rows.append({**key, "label": "all", "what": z, "draws": mean(R[j], use)})
                    if name == "1" and not w: rows.append({**key, "row": "chance", "label": "all", "what": "ten", "draws": mean(R[2], use)})
                    if by and h == "strict" and name in W.CORE:
                        for k, l in enumerate(names):
                            q = use & (lab == k)
                            if q.any(): rows.append({**key, "label": l, "what": "closer", "plays": int(q.sum()), "players": len(np.unique(pl[q])), "draws": Q.per_player(R[0][q], pl[q], cnt)})
        if keep: mats[test] = (I, lab_, use)
    main_tests = ("routes", "position", *POS)
    for t in main_tests: run(t, "start 0", more=True, by=True, keep=True)
    say("start 0")
    if sample: print(pd.DataFrame(sizes).to_string())
    for s in S.STARTS[1:]:
        for t in main_tests: run(t, f"start {s}", s=s)
        say(f"start {s}")
    for t in main_tests:
        for c, n in (("05", "noise 0.5x"), ("1", "noise 1x")): run(t, n, copy=c, hows=("strict",), more=True)
        run(t, "windows with a full 2 s", hows=("strict",), first=4); run(t, "labels shuffled", hows=("strict",), shuffle=True)
    say("noise, full windows, shuffled labels")
    for t in ("position, pick 2", "position, pick 3"): run(t, "start 0", hows=("strict",))
    for y in ("2023-24", "2025"):
        for t in POS:
            for c, n in (("clean", "clean"), ("05", "noise 0.5x"), ("1", "noise 1x")): run(t, f"{n}, {y}", copy=c, hows=("strict",), year_=y)
    say("other picks, years"); R, O = finish(rows); R.to_csv(od / "results.csv", index=False); O.to_csv(od / "differences.csv", index=False); pd.DataFrame(sizes).to_csv(od / "sizes.csv", index=False); moved(Z, U, T, od)
    J = W.judge({(z.test, z.direction == "with direction", f"{z.a} - {z.b}"): (z.diff_, z.low, z.high) for z in O.rename(columns={"diff": "diff_"})[(O.check == "start 0") & (O.how == "strict") & (O.what == "closer") & (O.label == "all")].itertuples()}); pd.DataFrame(J, columns=["question", "passes", "why"]).to_csv(od / "line.csv", index=False)
    c0 = U["clean", 0]; np.savez_compressed(od / "work.npz", **{k: c0[k] for k in ("off", "n", "type", "speed", "angle", "path", "dir", "at")}, has=c0["has", "2 s"], X=c0["X", "2 s"], ratio=c0["raw", "2 s"][1], turn=c0["raw", "2 s"][2], far=c0["raw", "2 s"][0], **{f"rows|{t}": v[0] for t, v in mats.items()}, **{f"use|{t}": v[2] for t, v in mats.items()}, gapB=T["B", "2 s"]); Z.to_parquet(od / "plays.parquet", index=False); say("saved"); again(R, rep, sample)
    q = R[(R.check == "start 0") & (R.label == "all") & (R.how == "strict") & (R.what == "closer") & R.test.isin(["routes", "drills", "position"])]; print(q.pivot_table(index="row", columns=["test", "direction"], values="value", sort=False).round(1).to_string()); print(pd.DataFrame(J).to_string())


def finish(rows):
    """Adds 'drills' = the six positions averaged, draw by draw. Values and differences with ranges."""
    B = {}
    for r in rows:
        if r["test"] in POS and r["label"] == "all": B.setdefault((r["check"], r["row"], r["direction"], r["how"], r["what"]), []).append(r)
    rows = rows + [{**v[0], "test": "drills", "draws": np.mean([r["draws"] for r in v], 0), "positions": len(v)} for v in B.values()]; X = {(r["check"], r["test"], r["label"], r["what"], r["how"], r["direction"], r["row"]): 100 * r["draws"] for r in rows}; e = lambda v: {"low": np.nanquantile(v[1:], .025), "high": np.nanquantile(v[1:], .975)}
    R = pd.DataFrame([{**{k: z for k, z in r.items() if k != "draws"}, "value": 100 * r["draws"][0], **e(100 * r["draws"])} for r in rows]); O = []
    for k in dict.fromkeys(q[:6] for q in X):
        for a, b in W.DIFFS:
            if (*k, a) in X and (*k, b) in X: v = X[(*k, a)] - X[(*k, b)]; O.append({**dict(zip(("check", "test", "label", "what", "how", "direction"), k)), "a": a, "b": b, "diff": v[0], **e(v)})
    return R, pd.DataFrame(O)


def moved(Z, U, T, od):
    """How far every part of a window moves under noise, next to the gap between two random windows."""
    a = U["clean", 0]; at = a["at"]; j = np.arange(len(at)) - a["off"][at]; g = np.where(Z.data == "games", "games", np.where(Z.year >= 2025, "combine 2025", "combine 2023-24"))[at]; O = []; far0, r0, t0, early = a["raw", "2 s"]; rng = np.random.default_rng(SEED)
    for c, n in (("05", "0.5x"), ("1", "1x")):
        b = U[c, 0]; assert np.array_equal(a["n"], b["n"]); far1, r1, t1, _ = b["raw", "2 s"]
        def gap(k, p, q, i, j):
            if k == "look-back": x, y = p["has", "2 s"][i], q["has", "2 s"][j]; return np.where((x == 1) & (y == 1), np.hypot(*(p["X", "2 s"][i] - q["X", "2 s"][j]).T), T["B", "2 s"][x, y])
            return T[k][p[k][i], q[k][j]]
        for s in np.unique(g):
            for e, m in (("all", np.ones(len(g), bool)), ("early", early), ("full 2 s", ~early)):
                i = np.flatnonzero((g == s) & m); x, y = rng.choice(i, (2, 100_000)); h = (a["has", "2 s"][i] == 1) & (b["has", "2 s"][i] == 1); O.append({"noise": n, "data": s, "windows": e, "number": len(i), "ratio moves, 90% under": np.quantile(np.abs(r1 - r0)[i][h], .9), "turn moves, degrees, middle": np.median(np.abs(t1 - t0)[i][h]), "turn moves, degrees, 90% under": np.quantile(np.abs(t1 - t0)[i][h], .9), "look-back appears or goes, %": 100 * (a["has", "2 s"][i] != b["has", "2 s"][i]).mean(), **{f"{k}: moves, % of a random gap": 100 * gap(k, a, b, i, i).mean() / gap(k, a, a, x, y).mean() for k in ("look-back", "path", "angle", "speed", "type")}})
    pd.DataFrame(O).to_csv(od / "noise_moves.csv", index=False)


def again(R, rep, sample):
    """Rows known before must come out again: routes from fixed4_direction, drills from fixed4_sequences."""
    a = pd.read_csv(rep / "fixed4_direction/tables/results.csv"); a = a[(a.check == "start 0") & (a.label == "all")]; b = pd.read_csv(rep / "fixed4_sequences/tables/results.csv"); b = b[(b.check == "start 0") & (b.label == "all")]; q = R[(R.check == "start 0") & (R.label == "all")]; O = []
    for t, z, g in (("routes", a, None), ("drills", b, "combine")):
        for row, d, n in (("layer 4", 0, "layer 4 types"), ("2", 0, "layer 4 + path, speed and angle types"), ("layer 4", 1, "layer 4 types + direction"), ("2", 1, "layer 4 + path, speed and angle types + direction"), ("direction", 0, "direction alone")):
            for h, hn in (("strict", "strictly in time"), ("slip", "slip of one place")):
                for w in ("closer", "ten"):
                    o = z[(z.description == n) & (z.how == hn) & (z.what == w)]; o = o[o.group == g] if g else o; m = q[(q.test == t) & (q.row == row) & (q.direction == NAME["d" if d else ""]) & (q.how == h) & (q.what == w)]
                    if len(o) and len(m): O.append({"test": t, "row": n, "how": h, "what": w, "now": m.value.iloc[0], "before": o.value.iloc[0], "low now": m.low.iloc[0], "low before": o.low.iloc[0]})
    O = pd.DataFrame(O); O["difference"] = (O.now - O.before).abs(); od = where()[0]; O.to_csv(od / "same_as_before.csv", index=False); print("known rows:", len(O), "numbers, largest difference", O.difference.max(), O["low now"].sub(O["low before"]).abs().max()); assert sample or O.difference.max() < .01


if __name__ == "__main__":
    main()
