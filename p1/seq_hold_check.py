"""Trial sequences, the setup and M1 worked out again with separate code, and next to analysis 6 (LOG.md, 2027-01-01).

    .venv/bin/python -m p1.seq_hold_check     -> out/reports/seq/1_hold/checks.csv

Plain python, one play at a time, from the saved v3.0 files."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

from itertools import groupby
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import check1_setup as S1, seq_hold as H, seq_setup as Q, v3final as V
from .common import load_config, out_dir
from .splits import load_splits


def plain(t):
    O, i = [], 0
    for z, g in groupby(t): m = len(list(g)); O.append((z, i, m)); i += m
    return O


def average(U, num, den):
    """Players the same inside positions, positions the same, games and combine half each, with pandas."""
    D = U.assign(a=num, b=den); pos = U.sort_values("data", ascending=False).drop_duplicates("player").set_index("player").position; v = []
    for _, q in D.groupby("data"): p = q.groupby("player")[["a", "b"]].sum(); p = p[p.b > 0]; v.append((p.a / p.b).groupby(pos.reindex(p.index)).mean().mean())
    return 100 * np.mean(v)


def types_of(*readings):
    """Set -> play -> its types, from the saved v3.0 files."""
    need = {s for r in readings for s in (("speed fixed", "angle fixed") if r == "pairs fixed" else (r,))}; D = {s: pd.read_parquet(V.folder(s.replace(" ", "_")) / "windows.parquet", columns=["data", "play", "type"]) for s in need}; return {s: {k: g.to_numpy().tolist() for k, g in d.groupby(["data", "play"], sort=False).type} for s, d in D.items()}


def list_of(G, r, k): return [(a, b) if a else 0 for a, b in zip(G["speed fixed"][k], G["angle fixed"][k])] if r == "pairs fixed" else G[r][k]


def w_averages(r):
    """One reading on all plays, in plain python. -> differences from the saved numbers, and for the other players."""
    od, _ = Q.where("1_hold"); nb = pd.read_csv(od / "numbers.csv"); nb = nb[(nb.side == "both") & (nb.reading == r)]; W, U = Q.load(); G = types_of(r); keys = list(zip(U.data, U.play)); far, lk = [], []
    def val(_, w, **q): z = nb[nb.what == w]; return z[np.logical_and.reduce([z[k] == v for k, v in q.items()] or [np.ones(len(z), bool)])].value.iloc[0]
    step = 1 if r.endswith("sliding") else 4; L = [list_of(G, r, k) for k in keys]; P = [plain(t) for t in L]; nw = [len(t) for t in L]; far.append((abs(average(U, [sum(m for *_, m in q if 10 <= m * step <= 14) for q in P], nw) - val(r, "time in this length, %", group="10 to 14")), r, "length")); d = 12 // step
    far.append((abs(average(U, [sum(x == y for x, y in zip(t, t[d:])) for t in L], [max(len(t) - d, 0) for t in L]) - val(r, "12 frames apart the same, %")), r, "12 apart"))
    h = 8 // step; c = [max(len(t) - h, 0) for t in L]; few = Q.X.partners(U.rename(columns={"play": "id"}), np.random.default_rng(H.K.PICK_SEED)); size = np.array(nw); ok = [np.array([(size[few[0][i, :few[1][i]]] > w + h).sum() >= 5 for w in range(c[i])], bool) if c[i] else np.zeros(0, bool) for i in range(len(L))]
    far.append((abs(average(U, [sum(all(y == t[w] for y in t[w:w + h + 1]) for w in np.flatnonzero(o)) for t, o in zip(L, ok)], [o.sum() for o in ok]) - val(r, "still in it, %", **{"frames more": 8})), r, "still in it"))
    # the other plays: all of them instead of 100, for a third of the plays
    D1 = U.rename(columns={"play": "id"}); ask = np.arange(0, len(U), 3); who, _, _ = S1.others(D1, 0., rows=ask); code = {z: n for n, z in enumerate({z for t in L for z in t})}; E = [np.array([code[z] for z in t]) for t in L]; num, den = np.zeros(len(U)), np.zeros(len(U))
    for i, w in zip(ask, who):
        if c[i] and len(w) >= 5:
            M = np.full((len(w), nw[i]), -1)
            for x, j in enumerate(w): z = E[j][:nw[i]]; M[x, :len(z)] = z
            have = (M[:, h:] >= 0).sum(0); hit = np.ones((len(w), c[i]), bool)
            for u in range(h + 1): hit &= M[:, u:u + c[i]] == E[i][:c[i]]
            q = have >= 5; num[i], den[i] = (hit.sum(0)[q] / have[q]).sum(), q.sum()
    lk.append((abs(average(U, num, den) - val(r, "still in it, other players, %", **{"frames more": 8})), r))
    return far, lk


def main():
    pool = Pool(5); later = pool.map_async(w_averages, Q.READINGS, chunksize=1); cfg = load_config(); od, _ = Q.where("1_hold"); O = []; note = lambda c, bad, of, more="": (O.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, int(bad), "of", of, more, flush=True))
    N = pd.read_csv(od / "numbers.csv"); nb = N[N.side == "both"]; val = lambda r, w, **q: nb[(nb.reading == r) & (nb.what == w) & np.logical_and.reduce([nb[k] == v for k, v in q.items()] or [True])].value.iloc[0]; W, U = Q.load(); sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play
    note("test players, or players in no split", (sp.reindex(U.player.unique()).fillna("test") == "test").sum(), U.player.nunique()); note("plays to mark", U[U.data == "games"].play.isin(mark).sum(), len(mark)); note("LB", (U.position == "LB").sum(), len(U))
    # next to analysis 6 and the saved types
    six = out_dir(cfg, "reports", "v3", "analyses", "6_new_types"); A, B = (pd.read_csv(six / f"3_reading_a_play/{f}.csv") for f in ("runs", "noise")); far = []; L6 = pd.read_csv(six / "3_reading_a_play/lengths.csv"); LE = pd.read_csv(od / "lengths.csv")
    for r in Q.READINGS[:4]:
        l, k = r.split(); a = A[(A.layer == l) & (A.limit == .75) & (A.reading == k)]; b = B[(B.layer == l) & (B.limit == .75) & (B.reading == k)]; pairs = [(a, "runs per play", "sequences per play"), (a, "windows per play", "windows per play"), (b, "came back, %", "noise: borders that come back, %"), (b, "borders per play, noisy", "noise: borders per play")]
        if k == "sliding": pairs += [(a, "flicker, share of runs", "flicker, % of sequences"), (a, "passing through, share of runs", "passing through, % of sequences"), (a, "runs left if runs of 1 and 2 frames joined", "sequences left if 1 and 2 frames joined")]
        for T, w6, w in pairs:
            for s in Q.SIDES:
                x, y = T[(T.what == w6) & (T.side == s)].iloc[0], N[(N.reading == r) & (N.what == w) & (N.side == s)].iloc[0]; far += [(abs(x[c] - y[c]), r, w, s) for c in ("value", "low", "high")]
        x = L6[(L6.layer == l) & (L6.limit == .75) & (L6.reading == k)].iloc[0]; y = LE[(LE.reading == r) & (LE.side == "both")].iloc[0]; far += [(abs(x[c] - y[d]), r, d, "both") for c, d in (("10%", "10%"), ("50%", "middle"), ("90%", "90%"), ("average", "average"))]
    note("equal to analysis 6: runs, lengths, flicker, passing through, joined, borders after noise", sum(f[0] > 1e-6 for f in far), len(far), f"largest difference {max(far)[0]:.1e} ({', '.join(max(far)[1:])})")
    Z = pd.read_csv(od / "half_views.csv"); T4 = pd.read_csv(six / "4_the_types/types.csv"); m = Z.assign(layer=Z.reading.str.split().str[0]).merge(T4, on=["layer", "type"], validate="1:1"); d = np.abs(np.r_[m["half-view, % of its sequences"] - m["half-view, stronger, % of runs"], m["on its own, % of its sequences"] - m["on its own, stronger, % of runs"]]); note("half-views and on their own equal analysis 6, per type", (d > 1e-6).sum(), len(d), f"largest difference {d.max():.1e}")
    far = []
    for s in V.SETS:
        q = W[W.first_frame % 4 == 0] if s.endswith("fixed") else W; t, tn = q[s].to_numpy(), q[s + " noisy"].to_numpy(); typ = pd.read_csv(V.folder(s.replace(" ", "_")) / "types.csv"); at = q["at"].to_numpy()
        for j in range(1, len(typ) + 1): far.append(abs(average(U, np.bincount(at, (t == j) & (tn == j), len(U)), np.bincount(at, t == j, len(U))) - typ.keeps_type_noise_pct[j - 1]))
    note("noisy types give the saved share that keeps its type, every type", sum(f > 1e-6 for f in far), len(far), f"largest difference {max(far):.1e}")
    # again with plain code, from the saved v3.0 files: 200 plays one by one, the averages on all plays
    G = types_of(*Q.READINGS); keys = list(zip(U.data, U.play)); RD = Q.readings(W, len(U)); rng = np.random.default_rng(3); pick = rng.choice(len(U), 200, replace=False); bad = cover = tot = lb = 0
    for r, R in RD.items():
        a, ln, ty, p = H.X.runs(R.t, R.off); a2, ln2, ty2, _ = H.X.runs(R.t, R.off); bad2 = not (np.array_equal(a, a2) and np.array_equal(ln, ln2) and np.array_equal(ty, ty2)); lab, fo = Q.per_frame(np.repeat(np.arange(len(a)), ln), R, U.frames.to_numpy()); lb += bad2
        for i in pick:
            q = plain(list_of(G, r, keys[i])); e = p == i; mine = [(z, (x - R.off[i]), n) for z, x, n in zip(ty[e], a[e], ln[e])]
            if r == "pairs fixed": mine = [(tuple(map(int, Q.unpair(z))) if z else 0, x, n) for z, x, n in mine]
            tot += len(q); bad += len(q) != len(mine) or any(x != y for x, y in zip(q, mine)); own = [0] * U.frames[i]
            for _, x, n in q:
                for f in range(x * R.step, (x + n) * R.step): own[f] += 1
            got = lab[fo[i]:fo[i + 1]] >= 0; cover += any((c == 1) != g for c, g in zip(own, got)) or max(own) > 1 or not 1 <= own.count(0) <= 4
    note("200 plays, five readings: sequences made again one by one", bad, 1000, f"{tot:,} sequences"); note("every frame in one sequence or left over (1 to 4 frames)", cover, 1000); note("made a second time differ", lb, 5)
    far, lk = (sum(z, []) for z in zip(*later.get()))
    note("averages made again: time in 10 to 14 frames, 12 frames apart, still in it 8 frames more", sum(f[0] > 1e-6 for f in far), len(far), f"largest difference {max(far)[0]:.1e}"); note("other players: on all of them for a third of the plays, within 1 point", sum(f[0] > 1 for f in lk), len(lk), f"largest difference {max(lk)[0]:.2f}")
    pd.DataFrame(O).to_csv(od / "checks.csv", index=False); assert not any(o["wrong"] for o in O), "something differs"; print(len(O), "checks, all right")


if __name__ == "__main__":
    main()
