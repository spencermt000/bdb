"""Frame map, round 2, step 1: finished pieces cut short on purpose (LOG.md, 2026-12-23). Do both fixes get them right?

    .venv/bin/python -m p1.framemap2_cut [sample]     -> work/cut_short.parquet, then the tables 1_*.csv and lengths.npz
    .venv/bin/python -m p1.framemap2_cut tables       only the tables
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import framemap as F, framemap2 as M, together as G
from .common import load_config, out_dir
from .framemap_final import folds
from .together_run import allowed, tracking
from .turning_run import SIX

TRIES, SEED, EDGES, ENOUGH = 3, 81, (1, 3, 6, 11, 16, 21, 31), 5
NAMES = ("1-2", "3-5", "6-10", "11-15", "16-20", "21-30", "31+")


def folder(small=False):
    od = out_dir(load_config(), "reports", "layers", "frame_map_2"); wk = od / ("work_sample" if small else "work"); wk.mkdir(exist_ok=True); return od, wk


def old(): return out_dir(load_config(), "reports", "layers", "frame_map")


def load():
    """Round 1's frames (read only)."""
    z = np.load(old() / "work" / "frames.npz"); return {k: z[k] for k in z.files}, pd.read_parquet(old() / "work" / "plays.parquet")


def w_cut(a):
    """Ends one play at random frames and runs the layers again. -> per try and layer: play, frames kept (from the snap), type shown, first frame, frames so far."""
    t, row = a; k, x, y = t["k"], t["x"], t["y"]; pre = int((k < 0).sum()); n = len(k) - pre; rng = np.random.default_rng([SEED, row]); out = []
    for m in rng.permutation(np.arange(M.SHORTEST, n))[:TRIES]:
        T, P, S, O, _ = F.values(k[:pre + m], x[:pre + m], y[:pre + m], t["left"], t["defense"]); assert len(T) == m
        for j in range(3):
            if O[-1, j] and T[-1, j] > 0 and not (j == 2 and T[-1, 2] == F.HELD): e = int(np.rint(np.exp(S[-1, j]))); out.append((row, int(m), j, int(T[-1, j]), int(m) - e, e))
    return out


def bins(e): return np.searchsorted(EDGES, e, "right") - 1


def match(real, test):
    """Weights for the test pieces so that they look like the real cut-off ones. Both: arrays (side, bin, type); real also has weights."""
    (rs, rb, rt, rw), (ts, tb, tt) = real, test; w = np.zeros(len(ts)); a = pd.DataFrame({"s": ts, "b": tb, "t": tt}); r = pd.DataFrame({"s": rs, "b": rb, "t": rt, "w": rw}); n = a.groupby(["s", "b", "t"]).size(); r["n"] = n.reindex(pd.MultiIndex.from_frame(r[["s", "b", "t"]])).fillna(0).to_numpy(); fine, rest = r[r.n >= ENOUGH].groupby(["s", "b", "t"]).w.sum() / n, r[r.n < ENOUGH].groupby(["s", "b"]).w.sum() / a.groupby(["s", "b"]).size(); w = fine.reindex(pd.MultiIndex.from_frame(a)).fillna(0).to_numpy() + rest.reindex(pd.MultiIndex.from_frame(a[["s", "b"]])).fillna(0).to_numpy(); return w / w.sum()


def tables(od, wk):
    z, B = load(); T, P, S, O, pl = z["T"], z["P"], z["S"], z["O"], z["play"]; off, n = B.off.to_numpy(), B.frames.to_numpy(); pos, side, who = B.position.to_numpy(str), B.data.to_numpy(str), B.player.to_numpy(); C = M.so_far(P, S); dist = F.saved_distances(); fin = M.finished(T, P, S, O, pos[pl] != "LB"); np.savez(od / "lengths.npz", **{f"{l}_{a}": f[i] for l, f in zip(G.LAYERS, fin) for i, a in enumerate(("type", "frames"))}); d = pd.read_parquet(wk / "cut_short.parquet"); d = d[pos[d.play] != "LB"].reset_index(drop=True)
    both = pd.read_csv(load_config()["paths"]["out"] / "reports/speed/types_shared/gaps_between_types_plain.csv"); g2 = np.zeros((2, 156, 156))
    for i, c in enumerate(("speed_gap_pct", "acceleration_gap")): g2[i, both.type_a - 1, both.type_b - 1] = both[c]; g2[i, both.type_b - 1, both.type_a - 1] = both[c]
    near = [M.close(0, dist[0]), M.close(1, dist[1], g2), M.close(2, dist[2])]; part = pd.Series(folds(np.unique(who), 5, 82), np.unique(who)); r = off[d.play] + d.kept - 1; rows = []; cell = pd.Series(side + pos); keep = []
    for j, l in enumerate(G.LAYERS):
        q = d[d.layer == j].copy(); at = r[q.index].to_numpy(); ok = ~O[at, j] & (T[at, j] > 0) & ~((T[at, j] == F.HELD) & (j == 2)); q, at = q[ok], at[ok]; so = C[at, j].astype(int); full = np.rint(np.exp(S[at, j])).astype(int); q["full_type"] = T[at, j]; q["full_first"] = q.kept - so; q["right"] = q.full_first + full - q["first"]; q["full_frames"] = full; q["same_start"] = (q["first"] - q.full_first).abs() <= 2
        # real cut-off pieces
        e_ = off + n - 1; R_ = np.flatnonzero((pos != "LB") & O[e_, j] & (T[e_, j] > 0)); re = np.rint(np.exp(S[e_[R_], j])).astype(int); rt = T[e_[R_], j].astype(int); rw = 1 / cell[R_].map(cell[R_].value_counts()).to_numpy(); q["w"] = match((side[R_], bins(re), rt, rw), (side[q.play], bins(q.so_far.to_numpy()), q.type.to_numpy()))
        q["same"] = q.type == q.full_type; q["near"] = near[j][q.type - 1, q.full_type - 1]; m = pos[pl[fin[j][2]]] != "LB"; f = np.bincount(fin[j][0] - 1, minlength=len(dist[j])) / len(fin[j][0]); ft = np.bincount(q.full_type - 1, q.w, len(dist[j])); q["luck_same"], q["luck_near"] = ft[q.type - 1], (near[j] @ ft)[q.type - 1]
        # lengths from players who are not in the same part
        fp = part[who[pl[fin[j][2]]]].to_numpy(); tp = part[who[q.play]].to_numpy(); est = np.zeros((len(q), 6)); typical = np.zeros(len(q)); naive = q.so_far.to_numpy(float)
        for h in range(5): L = M.Lengths(fin[j][0][fp != h], fin[j][1][fp != h], dist[j]); i = np.flatnonzero(tp == h); est[i] = [L.of(a, b) for a, b in zip(q.type.to_numpy()[i], q.so_far.to_numpy()[i])]; typical[i] = np.maximum(np.median(fin[j][1][fp != h]), naive[i])
        q["fill"], q["low"], q["high"], q["pieces"], q["types"] = est[:, :5].T; q["typical"], q["as_is"] = typical, naive; q["l"] = l; q["bin"] = bins(q.so_far.to_numpy()); q["part"] = np.minimum((q.so_far / q.right * 5).astype(int), 4); keep.append(q)
        # real ones: how they would be filled, and with a survival estimate beside it
        L = M.Lengths(*fin[j][:2], dist[j]); u = pd.DataFrame({"t": rt, "e": re, "w": rw, "b": bins(re)}); E = np.array([L.of(a, b) for a, b in zip(rt, re)]); allL, cut = np.r_[fin[j][1], re], np.r_[np.zeros(len(fin[j][1]), bool), np.ones(len(re), bool)]; km = {b: M.survival(b, allL, cut) for b in np.unique(re)}; no = {b: float(np.median(fin[j][1][fin[j][1] >= b])) if (fin[j][1] >= b).any() else float(b) for b in np.unique(re)}
        for b in [None, *np.unique(u.b)]: s = u.b.to_numpy() == b if b is not None else np.ones(len(u), bool); w = u.w[s]; md = lambda v: float(np.quantile(np.asarray(v, float)[s], .5, weights=w, method="inverted_cdf")); rows.append({"layer": l, "frames so far": "all" if b is None else NAMES[b], "cut-off pieces": int(s.sum()), "share, %": 100 * w.sum() / u.w.sum(), "frames so far: middle": md(re), "estimated length": md(E[:, 0]), "10%": md(E[:, 1]), "90%": md(E[:, 2]), "needed other types, %": 100 * np.average(E[s, 4] > 1, weights=w), "none long enough, %": 100 * np.average(E[s, 3] == 0, weights=w), "any type, finished only": md([no[v] for v in re]), "any type, survival estimate": md([min(km[v], 999) for v in re])})
    pd.DataFrame(rows).to_csv(od / "1_real_cut_off_pieces.csv", index=False, float_format="%.2f"); q = pd.concat(keep, ignore_index=True); q.to_parquet(wk / "cut_short_scored.parquet", index=False); A, Le = [], []; av = lambda v, w: 100 * float(np.average(v, weights=w)); md = lambda v, w: float(np.quantile(np.asarray(v, float), .5, weights=np.asarray(w), method="inverted_cdf"))
    def groups(x): return [("all", "all", np.ones(len(x), bool))] + [("frames so far", NAMES[b], (x.bin == b).to_numpy()) for b in range(7)] + [("share of the piece seen", f"{20 * b} to {20 * b + 20}%", (x.part == b).to_numpy()) for b in range(5)] + [("side", s, side[x.play] == s) for s in ("games", "combine")] + [("start found", s, (x.same_start == v).to_numpy()) for s, v in (("same start", True), ("other start", False))]
    for l in G.LAYERS:
        x = q[q.l == l]
        for by, g, m in groups(x):
            y = x[m & (x.w > 0).to_numpy()]
            if len(y) < 30: continue
            A.append({"layer": l, "by": by, "group": g, "pieces": len(y), "share, %": 100 * y.w.sum() / x.w.sum(), "same type, %": av(y.same, y.w), "same or close, %": av(y.near, y.w), "luck, same, %": av(y.luck_same, y.w), "luck, same or close, %": av(y.luck_near, y.w), "start within 2 frames, %": av(y.same_start, y.w)})
            for way, name in (("fill", "fill in"), ("as_is", "cut-off length as real"), ("typical", "one typical length")): v, t = y[way], y.right; Le.append({"layer": l, "by": by, "group": g, "pieces": len(y), "way": name, "length: typical miss, factor": float(np.exp(md(np.abs(np.log(v / t)), y.w))), "length: estimate / right, middle": md(v / t, y.w), "position at the end: typical miss": md(np.abs(y.so_far / v - y.so_far / t), y.w), "position at the end: estimate - right, average": float(np.average(y.so_far / v - y.so_far / t, weights=y.w)), "position off by over 0.2, %": av(np.abs(y.so_far / v - y.so_far / t) > .2, y.w), "right length inside 10 to 90%, %": av((t >= y.low) & (t <= y.high), y.w) if way == "fill" else np.nan})
    A, Le = pd.DataFrame(A), pd.DataFrame(Le); A.to_csv(od / "1_type.csv", index=False, float_format="%.3f"); Le.to_csv(od / "1_length.csv", index=False, float_format="%.3f"); mark = {}
    for l in G.LAYERS: v = A[(A.layer == l) & (A.by == "frames so far")]; mark[l] = M.too_short([EDGES[NAMES.index(g)] for g in v.group], v["same or close, %"] / 100, v["luck, same or close, %"] / 100)
    (od / "too_short.json").write_text(json.dumps(mark)); pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_rows", 200); print(A.round(1).to_string()); print(Le[Le.by.isin(["all", "frames so far", "share of the piece seen"])].drop(columns=["pieces"]).round(2).to_string()); print(pd.DataFrame(rows).round(1).to_string()); print("too short below:", mark)


def main():
    small = "sample" in sys.argv; od, wk = folder(small); t0 = time.time()
    if "tables" not in sys.argv:
        cfg = load_config(); tr = tracking(cfg, *allowed(cfg)); _, B = load(); assert [(t["data"], t["id"]) for t in tr] == list(zip(B.data, B.id)); job = [(t, i) for i, t in enumerate(tr) if (t["k"] >= 0).sum() > M.SHORTEST]; job = job[::20] if small else job
        with Pool(9) as pool: out = [o for p in pool.imap_unordered(w_cut, job, chunksize=40) for o in p]
        pd.DataFrame(sorted(out), columns=["play", "kept", "layer", "type", "first", "so_far"]).to_parquet(wk / "cut_short.parquet", index=False); print(f"{len(out):,} pieces, {time.time() - t0:.0f} s", flush=True)
    tables(wk if small else od, wk); print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
