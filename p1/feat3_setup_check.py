"""v3.0 features, step 0: 200 random windows worked out again from the raw csv files with separate code (LOG.md, 2026-12-24). Nothing here comes from feat3_setup's or layer 4's feature functions. Raw tracks and smoothing come from the separate code of the phase 1 check.

    .venv/bin/python -m p1.feat3_setup_check          -> out/reports/v3/features/setup/checks_windows.csv
    ... feat3_setup_check SEED                         another 200 windows, only printed

100 games and 100 combine, 25 from each of the 4 starts in both, one window per play. Still windows and LB are left out."""
import csv
import math
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .check1_setup_check import tracks
from .common import load_config, out_dir, raw
from .phase2_check import smooth_all

SEED, EACH, TIE = 21, 25, 1e-4
NOT_FEATURES = {"data", "id", "player", "position", "years", "fold", "is_LB", "first_frame", "shift", "is_still", "top speed in the play"}


def size(v): return math.sqrt(sum(c * c for c in v))


def turn_between(a, b):
    """Degrees from direction a to b, clockwise +, from the two velocities (cross and dot product)."""
    return math.degrees(math.atan2(a[1] * b[0] - a[0] * b[1], a[0] * b[0] + a[1] * b[1]))


def line_distance(p, a, b):
    """Point p to the straight stretch from a to b."""
    e = (b[0] - a[0], b[1] - a[1]); q = e[0] ** 2 + e[1] ** 2; u = 0 if q == 0 else min(max(((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / q, 0), 1); return size((p[0] - a[0] - u * e[0], p[1] - a[1] - u * e[1]))


def close(v, best):
    """The two best ones are as good as tied."""
    q = sorted(v, reverse=best is max); return abs(q[0] - q[1]) < TIE


def again(a, saved=np.float32):
    """saved: how x and y were saved (the tracks as float32, the noisy copies in full). One window -> {number: value (None = blank)}, and the numbers that sit on a border or a tie."""
    (x, y, before), i, lb = a; x, y = (np.asarray(v, saved).astype(float) for v in (x, y)); T = smooth_all(x, y)[before:]; raw_ = list(zip(x[before:], y[before:])); pt = [(r[0], r[1]) for r in T]; ve = [(r[2], r[3]) for r in T]; sp = [size(v) for v in ve]; n = len(sp); good = [j for j in range(n) if sp[j] >= 1e-6]; ve = [ve[max([g for g in good if g <= j], default=good[0])] for j in range(n)]     # exactly still: the last known direction
    w = range(i, i + 5); s = [sp[j] for j in w]; p = [pt[j] for j in w]; steps = [size((q[0] - r[0], q[1] - r[1])) for r, q in zip(p, p[1:])]; far = sum(steps)
    t = [turn_between(ve[j], ve[j + 1]) for j in w[:-1]]; f = [(b - a_) / .1 for a_, b in zip(s, s[1:])]; c = [(a_ + b) / 2 * math.pi / 180 * q / .1 for a_, b, q in zip(s, s[1:], t)]; both = [math.sqrt(a_ * a_ + b * b) for a_, b in zip(f, c)]
    o, edge = {}, set(); top = max(min(sp[j], sp[j + 1], sp[j + 2]) for j in range(n - 2)); kg = lb * .45359237
    def put(k, v, *rules):
        """rules: (value, line). Blank if any value is under its line."""
        o[k] = None if any(g < l for g, l in rules) else v()
        if any(abs(g - l) < TIE for g, l in rules): edge.add(k)
    o["1"] = sum(s) / 5; o["2"], o["3"], o["4"], o["5"], o["6"] = s[0], s[4], max(s), min(s), far; put("7", lambda: o["1"] / top * 100, (top, .5)); o["8"] = len([1 for v in s if v < .5]) / 5; edge |= {"8"} if min(abs(v - .5) for v in s) < TIE else set()
    lost = s[0] - s[4]; total = sum(abs(q) for q in t); net = sum(t); sharp = max(abs(q) for q in t); brake = max([-q for q in f] + [0]); rng = max(s) - min(s); o["9"] = -lost; put("10", lambda: -lost / s[0] * 100, (s[0], .5)); o["11"] = rng; o["12"] = math.sqrt(sum((v - o["1"]) ** 2 for v in s) / 5) / o["1"]
    o["13"] = sum(abs(q) for q in f) / 10; o["14"] = max(f + [0]); o["15"] = brake; over, under = max(s) - max(s[0], s[4]), min(s[0], s[4]) - min(s); o["16"] = over if over >= under else -under; edge |= {"16"} if abs(over - under) < TIE else set()
    o["17"] = 2 * s[2] - s[0] - s[4]; o["18"] = math.sqrt(sum(((b - a_) / .1) ** 2 for a_, b in zip(f, f[1:])) / 3); o["19"], o["20"], o["21"], o["22"] = net, abs(net), total, sharp; put("23", lambda: abs(net) / far, (far, .2)); o["24"] = abs(t[2] + t[3]) - abs(t[0] + t[1])
    big = [q > 0 for q in t if abs(q) >= 2]; o["25"] = sum(a_ != b for a_, b in zip(big, big[1:])); edge |= {"25"} if min(abs(abs(q) - 2) for q in t) < TIE else set(); put("26", lambda: abs(net) / total, (total, 5)); off = [line_distance(q, p[0], p[4]) for q in p]; put("27", lambda: max(off) / far, (far, .2)); line = size((p[4][0] - p[0][0], p[4][1] - p[0][1])); o["28"] = line; put("29", lambda: line / far, (far, .2))
    put("32", lambda: sum(steps[:off.index(max(off))]) / far, (far, .2), (max(off) / far, .01)); edge |= {"32"} if close(off, max) else set(); o["34"] = sum(abs(q) for q in c) / 4; o["35"] = max(abs(q) for q in c); o["36"] = sum(both) / 4; o["37"] = max(both); put("38", lambda: sum(abs(q) for q in c) / (sum(abs(q) for q in c) + sum(abs(q) for q in f)), (o["36"], 1)); put("39", lambda: max(lost, 0) / total, (total, 5)); o["40"] = o["1"] * kg
    pw = [(b * b - a_ * a_) / .2 for a_, b in zip(s, s[1:])]; o["41a"] = max(pw, key=abs); o["41b"] = o["41a"] * kg; edge |= {"41a", "41b"} if close([abs(q) for q in pw], max) else set()
    put("42", lambda: f.index(min(f)) + 1, (brake, 1)); edge |= {"42"} if close(f, min) else set(); put("43", lambda: [abs(q) for q in t].index(sharp) + 1, (sharp, 2)); edge |= {"43"} if close([abs(q) for q in t], max) else set(); put("44", lambda: s.index(min(s)) + 1, (rng, .2)); edge |= {"44"} if close(s, min) else set()
    home = lambda q: size((q[0] - pt[0][0], q[1] - pt[0][1])); put("53", lambda: (home(p[4]) - home(p[0])) / far, (far, .2)); o["59"] = sum(size((pt[j + 1][0] - pt[j][0], pt[j + 1][1] - pt[j][1])) for j in range(i)); o["60"] = home(p[0]); o["66"] = math.sqrt(sum((raw_[j][0] - pt[j][0]) ** 2 + (raw_[j][1] - pt[j][1]) ** 2 for j in w) / 5); o["58"] = i * .1
    return o, edge


def main():
    t0 = time.time(); seed = int(sys.argv[1]) if len(sys.argv) > 1 else SEED; cfg = load_config(); od = out_dir(cfg, "reports", "v3", "features", "setup"); X = pd.read_parquet(od / "windows.parquet"); X = X[~X.is_still & ~X.is_LB]; rng = np.random.default_rng(seed); take, seen = [], {"games": set(), "combine": set()}
    for d in ("games", "combine"):
        for s in range(4):
            q = X[(X.data == d) & (X["shift"] == s)]; got = 0
            for j in rng.permutation(len(q)):
                r = q.iloc[j]
                if r.id not in seen[d]: seen[d].add(r.id); take.append(r); got += 1
                if got == EACH: break
    Q = pd.DataFrame(take).reset_index(drop=True); assert (Q.groupby(["data", "shift"]).size() == EACH).all() and len(Q) == 8 * EACH; R = tracks(cfg, Q[["data", "id"]]); print(f"{time.time() - t0:.0f} s  raw tracks of {len(R)} plays", flush=True); assert len(R) == len(Q), "plays missing"
    with open(raw(cfg, "combine_results.csv")) as fh: lb = {int(r["nfl_id"]): float(r["combine_weight"]) for r in csv.DictReader(fh)}
    with Pool(9) as pool: new = pool.map(again, [(R[r.data, r.id][:3], int(r.first_frame), lb[r.player]) for r in Q.itertuples()])
    cols = [c for c in Q.columns if c not in NOT_FEATURES]; assert len(cols) == 47 and all(set(o) == {c.split()[0] for c in cols} for o, _ in new); O = []
    for c in cols:
        k = c.split()[0]
        for r, (o, edge) in zip(Q.to_dict("records"), new):
            v, z = r[c], o[k]; same = pd.isna(v) if z is None else (not pd.isna(v) and abs(v - z) <= 1e-4 * max(abs(z), 1)); O.append({"feature": c, "data": r["data"], "shift": r["shift"], "id": r["id"], "first_frame": r["first_frame"], "saved": v, "again": z, "wrong": not same and k not in edge, "tied": not same and k in edge, "blank": z is None})
    O = pd.DataFrame(O); G = O.groupby("feature", sort=False).agg(windows=("id", "size"), wrong=("wrong", "sum"), tied=("tied", "sum"), blank=("blank", "sum")).reset_index(); seed != SEED or G.to_csv(od / "checks_windows.csv", index=False); print(G.to_string()); print(O.groupby(["data", "shift"]).agg(windows=("id", "nunique"), wrong=("wrong", "sum")).to_string()); print(O[O.wrong | O.tied].head(30).to_string()); print(f"{time.time() - t0:.0f} s"); assert not O.wrong.any(), "something differs"


if __name__ == "__main__":
    main()
