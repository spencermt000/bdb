"""Layer 4 with direction: does 'his first direction' in the combine work? Forties are the test, because he runs straight (LOG.md, 2026-12-23). Nothing is chosen or changed here.

    .venv/bin/python -m p1.fixed4dir_first       -> out/reports/layers/fixed4_direction/tables/first_direction*.csv
"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, fixed4 as F, fixed4dir as D
from .angle import short_way
from .angle_cut import curves
from .common import load_config, out_dir
from .together_run import SPEED_NOISE, allowed, tracking

RULE = "now: first frame after standing still"
WAYS = (RULE, "first frame at 1 yd/s", "first frame at 2 yd/s", "line over his first yard", "line over his first 2 yards")


def firsts(k, x, y):
    """The first direction under the rule in use and under four others -> one field direction each, and his speed and time at the frame in use."""
    c = curves(k, x, y); f = F.frames(k, x, y); s, d = c["speed"], c["direction"]; h = min(int(c["held"].sum()), len(s) - 1); out = [float(d[h])]
    for v in (1., 2.): i = np.flatnonzero(s >= v); out.append(float(d[i[0]]) if len(i) else np.nan)
    r = np.hypot(f[:, 0] - f[h, 0], f[:, 1] - f[h, 1])
    for yd in (1., 2.): i = np.flatnonzero(r >= yd); out.append(float(np.degrees(np.arctan2(f[i[0], 0] - f[h, 0], f[i[0], 1] - f[h, 1])) % 360) if len(i) else np.nan)
    return out, float(s[h]), h / 10


def w_rep(a):
    t, nm = a; k, x, y = t["k"], t["x"], t["y"]; z, s, at = firsts(k, x, y); P = F.cut(F.frames(k, x, y)); fast = P[:, :, 2].mean(1) >= 6; still = (P[:, :, 2] < F.SLOW).sum(1) == 5; w = D.way(P); xn, yn = cutnoise.add_tracking_noise(x, y, nm, .5, np.random.default_rng([SPEED_NOISE, t["id"]])); zn = firsts(k, xn, yn)[0]; wn = D.way(F.cut(F.frames(k, xn, yn))); O = []
    for j, n in enumerate(WAYS):
        g, gn = D.group(np.abs(short_way(w - z[j]))), D.group(np.abs(short_way(wn - zn[j]))); q = ~still & (g > 0) & (gn > 0); b = np.abs(short_way(w[fast] - z[j])); O.append({"id": t["id"], "player": t["player"], "position": t["position"], "drill": t["drill"], "way": n, "fast part from it": np.median(b) if len(b) and np.isfinite(b).all() else np.nan, "pieces": int(q.sum()), "same group": int((g == gn)[q].sum()), "touching": int((np.abs(g - gn) <= 1)[q].sum()), "speed at it": s if j == 0 else np.nan, "seconds": at if j == 0 else np.nan, "from the rule now": abs(float(short_way(z[j] - z[0])))})
    return O


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "layers", "fixed4_direction") / "tables"; u, r = allowed(cfg); tr = [t for t in tracking(cfg, u.iloc[:0], r) if t["position"] != "LB"]; nm = cutnoise.noise_model(cfg)
    with Pool(max(os.cpu_count() - 4, 2)) as pool: T = pd.DataFrame([q for o in pool.imap(w_rep, [(t, nm) for t in tr], chunksize=50) for q in o])
    f = T[(T.drill == "FORTY_YARD_DASH") & T["fast part from it"].notna()]; O = []
    for n in WAYS: a, b = f[f.way == n], T[T.way == n]; v = a["fast part from it"]; O.append({"first direction": n, "forties": len(a), "forties: middle angle to the fast part": v.median(), "forties: over 22.5 degrees off, %": 100 * (v >= 22.5).mean(), "forties: over 67.5 degrees off, %": 100 * (v >= 67.5).mean(), "reps without one, %": 100 * (b["from the rule now"].isna()).mean(), "all drills, 0.5x noise: same group, %": 100 * b["same group"].sum() / b.pieces.sum(), "same or touching, %": 100 * b.touching.sum() / b.pieces.sum(), "all drills: over 22.5 degrees from the rule now, %": 100 * (b["from the rule now"] >= 22.5).mean()})
    O = pd.DataFrame(O); O.to_csv(od / "first_direction.csv", index=False); print(O.round(1).T.to_string()); n = T[T.way == RULE]; print("speed at the first direction, yd/s:", n["speed at it"].quantile([.1, .5, .9]).round(2).tolist(), "all; forties", f[f.way == RULE]["speed at it"].quantile([.1, .5, .9]).round(2).tolist())
    A = pd.read_parquet(out_dir(cfg, "reports", "angle", "v1_final") / "pieces.parquet"); ids = f.id.unique(); a = A[(A.data == "combine") & A.id.isin(ids) & ~A.is_start_piece & ~A.is_slow_piece]; m = a.groupby("id").combine_direction_at_start_from_his_first_direction.median(); print("the angle layer's own saved column, forties:", len(m), "middle", round(m.median(), 1), "over 22.5:", round(100 * (m >= 22.5).mean(), 1))
    pd.DataFrame([{"speed at his first direction, all drills, middle yd/s": n["speed at it"].median(), "forties, middle yd/s": f[f.way == RULE]["speed at it"].median(), "angle layer's saved column, forties": len(m), "middle angle": m.median(), "over 22.5 degrees, %": 100 * (m >= 22.5).mean()}]).to_csv(od / "first_direction_facts.csv", index=False)


if __name__ == "__main__":
    main()
