"""Layer 4 with direction: the main numbers of part 1 a second time, in plain code from raw tracking (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.fixed4dir_check"""
from . import speedtypes_run as R0  # noqa: F401

import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .fixed4dir_run import L4, STR, plus
from .together_run import allowed, tracking



def score(D, ok, lab, pl, use):
    """Same label closer: every partner player counts the same, the two partners from different players; plays averaged inside players."""
    P = {}
    for i in np.flatnonzero(use):
        j = np.flatnonzero(ok[i]); s, o = j[lab[j] == lab[i]], j[lab[j] != lab[i]]; ws, wo = (1 / np.unique(pl[z], return_inverse=True, return_counts=True)[2][np.unique(pl[z], return_inverse=True)[1]] for z in (s, o)); W = ws[:, None] * wo * (pl[s][:, None] != pl[o]); a, b = D[i, s][:, None], D[i, o]; P.setdefault(pl[i], []).append((W * ((a < b) + .5 * (a == b))).sum() / W.sum())
    return 100 * np.mean([np.mean(v) for v in P.values()])


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "layers", "fixed4_direction"); L = pd.read_parquet(od / "work/plays.parquet"); z = np.load(od / "work/pieces.npz"); g = np.load(od / "work/gaps.npz"); T = np.load(cfg["paths"]["out"] / "reports/layers/fixed4_sequences/work/gap_tables.npz")["type"]; ok, use, lab = g["ok"], z["use"], z["lab"]; pl = np.unique(L.player, return_inverse=True)[1]; R = pd.read_csv(od / "tables/results.csv"); out = []
    # ---- direction of 300 pieces from raw x and y
    from .preprocess import smooth
    u, r = allowed(cfg); rng = np.random.default_rng(4); some = rng.choice(len(L), 100, replace=False); tr = {t["id"]: t for t in tracking(cfg, u[u.unit_id.isin(L.id.iloc[some])], r.iloc[:0])}; far = 0.
    for i in some:
        t = tr[L.id[i]]; q = t["k"] <= t["throw"]; k = t["k"][q]; x, y = (np.asarray(v)[k >= 0] for v in smooth(t["x"][q], t["y"][q])[:2]); right = (not t["left"]) != t["defense"]
        for j in rng.integers(0, z["0|n"][i], 3):
            n = z["0|off"][i] + j
            if z["0|type"][n] == 0: continue
            dx, dy = x[4 * j + 4] - x[4 * j], y[4 * j + 4] - y[4 * j]; own = dx if right else -dx; a = np.degrees(np.arccos(own / np.hypot(dx, dy))); far = max(far, abs(a - z["0|angle_"][n])); m = 1 + sum(a >= e for e in (22.5, 67.5, 112.5, 157.5)); assert m == z["0|dir"][n]
    out.append({"what": "exact angle of pieces from raw x and y, largest difference", "first": 0., "second": far})
    # ---- gaps of random pairs, one piece at a time
    fact = pd.read_csv(od / "tables/facts.csv").iloc[0, 0]; ii, jj = np.nonzero(ok); s = rng.choice(len(ii), 1500, replace=False); A = []
    for i, j in zip(ii[s], jj[s]):
        n = min(z["0|n"][i], z["0|n"][j]); a, b = z["0|off"][i], z["0|off"][j]; t1, t2 = [], []
        for k in range(n):
            p, q = z["0|type"][a + k], z["0|type"][b + k]; t1.append(T[p, q]); t2.append(0. if p == 0 and q == 0 else fact if p == 0 or q == 0 else 45. * abs(z["0|dir"][a + k] - z["0|dir"][b + k]))
        A.append((np.mean(t1), np.mean(t2)))
    A = np.array(A); W = g["with"][ii[s], jj[s]]; c = np.linalg.lstsq(A, W, rcond=None)[0]; out += [{"what": "type gap of 1,500 pairs, largest difference", "first": 0., "second": np.abs(A[:, 0] - g["without"][ii[s], jj[s]]).max()}, {"what": "type gap / average + direction gap / average, largest difference", "first": 0., "second": np.abs(A @ c - W).max()}, {"what": "average type gap over all pairs", "first": np.nanmean(g["without"], dtype=float), "second": 1 / c[0]}]
    for d, k in ((L4, "without"), (plus(L4), "with")): v = R[(R.check == "start 0") & (R.label == "all") & (R.what == "closer") & (R.how == STR) & (R.description == d)].value.iloc[0]; out.append({"what": f"same route closer, {d}", "first": v, "second": score(g[k], ok, lab, pl, use)})
    out = pd.DataFrame(out); out["difference"] = (out["first"] - out.second).abs(); (od / "checks").mkdir(exist_ok=True); out.to_csv(od / "checks/second_calculation.csv", index=False); print(out.to_string()); assert (out.difference < 2e-3).all()


if __name__ == "__main__":
    main()
