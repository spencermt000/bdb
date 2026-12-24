"""Angle layer v1.0, part 2b, added after the first run: which of A's three numbers moves under noise (LOG.md, 2026-12-23). Changes no type.

    .venv/bin/python -m p1.angle_types_b_noise       -> out/reports/angle/v1/part2b/noise_on_three_numbers.csv
"""
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import angle_types_b as B, cutnoise, data
from .angle_types import wrap
from .angle_types_b_run import NAME, PEAK, SETS, mean6
from .angle_types_run import w_curves
from .common import load_config, out_dir
from .fixedlen import assert_dev


def swap(Y, Yn, C, sp, lab):
    """Share that keep their type when only one of the three numbers is the noisy one, then all three."""
    out = []
    for j in (0, 1, 2, None):
        Z = Yn.copy() if j is None else Y.copy()
        if j is not None: Z[:, j] = Yn[:, j]
        ok = np.isfinite(Z).all(1); out.append(np.where(ok, 100. * (B.assign(sp.scale(np.nan_to_num(Z)), C, sp.kind, sp.half)[0] == lab), np.nan))
    return out


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "angle", "v1", "part2b"); v1 = od.parent; F = pd.read_parquet(v1 / "part1/curves_games.parquet", columns=["play", "frame", "direction", "turned", "rate"]); start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; ids = F.play.to_numpy()[start]; turn = np.repeat(np.load(v1 / "part2/work_curves.npz")["turn"], np.diff(off)); P = pd.read_parquet(od / "pieces.parquet"); g = P.position.to_numpy().astype(str)
    u = data.game_units(cfg).set_index("unit_id").reindex(ids).rename_axis("unit_id").reset_index(); tr = data.game_trajectories(u, cfg, pre_snap=True); assert_dev(tr); nm = cutnoise.noise_model(cfg)
    with Pool(9) as pool: W = pool.map(w_curves, [(t, nm) for t in tr], chunksize=100)
    p = np.searchsorted(ids, P.play); a, b = off[p] + P.start_frame.to_numpy(), off[p] + P.end_frame.to_numpy(); side = lambda d: wrap(d - 90 + turn); Y = B.three(side(F.direction.to_numpy()), F.turned.to_numpy(), F.rate.to_numpy(), a, b); C, rows = np.load(od / "averages.npz"), []; what = ("angle at the start", "amount turned", "highest rate")
    for m, n in enumerate(("0.5x", "1x")):
        d, t, r = (np.concatenate([w[1][m][c] for w in W]) for c in range(3)); N = B.three(side(d), t, r, a, b); gap = np.c_[np.abs(wrap(N[:, 0] - Y[:, 0])), np.abs(N[:, 1] - Y[:, 1]), np.exp(np.abs(N[:, 2] - Y[:, 2]))]
        for k in ("A1", "A2", "A3"):
            for s, tag in zip(SETS, ("finished", "all")):
                sp = B.space_a(B.A_LIMITS[int(k[1]) - 1]); lab = P[f"type_{k}_{tag}"].to_numpy() - 1; q = swap(Y, N, sp.scale(C[f"{k}_{tag}"]), sp, lab)
                for z in ("all", *PEAK[1]):
                    e = ((P.kind == "finished").to_numpy() | (tag == "all")) & ((P.peak == z).to_numpy() | (z == "all")); lim = B.A_LIMITS[int(k[1]) - 1]
                    rows.append({"set": k, "limits": NAME[k], "made from": s, "noise": n, "highest rate, deg/s": z, "pieces": int(e.sum()), **{f"same type with only a noisy {w}, %": mean6(v, g, e) for w, v in zip(what, q)}, "with all three, %": mean6(q[3], g, e), **{f"{w} moves by more than the limit, %": mean6(np.where(np.isfinite(gap[:, j]), 100. * (gap[:, j] > lim[j]), np.nan), g, e) for j, w in enumerate(what)}, **{f"{w}, middle change": np.nanmedian(gap[e, j]) for j, w in enumerate(what)}})
    T = pd.DataFrame(rows); T.to_csv(od / "noise_on_three_numbers.csv", index=False, float_format="%.4f"); c = pd.read_csv(od / "checks.csv").query("set in ['A1', 'A2', 'A3'] and pieces == 'all pieces'"); x = T[(T["made from"] == SETS[1]) & (T.noise == "0.5x") & (T["highest rate, deg/s"] == "all")]; assert np.allclose(c["same type after 0.5x noise, %"], x["with all three, %"], atol=.01)


if __name__ == "__main__":
    main()
