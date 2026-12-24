"""Frame map, step 1: every frame of every play as nine values, checked against the saved layers, clean and with 0.5x noise (LOG.md, 2026-12-23). Then p1.framemap_fit.

    .venv/bin/python -m p1.framemap_run [sample]     -> out/reports/layers/frame_map/work/ (sample: every 20th play, in work_sample/)
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import cutnoise, framemap as F, together as G
from .angle import own_way, signed_angle
from .angle_cut import curves
from .angle_types import wrap
from .common import load_config, out_dir
from .together_run import SPEED_NOISE, allowed, check, tracking


def w_play(a):
    """One play: its frames, its pieces (for the check), and the nine values after noise."""
    t, nm = a; k, x, y = t["k"], t["x"], t["y"]; T, P, S, O, q = F.values(k, x, y, t["left"], t["defense"]); n = len(T); c = curves(np.asarray(k), np.asarray(x, float), np.asarray(y, float)); A = q["A"]; game = t["data"] == "games"
    d = own_way(c["x"], c["y"], t["left"], t["defense"], c["direction"])[2] if game else c["direction"]; d = signed_angle(d) if game else wrap(d - d[min(int(c["held"].sum()), n - 1)]); st, sl = np.zeros(n, bool), np.zeros(n, bool)
    if len(A): i = np.searchsorted(A.first_frame, np.arange(n), "right") - 1; st = (i >= 0) & A.is_start_piece.to_numpy()[i]; sl = (i >= 0) & A.is_slow_piece.to_numpy()[i]
    fr = {"T": T, "P": P, "S": S, "O": O, "frame": np.arange(n, dtype=np.int16), "speed": q["speed"].astype(np.float32), "acceleration": q["acc"].astype(np.float32), "turning_rate": c["rate"].astype(np.float32), "direction": np.asarray(d, np.float32), "start": st, "slow": sl}
    key = {"data": t["data"], "id": t["id"]}; L = q["L"]; made = {"path": pd.DataFrame({"i0": L["e"][:-1], "i1": L["e"][1:], "type": q["pt"]}).assign(**key), "speed": pd.DataFrame({"i0": q["e"][:-1], "i1": q["e"][1:], "type": q["st"]}).assign(**key), "angle": A[["first_frame", "last_frame", "type"]].assign(**key)}
    xn, yn = cutnoise.add_tracking_noise(x, y, nm, .5, np.random.default_rng([SPEED_NOISE, t["id"]])); N = F.values(k, xn, yn, t["left"], t["defense"])[:4]; return fr, made, N


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); small = "sample" in sys.argv; cfg = load_config(); od = out_dir(cfg, "reports", "layers", "frame_map"); wk = od / ("work_sample" if small else "work"); wk.mkdir(exist_ok=True); u, r = allowed(cfg); tr = tracking(cfg, u, r); tr = tr[::20] if small else tr; nm = cutnoise.noise_model(cfg)
    with Pool(9) as pool: out = pool.map(w_play, [(t, nm) for t in tr], chunksize=50)
    say("every play"); C = check(cfg, {l: pd.concat([o[1][l] for o in out], ignore_index=True) for l in G.LAYERS}); print(C.to_string()); assert C["every cut the same"].all() and not C["pieces with another type"].any(); C.to_csv(wk / "check.csv", index=False)
    n = np.array([len(o[0]["T"]) for o in out]); Z = {k: np.concatenate([o[0][k] for o in out]) for k in out[0][0]}; Z |= {f"noisy_{k}": np.concatenate([o[2][j] for o in out]) for j, k in enumerate("TPSO")}; Z["play"] = np.repeat(np.arange(len(tr), dtype=np.int32), n); np.savez(wk / "frames.npz", **Z)
    B = pd.DataFrame([{k: t[k] for k in ("data", "id", "player", "position", "route", "drill")} | {"throw": t["throw"]} for t in tr]).assign(frames=n); use = ~(Z["O"].any(1) | (Z["T"] == 0).any(1)); B["usable"] = np.bincount(Z["play"], use, len(B)).astype(int); B["off"] = np.r_[0, np.cumsum(n)[:-1]]; assert all(use[o:o + m].all() for o, m in zip(B.off, B.usable)); B.to_parquet(wk / "plays.parquet", index=False)
    say(f"{len(use):,} frames, {use.sum():,} usable"); print(B.groupby(["data", "position"])[["frames", "usable"]].sum().assign(share=lambda z: (z.usable / z.frames).round(3)).to_string()); print("cut off, % of frames:", dict(zip(G.LAYERS, (100 * Z["O"].mean(0)).round(1))), "no path piece:", int((Z["T"][:, 0] == 0).sum()), "held, usable:", int((use & (Z["T"][:, 2] == F.HELD)).sum()))


if __name__ == "__main__":
    main()
