"""v3.0 analyses, setup: trial types from fixed and from sliding windows (CLAUDE_v3.0_analyses.md section 4, LOG.md 2026-12-24). An experiment: nothing here is a chosen set of types. The final features are only read.

    .venv/bin/python -m p1.types3_make sample FOLDER    a tenth of the players, written to FOLDER/setup
    .venv/bin/python -m p1.types3_make                  -> out/reports/v3/analyses/setup/

Fixed = windows back to back from frame 0. Sliding = a window at every frame. One set = one layer's types from some of the windows."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import feat3_final as X3, fixed4 as F, speedshared as H, typesplit as TS
from .common import load_config, out_dir
from .feat3_setup import COL

HALF_SEED, PICK_SEED, TIMES, WORKERS = 20261233, 20261234, 5, 9
LAYERS, LIMITS = X3.LAYERS, F.LIMITS
MAIN = ("fixed", "fixed, 1 later", "fixed, 2 later", "fixed, 3 later", "sliding", "sliding, a quarter", "sliding without fixed", "fixed, again", "sliding, again")
HALVES = tuple(f"{k}, half {r}{h}" for r in range(1, TIMES + 1) for h in "ab" for k in ("fixed", "sliding"))
SETS = (*MAIN, *HALVES)
SAVED = ("fixed", "sliding")


def where(*more):
    if "sample" in sys.argv:
        d = Path(sys.argv[sys.argv.index("sample") + 1]).joinpath(*more); d.mkdir(parents=True, exist_ok=True); return d, True
    if os.environ.get("V3_OUT"): d = Path(os.environ["V3_OUT"]).joinpath(*more); d.mkdir(parents=True, exist_ok=True); return d, False
    return out_dir(load_config(), "reports", "v3", "analyses", *(("6_new_types",) if X3.new_prep() else ()), *more), False      # the new preparation never writes over the old analyses


# ================================================================ windows
def windows(sample=False, used=True):
    """All sliding windows of the final set. used: without still windows and LB."""
    W = X3.load("sliding", used)
    return W[W.player.isin(np.unique(W.player)[::10])].reset_index(drop=True) if sample else W


def prepared(W, layer):
    """windows x 4 prepared features of a layer. 53 can be blank."""
    return W[[COL[k] + X3.PREPARED for k in LAYERS[layer]]].to_numpy(float)


def weights(W):
    return H.weights(W.position.to_numpy(str), (W.data == "combine").to_numpy(int))


def one_position(W):
    """Player -> position. With games and combine, the game position."""
    return W.sort_values("data", ascending=False, kind="stable").drop_duplicates("player").set_index("player").position.sort_index()


def halves(W):
    """TIMES x windows: is the player in half a? Inside positions, a player's games and combine together."""
    p = one_position(W); ids, rng = p.index.to_numpy(), np.random.default_rng(HALF_SEED)
    return [np.isin(W.player.to_numpy(), ids[TS.halves(ids, p.to_numpy(str), rng)]) for _ in range(TIMES)]


def rows_of(name, W, half):
    """Which windows make this set (before the blank ones are left out)."""
    s = W["shift"].to_numpy(); kind = name.split(",")[0]
    if name == "sliding without fixed": return s != 0
    if name == "sliding, a quarter":
        q = np.zeros(len(W), bool); q[np.random.default_rng(PICK_SEED).permutation(len(W))[:round(len(W) / 4)]] = True; return q
    q = s == (int(name[7]) if "later" in name else 0) if kind == "fixed" else np.ones(len(W), bool)
    if "half" in name: r, h = int(name[-2]), name[-1]; q = q & (half[r - 1] == (h == "a"))
    return q


def seed_of(name): return 1 if "again" in name else 1 + int(name[-2]) if "half" in name else 0


# ================================================================ types
def make(Z, W, q, seed):
    """Types from the windows q that have every feature. -> limit: types x 4 prepared features, largest first."""
    q = q & np.isfinite(Z).all(1); share = 1 / Z.shape[1]
    return {l: C / np.sqrt(share) for l, C in F.make(Z[q] * np.sqrt(share), weights(W[q]), seed).items()}


def give(Z, C):
    """-> closest type (from 0), its gap, second closest (-1 if there is one type), its gap. The gap = typical (root mean square) difference over the features that aren't blank."""
    out = [np.full(len(Z), -1), np.full(len(Z), np.nan), np.full(len(Z), -1), np.full(len(Z), np.nan)]; ok = np.isfinite(Z)
    for pat in np.unique(ok, axis=0):
        i = np.flatnonzero((ok == pat).all(1)); s = 1 / np.sqrt(pat.sum())
        for o, v in zip(out, F.nearest(Z[i][:, pat] * s, C[:, pat] * s)): o[i] = v
    return out


_G = {}


def start(d):
    d = Path(d); _G["W"] = pd.read_parquet(d / "W.parquet"); _G["half"] = np.load(d / "half.npy"); _G["Z"] = {l: np.load(d / f"{l}.npy", mmap_mode="r") for l in LAYERS}


def w_make(a):
    layer, name = a; t = time.time(); W = _G["W"]; q = rows_of(name, W, _G["half"]); return layer, name, make(_G["Z"][layer], W, q, seed_of(name)), int(q.sum()), time.time() - t


def share_out(W, d):
    """Puts the windows where every worker can read them."""
    W[["data", "player", "position", "shift"]].to_parquet(Path(d) / "W.parquet"); np.save(Path(d) / "half.npy", np.array(halves(W)))
    for l in LAYERS: np.save(Path(d) / f"{l}.npy", prepared(W, l))


def load_types(od):
    """(layer, set, limit) -> types x 4 prepared features."""
    z = np.load(od / "types.npz"); return {(a, b, float(c)): z[k] for k in z.files for a, b, c in (k.split("|"),)}


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); od, sample = where("setup"); W = windows(sample); say(f"{len(W):,} windows, {W.player.nunique()} players")
    jobs = sorted([(l, s) for l in LAYERS for s in SETS], key=lambda j: (not j[1].startswith("sliding"), "half" in j[1] or "quarter" in j[1])); M, S = {}, []
    with tempfile.TemporaryDirectory() as d:
        share_out(W, d)
        with Pool(WORKERS, start, (d,)) as pool:
            for l, s, T, n, sec in pool.imap_unordered(w_make, jobs, chunksize=1):
                for k, C in T.items(): M[l, s, k] = C; S.append({"layer": l, "set": s, "limit": k, "windows": n, "types": len(C), "seconds": sec})
                if s in SAVED: say(f"{l}, {s}: " + ", ".join(f"{k:g}: {len(C)}" for k, C in T.items()) + f" ({sec:.0f} s)")
    np.savez(od / "types.npz", **{f"{l}|{s}|{k:g}": C for (l, s, k), C in sorted(M.items())}); pd.DataFrame(S).sort_values(["layer", "set", "limit"]).to_csv(od / "sets.csv", index=False); say(f"{len(jobs)} sets of types")
    A = windows(sample, used=False)
    for l in LAYERS:
        Z = prepared(A, l); go = ~A.is_still.to_numpy(); O = A[["data", "play", "player", "position", "first_frame", "shift", "is_still", "is_LB"]].copy(); O["blank_53"] = ~np.isfinite(Z).all(1) & go
        for s in SAVED:
            for k in LIMITS:
                v = give(Z[go], M[l, s, k])
                for c, u in zip(("type", "gap", "second", "second gap"), v):
                    whole = c in ("type", "second"); o = np.zeros(len(A), np.int16) if whole else np.full(len(A), np.nan, np.float32); o[go] = u + 1 if whole else u; O[f"{s} {k:g} {c}"] = o
        O.to_parquet(od / f"windows_{l}.parquet", index=False, compression="zstd"); say(f"{l}: every window has its types")


if __name__ == "__main__":
    main()
