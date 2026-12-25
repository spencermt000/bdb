"""v3.0 analyses, setup and analysis 1, worked out again with separate code (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.types3_check     -> out/reports/v3/analyses/1_same_types/checks.csv"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import tempfile
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import feat3_final as X3, types3_make as K
from .common import load_config, out_dir
from .splits import load_splits

FEATURES = {"speed": ("1 ", "7 ", "9 ", "36 "), "angle": ("20 ", "34 ", "36 ", "53 ")}


def gaps(z, C):
    """One window against every type, plain loops over the features that aren't blank."""
    return [np.sqrt(np.mean([(a - b) ** 2 for a, b in zip(z, c) if a == a])) for c in C]


def main():
    t0 = time.time(); cfg = load_config(); base = K.where()[0]; su, od = base / "setup", base / "1_same_types"; O = []
    note = lambda c, bad, of, more="": (O.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print(f"{time.time() - t0:4.0f} s ", "ok " if not bad else "BAD", c, bad, "of", of, more, flush=True))
    z = np.load(su / "types.npz"); F = X3.load("sliding", used=False); rng = np.random.default_rng(8)
    # who is in it
    sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; T = {}
    for l, f in FEATURES.items():
        W = T[l] = pd.read_parquet(su / f"windows_{l}.parquet"); note(f"{l}: windows other than the final set's", abs(len(W) - len(F)) + (W[["play", "first_frame", "player"]].to_numpy() != F[["play", "first_frame", "player"]].to_numpy()).sum() + (W.data != F.data).sum(), len(F))
        note(f"{l}: test players", (sp.reindex(W.player.unique()).fillna("test") == "test").sum(), W.player.nunique()); note(f"{l}: plays to mark", W[W.data == "games"].play.isin(mark).sum(), len(W))
        P = F[[next(c for c in F if c.startswith(q) and c.endswith("(prepared)")) for q in f]].to_numpy(float); go = np.flatnonzero(~F.is_still); note(f"{l}: blank mark", (W.blank_53.to_numpy() != (np.isnan(P).any(1) & ~F.is_still.to_numpy())).sum(), len(W)); typ = W[[c for c in W if c.endswith(" type")]].to_numpy(); note(f"{l}: still windows with a type, or others without", (typ[F.is_still] != 0).sum() + (typ[go] == 0).sum(), typ.size)
        blank = go[np.isnan(P[go]).any(1)]; pick = np.r_[rng.choice(go, 200, replace=False), rng.choice(blank, 20, replace=False) if len(blank) else np.zeros(0, int)]; bad = n = 0; far = 0.
        for s in K.SAVED:
            for k in K.LIMITS:
                C = z[f"{l}|{s}|{k:g}"]; q = W.iloc[pick]
                for i, a, g, b, h in zip(pick, *(q[f"{s} {k:g} {c}"].to_numpy() for c in ("type", "gap", "second", "second gap"))):
                    v = gaps(P[i], C); o = np.argsort(v)[:2]; e = max(abs(v[o[0]] - g), abs(v[o[1]] - h)); far = max(far, e); n += 1; bad += (o[0] + 1 != a) or (o[1] + 1 != b) or e > 1e-4
        note(f"{l}: closest and second type of {len(pick)} windows", bad, n, f"largest difference in the gap {far:.1e}")
    # fixed windows have the same values in both sets: made again from the raw tracks, starting only at every fourth frame
    from .check1_setup import load
    from .feat3_setup import play
    Y = load("noisy")[["data", "id", "k", "x", "y"]]; ids = F[["data", "play"]].drop_duplicates().sample(60, random_state=3); names = [c for c in F if c.startswith(("1 ", "7 ", "9 ", "36 ", "20 ", "34 ", "53 ")) and "prepared" not in c]; from .feat3_setup import NAMES; at = [NAMES.index(c) for c in names]; bad = n = 0
    for d, i in ids.itertuples(index=False): q = Y[(Y.id == i) & (Y.data == d)]; first, V, _ = play(q.k.to_numpy(), q.x.to_numpy(), q.y.to_numpy(), 1.); g = F[(F.data == d) & (F.play == i)]; four = first % 4 == 0; a = g[g["shift"] == 0][names].to_numpy(float); b = V[four][:, at]; bad += a.shape != b.shape or (~np.isclose(a, b, atol=1e-4, equal_nan=True)).sum(); n += a.size
    note("fixed windows of 60 plays, features made again from the track", bad, n)
    # agreement, from the saved types of every window
    G = pd.read_csv(od / "pairs.csv"); m = ~F.is_still & ~F.is_LB; sel = {"both": m, "games": m & (F.data == "games"), "combine": m & (F.data == "combine")}; bad = n = 0; far = 0.
    for r in G[G.group == "fixed and sliding"].itertuples(): q = sel[r.side] & (F["shift"].eq(0) if r.on == "fixed windows" else True); W = T[r.layer][q.to_numpy()]; e = abs(adjusted_rand_score(W[f"fixed {r.limit:g} type"], W[f"sliding {r.limit:g} type"]) - r.agreement); far = max(far, e); bad += e > 1e-9; n += 1
    note("agreement of fixed and sliding, from the saved types", bad, n, f"largest difference {far:.1e}"); D = pd.read_csv(od / "agreement.csv"); note("a range that leaves out its own value by more than 0.02", ((D.value < D.low - .02) | (D.value > D.high + .02)).sum(), len(D))
    # made a second time
    W = K.windows(); jobs = [(l, s) for s in ("sliding", "fixed", "sliding without fixed", "sliding, a quarter") for l in K.LAYERS]; bad = n = 0
    with tempfile.TemporaryDirectory() as d:
        K.share_out(W, d)
        with Pool(8, K.start, (d,)) as pool:
            for l, s, M, *_ in pool.imap_unordered(K.w_make, jobs, chunksize=1):
                for k, C in M.items(): n += 1; o = z[f"{l}|{s}|{k:g}"]; bad += C.shape != o.shape or not np.array_equal(C, o)
    note("sets made a second time that differ", bad, n); pd.DataFrame(O).to_csv(od / "checks.csv", index=False); assert not any(o["wrong"] for o in O), "something differs"


if __name__ == "__main__":
    main()
