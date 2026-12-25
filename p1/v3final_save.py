"""Makes the v3.0 types again and saves them (LOG.md, 2026-12-25). Nothing is written if anything differs from analysis 6.

    .venv/bin/python -m p1.v3final_save     -> out/reports/v3/final/"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import check1_setup as S1, feat3_final as X3, fixed4 as F, types3_make as K, types3_runs as X, v3final as V
from .common import load_config, out_dir
from .feat3_setup import COL

KEEP, SHARP, SWAP = 75., 60., 5.                            # marks: keeps its type under this %, a middle turn from here up, its side swaps in this % or more
KEY = ["data", "play", "player", "position", "year_group", "is_LB"]


def careful(l, keeps, turn, swaps):
    """Why to be careful with an angle type, or ''."""
    if l != "angle": return ""
    return "; ".join([f"left and right can swap with noise ({swaps:.0f}% of windows)"] * bool(turn >= SHARP and swaps >= SWAP) + [f"often changes type with noise (keeps it in {keeps:.0f}%, middle turn {turn:.0f}°)"] * bool(keeps < KEEP))


def w_noisy(a):
    prep, C, L = a; O = {s: [] for s in V.SETS}
    for k, x, y in L:
        for s, d in V.windows_and_types(k, x, y, prep, C).items(): O[s].append((d.type.to_numpy(), d[V.SIDE].map({"left": -1, "none": 0, "right": 1}).to_numpy(int)))
    return {s: [np.concatenate(v) for v in zip(*q)] for s, q in O.items()}


def table(name, D, C, tn, sn, S, U, at):
    """One row per type. D: every window of plays without LB."""
    l = V.SETS[name][0]; t = D.type.to_numpy(int); go = t > 0; m = len(C); per = lambda c: np.bincount(at, c * 1., len(U)); w = (S.weight() / np.bincount(at, minlength=len(U)))[at]; side = D[V.SIDE].map({"left": -1, "none": 0, "right": 1}).to_numpy(int); G = F.between(C / 2); mean = lambda a, b: {k: 100 * d[0, 0] for k, d in S.draws(per(a), per(b)).items()}; O = []; two = D.is_under_2_yds.to_numpy(); second = D.gap_to_second_type.to_numpy() <= 1.25 * D.gap_to_type.to_numpy()
    for j in range(1, m + 1):
        e = t == j; sh = mean(e, go); row = {"type": j, "share_of_time_pct": sh["both"], "share_games_pct": sh["games"], "share_combine_pct": sh["combine"], "windows": int(e.sum()), "players": D.player[e].nunique()}
        for c in V.LAYERS[l]: v = D[COL[c]].to_numpy(float); ok = e & np.isfinite(v); row |= {f"{COL[c]}, {int(100 * u)}%": z for u, z in zip((.1, .5, .9), F.quantile(v[ok], w[ok], np.array([.1, .5, .9])))}
        o = np.argsort(G[j - 1], kind="stable"); o = o[o != j - 1][0]; row |= {"under_2_yds_pct": 100 * w[e & two].sum() / w[e].sum(), "keeps_type_noise_pct": mean(e & (tn == j), e)["both"], "closest_type": o + 1, "gap_to_closest": G[j - 1, o], "fits_pct": mean(e & D.fits.to_numpy(), e)["both"], "almost_as_close_to_a_second_pct": mean(e & second, e)["both"]}
        if l == "angle": row["side_swaps_noise_pct"] = 100 * w[e & (sn != side)].sum() / w[e].sum()
        why = careful(l, row["keeps_type_noise_pct"], row.get(f"{COL['20']}, 50%", 0), row.get("side_swaps_noise_pct", 0)); O.append(row | {"careful": bool(why), "careful_reason": why})
    return pd.DataFrame(O)


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:4.0f} s  {z}", flush=True); cfg = load_config(); fin = out_dir(cfg, "reports", "v3", "features", "final"); six = out_dir(cfg, "reports", "v3", "analyses", "6_new_types", "setup"); src = json.loads((fin / "scaling_milder_squeeze.json").read_text()); prep = src["features"]
    A = pd.read_parquet(fin / "windows.parquet"); A = A[[c for c in A.columns if not c.endswith("(prepared)")]]; W = A[~A.is_still & ~A.is_LB].reset_index(drop=True)      # the old prepared columns are never read
    for l, q in V.LAYERS.items():
        for j, c in enumerate(q): W[COL[c] + X3.PREPARED] = V.prepare(W[[COL[z] for z in q]].to_numpy(np.float32), l, prep)[:, j]
    assert np.isfinite(A.loc[~A.is_still, [COL[c] for c in V.FEATURES if c != "53"]].to_numpy()).all(), "only 53 is ever blank"
    with tempfile.TemporaryDirectory() as d:
        K.share_out(W, d)
        with Pool(4, K.start, (d,)) as pool: M = {f"{l} {r}": T[V.LIMIT] for l, r, T, _, _ in pool.map(K.w_make, [(l, r) for l, r in V.SETS.values()], chunksize=1)}
    say("types made: " + ", ".join(f"{s} {len(M[s])}" for s in V.SETS)); T6 = np.load(six / "types.npz"); D, bad = {}, []
    for s, (l, r) in V.SETS.items():
        old = pd.read_parquet(six / f"windows_{l}.parquet", columns=["data", "play", "first_frame", *[f"{r} {V.LIMIT:g} {c}" for c in ("type", "gap", "second", "second gap")]]); f = np.ones(len(A), bool) if r == "sliding" else (A.first_frame % F.M == 0).to_numpy(); assert (old[["data", "play", "first_frame"]].to_numpy() == A[["data", "play", "first_frame"]].to_numpy()).all(); old = old[f].reset_index(drop=True); C = T6[f"{l}|{r}|{V.LIMIT:g}"]
        if M[s].shape != C.shape or not np.array_equal(M[s], C): bad.append(f"{s}: averages, {len(M[s])} types against {len(C)}"); continue
        q = V.typed(A, s, prep, M[s]); D[s] = pd.concat([A.loc[f, KEY].reset_index(drop=True), q], axis=1); o = [old[f"{r} {V.LIMIT:g} {c}"].to_numpy() for c in ("type", "gap", "second", "second gap")]
        for c, z in (("type", o[0]), ("second_type", o[2])):
            n = int((q[c].to_numpy() != z).sum()); bad += [f"{s}: {c} differs in {n} windows"] * (n > 0)
        for c, z in (("gap_to_type", o[1]), ("gap_to_second_type", o[3])): bad += [f"{s}: {c} differs"] * (not np.allclose(q[c], z, atol=1e-5, equal_nan=True))
    if bad: print("NOT THE SAME AS ANALYSIS 6, NOTHING SAVED:", *bad, sep="\n  "); sys.exit(1)
    say("the same as analysis 6: averages, and type, gap, second type of every window"); P = A.loc[~A.is_LB, ["data", "play", "player", "position"]].drop_duplicates().reset_index(drop=True); Y = S1.load("noisy").set_index(["data", "id"]); g = Y.groupby(level=[0, 1], sort=False).indices; k, x, y = (Y[c].to_numpy() for c in ("k", "x_05", "y_05")); L = [(k[q], x[q], y[q]) for a, i in zip(P.data, P.play) for q in (g[a, i],)]
    with Pool(9) as pool: N = pool.map(w_noisy, [(prep, M, L[i:i + 200]) for i in range(0, len(L), 200)], chunksize=1)
    say("0.5x noise"); S = X.Sums(P.player.to_numpy(), P.position.to_numpy(str), (P.data == "games").to_numpy()); num = pd.Series(np.arange(len(P)), pd.MultiIndex.from_frame(P[["data", "play"]])); T = {}
    for s in V.SETS: q = D[s][~D[s].is_LB].reset_index(drop=True); at = num.loc[pd.MultiIndex.from_frame(q[["data", "play"]])].to_numpy(); assert (np.diff(at) >= 0).all(); go = ~q.is_still.to_numpy(); tn, sn = (np.concatenate([o[s][i] for o in N]) for i in (0, 1)); assert len(tn) == len(q); T[s] = table(s, q[go].reset_index(drop=True), M[s], tn[go], sn[go], S, P, at[go])
    marks = {s: T[s].type[T[s].careful].tolist() for s in V.SETS}; print(marks); assert marks["angle sliding"] == [10, 11, 12, 13, 17], "the rule has to give the user's own marks"; od = V.folder()
    (od / "preparation.json").write_text(json.dumps({"note": "Preparation of the v3.0 types (user, 2026-12-25). The same numbers as features/final/scaling_milder_squeeze.json. Features are rounded to float32 before and after.", "how": src["how"], "set on": src["set on"], "limit": V.LIMIT, "layers": V.LAYERS, "features": prep}, indent=1))
    for s, (l, r) in V.SETS.items():
        f = V.folder(s.replace(" ", "_")); G = F.between(M[s] / 2); n = np.arange(1, len(G) + 1); D[s].insert(len(KEY), "made_the_types", ~D[s].is_still & ~D[s].is_LB & ~(D[s].is_53_blank & (l == "angle"))); D[s].to_parquet(f / "windows.parquet", index=False, compression="zstd"); T[s].to_csv(f / "types.csv", index=False); np.savez(f / "averages.npz", averages=M[s], gaps=G, features=np.array([COL[c] for c in V.LAYERS[l]])); pd.DataFrame(G, n, n).rename_axis("type").to_csv(f / "gaps_between_types.csv")
    say("saved")


if __name__ == "__main__":
    main()
