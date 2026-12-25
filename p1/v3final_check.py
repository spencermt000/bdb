"""Checks of the saved v3.0 types (LOG.md, 2026-12-25).

    .venv/bin/python -m p1.v3final_check     -> out/reports/v3/final/checks/checks.csv"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import check1_setup as S1, v3final as V
from .common import load_config, out_dir
from .feat3_setup import COL
from .splits import load_splits

EXTRA = ["data", "play", "player", "position", "year_group", "is_LB", "made_the_types"]
_G = {}


def start():
    for s in V.SETS: d = pd.read_parquet(V.folder(s.replace(" ", "_")) / "windows.parquet"); _G[s] = d, d.groupby(["data", "play"], sort=False).indices


def w_same(L):
    """The function, with everything read from the saved files -> set: windows, and how many differ in each column."""
    O = {s: [0, {}] for s in V.SETS}; out = {s: [] for s in V.SETS}
    for key, k, x, y in L:
        for s, d in V.windows_and_types(k, x, y).items(): out[s].append((key, d))
    for s, q in out.items():
        D, ix = _G[s]; A = pd.concat([d for _, d in q], ignore_index=True); at = np.concatenate([ix.get(key, np.zeros(0, int)) for key, _ in q]); B = D.iloc[at].drop(columns=EXTRA).reset_index(drop=True); O[s][0] = len(A)
        if len(A) != len(B) or list(A) != list(B) or [len(d) for _, d in q] != [len(ix.get(key, ())) for key, _ in q]: O[s][1]["rows or columns"] = 1; continue
        for c in A:
            a, b = A[c].to_numpy(), B[c].to_numpy(); n = int((~((a == b) | (pd.isna(a) & pd.isna(b)))).sum())
            if n or A[c].dtype != B[c].dtype and c != V.SIDE: O[s][1][c] = n
    return O


def main():
    cfg = load_config(); od = V.folder(); O = []; note = lambda c, bad, of, more="": (O.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, int(bad), "of", of, more, flush=True)); six = out_dir(cfg, "reports", "v3", "analyses", "6_new_types")
    Y = S1.load("noisy").set_index(["data", "id"]); g = Y.groupby(level=[0, 1], sort=False).indices; k, x, y = (Y[c].to_numpy() for c in "kxy"); L = [(key, k[q], x[q], y[q]) for key, q in g.items()]
    with Pool(8, start) as pool: R = pool.map(w_same, [L[i:i + 200] for i in range(0, len(L), 200)], chunksize=1)
    sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; T6 = np.load(six / "setup/types.npz"); S5 = pd.read_csv(six / "5_slow_types/types.csv"); S4 = pd.read_csv(six / "4_the_types/types.csv"); src = json.loads((out_dir(cfg, "reports", "v3", "features", "final") / "scaling_milder_squeeze.json").read_text())
    note("the preparation equals scaling_milder_squeeze.json", V.preparation() != src["features"], 1)
    for s, (l, r) in V.SETS.items():
        D = pd.read_parquet(od / s.replace(" ", "_") / "windows.parquet"); T = pd.read_csv(od / s.replace(" ", "_") / "types.csv"); C = V.types(s)["averages"]; diff = {}
        for o in R:
            for c, n in o[s][1].items(): diff[c] = diff.get(c, 0) + n
        note(f"{s}: the function gives the saved windows, every column", sum(max(v, 1) for v in diff.values()), sum(o[s][0] for o in R), f"{len(L):,} plays and reps, {D.shape[1] - len(EXTRA)} columns {diff or ''}"); note(f"{s}: windows the function gives and the file doesn't have, or the other way", abs(sum(o[s][0] for o in R) - len(D)), len(D))
        note(f"{s}: averages equal analysis 6", not np.array_equal(C, T6[f"{l}|{r}|0.75"]), len(C)); W = pd.read_parquet(six / f"setup/windows_{l}.parquet", columns=["data", "play", "first_frame", f"{r} 0.75 type"]); m = D[["data", "play", "first_frame", "type"]].merge(W, on=["data", "play", "first_frame"], how="left", validate="1:1"); note(f"{s}: types equal analysis 6", (m.type != m[f"{r} 0.75 type"]).sum(), len(m))
        note(f"{s}: test players", (sp.reindex(D.player.unique()).fillna("test") == "test").sum(), D.player.nunique()); note(f"{s}: plays to mark", D[D.data == "games"].play.isin(mark).sum(), len(mark)); note(f"{s}: LB without the mark, or helping to make the types", (D.is_LB != (D.position == "LB")).sum() + (D.is_LB & D.made_the_types).sum(), D.is_LB.sum())
        go = D[~D.is_still]; note(f"{s}: moving windows without a type, still ones with one, or a wrong 'fits'", ((D.type == 0) != D.is_still).sum() + (go.fits != (go.gap_to_type <= .75)).sum(), len(D))
        # tables again, with plain pandas
        q = go[~go.is_LB]; n = q.groupby(["data", "position", "player", "type"]).size().unstack(fill_value=0); p = n.div(n.sum(1), axis=0).groupby(["data", "position"]).mean().groupby("data").mean().mean() * 100; u = q.assign(w=1 / q.groupby(["data", "play"]).type.transform("size")); u["w"] /= u.groupby(["data", "player"]).play.transform("nunique"); u["w"] /= u.groupby(["data", "position"]).player.transform("nunique"); far = np.abs(p.to_numpy() - T.share_of_time_pct).max(); c = COL[V.LAYERS[l][0]]
        for j, z in u.groupby("type"): z = z.sort_values(c); a = np.cumsum(z.w) / z.w.sum(); far = max(far, abs(z[c].iloc[int((a >= .5).argmax())] - T[f"{c}, 50%"][j - 1]), abs(100 * z.w[z[COL["1"]] < 2 if l == "speed" else z.is_under_2_yds].sum() / z.w.sum() - T.under_2_yds_pct[j - 1]))
        note(f"{s}: share of time, one middle value and share under 2 yd/s, made again", int(far > .02), 3 * len(T), f"largest difference {far:.1e}")
        a = S5[(S5["types from"] == "new") & (S5.layer == l) & (S5.reading == r) & (S5.limit == .75)]; far = np.abs(a["0.5x keeps, %"].to_numpy() - T.keeps_type_noise_pct).max(); note(f"{s}: share that keeps its type equals analysis 6", int(far > 1e-6), len(T), f"largest difference {far:.1e}")
        if l == "angle": far = np.abs(a["0.5x flips, %"].to_numpy() - T.side_swaps_noise_pct).max(); note(f"{s}: share whose side swaps equals analysis 6", int(far > .01), len(T), f"largest difference {far:.1e}")
        if r == "sliding": b = S4[S4.layer == l]; far = max(np.abs(b["share of time, %"].to_numpy() - T.share_of_time_pct).max(), np.abs(b["gap to it"].to_numpy() - T.gap_to_closest).max()); note(f"{s}: share of time and closest gap equal analysis 6", int(far > 1e-6), len(T), f"largest difference {far:.1e}")
        G = np.array([[np.sqrt(((i - j) ** 2).mean()) for j in C] for i in C]); note(f"{s}: gaps between types", int(np.abs(G - V.types(s)["gaps"]).max() > 1e-9) + int(np.abs(G - pd.read_csv(od / s.replace(' ', '_') / 'gaps_between_types.csv', index_col=0).to_numpy()).max() > 1e-9), len(C) ** 2)
    pd.DataFrame(O).to_csv(V.folder("checks") / "checks.csv", index=False); assert not any(o["wrong"] for o in O), "something differs"; print(len(O), "checks, all right")


if __name__ == "__main__":
    main()
