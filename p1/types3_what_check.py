"""v3.0 analyses 4, worked out again with separate code (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.types3_what_check     -> out/reports/v3/analyses/4_the_types/checks.csv

Plain python, one play at a time. Luck here uses all other plays, not at most 100."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import check1_setup as S1, types3_make as K
from .common import load_config, out_dir
from .feat3_final import new_play, scaling
from .feat3_setup import COL
from .splits import load_splits
from .types3_runs_check import average, plain


def main():
    cfg = load_config(); base = K.where()[0]; od = base / "4_the_types"; O = []; note = lambda c, bad, of, more="": (O.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more, flush=True)); R = pd.read_csv(od / "types.csv"); FO = pd.read_csv(od / "follows.csv"); PO = pd.read_csv(od / "positions.csv")
    sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; A = K.windows(used=False); A = A[~A.is_LB].reset_index(drop=True); note("test players", (sp.reindex(A.player.unique()).fillna("test") == "test").sum(), A.player.nunique()); note("plays to mark", A[A.data == "games"].play.isin(mark).sum(), len(A))
    G = list(A.groupby(["data", "play"], sort=False).indices.items()); U = pd.DataFrame([(*k, A.player[i[0]], A.position[i[0]]) for k, i in G], columns=["data", "play", "player", "position"]); D = S1.load("plays"); D = D[~D.is_LB]; order = {k: i for i, (k, _) in enumerate(G)}; D = D.assign(at=[order[k] for k in zip(D.data, D.id)]).sort_values("at").reset_index(drop=True); ask = np.arange(len(G)); who, *_ = S1.others(D, 0., rows=ask); still = A.is_still.to_numpy(); moves = np.array([(~still[i]).sum() for _, i in G]); N = max(len(i) for _, i in G)
    for l, k, more in (("speed", "9", .5), ("angle", "20", 10.)):
        q = pd.read_parquet(base / "setup" / f"windows_{l}.parquet"); t = q.loc[~q.is_LB, "sliding 0.75 type"].to_numpy(); v = A[COL[k]].to_numpy(float); way = np.sign(v).astype(int) if l == "speed" else A["19 side"].map({"right": 1, "left": -1}).fillna(0).to_numpy().astype(int); r = R[R.layer == l].set_index("type"); size = r["size, middle"]; big = {a: {b for b in size.index if size[b] >= 1.5 * size[a] and size[b] - size[a] >= more} for a in size.index}; big[0] = set(); m = len(size) + 1
        note(f"{l}: which types are stronger", sum(" ".join(map(str, sorted(big[a]))) != str(r["types that are stronger"].fillna("")[a]).removesuffix(".0") for a in size.index), m - 1)
        C = {n: np.zeros((len(G), m)) for n in ("runs", "pass", "own", "half", "win", "next", "real", "luck", "count")}; S = np.zeros((len(G), N, m, 3), bool); here = np.zeros((len(G), N), bool); F = np.zeros((m, m)); GM = np.zeros((m, m), bool)
        for a in size.index: GM[a, sorted(big[a])] = True
        for i, (_, w) in enumerate(G):
            ti, wi = t[w].tolist(), way[w].tolist(); n = len(ti); here[i, :n] = True; C["win"][i] = np.bincount(ti, minlength=m); L = plain(ti)
            has = np.zeros((n, m, 3), bool)
            for s in range(n):
                for u in range(max(0, s - 3), min(n, s + 4)): has[s, ti[u], wi[u] + 1] = True
            S[i, :n] = np.einsum("ab,sbw->saw", GM.astype(np.uint8), has.astype(np.uint8)) > 0; C["next"][i] = np.bincount(ti, S[i, np.arange(n), ti, np.array(wi) + 1], m)
            for (a, *_), (b, *_) in zip(L, L[1:]): F[a, b] += 1
            for a, s, c in L:
                side = np.sign(sum(wi[s:s + c])); strong = any(ti[u] in big[a] and wi[u] == side for u in [*range(max(0, s - 3), s), *range(s + c, min(n, s + c + 3))]); C["runs"][i, a] += 1; C["pass"][i, a] += c <= 2; C["own"][i, a] += c >= 4 and not strong; C["half"][i, a] += c <= 2 and strong
        for i, o in zip(ask, who):
            if len(o) < 5: continue
            ti, wi = t[G[i][1]], way[G[i][1]] + 1; n = len(ti); s = np.arange(n); c = here[o, :n].sum(0); ok = c >= 5; lu = np.where(ok, S[o][:, s, ti, wi].sum(0) / np.maximum(c, 1), 0); C["luck"][i] = np.bincount(ti, lu, m); C["count"][i] = np.bincount(ti, ok, m)
        say = [("share of time, %", "win", None), ("passed through (1 or 2 frames), % of runs", "pass", "runs"), ("on its own, stronger, % of runs", "own", "runs"), ("half-view, stronger, % of runs", "half", "runs"), ("next to a stronger one, % of windows", "next", "win")]; bad = 0; far = 0.
        for c, a, b in say:
            for j in size.index: e = abs(average(U, C[a][:, j], moves if b is None else C[b][:, j]) - r.at[j, c]); far = max(far, e); bad += e > 1e-6
        note(f"{l}: share of time, passed through, on its own, half-view, next to a stronger one", bad, len(say) * len(size), f"largest difference {far:.1e}"); e = np.array([abs(average(U, C["luck"][:, j], C["count"][:, j]) - r.at[j, "next to a stronger one, by luck, %"]) for j in size.index]); note(f"{l}: luck, with all other plays (within 1 point)", (e > 1).sum(), len(e), f"largest difference {e.max():.2f}, type {size.index[e.argmax()]}")
        f = FO[FO.layer == l]; note(f"{l}: what follows what, times", (F[f["from"], f.to] != f.times).sum(), len(f)); pos = U.drop_duplicates(["data", "player"]).set_index(["data", "player"]).position; bad = 0
        for j in size.index:
            z = pd.DataFrame({"data": U.data, "player": U.player, "s": C["win"][:, j] / np.maximum(moves, 1)}).groupby(["data", "player"]).s.mean(); z = z.groupby([z.index.get_level_values(0), pos.reindex(z.index).to_numpy()]).mean()
            for x in PO[(PO.layer == l) & (PO.type == j)].itertuples(): bad += abs(z[x.side][x.position] / z[x.side].mean() - x[PO.columns.get_loc("against usual") + 1]) > 1e-6
        note(f"{l}: positions against usual", bad, len(PO[PO.layer == l]))
        W = pd.DataFrame({"t": t, "p": A.player, "d": A.data, "g": A.play, "v": np.abs(v), "s": A.position})[~still]; W["w"] = 1 / W.groupby(["d", "g"]).v.transform("size"); W["w"] /= W.groupby(["d", "p"]).g.transform("nunique"); W["w"] /= W.groupby(["d", "s"]).p.transform("nunique"); b = [W[W.t == j] for j in size.index]; e = [abs(x.w[x.v <= size[j]].sum() / x.w.sum() - .5) for j, x in zip(size.index, b)]; note(f"{l}: half the weight lies under the middle turn or speed change (within 1%)", sum(z > .01 for z in e), len(e), f"largest {100 * max(e):.2f}%")
    note("saved numbers that aren't numbers", int(R[[c for c in R if "share" in c or "runs" in c or "luck" in c]].isna().sum().sum()), R.size); pd.DataFrame(O).to_csv(od / "checks.csv", index=False); assert not any(o["wrong"] for o in O), "something differs"


if __name__ == "__main__":
    main()
