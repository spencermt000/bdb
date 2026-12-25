"""v3.0 analyses 3, worked out again with separate code (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.types3_runs_check     -> out/reports/v3/analyses/3_reading_a_play/checks.csv

Plain python, one play at a time, from the saved types of every window."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

from itertools import groupby

import numpy as np
import pandas as pd

from . import check1_setup as S1, types3_make as K, types3_runs as X
from .common import load_config, out_dir
from .feat3_final import new_play, scaling
from .feat3_setup import COL
from .splits import load_splits


def plain(t):
    """[(type, first window, length)]"""
    O, i = [], 0
    for z, g in groupby(t): m = len(list(g)); O.append((z, i, m)); i += m
    return O


def average(U, num, den):
    """Players the same inside positions, positions the same, games and combine half each, with pandas."""
    D = U.assign(a=num, b=den); pos = U.sort_values("data", ascending=False).drop_duplicates("player").set_index("player").position; v = []
    for _, q in D.groupby("data"): p = q.groupby("player")[["a", "b"]].sum(); p = p[p.b > 0]; v.append((p.a / p.b).groupby(pos.reindex(p.index)).mean().mean())
    return 100 * np.mean(v)


def main():
    cfg = load_config(); base = K.where()[0]; od = base / "3_reading_a_play"; O = []; note = lambda c, bad, of, more="": (O.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more, flush=True)); rd = lambda f: pd.read_csv(od / f"{f}.csv")
    sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; R, L, B, V = map(rd, ("runs", "same_later", "noise", "cuts")); k0 = ["layer", "limit", "reading", "side"]; D = S1.load("plays"); D = D[~D.is_LB].reset_index(drop=True)
    P = S1.load("pieces"); big = 0.; bad = n = 0; badl = nl = 0; bigl = 0.; badv = nv = 0
    for l in K.LAYERS:
        W = pd.read_parquet(base / "setup" / f"windows_{l}.parquet"); W = W[~W.is_LB]; note(f"{l}: test players", (sp.reindex(W.player.unique()).fillna("test") == "test").sum(), W.player.nunique()); note(f"{l}: plays to mark", W[W.data == "games"].play.isin(mark).sum(), len(W)); G = list(W.groupby(["data", "play"], sort=False)); U = pd.DataFrame([(*k, g.player.iloc[0], g.position.iloc[0]) for k, g in G], columns=["data", "play", "player", "position"])
        for q in (.5, 1.):
            t = [g[f"sliding {q:g} type"].tolist() for _, g in G]; r = [plain(v) for v in t]; size = np.array([len(v) for v in t]); num = {"flicker, share of runs": [0] * len(t), "passing through, share of time": [0] * len(t), "time in runs of 8 or more": [sum(m for *_, m in v if m >= 8) for v in r]}
            for i, v in enumerate(r):
                for a, b, c in zip(v, v[1:], v[2:]):
                    if b[2] <= 2 and a[0] == c[0]: num["flicker, share of runs"][i] += 1
                    if b[2] <= 2 and a[0] != c[0]: num["passing through, share of time"][i] += b[2]
            for w, a in num.items(): e = abs(average(U, a, [len(v) for v in r] if "of runs" in w else size) - R[(R.layer == l) & (R.limit == q) & (R.reading == "sliding") & (R.side == "both") & (R.what == w)].value.iloc[0]); big = max(big, e); bad += e > 1e-6; n += 1
            e = abs(average(U, [len(v) for v in r], 1) / 100 - R[(R.layer == l) & (R.limit == q) & (R.reading == "sliding") & (R.side == "both") & (R.what == "runs per play")].value.iloc[0]); big = max(big, e); bad += e > 1e-6; n += 1
            # borders near a v1.0 cut
            cut = {k: g.first_frame.to_numpy() for k, g in P[(P.layer == l) & (P.piece > 1)].groupby(["data", "id"])}; a = [sum(any(abs(s + 1.5 - c) <= 2 for c in cut.get(k, ())) for _, s, _ in v[1:]) for (k, _), v in zip(G, r)]; e = abs(average(U, a, [len(v) - 1 for v in r]) - V[(V.layer == l) & (V.limit == q) & (V.reading == "sliding") & (V.side == "both") & (V.what == "borders near a cut, %")].value.iloc[0]); badv += e > 1e-6; nv += 1
        # the same type later: his own on all plays, luck on all other plays (not only 100) of a third of the plays
        q = .75; t = [g[f"sliding {q:g} type"].to_numpy() for _, g in G]; order = {(a, b): i for i, (a, b) in enumerate(zip(U.data, U.play))}; Dq = D.assign(at=[order[k] for k in zip(D.data, D.id)]).sort_values("at").reset_index(drop=True); ask = np.arange(0, len(t), 3); who, m, _ = S1.others(Dq, 0., rows=ask); res = L[(L.layer == l) & (L.limit == q) & (L["types from"] == "sliding") & (L.side == "both")].set_index("frames later")
        for lag in (4, 12):
            sa, lu, de = np.zeros(len(t)), np.zeros(len(t)), np.zeros(len(t))
            for i, w in zip(ask, who):
                N = len(t[i]) - lag
                if N <= 0 or len(w) < 5: continue
                M = np.full((len(w), N), -1)
                for a, j in enumerate(w): z = t[j][lag:lag + N]; M[a, :len(z)] = z
                ok = (M >= 0).sum(0) >= 5; de[i] = ok.sum(); sa[i] = (t[i][lag:][ok] == t[i][:N][ok]).sum(); lu[i] = ((M == t[i][:N]).sum(0) / np.maximum((M >= 0).sum(0), 1))[ok].sum()
            for v, c in ((sa, "same"), (lu, "luck")): e = abs(average(U, v, de) - res.at[lag, c]); bigl = max(bigl, e); badl += e > 1.5; nl += 1
    note("runs, flicker and passing through, averages", bad, n, f"largest difference {big:.1e}"); note("borders near a v1.0 cut", badv, nv); note("the same type 4 and 12 frames later and by luck, a third of the plays (within 1.5 points)", badl, nl, f"largest difference {bigl:.2f}")
    # noisy copies: types and borders of 60 plays again
    A, T, M, first, off, U = X.load(); Y = S1.load("noisy").set_index(["data", "id"]).sort_index(); sc = scaling(); rng = np.random.default_rng(4); bad = n = 0; pair_bad = 0
    for i in rng.choice(len(U), 60, replace=False):
        y = Y.loc[(U.data[i], U.play[i])]; N = new_play(y.k.to_numpy(), y.x_05.to_numpy(), y.y_05.to_numpy(), sc)
        for l in K.LAYERS:
            z = N[[COL[c] + " (prepared)" for c in K.LAYERS[l]]].to_numpy(float); C = M[l, "sliding", .75]; tn = np.array([0 if s else int(np.nanmean((C - v) ** 2, 1).argmin()) + 1 for s, v in zip(N.is_still, z)]); t = T[l]["sliding 0.75 type"].to_numpy()[off[i]:off[i + 1]]; a, b = ([s + 1.5 for _, s, _ in plain(v)[1:]] for v in (t, tn))
            hit = 0; left = sorted((abs(p - q), p, q) for p in a for q in b if abs(p - q) <= 2); u, w = set(), set()
            for _, p, q in left:
                if p not in u and q not in w: u.add(p); w.add(q); hit += 1
            X.seed(0); r = X.back(np.array(a, float), np.array([0, len(a)]), np.array(b, float), np.array([0, len(b)]), np.array([len(t)]), 1, 1)[0]; n += 1; pair_bad += abs(hit - r[1]) > 0 or r[0] != len(a) or r[3] != len(b)
    note("borders that come back after noise, 60 plays", pair_bad, n); w = ((L["frames later"] >= 9) & (L.side == "both")); note("saved averages that aren't numbers", int(L[w][["same", "luck"]].isna().sum().sum() + R.value.isna().sum() + B.value.isna().sum() + V.value.isna().sum()), len(L) + len(R) + len(B) + len(V)); pd.DataFrame(O).to_csv(od / "checks.csv", index=False); assert not any(o["wrong"] for o in O), "something differs"


if __name__ == "__main__":
    main()
