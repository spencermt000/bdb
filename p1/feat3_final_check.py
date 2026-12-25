"""v3.0 features, the final set and the last check, worked out again with separate code (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.feat3_final_check     -> out/reports/v3/features/final/check/checks.csv

The scores are worked out from the saved final table (not from the frames), one play at a time, with plain numpy and pandas."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .check1_setup_check import tracks
from .common import load_config, out_dir
from .feat3_final import new_play
from .splits import load_splits

SPEED, ANGLE = ["1", "7", "9", "36"], ["20", "34", "36", "53"]
LISTS = {"speed list": SPEED, "angle list": ANGLE, "both lists": [*SPEED, "20", "34", "53"]}
D = {}


def start(d): D.update(d)


def one(a):
    """How often a same-label partner is closer than a different-label one from a third player, for one play, from the saved table."""
    kind, test, row, me = a; Z, one_still = D["Z"], D["gap"][row]; step = 4 if kind == "back to back" else 1; cols = [D["cols"][k] for k in LISTS[row]]
    def windows(j): s, V = D["W"][Z.data[j], Z.id[j]]; q = slice(0, Z.use[j] - 4 + 1, step); return s[q], V[q][:, cols]
    s0, V0 = windows(me); G = []
    for j in D["rows"][test]:
        if Z.player[j] == Z.player[me] or 10 * min(Z.use[j], Z.use[me]) < 8 * max(Z.use[j], Z.use[me]): continue
        s, V = windows(j); m = min(len(s), len(s0)); d = (V[:m] - V0[:m]) ** 2; k = (~np.isnan(d)).sum(1); g = np.sqrt(np.nansum(d, 1) / np.maximum(k, 1)); g = np.where(s[:m] & s0[:m], 0, np.where(s[:m] | s0[:m], one_still, g)); G.append((Z.player[j], Z.label[j] == Z.label[me], round(float(g[(k > 0) | s[:m] | s0[:m]].mean()), 6)))
    G = pd.DataFrame(G, columns=["player", "same", "gap"]); s, d = ({p: v.gap.to_numpy() for p, v in G[G.same == w].groupby("player")} for w in (True, False)); return a, float(np.mean([(x[:, None] < y).mean() + (x[:, None] == y).mean() / 2 for p, x in s.items() for q, y in d.items() if p != q]))


def main():
    cfg = load_config(); d = out_dir(cfg, "reports", "v3", "features"); od = d / "final"; ck = od / "check"; C = []; note = lambda c, bad, of, more="": (C.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more, flush=True)); rng = np.random.default_rng(5)
    F, X = pd.read_parquet(od / "windows.parquet"), pd.read_parquet(d / "setup/windows.parquet"); sc = json.loads((od / "scaling.json").read_text())["features"]; name = {c.split()[0]: c for c in X.columns if c[0].isdigit()}
    # the table
    note("windows missing, there twice or in another order than step 0", abs(len(F) - len(X)) + (F[["play", "player", "first_frame", "shift", "is_still", "is_LB"]].to_numpy() != X[["id", "player", "first_frame", "shift", "is_still", "is_LB"]].to_numpy()).sum() + F.duplicated(["data", "play", "first_frame"]).sum() + (F.data != X.data).sum() + (F.position != X.position).sum() + (F.year_group != X.years).sum(), len(X))
    note("features and 58, 59, 60 other than step 0's", sum((~np.isclose(F[name[k]], X[name[k]], rtol=0, atol=0, equal_nan=True)).sum() for k in (*sc, "58", "59", "60")), 10 * len(X)); n19 = X[name["19"]]; note("19's side", ((F["19 side"].astype(str) == "right") != (n19 > 0)).sum() + ((F["19 side"].astype(str) == "left") != (n19 < 0)).sum(), len(X), f"{(F['19 side'] == 'none').sum():,} without a side")
    bad, big = 0, 0.
    for k, s in sc.items():
        v = X[name[k]].astype(float); u = v if s["how"] == "plain" else np.log(v.clip(lower=0) + s["floor"]) if s["how"] == "log" else np.where(v < 0, -1, 1) * (np.log(v.abs() + s["floor"]) - np.log(s["floor"])); u = (pd.Series(u).clip(s["low"], s["high"]) - (0 if s["how"].startswith("sign") else s["mean"])) / s["sd"]; e = (u - F[name[k] + " (prepared)"]).abs(); bad += ((e > 1e-5) | (u.isna() != F[name[k] + " (prepared)"].isna())).sum(); big = max(big, e.max())
    note("prepared values", bad, 7 * len(X), f"largest difference {big:.1e}"); m = ~F.is_still & ~F.is_LB; blank = {k: int(F.loc[m, name[k]].isna().sum()) for k in sc}; note("blank in a feature other than 7 and 53", sum(v for k, v in blank.items() if k not in ("7", "53")), len(X), f"without still windows and LB: 7 {blank['7']:,}, 53 {blank['53']:,}")
    P = F[["data", "play"]].drop_duplicates(); P = pd.concat([P[P.data == g].sample(30, random_state=2) for g in ("games", "combine")]).rename(columns={"play": "id"}); T = tracks(cfg, P); feats = [c for c in F.columns if c[0].isdigit() and c != "19 side"]; bad = n = 0; big = 0.
    for (g, i), v in T.items(): x, y, b = v[:3]; x, y = (np.asarray(q, np.float32).astype(float) for q in (x, y)); N = new_play(np.arange(len(x)) - b, x, y); O = F[(F.data == g) & (F.play == i)]; assert len(N) == len(O); e = np.abs(N[feats].to_numpy(float) - O[feats].to_numpy(float)); bad += (e > 1e-4).sum() + (np.isnan(N[feats].to_numpy(float)) != np.isnan(O[feats].to_numpy(float))).sum() + (N["19 side"].astype(str).to_numpy() != O["19 side"].astype(str).to_numpy()).sum() + (N.is_still.to_numpy() != O.is_still.to_numpy()).sum(); big = max(big, np.nanmax(e)); n += e.size
    note(f"new_play on the raw csv tracks of {len(T)} plays", bad, n, f"largest difference {big:.1e}")
    # the scores, from the saved table
    from .feat3_useful_run import choose
    Z, rows, _ = choose(False); w = np.load(ck / "work.npz"); prep = [name[k] + " (prepared)" for k in sc]; keys = list(sc); need = np.unique(np.concatenate([rows[t] for t in ("routes", "WR", "OL", "DB")])); M = pd.DataFrame({"data": Z.data[need], "play": Z.id[need]}); S = F.merge(M, on=["data", "play"])
    st, V = S.is_still.to_numpy(), S[prep].to_numpy(float); W = {k: (st[i], V[i]) for k, i in S.groupby(["data", "play"]).indices.items()}; gap = json.loads((ck / "still_gap.json").read_text()); A = []
    for kind in ("back to back", "sliding"):
        for t, L in (("routes", ["angle list"]), ("WR", LISTS), ("OL", LISTS), ("DB", LISTS)):
            for r in L: v = w[f"{kind}|{t}|{r}"]; A += [((kind, t, r, int(rows[t][i])), v[i]) for i in rng.choice(np.flatnonzero(np.isfinite(v)), 4, replace=False)]
    with Pool(9, start, ({"Z": Z, "W": W, "cols": {k: j for j, k in enumerate(keys)}, "gap": gap, "rows": rows},)) as pool: B = pool.map(one, [a for a, _ in A], chunksize=2)
    e = np.array([abs(b - v) for (_, b), (_, v) in zip(B, A)]); note(f"how often the same label is closer, {len(e)} plays and lists, from the final table", (e > 2e-3).sum(), len(e), f"largest difference {100 * e.max():.2f} points")
    res = pd.read_csv(ck / "results.csv"); bad = n = 0
    for f in w.files:
        kind, t, r = f.split("|"); v = pd.Series(w[f]); pl = Z.player.to_numpy()[rows[t]]; p = v.groupby(pl).mean(); p = p.groupby(pd.Series(Z.position.to_numpy()[rows[t]], pl)[lambda s: ~s.index.duplicated()].reindex(p.index).to_numpy()).mean() if t == "position" else p; bad += abs(100 * p.mean() - res[(res.kind == kind) & (res.check == "main") & (res.test == t) & (res.row == r) & (res.what == "closer")].value.iloc[0]) > 1e-3; n += 1
    note("averages over players (and positions)", bad, n); m = pd.read_csv(ck / "same_as_before.csv"); note("rows of step 4 that don't come out again", (m.difference > 1e-6).sum(), len(m), f"largest difference {m.difference.max():.1e}")
    q = F[(F["shift"] == 0) & ~F.is_still & ~F.is_LB]; wt = 1 / q.groupby(["data", "position"]).play.transform("size"); i, j = rng.choice(len(q), (2, 200_000), p=wt / wt.sum()); V = q[prep].to_numpy(float); off = []
    for r, L in LISTS.items(): c = [keys.index(k) for k in L]; g = np.sqrt(np.nanmean((V[i][:, c] - V[j][:, c]) ** 2, 1)).mean(); off.append(abs(g / gap[r] - 1))
    note("gap for one still window more than 1% off with other random pairs", sum(o > .01 for o in off), len(off), f"largest {100 * max(off):.2f}%")
    sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; note("test players", (sp.reindex(F.player.unique()).fillna("test") == "test").sum(), F.player.nunique()); note("plays to mark", F[F.data == "games"].play.isin(mark).sum(), len(F)); pd.DataFrame(C).to_csv(ck / "checks.csv", index=False); assert not any(c["wrong"] for c in C), "something differs"


if __name__ == "__main__":
    main()
