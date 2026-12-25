"""v3.0 features: the final set, and one last check of the two lists (CLAUDE_v3.0_features.md sections 1 and 8, LOG.md 2026-12-24). Everything saved before is only read.

    .venv/bin/python -m p1.feat3_final save               the final set -> out/reports/v3/features/final/windows.parquet, scaling.json
    .venv/bin/python -m p1.feat3_final lost               what is lost -> final/check/lost.csv
    .venv/bin/python -m p1.feat3_final sample FOLDER      the scores, a quarter of the players, few draws
    .venv/bin/python -m p1.feat3_final                    the scores -> final/check/

    from p1.feat3_final import load, new_play             the saved set, or the same columns for a new play"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from . import check1_setup as K, cutnoise, feat3_adds as A3, feat3_related as R3, feat3_setup as S3, feat3_useful as U, feat3_useful_run as R, fixed4 as F, fixed4an as A, fixed4an_run as N, fixed4seq as Q, fixed4seq_run as S, fixed4v3 as E, pathneeded as W
from .common import load_config, out_dir

LAYERS = {"speed": ("1", "7", "9", "36"), "angle": ("20", "34", "36", "53")}
FINAL = tuple(dict.fromkeys(LAYERS["speed"] + LAYERS["angle"])); BESIDE = ("58", "59", "60"); SIDE = "19 side"
NEW, OLD = {"speed list": LAYERS["speed"], "angle list": LAYERS["angle"], "both lists": FINAL}, {f"{k}, step 4": U.rows()[k] for k in U.MAIN}
ROWS = {**NEW, **OLD}; KINDS = {"back to back": F.M, "sliding": 1}; REFS = (U.SIX, U.AVG); POS = R.POS
PREPARED = " (prepared)"


def folder(*more): return out_dir(load_config(), "reports", "v3", "features", "final", *more)


# ================================================================ the final set
def side(net): return np.where(net > 0, "right", np.where(net < 0, "left", "none"))


def prepared(V, scale):
    """windows x the 7 features as they are -> prepared. Blank stays blank."""
    return np.stack([U.scaled(np.asarray(V[:, j], float), scale[k]) for j, k in enumerate(FINAL)], 1)


def new_prep():
    """V3_PREP=new: 9 and 20 prepared as the user decided on 2026-12-25. Off by default. An environment variable, so workers see it too."""
    v = os.environ.get("V3_PREP", ""); assert v in ("", "new"), v; return v == "new"


def scaling(new=None):
    """Feature number -> how it is prepared (as saved)."""
    return json.loads((folder() / ("scaling_milder_squeeze.json" if (new_prep() if new is None else new) else "scaling.json")).read_text())["features"]


def columns(X, scale):
    """The feature columns of the final table from step 0's columns."""
    V = X[[S3.COL[k] for k in FINAL]].to_numpy(float); P = prepared(V, scale); f = lambda v: np.asarray(v, np.float32)
    return pd.DataFrame({**{S3.COL[k]: f(V[:, j]) for j, k in enumerate(FINAL)}, **{S3.COL[k] + PREPARED: f(P[:, j]) for j, k in enumerate(FINAL)}, SIDE: pd.Categorical(side(X[S3.COL["19"]].to_numpy()), ["left", "none", "right"]), **{S3.COL[k]: f(X[S3.COL[k]]) for k in BESIDE}}, index=X.index)


def new_play(k, x, y, scale=None):
    """Raw x and y of one whole play (10 per second, k = frames since the snap or the start of the rep) -> one row per window with the final columns. Back to back = shift 0."""
    first, V, _ = S3.play(k, x, y, 1.); X = pd.DataFrame(V, columns=S3.NAMES); return pd.concat([pd.DataFrame({"first_frame": first, "shift": first % F.M, "is_still": X[S3.COL["8"]] == 1}), columns(X, scale or scaling())], axis=1)


def load(kind="back to back", used=True):
    """The saved set. used: without still windows and LB."""
    X = pd.read_parquet(folder() / "windows.parquet", filters=[("shift", "==", 0)] if kind == "back to back" else None)
    if new_prep(): P = prepared(X[[S3.COL[k] for k in FINAL]].to_numpy(float), scaling()).astype(np.float32); X = X.assign(**{S3.COL[k] + PREPARED: P[:, j] for j, k in enumerate(FINAL)})
    return X[~X.is_still & ~X.is_LB].reset_index(drop=True) if used else X


def save_set():
    t0 = time.time(); od = folder(); s = json.loads((out_dir(load_config(), "reports", "v3", "features", "step4") / "scaling.json").read_text()); s = dict(zip(s["features"], s["scale"])); scale = {k: {"name": S3.COL[k], "layers": [l for l, v in LAYERS.items() if k in v], **s[k]} for k in FINAL}
    (od / "scaling.json").write_text(json.dumps({"how": {"plain": "u = value", "log": "u = log(value + floor)", "sign x log": "u = sign(value) x log(1 + |value| / floor)", "then": "cut u off at low and high, take off mean (not for sign x log, where 0 stays 0), divide by sd. Blank stays blank"}, "set on": "back-to-back windows without still and LB, positions equal, games and combine half each", "layers": LAYERS, "features": scale}, indent=1))
    X = pd.read_parquet(out_dir(load_config(), "reports", "v3", "features", "setup") / "windows.parquet"); O = pd.concat([X[["data", "id", "player", "position", "years", "first_frame", "shift", "is_still", "is_LB"]].rename(columns={"years": "year_group", "id": "play"}), columns(X, scale)], axis=1); O.to_parquet(od / "windows.parquet", index=False, compression="zstd"); print(f"{len(O):,} windows, {O.shape[1]} columns, {(od / 'windows.parquet').stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f} s"); print(O.head(3).T.to_string())


# ================================================================ what is lost
def lost():
    import tempfile
    t0 = time.time(); ix = R3.NAMES.index; sets = {k: tuple(ix(S3.COL[q]) for q in v) for k, v in NEW.items()}; targets = [ix(c) for c in R3.LIST]; O = []
    with tempfile.TemporaryDirectory() as tmp:
        T, _ = A3.shared(S3.load("back"), tmp, "back", A3.LEARN)
        with Pool(10, A3.start, (tmp,)) as pool: M = A3.Models(pool); M.need([("back", c, L, s, "trees") for L in sets.values() for c in targets if c not in L for s in (0, 1)])
    for l, L in sets.items():
        for c in targets:
            for g in A3.SIDES: O.append({"list": l, "feature": R3.NAMES[c], "in_list": c in L, "side": g, **{f"seed_{s + 1}": 1. if c in L else A3.share(M.done["back", c, L, s, "trees"], T[c], g) for s in (0, 1)}})
    pd.DataFrame(O).to_csv(folder("check") / "lost.csv", index=False); print(f"what is lost: {len(M.done)} models of 5 folds, {time.time() - t0:.0f} s")


# ================================================================ the scores
def strings(Z, out, version, step, scale, ref, b18):
    """Every play as a string of windows, one every `step` frames. As step 4's `windows`, for any step."""
    f = [o[version if version in o else "whole"] for o in out]; use = Z.use.to_numpy(); n = (use - F.M) // step + 1; at = np.repeat(np.arange(len(Z)), n); off = np.r_[0, np.cumsum(n)][:-1]; first = step * (np.arange(n.sum()) - off[at]); start = np.r_[0, np.cumsum([len(v) for _, v in f])][:-1]; V = np.concatenate([v for _, v in f])[start[at] + first]; fr = np.concatenate([q for q, _ in f]); fo = np.r_[0, np.cumsum(use + 1)][:-1]; P = fr[(fo[at] + first)[:, None] + np.arange(F.M + 1)]
    X = np.stack([U.scaled(V[:, j], s) for j, s in enumerate(scale)], 1); t, b, _, _ = N.typed(P, ref); return {"off": off, "n": n, "still": (P[:, :, 2] < F.SLOW).all(1), "X": X, "type": t.astype(np.int64), "speed18": np.digitize(b["average_speed"], b18).astype(np.int64), "six": F.stretched(E.scaled(F.features(P), b["net_speed_change"], ref[0], ref[1]), E.weights("E"))[:, E.columns("E")]}


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); sample = "sample" in sys.argv; od = Path(sys.argv[sys.argv.index("sample") + 1]) if sample else folder("check"); od.mkdir(parents=True, exist_ok=True); rep = cfg["paths"]["out"] / "reports/layers"; ref = N.references(rep / "fixed4", rep / "fixed4_v3"); Z, tests, L = R.choose(sample); full = R.choose(False)[1] if sample else tests; draws = 40 if sample else R.DRAWS; numba.set_num_threads(10)
    Y = K.load("noisy"); Y = Y if isinstance(Y, pd.DataFrame) else Y[0]; k, x, y = (Y[c].to_numpy() for c in "kxy"); g = Y.groupby(["data", "id"], sort=False).indices; J = [(k[q], x[q], y[q], u, d == "games") for d, i, u in zip(Z.data, Z.id, Z.use) for q in (g[d, i],)]
    with Pool(9) as pool: out = pool.map(R.w_play, J, chunksize=60)
    say(f"{len(J):,} plays measured"); s4 = json.loads((out_dir(cfg, "reports", "v3", "features", "step4") / "scaling.json").read_text()); assert tuple(s4["features"]) == U.USED; T = dict(np.load(rep / "fixed4_sequences/work/gap_tables.npz")); b18 = pd.read_csv(rep / "fixed4_sequences/tables/speed_groups.csv")["from"].to_numpy()[1:]; sets = {(v, c): strings(Z, out, v, m, s4["scale"], ref, b18) for v in ("whole", "cut") for c, m in KINDS.items()}
    X0 = S3.load("back"); w0 = X0.weight.to_numpy(); V0 = X0[[S3.COL[q] for q in FINAL]].to_numpy(float); V0 = prepared(V0, dict(zip(s4["features"], s4["scale"]))); C = {r: s4["gap with one still window"][r.split(",")[0]] if r in OLD else U.random_gap(V0[:, [FINAL.index(q) for q in v]], w0) for r, v in ROWS.items()}; say("strings of windows"); player, position, use_ = Z.player.to_numpy(), Z.position.to_numpy(str), Z.use.to_numpy(); memo, rows, sizes, one = {}, [], [], {}
    def counts(test, pl):
        """Step 4's redraws of players."""
        g = "position" if test.startswith("position") else test
        if g not in memo:
            a = np.unique(L.player[L.group == "games"]) if g == "routes" else np.unique(L.player[L.group == g]) if g in POS else np.unique(player[np.concatenate([v for q, v in full.items() if q.startswith("position")])]); q = pd.Series(position, player)[lambda s: ~s.index.duplicated()].reindex(a).to_numpy(str) if g == "position" else np.zeros(len(a), int); memo[g] = a, A.redraws(q, draws, seed=S.SEED).T
        a, M = memo[g]; return M[np.searchsorted(a, pl)].astype(float)
    def run(test, check, kind, seed=None):
        ps = test.startswith("position"); p = sets["cut" if ps else "whole", kind]; I = tests[test]; I = I if seed is None else np.sort(np.random.default_rng([seed, len(I)]).permutation(I)[:round(R.PART * len(I))]); lab = np.unique(position[I] if ps else Z.label.to_numpy(str)[I], return_inverse=True)[1]; pn, pl = np.unique(player[I], return_inverse=True); ok = Q.similar(use_[I]) & (pl[:, None] != pl[None]); use = Q.scored(ok, lab, pl); sizes.append({"kind": kind, "check": check, "test": test, "plays": int(use.sum()), "players": len(np.unique(pl[use]))})
        if use.sum() < 20: return
        cnt = counts(test, pn); cnt = cnt if check == "main" else cnt[:, :1]; pos = position[I]; mean = (lambda z: W.positions_equal(z[use], pl[use], pos[use], cnt)) if ps else (lambda z: Q.per_player(z[use], pl[use], cnt)); a = (p["off"][I], p["n"][I]); no = np.zeros((1, 0))
        for r in (*ROWS, *REFS):
            if r in ROWS: D = U.plays_apart(*a, p["still"], np.ascontiguousarray(p["X"][:, [U.USED.index(z) for z in ROWS[r]]]), C[r], ok, U.STRICT)
            else: c, X = ("type", p["six"]) if r == U.SIX else ("speed18", no); D = Q.gaps(*a, p[c], X, *a, p[c], X, T[c], ok, Q.STRICT)
            assert not np.isnan(D[ok]).any(); z = Q.checks(D, lab, ok, use, pl, cnt); rows.extend({"kind": kind, "check": check, "test": test, "row": r, "what": n, "draws": mean(z[j])} for j, n in enumerate(("closer", "ten")))
            if r == "speed list": rows.append({"kind": kind, "check": check, "test": test, "row": "chance", "what": "ten", "draws": mean(z[2])})
            if check == "main" and r in ROWS: one[f"{kind}|{test}|{r}"] = np.where(use, z[0][:, 0], np.nan)
    for kind in KINDS:
        for t in R.MAINS:
            run(t, "main", kind)
            for i in (0, 1): run(f"position, pick {i + 2}" if t == "position" else t, f"seed {i + 1}", kind, None if t == "position" else R.SEEDS[i])
        say(kind)
    V, O = finish(rows); V.to_csv(od / "results.csv", index=False); O.to_csv(od / "differences.csv", index=False); pd.DataFrame(sizes).to_csv(od / "sizes.csv", index=False); np.savez_compressed(od / "work.npz", **one); (od / "still_gap.json").write_text(json.dumps(C, indent=1))
    old = pd.read_csv(out_dir(cfg, "reports", "v3", "features", "step4") / "results.csv"); m = V[(V.kind == "back to back") & (V.row.isin([*OLD, *REFS, "chance"]))].assign(row=lambda q: q.row.str.replace(", step 4", "")).merge(old, on=["check", "test", "what", "row"], suffixes=("", "_old")); d = np.nanmax(np.abs(m[["value", "low", "high"]].to_numpy() - m[["value_old", "low_old", "high_old"]].to_numpy())); m.assign(difference=(m.value - m.value_old).abs()).to_csv(od / "same_as_before.csv", index=False); say(f"{len(m)} rows of step 4 made again, largest difference {d:.1e}"); assert sample or d < 1e-6
    print(V[(V.check == "main") & V.test.isin(["routes", "drills", "position"])].pivot_table(index=["kind", "row"], columns=["what", "test"], values="value", sort=False).round(1).to_string())


DIFFS = [(r, f"{r}, step 4") for r in NEW] + [(r, q) for r in NEW for q in REFS] + [("both lists", "speed list"), ("both lists", "angle list")]


def finish(rows):
    """'drills' = the six positions averaged. Values, differences between rows, and sliding against back to back, on the same draws."""
    B = {}
    for r in rows:
        if r["test"] in POS: B.setdefault((r["kind"], r["check"], r["row"], r["what"]), []).append(r)
    rows = [{**r, "test": "position" if r["test"].startswith("position") else r["test"]} for r in rows] + [{**v[0], "test": "drills", "draws": np.mean([r["draws"] for r in v], 0)} for v in B.values()]; X = {(r["kind"], r["check"], r["test"], r["what"], r["row"]): 100 * r["draws"] for r in rows}; e = lambda v: {"low": np.nanquantile(v[1:], .025), "high": np.nanquantile(v[1:], .975)} if len(v) > 1 else {"low": np.nan, "high": np.nan}; names = ("kind", "check", "test", "what")
    V = pd.DataFrame([{**dict(zip(names, k)), "row": k[4], "value": v[0], **e(v)} for k, v in X.items()]); O = []
    for k in dict.fromkeys(q[:4] for q in X):
        for a, b in DIFFS:
            if (*k, a) in X and (*k, b) in X: v = X[(*k, a)] - X[(*k, b)]; O.append({**dict(zip(names, k)), "a": a, "b": b, "diff": v[0], **e(v)})
    for (kd, *k), v in X.items():
        if kd == "sliding" and ("back to back", *k) in X: u = v - X[("back to back", *k)]; O.append({"kind": "sliding against back to back", **dict(zip(names[1:], k[:3])), "a": k[3], "b": k[3], "diff": u[0], **e(u)})
    return V, pd.DataFrame(O)


if __name__ == "__main__":
    save_set() if "save" in sys.argv else lost() if "lost" in sys.argv else main()
