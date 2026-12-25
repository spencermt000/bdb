"""v3.0 features, step 0: every window of 4 moves (5 frames) with its features (CLAUDE_v3.0_features.md section 4, LOG.md 2026-12-24). The saved layers are only read.

    .venv/bin/python -m p1.feat3_setup sample FOLDER    every 40th play, written to FOLDER
    .venv/bin/python -m p1.feat3_setup                  -> out/reports/v3/features/setup/

Windows start at every frame. shift = first frame's remainder by 4: shift 0 is back to back, all four together are sliding."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import check1_setup as S, fixed4 as F, fixed4v3 as E, speedshared as H
from .common import load_config, out_dir, raw
from .splits import load_splits

M, KG, HOLD = F.M, 0.45359237, 3
SLOW, SHORT, TURNED, TURN, EFFORT, RANGE, BENT = .5, .2, 5., 2., 1., .2, .01    # the blank lines: yd/s, yd, deg, deg, yd/s2, yd/s, share
KEY = ["data", "id"]
FEATURES = (                                                # name (with its number), unit, how, blank when
    ("1 average speed", "yd/s", "average of the 5 speeds", ""),
    ("2 start speed", "yd/s", "first speed", ""),
    ("3 end speed", "yd/s", "last speed", ""),
    ("4 highest speed", "yd/s", "largest of the 5", ""),
    ("5 lowest speed", "yd/s", "smallest of the 5", ""),
    ("6 distance run", "yd", "the 4 steps added up", ""),
    ("7 % of his top speed in that play", "%", "1 / the highest speed he held for 3 frames in a row in that play", "that top speed under 0.5 yd/s"),
    ("8 share standing still", "share", "share of the 5 frames under 0.5 yd/s", ""),
    ("9 net speed change", "yd/s", "3 - 2", ""),
    ("10 speed change as %", "%", "9 / 2", "2 under 0.5 yd/s"),
    ("11 speed range", "yd/s", "4 - 5", ""),
    ("12 speed variation", "share", "spread of the 5 speeds / their average", ""),
    ("13 total speed change", "yd/s", "sizes of the 4 speed changes added up", ""),
    ("14 hardest speed-up", "yd/s²", "largest forward acceleration, 0 if he never speeds up", ""),
    ("15 hardest brake", "yd/s²", "largest slowing down as a plus number, 0 if he never slows", ""),
    ("16 dip or burst", "yd/s", "how far the speed goes above both ends (+) or below both ends (-), the larger one", ""),
    ("17 first half against second half", "yd/s", "speed change in the first 2 moves - in the last 2", ""),
    ("18 jerk", "yd/s³", "change of the forward acceleration from move to move (root mean square)", ""),
    ("19 net turn, left or right", "deg", "the 4 turns added up, + = clockwise", ""),
    ("20 net turn, size only", "deg", "19 without its side", ""),
    ("21 total turning", "deg", "sizes of the 4 turns added up", ""),
    ("22 sharpest single turn", "deg", "largest size of the 4 turns", ""),
    ("23 turn per yard", "deg/yd", "20 / 6", "6 under 0.2 yd"),
    ("24 tightening or opening up", "deg", "size of the turn in the last 2 moves - in the first 2", ""),
    ("25 switches between left and right", "count", "how often the side changes, only turns of 2 degrees or more", ""),
    ("26 one clean turn or a wiggle", "share", "20 / 21", "21 under 5 degrees"),
    ("27 bulge", "share", "farthest from the straight line / 6", "6 under 0.2 yd"),
    ("28 straight-line distance", "yd", "first to last point", ""),
    ("29 straight-line / distance run", "share", "28 / 6", "6 under 0.2 yd"),
    ("32 where the path bends most", "share", "yards run to the point farthest from the straight line / 6", "27 blank or under 0.01"),
    ("34 average sideways acceleration", "yd/s²", "average size over the 4 moves", ""),
    ("35 peak sideways acceleration", "yd/s²", "largest size", ""),
    ("36 average total acceleration", "yd/s²", "forward and sideways together, average over the 4 moves", ""),
    ("37 peak total acceleration", "yd/s²", "the largest of those 4", ""),
    ("38 share of the effort that is turning", "share", "sideways sizes / (sideways + forward sizes)", "36 under 1 yd/s²"),
    ("39 speed lost per degree turned", "yd/s per deg", "speed lost (0 if he got faster) / 21", "21 under 5 degrees"),
    ("40 momentum", "kg yd/s", "1 x body weight", "no weight"),
    ("41a power, without weight", "yd²/s³", "speed x forward acceleration, the move where its size is largest, with its sign", ""),
    ("41b power, with weight", "kg yd²/s³", "41a x body weight", "no weight"),
    ("42 when he brakes hardest", "move", "which of the 4 moves", "15 under 1 yd/s²"),
    ("43 when he turns sharpest", "move", "which of the 4 moves", "22 under 2 degrees"),
    ("44 when he's slowest", "frame", "which of the 5 frames", "11 under 0.2 yd/s"),
    ("53 away from or back toward his start", "share", "change in his distance from the start / 6", "6 under 0.2 yd"),
    ("59 distance already run", "yd", "yards run before the window", ""),
    ("60 distance from where he started", "yd", "straight line from his first frame to the window's first frame", ""),
    ("66 wobble", "yd", "raw to smoothed points (root mean square)", ""),
    ("58 time since the start", "s", "from the snap or the start of the rep. Not one of the 45", ""))
NAMES = [f[0] for f in FEATURES]
COL = {n.split()[0]: n for n in NAMES}                      # "27" -> "27 bulge"
EXTRA = ("top speed in the play", "bulge before blanks")


# ================================================================ the features
def held(s):
    """Highest speed held for 3 frames in a row."""
    return np.min([s[i:len(s) - HOLD + 1 + i] for i in range(HOLD)], axis=0).max() if len(s) >= HOLD else np.nan


def first_largest(v):
    """Column of the largest number, the first one if two are equal (float error aside)."""
    return (v >= v.max(1, keepdims=True) - 1e-9).argmax(1)


def switches(t):
    """How often the side changes, turns under 2 degrees skipped. windows x 4 -> windows."""
    last, n = np.zeros(len(t)), np.zeros(len(t), int)
    for c in t.T:
        g = np.where(np.abs(c) >= TURN, np.sign(c), 0); n += g * last < 0; last = np.where(g != 0, g, last)
    return n


def measure(f, r, kg):
    """One play from its start on. f: frames x 4 (smoothed x, y, speed, direction), r: raw x, y of the same frames, kg: body weight.
    -> first frame of every window, windows x 47 features in the order of NAMES, windows x 2 extra numbers."""
    first = np.arange(max(len(f) - M, 0)); no = np.zeros((len(first), len(NAMES)))
    if not len(first): return first, no, np.zeros((0, 2))
    P = f[first[:, None] + np.arange(M + 1)]; p, s = P[:, :, :2], P[:, :, 2]; t, a, b = F.values(P); R = F.features(P); old = dict(zip(F.NAMES, R.T)); top = held(f[:, 2])
    step = np.hypot(*np.diff(p, axis=1).transpose(2, 0, 1)); far = step.sum(1); at = np.c_[np.zeros(len(P)), np.cumsum(step, 1)]; line = p[:, -1] - p[:, 0]; L = np.hypot(*line.T); u = np.clip(((p - p[:, :1]) * line[:, None]).sum(2) / np.where(L > 1e-12, L ** 2, 1)[:, None], 0, 1); off = np.hypot(*(p - p[:, :1] - u[:, :, None] * line[:, None]).transpose(2, 0, 1))
    avg, total, turn = s.mean(1), np.hypot(a, b), np.abs(t); net, d = t.sum(1), s[:, -1] - s[:, 0]; up, dn = E.turning_back(s); mid = (s[:, 1:] + s[:, :-1]) / 2; pw = mid * a; rows = np.arange(len(P)); pw = pw[rows, first_largest(np.abs(pw))]; brake = np.maximum(-a, 0); side, ahead = np.abs(b).sum(1), np.abs(a).sum(1)
    away = np.hypot(*(f[:, :2] - f[0, :2]).T); run = np.r_[0, np.cumsum(np.hypot(*np.diff(f[:, :2], axis=0).T))]; raw_off = ((r - f[:, :2]) ** 2).sum(1); wob = np.sqrt(raw_off[first[:, None] + np.arange(M + 1)].mean(1))
    div = lambda v, w, ok: np.where(ok, v / np.where(ok, w, 1), np.nan); go, bent, size = far >= SHORT, turn.sum(1) >= TURNED, np.abs(net); bulge = np.where(go, old["bulge"], np.nan); only = lambda v, ok: np.where(ok, v, np.nan)
    V = {"1": avg, "2": s[:, 0], "3": s[:, -1], "4": s.max(1), "5": s.min(1), "6": far, "7": div(100 * avg, top, np.full(len(P), top >= SLOW)), "8": (s < SLOW).mean(1), "9": d, "10": div(100 * d, s[:, 0], s[:, 0] >= SLOW), "11": old["speed range"], "12": old["speed variation"], "13": np.abs(np.diff(s, axis=1)).sum(1),
         "14": np.maximum(a, 0).max(1), "15": brake.max(1), "16": np.where(up >= dn, up, -dn), "17": (s[:, 2] - s[:, 0]) - (s[:, 4] - s[:, 2]), "18": np.sqrt(((np.diff(a, axis=1) * F.FS) ** 2).mean(1)), "19": net, "20": size, "21": turn.sum(1), "22": turn.max(1), "23": div(size, far, go), "24": np.abs(t[:, 2:].sum(1)) - np.abs(t[:, :2].sum(1)), "25": switches(t), "26": div(size, turn.sum(1), bent),
         "27": bulge, "28": L, "29": div(L, far, go), "32": only(div(at[rows, first_largest(off)], far, go), bulge >= BENT), "34": side / M, "35": old["sideways acceleration"], "36": total.mean(1), "37": total.max(1), "38": div(side, side + ahead, total.mean(1) >= EFFORT), "39": div(np.maximum(-d, 0), turn.sum(1), bent), "40": avg * kg, "41a": pw, "41b": pw * kg,
         "42": only(first_largest(brake) + 1., brake.max(1) >= EFFORT), "43": only(first_largest(turn) + 1., turn.max(1) >= TURN), "44": only(first_largest(-s) + 1., old["speed range"] >= RANGE), "53": div(away[first + M] - away[first], far, go), "59": run[first], "60": away[first], "66": wob, "58": first / F.FS}
    return first, np.stack([V[n.split()[0]] for n in NAMES], 1).astype(float), np.c_[np.full(len(P), top), old["bulge"]]


def play(k, x, y, kg):
    """One play from raw x and y (10 per second, k = frames since the snap)."""
    return measure(F.frames(k, x, y), np.c_[x, y][np.asarray(k) >= 0], kg)


# ================================================================ for steps 1 to 4
def load(kind="back", used=True):
    """kind: "back" (back to back) or "sliding". used: without still windows and LB, with a `weight` (positions equal, games and combine half each)."""
    assert kind in ("back", "sliding"); X = pd.read_parquet(out_dir(load_config(), "reports", "v3", "features", "setup") / "windows.parquet", filters=[("shift", "==", 0)] if kind == "back" else None)
    return weighted(X) if used else X


def weighted(X):
    X = X[~X.is_still & ~X.is_LB].reset_index(drop=True); return X.assign(weight=H.weights(X.position.to_numpy(str), (X.data == "combine").to_numpy(int)))


def body_weight(cfg):
    """Player -> kg, from the combine results (pounds)."""
    z = pd.read_csv(raw(cfg, "combine_results.csv"), usecols=["nfl_id", "combine_weight"]); assert z.nfl_id.is_unique; return z.set_index("nfl_id").combine_weight * KG


# ================================================================ making it
def w_play(a):
    d, i, k, x, y, kg = a; first, V, X = play(k, x, y, kg); W = play(k, -x, y, kg)[1]; side = NAMES.index(COL["19"]); W[:, side] *= -1
    return d, i, first, V, X, ~np.isclose(V, W, rtol=1e-7, atol=1e-7, equal_nan=True)


def tracks(cfg, D):
    """Raw x and y of every play, as saved by the phase 1 check -> jobs."""
    kg = body_weight(cfg).reindex(D.player); assert kg.notna().all(), f"{D.player[kg.isna().to_numpy()].nunique()} players have no body weight"
    Z = pd.read_parquet(out_dir(cfg, "reports", "phase1_check", "setup") / "noisy.parquet", columns=[*KEY, "k", "x", "y"]); g = Z.groupby(KEY, sort=False).indices; k, x, y = (Z[c].to_numpy() for c in "kxy"); out = []
    for d, i, w in zip(D.data, D.id, kg): q = g[d, i]; assert (np.diff(k[q]) == 1).all(); out.append((d, i, k[q], x[q], y[q], w))
    return out


def blank_rule(X):
    """Where section 4.2 says blank, from the other columns."""
    c = lambda n: X[COL[n]]; short = c("6") < SHORT; no = c("21") < TURNED; return {"7": X[EXTRA[0]] < SLOW, "10": c("2") < SLOW, "23": short, "26": no, "27": short, "29": short, "32": short | (X[EXTRA[1]] < BENT), "38": c("36") < EFFORT, "39": no, "42": c("15") < EFFORT, "43": c("22") < TURN, "44": c("11") < RANGE, "53": short}


def links(X):
    """The features that are other features by definition: name, largest difference where neither is blank."""
    c = lambda n: X[COL[n]]; L = {"9 = 3 - 2": (c("9"), c("3") - c("2")), "10 = 9 / 2": (c("10") / 100, c("9") / c("2")), "11 = 4 - 5": (c("11"), c("4") - c("5")), "20 = size of 19": (c("20"), c("19").abs()), "23 = 20 / 6": (c("23"), c("20") / c("6")), "26 = 20 / 21": (c("26"), c("20") / c("21")), "29 = 28 / 6": (c("29"), c("28") / c("6"))}
    return {k: (a.notna() & ~np.isclose(a, b, rtol=1e-9, atol=1e-9)).sum() for k, (a, b) in L.items()}


SAVED = {"1": "average_speed", "6": "distance_yd", "9": "net_speed_change", "11": "speed_range", "12": "speed_variation", "19": "signed_net_turn", "20": "net_turn", "27": "bulge", "35": "sideways_acceleration"}


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); sample = "sample" in sys.argv; od = Path(sys.argv[sys.argv.index("sample") + 1]) if sample else out_dir(cfg, "reports", "v3", "features", "setup"); od.mkdir(parents=True, exist_ok=True); C = []
    def note(n, bad, of, more=""): C.append({"check": n, "wrong": int(bad), "of": int(of), "note": more}); say(f"{'ok ' if not bad else 'BAD'} {n}: {bad:,} of {of:,} {more}")
    D = S.load("plays"); D = D[::40].reset_index(drop=True) if sample else D; jobs = tracks(cfg, D); say(f"{len(D):,} plays")
    with Pool(9) as pool: out = pool.map(w_play, jobs, chunksize=50)
    say("every play measured"); n = [len(o[2]) for o in out]; X = pd.DataFrame(np.concatenate([o[3] for o in out]), columns=NAMES); X[list(EXTRA)] = np.concatenate([o[4] for o in out]); who = np.repeat(np.arange(len(D)), n); first = np.concatenate([o[2] for o in out])
    info = D[[*KEY, "player", "position", "years", "fold", "is_LB"]].iloc[who].reset_index(drop=True); X = pd.concat([info.assign(first_frame=first, shift=first % M, is_still=X[COL["8"]] == 1), X], axis=1)
    # the windows
    want = [sum(len(F.starts(f, s)[0]) for f in D.frames) for s in range(M)]; note("windows per start other than fixed4's grid moved 0 to 3 frames", sum(abs(int((X["shift"] == s).sum()) - w) for s, w in enumerate(want)), len(X)); ok = all(np.array_equal(np.sort(np.concatenate([F.starts(f, s)[0] for s in range(M)])), o[2]) for f, o in zip(D.frames, out)); note("a possible start that is missing or there twice", int(not ok), len(D), "plays")
    # features
    B = pd.read_parquet(cfg["paths"]["out"] / "reports/layers/fixed4_v1_final/pieces.parquet", columns=[*KEY, "first_frame", "is_still", *SAVED.values()]); B = B.merge(D[KEY], on=KEY); m = X[X["shift"] == 0].merge(B, on=[*KEY, "first_frame"], how="outer", indicator=True, suffixes=("", "_saved")); note("back-to-back windows that aren't layer 4's pieces", (m._merge != "both").sum(), len(m)); note("still marks other than layer 4's", (m.is_still.astype(bool) != m.is_still_saved.astype(bool)).sum(), len(m))
    for c, o in SAVED.items(): note(f"{COL[c]} differs from layer 4's saved one", (~np.isclose(m[EXTRA[1] if c == "27" else COL[c]].astype(float), m[o].astype(float), rtol=1e-6, atol=1e-6)).sum(), len(m))
    for k, v in links(X).items(): note(f"exact link {k}", v, len(X))
    rule = blank_rule(X)
    for c in NAMES: q = rule.get(c.split()[0], pd.Series(False, X.index)); note(f"{c}: blank where it shouldn't be, or not blank where it should", (X[c].isna() != q).sum(), len(X), f"{int(q.sum()):,} blank")
    note("infinite values", np.isinf(X[NAMES].to_numpy()).sum(), X[NAMES].size)
    mir = np.concatenate([o[5] for o in out]); half = X[COL["22"]].to_numpy() > 180 - 1e-6; j = NAMES.index(COL["19"]); tied = mir[:, j] & half; mir[tied, j] = False; bad = {c: int(v) for c, v in zip(NAMES, mir.sum(0)) if v}; note("mirrored plays: numbers that differ (19 with its sign changed)", mir.sum(), mir.size, str(bad) if bad else f"{int(tied.sum())} more are ties: an exact half turn has no side ({int(half.sum())} windows have one)")
    if mir.any(): print(X[mir.any(1)][[*KEY, "first_frame", "is_still", *NAMES]].assign(columns=[[NAMES[j] for j in np.flatnonzero(r)] for r in mir[mir.any(1)]]).head(20).to_string())
    # who is in it
    sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; note("test players, or players in no split", (sp.reindex(X.player.unique()).fillna("test") == "test").sum(), X.player.nunique()); note("marked plays", X[X.data == "games"].id.isin(mark).sum(), len(mark)); note("LB without the mark", (X.is_LB != (X.position == "LB")).sum(), len(X)); note("players without a body weight", body_weight(cfg).reindex(D.player.unique()).isna().sum(), D.player.nunique())
    pd.DataFrame(C).to_csv(od / "checks.csv", index=False)
    # tables
    O = []
    for kind, q in (("back to back", X[X["shift"] == 0]), ("sliding", X)):
        q = q.assign(low=q[COL["7"]].isna(), low_used=q[COL["7"]].isna() & ~q.is_still); z = pd.concat([q, q[~q.is_LB].assign(position="all without LB")]); z = z.groupby(["data", "position"]).agg(plays=("id", "nunique"), players=("player", "nunique"), windows=("id", "size"), still=("is_still", "sum"), blank_7=("low", "sum"), blank_7_not_still=("low_used", "sum")).reset_index(); O.append(z.assign(kind=kind))
        low = q[q.low]; O[-1]["plays_blank_7"] = [low[(low.data == r.data) & ((low.position == r.position) | ((r.position == "all without LB") & ~low.is_LB))].id.nunique() for r in O[-1].itertuples()]
    pd.concat(O).to_csv(od / "counts.csv", index=False); O = []
    for kind, q in (("back to back", X[X["shift"] == 0]), ("sliding", X)):
        q = weighted(q); w = q.weight.to_numpy(); c = (q.data == "combine").to_numpy()
        for f in NAMES: b = q[f].isna().to_numpy(); v = q[f].to_numpy(); O.append({"kind": kind, "feature": f, "blank_games": 100 * w[b & ~c].sum() / w[~c].sum(), "blank_combine": 100 * w[b & c].sum() / w[c].sum(), "blank": 100 * w[b].sum() / w.sum(), **{f"{n} {p}": F.quantile(v[g & ~b], w[g & ~b], p / 100) for n, g in (("games", ~c), ("combine", c)) for p in (5, 50, 95)}})
    pd.DataFrame(O).to_csv(od / "spread.csv", index=False); pd.DataFrame(FEATURES, columns=["feature", "unit", "how", "blank when"]).to_csv(od / "features.csv", index=False); X = X.drop(columns=EXTRA[1]); f = X.columns[X.dtypes == float]; X = X.astype({**{c: "float32" for c in f}, **{c: "int16" for c in ("first_frame", "shift", "fold")}}); X.to_parquet(od / "windows.parquet", index=False, compression="zstd"); say(f"saved {len(X):,} windows, {(od / 'windows.parquet').stat().st_size / 1e6:.0f} MB"); assert not any(c["wrong"] for c in C), "a check failed"


if __name__ == "__main__":
    main()
