"""State models, a small first test on real WR and DB plays (LOG.md 2027-01-01). Trial types with numbers only, nothing is picked.

    .venv/bin/python -m p1.state_real first     times one fit of each kind, saves nothing but the plays
    .venv/bin/python -m p1.state_real           -> out/reports/state/3_real_small/

40 WR and 40 DB development players. Two fits: plain values on the plain frame, motion rule on the 7 phase 1 features."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import json
import pickle
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import state_dial as L, state_setup as S, state_steady as Y
from .common import load_config, out_dir

SEED, WHO, GAMES, K, DIAL, STARTS, SPLITS, ROUNDS, WORKERS = 20270102, 40, 20, 32, .1, 5, 5, 50, 8
FITS = {"1. values, plain frame": ("D", False), "2. motion rule, features": ("C", True)}
NEAR, DRAWS, SHORT = 2, 200, (3, 5, 8)                      # frames: 0.2 s; draws for luck; frames of a short stay
KINDS = ("hard brake", "hard speed-up", "sharp turn")


def where(): return out_dir(load_config(), "reports", "state", "3_real_small")


# ================================================================ plays
def choose(U):
    """U: all WR and DB development plays. -> rows of the plays that are used: 40 players per position, up to 20 game plays each, all combine reps."""
    rng = np.random.default_rng(SEED); O = []
    for p in S.POSITIONS:
        for w in np.sort(rng.choice(np.sort(U.player[U.position == p].unique()), WHO, replace=False)): i = np.flatnonzero(U.player == w); g = i[(U.data == "games").to_numpy()[i]]; O += [*(rng.choice(g, GAMES, replace=False) if len(g) > GAMES else g), *i[(U.data == "combine").to_numpy()[i]]]
    return np.sort(np.array(O, int))


def w_measure(t): return S.measure(*t)


def plays(pool):
    """Chosen, measured and saved."""
    U, tr = S.real(); i = choose(U); U = U.iloc[i].reset_index(drop=True)[["data", "play", "player", "position", "frames"]]; tr = [tr[j] for j in i]; M = pool.map(w_measure, tr, chunksize=20); scale = json.loads((L.made() / "scale.json").read_text()); X = [S.ready(m, scale, [SEED, 1, j]) for j, m in enumerate(M)]
    D = {"U": U, "D": [x["D"] for x in X], "C": [x["C"] for x in X], "see": [np.c_[m["D"][:, 0], m["see"]] for m in M], "labels": [m["labels"] for m in M], "xy": [(x[k >= 0], y[k >= 0]) for k, x, y in tr]}; (where() / "work" / "plays.pkl").write_bytes(pickle.dumps(D)); return D


@lru_cache(1)
def data(): return pickle.loads((where() / "work" / "plays.pkl").read_bytes())


def halves(U):
    """-> per split, for every play: half 0 or 1. Each half has 20 WR and 20 DB."""
    O = []
    for r in range(SPLITS):
        rng = np.random.default_rng([SEED, 2, r]); h = {}
        for p in S.POSITIONS: w = rng.permutation(np.sort(U.player[U.position == p].unique())); h |= {v: int(j >= len(w) // 2) for j, v in enumerate(w)}
        O.append(U.player.map(h).to_numpy())
    return O


# ================================================================ fits
def job(a):
    name, what, r, part = a; from . import state_ssm as A; t = time.time(); D = data(); which, rule = FITS[name]; X = D[which]; mine = np.arange(len(X)) if what == "start" else np.flatnonzero(halves(D["U"])[r] == part); seed = int(np.random.default_rng([SEED, 3, r, part, what == "half"]).integers(2 ** 31)); m, path = A.fit([X[i] for i in mine], K, False, (), seed, ROUNDS, DIAL, rule); m.observations.watch(X); s = A.score(m, X); Z = A.read(m, X); m.observations.watch([])
    return a, {"path": path, "total": s[mine].sum() + m.log_prior(), "read": [z.astype(np.int8) for z in Z], "model": m, "seconds": time.time() - t}


# ================================================================ rows
def events(U):
    """The saved events of analysis 2 in these plays. -> play (row of U), kind, main, middle of the event in rows of the model."""
    E = pd.read_parquet(out_dir(load_config(), "reports", "v3", "analyses", "2_what_fixed_misses") / "events.parquet")[["kind", "group", "data", "play", "first_frame"]]; E = E.merge(U.reset_index()[["index", "data", "play"]], on=["data", "play"]); return pd.DataFrame({"play": E["index"], "kind": E.kind, "main": E.group == "main", "at": E.first_frame + 2 - S.EDGE})


def lands(Z, E, seed=0):
    """Borders within 0.2 s of an event, and the other way round. A border between rows r - 1 and r is at r - 0.5. Luck: the borders of a play all moved by the same random number of rows, around the end. -> %, luck, % of events with a border, luck."""
    rng = np.random.default_rng(seed); ev = {p: g.to_numpy() for p, g in E.groupby("play")["at"]}; A = np.zeros((DRAWS + 1, 2)); nb = ne = 0
    for i, z in enumerate(Z):
        b, e = np.flatnonzero(np.diff(z)), ev.get(i, np.empty(0)); nb += len(b); ne += len(e)
        if not len(b) or not len(e): continue
        move = np.r_[0, rng.integers(0, len(z) - 1, DRAWS)]; c = (b + move[:, None]) % (len(z) - 1) + .5; near = np.abs(c[:, :, None] - e) <= NEAR; A[:, 0] += near.any(2).sum(1); A[:, 1] += near.any(1).sum(1)
    A = 100 * A / [nb, max(ne, 1)]; return A[0, 0], A[1:, 0].mean(), A[0, 1], A[1:, 1].mean()


def between(s, short):
    """s: stays. Short ones, shorter than the stay before and the one after. -> which."""
    n = s.length.to_numpy(); inner = (~s["first"] & ~s["last"]).to_numpy(); return inner & (n <= short) & (n < np.r_[0, n[:-1]]) & (n < np.r_[n[1:], 0])


def card(name, R, D):
    """-> numbers of one fit, one row per type, the chosen reading."""
    U, E = D["U"], events(D["U"]); best = max(range(STARTS), key=lambda r: R["start", r, 0]["total"]); Z = [z.astype(int) for z in R["start", best, 0]["read"]]; s = S.stays(Z); n = np.array(list(map(len, Z))); games = (U.data == "games").to_numpy(); wr = (U.position == "WR").to_numpy(); row = {"fit": name, "start read": best, "plays": len(Z), "frames": n.sum()}
    for side, q in (("", np.ones(len(Z), bool)), (", games", games), (", combine", ~games)): t = S.lengths_row(s[q[s.play]]); row |= {f"{c}{side}": t[c] for c in ("stays per play", "length, middle", "length, 10%", "length, 90%")} | {f"frames per play{side}": n[q].mean()}
    row |= {k: v for k, v in S.states_row(s, U.player.to_numpy()).items()}; H = [[[z.astype(int) for z in R["half", r, p]["read"]] for p in (0, 1)] for r in range(SPLITS)]; h = [S.same(a, b) for a, b in H]; o = [S.same(Z, R["start", r, 0]["read"]) for r in range(STARTS) if r != best]; row |= {"halves": np.mean(h), "halves, lowest": min(h), "halves, highest": max(h), "other start": np.mean(o), "other start, lowest": min(o)}
    for w, e in (("main", E[E.main]), ("all", E)):
        for k in ("any", *KINDS): q = e if k == "any" else e[e.kind == k]; row |= {f"{w}, {k}: {c}": v for c, v in zip(("borders", "borders, luck", "events", "events, luck"), lands(Z, q))} | {f"{w}, {k}: number": len(q)}
    for c in SHORT: b = between(s, c); row |= {f"short {c}: time, %": 100 * s.length[b].sum() / n.sum(), f"short {c}: stays, %": 100 * b.mean()}
    z = np.concatenate(Z); see = np.concatenate(D["see"]); g, p = np.repeat(games, n), np.repeat(wr, n); cnt = np.bincount(z, minlength=K); v = Y.votes(Z, H, K); t = pd.DataFrame({"fit": name, "type": np.arange(K) + 1, "time, %": 100 * cnt / cnt.sum(), "game time, %": 100 * np.bincount(z[g], minlength=K) / g.sum(), "combine time, %": 100 * np.bincount(z[~g], minlength=K) / (~g).sum(), "WR, %": 100 * np.bincount(z[p], minlength=K) / np.maximum(cnt, 1), "players": s.assign(who=U.player.to_numpy()[s.play]).groupby("state").who.nunique().reindex(range(K), fill_value=0).to_numpy(), "stays": np.bincount(s.state, minlength=K), "middle length": s.groupby("state").length.median().reindex(range(K)).to_numpy()})
    t["DB, %"] = 100 - t["WR, %"]
    for j, c in enumerate(("speed, yd/s", "speed change, yd/s per s", "turn, deg/s")): t[c] = np.bincount(z, see[:, j], K) / np.maximum(cnt, 1)
    t["found again"], t["found again, strict"] = v
    for u, c in (("loose", "found again"), ("strict", "found again, strict")):
        for m in (3, 5): row |= {f"{u}, {m} of 5": int((t[c] >= m).sum()), f"{u}, {m} of 5, time %": t["time, %"][t[c] >= m].sum()}
    return row, t, Z


def main():
    od = where(); (od / "work").mkdir(exist_ok=True); t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True)
    with Pool(WORKERS) as pool:
        D = plays(pool); say(f"{len(D['U']):,} plays, {sum(map(len, D['D'])):,} frames")
        if "first" in sys.argv: [say(f"{a[0]}: one fit {v['seconds']:.0f} s") for a, v in pool.imap_unordered(job, [(f, "start", 0, 0) for f in FITS])]; return
        G = {f: {} for f in FITS}; J = [(f, "start", r, 0) for f in FITS for r in range(STARTS)] + [(f, "half", r, p) for f in FITS for r in range(SPLITS) for p in (0, 1)]
        for a, v in pool.imap_unordered(job, J): G[a[0]][a[1:]] = v; say(f"{a[0]}, {a[1]} {a[2] + 1}{'ab'[a[3]] if a[1] == 'half' else ''}: {v['seconds']:.0f} s")
    (od / "work" / "fits.pkl").write_bytes(pickle.dumps(G)); O = [card(f, G[f], D) for f in FITS]; pd.DataFrame([o[0] for o in O]).to_csv(od / "numbers.csv", index=False); pd.concat([o[1] for o in O]).to_csv(od / "each_type.csv", index=False); D["U"].to_csv(od / "plays.csv", index=False); say("tables saved")


if __name__ == "__main__":
    main()
