"""Type lengths, step 1: the dial against the motion rule, on the made-up plays of E0 (docs/Phase 2 - Type lengths.md, LOG.md 2027-01-01). Trial types, nothing is picked.

    .venv/bin/python -m p1.state_dial sample FOLDER     60 plays a kind, 1 start, 1 split, written to FOLDER
    .venv/bin/python -m p1.state_dial                   -> out/reports/state/1_dial/

Four fits: states are values or motion rules, with the dial off or on. The made-up plays are only read."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import state_made as M, state_setup as S
from .common import load_config, out_dir

DIALS, SIZES, INPUTS, RULES = (0., .1, 1., 10., 100.), (16, 64), ("D", "C"), ("values", "motion rule")
STARTS, SPLITS, ROUNDS, WORKERS = 5, 5, 50, 10
NEAR, HALF, TIME, SEEN, STEADY = 3, .5, .01, 10, 75        # frames (0.3 s); share of a settled part or of a type; share of the time; plays; % of a type's frames
CELL = ["kind", "input", "rule", "dial", "types"]


def where():
    if "sample" in sys.argv: d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "state", "1_dial"), False


def made(): return out_dir(load_config(), "reports", "state", "0_made_up")


@lru_cache(3)
def data(kind, sample=False):
    """The saved plays of one kind. settled: per frame of the truth, None without states. Kinds added later (step 1b) come from state_steady."""
    if kind not in M.KINDS: from .state_steady import saved; return saved(kind, sample)
    D = dict(M.data(made(), kind)); D["settled"] = None if kind == "none" else [M.settled(kind, i, len(z) + 2 * S.EDGE)[0] for i, z in enumerate(D["truth"])]
    if sample: D["fit"], D["new"] = D["fit"][:48], D["new"][:12]
    return D


# ================================================================ fits
def job(a):
    """One fit, with the seed E0 used for the same start or half. -> its reading of every play, its scores and the model."""
    sample, kind, which, rule, dial, K, what, r, part = a; from . import state_ssm as A; t = time.time(); D = data(kind, sample); X = D["levels"]["as made"][which]; mine = D["fit"]
    if what == "half": mine = np.sort(np.random.default_rng([M.SEED, 4, r]).permutation(D["fit"])[part::2])
    seed = int(np.random.default_rng([M.SEED, 5, r, part, K, False]).integers(2 ** 31)); m, path = A.fit([X[i] for i in mine], K, False, (), seed, ROUNDS, dial, rule == RULES[1]); m.observations.watch(X); s = A.score(m, X); Z = [z.astype(np.int8) for z in A.read(m, X)]; m.observations.watch([])
    return a[1:], {"path": path, "score": s, "total": s[mine].sum() + m.log_prior(), "read": Z, "model": m, "seconds": time.time() - t}


def jobs(sample, starts, splits):
    J = [(sample, k, w, u, d, K, *x) for k in M.KINDS for w in INPUTS for u in RULES for d in DIALS for K in SIZES for x in [("start", r, 0) for r in range(starts)] + [("half", r, p) for r in range(splits) for p in (0, 1)]]
    return sorted(J, key=lambda j: -(j[5] ** 1.5) * (2 if j[3] == RULES[1] else 1) * (.5 if j[6] == "half" else 1))


# ================================================================ next to the truth
def per_frame(Z):
    """All plays one after the other. -> number of the stay of every frame, and the stays."""
    s = S.stays(Z); return np.repeat(np.arange(len(s)), s.length), s


def lengths_found(Z, T, ok):
    """One row per true stay that isn't cut off and has settled frames: true state, whole and settled length, and how long the found stay at the middle of the settled part is."""
    i, t = per_frame(T); j, f = per_frame(Z); q = np.concatenate(ok); n = np.bincount(i, q, len(t)).astype(int); at = np.flatnonzero(q); first = np.r_[0, np.cumsum(n)[:-1]]; use = (~t["first"] & ~t["last"]).to_numpy() & (n > 0); mid = at[(first + n // 2)[use]]
    return pd.DataFrame({"play": t.play[use].to_numpy(), "state": t.state[use].to_numpy(), "whole": t.length[use].to_numpy(), "settled": n[use], "found": f.length.to_numpy()[j[mid]]})


def too_long(Z, T, ok):
    """Found stays that hold at least half of the settled frames of two or more true stays. -> % of stays, % of time in them."""
    i, t = per_frame(T); j, f = per_frame(Z); q = np.concatenate(ok); n = np.bincount(i, q, len(t)); P, c = np.unique(np.c_[j[q], i[q]], axis=0, return_counts=True); held = np.bincount(P[:, 0][c >= HALF * n[P[:, 1]]], minlength=len(f)) >= 2; return 100 * held.mean(), 100 * f.length[held].sum() / f.length.sum()


def near(T):
    """Is a frame within 0.3 s of a true border?"""
    O = []
    for z in T: b = np.flatnonzero(np.diff(z)) + .5; O.append(np.abs(np.arange(len(z))[:, None] - b).min(1) < NEAR if len(b) else np.zeros(len(z), bool))
    return np.concatenate(O)


# ================================================================ which types would be kept
def again(A, B, K):
    """Is each type of A also a type of B? -> loosely (at least half of its frames are one type of B), strictly (that type's frames and its own overlap by half of all frames in either)."""
    a, b = np.concatenate(A).astype(int), np.concatenate(B).astype(int); J = np.bincount(a * K + b, minlength=K * K).reshape(K, K); n, m = J.sum(1), J.sum(0); return J.max(1) >= np.maximum(HALF * n, 1), (J >= np.maximum(HALF * (n[:, None] + m - J), 1)).any(1)


RULE = ("1% of the time", "10 plays", "other half", "other half, strict", "noise")


def types(Z, halves, noisy, new, K):
    """One row per type and what every keeping rule says. halves: (reading, reading) per split."""
    z, y, play = np.concatenate(Z).astype(int), np.concatenate(noisy), np.repeat(np.arange(len(Z)), list(map(len, Z))); n = np.bincount(z, minlength=K); seen = np.bincount(np.unique(z * len(Z) + play) // len(Z), minlength=K); stay = 100 * np.bincount(z, z == y, K) / np.maximum(n, 1); A = [Z[i] for i in new]; F = np.array([np.logical_and(*[np.array(again(A, [h[i] for i in new], K)) for h in two]) for two in halves]); most = F.sum(0) > len(halves) / 2
    return pd.DataFrame({"type": np.arange(K) + 1, "time": n / n.sum(), "plays": seen, "keeps, %": stay, RULE[0]: n >= TIME * n.sum(), RULE[1]: seen >= SEEN, RULE[2]: most[0], RULE[3]: most[1], RULE[4]: (stay >= STEADY) & (n > 0)})


def card(a):
    """All rows of one cell: one kind, input, rule, dial and number of types."""
    sample, key, R = a; from . import state_ssm as A; kind, which, _, _, K = key; D = data(kind, sample); use = np.sort(np.r_[D["fit"], D["new"]]); at = np.searchsorted(use, D["new"]); fa = np.searchsorted(use, D["fit"]); pick = lambda V, i: [V[j].astype(int) for j in i]
    st = {r: v for (w, r, _), v in R.items() if w == "start"}; best = max(st, key=lambda r: st[r]["total"]); B = st[best]; Z = pick(B["read"], use); n = np.array(list(map(len, Z))); s = S.stays(Z); own = S.own_length(s, M.SEED); new = D["new"]; row = dict(zip(CELL, key)) | {"start read": best, "new plays, per frame": B["score"][new].sum() / n[at].sum(), "last round still gains, per frame": (B["path"][-1] - B["path"][-6]) / n[fa].sum()}
    row |= S.lengths_row(s) | S.states_row(s, np.arange(len(Z))) | S.own_row(own); m = B["model"]; Y = {}
    for l in ("0.5x", "1x"): X = [D["levels"][l][which][i] for i in use]; m.observations.watch(X); Y[l] = A.read(m, X); m.observations.watch([]); b, u = S.borders_back(Z, Y[l]); row |= {f"keeps type at {l}, %": S.keeps(Z, Y[l]), f"borders back at {l}, %": b, f"borders back at {l}, luck": u}
    H = [[R["half", r, p]["read"] for p in (0, 1)] for r in sorted({r for w, r, _ in R if w == "half"})]; h = [S.same(pick(x, new), pick(y, new)) for x, y in H]; o = [S.same(pick(B["read"], new), pick(v["read"], new)) for r, v in st.items() if r != best]; row |= {"other half": np.mean(h) if h else np.nan, "other half, lowest": np.min(h) if h else np.nan, "other start": np.mean(o) if o else np.nan}
    t = types(Z, [[pick(x, use) for x in two] for two in H], Y["0.5x"], at, K) if H else pd.DataFrame()
    for c in RULE if H else (): row |= {f"kept, {c}": int(t[c].sum()), f"time in kept, {c}, %": 100 * t.time[t[c]].sum()}
    L = []
    if D["settled"] is not None:
        T, ok = pick(D["truth"], use), [D["settled"][i] for i in use]; f = lengths_found(Z, T, ok); row |= {"whole": f.whole.mean(), "settled": f.settled.mean(), "found": f.found.mean(), "found, middle": f.found.median(), "middle miss, whole": (f.found - f.whole).abs().median(), "middle miss, settled": (f.found - f.settled).abs().median()}; row["too long, %"], row["time in too long, %"] = too_long(Z, T, ok)
        L = [dict(zip(CELL, key)) | {"state": k + 1, "stays": len(g), **g[["whole", "settled", "found"]].mean(), "found, middle": g.found.median()} for k, g in f.groupby("state")]
        to = S.matched([Z[i] for i in fa], [T[i] for i in fa], K)[1]; g = to[np.concatenate([Z[i] for i in at])] == np.concatenate([T[i] for i in at]); c, q = near([T[i] for i in at]), np.concatenate([ok[i] for i in at]); row |= {"right, %": 100 * g.mean(), "right near borders, %": 100 * g[c].mean(), "right away from borders, %": 100 * g[~c].mean(), "right near borders, settled, %": 100 * g[c & q].mean(), "right near borders, changing, %": 100 * g[c & ~q].mean() if (c & ~q).any() else np.nan}
        b, u = S.borders_back(T, Z); d, v = S.borders_back(Z, T); row |= {"true borders found, %": b, "true borders found, luck": u, "found borders that are true, %": d, "found borders that are true, luck": v, "same as the truth": S.same([Z[i] for i in at], [T[i] for i in at])}
    return row, L, [dict(zip(CELL, key)) | v for v in t.to_dict("records")]


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); od, sample = where(); (od / "work").mkdir(exist_ok=True); J = jobs(sample, *((1, 1) if sample else (STARTS, SPLITS))); G, sec = {}, []
    with Pool(WORKERS) as pool:
        for i, (key, v) in enumerate(pool.imap_unordered(job, J), 1):
            G.setdefault(key[:5], {})[key[5:]] = v; sec.append((*key, v["seconds"]))
            if i % (len(J) // 20) == 0: say(f"{i} of {len(J)} fits")
        pd.DataFrame(sec, columns=[*CELL, "what", "r", "part", "seconds"]).to_csv(od / "seconds.csv", index=False); (od / "work" / "fits.pkl").write_bytes(pickle.dumps(G)); say("fits saved")
        out = sorted(pool.imap_unordered(card, [(sample, k, R) for k, R in G.items()]), key=lambda o: [M.KINDS.index(o[0]["kind"]), INPUTS.index(o[0]["input"]), o[0]["types"], RULES.index(o[0]["rule"]), o[0]["dial"]])
    for j, f in enumerate(("scorecard", "each_length", "each_type")): pd.DataFrame([o[0] for o in out] if not j else [l for o in out for l in o[j]]).to_csv(od / f"{f}.csv", index=False)
    say("tables saved")


if __name__ == "__main__":
    main()
