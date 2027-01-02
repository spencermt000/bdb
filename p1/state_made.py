"""State models, E0: made-up plays with a known answer (CLAUDE_state_models.md section 5, LOG.md 2027-01-01). Trial types, nothing is picked.

    .venv/bin/python -m p1.state_made sample FOLDER     60 plays a kind, 2 starts, written to FOLDER
    .venv/bin/python -m p1.state_made                   -> out/reports/state/0_made_up/

Three kinds: 8 states with lengths of their own, the same states with coin lengths, and no states at all."""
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
from scipy.linalg import toeplitz
from scipy.special import ndtr, ndtri

from . import cutnoise as N, fixed4 as F, state_setup as S, turncut as T
from .angle import direction, turn_rate
from .common import load_config, out_dir
from .speed import speed_accel

SEED, KINDS, LEVELS = 20270101, ("lengths", "coin", "none"), {"as made": 0., "0.5x": .5, "1x": 1.}
SPEED, TURN, USUAL = np.array([.2, 2.5, 2.5, 5, 5, 5, 8, 8]), np.array([0., 0, 200, 0, 60, 150, 0, 45]), np.array([16, 8, 6, 12, 20, 5, 25, 10])
WOBBLE, WIDE, RAMP, SHARE, SHORTEST, LAGS = .3, .1, 1., .2, 20, 60      # yd/s and share of the turn, per stay; yd/s per frame; spread of a length; frames; frames
PLAYS, NEW, ROUNDS, STARTS, SPLITS, WORKERS, EVERY = 1000, 200, 50, 5, 5, 10, 4
SIZES = {True: (8, 16), False: (4, 8, 16, 32, 64)}; CORE = (8, 16)


def where():
    if "sample" in sys.argv: d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "state", "0_made_up"), False


# ================================================================ what real plays are like
def w_real(t):
    k, x, y = t; m = S.measure(k, x, y); s, _ = speed_accel(x, y); q = np.asarray(k) >= 0; return m, s[q], np.nan_to_num(turn_rate(direction(x, y)))[q]


def spread(s, t, w):
    """s, t: speed and turn (deg/s, with side) of every frame of every play, w: weight of each play's frames. -> what the wander needs: speeds at 401 heights, sizes of turn at 401 heights in 20 groups of speed, and how alike frames are 0 to LAGS apart."""
    S_, T_, u = np.concatenate(s), np.concatenate(t), np.repeat(w, list(map(len, s))); h = np.linspace(0, 1, 401); cdf = lambda v, c: (lambda o: (np.cumsum(c[o]) - c[o] / 2)[np.argsort(o)] / c.sum())(np.argsort(v, kind="stable")); q = lambda v, c: np.interp(h, np.sort(cdf(v, c)), np.sort(v))
    a = cdf(S_, u); g = np.minimum((a * 20).astype(int), 19); b = np.zeros(len(a)); QT = []
    for j in range(20): i = g == j; b[i] = cdf(np.abs(T_[i]), u[i]); QT.append(q(np.abs(T_[i]), u[i]))
    za, zb = ndtri(a), np.sign(T_) * ndtri((1 + b) / 2); o = S.offsets(s); alike = []
    for z in (za, zb):
        r = []
        for l in range(LAGS + 1): P = [((z[i:j - l] - z[i + l:j]) ** 2).sum() * c for i, j, c in zip(o[:-1], o[1:], w) if j - i > l]; n = sum((j - i - l) * c for i, j, c in zip(o[:-1], o[1:], w) if j - i > l); r.append(1 - sum(P) / n / 2)          # from the differences, so that frame to frame change is right
        alike.append(np.array(r))
    return {"speed": q(S_, u), "turn": np.array(QT), "alike": np.array(alike)}


# ================================================================ making plays
@lru_cache
def order():
    """Chance of the next state: two favorites for every state (40 and 30%), the other five share the rest."""
    rng = np.random.default_rng([SEED, 1]); P = np.zeros((8, 8))
    for i in range(8): j = rng.permutation([k for k in range(8) if k != i]); P[i, j] = [.4, .3, *[.06] * 5]
    return P


def chain(rng, n, coin):
    """True state of every frame. The play starts somewhere inside a stay."""
    z, L, k = [], [], rng.integers(8); skip = int(rng.integers(60, 100))
    while sum(L) < n + skip: m = int(rng.geometric(1 / USUAL[k])) if coin else max(2, int(round(rng.normal(USUAL[k], SHARE * USUAL[k])))); z.append(k); L.append(m); k = rng.choice(8, p=order()[k])
    return np.repeat(z, L)[skip:skip + n], np.repeat(np.arange(len(z)), L)[skip:skip + n]


def by_states(rng, n, coin):
    """-> speed, turn per second, true state, per frame."""
    z, stay = chain(rng, n, coin); m = stay.max() + 1; to = np.maximum(SPEED[z] + np.where(z == 0, .1, WOBBLE) * rng.normal(size=m)[stay], .05); w = TURN[z] * (1 + WIDE * rng.normal(size=m)[stay]) * rng.choice((-1, 1), m)[stay]; s = to.copy()
    for i in range(1, n): s[i] = s[i - 1] + np.clip(to[i] - s[i - 1], -RAMP, RAMP)
    return s, w, z


def settled(kind, i, n):
    """Play i made again. -> for every frame of its truth: is the speed settled, so the same as in the frame before? In the other frames it is still on its way to the level of the stay. n: frames of the whole play."""
    s, _, z = by_states(np.random.default_rng([SEED, 2, KINDS.index(kind), i]), n, kind == "coin"); return np.r_[True, np.abs(np.diff(s)) < 1e-9][S.EDGE:n - S.EDGE], z[S.EDGE:n - S.EDGE]


@lru_cache
def roots(n, key):
    out = []
    for r in np.array(key): c = np.zeros(n); m = min(n, len(r)); c[:m] = r[:m] * np.minimum(1, 2 - 2 * np.arange(m) / len(r)); v, E = np.linalg.eigh(toeplitz(c)); A = E * np.sqrt(np.maximum(v, 0)); out.append(A / np.sqrt((A ** 2).sum(1))[:, None])
    return out


def wander(rng, n, W):
    """No states: speed and turn drift smoothly, as spread out and as slow as in real plays."""
    A, B = roots(n, tuple(map(tuple, W["alike"]))); a, b = ndtr(A @ rng.normal(size=n)), B @ rng.normal(size=n); h = np.linspace(0, 1, 401); s = np.interp(a, h, W["speed"]); g = np.clip(a * 20 - .5, 0, 19); lo = np.minimum(g.astype(int), 18); f = g - lo; u = 2 * ndtr(np.abs(b)) - 1; t = np.array([(1 - c) * np.interp(x, h, W["turn"][j]) + c * np.interp(x, h, W["turn"][j + 1]) for x, j, c in zip(u, lo, f)]); return s, np.sign(b) * t, np.full(n, -1)


def make(a):
    """One made-up play -> its frames, the truth, and its measured numbers at every noise level. The play itself already has 0.5x tracking noise, like a real one; the copies get more on top."""
    kind, i, n, W, nm = a; rng = np.random.default_rng([SEED, 2, KINDS.index(kind), i]); s, w, z = wander(rng, n, W) if kind == "none" else by_states(rng, n, kind == "coin"); k, x, y = T.positions(s, np.cumsum(w) / 10, rng.uniform(0, 360)); x, y = N.add_tracking_noise(x, y, nm, .5, rng); O = {}
    for l, v in LEVELS.items(): r = np.random.default_rng([SEED, 3, KINDS.index(kind), i]); xx, yy = N.add_tracking_noise(x, y, nm, v, r) if v else (x, y); O[l] = S.measure(k, xx, yy)
    return {"n": n, "truth": z[S.EDGE:n - S.EDGE], "x": x[k >= 0], "y": y[k >= 0], "levels": O}


# ================================================================ fits
def data(od, kind):
    """The inputs of every play of a kind, kept in every worker."""
    return _data(str(od), kind)


@lru_cache(3)
def _data(od, kind): return pickle.loads((Path(od) / "work" / f"{kind}.pkl").read_bytes())


def job(a):
    """One fit. what: "start" (all fitted plays), "half" (one half), "fourth" (every 4th frame). -> its score per play, its reading of every play, and the model."""
    od, kind, which, lengths, K, what, r, part = a; from . import state_ssm as A; t = time.time(); D = data(od, kind); X = D["levels"]["as made"][which]; fit = D["fit"]; lab = S.labels_of(which)
    if what == "half": o = np.random.default_rng([SEED, 4, r]).permutation(fit); mine = np.sort(o[part::2])
    else: mine = fit
    cut = (lambda x: x[::EVERY].copy()) if what == "fourth" else (lambda x: x); Y = [cut(x) for x in X]; seed = int(np.random.default_rng([SEED, 5, r, part, K, lengths]).integers(2 ** 31)); m, path = A.fit([Y[i] for i in mine], K, lengths, lab, seed, ROUNDS); return a[1:], {"path": path, "score": A.score(m, Y), "read": A.read(m, Y), "model": m, "seconds": time.time() - t}


def noisy(a):
    """The chosen fit reads the noisy copies."""
    od, key, m = a; from . import state_ssm as A; return key, {l: A.read(m, data(od, key[0])["levels"][l][key[1]]) for l in ("0.5x", "1x")}


def jobs(od, starts, splits):
    J = []
    for k in KINDS:
        for w in S.INPUTS:
            for l, sizes in SIZES.items():
                for K in sizes:
                    J += [(od, k, w, l, K, "start", r, 0) for r in range(starts)]
                    if K in CORE: J += [(od, k, w, l, K, "half", r, p) for r in range(splits) for p in (0, 1)] + [(od, k, w, l, K, "fourth", 0, 0)]
    return sorted(J, key=lambda j: -(j[4] * (12 if j[3] else 1)) ** 2 * (.5 if j[5] == "half" else .25 if j[5] == "fourth" else 1))


# ================================================================ the scorecard of one fit
def curve(m):
    """The length curve inside a fitted model. -> average and spread of every state's stays."""
    if hasattr(m.transitions, "rs"): r, p = m.transitions.rs, m.transitions.ps; return 1 + r * p / (1 - p), np.sqrt(r * p) / (1 - p)
    q = np.minimum(np.diag(m.transitions.transition_matrix), 1 - 1e-9); return 1 / (1 - q), np.sqrt(q) / (1 - q)


def card(a):
    """All rows for one kind, input, model and number of states. R: its fits by (what, r, part), Y: the noisy readings of the chosen one."""
    od, key, R, Y = a; kind, which, lengths, K = key; D = data(od, kind); fit, new = D["fit"], D["new"]; st = {r: v for (w, r, _), v in R.items() if w == "start"}; best = max(st, key=lambda r: st[r]["score"][fit].sum()); B = st[best]; Z = B["read"]; pick = lambda V, i: [V[j] for j in i]; n = np.array(list(map(len, Z))); see = D["see"]; s = S.stays(Z); own = S.own_length(s, SEED); row = {"kind": kind, "input": which, "model": "durations" if lengths else "plain", "states": K, "start read": best}
    row |= S.lengths_row(s) | S.states_row(s, np.arange(len(Z))) | S.own_row(own) | {"new plays, per frame": B["score"][new].sum() / n[new].sum(), "fitted plays, per frame": B["score"][fit].sum() / n[fit].sum()}
    row |= dict(zip(("rebuild speed change, %", "rebuild turn, %"), S.rebuild(pick(Z, fit), pick(see, fit), pick(Z, new), pick(see, new))))
    for l, V in Y.items(): b, u = S.borders_back(Z, V); row |= {f"keeps state at {l}, %": S.keeps(Z, V), f"borders back at {l}, %": b, f"borders back at {l}, luck": u}
    o = [S.same(pick(Z, new), pick(v["read"], new)) for r, v in st.items() if r != best]; row |= {"other start": np.mean(o), "other start, lowest": np.min(o), "last round still gains, per frame": (B["path"][-1] - B["path"][-6]) / n[fit].sum()}; row["follows, %"], row["follows, random order"] = S.follows(s)
    if K in CORE:
        h = [S.same(pick(R["half", r, 0]["read"], new), pick(R["half", r, 1]["read"], new)) for r in sorted({r for w, r, _ in R if w == "half"})]; q = R["fourth", 0, 0]["read"]; f = S.stays(q); g = S.own_row(S.own_length(f, SEED)); e, d = S.follows(f); row |= {"other half": np.mean(h), "other half, lowest": np.min(h), "every 4th frame: same states": S.same(pick(q, new), [z[::EVERY] for z in pick(Z, new)]), "every 4th frame: spread against a coin": g["spread against a coin"], "every 4th frame: time in states with own length, %": g["time in states with own length, %"], "every 4th frame: follows, %": e, "every 4th frame: follows, random order": d, "every 4th frame: middle length, frames": EVERY * f.length.median()}
    mean, sd = curve(B["model"]); L = []
    for v in own.to_dict("records"): L.append({"kind": kind, "input": which, "model": row["model"], "states": K, **v, "average in the model": mean[v["state"]], "spread in the model": sd[v["state"]]})
    if kind != "none":
        tr = D["truth"]; one, many = S.matched(pick(Z, fit), pick(tr, fit), K); f, u = S.borders_back(tr, Z); g, v = S.borders_back(Z, tr); row |= {"frames right, one to one, %": S.right(pick(Z, new), pick(tr, new), one), "frames right, closest true state, %": S.right(pick(Z, new), pick(tr, new), many), "same as the truth": S.same(pick(Z, new), pick(tr, new)), "true borders found, %": f, "true borders found, luck": u, "found borders that are true, %": g, "found borders that are true, luck": v}
        for l in L: l["true state"] = one[l["state"]] + 1; l["closest true state"] = many[l["state"]] + 1
    return row, L, (key, best)


def types_row(D, kind):
    """The same rebuild with the phase 1 sliding types: speed change from the speed type, turn from the angle type."""
    f, n = D["fit"], D["new"]; O = {"kind": kind}
    for j, (c, w) in enumerate((("rebuild speed change, %", 0), ("rebuild turn, %", 1))): lab = [d[:, w] for d in D["labels"]]; O[c] = S.rebuild([lab[i] for i in f], [D["see"][i] for i in f], [lab[i] for i in n], [D["see"][i] for i in n])[j]
    return O


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); od, sample = where(); (od / "work").mkdir(exist_ok=True); plays, new, starts, splits = (60, 12, 2, 1) if sample else (PLAYS, NEW, STARTS, SPLITS); nm = N.noise_model(load_config()); U, tr = S.real(); w = S.equal_groups(U); use = slice(None, None, 10 if sample else 1)
    with Pool(WORKERS) as pool:
        R = pool.map(w_real, tr[use], chunksize=50); say(f"{len(R):,} real plays measured"); scale = S.scaling([r[0] for r in R], w[use]); W = spread([r[1] for r in R], [r[2] for r in R], w[use]); (od / "scale.json").write_text(json.dumps(scale, indent=1)); np.savez(od / "real_spread.npz", **W)
        g = (U.data + U.position).to_numpy(str); long = U.frames.to_numpy() >= SHORTEST; names = np.unique(g); rng = np.random.default_rng([SEED, 6]); n = [int(U.frames[rng.choice(np.flatnonzero((g == names[i % 4]) & long))]) for i in range(plays)]; check = []
        for kind in KINDS:
            M = pool.map(make, [(kind, i, m, W, nm) for i, m in enumerate(n)], chunksize=10); at = np.random.default_rng([SEED, 7]).permutation(plays); L = {l: [S.ready(m["levels"][l], scale, [SEED, 8, i, j]) for i, m in enumerate(M)] for j, l in enumerate(LEVELS)}; base = [m["levels"]["as made"] for m in M]
            (od / "work" / f"{kind}.pkl").write_bytes(pickle.dumps({"levels": {l: {c: [v[c] for v in q] for c in S.INPUTS} for l, q in L.items()}, "truth": [m["truth"] for m in M], "see": [b["see"] for b in base], "labels": [b["labels"] for b in base], "xy": [(m["x"], m["y"]) for m in M], "fit": np.sort(at[new:]), "new": np.sort(at[:new])}))
            X = np.concatenate([b["D"] for b in base]); check += [{"what": kind, "number": c, **{f"{p}%": np.quantile(X[:, j], p / 100) for p in (5, 25, 50, 75, 95)}} for j, c in enumerate(("speed", "speed change", "log turn"))]
        X = np.concatenate([r[0]["D"] for r in R]); u = np.repeat(w[use], [len(r[0]["D"]) for r in R]); check += [{"what": "real", "number": c, **{f"{p}%": F.quantile(X[:, j], u, p / 100) for p in (5, 25, 50, 75, 95)}} for j, c in enumerate(("speed", "speed change", "log turn"))]; pd.DataFrame(check).to_csv(od / "spread_check.csv", index=False); say("made-up plays ready")
        J = jobs(od, starts, splits); G, sec = {}, []
        for i, (key, v) in enumerate(pool.imap_unordered(job, J), 1):
            G.setdefault(key[:4], {})[key[4:]] = v; sec.append((*key, v["seconds"]))
            if i % max(len(J) // 20, 1) == 0: say(f"{i} of {len(J)} fits")
        pd.DataFrame(sec, columns=["kind", "input", "durations", "states", "what", "r", "part", "seconds"]).to_csv(od / "seconds.csv", index=False); (od / "work" / "fits.pkl").write_bytes(pickle.dumps(G)); score(od, G, pool, say)


def score(od, G, pool, say):
    """The tables, from the fits."""
    best = {}
    for key, R in G.items(): fit = data(od, key[0])["fit"]; best[key] = max((r for w, r, _ in R if w == "start"), key=lambda r: R["start", r, 0]["score"][fit].sum())
    Y = dict(pool.imap_unordered(noisy, [(od, key, G[key]["start", b, 0]["model"]) for key, b in best.items()])); say("noisy copies read"); out = pool.map(card, [(od, key, R, Y[key]) for key, R in G.items()], chunksize=1); k = ["kind", "input", "model", "states"]; order_ = lambda d: d.assign(a=d.kind.map(KINDS.index)).sort_values(["a", "input", "model", "states"], ascending=[True, True, False, True], kind="stable").drop(columns="a")
    order_(pd.DataFrame([o[0] for o in out])).to_csv(od / "scorecard.csv", index=False); order_(pd.DataFrame([l for o in out for l in o[1]])).to_csv(od / "each_state.csv", index=False); Q = []
    for key, R in G.items():
        if not key[2]: continue
        D = data(od, key[0]); i = D["new"]; n = np.array([len(z) for z in D["truth"]])[i]; a, b = R["start", best[key], 0]["score"][i], G[key[0], key[1], False, key[3]]["start", best[key[0], key[1], False, key[3]], 0]["score"][i]; c = np.random.default_rng([SEED, 9]).multinomial(len(i), np.full(len(i), 1 / len(i)), 1000); z = (c @ (a - b)) / (c @ n); Q.append(dict(zip(k, (key[0], key[1], "durations - plain", key[3]))) | {"per frame": (a - b).sum() / n.sum(), "low": np.quantile(z, .025), "high": np.quantile(z, .975)})
    order_(pd.DataFrame(Q)).to_csv(od / "new_plays_difference.csv", index=False); pd.DataFrame([types_row(data(od, k), k) for k in KINDS]).to_csv(od / "phase_1_types.csv", index=False); T_ = []
    for kind in KINDS[:2]:
        s = S.stays(data(od, kind)["truth"]); o = S.own_length(s, SEED); T_ += [{"kind": kind, **v, "usual": USUAL[v["state"]], "speed": SPEED[v["state"]], "turn": TURN[v["state"]]} for v in o.to_dict("records")]; a, b = S.follows(s); T_[-1] |= {"follows, %": a, "follows, random order": b}
    pd.DataFrame(T_).to_csv(od / "truth.csv", index=False); (od / "work" / "noisy.pkl").write_bytes(pickle.dumps(Y)); say("tables saved")


if __name__ == "__main__":
    main()
