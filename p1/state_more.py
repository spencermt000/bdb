"""State models on the 80 real players again: more starts and all four combinations (LOG.md 2027-01-01). Nothing is picked.

    .venv/bin/python -m p1.state_more           -> out/reports/state/4_real_more/   (goes on where it stopped)
    .venv/bin/python -m p1.state_more check     -> checks.csv next to the tables

Plays, halves and rows are those of state_real."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import state_real as R, state_setup as S
from .common import load_config, out_dir

FITS = {**R.FITS, "3. values, features": ("C", False), "4. motion rule, plain frame": ("D", True)}
STARTS, HALF, DRAWS, LIMIT, WORKERS = 20, 4, 200, 30 * 60, 8


def where(): return out_dir(load_config(), "reports", "state", "4_real_more")


def jobs():
    """(fit, start or half, split, half, start), in rounds: every fit gets its next starts before any gets more."""
    O = []
    for q in range(STARTS): O += [(f, "start", 0, 0, q) for f in FITS] + ([(f, "half", r, p, q) for f in FITS for r in range(R.SPLITS) for p in (0, 1)] if q < HALF else [])
    return O


def seed(a):
    """The seeds of state_real where it had the same fit."""
    _, what, r, p, q = a; k = [R.SEED, 3, q, 0, False] if what == "start" else [R.SEED, 3, r, p, True] + ([q] if q else []); return int(np.random.default_rng(k).integers(2 ** 31))


def job(a):
    from . import state_ssm as A
    name, what, r, part, _ = a; t = time.time(); D = R.data(); which, rule = FITS[name]; X = D[which]; mine = np.arange(len(X)) if what == "start" else np.flatnonzero(R.halves(D["U"])[r] == part); m, path = A.fit([X[i] for i in mine], R.K, False, (), seed(a), R.ROUNDS, R.DIAL, rule); m.observations.watch(X); s = A.score(m, X); Z = A.read(m, X); m.observations.watch([])
    return a, {"path": path, "total": s[mine].sum() + m.log_prior(), "read": [z.astype(np.int8) for z in Z], "seconds": time.time() - t}


def name_of(a): return f"{a[0][0]}_{a[1]}_{a[2]}{a[3]}_{a[4]:02d}.pkl"


def old():
    """The fits of state_real, under the names used here."""
    G = pickle.loads((R.where() / "work" / "fits.pkl").read_bytes()); return {(f, w, 0, 0, r) if w == "start" else (f, w, r, p, 0): {k: x for k, x in v.items() if k != "model"} for f in G for (w, r, p), v in G[f].items()}


def best_of(total, same_, n, two=None, same_two=None, draws=DRAWS, rng=None):
    """Agreement of the best of n starts with the best of n others. One group: two separate sets of n from it. Two groups (the halves): n from each."""
    rng = rng or np.random.default_rng(0); O = []
    for _ in range(draws):
        if two is None: i = rng.permutation(len(total)); a, b = i[:n], i[n:2 * n]; O.append(same_[a[np.argmax(total[a])], b[np.argmax(total[b])]])
        else: a, b = rng.permutation(len(total))[:n], rng.permutation(len(two))[:n]; O.append(same_two[a[np.argmax(total[a])], b[np.argmax(two[b])]])
    return np.array(O)


def w_same(a): return S.same(*a)


def tables(od, G, pool):
    D = R.data(); R.STARTS = STARTS; O, T, B, L, full = [], [], [], [], {}
    for f in FITS:
        H = {(r, p): [G[f, "half", r, p, q] for q in range(HALF)] for r in range(R.SPLITS) for p in (0, 1)}; Q = {("start", q, 0): G[f, "start", 0, 0, q] for q in range(STARTS)} | {("half", r, p): max(h, key=lambda v: v["total"]) for (r, p), h in H.items()}; row, t, _ = R.card(f, Q, D); O.append(row); T.append(t); full[f] = {k: {"read": v["read"], "total": v["total"]} for k, v in Q.items()}
        A = [[z.astype(int) for z in G[f, "start", 0, 0, q]["read"]] for q in range(STARTS)]; tot = np.array([G[f, "start", 0, 0, q]["total"] for q in range(STARTS)]); I, J = np.triu_indices(STARTS, 1); M = np.eye(STARTS); M[I, J] = M[J, I] = pool.map(w_same, [(A[i], A[j]) for i, j in zip(I, J)], chunksize=4)
        for n in (1, 2, 5, 10): v = best_of(tot, M, n); B.append({"fit": f, "what": "same players", "starts": n, "agree": v.mean(), "10%": np.quantile(v, .1), "90%": np.quantile(v, .9)})
        W = {r: np.array(pool.map(w_same, [([z.astype(int) for z in a["read"]], [z.astype(int) for z in b["read"]]) for a in H[r, 0] for b in H[r, 1]], chunksize=2)).reshape(HALF, HALF) for r in range(R.SPLITS)}
        for n in range(1, HALF + 1): v = np.array([best_of(np.array([x["total"] for x in H[r, 0]]), None, n, np.array([x["total"] for x in H[r, 1]]), W[r]).mean() for r in range(R.SPLITS)]); B.append({"fit": f, "what": "two halves", "starts": n, "agree": v.mean(), "10%": v.min(), "90%": v.max()})
        L += [{"fit": f, "start": q + 1, "total": tot[q], "behind the best": tot.max() - tot[q], "last round gained": np.diff(G[f, "start", 0, 0, q]["path"])[-1], "agrees with the best": M[q, tot.argmax()], "seconds": G[f, "start", 0, 0, q]["seconds"]} for q in range(STARTS)]
    (od / "work" / "fits.pkl").write_bytes(pickle.dumps(full)); pd.DataFrame(O).to_csv(od / "numbers.csv", index=False); pd.concat(T).to_csv(od / "each_type.csv", index=False); pd.DataFrame(B).to_csv(od / "more_starts.csv", index=False); pd.DataFrame(L).to_csv(od / "each_start.csv", index=False)


def main():
    od = where(); w = od / "work" / "each"; w.mkdir(parents=True, exist_ok=True); t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True)
    for a, v in old().items():
        if not (w / name_of(a)).exists(): (w / name_of(a)).write_bytes(pickle.dumps(v))
    J = [a for a in jobs() if not (w / name_of(a)).exists()]; cost = {(f, x): (1 if x == "start" else .5) for f in FITS for x in ("start", "half")}; todo = sum(cost[a[:2]] for a in J); done = 0; say(f"{len(J)} fits to do")
    with Pool(WORKERS) as pool:
        for i, (a, v) in enumerate(pool.imap_unordered(job, J)):
            (w / name_of(a)).write_bytes(pickle.dumps(v)); done += cost[a[:2]]; total = (time.time() - t0) * todo / done
            if i % 8 == 7: say(f"{i + 1} of {len(J)}, heading for {total / 60:.0f} min. {a[0]}, {a[1]}: {v['seconds']:.0f} s")
            if i >= 40 and total > LIMIT: say("STOPPED: heading past the limit"); pool.terminate(); sys.exit(3)
        say("fits done"); tables(od, {a: pickle.loads((w / name_of(a)).read_bytes()) for a in jobs()}, pool); say("tables saved")


def w_again(a): o = pickle.loads((where() / "work" / "each" / name_of(a)).read_bytes()); _, v = job(a); return int(v["total"] != o["total"]) + sum(int((p != q).sum()) for p, q in zip(v["read"], o["read"]))


def check():
    """The checks of state_real on this run, and the new numbers again."""
    from sklearn.metrics import adjusted_rand_score
    from . import state_real_check as C0
    od = where(); C, note, G, N = C0.main(od, False); E = {a: pickle.loads((od / "work" / "each" / name_of(a)).read_bytes()) for a in jobs()}; B = pd.read_csv(od / "more_starts.csv"); cat = lambda v: np.concatenate(v["read"])
    note("the best start is read", sum(N.loc[f, "start read"] != max(range(STARTS), key=lambda q: E[f, "start", 0, 0, q]["total"]) for f in FITS) + sum(G[f]["half", r, p]["total"] != max(E[f, "half", r, p, q]["total"] for q in range(HALF)) for f in FITS for r in range(R.SPLITS) for p in (0, 1)), len(FITS) * (1 + 2 * R.SPLITS))
    bad = 0
    for f in FITS:          # one start: the plain average of all pairs, 4 starts: the best of each half. The first is drawn, so within 0.03
        g = lambda w, n: B[(B.fit == f) & (B.what == w) & (B.starts == n)]["agree"].item(); a = np.mean([adjusted_rand_score(cat(E[f, "start", 0, 0, i]), cat(E[f, "start", 0, 0, j])) for i in range(STARTS) for j in range(i)]); b = np.mean([adjusted_rand_score(cat(G[f]["half", r, 0]), cat(G[f]["half", r, 1])) for r in range(R.SPLITS)]); c = np.mean([adjusted_rand_score(cat(E[f, "half", r, 0, i]), cat(E[f, "half", r, 1, j])) for r in range(R.SPLITS) for i in range(HALF) for j in range(HALF)]); bad += (abs(a - g("same players", 1)) > .03) + (abs(b - g("two halves", HALF)) > 1e-9) + (abs(c - g("two halves", 1)) > .03)
    note("agreement with 1 and with all starts, worked out directly", bad, 3 * len(FITS)); J = [(f, "start", 0, 0, 1) for f in FITS] + [(f, "half", 2, 1, 2) for f in FITS]
    with Pool(WORKERS) as pool: note("fits made again are the same, also those of the last run", sum(d > 0 for d in pool.map(w_again, J, chunksize=1)), len(J))
    pd.DataFrame(C).to_csv(od / "checks.csv", index=False); sys.exit(any(c["wrong"] for c in C))


if __name__ == "__main__":
    check() if "check" in sys.argv else main()
