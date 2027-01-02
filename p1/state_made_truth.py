"""State models, E0, added after the sample: the same fits started from the true states (LOG.md, 2027-01-01). Is a miss the model's, or did the search get stuck?

    .venv/bin/python -m p1.state_made_truth     -> out/reports/state/0_made_up/from_the_truth.csv

from the truth scores higher than the 5 usual starts: the search got stuck. Lower or the same, and still not the truth: the model likes other states better."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import state_made as M, state_setup as S


def w_truth(a):
    od, kind, which, lengths = a; from . import state_ssm as A; D = M.data(od, kind); X = D["levels"]["as made"][which]; f = D["fit"]; lab = S.labels_of(which); Y = [X[i] for i in f]; np.random.seed(M.SEED); A.seed_numba(M.SEED); m = A.make(8, X[0].shape[1], lengths, lab)
    m.observations.m_step([(np.eye(8)[D["truth"][i]], None, None) for i in f], Y, [np.zeros((len(x), 0)) for x in Y], [np.ones(x.shape, bool) for x in Y], [None] * len(Y)); m.observations.watch(Y); m.fit(Y, num_iters=M.ROUNDS, initialize=False, verbose=0); m.observations.watch([]); s, Z = A.score(m, X), A.read(m, X); n = np.array([len(x) for x in X]); pick = lambda V, i: [V[j] for j in i]; q = D["new"]; _, many = S.matched(pick(Z, f), pick(D["truth"], f), 8)
    return {"kind": kind, "input": which, "model": "durations" if lengths else "plain", "states": 8, "from the truth: fitted plays, per frame": s[f].sum() / n[f].sum(), "from the truth: new plays, per frame": s[q].sum() / n[q].sum(), "from the truth: same as the truth": S.same(pick(Z, q), pick(D["truth"], q)), "from the truth: frames right, %": S.right(pick(Z, q), pick(D["truth"], q), many), "from the truth: stays per play": len(S.stays(Z)) / len(Z), "from the truth: spread against a coin": S.own_row(S.own_length(S.stays(Z), M.SEED))["spread against a coin"]}


def main():
    od, _ = M.where()
    with Pool(M.WORKERS) as pool: T = pd.DataFrame(pool.map(w_truth, [(od, k, w, l) for k in M.KINDS[:2] for w in ("D", "C", "AB") for l in (False, True)], chunksize=1))
    k = ["kind", "input", "model", "states"]; T.merge(pd.read_csv(od / "scorecard.csv")[[*k, "fitted plays, per frame", "new plays, per frame", "same as the truth", "frames right, closest true state, %", "stays per play"]], on=k).to_csv(od / "from_the_truth.csv", index=False)


if __name__ == "__main__":
    main()
