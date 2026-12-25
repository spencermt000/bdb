"""v3.0 analyses 1, a closer look: how near the 5% line are the groups at limit 1.0? (LOG.md, 2026-12-24.) Added after the results, to explain speed at 1.0.

    .venv/bin/python -m p1.types3_line     -> out/reports/v3/analyses/1_same_types/near_the_line.csv"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import tempfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import fixed4 as F, pathcut_types as T, types3_make as K

LIMIT = 1.


def one(a):
    l, s = a; W = K._G["W"]; Z = K._G["Z"][l]; q = K.rows_of(s, W, K._G["half"]) & np.isfinite(Z).all(1); S = F.Slicer(Z[q] * .5, K.weights(W[q]), K.seed_of(s)); L = S.grow(LIMIT); O = []
    for p in S.nodes:                                       # every group that was ever made: kept (a type) or split
        if any(x.startswith(p) for x in L): O.append({"layer": l, "set": s, "group": p, "kept": p in L, "share of windows, %": 100 * S.w[S.nodes[p][0]].sum(), "outside, %": 100 * S.outside(p, LIMIT)[1]})
    return O


def main():
    W = K.windows(); jobs = [(l, s) for l in K.LAYERS for s in (*K.MAIN[:5], K.MAIN[6])]
    with tempfile.TemporaryDirectory() as d:
        K.share_out(W, d)
        with Pool(9, K.start, (d,)) as pool: O = pd.DataFrame([r for o in pool.imap_unordered(one, sorted(jobs, key=lambda j: not j[1].startswith("sliding")), chunksize=1) for r in o])
    O = O.sort_values(["layer", "set", "group"]); O.to_csv(K.where("1_same_types")[0] / "near_the_line.csv", index=False); assert (O.kept == (O["outside, %"] <= 100 * T.SHARE)).all(); q = O[O["outside, %"].between(3.5, 6.5)]; print(q.round(2).to_string())


if __name__ == "__main__":
    main()
