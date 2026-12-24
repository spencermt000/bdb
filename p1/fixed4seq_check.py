"""Layer 4, analysis 2: some numbers a second time, in plain code from the files of rounds 1 to 3 and analysis 1.

    .venv/bin/python -m p1.fixed4seq_check       (sample OUT for the small sample)
"""
from . import speedtypes_run as R0  # noqa: F401

import numpy as np
import pandas as pd

from .common import load_config
from .fixed4seq_run import L4, LEN, NO, STR, where


def main(plays=60):
    od, _ = where(); rep = load_config()["paths"]["out"] / "reports/layers"; L = pd.read_parquet(od / "work/plays.parquet"); W = pd.read_parquet(od / "work/per_play.parquet").set_index("play"); T = pd.read_parquet(rep / "fixed4_analysis/pieces_with_marks.parquet"); gap = np.load(rep / "fixed4_v3/types/E_0.75/gaps.npz")["gaps"]; c = pd.read_csv(od / "tables/still.csv").set_index("layer").loc["type", "average gap (used)"]; S = {k: v.sort_values("piece").type.tolist() for k, v in T[T.id.isin(L.id)].groupby(["data", "id"])}; rng = np.random.default_rng(3); O = []
    g = lambda a, b: 0. if a == b else c if 0 in (a, b) else gap[a - 1, b - 1]
    for name in ("games", "OL", "TE"):
        Z = L[L.group == name]; idx = [i for i in Z.index if i in W.index]
        for i in rng.choice(idx, min(plays, len(idx)), replace=False):
            me = L.loc[i]; mine = S[me.data, me.id][:me.use // 4]; R = []
            for o in Z.itertuples():
                if o.player == me.player or min(o.use, me.use) < .8 * max(o.use, me.use) - 1e-9: continue
                other = S[o.data, o.id][:o.use // 4]; R.append((o.player, o.label == me.label, round(np.mean([g(a, b) for a, b in zip(mine, other)]), 6), round(abs(np.log(me.use / o.use)), 6)))
            R = pd.DataFrame(R, columns=["player", "same", "gap", "length"])
            for col, k in (("gap", (L4, STR)), ("length", (LEN, NO))):
                a = {p: v[col].to_numpy() for p, v in R[R.same].groupby("player")}; b = {p: v[col].to_numpy() for p, v in R[~R.same].groupby("player")}; v = [np.mean((x[:, None] < y) + .5 * (x[:, None] == y)) for p, x in a.items() for q, y in b.items() if p != q]; O.append({"group": name, "play": i, "description": k[0], "main": W.loc[i, "|".join((*k, "closer"))], "second": np.mean(v)})
    O = pd.DataFrame(O); O["difference"] = (O.main - O.second).abs(); (od / "checks").mkdir(exist_ok=True); O.to_csv(od / "checks/second_calculation.csv", index=False); print(len(O), "scores, largest difference", O.difference.max()); assert O.difference.max() < 2e-3


if __name__ == "__main__":
    main()
