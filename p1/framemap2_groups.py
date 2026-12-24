"""Frame map, round 2: what HDBSCAN's groups are made of, and whether they need the frames right after a cut (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.framemap2_groups     -> 2_hdbscan_groups.csv
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import framemap as F, framemap2 as M, framemap2_fit as H2, together as G
from .framemap2_cut import folder


def main():
    od, _ = folder(); H2.D = D = H2.Data(od); rows = []
    for v in H2.NEW:
        fit = D.fit["new"]; r = D.rows(v, 0, fit); s = D.space(v, r); l, _ = H2.clouds(s, s.vectors(*r), r, .01); C = M.so_far(D.P, D.S)[fit]; first = D.first[fit].all(1)
        for k in np.unique(l):
            m = l == k; row = {"run": v, "group": "left out" if k < 0 else int(k) + 1, "share, %": 100 * m.mean(), "plays": len(np.unique(D.play[fit[m]])), "recovered now, %": 100 * (~D.used[fit[m]]).mean(), "combine, %": 100 * np.char.startswith(D.cell[fit[m]], "combine").mean(), "all layers in their first piece, %": 100 * first[m].mean(), "speed, yd/s": np.median(D.z["speed"][fit[m]])}
            for j, x in enumerate(G.LAYERS): t = np.bincount(D.T[fit[m], j], minlength=F.N_TYPES[j] + 1) / m.sum(); a = t.argmax(); row[f"{x}: most common type"] = "held" if j == 2 and a == F.HELD else int(a); row[f"{x}: its share, %"] = 100 * t[a]; row[f"{x}: so far, s"] = np.nanmedian(C[m, j]) / 10 if np.isfinite(C[m, j]).any() else np.nan; row[f"{x}: frames 1 or 2, %"] = 100 * np.mean(C[m, j] <= 2)
            rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(od / "2_hdbscan_groups.csv", index=False, float_format="%.2f"); pd.set_option("display.width", 300, "display.max_columns", 40); print(t.round(1).T.to_string())


if __name__ == "__main__":
    main()
