"""The two comparisons with the pilots in the step 4 report."""
import numpy as np
import pandas as pd

from p1 import pathcut_step4 as S4


def test_settle_reads_the_pilots_own_tables(tmp_path):
    Z = pd.DataFrame({"level": "few", "limit": ["2%", "4%"], "method": "E", "types of": "method", "types": [1300, 90], "types holding 90%": [50, 9]})
    for n, f in ((1500, .25), (4000, .5), (8000, 1.0)):
        (tmp_path / str(n)).mkdir(); q = Z.assign(**{c: (Z[c] * f).astype(int) for c in ("types", "types holding 90%")}); (tmp_path / str(n) / "report.md").write_text("### Check 6: x\n\n" + S4.md(q) + "\n\n## Drawings\n")
    out = "\n".join(S4.settle(Z, tmp_path)); assert "| 325 " in out.replace("  ", " ") and "1,300" in out and out.count("### ") == 2


def test_match_is_perfect_for_the_same_types_and_chance_for_random_ones(tmp_path):
    rng = np.random.default_rng(0); C = np.zeros((4, 40)); C[:, 20:] = np.outer([0, 1, 2, 3], np.ones(20)); lab = rng.integers(0, 4, 600); X = C[lab] + rng.normal(0, .01, (600, 40))
    t = pd.DataFrame({"play": np.arange(600), "g": np.tile(["WR", "OL"], 300), "last": False}); ids = np.arange(600) + 7; pd.DataFrame({"id": ids[:300]}).to_parquet(tmp_path / "segment_types.parquet")
    np.savez(tmp_path / "average_shapes.npz", **{"E|few|4%": C[::-1]}); out = S4.match_pilot(t, X, C, ids, tmp_path, "E", "few", 0.04)[4]; assert out.count("1.00") == 3 and out.count("100.0") == 3 and out.count("300") == 2
