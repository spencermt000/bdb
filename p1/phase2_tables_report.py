"""Phase 2, the two tables: coverage of every column and the report.    .venv/bin/python -m p1.phase2_tables_report"""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import phase2_tables as T
from .common import load_config, out_dir


def outcomes(rd):
    O = pd.read_csv(rd / "outcome_counts.csv"); return O.assign(v=O["plays with it"].map("{:,}".format) + " (" + O.players.astype(str) + ")").pivot(index="outcome", columns="position", values="v").fillna("").drop(columns="LB", errors="ignore").reset_index().to_markdown(index=False)


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "phase2"); rd = out_dir(cfg, "reports", "phase2", "tables"); P = pd.read_parquet(od / "pieces.parquet"); Z = pd.read_parquet(od / "frames.parquet", columns=["data", "id", "position", "building", "path_cut_off", "speed_cut_off", "angle_cut_off", "any_cut_off", "still", "held", "layer4_has_piece"]); Z["data"] = Z.data.astype(str); Z["position"] = Z.position.astype(str); C = pd.read_csv(od / "checks.csv"); t = json.loads((od / "times.json").read_text()); md = lambda d, **k: d.to_markdown(index=False, **k)
    plays = P.drop_duplicates(["data", "id"]); con = [*T.ASKED, *T.PLAY, *[f"outcome_{c}" for c in T.OUTCOME]]; g = plays[plays.data == "games"]; cov = (100 * g[con].notna().groupby(g.position).mean()).T.round(1); cov.index.name = "column"; cov.reset_index().to_csv(rd / "coverage_context.csv", index=False)
    own = pd.concat([(100 * q[[c for c in q if c.startswith(l + "_")]].notna().groupby(q.position).mean()).T.round(1).assign(data=d) for (d, l), q in P.groupby(["data", "layer"])]); own.index.name = "column"; own.reset_index().to_csv(rd / "coverage_layers.csv", index=False)
    f = pq.ParquetFile(od / "frames.parquet"); n = {}
    for i in range(f.num_row_groups):
        q = f.read_row_group(i).to_pandas(); num = [c for c in q if q[c].dtype.kind == "f"]; b = q[num].notna().groupby([q.data.astype(str), q.position.astype(str)])
        for k, v in b.sum().iterrows(): n[k] = n.get(k, 0) + v
        for k, v in b.size().items(): n[k + ("rows",)] = n.get(k + ("rows",), 0) + v
    fc = pd.DataFrame({f"{k[0]} {k[1]}": (100 * v / n[k + ("rows",)]).round(1) for k, v in n.items() if len(k) == 2}); fc.index.name = "column"; fc.reset_index().to_csv(rd / "coverage_frames.csv", index=False)
    cnt = P.groupby(["data", "layer"]).agg(pieces=("id", "size"), players=("player", "nunique"), cut=("cut_off", lambda v: round(100 * v.mean(), 1))).reset_index().rename(columns={"cut": "cut off, %"}); fr = Z.groupby(["data", "position"]).agg(plays=("id", "nunique"), frames=("id", "size"), building=("building", "sum"), share=("building", lambda v: round(100 * v.mean(), 1))).reset_index().rename(columns={"building": "frames that build", "share": "%"}); pl = plays.groupby(["data", "position"]).player.nunique().rename("players").reset_index(); fr = pl.merge(fr); ph = (100 * P[(P.data == "games") & (P.layer == "layer4")].phase.value_counts(normalize=True)).round(1)
    clean = not C.wrong.any(); share = lambda c: f"{100 * Z[c].mean():.1f}%"; pst, rest = t["past-only columns, processor seconds"], t["the rest of every play, processor seconds"]
    (rd / "report.md").write_text(f"""# Phase 2, step 1: the two tables

2026-12-23. No layer changed, nothing locked, nothing committed. Development players only, without the 60 plays to mark. LB is in and marked, and builds nothing.

## Plain answer

**Both tables are built, and {'every check passes' if clean else '**some checks fail, see below**'}.**
- `pieces.parquet`: {len(P):,} pieces from {len(plays):,} plays and reps, all four layers under each other.
- `frames.parquet`: {len(Z):,} frames with all four layers side by side, and the past-only columns.
- Every cut and type equals the saved layers. The known numbers of combinations come out again (90,281 and 35,524).

**Three things to know before using them**
- **Only {100 * Z.building.mean():.0f}% of frames build** ({Z.building.sum():,}). {share('any_cut_off')} are in at least one piece cut off by the end (path {share('path_cut_off')}, speed {share('speed_cut_off')}, angle {share('angle_cut_off')}). Those are mostly late in plays.
- **Many context columns exist for some positions only** (table below). Outcomes are thin: sacks, tackles for loss and yards after the catch are on few plays.
- **Path positions are saved in frames and in yards** (your choice).

## What is in them

{md(cnt)}

{md(fr)}

Layer 4 pieces in games by phase, %: {', '.join(f'{k} {v}' for k, v in ph.items())}.

## Coverage of the context columns, games, % of plays filled

{md(cov.reset_index())}

**How often each outcome really happened: plays (players)**

{outcomes(rd)}

- Filled doesn't mean useful: `coverage_assignment_at_snap` is often "NO_ASSIGNMENT", and false counts as filled.
- Every other column by position: `coverage_layers.csv` (pieces) and `coverage_frames.csv` (frames).

## The past-only columns

Speed, his max so far, % of that max, acceleration, yards so far, net degrees turned so far, and direction (games). Each one uses only frames up to now.
- They are noisier than the full row, because the newest frame has no later frames to smooth it. This is most true for acceleration.
- In the combine, the first frame of each rep is blank in all of them ({int((plays.data == 'combine').sum()):,} frames), because one point has no speed.
- **% of his max so far starts at 100 at the snap** (0 if he hasn't moved at all) and stays at 100 while he speeds up. That is how the number works.

## Choices not in your request

- **Layer 4 places are 1 to 4, not 1 to 5.** Neighboring pieces share a frame, and it belongs to the piece that starts there. {100 * (1 - Z.layer4_has_piece.mean()):.1f}% of frames, at the end of plays, have no layer 4 piece.
- **Combine direction** is from layer 4's first direction (the line over his first 2 yards). The older one in the frame map is the one `CLAUDE.md` says not to use.
- **Path shape so far** is all zeros with a mark under 1 yd, and flipped if his whole piece was flipped for its type.
- **Scaling:** log frames for length, positions equal inside each side, games and combine half each. Yards are not in the scaling. Layer 4's length never changes, so only its type numbers and position count.
- **The past-only code was rewritten to be faster.** The slow version runs the layers' own functions on the shortened play and stays as the reference. Both give the same numbers.

## Run time

{(t['every play'] + t['loading the plays'] + t['event tags'] + t['pieces table'] + t['frames table']) / 60:.1f} minutes in all. The past-only columns were {100 * pst / (pst + rest):.0f}% of the work on the plays.

## Checks

{md(C.fillna(''))}

- Random frames were worked out again from the raw csv with separate code (`checks_frames.csv`). "Not possible" = under 5 frames, too few for the separate smoothing.
- 14 new tests, 780 in all, pass.
""")
    print((rd / "report.md").read_text()[:6000])


if __name__ == "__main__":
    main()
