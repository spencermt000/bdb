"""Play-ending frame for every game unit (user decision 2026-12-21; LOG.md Part 1 item 4).

    .venv/bin/python -m p1.game_end

Clip end = the first frame after the snap carrying a play-ending event (END_EVENTS), using the same per-player frame
index as units.py (rows of (game_id, play_id, nfl_id) sorted by time). Frames after a catch are kept. Units without
such an event keep the full clip (end_k = NaN). Raw CSVs are read in place (read-only).
-> out/data/game_end.parquet (unit_id, end_k, end_event), out/reports/game_end.md
"""
import numpy as np
import pandas as pd

from .common import load_config, out_dir, raw
from .units import KEYS

END_EVENTS = ["tackle", "out_of_bounds", "pass_outcome_incomplete", "touchdown", "pass_outcome_touchdown", "qb_sack",
              "qb_kneel", "qb_slide", "qb_spike", "safety", "touchback"]


def main():
    cfg = load_config()
    U = pd.read_parquet(out_dir(cfg, "data") / "game_units.parquet")
    out = []
    for yr in cfg["units"]["seasons"]:
        print(f"reading game_tracking_{yr}.csv ...", flush=True)
        tr = pd.read_csv(raw(cfg, f"game_tracking_{yr}.csv"), usecols=KEYS + ["time", "event"])
        tr = tr.merge(U[KEYS + ["unit_id", "snap_fi"]], on=KEYS, how="inner")
        tr["time"] = pd.to_datetime(tr["time"])
        tr = tr.sort_values(KEYS + ["time"]).reset_index(drop=True)
        tr["fi"] = tr.groupby(KEYS, sort=False).cumcount().to_numpy()
        e = tr[tr.event.isin(END_EVENTS) & (tr.fi > tr.snap_fi)]
        e = e.sort_values(["unit_id", "fi"]).drop_duplicates("unit_id")
        e = e.assign(end_k=(e.fi - e.snap_fi).astype(int), end_event=e.event)[["unit_id", "end_k", "end_event"]]
        out.append(e)
        print(f"  {yr}: {tr.unit_id.nunique()} units, {len(e)} with a play-ending event", flush=True)
    E = U[["unit_id", "pos_group", "n", "snap_fi"]].merge(pd.concat(out), on="unit_id", how="left")
    E["post_snap_full"] = E.n - E.snap_fi
    E["post_snap_clipped"] = np.where(E.end_k.notna(), np.minimum(E.end_k + 1, E.post_snap_full), E.post_snap_full)
    E[["unit_id", "end_k", "end_event"]].to_parquet(out_dir(cfg, "data") / "game_end.parquet", index=False)
    ev = E.end_event.fillna("(none: full clip)").value_counts()
    L = ["# Game clips end at the play-ending event", "",
         f"Units: {len(E)}. Ending events: {', '.join(END_EVENTS)}. Frames after a catch are kept.", "",
         "## Units by the event used", "", ev.rename("units").to_frame().to_markdown(), "",
         "## By position group", "",
         E.assign(has=E.end_k.notna()).groupby("pos_group").agg(
             units=("unit_id", "size"), with_event=("has", "sum"),
             median_post_snap_full=("post_snap_full", "median"),
             median_post_snap_clipped=("post_snap_clipped", "median"),
             clipped_lt15=("post_snap_clipped", lambda s: int((s < 15).sum()))).to_markdown(), "",
         f"Frames removed: {int((E.post_snap_full - E.post_snap_clipped).sum())} of {int(E.post_snap_full.sum())} "
         f"post-snap frames. Clips left with < 15 post-snap frames (kept): "
         f"{int((E.post_snap_clipped < 15).sum())}."]
    (out_dir(cfg, "reports") / "game_end.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
