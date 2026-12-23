"""Milestone 1b: locked test set + 5 development folds, by player (spec §3), and the inventory report.

    .venv/bin/python -m p1.splits            # draws once, then only verifies the lock
    .venv/bin/python -m p1.splits --report   # inventory only

Players = everyone in the seven groups with game units or drill reps (combine-only players included). Within each group,
players are stratified by whether they have game units, so test and every fold get a mix of game and combine-only
players. Test: max(test_min_per_group, round(test_share * n)) per group, except dev_only_groups (LB: none, user
2026-12-21). Folds: seeded round robin over the remaining players, group by group, stratum by stratum.

The draw is locked: out/data/splits.parquet + splits_lock.json (sha256 of the assignment). A rerun recomputes the draw
and stops if it differs from the lock. Test players must never be read before milestone 8; use `dev_players()`.
"""
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from .common import load_config, out_dir

DRILLS_COUNTED = {"SHORT_SHUTTLE": "shuttle", "THREE_CONE_DRILL": "3-cone", "FORTY_YARD_DASH": "40"}


def player_table(cfg):
    d = out_dir(cfg, "data")
    gu = pd.read_parquet(d / "game_units.parquet", columns=["nfl_id", "pos_group"])
    dr = pd.read_parquet(d / "drill_reps.parquet", columns=["nfl_id", "pos_group"])
    pl = pd.concat([gu, dr]).drop_duplicates("nfl_id")
    assert not pd.concat([gu, dr]).drop_duplicates().nfl_id.duplicated().any(), "player in two groups"
    pl["has_games"] = pl.nfl_id.isin(gu.nfl_id)
    pl["has_drills"] = pl.nfl_id.isin(dr.nfl_id)
    return pl.sort_values("nfl_id").reset_index(drop=True)


def draw(cfg, pl):
    s = cfg["splits"]; rng = np.random.default_rng(s["seed"])
    pl = pl.copy(); pl["split"] = ""
    counter = 0
    for g in cfg["groups"]:
        gi = pl.pos_group == g
        n = int(gi.sum())
        n_test = 0 if g in s["dev_only_groups"] else min(n, max(s["test_min_per_group"], int(round(s["test_share"] * n))))
        ids = pl.nfl_id[gi].to_numpy()
        strata = pl.has_games[gi].to_numpy()
        # test: proportional across strata (largest remainder), seeded permutation inside each stratum
        test = []
        if n_test:
            lv = [True, False]
            size = np.array([(strata == v).sum() for v in lv], float)
            quota = size / size.sum() * n_test
            take = np.floor(quota).astype(int)
            for i in np.argsort(-(quota - take), kind="stable")[: n_test - take.sum()]:
                take[i] += 1
            for v, m in zip(lv, take):
                pool = np.sort(ids[strata == v])
                test += list(pool[rng.permutation(len(pool))[:m]])
        pl.loc[pl.nfl_id.isin(test), "split"] = "test"
        for v in (True, False):
            pool = np.sort(pl.nfl_id[gi & (pl.has_games == v) & (pl.split == "")].to_numpy())
            for pid in pool[rng.permutation(len(pool))]:
                pl.loc[pl.nfl_id == pid, "split"] = f"fold{counter % s['n_folds']}"
                counter += 1
    assert (pl.split != "").all()
    return pl


def digest(pl):
    rows = pl[["nfl_id", "pos_group", "split"]].sort_values("nfl_id").to_dict("records")
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=int).encode()).hexdigest()[:16]


def load_splits(cfg=None):
    cfg = cfg or load_config()
    return pd.read_parquet(out_dir(cfg, "data") / "splits.parquet")


def dev_players(cfg=None, folds=None):
    """nfl_ids of development players (optionally only the given fold numbers). Never returns test players."""
    sp = load_splits(cfg)
    sp = sp[sp.split != "test"]
    if folds is not None:
        sp = sp[sp.split.isin([f"fold{f}" for f in folds])]
    return set(sp.nfl_id)


def inventory(cfg, pl):
    d = out_dir(cfg, "data")
    gu = pd.read_parquet(d / "game_units.parquet", columns=["nfl_id", "pos_group"]).merge(pl[["nfl_id", "split"]])
    dr = pd.read_parquet(d / "drill_reps.parquet", columns=["nfl_id", "drill_type", "drill_name"]).merge(
        pl[["nfl_id", "split", "pos_group"]])
    tab = lambda df, r, c: df.groupby([r, c]).size().unstack(fill_value=0)
    dr["drill"] = dr.drill_type.map(DRILLS_COUNTED).fillna("skill drills")
    L = ["# Inventory (milestone 1)", "", f"Split lock: `{digest(pl)}`; seed {cfg['splits']['seed']}.", "",
         "LB: all players in development (user 2026-12-21); LB results are anecdotal (2 players with games).", "",
         "## Players by group x split", "", tab(pl, "pos_group", "split").to_markdown(), "",
         "## Players with games / combine-only / both", "",
         pl.assign(kind=np.select([pl.has_games & pl.has_drills, pl.has_games], ["both", "games only"], "drills only"))
           .pipe(tab, "pos_group", "kind").to_markdown(), "",
         "## Game units by group x split", "", tab(gu, "pos_group", "split").to_markdown(), "",
         "## Drill reps by drill x split", "", tab(dr, "drill", "split").to_markdown(), "",
         "## Shuttle / 3-cone / 40 reps by group x split", ""]
    for name in DRILLS_COUNTED.values():
        L += [f"### {name}", "", tab(dr[dr.drill == name], "pos_group", "split").to_markdown(), ""]
    L += ["## Drill reps by drill name (all splits)", "", dr.drill_name.value_counts().to_frame("reps").to_markdown()]
    p = out_dir(cfg, "reports") / "inventory.md"
    p.write_text("\n".join(L) + "\n")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); d = out_dir(cfg, "data")
    lock = d / "splits_lock.json"
    if a.report:
        print(inventory(cfg, load_splits(cfg))); return
    pl = draw(cfg, player_table(cfg))
    h = digest(pl)
    if lock.exists():
        old = json.loads(lock.read_text())["sha256_16"]
        if old != h:
            sys.exit(f"split draw {h} differs from the lock {old}: inputs or code changed. Not overwriting.")
        print(f"split lock verified: {h}")
    else:
        pl.to_parquet(d / "splits.parquet", index=False)
        lock.write_text(json.dumps({"sha256_16": h, "seed": cfg["splits"]["seed"], "created": "2026-12-21",
                                    "n_players": int(len(pl)),
                                    "test_players": sorted(int(i) for i in pl.nfl_id[pl.split == "test"])}, indent=1))
        print(f"split drawn and locked: {h}")
    print(inventory(cfg, pl))


if __name__ == "__main__":
    main()
