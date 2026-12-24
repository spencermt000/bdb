"""Angle layer: saves v1.0 (LOG.md, 2026-12-23). Needs p1.turnv1_check first and stops if a check failed.

    .venv/bin/python -m p1.turnv1_save            -> out/reports/angle/v1_final/
    .venv/bin/python -m p1.turnv1_save report     only the text
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import data, speedshared as H, turntypes_run as TR, turnv1 as G
from .angle import DEFENSE
from .common import load_config, out_dir, raw
from .fixedlen import assert_dev
from .speed_explore import BLUE, INK, INK2, ORANGE, md, plt, save

NAME = "B, 15°, x1.5"


def w_play(a):
    key, k, x, y, left, defense, t = a; return key, G.cut_and_type(k, x, y, left, defense, t)


def plays(cfg, P):
    """Raw tracking of every play and rep with pieces, and which way each play goes, straight from the source."""
    ids = np.sort(P.id[P.data == "games"].unique()); u = data.game_units(cfg).set_index("unit_id").loc[ids].reset_index(); keys = ["game_id", "play_id", "nfl_id"]; way = u.merge(pd.read_csv(raw(cfg, "player_play.csv"), usecols=[*keys, "play_direction"]), on=keys, how="left", validate="1:1"); assert way.play_direction.isin(["left", "right"]).all(); left = dict(zip(way.unit_id, way.play_direction == "left"))
    tr = data.game_trajectories(u, cfg, pre_snap=True); assert_dev(tr); reps = data.drill_reps(cfg).set_index("rep_id").loc[np.sort(P.id[P.data == "combine"].unique())].reset_index(); ct = data.drill_trajectories(reps, cfg); assert_dev(ct); assert len(tr) == len(ids) and len(ct) == len(reps)
    return [(("games", t["id"]), t["k"], t["x"], t["y"], left[t["id"]], t["pos_group"] in DEFENSE) for t in tr] + [(("combine", t["id"]), np.arange(len(t["x"])), t["x"], t["y"], None, None) for t in ct]


def grid(od, T):
    ea, ma, es, ms = G.lines((T["amount turned, ° to"].max() - 1, T["slope, deg/s to"].max() - 1)); fig, ax = plt.subplots(figsize=(15, 9.5), layout="constrained"); top = T["share, %"].max()
    for z in T.to_dict("records"):
        s = z["share, %"]; f = (s / top) ** .5; ax.add_patch(plt.Rectangle((z["column"], z["row"]), 1, 1, facecolor=BLUE, alpha=.08 + .8 * f, edgecolor="white", lw=2)); c = "white" if f > .55 else INK; ax.text(z["column"] + .5, z["row"] + .62, str(z["type"]), ha="center", va="center", fontsize=17, fontweight="bold", color=c); ax.text(z["column"] + .5, z["row"] + .27, f"{s:.1f}%" if s >= .05 else f"{z['pieces']} piece{'s' if z['pieces'] > 1 else ''}", ha="center", va="center", fontsize=10.5, color=c)
        if z["mostly slow"]: ax.plot(z["column"] + .9, z["row"] + .86, "o", color=ORANGE, ms=9)
    ax.set(xlim=(0, len(ms)), ylim=(0, len(ma)), xlabel="slope, deg/s", ylabel="amount turned, °"); ax.set_xticks(range(len(es)), [f"{e:.0f}" for e in es]); ax.set_yticks(range(len(ea)), [f"{e:.0f}" for e in ea]); ax.grid(False)
    for i in range(len(ms)): ax.text(i + .5, len(ma) + .08, f"column {i}", ha="center", fontsize=9.5, color=INK2)
    for i in range(len(ma)): ax.text(len(ms) + .06, i + .5, f"row {i}", va="center", fontsize=9.5, color=INK2)
    fig.suptitle("Angle layer v1.0: the 48 types on their grid. Large = type number, small = share of finished pieces (positions and sides equal), darker = more.\\nOrange dot = mostly slow pieces. Empty = no piece landed there. Squares are drawn the same size, but steep columns are wider in deg/s.".replace("\\n", "\n")); save(fig, od / "grid.png", 75)


def main():
    cfg = load_config(); an = out_dir(cfg, "reports", "angle"); od = an / "v1_final"; V = json.loads((od / "checks/verdict.json").read_text()); assert V["check 1 passes"] and V["check 2 passes"], "a check failed: nothing is saved"
    if "report" in sys.argv: report(od); return
    P = TR.load(an); m = (P.finished & ~P.LB).to_numpy(); d = TR.arrays(P[m]); t = G.make(d["V"], d["g"], d["side"]); C = G.middle(t); old = pd.read_csv(an / "types/versions/B_15deg_x1.5/types.csv"); assert len(t) == 48 and np.allclose(C, old[["amount turned, °", "slope, deg/s"]], atol=1e-3)
    with Pool(10) as pool: out = pool.map(w_play, [(*a, t) for a in plays(cfg, P)], chunksize=60)
    out.sort(key=lambda a: (a[0][0] == "combine", a[0][1])); Z = pd.concat([z.assign(data=k[0], id=k[1]) for k, z in out], ignore_index=True); Q = P.sort_values(["data", "id", "piece"], ascending=[False, True, True]).reset_index(drop=True); S = pd.read_parquet(an / "types/pieces_typed.parquet", columns=["data", "id", "piece", f"type {NAME}"]).sort_values(["data", "id", "piece"], ascending=[False, True, True]).reset_index(drop=True)
    assert len(Z) == len(Q) and (Z.data == Q.data).all() and (Z.id == Q.id).all() and (Z.piece == Q.piece + 1).all(); assert (Z.type == S[f"type {NAME}"]).all() and (S.id == Q.id).all()
    for a, b in (("first_frame", "first_frame"), ("last_frame", "last_frame"), ("side", "side"), ("is_start_piece", "start"), ("is_slow_piece", "slow"), ("cut_off_by_the_end", "last"), ("pieces", "pieces")): assert (Z[a] == Q[b]).all(), a
    for a, b in (("amount_turned", Q.amount), ("slope", Q.slope), ("length_s", Q.frames / 10), ("variance", Q.variance), *[(c, Q[f"angle_{c.split('_')[3]}"].where(Q.data == c.split("_")[0])) for c in G.DIRECTIONS]): np.testing.assert_allclose(Z[a], b, atol=1e-6, err_msg=a)
    print(f"{len(Z):,} pieces of {len(out):,} plays and reps: the function gives exactly the tested pieces and types")
    Z["player"], Z["position"], Z["is_LB"] = Q.player, Q.position, Q.LB; Z["used_to_make_types"] = ~Z.cut_off_by_the_end & ~Z.is_LB; Z = Z[["data", "id", "player", "position", *[c for c in Z if c not in ("data", "id", "player", "position")]]]; F = Z[Z.used_to_make_types]
    w = H.weights(F.position.to_numpy().astype(str), (F["data"] == "combine").to_numpy().astype(int)); i = F.type.to_numpy() - 1; ea, ma, es, ms = G.lines(F[["amount_turned", "slope"]].max().to_numpy()); r, c = t[:, 0], t[:, 1]; B = F.groupby("type"); games = F["data"] == "games"
    T = pd.DataFrame({"type": np.arange(1, 49), "row": r, "column": c, "amount turned, ° from": ea[r], "amount turned, ° middle": ma[r], "amount turned, ° to": ea[r + 1], "slope, deg/s from": es[c], "slope, deg/s middle": ms[c], "slope, deg/s to": es[c + 1], "share, %": 100 * np.bincount(i, w, 48), "pieces": np.bincount(i, minlength=48), "pieces in games": np.bincount(i[games], minlength=48), "pieces in combine": np.bincount(i[~games], minlength=48), "players": B.player.nunique().to_numpy(), "start pieces, %": 100 * B.is_start_piece.mean().to_numpy(), "slow pieces, %": 100 * B.is_slow_piece.mean().to_numpy(), "length, s: middle": B.length_s.median().to_numpy()}); T["tiny"] = T.players < 10; T["mostly slow"] = T["slow pieces, %"] > 50; assert np.array_equal(T.pieces, old.pieces)
    a, b = np.triu_indices(48, 1); D = G.distance(a + 1, b + 1, t); np.savez(od / "types.npz", row_column=t, middles=C, amount_borders=ea, slope_borders=es); T.to_csv(od / "types.csv", index=False, float_format="%.4f"); pd.DataFrame({"type_a": a + 1, "type_b": b + 1, "squares_apart": D[0], "rows_apart": D[1], "columns_apart": D[2]}).to_csv(od / "gaps_between_types.csv", index=False); Z.to_parquet(od / "pieces.parquet", index=False)
    G.types.cache_clear(); assert np.array_equal(G.types(), t); print(f"own square: {Z.in_its_own_square.mean():.6f}; not: {(~Z.in_its_own_square).sum()}; tiny {T.type[T.tiny].tolist()}; mostly slow {T.type[T['mostly slow']].tolist()}, {T['share, %'][T['mostly slow']].sum():.1f}%"); print(T[["type", "row", "column", "share, %", "pieces", "players"]].head(5).to_string()); grid(od, T); report(od)


SUMMARY = """# Angle layer v1.0: how he turns

Grid B at 15 degrees, x1.5. 108,321 pieces of 17,253 game plays and 5,344 combine reps, development players only. The 60 plays to mark are left out.

## Plain answer

**Both checks passed, and v1.0 is saved.** 48 types, shared by games and combine, with the same numbers as before.

**Check 1. Does noise move pieces far? No, mostly to a touching type.** The line was 90% at 0.5x.

| | 0.5x noise | 1x noise | Luck |
|:--|--:|--:|--:|
| Same type | 67.5% | 55.2% | 12% |
| Touching type | 26.4% | 34.3% | 29% |
| **Same or touching** | **93.9%** (93.7 to 94.1) | 89.5% | 41% |
| Farther | 6.1% | 10.5% | 59% |

- **Without slow pieces:** 97.0% same or touching at 0.5x, and 94.2% at 1x (luck 48%).
- **Games 94.6%, combine 93.2%** at 0.5x.

**Check 2. Does it matter where the borders are? Not clearly.** None of the 12 score changes is clear.

| Borders | Types | Keep their type, 0.5x | Route, types only | Route, with direction | Position, types only | Position, with direction |
|:--|--:|--:|--:|--:|--:|--:|
| As they are | 48 | 67.5% | 51.3% | 53.4% | 66.5% | 67.3% |
| Amount moved | 49 | 65.2% | -0.1 | -0.1 | -0.1 | 0.0 |
| Slope moved | 50 | 65.2% | +0.2 | +0.2 | -0.1 | +0.1 |
| Both moved | 53 | 63.4% | -0.4 | -0.4 | -0.3 | -0.2 |

Moving the borders does lower the share that keeps its type, by 2 to 4 points. Part of that is probably because the current grid puts more gentle pieces in one large type (luck alone also drops, from 12 to 8 or 9%).

**What was saved?**
- **`p1/turnv1.py`:** `cut_and_type` takes one play's tracking and gives its pieces and types. On all 22,597 plays and reps it gives exactly the tested pieces.
- **`types.csv` and `types.npz`:** the 48 types with their row, column and borders.
- **`gaps_between_types.csv`:** how far apart every two types are, in squares, rows and columns.
- **`pieces.parquet`:** every piece with its type, exact numbers, direction, order and marks.
- **`grid.png`:** the types on their grid.

![](grid.png)

## What is shaky

- **At 1x noise, 89.5% stay in the same or a touching type,** just under 90. Your line was for 0.5x only.
- **The exact type is not steady.** A third of the pieces change type at 0.5x. Use the distance between types, not only same or different.
- **Touching is a wide target.** It covers up to 9 squares, so luck alone gives 41%.
- **"No clear change" is not "no change".** The ranges allow a loss of up to 1.4 points for routes and 0.7 for position. Moving both borders was lower in all four scores.
- **Type 1 holds 28.5% of pieces,** everything up to 30° and 20 deg/s. Moving the borders brings the largest type down to 16 to 21%.
- **19 types are mostly slow pieces** (13.6% of pieces): @SLOW. They are the steep ones, where he turns at almost no speed. Be careful with them.
- **8 types are tiny** (under 10 players): @TINY. They are kept.
- **The types are slices of a smooth spread.** The borders are ours, not the data's.
- **The types don't say which way he runs.** Without the direction beside them, they lose 2.1 points for routes and 1.2 for position against the raw numbers.
- **One old error found while saving:** 33 LB combine pieces had a wrong "slow" mark in `angle/types/pieces_typed.parquet`. LB was in no number there, so no result changes. It is right in v1.0. I didn't change the old file, only the code that made it.

## Choices that weren't in the request

- **"Clearly changes"** = the 95% range of the change leaves out 0, for any of the 12 comparisons. Set before running.
- **The 90%** counts all finished pieces without LB, positions equal, games and combine half each.
- **Half a square:** the old middles become the borders, and the old borders the middles. Every square still fits your limits.
- **Luck:** each piece gets the noisy type of a random other piece.
- **Noise copies, model and folds** are the same as in the last round. Types were made again without the players being predicted.
- **Ranges:** 1,000 redraws of players.
- **Distance between types** = the larger of the row and column difference. 1 = touching, corners count.
- **A piece in a square without a type** gets the closest type and is marked (`in_its_own_square`). That happened to 1 of 108,321 pieces, one typed afterward.
- **LB and cut-off pieces** are typed and marked, but didn't make the types.
- **For a new play** the function needs to know if the play goes left and if he is on defense, to get his own way. Leave both out for the combine. It expects 10 frames per second and unsmoothed positions.
- **The order in the play** counts from 1 here. In the earlier files it counts from 0.
- **"Tiny" and "mostly slow"** are marks in `types.csv`: under 10 players, and over half of the pieces with a frame under 0.5 yd/s.
"""


def report(od):
    T = pd.read_csv(od / "types.csv"); t = lambda n: pd.read_csv(od / f"checks/{n}.csv"); N = t("noise"); j = lambda q: ", ".join(map(str, T.type[q])); cols = [c for c in N if c.startswith("kept")]; m = lambda d, f=".1f": md(d, f)
    X = [SUMMARY.replace("@SLOW", j(T["mostly slow"])).replace("@TINY", j(T.tiny)), "## Tables\n\n**The 48 types**\n", m(T.drop(columns=[c for c in T if c.endswith("middle") and "length" not in c])), "\n**After noise, borders as they are**\n", m(N[N.borders == "as it is"].drop(columns=["borders", *cols]).set_index(["noise", "pieces"]).T.reset_index().set_axis(["", "0.5x, all", "0.5x, without slow", "1x, all", "1x, without slow"], axis=1)), "\n**After noise, borders moved**\n", m(N[N.borders != "as it is"][["borders", "noise", "pieces", "same type, %", "same type, by luck, %", "same or touching, %", "same or touching, by luck, %", *cols]]), "\n**Types when the borders move**\n", m(t("types_when_borders_move")), "\n**Scores when the borders move**\n", m(t("scores_when_borders_move").rename(columns={"change, range": "range of the change"}), ".2f")]; (od / "report.md").write_text("\n".join(X) + "\n")


if __name__ == "__main__":
    main()
