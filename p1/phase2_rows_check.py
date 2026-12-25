"""Phase 2: numbers of A4, A1 and A2 worked out a second time, with separate code from the saved tables (nothing from phase2_rows, phase2_clock, phase2_own or phase2_near).

    .venv/bin/python -m p1.phase2_rows_check     -> out/reports/phase2/checks_step3.csv"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "6")
import json

import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .splits import load_splits

O = []


def say(name, n, wrong, worst): O.append({"check": name, "numbers": n, "wrong": int(wrong), "largest difference": float(worst)}); print(O[-1], flush=True)


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "phase2"); F = pd.read_parquet(od / "frames.parquet"); F = F[(F.position != "LB") & F.layer4_has_piece].reset_index(drop=True); F["data"] = F.data.astype(str); F["position"] = F.position.astype(str); F["fold"] = F.player.map(load_splits(cfg).set_index("nfl_id").split).str[-1].astype(int); P = pd.read_parquet(od / "pieces.parquet").drop_duplicates(["data", "id"]).set_index(["data", "id"]); look = lambda c, z: P[c].reindex(pd.MultiIndex.from_frame(z[["data", "id"]])).to_numpy()
    test = set(load_splits(cfg).query("split == 'test'").nfl_id); say("test players in the frames", len(F), F.player.isin(test).sum(), 0)
    # A4: the plain average of the same frame and position, nothing leaned, no smoothing
    C = pd.read_csv(od / "A4/columns.csv"); q = F[~F.any_cut_off].copy()
    for c in ("past_yards", "past_max_speed", "past_speed", "layer4_average_speed", "speed_pct_of_play_max", "acceleration", "path_position", "layer4_position"):
        for s in ("games", "combine"):
            z = q[(q.data == s) & q[c].notna()][["position", "frame", "player", "fold", c]].rename(columns={c: "v"}); z["w"] = 1 / z.groupby("position").v.transform("size"); e = []
            for f in range(5): a, b = z[z.fold != f], z[z.fold == f]; m = a.groupby(["position", "frame"]).v.mean().rename("p"); b = b.join(m, on=["position", "frame"]); b["p"] = b.p.fillna(b.position.map(a.groupby("position").v.mean())); b["m"] = np.average(a.v, weights=a.w); e.append(b)
            e = pd.concat(e); r = 100 * (1 - (e.w * (e.v - e.p) ** 2).sum() / (e.w * (e.v - e.m) ** 2).sum()); old = C[(C.frames == "no cut-off layer") & (C.column == c)][f"explained, {s}, %"].iloc[0]; say(f"A4, {c}, {s} (plain averages, within 2.5 points)", 1, abs(r - old) > 2.5, abs(r - old))
    # A2: agreement again from the saved neighbors
    N = np.load(od / "A2/found.npz"); A = pd.read_csv(od / "A2/agreement.csv"); D = F[["data", "id", "player", "position", "frame"]].copy()
    for s in ("games", "combine"):
        q0 = N[f"{s}|no cut-off layer|asked"]
        for row in ("fill A and B", "past only"):
            n = N[f"{s}|no cut-off layer|{row}"]; L = pd.DataFrame({"q": np.repeat(q0, 20), "n": n.ravel()}); a, b = D.iloc[L.q].reset_index(drop=True), D.iloc[L.n].reset_index(drop=True); block = "all four" if row != "past only" else row; say(f"A2, {s}, {row}: neighbors that are himself or not allowed", len(L), ((a.player == b.player) | (a.data != b.data) | F.any_cut_off.to_numpy()[L.n]).sum(), 0)
            for f in ("position", "moment") + (("drill",) if s == "combine" else ()):
                x = a.position == b.position if f == "position" else np.minimum(a.frame // 10, 2) == np.minimum(b.frame // 10, 2) if f == "moment" else pd.Series(look("drill_merged", a) == look("drill_merged", b)); v = 100 * x.astype(float).groupby([a.position, a.player]).mean().groupby(level=0).mean().mean(); old = A[(A.data == s) & (A.frames == "no cut-off layer") & (A.row == row) & (A.block == block) & (A.factor == f) & (A.position == "all")].value.iloc[0]; say(f"A2, {s}, {row}: {f} agrees", 1, abs(v - old) > 1e-6, abs(v - old))
    # A2: the neighbors themselves, by plain subtraction, past-only row
    S = json.loads((od / "scaling.json").read_text())["past_only"]; rng = np.random.default_rng(5)
    for s in ("games", "combine"):
        i = np.flatnonzero((F.data == s) & ~F.any_cut_off); cs = [c for c in S if not (s == "combine" and c == "past_direction")]; X = np.stack([np.nan_to_num((F[c].to_numpy(float) - S[c]["average"]) / S[c]["spread"] * S[c]["weight"]) for c in cs], 1); q0, n = N[f"{s}|no cut-off layer|asked"], N[f"{s}|no cut-off layer|past only"]; gp = pd.Series(look("game_id", F.iloc[i])).astype(str).to_numpy() + "_" + pd.Series(look("play_id", F.iloc[i])).astype(str).to_numpy() if s == "games" else None; bad, worst = 0, 0.
        for j in rng.choice(len(q0), 60, replace=False):
            z = q0[j]; d = ((X[i] - X[z]) ** 2).sum(1); ok = F.player.to_numpy()[i] != F.player.iloc[z]
            if gp is not None: ok &= gp != gp[np.searchsorted(i, z)]
            far = np.sort(d[ok])[19]; got = ((X[n[j]] - X[z]) ** 2).sum(1).max(); worst = max(worst, abs(got - far)); bad += abs(got - far) > 2e-4
        say(f"A2, {s}: the 20 nearest, past only", 60, bad, worst)
    # A1: position from the past-only row, other frames, one model fitted with other code
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    T = pd.read_csv(od / "A1/scores.csv"); cs = ["past_speed", "past_max_speed", "past_speed_pct", "past_acceleration", "past_yards", "past_net_turn", "past_direction"]
    for s in ("games", "combine"):
        z = F[(F.data == s) & ~F.any_cut_off].sample(frac=1, random_state=11).groupby("id").head(5); right = pd.Series(0., index=z.index)
        for f in range(5): a, b = z[z.fold != f], z[z.fold == f]; w = 1 / a.groupby("position").id.transform("size"); right[b.index] = 100. * (H(max_iter=60, learning_rate=.1, min_samples_leaf=40, early_stopping=False, random_state=3).fit(a[cs], a.position, sample_weight=w / w.mean()).predict(b[cs]) == b.position)
        v = right.groupby([z.position, z.player]).mean().groupby(level=0).mean().mean(); old = T[(T.data == s) & (T.frames == "no cut-off layer") & (T.guessed == "position") & (T.row == "past only") & (T.position == "all")]["guessed right, %"].iloc[0]; say(f"A1, {s}: position from the past-only row (other frames, within 2 points)", 1, abs(v - old) > 2, abs(v - old))
    Q = pd.DataFrame(O); Q.to_csv(od / "checks_step3.csv", index=False); print("ALL OK" if not Q.wrong.any() else "SOMETHING DIFFERS")


if __name__ == "__main__":
    main()
