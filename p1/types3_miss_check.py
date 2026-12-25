"""v3.0 analyses 2, worked out again with separate code (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.types3_miss_check     -> out/reports/v3/analyses/2_what_fixed_misses/checks.csv

Events are found again from the tracks, one play at a time, with plain loops."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from .check1_setup import load as setup
from . import types3_make as K
from .common import load_config, out_dir
from .preprocess import smooth
from .splits import load_splits

KINDS = ("sharp turn", "hard brake", "hard speed-up")


def measure(k, x, y):
    """Signed turn and speed change of every window, from the raw track."""
    z = smooth(x, y); q = k >= 0; vx, vy = z[2][q], z[3][q]; s = np.hypot(vx, vy); d = [np.degrees(np.arctan2(a, b)) if v >= .1 else None for a, b, v in zip(vx, vy, s)]; return s, d


def main():
    cfg = load_config(); od = K.where("2_what_fixed_misses")[0]; O = []; note = lambda c, bad, of, more="": (O.append({"check": c, "wrong": int(bad), "of": int(of), "note": more}), print("ok " if not bad else "BAD", c, bad, "of", of, more, flush=True)); E = pd.read_parquet(od / "events.parquet"); T = pd.read_csv(od / "events_table.csv")
    sp = load_splits(cfg).set_index("nfl_id").split; mark = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; note("test players", (sp.reindex(E.player.unique()).fillna("test") == "test").sum(), E.player.nunique()); note("plays to mark, and LB", E[E.data == "games"].play.isin(mark).sum() + (E.position == "LB").sum(), len(E))
    z = E[E.off == 0]; note("an event that lines up loses something", ((z.left != 1) | z["cut in two"] | z[[c for c in z if ": " in c]].any(axis=1)).sum(), len(z)); note("more left than there was", ((E.left > 1 + 1e-6) | (E.left < 0)).sum(), len(E))
    # events, from the tracks
    from .fixed4 import STILL, frames, turns
    Y = setup("noisy"); g = Y.groupby(["data", "id"], sort=False).indices; k, x, y = (Y[c].to_numpy() for c in "kxy"); P = setup("plays"); P = P[~P.is_LB].groupby("data").sample(400, random_state=6); have = {(a, b, c): q for (a, b, c), q in E.groupby(["data", "play", "kind"])}; bad = n = 0; far = 0.; W = pd.read_parquet(cfg["paths"]["out"] / "reports/v3/features/final/windows.parquet", columns=["data", "play", "first_frame", "is_still"]).set_index(["data", "play"]).sort_index()
    for d, i in P[["data", "id"]].itertuples(index=False):
        r = g[d, i]; f = frames(k[r], x[r], y[r]); m = len(f) - 4
        if m < 1: continue
        s = f[:, 2]; step = []
        for j in range(len(f) - 1): t = (f[j + 1, 3] - f[j, 3] + 180) % 360 - 180; step.append(t)
        still = [all(s[j + u] < .5 for u in range(5)) for j in range(m)]; net = [sum(step[j:j + 4]) for j in range(m)]
        if any(abs(abs(t) - 180) < 1e-3 for t in step): continue   # exactly half a turn has its own rule
        for kind in KINDS:
            v = [0. if still[j] else abs(net[j]) if kind == "sharp turn" else (s[j] - s[j + 4]) * (1 if kind == "hard brake" else -1) for j in range(m)]; way = [np.sign(net[j]) if kind == "sharp turn" else 1 for j in range(m)]; least = 30 if kind == "sharp turn" else 1.5; mine = {}
            for j in range(m):
                if v[j] < least or still[j]: continue
                if all(v[j] > v[u] for u in range(max(j - 3, 0), j)) and all(v[j] >= v[u] for u in range(j + 1, min(j + 4, m))):
                    best = max(max(v[u], 0) * (way[u] == way[j]) / v[j] for u in range(0, m, 4) if abs(u - j) < 4); grp = "first 0.5 s" if j < 5 else "end of the play" if m - 1 - j < 3 else "turns under 2 yd/s" if kind == "sharp turn" and np.mean(s[j:j + 5]) < 2 else "main"; mine[j] = best, grp
            q = have.get((d, i, kind)); theirs = {} if q is None else dict(zip(q.first_frame, zip(q.left, q.group))); n += len(set(mine) | set(theirs)); bad += len(set(mine) ^ set(theirs))
            for j in set(mine) & set(theirs): e = abs(mine[j][0] - theirs[j][0]); far = max(far, e); bad += e > 1e-3 or mine[j][1] != theirs[j][1]
    note(f"events of {len(P)} plays found again: place, group and how much is left", bad, n, f"largest difference {far:.1e}")
    # what happens to the type, from the saved types
    A = np.load(K.where("setup")[0] / "types.npz"); rng = np.random.default_rng(2); bad = n = 0
    for l, kinds in (("angle", KINDS[:1]), ("speed", KINDS[1:])):
        S = pd.read_parquet(K.where("setup")[0] / f"windows_{l}.parquet").set_index(["data", "play", "first_frame"]).sort_index()
        for r in E[E.kind.isin(kinds)].sample(300, random_state=7).to_dict("records"):
            starts = [u for u in range(0, r["first_frame"] + 4, 4) if abs(u - r["first_frame"]) < 4 and (r["data"], r["play"], u) in S.index]
            for s in ("fixed", "sliding"):
                for c in (.5, .75, 1.):
                    t = lambda u: int(S.at[(r["data"], r["play"], u), f"{s} {c:g} type"]); full, fx = t(r["first_frame"]), [t(u) for u in starts]; C = A[f"{l}|{s}|{c:g}"]; near = lambda a, b: a == b or (a > 0 and b > 0 and np.sqrt(np.mean((C[a - 1] - C[b - 1]) ** 2)) <= c); n += 2; bad += (full not in fx) != r[f"{s} {c:g}: never seen"]; bad += (not any(near(full, b) for b in fx)) != r[f"{s} {c:g}: nor a close one"]
    note("never seen, and nor a close one, 600 events", bad, n)
    # averages: players the same inside positions, positions the same, games and combine half each
    bad = n = 0
    for kind in KINDS:
        q = E[(E.kind == kind) & (E.group == "main")]; t = T[(T.kind == kind) & (T.events == "all")].set_index("side"); pos = E.sort_values("data", ascending=False).drop_duplicates("player").set_index("player").position
        for c in ("cut in two", "sliding 0.5: never seen", "fixed 1: nor a close one", "left"):
            v = {s: (lambda p: p.groupby(pos.reindex(p.index)).mean().mean())(100 * q[q.data == s].groupby("player")[c].mean()) for s in ("games", "combine")}; v["both"] = (v["games"] + v["combine"]) / 2
            for s, a in v.items(): n += 1; bad += abs(a - t.at[s, f"{c}, %"]) > .3
    note("averages over players and positions (within 0.3 points)", bad, n); pd.DataFrame(O).to_csv(od / "checks.csv", index=False); assert not any(o["wrong"] for o in O), "something differs"


if __name__ == "__main__":
    main()
