"""Moving frames (standing still left out) and how well segments fit the 181 types, by moving frames. Game segments now;
fit_table takes any segments, so combine ones can use it once step 6 is approved. Frames only describe segments here.

    .venv/bin/python -m p1.pathcut_frames"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import pathcut_step3 as S3, pathcut_step5 as S5, pathcut_types as T, typesplit as TS
from .common import load_config, out_dir
from .pathcut_step4 import md

GROUPS = ("under 6", "6 to 10", "10 to 20", "over 20")


def frame_group(f):
    f = np.asarray(f, float); return np.select([f < 6, f < 10, f <= 20], GROUPS[:3], GROUPS[3])


def fit_table(moving, yd, gaps, player, boot=500):
    """gaps: {name: (repeats x segments)}. One row per frame group; 95% of the share within the limit resamples players."""
    g = frame_group(moving); p = pd.factorize(player)[0]; n = p.max() + 1; rng = np.random.default_rng(0); cnt = np.array([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(boot)]); R = []
    for k in (*GROUPS, "all"):
        m = np.ones(len(g), bool) if k == "all" else g == k; r = {"moving frames": k, "segments": int(m.sum()), "% of segments": 100 * m.mean(), "players": len(np.unique(p[m])), "middle length, yd": np.median(yd[m]) if m.any() else np.nan}
        for nm, G in gaps.items():
            G = np.atleast_2d(G)[:, m]; ins = 100 * (G <= S5.LIMIT).mean(0); w = cnt[:, p[m]]; s = w.sum(1); b = (w @ ins)[s > 0] / s[s > 0]
            r |= {f"{nm}: within 4%": f"{ins.mean():.1f} ({np.quantile(b, .025):.1f} to {np.quantile(b, .975):.1f})" if m.any() else "-", f"{nm}: middle gap %": 100 * np.median(G) if m.any() else np.nan}
        R.append(r)
    return pd.DataFrame(R)


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "path", "step5"); q = pd.read_parquet(od / "segments.parquet"); f = pd.read_parquet(od / "segment_plays.parquet"); D = S3.Data(cfg); t, sh = D.segs(D.cuts[S5.M, S5.L]); X = sh["same size"]; ids = D.ids[t.play]
    use = (~t["last"] & (t.g != "LB")).to_numpy(); t, X, ids = t[use].reset_index(drop=True), X[use], ids[use]
    for z in (q, f):
        assert len(z) == len(t) and (z.id.to_numpy() == ids).all() and (z.i0.to_numpy() == t.i0.to_numpy()).all()
    player, g = t.player.to_numpy(), t.g.to_numpy(); up, first = np.unique(D.player, return_index=True); ug = D.g[first]; ok = ug != "LB"; rng = np.random.default_rng(4); half = [up[ok][TS.halves(up[ok], ug[ok], rng)] for _ in range(S5.REPS)]      # step 4's splits
    inside = [(A if s else ~A, h) for h, hp in enumerate(half) for A in [np.isin(player, hp)] for s in (1, 0)]
    with Pool(10) as pool:
        H = pool.map(S5.w_half, [(X[m], g[m], 1 + h) for m, h in inside], chunksize=1)
    new = np.full((S5.REPS, len(t)), np.nan)
    for (m, h), c in zip(inside, H):
        new[h, ~m] = T.nearest(X[~m], c)[2]
    assert np.isfinite(new).all(); mv = f.moving_frames.to_numpy(); yd = t.yd.to_numpy(); fit = fit_table(mv, yd, {"181 types": q.gap.to_numpy(), "other players' types": new}, player)
    d = lambda k, v: {"": k, "segments": len(v), "average": v.mean(), **{n: np.quantile(v, p) for n, p in (("10%", .1), ("25%", .25), ("middle", .5), ("75%", .75), ("90%", .9))}, **{f"{x}, %": 100 * np.mean(frame_group(v) == x) for x in GROUPS}}
    dist = pd.DataFrame([d("all", mv)] + [d(p, mv[g == p]) for p in S3.POS if (g == p).any()])
    (od / "game_frames_fit.md").write_text("\n".join(["# Game segments: moving frames, and how well they fit the types", "", "C yards, few, 4%. One frame = 0.1 s, standing still left out. Last segments and LB are left out. Frames only describe segments; they were not used to cut or sort them. Combine segments wait for step 6.", "",
        "## Moving frames per segment", "", md(dist, ".1f"), "", "## Fit by moving frames", "", "181 types = the saved types, which were made from these same segments. Other players' types = types made from one half of the players, scored on the other half (step 4's five splits); this is the fair number to put beside the combine. Those types come from half the data. In brackets: 95%, resampling players.", "", md(fit, ".1f"), ""]))
    print(dist.round(1).to_string()); print(fit.round(2).to_string())


if __name__ == "__main__":
    main()
