"""Path strategy step 5 (CLAUDE.md): look at the saved C yards, few, 4% types. Measures only; no type is changed or named."""
import argparse
import os
import shutil
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import cutnoise, data, pathcut as C, pathcut_step3 as S3, pathcut_types as T, typesplit as TS  # noqa: E402
from .common import load_config, out_dir  # noqa: E402
from .fixedlen import assert_dev  # noqa: E402
from .fixedlen_an import BLUE, INK, INK2, ORANGE, SURF, _plt, group_weights  # noqa: E402
from .pathcut_step4 import md  # noqa: E402
from .preprocess import smooth  # noqa: E402

M, L, LIMIT, SECOND = "C yards", "few", 0.04, "D yards"
POS, ST, N_PT = S3.POS, C.Settings(), S3.N_PT
TINY, NEAR_MIN, STILL_YD, DRAWS, REPS, BOOT = 10, 1.1, 0.25, 20, 5, 500
SAME_YD, SAME_BEND, N_PAIR, BIG50, THIRDS = 0.05, 0.05, 500, 50, 200
BINS = (0, 1.5, 3, 6, np.inf)
BIN_NAMES = ("under 1.5 yd", "1.5 to 3", "3 to 6", "over 6")


# ---------------------------------------------------------------- gaps
def gaps(A, B, best=False):
    """Every row of A against every row of B, as a share of the length. best: with the best possible turn about the start."""
    n = A.shape[1] // 2; sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1); ax, ay, bx, by = A[:, :n], A[:, n:], B[:, :n], B[:, n:]
    if best:
        a, b = ax + 1j * ay, bx + 1j * by; top = np.maximum(np.abs(a @ b.conj().T), np.abs(a @ b.T))
    else:
        top = ax @ bx.T + np.abs(ay @ by.T)
    return np.sqrt(np.maximum(sq - 2 * top, 0) / n)


def pair_gap(A, B):
    return S3.gap(A, B)


# ---------------------------------------------------------------- one play: noise, standing still, raw points
def _init(nm):
    global _NM
    _NM = nm; S3._init(nm)


def w_play(a):
    """tr, segment starts and ends in yards, draws -> noisy shapes (draws, segments, 2 N_PT; same size), standing still next
    to or inside each segment, largest and middle distance from raw to smoothed points."""
    tr, y0, y1, draws = a; k0, s0, _ = C.frame_yards(tr, ST); N = np.full((draws, len(y0), 2 * N_PT), np.nan); i = int(tr["id"])
    X, Y = np.asarray(tr["x"], float), np.asarray(tr["y"], float)
    for d in range(draws):
        rng = np.random.default_rng([20261222, i] if d == 0 else [20261222, i, d]); seed = int(rng.integers(2 ** 31))
        x, y = cutnoise.add_tracking_noise(X, Y, _NM, 0.5, np.random.default_rng(seed)); k, s, q = C.frame_yards(dict(tr, x=x, y=y), ST); f = lambda v: np.interp(np.interp(v, s0, k0), k, s)
        for r, (u, w) in enumerate(zip(f(y0), f(y1))):
            c = C.crop(q, u, w, ST)
            if c is not None:
                P, h = c; z = np.zeros(1, int); e, _, _ = S3.shapes(P, z, z, z, np.array([len(P) - 1]), N_PT, ST.closed_yd); N[d, r] = e[0] / ((len(P) - 1) * h)
    q = np.asarray(tr["k"]) >= 0; xs, ys = smooth(X, Y)[:2]; still = np.array([s0[a] for a, _ in C.still_runs(xs[q], ys[q], ST)]); off = np.hypot(X - xs, Y - ys)[q]
    near = np.array([bool(((still >= u - STILL_YD) & (still <= w + STILL_YD)).any()) for u, w in zip(y0, y1)], bool); top, mid = np.zeros(len(y0)), np.zeros(len(y0))
    for r, (u, w) in enumerate(zip(y0, y1)):
        o = off[max(np.searchsorted(s0, u + 1e-9, "right") - 1, 0): np.searchsorted(s0, w - 1e-9) + 1]; top[r], mid[r] = o.max(), np.median(o)
    return N, near, top, mid


def w_half(a):
    """Step 4's types from one half of the players (same splits and seeds)."""
    X, g, seed = a; return T.Slicer(X, group_weights(g), seed=seed).types(LIMIT)


# ---------------------------------------------------------------- comparisons
def matches(yd, bend, tiny, big, with_bend):
    """tiny x big (row numbers): same length, and same bend if asked."""
    M = np.abs(yd[big][None] / yd[tiny][:, None] - 1) <= SAME_YD + 1e-9
    return M & (np.abs(bend[big][None] - bend[tiny][:, None]) <= SAME_BEND + 1e-9) if with_bend else M


def compare(v, tiny, big, W, player, cnt):
    """Tiny segments that have a match against the average of their matches -> tiny, matched bigger, difference with 95%."""
    has = W.any(1); W = W[has]; t = tiny[has]; use = W.any(0); W = W[:, use].astype(float); b = big[use]; ok = np.isfinite(v[b]); W, b = W[:, ok], b[ok]; d = []
    for c in cnt:
        cb = c[player[b]]; s = W @ cb; k = (s > 0) & np.isfinite(v[t]); wt = c[player[t]][k]; m = (W[k] @ (cb * v[b])) / s[k]; tot = wt.sum(); d.append((wt @ v[t][k] / tot, wt @ m / tot) if tot else (np.nan, np.nan))
    d = np.array(d); return d[0, 0], d[0, 1], d[:, 0] - d[:, 1]


def thirds(X, yd, rng, reps=THIRDS):
    """Gap between the average shapes of the shortest and longest thirds, and the same for random thirds (middle, 95%)."""
    k = len(yd) // 3; f = lambda o: gaps(X[o[:k]].mean(0)[None], X[o[-k:]].mean(0)[None])[0, 0]; r = [f(rng.permutation(len(yd))) for _ in range(reps)]
    return f(np.argsort(yd, kind="stable")), np.median(r), np.quantile(r, .95)


def two_players(i, j, player, n, rng):
    """n random pairs, one row from i and one from j, different players."""
    a, b = rng.choice(i, 4 * n), rng.choice(j, 4 * n); k = player[a] != player[b]; return a[k][:n], b[k][:n]


# ---------------------------------------------------------------- drawings
def panel(ax, x, c, lw, title, tc=INK2):
    n = len(x) // 2; ax.plot(x[:n], x[n:], color=c, lw=lw); ax.plot(0, 0, "o", ms=4, mfc=SURF, mec=INK); ax.set_title(title, fontsize=7, color=tc); ax.set_xticks([]); ax.set_yticks([])


def frame(axs, xs):
    """One scale for a row of shapes."""
    X = np.array(xs); n = X.shape[1] // 2; lo, hi = X[:, :n].min() - .05, X[:, :n].max() + .05; h = max(np.abs(X[:, n:]).max() * 1.15, .14)
    for ax in axs:
        ax.set_xlim(lo, hi); ax.set_ylim(-h, h); ax.set_aspect("equal")


def draw_rows(a):
    """rows: (type title, average shape, [(shape, title)]). Two blocks side by side."""
    f, head, rows, K, blocks = a
    plt, _ = _plt(); R = int(np.ceil(len(rows) / blocks)); fig, axs = plt.subplots(R, blocks * (K + 1), figsize=(1.75 * blocks * (K + 1), 1.05 * R + 1), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for r, (t, c, ex) in enumerate(rows):
        row = axs[r % R, (K + 1) * (r // R):(K + 1) * (r // R + 1)]; [ax.axis("on") for ax in row[:len(ex) + 1]]; panel(row[0], c, ORANGE, 2.2, t, INK)
        for ax, (x, s) in zip(row[1:], ex):
            panel(ax, x, BLUE, 1.4, s)
        frame(row[:len(ex) + 1], [c] + [x for x, _ in ex])
    fig.suptitle(head, fontsize=11); fig.tight_layout(rect=(0, 0, 1, 1 - .5 / (1.05 * R + 1))); fig.savefig(f, dpi=70); plt.close(fig)


def draw_tiny(a):
    """One page per tiny type: its average shape, then each segment above the whole play it came from."""
    f, pages, example = a
    plt, _ = _plt(); from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(f) as pdf:
        for q, (head, c, segs) in enumerate(pages):
            n = len(segs) + 1; fig, axs = plt.subplots(2, max(n, 3), figsize=(2.7 * max(n, 3), 5.8), height_ratios=[1, 1.7], squeeze=False); [ax.axis("off") for ax in axs.ravel()]
            axs[0, 0].axis("on"); panel(axs[0, 0], c, ORANGE, 2.4, "average shape", INK)
            for k, (x, t, P, u, w) in enumerate(segs, 1):
                axs[0, k].axis("on"); panel(axs[0, k], x, BLUE, 1.6, t); ax = axs[1, k]; ax.axis("on"); ax.plot(*P.T, color="#8a897f", lw=1.3); ax.plot(*P[u:w + 1].T, color=ORANGE, lw=2.8); ax.plot(*P[0], "o", ms=6, mfc=SURF, mec=INK); ax.set_aspect("equal", adjustable="datalim"); ax.tick_params(labelsize=6); ax.grid(color="#e1e0d9", lw=.5)
            frame(axs[0, :n], [c] + [s[0] for s in segs]); fig.suptitle(head + "\nTop: same size, mirrored ones flipped back. Bottom: the whole play in yards, the segment in orange, white dot = start", fontsize=9); fig.tight_layout(); pdf.savefig(fig)
            if example and q == 0:
                fig.savefig(f.with_name("tiny_types_example.png"), dpi=70)
            plt.close(fig)


# ---------------------------------------------------------------- run
def run(cfg, workers):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:6.0f} s  {s}", flush=True); od = out_dir(cfg, "reports", "path", "step5"); s4 = od.parent / "step4"
    allt = pd.read_parquet(s4 / "segment_types.parquet"); pick = lambda m: allt[(allt.method == m) & (allt.level == L) & np.isclose(allt.limit, LIMIT)].reset_index(drop=True); shapes4 = np.load(s4 / "average_shapes.npz"); T4 = pd.read_csv(s4 / "types.csv")
    # ---- second option, copied as saved
    so = od / "second_option"; so.mkdir(exist_ok=True); pick(SECOND).to_parquet(so / "segment_types.parquet", index=False); np.savez_compressed(so / "average_shapes.npz", shapes=shapes4[f"{SECOND}|{L}|4%"]); T4[(T4.method == SECOND) & (T4.level == L) & np.isclose(T4.limit, LIMIT)].to_csv(so / "types.csv", index=False)
    shutil.copy(s4 / f"types_{L}_{SECOND.replace(' ', '_')}_4pct.png", so)
    # ---- the saved types, checked against the segments
    D = S3.Data(cfg); t, sh = D.segs(D.cuts[M, L]); X = sh["same size"]; Z = pick(M); C0 = shapes4[f"{M}|{L}|4%"]; K = len(C0); assert len(Z) == len(t) and (Z.id.to_numpy() == D.ids[t.play]).all() and (Z.i0.to_numpy() == t.i0.to_numpy()).all()
    lab_all, _, g1, _ = T.nearest(X, C0); assert (lab_all + 1 == Z.type.to_numpy()).all() and np.allclose(g1, Z.gap)
    t = t.assign(type=Z.type.to_numpy(), mirrored=Z.mirrored.to_numpy(), gap=Z.gap.to_numpy(), start=t.i0 * D.h[t.play], first=t.i0 == 0); use = Z.used_to_make_types.to_numpy(); extra = t[~use].groupby("type").size().reindex(range(1, K + 1), fill_value=0)
    X = X[use]; t = t[use].reset_index(drop=True); lab = t.type.to_numpy() - 1; g = t.g.to_numpy(); player = t.player.to_numpy(); yd = t.yd.to_numpy(); F = X.copy(); F[t.mirrored.to_numpy(), N_PT:] *= -1
    by = t.groupby("type"); n_seg, n_pl = by.size().to_numpy(), by.player.nunique().to_numpy(); assert len(n_seg) == K; is_tiny = n_pl < TINY; tiny, big = np.flatnonzero(is_tiny[lab]), np.flatnonzero(~is_tiny[lab]); t["bend"] = bend = 1 - t.line.to_numpy() / yd; t["closed"] = t.line < ST.closed_yd
    say(f"{K} types, {is_tiny.sum()} tiny with {len(tiny)} segments")
    # ---- noise, standing still, raw points
    trs = data.game_trajectories(data.game_units(cfg).query("unit_id in @D.ids"), cfg, pre_snap=True); assert_dev(trs); trs = {q["id"]: q for q in trs}; p = t.play.to_numpy(); u = np.unique(p); at = np.searchsorted(p, np.r_[u, u[-1] + 1]); y0, y1 = (t.i0 * D.h[p]).to_numpy(), (t.i1 * D.h[p]).to_numpy()
    with Pool(workers, initializer=_init, initargs=(cutnoise.noise_model(cfg),)) as pool:
        r = pool.map(w_play, [(trs[D.ids[q]], y0[at[k]:at[k + 1]], y1[at[k]:at[k + 1]], DRAWS) for k, q in enumerate(u)], chunksize=25)
        N = np.concatenate([x[0] for x in r], 1); t["still"], t["raw_max"], t["raw_mid"] = (np.concatenate([x[i] for x in r]) for i in (1, 2, 3)); say("noise, standing still, raw points")
        # ---- types from each half of the players
        up, first = np.unique(D.player, return_index=True); ug = D.g[first]; q = ug != "LB"; rng = np.random.default_rng(4); half = [up[q][TS.halves(up[q], ug[q], rng)] for _ in range(REPS)]; jobs, inside = [], []
        for h, hp in enumerate(half):
            A = np.isin(player, hp)
            for m in (A, ~A):
                jobs.append((X[m], g[m], 1 + h)); inside.append(m)
        H = pool.map(w_half, jobs, chunksize=1)
    say("types from each half"); keep, ng = np.zeros((DRAWS, len(t))), np.zeros((DRAWS, len(t)))
    for d in range(DRAWS):
        ok = np.isfinite(N[d]).all(1); keep[d] = ng[d] = np.nan; keep[d, ok] = T.nearest(N[d][ok], C0)[0] == lab[ok]; ng[d, ok] = pair_gap(N[d][ok], X[ok])
    t["keep"], t["noise_gap"], t["noise_over"] = np.nanmean(keep, 0), np.nanmean(ng, 0), np.where(np.isfinite(ng).any(0), np.nanmean(np.where(np.isfinite(ng), ng > LIMIT, np.nan), 0), np.nan)
    # ---- gaps between types and to the closest bigger type, both turning rules
    mid = by.yd.median().to_numpy(); G = {"current": gaps(C0, C0), "best": gaps(C0, C0, True)}; bt = np.flatnonzero(~is_tiny); near = {}
    for k, v in G.items():
        np.fill_diagonal(v, 0); w = v + np.where(np.eye(K, dtype=bool), np.inf, 0); near[k] = (w.argmin(1), w.min(1), bt[w[:, bt].argmin(1)], w[:, bt].min(1)); s = gaps(X, C0[bt], k == "best"); s[bt[None] == lab[:, None]] = np.inf; t[f"big_{k}"] = s.min(1)
        pd.DataFrame(v * 100, index=range(1, K + 1), columns=range(1, K + 1)).rename_axis("type, gap in %").to_csv(od / f"gaps_between_types_{k}_turn.csv", float_format="%.3f"); pd.DataFrame(v * mid[:, None], index=range(1, K + 1), columns=range(1, K + 1)).rename_axis("type, gap in yards at the row type's middle length").to_csv(od / f"gaps_between_types_{k}_turn_yards.csv", float_format="%.4f")
    # ---- the half check, per type
    own = np.array([np.bincount(np.unique(np.c_[lab[m], player[m]], axis=0)[:, 0], minlength=K) for m in inside]); HG = {k: np.array([gaps(C0, h, k == "best").min(1) for h in H]) for k in G}; none = own == 0; half_row = {}
    for k in G:
        for nm, m in (("none", none), ("some", ~none)):
            half_row[f"half_{nm}_{k}"] = np.array([HG[k][m[:, j], j].mean() if m[:, j].any() else np.nan for j in range(K)])
    # ---- part 1 table
    A = pd.DataFrame({"type": range(1, K + 1), "tiny": is_tiny, "share %": T4[(T4.method == M) & (T4.level == L) & np.isclose(T4.limit, LIMIT)]["share %"].to_numpy(), "segments": n_seg, "players": n_pl, "plays": by.play.nunique().to_numpy(), "last or LB segments": extra.to_numpy()})
    for z in POS:
        A[f"{z} segments"] = by.g.apply(lambda v: int((v == z).sum())).to_numpy()
    for nm, qq in (("yd min", 0), ("yd p10", .1), ("yd middle", .5), ("yd p90", .9), ("yd max", 1)):
        A[nm] = by.yd.quantile(qq).to_numpy()
    A["first segment %"], A["yards in, middle"], A["bend %, middle"], A["turned by farthest point %"] = 100 * by["first"].mean().to_numpy(), by.start.median().to_numpy(), 100 * by.bend.median().to_numpy(), 100 * by.closed.mean().to_numpy()
    for k in G:
        A[f"closest type, {k} turn"], A[f"gap to it %, {k} turn"], A[f"closest bigger type, {k} turn"], A[f"gap to that %, {k} turn"] = near[k][0] + 1, 100 * near[k][1], near[k][2] + 1, 100 * near[k][3]
    A["gap to closest, yd, current turn"] = near["current"][1] * mid
    for c, qq in (("middle", .5), ("90%", .9), ("largest", 1)):
        A[f"gap to average %, {c}"] = 100 * by.gap.quantile(qq).to_numpy(); A[f"gap to average yd, {c}"] = (t.gap * t.yd).groupby(t.type).quantile(qq).to_numpy()
    rg = np.random.default_rng(5); rows = [np.flatnonzero(lab == j) for j in range(K)]; ins, nxt = np.full(K, np.nan), np.full(K, np.nan)
    for j in range(K):
        if n_pl[j] > 1:
            a, b = two_players(rows[j], rows[j], player, N_PAIR, rg); ins[j] = np.median(pair_gap(X[a], X[b]))
        a, b = two_players(rows[j], rows[near["current"][0][j]], player, N_PAIR, rg); nxt[j] = np.median(pair_gap(X[a], X[b])) if len(a) else np.nan
    a, b = two_players(np.arange(len(t)), np.arange(len(t)), player, 50000, rg); every = np.median(pair_gap(X[a], X[b])); A["random pairs inside %"], A["pairs with the closest type %"] = 100 * ins, 100 * nxt
    for c, v in (("keep", "keeps type after noise %"), ("noise_over", "noise gap over 4% %"), ("still", "standing still inside or beside %")):
        A[v] = 100 * by[c].mean().to_numpy()
    A["noise gap %"], A["raw to smoothed, largest, yd"] = 100 * by.noise_gap.mean().to_numpy(), by.raw_max.mean().to_numpy()
    for k, v in half_row.items():
        A[f"closest type in halves with {'none' if 'none' in k else 'some'} of its players, %, {k.split('_')[2]} turn"] = 100 * v
    A["halves with none of its players"] = none.sum(0); A.to_csv(od / "all_types.csv", index=False, float_format="%.4f")
    (od / "all_types.md").write_text(f"# All {K} types\n\n{M}, {L}, 4%, as saved in step 4. Every column, with more, is in all_types.csv. Tiny = fewer than {TINY} players.\n\n" + md(A[["type", "tiny", "share %", "segments", "players", "plays", "last or LB segments", *(f"{z} segments" for z in POS), "yd min", "yd middle", "yd max", "first segment %", "yards in, middle", "bend %, middle", "closest type, current turn", "gap to it %, current turn", "closest type, best turn", "gap to it %, best turn"]].assign(tiny=np.where(is_tiny, "yes", "")), ".2f") + "\n")
    # ---- part 2 map
    from scipy.stats import spearmanr
    from sklearn.manifold import MDS
    iu = np.triu_indices(K, 1); fit = MDS(2, metric_mds=True, metric="precomputed", n_init=20, init="random", random_state=0).fit(G["current"]); Y = fit.embedding_; dd = np.hypot(*(Y[iu[0]] - Y[iu[1]]).T); real = G["current"][iu]; keeps = spearmanr(dd, real)[0], np.median(np.abs(dd - real)), np.mean([len(set(np.argsort(np.hypot(*(Y - Y[j]).T))[1:6]) & set(np.argsort(G["current"][j])[1:6])) for j in range(K)]) / 5
    plt, _ = _plt(); fig, ax = plt.subplots(figsize=(15, 13)); [ax.scatter(*(100 * Y[m]).T, s=170 + 2500 * n_seg[m] / n_seg.max(), color=c, alpha=.45, lw=0, label=lb) for m, c, lb in ((~is_tiny, BLUE, "bigger types"), (is_tiny, ORANGE, "tiny types"))]; [ax.annotate(str(j + 1), 100 * Y[j], ha="center", va="center", fontsize=7) for j in range(K)]
    ax.set_aspect("equal"); lg = ax.legend(frameon=False); [h.set_sizes([60]) for h in lg.legend_handles]; ax.set_xlabel("distance on the map = gap in % of length, roughly"); ax.set_title(f"All {K} types by the gap between their average shapes (current turning rule). Dot size = segments.\nRank correlation with the real gaps {keeps[0]:.2f}; {100 * keeps[2]:.0f}% of each type's 5 closest types are among its 5 closest on the map", fontsize=11); fig.tight_layout(); fig.savefig(od / "map.png", dpi=75); plt.close(fig); say("table and map")
    # ---- part 3, types with at least 50 segments
    W3 = []; b50 = np.flatnonzero(n_seg >= BIG50); fig, axs = plt.subplots(int(np.ceil(len(b50) / 3)), 12, figsize=(22, 1.5 * np.ceil(len(b50) / 3) + 1), squeeze=False); [ax.axis("off") for ax in axs.ravel()]
    for q, j in enumerate(b50):
        i = rows[j]; wt = group_weights(g[i]); mu = wt @ F[i] / wt.sum(); e, V = np.linalg.eigh(((F[i] - mu) * (wt / wt.sum())[:, None]).T @ (F[i] - mu)); e, V = np.maximum(e[::-1], 0), V[:, ::-1]; a, b, c = thirds(F[i], yd[i], np.random.default_rng(6)); o = np.sort(yd[i]); k = len(i) // 3
        W3.append({"type": j + 1, "segments": len(i), "way 1 %": 100 * e[0] / e.sum(), "way 2 %": 100 * e[1] / e.sum(), "way 3 %": 100 * e[2] / e.sum(), "shortest third, yd": np.median(o[:k]), "longest third, yd": np.median(o[-k:]), "gap between them %": 100 * a, "random thirds %": 100 * b, "random thirds, 95% are under %": 100 * c, "more than chance": "yes" if a > c else ""})
        for h in range(4):
            ax = axs[q // 3, 4 * (q % 3) + h]; ax.axis("on")
            if h == 0:
                panel(ax, mu, ORANGE, 2.2, f"type {j + 1}: average", INK); frame([ax], F[i][:200])
            else:
                z = 2 * np.sqrt(e[h - 1]) * V[:, h - 1]; ax.plot((mu - z)[:N_PT], (mu - z)[N_PT:], color="#8a897f", lw=1.3); panel(ax, mu + z, BLUE, 1.3, f"way {h}, {100 * e[h - 1] / e.sum():.0f}%"); frame([ax], F[i][:200])
    fig.suptitle("How segments differ inside each type with at least 50 segments: the average, then each way pushed 2 spreads to either side", fontsize=11); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(od / "ways_inside.png", dpi=60); plt.close(fig); W3 = pd.DataFrame(W3)
    # ---- part 4: tiny against bigger
    pl = np.unique(player); cnt = np.r_[np.ones((1, player.max() + 1), int), [np.bincount(np.random.default_rng(i).choice(pl, len(pl)), minlength=player.max() + 1) for i in range(BOOT)]]; MM = [matches(yd, bend, tiny, big, w) for w in (False, True)]
    V = [("bend, % of length lost", 100 * bend), ("up to 1.1 yd, %", 100. * (yd <= NEAR_MIN)), ("turned by its farthest point, %", 100. * t.closed), ("gap to its own average, %", 100 * t.gap), ("gap to the closest bigger type, current turn, %", 100 * t.big_current), ("same, best turn, %", 100 * t.big_best), ("drop from the best turn, %", 100 * (t.big_current - t.big_best)),
         ("gap to the closest bigger type, current turn, yd", t.big_current * yd), ("same, best turn, yd", t.big_best * yd), ("within 4% of a bigger type, current turn, %", 100. * (t.big_current <= LIMIT)), ("same, best turn, % ", 100. * (t.big_best <= LIMIT)), ("keeps its type after noise, %", 100 * t.keep), ("noise gap, % of length", 100 * t.noise_gap), ("noise gap, yd", t.noise_gap * yd), ("the 4% limit, yd", LIMIT * yd), ("noise gap over the 4% limit, %", 100 * t.noise_over),
         ("standing still inside or beside, %", 100. * t.still), ("first segment of the play, %", 100. * t["first"]), ("raw to smoothed, largest, yd", t.raw_max), ("raw to smoothed, middle, yd", t.raw_mid)]
    P4 = []; f3 = lambda v: f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}"
    for nm, v in V:
        v = np.asarray(v, float); row = {"measured per segment (averages)": nm, "tiny, all": f3(np.nanmean(v[tiny])), "bigger, all": f3(np.nanmean(v[big]))}
        for lb, W in zip(("length", "length and bend"), MM):
            a, b, d = compare(v, tiny, big, W, player, cnt); row |= {f"tiny ({lb})": f3(a), f"bigger, same {lb}": f3(b), f"tiny - bigger ({lb}, 95%)": f"{f3(d[0])} ({f3(np.nanquantile(d[1:], .025))} to {f3(np.nanquantile(d[1:], .975))})"}
        P4.append(row)
    Mt = pd.DataFrame([{"compared at the same": lb, "tiny segments with a match": int(W.any(1).sum()), "tiny segments without one": int((~W.any(1)).sum()), "middle number of matches": np.median(W.sum(1)[W.any(1)]), "different bigger-type segments used": int(W.any(0).sum()), "tiny types with a match": len(np.unique(lab[tiny[W.any(1)]]))} for lb, W in zip(("length", "length and bend"), MM)]); say("comparisons")
    E = [{"types": nm, "number": int(m.sum()), **{f"{h}, {k} turn": int((near[k][3][m] <= LIMIT).sum()) for h, k in (("within 4% of a bigger type", "current"), ("within 4% of a bigger type", "best"))}, "middle gap %, current turn": 100 * np.median(near["current"][3][m]), "middle gap %, best turn": 100 * np.median(near["best"][3][m])} for nm, m in (("tiny, to the closest bigger type", is_tiny), ("bigger, to the closest other bigger type", ~is_tiny))]
    Hf = []
    for nm, m in (("tiny, one player", is_tiny & (n_pl == 1)), ("tiny, 2 to 9 players", is_tiny & (n_pl > 1)), ("all tiny", is_tiny), ("bigger", ~is_tiny)):
        for wh, z in (("none of its players", none), ("some of its players", ~none)):
            if wh[0] == "s" and "one player" in nm:
                continue
            z = z & m[None]; z = z & ~((n_pl == 1)[None] & (wh[0] == "s")); row = {"types": nm, "halves with": wh, "types counted": int(z.any(0).sum()), "type and half pairs": int(z.sum())}
            for k in G:
                v = HG[k][z]; row |= {f"middle gap %, {k} turn": 100 * np.median(v) if len(v) else np.nan, f"within 2%, {k}, % of pairs": 100 * np.mean(v <= .02) if len(v) else np.nan, f"within 4%, {k}, % of pairs": 100 * np.mean(v <= .04) if len(v) else np.nan}
            Hf.append(row)
    bn = np.digitize(yd, BINS[1:-1]); Ln = pd.DataFrame([{"length": nm, "segments": int((bn == q).sum()), "types with a segment here": len(np.unique(lab[bn == q])), "tiny ones": int(is_tiny[np.unique(lab[bn == q])].sum()), "segments in tiny types": int(is_tiny[lab[bn == q]].sum()), "% of the segments here": 100 * is_tiny[lab[bn == q]].mean(), "bend %, middle": 100 * np.median(bend[bn == q]), "turned by farthest point %": 100 * t.closed.to_numpy()[bn == q].mean()} for q, nm in enumerate(BIN_NAMES)])
    # ---- drawings
    jobs = []; per = 40; ex = lambda j, k, r: [(F[i], f"{g[i]}, {yd[i]:.1f} yd") for i in (lambda z: z[np.unique(player[z], return_index=True)[1]])(r.permutation(rows[j]))[:]][:k]; r1 = np.random.default_rng(0)
    for s in range(0, K, per):
        w = []
        for j in range(s, min(s + per, K)):
            e = ex(j, 99, r1); w.append((f"type {j + 1}: {n_seg[j]} seg, {n_pl[j]} pl", C0[j], [e[i] for i in r1.permutation(len(e))[:5]]))
        jobs.append((od / f"all_types_{s // per + 1}.png", f"Types {s + 1} to {min(s + per, K)}. Orange = average shape, blue = real segments from different players, same size, mirrored ones flipped back", w, 5, 2))
    for s in range(0, len(bt), 23):
        w = [(f"type {j + 1}: {n_seg[j]} seg", C0[j], [(F[i], f"{100 * t.gap[i]:.1f}%, {t.gap[i] * yd[i]:.2f} yd") for i in rows[j][np.argsort(t.gap.to_numpy()[rows[j]], kind="stable")][np.unique(np.linspace(0, n_seg[j] - 1, 11).astype(int))]]) for j in bt[s:s + 23]]
        jobs.append((od / f"range_{s // 23 + 1}.png", "Bigger types: orange = average shape, then segments from the closest to the farthest, evenly spaced. Above each: its gap to the average", w, 11, 1))
    tt = np.flatnonzero(is_tiny); pg = [(f"Type {j + 1}: {n_seg[j]} segments, {n_pl[j]} players", C0[j], [(F[i], f"{g[i]}, {yd[i]:.2f} yd, {t.start[i]:.1f} yd in", D.F[D.off[p[i]]:D.off[p[i] + 1]], int(t.i0[i]), int(t.i1[i])) for i in rows[j]]) for j in tt]; ch = np.array_split(np.arange(len(tt)), 4); tj = [(od / f"tiny_types_{k + 1}.pdf", [pg[i] for i in c], k == 0) for k, c in enumerate(ch)]
    with Pool(min(workers, 8)) as pool:
        x, y = pool.map_async(draw_rows, jobs, chunksize=1), pool.map_async(draw_tiny, tj, chunksize=1); x.get(); y.get()
    say("drawings"); t.drop(columns=["game", "last"]).assign(id=D.ids[p], tiny=is_tiny[lab]).drop(columns=["play", "player"]).to_parquet(od / "segments.parquet", index=False)
    # ---- report
    im = lambda f: f"![]({f})"; B3 = A[~A.tiny]; q3 = lambda c, d=B3: f"{d[c].median():.2f}"
    S3t = pd.DataFrame([{"types": nm, "number": len(d), **{c: f"{d[c].median():.2f} ({d[c].quantile(.1):.2f} to {d[c].quantile(.9):.2f})" for c in ("gap to average %, middle", "gap to average %, 90%", "gap to average %, largest", "gap to average yd, middle", "gap to average yd, 90%", "gap to average yd, largest", "random pairs inside %", "pairs with the closest type %")}} for nm, d in (("20 largest", A.iloc[:20]), ("all bigger", B3), ("tiny, 2 players or more", A[A.tiny & (A.players > 1)]))])
    c20 = ["type", "segments", "gap to average %, middle", "gap to average %, 90%", "gap to average %, largest", "gap to average yd, middle", "gap to average yd, 90%", "gap to average yd, largest", "random pairs inside %", "pairs with the closest type %"]
    R = [f"# Path strategy, step 5: what is in the {K} types?", "", f"{M}, {L}, 4%, from step 4's full run, exactly as saved. {len(t):,} segments that made the types, {len(np.unique(player))} development players. Last segments and LB are left out ({int(extra.sum()):,}; {int(extra[is_tiny].sum())} of them have a tiny type). Settings: LOG.md, 2026-12-22. Measurements only: no type was changed, sorted into kinds or named.", "", "<!-- SUMMARY -->", "",
         "## 1. All types", "", "One row per type: [all_types.md](all_types.md), every column in all_types.csv. Drawings: " + ", ".join(f"[{j[0].stem.replace('_', ' ')}]({j[0].name})" for j in jobs if "all" in j[0].name) + ".", "",
         "## 2. How far apart are they?", "", "Gaps between every two average shapes, under both turning rules, in % and in yards at the row type's own middle length: gaps_between_types_*.csv. Each type's closest type is in all_types.md.", "", md(pd.DataFrame(E), ".2f"), "", "The best turn always lowers a gap, so only the comparison between the two rows means something.", "", im("map.png"), "", f"The map keeps the order of the gaps with rank correlation {keeps[0]:.2f}. The middle error is {100 * keeps[1]:.1f}% of the length, and {100 * keeps[2]:.0f}% of each type's 5 closest types are among its 5 closest on the map. Use the saved gaps for exact numbers.", "",
         "## 3. How wide is each type?", "", f"Middle over types (10% to 90% of types). Random pairs are from different players. **Random pairs from all segments: {100 * every:.2f}%.**", "", md(S3t), "", "### The 20 largest types", "", md(A.iloc[:20][c20], ".2f"), "", "Closest to farthest: " + ", ".join(f"[{j[0].stem}]({j[0].name})" for j in jobs if "range" in j[0].name) + ".", "",
         f"### Ways segments differ, and length ({len(b50)} types with at least {BIG50} segments)", "", md(W3, ".2f"), "", im("ways_inside.png"), "",
         "## 4. The tiny types", "", "### How many matches each comparison has", "", md(Mt, ".0f"), "", "### Tiny against bigger types' segments", "", "Same length = within 5%. Same bend = share of length lost within 5 points. For a bigger type's segment, the closest bigger type leaves out its own. A large raw-to-smoothed distance can come from a real sharp bend, so it is not an error by itself.", "", md(pd.DataFrame(P4)), "",
         "### Do they show up in types made from half the players?", "", f"Step 4's {REPS} splits, both halves ({np.mean([len(h) for h in H]):.1f} types per half). Gap from the type's average shape to the closest type of that half. One-player types count only in halves without that player.", "", md(pd.DataFrame(Hf), ".1f"), "", "### By length", "", "A type counts in every length group where it has a segment.", "", md(Ln, ".1f"), "", "Every tiny type with all its segments and plays: " + ", ".join(f"[{j[0].stem}]({j[0].name})" for j in tj) + ".", "", im("tiny_types_example.png"), "",
         "## Files", "", "- segments.parquet: every measurement per segment. second_option/: the D yards, few, 4% types, as saved in step 4.", ""]
    (od / "report.md").write_text("\n".join(R)); say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); run(load_config(), ap.parse_args().workers)
