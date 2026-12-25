"""Phase 2: drawings for C8, C9, D11 and D13.    .venv/bin/python -m p1.phase2_moves_plots [C8 C9 D11 D13]"""
from . import speedtypes_run as R0  # noqa: F401

import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import load_config, out_dir
from .phase2_freq_plots import C, GRAY, INK, MUTED, NAME
from .phase2_inside import LAYERS, NUMBERS, POSITIONS, SEED, SIDES
from .phase2_rows_plots import cell, save
from .together_run import allowed, tracking


def root(): return out_dir(load_config(), "reports", "phase2")


def head(fig, t, y=.95): fig.suptitle(t, x=.125, ha="left", y=y, fontsize=12, fontweight="bold")


def bare(a): a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]


def nice(c): return c.split("_", 1)[1].replace("_", " ")


# ---------------------------------------------------------------- C8
def c8():
    B = pd.read_csv(root() / "C8/between_players.csv"); P = pd.read_parquet(root() / "pieces.parquet"); P = P[(P.position != "LB") & ~P.cut_off]; k = "between players, %"
    for s in SIDES:
        q = B[(B.data == s) & (B.version == "main") & (B.number == "average")]; fig, ax = plt.subplots(1, 4, figsize=(14, 5), gridspec_kw={"wspace": .25}); head(fig, f"Between-player share of every type, {s}: how much of the spread belongs to the player", 1.0)
        for a, l in zip(ax, LAYERS):
            y = 0; ticks = []
            for p in POSITIONS:
                z = q[(q.layer == l) & (q.position == p)].sort_values(k, ascending=False)
                if not len(z): continue
                v = y + np.arange(len(z)); a.hlines(v, z.low.clip(-30), z.high.clip(upper=60), color=C[l], lw=.8, alpha=.45); a.plot(z[k].clip(-30, 60), v, "o", ms=3, color=C[l]); ticks.append((v.mean(), p)); y += len(z) + 2
            a.axvline(0, color=INK, lw=.8); a.set(xlim=(-30, 60), title=f"{NAME[l]}, {len(q[q.layer == l])} types at a position", xlabel="%"); a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); a.invert_yaxis(); a.tick_params(length=0)
        fig.text(.125, -.03, "One dot per type at a position, with its 95% range. 0 = knowing the player says nothing about how he does the type. Finished pieces, average over the layer's numbers.", fontsize=7.5, color=MUTED); save(fig, root() / f"C8/shares_{s}.png")
        fig, ax = plt.subplots(4, 2, figsize=(12, 13), gridspec_kw={"hspace": .5, "wspace": .12}); head(fig, f"The type with the highest and the lowest between-player share per layer, {s}", .93)
        for i, l in enumerate(LAYERS):
            z = q[q.layer == l].sort_values(k); 
            for a, r in zip(ax[i], (z.iloc[-1], z.iloc[0])):
                n = B[(B.data == s) & (B.version == "main") & (B.layer == l) & (B.position == r.position) & (B.type == r.type) & (B.number != "average")]; c = n.sort_values(k).number.iloc[-1]; w = P[(P.data == s) & (P.layer == l) & (P.position == r.position) & (P.type == r.type)]; m = w.groupby("player")[c].agg(["mean", "size"]); m = m[m["size"] >= 2].sort_values("mean"); at = {p: j for j, p in enumerate(m.index)}; w = w[w.player.isin(m.index)]; a.plot([at[p] for p in w.player], w[c], ".", ms=3, color=C[l], alpha=.35); a.plot(range(len(m)), m["mean"], "_", ms=5, color=INK); a.set_title(f"{NAME[l]} type {int(r.type)}, {r.position}: {r[k]:.1f}% ({r.low:.1f} to {r.high:.1f})", fontsize=8.5); a.set_ylabel(nice(c), fontsize=7.5); a.set_xticks([]); a.set_xlabel(f"{len(m)} players with 2 or more pieces, ordered by their average", fontsize=7, color=MUTED); lo, hi = w[c].quantile([.005, .995]); a.set_ylim(lo - .05 * (hi - lo), hi + .05 * (hi - lo))
        fig.text(.125, .07, "Left: highest, right: lowest. Dots: pieces. Dash: the player's average. Shown: the number with the largest share. Players are ordered by average, so the dashes always rise, also by luck." + (" Before taking away the drill." if s == "combine" else ""), fontsize=7.5, color=MUTED); save(fig, root() / f"C8/highest_lowest_{s}.png")


# ---------------------------------------------------------------- C9
def c9():
    F = pd.read_parquet(root() / "frames.parquet", columns=["data", "id", "frame", "speed_pct_of_play_max"]); F["data"] = F.data.astype(str); F = F.sort_values(["data", "id", "frame"], kind="stable"); V = {k: q.to_numpy() for k, q in F.groupby(["data", "id"]).speed_pct_of_play_max}; P = pd.read_parquet(root() / "pieces.parquet", columns=["data", "id", "player", "position", "layer", "type", "first_frame", "last_frame", "cut_off"]); P = P[(P.position != "LB") & ~P.cut_off & (P.type > 0)]
    for s in SIDES:
        for l in LAYERS:
            q = P[(P.data == s) & (P.layer == l)]; ts = q.type.value_counts().index[:12]; fig, ax = plt.subplots(3, 4, figsize=(13, 8.4), gridspec_kw={"hspace": .45, "wspace": .12}, sharey=True); head(fig, f"His speed during the 12 most common {NAME[l].lower()} types, {s}")
            for a, t in zip(ax.ravel(), ts):
                z = q[q.type == t]; mid = int(np.median(z.last_frame - z.first_frame)); x = np.arange(0, mid + 6); M = np.full((min(len(z), 1500), len(x)), np.nan)
                for i, r in enumerate(z.sample(len(M), random_state=1).itertuples()): v = V[s, r.id]; j = r.first_frame + x; ok = (j >= 0) & (j < len(v)); M[i, ok] = v[j[ok]]
                one = z.drop_duplicates("player").sample(min(20, z.player.nunique()), random_state=2)
                for r in one.itertuples(): v = V[s, r.id]; j = r.first_frame + x; ok = (j >= 0) & (j < len(v)); a.plot(x[ok] / 10, v[j[ok]], color=C[l], lw=.7, alpha=.35)
                a.plot(x / 10, np.nanmean(M, 0), color=INK, lw=1.8); a.axvspan(0, mid / 10, color=GRAY, alpha=.18, lw=0); a.set(xlim=(x[0] / 10, x[-1] / 10), ylim=(0, 105)); a.set_title(f"type {t}, {len(z):,} pieces, {mid / 10:.1f} s", fontsize=8.5)
            fig.text(.125, .05, "% of his highest speed in the play, seconds from the start of the piece. Gray: the type's middle length. Black: average of up to 1,500 pieces. Colored: 20 random pieces from 20 players.", fontsize=7.5, color=MUTED); save(fig, root() / f"C9/speed_{s}_{l}.png", 95)


# ---------------------------------------------------------------- D11
def shown(P, s, l, w):
    """Real examples of a pair: up to 8 plays of 8 players."""
    q = P[(P.data == s) & (P.layer == l) & (P.position == w.position)]; n = q.shift(-1); m = q[(q.type == w["from"]) & (n.type == w["to"]) & (n.id == q.id)]; e = n.loc[m.index, "last_frame"].astype(int); m = m.assign(end=e).sample(frac=1, random_state=3).drop_duplicates("player")[:8]; return [(r.id, r.first_frame, r.last_frame, r.end) for r in m.itertuples()]


def follow_page(a):
    s, l, W = a; fig, ax = plt.subplots(5, 8, figsize=(15, 11), gridspec_kw={"hspace": .5, "wspace": .15, "width_ratios": [1, 1.1] * 4}); head(fig, f"{NAME[l]}, {s}: 20 pairs that follow each other more often than in shuffled order", .94)
    for j, (w, E) in enumerate(W):
        a, b = ax[j // 4, 2 * (j % 4)], ax[j // 4, 2 * (j % 4) + 1]; far = .15
        for x, y, v, f0, f1, f2 in E:
            i = max(f0, f1 - 5); h = np.arctan2(x[f1] - x[i], y[f1] - y[i]) if np.hypot(x[f1] - x[i], y[f1] - y[i]) > .3 else np.arctan2(x[f2] - x[f0], y[f2] - y[f0]); X, Y = x - x[f1], y - y[f1]; X, Y = X * np.cos(h) - Y * np.sin(h), X * np.sin(h) + Y * np.cos(h); k = slice(f0, f2 + 1); X = X * (-1 if X[k][np.abs(X[k]).argmax()] < 0 else 1); a.plot(X[f0:f1 + 1], Y[f0:f1 + 1], color=GRAY, lw=1.1); a.plot(X[f1:f2 + 1], Y[f1:f2 + 1], color=C[l], lw=1.1); far = max(far, np.abs(X[k]).max(), np.abs(Y[k]).max()); t = (np.arange(f0, f2 + 1) - f1) / 10; b.plot(t[:f1 - f0 + 1], v[f0:f1 + 1], color=GRAY, lw=1.1); b.plot(t[f1 - f0:], v[f1:f2 + 1], color=C[l], lw=1.1)
        a.plot(0, 0, "o", ms=2.5, color=INK); a.set(xlim=(-far, far), ylim=(-far, far)); a.set_aspect("equal"); bare(a); a.set_title(f"{w['from']} → {w['to']}, {w.position}\n{int(w.times)} times, {w.ratio:.1f}x ({w.low:.1f} to {w.high:.1f})", fontsize=7.5, loc="left"); a.set_xlabel(f"{2 * far:.1f} yd box", fontsize=6.5, color=MUTED, labelpad=1); b.set(ylim=(0, None)); b.tick_params(labelsize=6, length=0); b.axvline(0, color=INK, lw=.6, ls=":")
    for j in range(len(W), 20): ax[j // 4, 2 * (j % 4)].axis("off"); ax[j // 4, 2 * (j % 4) + 1].axis("off")
    fig.text(.125, .07, "Up to 8 examples from different players. Gray: first piece, color: second piece. Left: the path around the border (black dot), turned so he comes in going up, his widest side to the right. Right: speed, yd/s, seconds from the border. x = real / shuffled.", fontsize=7.5, color=MUTED); save(fig, root() / f"D11/pairs_{s}_{l}.png", 95)


def d11(tr):
    Q = pd.read_csv(root() / "D11/pairs.csv"); Q = Q[(Q.moment == "all") & (Q["more or less"] == "more") & (Q.order == "finished")]; P = pd.read_parquet(root() / "pieces.parquet", columns=["data", "id", "player", "position", "layer", "piece", "type", "first_frame", "last_frame", "cut_off"]); P["data"] = P.data.astype(str); P = P[~P.cut_off].sort_values(["data", "layer", "id", "piece"], kind="stable").reset_index(drop=True); J = []
    from .speed import speed_accel
    for s in SIDES:
        for l in LAYERS:
            W = []
            for _, w in Q[(Q.data == s) & (Q.layer == l)].sort_values("low", ascending=False)[:20].iterrows():
                E = []
                for i, f0, f1, f2 in shown(P, s, l, w): t = tr[s, i]; z = np.asarray(t["k"]) >= 0; E.append((np.asarray(t["x"], float)[z], np.asarray(t["y"], float)[z], speed_accel(t["x"], t["y"])[0][z], int(f0), int(f1), int(f2)))
                W.append((w, E))
            J.append((s, l, W))
    return J


# ---------------------------------------------------------------- D13
def d13_bars():
    B = pd.read_csv(root() / "D13/boundaries.csv"); fig, ax = plt.subplots(2, 4, figsize=(14, 7), gridspec_kw={"hspace": .45, "wspace": .22}); head(fig, "Agreed boundaries per play: 2 of 3 layers (top), all 3 layers (bottom)")
    for i, g in enumerate(("2 of 3 layers", "all 3 layers")):
        for j, (s, v) in enumerate([(s, v) for s in SIDES for v in ("corner", "saved")]):
            a = ax[i, j]; z = B[(B.data == s) & (B["path cut"] == v) & (B["within, frames"] == 2) & (B.agree == g)].set_index("position").loc[["all", *POSITIONS]]; x = np.arange(7); a.bar(x - .27, z["per play"], .25, color="#2a78d6", label="real"); a.bar(x, z["same clock"], .25, color="#eb6834", label="other players, same clock"); a.bar(x + .27, z["slid"], .25, color=GRAY, label="slid"); a.vlines(x - .27, z.low, z.high, color=INK, lw=1); a.set_xticks(x, z.index, fontsize=7); a.set_title(f"{s}, path cut {'at its corner' if v == 'corner' else 'as saved'}"); a.set_ylim(0, 2.9 if i == 0 else .42); a.tick_params(length=0)
    ax[0, 0].legend(fontsize=7, frameon=False, loc="upper left"); fig.text(.125, .04, "Cuts within 2 frames. Black line: 95% range. Layer 4 doesn't count.", fontsize=7.5, color=MUTED); save(fig, root() / "D13/boundaries.png")


def play_page(a):
    s, p, L = a; fig, ax = plt.subplots(4, 3, figsize=(13, 11), gridspec_kw={"height_ratios": [2.2, 1] * 2, "hspace": .5, "wspace": .15}); head(fig, f"{p}, {s}: 6 random plays with their agreed boundaries (2 of 3 layers)", .95)
    for j, (t, pc, b, corner, lab) in enumerate(L):
        u, x = ax[2 * (j // 3), j % 3], ax[2 * (j // 3) + 1, j % 3]; n = int((np.asarray(t["k"]) >= 0).sum()); cell(u, x, t, pc, n - 1, lab); [q.remove() for q in list(x.texts)]; [q.set_alpha(.75) for q in x.patches]; l0 = u.lines[0].get_xydata()
        for q in list(u.lines): q.remove()
        e = [0, *b, n - 1]
        for i in range(len(e) - 1): u.plot(*l0[e[i]:e[i + 1] + 1].T, color=("#2a78d6", "#eb6834", "#179f72", "#7a5cc0")[i % 4], lw=2)
        for f in b: u.plot(*l0[f], "o", ms=5, color=INK); x.axvline(f, color=INK, lw=1.4)
        x.lines[0].remove(); u.plot(*l0[0], "o", mfc="white", mec=INK, ms=4); x.plot(corner, np.zeros(len(corner)), "v", color=INK, ms=4)
        for r in pc.itertuples():
            if r.last_frame - r.first_frame >= n / 14 and r.layer != "layer4": x.text((r.first_frame + r.last_frame) / 2, LAYERS.index(r.layer), str(r.type), ha="center", va="center", fontsize=6, color="white")
    fig.text(.125, .06, "Colors: moves. Black dots and lines: agreed boundaries, cuts within 2 frames. Strips from the top: path, speed, angle, layer 4 (doesn't count). Triangle: the path cut at its corner. Numbers: types.", fontsize=7.5, color=MUTED); save(fig, root() / f"D13/plays_{s}_{p}.png", 95)


def d13(tr):
    from .phase2_agree import agreed
    K = pd.read_parquet(root() / "D13/cuts.parquet"); P = pd.read_parquet(root() / "pieces.parquet", columns=["data", "id", "layer", "type", "first_frame", "last_frame"]); P["data"] = P.data.astype(str); rng = np.random.default_rng([SEED, 13]); J = []; pick = [(s, p, K[(K.data == s) & (K.position == p)].sample(6, random_state=int(rng.integers(1e6)))) for s in SIDES for p in POSITIONS]; need = {(s, i) for s, _, z in pick for i in z.id}; G = dict(list(P[pd.MultiIndex.from_frame(P[["data", "id"]]).isin(need)].groupby(["data", "id"])))
    for s, p, z in pick: J.append((s, p, [(tr[s, r.id], G[s, r.id], agreed((np.array(r.corner), np.array(r.speed), np.array(r.angle)), r.n, 2), np.array(r.corner), f"{'play' if s == 'games' else 'rep'} {r.id}, {(tr[s, r.id]['drill'] if s == 'combine' else tr[s, r.id]['route']).lower().replace('_', ' ')[:32]}".rstrip(", ")) for r in z.itertuples()]))
    return J


def run(j): f, a = j; {"c8": c8, "c9": c9, "bars": d13_bars, "follow": follow_page, "play": play_page}[f](*a)


def main():
    w = sys.argv[1:] or ["C8", "C9", "D11", "D13"]; cfg = load_config(); J = [("c8", ())] * ("C8" in w) + [("c9", ())] * ("C9" in w) + [("bars", ())] * ("D13" in w)
    if {"D11", "D13"} & set(w): tr = {(t["data"], t["id"]): t for t in tracking(cfg, *allowed(cfg))}; J += [("follow", (a,)) for a in (d11(tr) if "D11" in w else [])] + [("play", (a,)) for a in (d13(tr) if "D13" in w else [])]
    with Pool(6) as p: p.map(run, J, chunksize=1)


if __name__ == "__main__":
    main()
