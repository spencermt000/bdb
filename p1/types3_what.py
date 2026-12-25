"""v3.0 analyses 4: what are the sliding window's types? (CLAUDE_v3.0_analyses.md section 8, LOG.md 2026-12-24.) Run types3_make first. Limit 0.75, picked by the user for this analysis. Trial types, numbers only.

    .venv/bin/python -m p1.types3_what            -> out/reports/v3/analyses/4_the_types/
    .venv/bin/python -m p1.types3_what pictures   -> a page per type, and the two maps"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool

import numba
import numpy as np
import pandas as pd
from numba import njit, prange

from . import check1_setup as S1, feat3_final as X3, fixed4 as F, types3_make as K, types3_runs as X
from .feat3_setup import COL

LIMIT, NEAR, SHUFFLES, ORDERS = .75, 3, 1000, 100
SIZE = {"speed": "9", "angle": "20"}; TIMES, MORE = 1.5, {"speed": .5, "angle": 10.}
POS = ("WR", "TE", "DB", "EDGE", "DL", "OL")


# ================================================================ stronger types nearby
def stronger(size, more):
    """size: middle turn or speed change of types 0, 1, 2, ... -> types x types: is the second clearly stronger than the first? Still is never part of it."""
    s = np.asarray(size, float); O = (s[None] >= TIMES * s[:, None]) & (s[None] - s[:, None] >= more) & (s[None] > s[:, None]); O[0] = O[:, 0] = False; return O


@njit(cache=True)
def near_windows(t, way, off, G):
    """For every window: is there a stronger one the same way within NEAR frames?"""
    O = np.zeros(len(t), np.bool_)
    for i in range(len(off) - 1):
        for w in range(off[i], off[i + 1]):
            for u in range(max(w - NEAR, off[i]), min(w + NEAR + 1, off[i + 1])):
                if G[t[w], t[u]] and way[w] == way[u]: O[w] = True; break
    return O


@njit(cache=True)
def near_runs(a, n, ty, play, t, way, off, G):
    """The same for every run, in the NEAR frames before it and after it. A run goes the way most of its windows go."""
    O = np.zeros(len(a), np.bool_)
    for r in range(len(a)):
        side = np.sign(way[a[r]:a[r] + n[r]].sum()); lo, hi = off[play[r]], off[play[r] + 1]
        for u in list(range(max(a[r] - NEAR, lo), a[r])) + list(range(a[r] + n[r], min(a[r] + n[r] + NEAR, hi))):
            if G[ty[r], t[u]] and way[u] == side: O[r] = True; break
    return O


@njit(parallel=True, cache=True)
def near_luck(t, way, off, O, k, G, few):
    """Share of other plays that have a stronger one the same way within NEAR frames of the same moment. Blank with under `few` plays."""
    out = np.full(len(t), np.nan)
    for i in prange(len(off) - 1):
        for w in range(off[i + 1] - off[i]):
            c = e = 0
            for q in range(k[i]):
                j = O[i, q]; n = off[j + 1] - off[j]
                if n <= w: continue
                c += 1
                for u in range(max(w - NEAR, 0), min(w + NEAR + 1, n)):
                    if G[t[off[i] + w], t[off[j] + u]] and way[off[i] + w] == way[off[j] + u]: e += 1; break
            if c >= few: out[off[i] + w] = e / c
    return out


# ================================================================ what follows what
@njit(cache=True)
def follow(ty, start, m, orders, s):
    """Counts of one run's type and the next one's, as they are and in random order (equal neighbors skipped, average of `orders`)."""
    np.random.seed(s); A, B = np.zeros((m, m)), np.zeros((m, m))
    for i in range(len(start) - 1):
        q = ty[start[i]:start[i + 1]].copy()
        for j in range(len(q) - 1): A[q[j], q[j + 1]] += 1
        for _ in range(orders):
            np.random.shuffle(q)
            for j in range(len(q) - 1):
                if q[j] != q[j + 1]: B[q[j], q[j + 1]] += 1 / orders
    return A, B


def positions_apart(v, pl, pos, rng):
    """v: plays' share of time per type (plays x types), pl: player number, pos: position of each player. -> positions x types: share ÷ the average of the positions, and is it outside the middle 99% of shuffled labels?"""
    P = np.stack([np.bincount(pl, c, len(pos)) for c in v.T], 1) / np.bincount(pl, minlength=len(pos))[:, None]; M = lambda q: np.stack([P[q == p].mean(0) for p in POS])
    with np.errstate(all="ignore"): f = lambda q: (lambda m: m / m.mean(0))(M(q)); real = f(pos); fake = np.stack([f(rng.permutation(pos)) for _ in range(SHUFFLES)]); lo, hi = np.nanquantile(fake, (.005, .995), 0)
    return real, (real < lo) | (real > hi), M(pos)


def on_a_map(D):
    """Gaps between types -> x, y, and how far off the drawn gaps are (0 = perfect)."""
    from sklearn.manifold import MDS
    import warnings
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); m = MDS(2, metric="precomputed", init="random", random_state=0, n_init=20, max_iter=1000, normalized_stress=False); P = m.fit_transform(D)
    i, j = np.triu_indices(len(D), 1); d = np.hypot(*(P[i] - P[j]).T); return P, np.sqrt(((d - D[i, j]) ** 2).sum() / (D[i, j] ** 2).sum()), np.corrcoef(d, D[i, j])[0, 1]


def w_frames(L): return [F.frames(*q) for q in L]


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:4.0f} s  {z}", flush=True); numba.set_num_threads(10); od, _ = K.where("4_the_types"); A, T, M, first, off, U = X.load(); n = np.diff(off); at = np.repeat(np.arange(len(U)), n); S = X.Sums(U.player.to_numpy(), U.position.to_numpy(str), (U.data == "games").to_numpy()); go = ~A.is_still.to_numpy(); w = (S.weight() / n)[at]; say(f"{len(U):,} plays, {go.sum():,} windows that move")
    Y = S1.load("noisy").set_index(["data", "id"]); g = Y.groupby(level=[0, 1], sort=False).indices; k, x, y, xn, yn = (Y[c].to_numpy() for c in ("k", "x", "y", "x_05", "y_05")); rows = [q for d, i in zip(U.data, U.play) for q in (g[d, i],)]; cut = range(0, len(rows), 200); scale = X3.scaling()
    with Pool(9) as pool: N = pool.map_async(X.w_noisy, [(scale, [(k[q], xn[q], yn[q]) for q in rows[i:i + 200]]) for i in cut], chunksize=1); f = [q for o in pool.imap(w_frames, [[(k[q], x[q], y[q]) for q in rows[i:i + 200]] for i in cut]) for q in o]; N = [q for o in N.get() for q in o]
    fo = np.r_[0, np.cumsum([len(q) for q in f])][:-1]; f = np.concatenate(f); P = f[(fo[at] + first)[:, None] + np.arange(F.M + 1)]; assert np.allclose(P[:, :, 2].mean(1), A[COL["1"]], atol=1e-3); Ns, NZ = np.concatenate([q[0] for q in N]), np.concatenate([q[1] for q in N]); say("tracks and noisy copies")
    way_turn = (A["19 side"] == "right").to_numpy().astype(int) - (A["19 side"] == "left").to_numpy(); r = np.radians(P[:, 0, 3])[:, None]; dx, dy = P[:, :, 0] - P[:, :1, 0], P[:, :, 1] - P[:, :1, 1]; px, py = dx * np.cos(r) - dy * np.sin(r), dx * np.sin(r) + dy * np.cos(r); flip = np.where(way_turn < 0, -1, 1)[:, None]
    rng = np.random.default_rng(K.PICK_SEED); pr, npr = X.partners(U.rename(columns={"play": "id"}), np.random.default_rng(K.PICK_SEED)); games = S.games; O, OP, FO, MP, RU, Q = [], [], [], [], [], {}; qs = np.array([.1, .5, .9]); W = K.windows(); fixed = pd.read_csv(K.where("1_same_types")[0] / "types_and_partners.csv"); fixed = fixed[(fixed.limit == LIMIT) & (fixed.set == "sliding")].set_index(["layer", "type"])
    for l in K.LAYERS:
        C = M[l, "sliding", LIMIT]; m = len(C); q = T[l]; t = q[f"sliding {LIMIT:g} type"].to_numpy().astype(np.int64); gap, sec, g2 = (q[f"sliding {LIMIT:g} {c}"].to_numpy() for c in ("gap", "second", "second gap")); tn = np.zeros(len(A), np.int64); z = ~Ns; tn[z] = K.give(NZ[z][:, [X3.FINAL.index(c) for c in K.LAYERS[l]]], C)[0] + 1; v = A[COL[SIZE[l]]].to_numpy(float); size = np.r_[0, [F.quantile(np.abs(v[t == j]), w[t == j], np.array([.5]))[0] for j in range(1, m + 1)]]; way = way_turn if l == "angle" else np.sign(v).astype(int)
        a, ln, ty, p = X.runs(t, off); st = np.r_[np.searchsorted(p, np.arange(len(U))), len(p)]; per = lambda c: np.bincount(p, c, len(U)); wp = lambda c: np.bincount(at, c, len(U)); flick, thru = X.short(ln, ty, p); ver = {}
        for nm, more in (("stronger", MORE[l]), ("stronger, draft's rule", 0.)): G = stronger(size, more); ver[nm] = near_windows(t, way, off, G), near_runs(a, ln, ty, p, t, way, off, G), near_luck(t, way, off, pr, npr, G, S1.FEW), G
        D = F.between(C / 2); xy, off_by, fit = on_a_map(D); MP += [{"layer": l, "type": j + 1, "x": xy[j, 0], "y": xy[j, 1], "gaps off by": off_by, "gaps correlate": fit} for j in range(m)]
        for j in range(1, m + 1):
            e = t == j; er = ty == j; ew = w * e; row = {"layer": l, "type": j, "windows": int(e.sum()), "players": A.player[e].nunique(), "plays": int((wp(e * 1.) > 0).sum())}; tot = wp(go * 1.)
            for nm, num, den in (("share of time, %", wp(e * 1.), tot), ("plays that have it, %", (wp(e * 1.) > 0) * 1., np.ones(len(U))), ("keeps its type, %", wp((e & (tn == j)) * 1.), wp(e * 1.)), ("almost as close to a second, %", wp((e & (g2 <= 1.25 * gap)) * 1.), wp(e * 1.)), ("within the limit, %", wp((e & (gap <= LIMIT)) * 1.), wp(e * 1.)), ("to the right, %", wp((e & (way_turn > 0)) * 1.), wp((e & (way_turn != 0)) * 1.)), ("passed through (1 or 2 frames), % of runs", per((er & (ln <= 2)) * 1.), per(er * 1.)), ("runs of 4 frames or more, %", per((er & (ln >= 4)) * 1.), per(er * 1.))):
                for s, d in S.draws(num, den).items(): row |= {f"{nm}{'' if s == 'both' else ', ' + s}{b}": 100 * c for b, c in zip(("", " low", " high"), X.ends(d[:, 0]).values())}
            for nm, (nw, nr, lu, G) in ver.items():
                ok = e & np.isfinite(lu)
                for c, num, den in ((f"next to a {nm} one, % of windows", wp((e & nw) * 1.), wp(e * 1.)), (f"next to a {nm} one, by luck, %", wp(np.where(ok, lu, 0)), wp(ok * 1.)), (f"on its own, {nm}, % of runs", per((er & (ln >= 4) & ~nr) * 1.), per(er * 1.)), (f"half-view, {nm}, % of runs", per((er & (ln <= 2) & nr) * 1.), per(er * 1.)), (f"on its own, {nm}, % of its time", per(ln * (er & (ln >= 4) & ~nr)), per(ln * er)), (f"half-view, {nm}, % of its time", per(ln * (er & (ln <= 2) & nr)), per(ln * er))):
                    for s, d in S.draws(num, den).items(): row |= {f"{c}{'' if s == 'both' else ', ' + s}{b}": 100 * c_ for b, c_ in zip(("", " low", " high"), X.ends(d[:, 0]).values())}
                row[f"types that are {nm}"] = " ".join(map(str, np.flatnonzero(G[j])))
            for c in (*K.LAYERS[l], "58", "60"):
                val = A[COL[c]].to_numpy(float); ok = e & np.isfinite(val); row |= {f"{COL[c]}, {int(100 * u)}%": b for u, b in zip(qs, F.quantile(val[ok], w[ok], qs))}
            row["size, middle"] = size[j]; wr = S.weight()[p][er]; row["run, middle length"] = F.quantile(ln[er].astype(float), wr, np.array([.5]))[0]; c2 = np.bincount(sec[e], w[e], m + 1); row |= {"second type": int(c2.argmax()), "that one is the second, %": 100 * c2.max() / c2.sum(), "closest average": int(np.argsort(D[j - 1])[1]) + 1, "gap to it": np.sort(D[j - 1])[1], "closest fixed type": int(fixed.at[(l, j), "closest in the other set"]), "gap to the fixed type": fixed.at[(l, j), "gap"]}; O.append(row)
            Q[f"{l}|{j}|path"] = np.stack([ew @ (px * flip), ew @ py]) / ew.sum(); Q[f"{l}|{j}|speed"] = np.stack([F.quantile(P[e, u, 2], w[e], np.array([.1, .9])) for u in range(5)]).T; Q[f"{l}|{j}|speed average"] = ew @ P[:, :, 2] / ew.sum()
        share = np.stack([wp((t == j) * 1.) for j in range(1, m + 1)], 1) / np.maximum(wp(go * 1.), 1)[:, None]
        for s, g_ in (("games", games), ("combine", ~games)):
            u, pl = np.unique(U.player.to_numpy()[g_], return_inverse=True); po = U.position.to_numpy(str)[g_][np.unique(pl, return_index=True)[1]]; real, sure, sh = positions_apart(share[g_], pl, po, rng); OP += [{"layer": l, "side": s, "position": c, "type": j + 1, "share, %": 100 * sh[i, j], "against usual": real[i, j], "above luck": bool(sure[i, j])} for i, c in enumerate(POS) for j in range(m)]
        A_, B_ = follow(ty, st, m + 1, ORDERS, K.PICK_SEED); pa, pb = 100 * A_ / A_.sum(1, keepdims=True), 100 * B_ / np.maximum(B_.sum(1, keepdims=True), 1e-9); FO += [{"layer": l, "from": i, "to": j, "times": int(A_[i, j]), "share, %": pa[i, j], "by luck, %": pb[i, j], "gap between them": D[i - 1, j - 1] if i and j else np.nan} for i in range(m + 1) for j in range(m + 1) if i != j]; mv = (A_ * (1 - np.eye(m + 1)))[1:, 1:]; md = lambda c: (c * D).sum() / c.sum(); b1 = B_[1:, 1:]; RU.append({"layer": l, "gap from one run to the next": md(mv), "in random order": md(b1)}); say(l)
    R = pd.DataFrame(O); R.to_csv(od / "types.csv", index=False); pd.DataFrame(OP).to_csv(od / "positions.csv", index=False); pd.DataFrame(FO).to_csv(od / "follows.csv", index=False); pd.DataFrame(MP).to_csv(od / "map.csv", index=False); pd.DataFrame(RU).to_csv(od / "steps.csv", index=False); np.savez_compressed(od / "averages.npz", **Q); say("saved")


# ================================================================ pictures
def w_page(a):
    from .fixed4_plots import turned
    from .speed_explore import BLUE, INK, INK2, ORANGE, plt
    od, l, j, R, Q, ex, OP = a; e = R; c = lambda k, d=1: f"{e[f'{COL[k]}, 50%']:.{d}f}  ({e[f'{COL[k]}, 10%']:.{d}f} to {e[f'{COL[k]}, 90%']:.{d}f})"; short = {"1": "average speed, yd/s", "7": "% of his top speed in the play", "9": "speed change, yd/s", "36": "average acceleration, yd/s²", "20": "net turn, °", "34": "sideways acceleration, yd/s²", "53": "away from (1) or back to (-1) start", "58": "time since the start, s", "60": "distance from the start, yd"}
    fig = plt.figure(figsize=(18, 8.2)); G = fig.add_gridspec(4, 9, left=.035, right=.99, top=.885, bottom=.06, hspace=.6, wspace=.42, width_ratios=(1.45, 1.45, .12, 1, 1, 1, 1, 1, 1)); fig.suptitle(f"{l.capitalize()} type {j}", x=.035, ha="left", fontsize=17, color=INK, weight="bold"); fig.text(.035, .925, f"{e['share of time, %']:.1f}% of the time (games {e['share of time, %, games']:.1f}%, combine {e['share of time, %, combine']:.1f}%), in {e['plays that have it, %']:.0f}% of plays, {e.players:.0f} players", fontsize=11, color=INK2)
    b = fig.add_subplot(G[:2, 0]); x, y = Q["path"]; b.plot(x, y, "-o", color=BLUE, lw=2.5, ms=5); b.plot(0, 0, "o", mfc="white", mec=ORANGE, mew=2, ms=10); r = max(np.ptp(y), np.ptp(x), .6) * .65; b.set_xlim(x.mean() - r, x.mean() + r); b.set_ylim(y.mean() - r, y.mean() + r); b.set_aspect("equal"); b.set_title("average path, yd", loc="left", fontsize=10); b.tick_params(labelsize=8); b.grid(alpha=.25)
    b = fig.add_subplot(G[:2, 1]); lo, hi = Q["speed"]; b.fill_between(range(5), lo, hi, color=BLUE, alpha=.18, lw=0); b.plot(range(5), Q["speed average"], "-o", color=BLUE, lw=2.5, ms=5); b.set_ylim(0, 11); b.set_xticks(range(5)); b.set_title("average speed, yd/s (band: 10 to 90%)", loc="left", fontsize=10); b.tick_params(labelsize=8); b.grid(alpha=.25)
    top = lambda s: ", ".join(f"{q.position} {q['against usual']:.1f}x" for _, q in OP[(OP.side == s) & OP["above luck"]].sort_values("against usual", ascending=False).iterrows()) or "none above luck"
    T_ = [("Middle (10 to 90%)", None), *[(short[k], c(k, 0 if k in ("7", "20") else 2 if k == "53" else 1)) for k in (*K.LAYERS[l], "58", "60")], ("", None), ("How long, how sure", None), ("middle run", f"{e['run, middle length']:.0f} frames"), ("runs of 1 or 2 frames", f"{e['passed through (1 or 2 frames), % of runs']:.0f}%"), ("on its own / half-view, of runs", f"{e['on its own, stronger, % of runs']:.0f}% / {e['half-view, stronger, % of runs']:.0f}%"), ("keeps its type with noise", f"{e['keeps its type, %']:.0f}%"), ("almost as close to a second", f"{e['almost as close to a second, %']:.0f}%, mostly {e['second type']:.0f}"), ("turns to the right", f"{e['to the right, %']:.0f}%"), ("", None), ("Position against usual, in games", None), (top("games"), None), ("Position against usual, in the combine", None), (top("combine"), None)]
    b = fig.add_subplot(G[2:, :2]); b.axis("off"); b.set_xlim(0, 1); b.set_ylim(0, 1); step = 1 / 20
    for u, (n_, v) in enumerate(T_):
        head = v is None and n_ and not n_.startswith(POS) and n_ != "none above luck"; b.text(0, 1.04 - u * step, n_, fontsize=9.3, color=INK if head else INK2, weight="bold" if head else "normal", va="top")
        if v: b.text(.6, 1.04 - u * step, v, fontsize=9.3, color=INK, va="top")
    for u, (f, i, lab) in enumerate(ex):
        r_, c_ = divmod(u, 6); h = fig.add_subplot(G[2 * r_, 3 + c_]); s = fig.add_subplot(G[2 * r_ + 1, 3 + c_]); x, y = turned(f, i); lo, hi = max(i - 6, 0), min(i + 11, len(f)); h.plot(x[lo:hi], y[lo:hi], color="#b5b4ae", lw=1.5); h.plot(x[i:i + 5], y[i:i + 5], "-o", color=BLUE, lw=2.2, ms=3.5); h.plot(0, 0, "o", mfc="white", mec=ORANGE, mew=1.8, ms=7); h.set_aspect("equal", "datalim"); h.margins(.12); h.set_title(lab, loc="left", fontsize=8.3); h.tick_params(labelsize=7); h.grid(alpha=.2)
        z = np.arange(lo, hi) - i; s.plot(z, f[lo:hi, 2], color="#b5b4ae", lw=1.5); s.plot(range(5), f[i:i + 5, 2], "-o", color=BLUE, lw=2.2, ms=3.5); s.set_ylim(0, 11); s.tick_params(labelsize=7); s.grid(alpha=.2)
        if c_ == 0: h.set_ylabel("path, yd", fontsize=8); s.set_ylabel("speed, yd/s", fontsize=8)
    fig.text(.375, .925, "12 random windows, 12 players. Orange = the window's start, grey = just before and after. Turned to start upward, not flipped.", fontsize=10, color=INK2); fig.savefig(od / "pages" / f"{l}_{j:02d}.png", dpi=85); plt.close(fig)


def the_map(od, l, R, M, L):
    from .speed_explore import INK, INK2, RAMP, plt
    from matplotlib.patches import FancyArrowPatch
    q = M[M.layer == l].set_index("type"); R = R[R.layer == l].set_index("type"); fig, a = plt.subplots(figsize=(11.5, 8.8)); size = 260 + 190 * R["share of time, %"]; v = R["on its own, stronger, % of runs"]; big = L[(L.layer == l) & (L["from"] > 0) & (L.to > 0)]; big = big.assign(more=big["share, %"] - big["by luck, %"]).sort_values("share, %", ascending=False); big = big[big["share, %"] >= 20]
    for _, u in big.iterrows():
        A, B = q.loc[u["from"], ["x", "y"]].astype(float), q.loc[u.to, ["x", "y"]].astype(float); a.add_patch(FancyArrowPatch(tuple(A), tuple(B), connectionstyle="arc3,rad=.14", arrowstyle="-|>", mutation_scale=13, shrinkA=np.sqrt(size[u["from"]]) / 2, shrinkB=np.sqrt(size[u.to]) / 2 + 1, lw=.6 + u["share, %"] / 13, color="#a3a29b", zorder=1))
    a.scatter(q.x, q.y, s=size, c=[RAMP(.08 + .84 * min(z / 60, 1)) for z in v.reindex(q.index)], edgecolor="#fcfcfb", lw=2, zorder=2); k = SIZE[l]
    R = R.apply(lambda c: c.where(c.abs() >= .05, 0.) if c.name in (f"{COL['9']}, 50%", f"{COL['53']}, 50%") else c)
    for j in q.index: a.text(q.x[j], q.y[j], j, ha="center", va="center", fontsize=12, weight="bold", color="white" if v[j] > 33 else INK, zorder=3); a.annotate(f"{R[f'{COL[k]}, 50%'][j] + 0:+.1f} yd/s at {R[COL['1'] + ', 50%'][j]:.1f}" if l == "speed" else f"{R[f'{COL[k]}, 50%'][j]:.0f}°, {R[COL['53'] + ', 50%'][j]:+.1f}", (q.x[j], q.y[j]), xytext=(0, -np.sqrt(size[j]) / 2 - 11), textcoords="offset points", ha="center", fontsize=8.5, color=INK2, zorder=4, bbox=dict(boxstyle="square,pad=.12", fc="#fcfcfb", ec="none", alpha=.85))
    a.set_aspect("equal", "datalim"); a.margins(.16); a.set_xticks([]); a.set_yticks([]); fig.suptitle(f"The {len(q)} {l} types", x=.03, ha="left", fontsize=16, color=INK); what = "speed change at average speed" if l == "speed" else "net turn, and away from (+1) or back to (-1) his start"; a.set_title(f"Close together = alike. Size = share of time. Darker = more of its runs are on its own (0 to 60%).\nArrow = at least 20% of its runs are followed by that one, thicker = more. Under each type: {what} (middle).", loc="left", fontsize=10, color=INK2); fig.tight_layout(); fig.savefig(od / f"map_{l}.png", dpi=110); plt.close(fig)


def pictures():
    od, _ = K.where("4_the_types"); (od / "pages").mkdir(exist_ok=True); R, OP, FO, MP = (pd.read_csv(od / f"{f}.csv") for f in ("types", "positions", "follows", "map")); Z = np.load(od / "averages.npz"); A, T, _, first, off, U = X.load(); at = np.repeat(np.arange(len(U)), np.diff(off)); pl = A.player.to_numpy(); rng = np.random.default_rng(K.PICK_SEED); Y = S1.load("noisy").set_index(["data", "id"]); g = Y.groupby(level=[0, 1], sort=False).indices; k, x, y = (Y[c].to_numpy() for c in "kxy"); J = []
    for r in R.to_dict("records"):
        l, j = r["layer"], r["type"]; e = np.flatnonzero(T[l][f"sliding {LIMIT:g} type"].to_numpy() == j); ps = rng.permutation(np.unique(pl[e]))[:12]; ex = []
        for p in ps: i = rng.choice(e[pl[e] == p]); u = U.loc[at[i]]; q = g[u.data, u.play]; ex.append((F.frames(k[q], x[q], y[q]), int(first[i]), f"{u.position}, {'play' if u.data == 'games' else 'rep'} {u.play}"))
        J.append((od, l, j, pd.Series(r), {c: Z[f"{l}|{j}|{c}"] for c in ("path", "speed", "speed average")}, ex, OP[(OP.layer == l) & (OP.type == j)]))
    with Pool(8) as pool: pool.map(w_page, J, chunksize=1)
    for l in K.LAYERS: the_map(od, l, R, MP, FO)


if __name__ == "__main__":
    pictures() if "pictures" in sys.argv else main()
