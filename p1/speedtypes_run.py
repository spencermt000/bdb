"""Speed layer: pilot of one set of types from speed and acceleration (LOG.md, 2026-12-22). Types get numbers only; nothing is chosen here.

    .venv/bin/python -m p1.speedtypes_run          -> out/reports/speed/types/
"""
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from . import cutnoise, data, dip as DIP, pathcut_step3 as S3, pathcut_types as T, speedcut as C, speedtypes as Q, typesplit as TS  # noqa: E402
from .common import load_config, out_dir  # noqa: E402
from .fixedlen import assert_dev  # noqa: E402
from .fixedlen_an import group_weights, wquantile  # noqa: E402
from .pathcut_step4 import HALVINGS, N_LAB, NEAR, REPS, SHOWN, sizes  # noqa: E402
from .speed import speed_accel  # noqa: E402
from .speed_explore import BLUE, INK2, ORANGE, name, pick, plt, save  # noqa: E402
from .speedhold_run import PCT, YDS, md  # noqa: E402

SIX = list(S3.POS)
SIZES = (4000, 8000)
MAIN, FRAMES, SHUF = "way 3", "set frames (21)", "shuffled lengths"
VARIANTS = {"way 3, speed and acceleration": (MAIN, "both"), "set frames (21)": (FRAMES, "both"), "shuffled lengths": (SHUF, "both"), "way 3, speed only": (MAIN, "speed"), "way 3, acceleration only": (MAIN, "acceleration")}
FIRST = next(iter(VARIANTS))
PNAME = [f"{a:g}% and {b:g} yd/s²" for a, b in Q.PAIRS]
NOISE = (0.5, 1.0)


# ---------------------------------------------------------------- workers
def _init(G):
    global _G
    _G = G


def rows(q, n):
    """Rows the types are made from: this sample's plays, no last segments, no LB."""
    return np.flatnonzero(q["in"][n] & ~q["last"] & (q["g"] != "LB"))


def w_noise(a):
    uid, k, x, y, nm = a; q = k >= 0; out = []
    for m in NOISE:                                          # the same draws as the hold-up test
        s, v = speed_accel(*cutnoise.add_tracking_noise(x, y, nm, m, np.random.default_rng([20261223, uid]))); out.append((s[q], v[q]))
    return out


def w_test(a):
    n, s, h, inA = a; q = _G[s]; i = rows(q, n); p, g = q["player"][i], q["g"][i]; A = np.isin(p, inA); w = TS.group_weights(g); out = []
    for d, mask in enumerate((A, ~A)):
        t, memb = Q.one_tree(q["Z"][i], w, p, g, mask, _G["table"], 2 * h + d); out.append((TS.splits_of(t, memb), len(TS.splits_of(t, memb, "possible")), t.nodes[0].get("p", np.nan)))
    return (n, s), out


def w_final(a):
    return a[0], Q.final_tree([x[0] for x in a[1]], a[2])


def slicer(q, i, half, seed):
    S = Q.Slicer(Q.use(q["Z"][i], half), group_weights(q["g"][i]), seed); S.full = q["Z"][i]; return S


def w_types(a):
    """Types for each limit (stopped at a number if one is given), and every segment and its noisy versions sorted."""
    n, v, numbers = a; s, half = VARIANTS[v]; q = _G[s]; i = rows(q, n); S = slicer(q, i, half, 0); w = group_weights(q["g"][i]); out = []
    for limit, k in zip(Q.LIMITS, numbers):
        c, A = Q.make(S, w, limit, k, half); lab, g1, g2 = Q.nearest(Q.use(q["Z"], half), c); gs, ga = Q.gaps(q["Z"], A[lab]); out.append({"C": c, "A": A, "lab": lab, "g1": g1, "g2": g2, "gs": gs, "ga": ga, "noisy": [Q.nearest(Q.use(z, half), c)[0] for z in q["N"]]})
    return (n, v), out


def w_halves(a):
    """Types from each half of the players: how the other half's segments fit, and whether both halves make the same types."""
    n, v, r, inA, numbers = a; s, half = VARIANTS[v]; q = _G[s]; i = rows(q, n); Z, g = q["Z"][i], q["g"][i]; A = np.isin(q["player"][i], inA); S = [slicer(q, i[m], half, 1 + r) for m in (A, ~A)]; out = []
    for limit, k in zip(Q.LIMITS, numbers):
        lab, ok, num = [], [], []
        for t, m, kk in zip(S, (A, ~A), k):
            c, full = Q.make(t, group_weights(g[m]), limit, kk, half); x = Q.nearest(Q.use(Z, half), c)[0]; gs, ga = Q.gaps(Z, full[x]); lab.append(x); num.append(len(c)); ok.append(np.stack([Q.fits(gs, ga, limit), gs <= limit, ga <= limit]))
        out.append({"number": tuple(num), "other": np.where(A, ok[1], ok[0]), "own": np.where(A, ok[0], ok[1])[0], "pair": np.mean([T.together(lab[0][g == k], lab[1][g == k]) for k in SIX], 0)})
    return (n, v, r), out


# ---------------------------------------------------------------- drawings
def draw_types(a):
    head, show, f = a; fig, ax = plt.subplots(10, 8, figsize=(21, 24), sharex=True, layout="constrained", height_ratios=(1.15, 1) * 5); u = np.linspace(0, 100, Q.N_PT)
    for j, (k, share, frames, avg, ex) in enumerate(show):
        r, c = 2 * (j // 8), j % 8
        for d in (0, 1):
            x = ax[r + d, c]; h = slice(Q.N_PT * d, Q.N_PT * (d + 1))
            for e in ex:
                x.plot(u, e[h], color=BLUE, lw=.9, alpha=.45)
            x.plot(u, avg[h], color=ORANGE, lw=2.8)
            if d:
                x.axhline(0, color=INK2, lw=.7)
            x.set_ylim(*((0, 103), (-10.5, 8))[d])
            if c:
                x.tick_params(labelleft=False)
            else:
                x.set_ylabel(("speed, % of max", "accel., yd/s²")[d])
        ax[r, c].set_title(f"type {k + 1}: {share:.1f}%, {frames:.0f} frames")
    for j in range(len(show), 40):
        ax[2 * (j // 8), j % 8].axis("off"); ax[2 * (j // 8) + 1, j % 8].axis("off")
    fig.suptitle(head, fontsize=12); fig.supxlabel("how far into the segment, % of its time", color=INK2); save(fig, f, 75)


def draw_plays(a):
    pages, f = a
    with PdfPages(f) as pdf:
        for page, (g, uid, player, used, s, v, seg) in enumerate(pages, 1):
            fig, ax = plt.subplots(2, 2, figsize=(15, 7.4), sharex=True, sharey="row", layout="constrained"); k = np.arange(len(s))
            for j in range(2):
                for m, (i0, i1, labs, fit, last) in enumerate(seg):
                    z = slice(i0, i1 + 1)
                    for r, y in enumerate((s, v)):
                        ax[r, j].plot(k[z], y[z], color=INK2 if last else (BLUE, "#0d366b")[m % 2], lw=2.3, ls=(0, (4, 1.5)) if last else "-")
                        if i0:
                            ax[r, j].axvline(i0, color=ORANGE, lw=1.4)
                    ax[0, j].annotate(f"{labs[j] + 1}{'*' if last else ''}{'' if fit[j] else ' (no fit)'}", ((i0 + i1) / 2, 1.0), xycoords=("data", "axes fraction"), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=11, bbox=dict(fc="white", ec="none", pad=1, alpha=.85))
                ax[0, j].set_title(f"limits {PNAME[j]}"); ax[1, j].axhline(0, color=INK2, lw=.8); ax[1, j].set_xlabel("frames since the snap (0.1 s each)")
            ax[0, 0].set_ylim(0, s.max() * 1.18); ax[0, 0].set_ylabel("speed, yd/s"); ax[1, 0].set_ylabel("acceleration, yd/s²")
            fig.suptitle(f"Page {page}.  {name(g)}, play {uid}, player {player}.  {used}\nNumber = type (each limit pair has its own numbers).  * and dashed gray = last segment.  (no fit) = its nearest type is over a limit", fontsize=10); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------- run
def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "types"); rep = cfg["paths"]["out"] / "reports"
    F = pd.read_parquet(rep / "speed/explore/vectors.parquet"); start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; H = F.iloc[start]; ids = H.play.to_numpy(); s, v = F.speed.to_numpy(), F.acceleration.to_numpy(); top = np.maximum.reduceat(s, start); L = np.diff(off); assert (np.diff(ids) > 0).all() and top.min() > 0
    u = data.game_units(cfg).set_index("unit_id").reindex(ids); assert len(ids) == 17316 and u.nfl_id.notna().all(), "a play is not a development play"
    order = np.random.default_rng(0).permutation(ids); inn = {n: np.isin(ids, order[:n]) for n in SIZES}; shown = pick(u.reset_index(), np.random.default_rng(0)); draw = [i for w in shown.values() for i in w]; keep = inn[8000] | np.isin(ids, draw)
    player, g = pd.factorize(u.nfl_id)[0], u.pos_group.to_numpy().astype(str); game = pd.factorize(u.game_id.astype(str) + "_" + u.play_id.astype(str))[0]; route = u.route_ran.to_numpy(object); throw = (u.pass_fi - u.snap_fi).to_numpy(float)
    # ---- noise, and the three ways of getting segments
    tr = data.game_trajectories(u[keep].reset_index(), cfg, pre_snap=True); assert_dev(tr); nm = cutnoise.noise_model(cfg)
    with Pool(10) as pool:
        r = pool.map(w_noise, [(t["id"], t["k"], t["x"], t["y"], nm) for t in tr], chunksize=100)
    ns = [[np.full(len(s), np.nan) for _ in (0, 1)] for _ in NOISE]; row = {p: j for j, p in enumerate(ids)}
    for t, x in zip(tr, r):
        j = row[t["id"]]
        for m in range(2):
            for d in (0, 1):
                ns[m][d][off[j]:off[j + 1]] = x[m][d]
    old = pd.read_parquet(rep / "speed/cuts/segments.parquet", filters=[("level", "==", 2)]); old["play"] = np.searchsorted(ids, old.play); old = old[keep[old.play]].sort_values(["play", "segment"]); cols = {"start": "i0", "end": "i1"}
    base = {w: old[old.way == k].rename(columns=cols)[["play", "i0", "i1"]].reset_index(drop=True) for w, k in ((MAIN, C.WAYS[2]), (FRAMES, C.WAYS[0]))}; base[SHUF] = S3.shuffle(base[MAIN], np.random.default_rng(1)); G, seg = {"table": DIP.null_table()}, {}
    for w, t in base.items():
        p = t.play.to_numpy(); a, b = off[p] + t.i0.to_numpy(), off[p] + t.i1.to_numpy(); last = np.r_[p[1:] != p[:-1], True]; assert (t.i1.to_numpy()[last] == L[p[last]] - 1).all()
        N = [Q.numbers(x, y, a, b, np.maximum.reduceat(x, start)[p]) / Q.SCALE for x, y in ns]; seg[w] = t.assign(frames=b - a, first=t.i0 == 0, where=t.i0 / (L[p] - 1), top=top[p], v0=s[a], v1=s[b], dv=np.abs(s[b] - s[a]), dp=100 * np.abs(s[b] - s[a]) / top[p], up=s[b] > s[a], player=player[p], g=g[p], last=last)
        G[w] = {"Z": Q.numbers(s, v, a, b, top[p]) / Q.SCALE, "N": N, "player": player[p], "g": g[p], "last": last, "in": {n: inn[n][p] for n in SIZES}}; assert np.isfinite(G[w]["Z"]).all() and all(np.isfinite(z).all() for z in N)
    say("segments and noisy versions"); up, one = np.unique(player, return_index=True); ug = g[one]; q6 = ug != "LB"; rng = np.random.default_rng(4); half = [up[q6][TS.halves(up[q6], ug[q6], rng)] for _ in range(HALVINGS)]; others = list(VARIANTS)[1:]
    with Pool(10, initializer=_init, initargs=(G,)) as pool:
        tests = {(n, w): [] for n in SIZES for w in (MAIN, FRAMES, SHUF)}; jt = pool.imap_unordered(w_test, [(n, w, h, half[h]) for h in range(HALVINGS) for n, w in tests], chunksize=2)
        full = dict(pool.imap_unordered(w_types, [(n, FIRST, (None, None)) for n in SIZES], chunksize=1)); hv = dict(pool.imap_unordered(w_halves, [(n, FIRST, r, half[r], ((None, None),) * 2) for n in SIZES for r in range(REPS)], chunksize=1)); num = [len(x["C"]) for x in full[8000, FIRST]]
        x = pool.imap_unordered(w_types, [(8000, w, num) for w in others], chunksize=1); y = pool.imap_unordered(w_halves, [(8000, w, r, half[r], [z["number"] for z in hv[8000, FIRST, r]]) for w in others for r in range(REPS)], chunksize=1); full.update(x); hv.update(y)
        for k, o in jt:
            tests[k] += o
        say("splitting test"); final = dict(pool.imap_unordered(w_final, [(k, z, len(rows(G[k[1]], k[0]))) for k, z in tests.items()], chunksize=1))
    say(f"types: {num}")
    # ---- 1. separate groups
    P1, GR = [], []
    for (n, w), z in tests.items():
        i = rows(G[w], n); lab, hold = final[n, w]; pv = [a[2] for a in z]; c = np.bincount(lab)
        P1.append({"plays": n, "segments of": w, "segments": len(i), "trees": len(z), "groups in the final tree": int((c > 0).sum()), "trees with a kept split, %": f"{100 * np.mean([len(a[0]) > 0 for a in z]):.0f}", "trees with a possible small type, %": f"{100 * np.mean([a[1] > 0 for a in z]):.0f}", "first split: middle p": f"{np.nanmedian(pv):.2g}", "how often a kept split holds up in the other trees": f"{100 * np.mean([h['holdup'] for h in hold]):.0f}%" if hold else "-"})
        if (c > 0).sum() > 1:
            t = seg[w].iloc[i]
            for k in np.flatnonzero(c):
                e = t[lab == k]; GR.append({"plays": n, "segments of": w, "group": int(k) + 1, "segments": len(e), "speed is higher at the end than at the start, %": f"{100 * e.up.mean():.1f}", "middle start, % of max": f"{100 * (e.v0 / e.top).median():.0f}", "middle end, % of max": f"{100 * (e.v1 / e.top).median():.0f}", "middle frames": f"{e.frames.median():.0f}"})
    # ---- 2. checks
    B = S3.Boot(player, g); ci = lambda x: "{:+.1f} ({:+.1f} to {:+.1f})".format(x[0], *np.nanquantile(x[1:], [.025, .975])); f1 = lambda x: f"{x:.1f}"; info = {}
    def routes(n, w, lab):
        t = seg[w]
        if (n, w) not in info:
            p = t.play.to_numpy(); ok = G[w]["in"][n] & (t.g == "WR").to_numpy() & ~t["last"].to_numpy() & pd.notna(route[p]) & (t.i1.to_numpy() <= np.nan_to_num(throw[p], nan=-1)); up_, at = np.unique(p[ok], return_inverse=True); r = pd.factorize(route[up_])[0]; info[n, w] = ok, up_, at, r, (player[up_][:, None] != player[up_]) & (game[up_][:, None] != game[up_])
        ok, up_, at, r, may = info[n, w]; x, c = T.same_route(lab[ok], at, may, r); rng = np.random.default_rng(0); null = [100 * np.nanmean(np.subtract(*T.same_route(lab[ok], at, may, rng.permutation(r)))) for _ in range(N_LAB)] if w == MAIN else []
        return pd.DataFrame({"player": player[up_][at], "g": "WR", "x": 100 * x, "c": 100 * np.where(np.isfinite(x), c, np.nan), "gain": 100 * (x - c)}), null
    def check(n, vn, j):
        w, hf = VARIANTS[vn]; o = full[n, vn][j]; lim = Q.LIMITS[j]; i = rows(G[w], n); t = seg[w].iloc[i]; h = [hv[n, vn, r][j] for r in range(REPS)]; ok = Q.fits(o["gs"], o["ga"], lim)[i]
        E = t[["player", "g"]].assign(own=100. * ok, sp=100. * (o["gs"][i] <= lim), ac=100. * (o["ga"][i] <= lim), other=100 * np.mean([a["other"][0] for a in h], 0), osp=100 * np.mean([a["other"][1] for a in h], 0), oac=100 * np.mean([a["other"][2] for a in h], 0), k0=100. * (o["noisy"][0][i] == o["lab"][i]), k1=100. * (o["noisy"][1][i] == o["lab"][i]), **{f"n{c}": 100. * (o["g2"][i] <= c * o["g1"][i]) for c in NEAR})
        m = {c: B.mean(E, c)["all"] for c in E.columns[2:]}; R, null = routes(n, w, o["lab"]); T1, sm = sizes(len(o["C"]), t.assign(lab=o["lab"][i], out=~ok, yd=t.frames)); pr = np.mean([a["pair"] for a in h], 0); ch = np.mean([np.sum(pd.Series(o["lab"][i][t.g == k]).value_counts(normalize=True) ** 2) for k in SIX])
        return {"o": o, "i": i, "t": t, "ok": ok, "m": m, "pair": pr, "hn": np.mean([a["number"] for a in h]), "gain": B.mean(R, "gain")["WR"], "R": R, "null": null, "types": T1, "sm": sm, "chance": 100 * ch}
    K = {(n, j): check(n, FIRST, j) for n in SIZES for j in (0, 1)}; V = {(w, j): K[8000, j] if w == FIRST else check(8000, w, j) for w in VARIANTS for j in (0, 1)}; say("checks")
    def column(k):
        m, sm = k["m"], k["sm"]
        return {"types": f"{sm['types']:,}", "types that hold 90% of segments": f"{sm['types holding 90%']:,}", "largest type, % of segments": f1(sm["largest type %"]), "types under 10 players": f"{sm['types under 10 players']:,}", "segments in those, %": f1(sm["segments in those %"]), "types with one segment": sm["one-segment types"], "segments within both limits, %": f1(m["own"][0]), "types with over 5% outside": f"{sm['types over 5% outside']:,}",
                "other half of the players: within both limits, %": f1(m["other"][0]), "types per half": f"{k['hn']:.0f}", "match between the halves' types (1 = the same)": f"{k['pair'][0]:.2f}", "pairs kept together by both halves, % (chance)": f"{k['pair'][1]:.1f} ({k['pair'][2]:.1f})", "second type within 1.1x of the nearest, %": f1(m["n1.1"][0]), "within 1.25x, %": f1(m["n1.25"][0]), "same type after 0.5x noise, %": f1(m["k0"][0]), "after 1x noise, %": f1(m["k1"][0]), "same type by chance, %": f1(k["chance"]),
                "WR: same type, same route, points above chance (95%)": ci(k["gain"]), "the same with shuffled routes": f"{np.mean(k['null']):+.2f}" if k["null"] else "-", "WR segments used, %": f1(100 * k["R"].gain.notna().mean())}
    big = pd.DataFrame({f"{PNAME[j]}, {n:,} plays": column(K[n, j]) for j in (0, 1) for n in SIZES}).rename_axis("").reset_index()
    comp = {j: pd.DataFrame([{"types from": w, "types": k["sm"]["types"], "own segments: both fit, %": f1(k["m"]["own"][0]), "other half: both fit, %": f1(k["m"]["other"][0]), "speed fits, %": f1(k["m"]["osp"][0]), "acceleration fits, %": f1(k["m"]["oac"][0]), "halves match": f"{k['pair'][0]:.2f}", "second type within 1.25x, %": f1(k["m"]["n1.25"][0]), "same type after 0.5x, %": f1(k["m"]["k0"][0]), "after 1x, %": f1(k["m"]["k1"][0]), "chance, %": f1(k["chance"]), "WR route, points above chance (95%)": ci(k["gain"])} for w in VARIANTS for k in [V[w, j]]]) for j in (0, 1)}
    # ---- 3. what the types sort by, and small changes
    ex, small = [], {}
    for j in (0, 1):
        k = K[8000, j]; t, lab = k["t"], k["o"]["lab"][k["i"]]; w = group_weights(t.g.to_numpy()); rng = np.random.default_rng(0); lt = np.log(t.top.to_numpy()); pm = pd.Series(t.top.to_numpy()); inside = (pm - pm.groupby(t.g.to_numpy()).transform("mean")).to_numpy()
        for nm_, y in (("position", np.stack([(t.g == x).to_numpy(float) for x in SIX], 1)), ("his max, yd/s", t.top.to_numpy()), ("his max, with each position's average taken out", inside), ("frames", t.frames.to_numpy(float)), ("size of the speed change, % of his max", t.dp.to_numpy()), ("speed at the start, % of his max", (t.v0 / t.top).to_numpy()), ("where in the play it starts, %", t["where"].to_numpy())):
            if not j:
                ex.append({"what": nm_})
            q = ex[[e["what"] for e in ex].index(nm_)]; q[f"{PNAME[j]}: explained, %"] = f1(100 * Q.explained(lab, y, w)); q[f"{PNAME[j]}: with shuffled labels, %"] = f1(100 * np.mean([Q.explained(rng.permutation(lab), y, w) for _ in range(5)]))
        tiny = (k["types"].players < 10).reindex(range(len(k["o"]["C"]))).to_numpy()[lab]; e = pd.DataFrame({"w": w, "tiny": tiny, "ok": k["ok"], "a": k["o"]["noisy"][0][k["i"]] == lab, "b": k["o"]["noisy"][1][k["i"]] == lab, "p": pd.cut(t.dp.to_numpy(), PCT[0], right=False, labels=PCT[1]), "y": pd.cut(t.dv.to_numpy(), YDS[0], right=False, labels=YDS[1])}); W = []
        for lab_, c in (("% of his max", "p"), ("yd/s", "y")):
            for z, d in e.groupby(c, observed=True):
                f = lambda x: f1(100 * np.average(d[x], weights=d.w)); W.append({"speed change": f"{z}" + (" of his max" if c == "p" else ""), "segments": len(d), "in tiny types, %": f("tiny"), "within both limits, %": f("ok"), "changes type after 0.5x noise, %": f1(100 - 100 * np.average(d.a, weights=d.w)), "after 1x noise, %": f1(100 - 100 * np.average(d.b, weights=d.w))})
        small[j] = pd.DataFrame(W)
    # ---- every type, every segment
    every, one_pos = [], []
    for (n, j), k in K.items():
        t = k["t"].assign(lab=k["o"]["lab"][k["i"]]); R = k["types"].rename(columns={"yd p10": "frames 10%", "yd median": "frames middle", "yd p90": "frames 90%"}); by = t.groupby("lab")
        for c, h in (("top", "his max yd/s"), ("dp", "speed change % of max"), ("dv", "speed change yd/s")):
            for q, qn in ((.1, "10%"), (.5, "middle"), (.9, "90%")):
                R[f"{h} {qn}"] = by[c].quantile(q).reindex(R.index)
        R["first segments %"] = 100 * by["first"].mean(); a = R[R.segments >= 20]; pc = [f"{x} %" for x in SIX]; r90 = a["his max yd/s 90%"] / a["his max yd/s 10%"]; one_pos.append({"limits": PNAME[j], "plays": n, "types of 20 or more segments": len(a), "of those, over half one position": int((a[pc].max(axis=1) > 50).sum()), "over half one player": int((a["largest player's share %"] > 50).sum()), "his max inside a type, 90% point / 10% point: middle type": f"{r90.median():.2f}", "in all segments": f"{np.divide(*wquantile(t.top.to_numpy(), group_weights(t.g.to_numpy()), [.9, .1])):.2f}"})
        every.append(R.rename_axis("type").reset_index().assign(type=lambda d: d.type + 1, plays_used=n, limits=PNAME[j]))
    pd.concat(every, ignore_index=True).to_csv(od / "types.csv", index=False, float_format="%.3f"); t = seg[MAIN]; out = []; p = t.play.to_numpy(); al = []
    for (n, j), k in K.items():
        o = k["o"]; m = G[MAIN]["in"][n]; fit = Q.fits(o["gs"], o["ga"], Q.LIMITS[j]); al.append(pd.DataFrame({"play": ids[p], "nfl_id": u.nfl_id.to_numpy()[p], "position": t.g, "start": t.i0, "end": t.i1, "frames": t.frames, "his_max": t.top, "start_speed": t.v0, "end_speed": t.v1, "speed_change": t.dv, "speed_change_pct": t.dp, "starts_at_pct_of_play": 100 * t["where"], "plays_used": n, "limits": PNAME[j], "type": o["lab"] + 1, "speed_gap_pct": o["gs"] * 10, "acceleration_gap": o["ga"], "gap": o["g1"], "second_gap": o["g2"], "fits": fit, "last_segment": t["last"], "used_to_make_types": m & ~t["last"] & (t.g != "LB")})[m])
        for lb, z in (("finished", (t.g != "LB") & ~t["last"]), ("last segments", (t.g != "LB") & t["last"]), ("LB (only 2 players), finished", (t.g == "LB") & ~t["last"])):
            z = z.to_numpy() & m; e = pd.Series(fit[z]).groupby(t.g.to_numpy()[z]).mean(); out.append({"limits": PNAME[j], "plays": n, "segments": lb, "number": int(z.sum()), "within both limits, %": f1(100 * e.mean())})
    pd.concat(al, ignore_index=True).to_parquet(od / "segment_types.parquet", index=False); np.savez_compressed(od / "average_curves.npz", **{f"{PNAME[j]}|{n}": k["o"]["A"] * Q.SCALE for (n, j), k in K.items()}); say("tables")
    # ---- drawings
    jobs, cover = [], []
    for j in (0, 1):
        k = K[8000, j]; o, t_ = k["o"], k["t"]; sh = k["types"]["share %"].to_numpy(); topk = np.argsort(-sh, kind="stable")[:SHOWN]; rng = np.random.default_rng(0); perm = rng.permutation(len(k["i"])); show = []; cover.append(sh[topk].sum())
        for q in topk:
            z = perm[o["lab"][k["i"]][perm] == q]; z = z[np.sort(np.unique(t_.player.to_numpy()[z], return_index=True)[1])][:12]; show.append((int(q), sh[q], k["types"]["yd median"][q], o["A"][q] * Q.SCALE, G[MAIN]["Z"][k["i"][z]] * Q.SCALE))
        jobs.append((f"Limits {PNAME[j]}, 8,000 plays: {len(sh)} types" + (f", the 40 largest shown ({cover[-1]:.0f}% of segments)" if len(sh) > 40 else "") + "\nOrange = the type's average. Blue = up to 12 random segments from different players. Title: share of segments, positions equal, and the middle length. Speed above, acceleration below.", show, od / f"types_{Q.PAIRS[j][0]:g}pct_{Q.PAIRS[j][1]:g}.png"))
    pages, X = [], []; sp = np.searchsorted
    for g_, w in shown.items():
        for i in w:
            r = row[i]; z = np.flatnonzero(p == r); o = [K[8000, j]["o"] for j in (0, 1)]; segm = [(int(t.i0.iloc[q]), int(t.i1.iloc[q]), [int(x["lab"][q]) for x in o], [bool(Q.fits(x["gs"][q], x["ga"][q], l)) for x, l in zip(o, Q.LIMITS)], bool(t["last"].iloc[q])) for q in z]
            pages.append((g_, i, u.nfl_id.iloc[r], "In the 8,000 plays." if inn[8000][r] else "Not in the 8,000 plays the types were made from.", s[off[r]:off[r + 1]], v[off[r]:off[r + 1]], segm))
    with Pool(3) as pool:
        a = pool.map_async(draw_types, jobs, chunksize=1); b = pool.map_async(draw_plays, [(pages, od / "plays.pdf")]); a.get(); b.get()
    say("drawings")
    # ---- report
    D = ["# Speed layer: a pilot of one set of types from speed and acceleration", "", "Segments of way 3 (acceleration crosses 0, 9.35% of his max). 4,000 and 8,000 game plays, development players only. Types have numbers only. No recommendation. Settings: LOG.md, 2026-12-22. **LB has only 2 players,** so it isn't used to make types and isn't in the totals.", "", SUMMARY, "",
         "## Both limit pairs side by side", "", "A segment fits when both its speed gap (% of his max) and its acceleration gap are within the limits. Positions count equally. Everything is about finished segments.", "", md(big), "",
         "- Both pairs have the same balance between speed and acceleration (10 to 1), so they differ only in how fine the types are.", "- 'Same type by chance' = how often two random segments of one position share a type. With more types it gets smaller, so compare each score with its own chance.", "",
         "## Are there separate groups?", "", "The splitting test splits only at a real gap, checked on players it hasn't seen. It can miss rare groups and groups that overlap a lot, so one group doesn't prove there are none.", "", md(pd.DataFrame(P1)), "", *(["What is in the groups:", "", md(pd.DataFrame(GR)), ""] if GR else []),
         "## Compared with other ways", "", "All on the 8,000 plays, stopped at the same number of types. The middle columns score the half of the players the types weren't made from. Set frames and shuffled lengths have different segments, so their fit isn't on the same segments as way 3's.", "", *[z for j in (0, 1) for z in (f"**Limits {PNAME[j]}**", "", md(comp[j]), "")],
         "## What do the types sort by?", "", "How much of the differences between segments lies between types (100% = the type tells you everything). 8,000 plays.", "", md(pd.DataFrame(ex)), "", md(pd.DataFrame(one_pos)), "",
         "## Small changes in speed", "", "The change is from the segment's start to its end. Tiny types = under 10 players. 8,000 plays.", "", *[z for j in (0, 1) for z in (f"**Limits {PNAME[j]}**", "", md(small[j]), "")],
         "## Last segments and LB", "", "They got a type afterward.", "", md(pd.DataFrame(out)), "", "## Drawings", "", *[f"- [The largest types, limits {PNAME[j]}]({jobs[j][-1].name})" for j in (0, 1)], f"- [Plays](plays.pdf): the {len(pages)} random plays of plays_2_cuts.pdf, with each segment's type number for both limit pairs. {sum(not inn[8000][row[i]] for i in draw)} of them are not in the 8,000 plays; each page says so.", "",
         "## Files", "", "- segment_types.parquet: every segment with its type, gaps, frames, his max, speeds, speed change, place in the play, and marks for last segments and for whether it helped make the types.", "- types.csv: every type with its positions, frames and his max. average_curves.npz: the average curves (20 speeds, then 20 accelerations).", ""]
    (od / "report.md").write_text("\n".join(D)); say("done")


SUMMARY = """## What we learned (8,000 plays unless it says otherwise)

- **The two limit pairs give very different sets.** 10% and 1 yd/s² gives 443 types, and 228 of them hold 90% of segments. 15% and 1.5 yd/s² gives 39, and 27 hold 90%.
- **The tighter pair is still growing.** From 4,000 to 8,000 plays it went from 331 to 443 types. The looser pair went from 48 to 39, so it isn't growing, but two sizes are too few to say it has settled.
- **Both fit players they weren't made from:** 96.5% of the other half's segments with the tighter pair, 98.0% with the looser one.
- **The looser types are steadier.** Types made from two halves of the players match 0.59, against 0.38 for the tighter pair. After 1x noise, 87% of segments keep their type, against 69%. In both, many segments sit near a border: 38% and 47% are almost as close to a second type (within 1.25x).
- **There are two separate groups: segments where speed goes up and segments where it goes down.** The test found this split in all 200 trees and nothing inside either group. Our cutting rule probably helps make this gap, because it cuts at tops and bottoms and drops changes under 9.35%. With the same lengths in shuffled order the gap is gone. Set frames also give two groups, but different ones: segments that start slow and segments that start fast. Inside each group no gap was found, so the types there are slices of a continuous range.
- **Speed and acceleration both add to the fit.** With the same number of types, speed-only types fit both limits for 76% (tighter) and 91% (looser) of the other half's segments, and acceleration-only types for 45% and 63%. Together it is 97% and 98%. Types from both also keep more segments after noise than either alone. Set frames keep even more (79% against 69% after 1x noise with the tighter pair, 90% against 87% with the looser one), but fit the other half's segments less well (81% and 87%).
- **They don't clearly add anything on WR routes.** Same type means same route a little more often than chance: +6.3 points (tighter) and +3.8 (looser). Speed only (+5.3 and +3.9), acceleration only (+5.7 and +4.2) and set frames (+6.5 and +3.2) are all close to that.
- **The types mostly sort by where speed starts and how much it changes,** not by position or by how fast the player is. Types explain 96 to 99% of the starting speed (% of max), 84 to 95% of the size of the change, 15 to 33% of his max, and 6 to 15% of position. With the tighter pair, 56 of the 227 types with 20 or more segments are over half one position. With the looser pair it is 1 of 38.
- **Small speed changes don't fill the tiny types.** They land there less often than big changes do. After noise it depends on how size is measured. In % of his max, changes under 20% switch type least. In yd/s, changes under 0.5 switch more than changes over 4 (33% against 24% after 1x noise with the tighter pair, 15% against 8% with the looser one), and changes of 1 to 4 yd/s switch most.
- **Last segments fit less well,** 80% and 91%, because the play ended before speed turned."""

if __name__ == "__main__":
    main()
