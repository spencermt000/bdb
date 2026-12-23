"""Speed layer: way 3 with a line of 0.4 yd/s, and the full run of types at 12.5% and 1.25 yd/s^2 (LOG.md, 2026-12-22). Earlier results are only read.

    .venv/bin/python -m p1.speedfull_run          -> out/reports/speed/types_full/
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # first: it sets the thread limits

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import cutnoise, data, dip as DIP, pathcut_step3 as S3, pathcut_types as T, speedcut as C, speedfull as W, speedhold as H, speedhold_run as HR, speedtypes as Q, typesplit as TS
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import group_weights, wquantile
from .pathcut_step4 import HALVINGS, N_LAB, NEAR, REPS, SHOWN, sizes
from .speed_explore import BLUE, INK2, ORANGE, POS, name, pick, plt, save
from .speedhold_run import PCT, YDS, md

SIX, ALL = R.SIX, 17316
SIZES, OLD, NEW, TINY = (4000, 8000, ALL), "old", "new", 10
RUNS = [(OLD, 4000), (OLD, 8000), (NEW, 4000), (NEW, 8000), (NEW, ALL)]
HEAD = {(v, n): f"{v} cuts, {'all ' if n == ALL else ''}{n:,} plays" for v, n in RUNS}
PNAME = f"{W.PAIR[0]:g}% and {W.PAIR[1]:g} yd/s²"
f1, f2 = (lambda v: f"{v:.1f}"), (lambda v: f"{v:.2f}")


def init(G):
    """Workers of the pilot, with one limit and the old and new segments."""
    Q.LIMITS = (W.LIMIT,); R.VARIANTS.update({OLD: (OLD, "both"), NEW: (NEW, "both")}); R._init(G)


def w_hold(a):
    """The hold-up test's noise check on one play, with the old and the new line."""
    uid, s, noisy = a; out = []
    for v, f in ((OLD, H.cut3), (NEW, W.cut)):
        orig = f(s); e = s[np.r_[0, orig, len(s) - 1]]; d = np.abs(np.diff(e)); side = np.minimum(d[:-1], d[1:]) if len(orig) else []
        for i, z in enumerate(noisy):
            new = f(z); hit = [H.match(orig, new, t) >= 0 for t in H.TOLS]; two = H.match(orig, new, 2); ch = H.by_chance(orig, len(new), len(s), 0, HR.DRAWS, (uid * 31 + i) % 2 ** 31)
            out.append((v, i, len(orig), len(new), int((two >= 0).sum()), [(*(h[j] for h in hit), *ch[j], abs(orig[j] - new[two[j]]) if two[j] >= 0 else -1, side[j], 100 * side[j] / s.max()) for j in range(len(orig))]))
    return uid, out


# ---------------------------------------------------------------- drawings
def draw_types(a):
    """The pilot's drawing, with as many rows as needed and an acceleration scale that fits every average on the page."""
    head, show, f = a; n = -(-len(show) // 8); lim = max(8.0, 1.08 * max(np.abs(q[3][Q.N_PT:]).max() for q in show)); fig, ax = plt.subplots(2 * n, 8, figsize=(21, 4.6 * n + 1), sharex=True, layout="constrained", height_ratios=(1.15, 1) * n); u = np.linspace(0, 100, Q.N_PT)
    for j in range(8 * n):
        r, c = 2 * (j // 8), j % 8
        if j >= len(show):
            ax[r, c].axis("off"); ax[r + 1, c].axis("off"); continue
        k, share, frames, avg, ex = show[j]
        for d in (0, 1):
            x, h = ax[r + d, c], slice(Q.N_PT * d, Q.N_PT * (d + 1))
            for e in ex:
                x.plot(u, e[h], color=BLUE, lw=.9, alpha=.45)
            x.plot(u, avg[h], color=ORANGE, lw=2.8); x.set_ylim(*((0, 103), (-lim, lim))[d])
            if d:
                x.axhline(0, color=INK2, lw=.7)
            if c:
                x.tick_params(labelleft=False)
            else:
                x.set_ylabel(("speed, % of max", "accel., yd/s²")[d])
        ax[r, c].set_title(f"type {k + 1}: {share:.2f}%, {frames:.0f} frames")
    fig.suptitle(head, fontsize=12); fig.supxlabel("how far into the segment, % of its time", color=INK2); save(fig, f, 75)


def draw_plays(a):
    pages, f = a
    with PdfPages(f) as pdf:
        for page, (g, uid, player, s, v, seg, old) in enumerate(pages, 1):
            fig, ax = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True, layout="constrained"); k = np.arange(len(s))
            for m, (i0, i1, lab, fit, last) in enumerate(seg):
                for r, y in enumerate((s, v)):
                    ax[r].plot(k[i0:i1 + 1], y[i0:i1 + 1], color=INK2 if last else (BLUE, "#0d366b")[m % 2], lw=2.3, ls=(0, (4, 1.5)) if last else "-")
                    if i0:
                        ax[r].axvline(i0, color=ORANGE, lw=1.6)
                ax[0].annotate(f"{lab + 1}{'*' if last else ''}{'' if fit else ' x'}", ((i0 + i1) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=12, fontweight="bold", annotation_clip=False)
            ax[0].plot(old, np.zeros(len(old)), "^", ms=9, color=INK2, clip_on=False, zorder=5); ax[0].set_ylim(0, s.max() * 1.08); ax[0].set_ylabel("speed, yd/s"); ax[1].set_ylabel("acceleration, yd/s²"); ax[1].axhline(0, color=INK2, lw=.8); ax[1].set_xlabel("frames since the snap (0.1 s each)")
            fig.suptitle(f"Page {page}.  {name(g)}, play {uid}, player {player}.  His max: {s.max():.1f} yd/s\nOrange = new cut (0.4 yd/s).  Gray triangle = old cut (9.35% of his max).  Number = type.  * and dashed = last segment.  x = over a limit", fontsize=10); pdf.savefig(fig); plt.close(fig)


def draw_tiny(a):
    pages, f = a; u = np.linspace(0, 1, Q.N_PT)
    with PdfPages(f) as pdf:
        for title, avg, rows in pages:
            fig, ax = plt.subplots(len(rows), 3, figsize=(17, 3.1 * len(rows) + 1), layout="constrained", squeeze=False, width_ratios=(1.2, 1.2, 1))
            for r, (head, s, v, x, y, i0, i1, jump, top) in enumerate(rows):
                k = np.arange(len(s)); sl = slice(i0, i1 + 1)
                for c, (q, z) in enumerate(((s, avg[:Q.N_PT] * top / 100), (v, avg[Q.N_PT:]))):
                    ax[r, c].plot(k, q, color="#a9a8a2", lw=1.6); ax[r, c].plot(k[sl], q[sl], color=ORANGE, lw=2.8); ax[r, c].plot(i0 + u * (i1 - i0), z, color=INK2, lw=1.4, ls=(0, (4, 2))); ax[r, c].plot(k[jump], q[jump], "x", color="#e34948", ms=9, mew=2.2, zorder=6)
                ax[r, 0].set_ylabel("speed, yd/s"); ax[r, 1].set_ylabel("accel., yd/s²"); ax[r, 1].axhline(0, color=INK2, lw=.7); ax[r, 0].set_title(head, loc="left"); b = ax[r, 2]; b.plot(x, y, "-", color="#a9a8a2", lw=1.6); b.plot(x[sl], y[sl], "-o", color=ORANGE, lw=2.2, ms=3); b.plot(x[0], y[0], "o", color=BLUE, ms=7); b.plot(x[jump], y[jump], "x", color="#e34948", ms=9, mew=2.2, zorder=6); b.set_aspect("equal", "datalim"); b.set_ylabel("raw position, yd")
            for c in (0, 1):
                ax[-1, c].set_xlabel("frames since the snap")
            fig.suptitle(title + "\nOrange = the segment, gray = the rest of the play, dashed = the type's average, blue dot = the snap, red x = jump in the tracked position"); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------- run
def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "types_full"); rep = cfg["paths"]["out"] / "reports"
    F = pd.read_parquet(rep / "speed/explore/vectors.parquet"); start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; ids = F.play.to_numpy()[start]; s, v = F.speed.to_numpy(), F.acceleration.to_numpy(); top = np.maximum.reduceat(s, start); L = np.diff(off)
    u = data.game_units(cfg).set_index("unit_id").reindex(ids); assert len(ids) == ALL and u.nfl_id.notna().all(), "a play is not a development play"
    order = np.random.default_rng(0).permutation(ids); inn = {n: np.isin(ids, order[:n]) for n in SIZES}; shown = pick(u.reset_index(), np.random.default_rng(0))
    player, g = pd.factorize(u.nfl_id)[0], u.pos_group.to_numpy().astype(str); game = pd.factorize(u.game_id.astype(str) + "_" + u.play_id.astype(str))[0]; route = u.route_ran.to_numpy(object); throw = (u.pass_fi - u.snap_fi).to_numpy(float); pn = u.nfl_id.to_numpy()
    tr = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); nm = cutnoise.noise_model(cfg); say("plays")
    with Pool(10) as pool:
        r = pool.map(R.w_noise, [(t["id"], t["k"], t["x"], t["y"], nm) for t in tr], chunksize=100)
    ns = [[np.concatenate([x[m][d] for x in r]) for d in (0, 1)] for m in range(2)]; raw = [(t["x"][t["k"] >= 0], t["y"][t["k"] >= 0]) for t in tr]; jf = np.concatenate([W.jumps(t["x"], t["y"], t["s"])[t["k"] >= 0] for t in tr]); sf = np.concatenate([y.round(2) == W.SIDE for _, y in raw]); one = lambda z, i: z[off[i]:off[i + 1]]
    # ---- cuts, old and new
    cuts = {OLD: [H.cut3(one(s, i)) for i in range(ALL)], NEW: [W.cut(one(s, i)) for i in range(ALL)]}; old = pd.read_parquet(rep / "speed/cuts/segments.parquet", filters=[("level", "==", 2), ("way", "==", C.WAYS[2])]).sort_values(["play", "segment"]); G, seg = {"table": DIP.null_table()}, {}
    for w, c in cuts.items():
        n = np.array([len(q) for q in c]); p = np.repeat(np.arange(ALL), n + 1); i0 = np.concatenate([np.r_[0, q] for q in c]).astype(int); i1 = np.concatenate([np.r_[q, l - 1] for q, l in zip(c, L)]).astype(int); a, b = off[p] + i0, off[p] + i1; last = np.r_[p[1:] != p[:-1], True]
        t = pd.DataFrame({"play": p, "i0": i0, "i1": i1, "frames": i1 - i0, "first": i0 == 0, "where": i0 / (L[p] - 1), "top": top[p], "v0": s[a], "v1": s[b], "dv": np.abs(s[b] - s[a]), "dp": 100 * np.abs(s[b] - s[a]) / top[p], "player": player[p], "g": g[p], "last": last, "up": s[b] > s[a]}); t["segment"] = t.groupby("play").cumcount() + 1; seg[w] = t
        G[w] = {"Z": Q.numbers(s, v, a, b, top[p]) / Q.SCALE, "N": [Q.numbers(x, y, a, b, np.maximum.reduceat(x, start)[p]) / Q.SCALE for x, y in ns], "player": player[p], "g": g[p], "last": last, "in": {m: inn[m][p] for m in SIZES}}; assert np.isfinite(G[w]["Z"]).all() and t.frames.min() >= C.MIN_LEN
    assert np.array_equal(old.play, ids[seg[OLD].play]) and np.array_equal(old.start, seg[OLD].i0) and np.array_equal(old.end, seg[OLD].i1), "the old cuts are not the saved ones"
    up, on = np.unique(player, return_index=True); ug = g[on]; q6 = ug != "LB"; rng = np.random.default_rng(4); half = [up[q6][TS.halves(up[q6], ug[q6], rng)] for _ in range(HALVINGS)]; none = ((None, None),)
    with Pool(10, initializer=init, initargs=(G,)) as pool:
        hold = pool.map(w_hold, [(int(ids[i]), one(s, i), [one(z[0], i) for z in ns]) for i in range(ALL)], chunksize=200); say("cuts and the noise check")
        tests = {(n, NEW): [] for n in SIZES}; jt = pool.imap_unordered(R.w_test, [(n, NEW, h, half[h]) for h in range(HALVINGS) for n in SIZES[::-1]], chunksize=2)
        y = pool.imap_unordered(R.w_halves, [(n, w, k, half[k], none) for w, n in RUNS[::-1] for k in range(REPS)], chunksize=1); full = dict(pool.imap_unordered(R.w_types, [(n, w, (None,)) for w, n in RUNS[::-1]], chunksize=1)); hv = dict(y)
        for k, o in jt:
            tests[k] += o
        final = dict(pool.imap_unordered(R.w_final, [(k, z, len(R.rows(G[NEW], k[0]))) for k, z in tests.items()], chunksize=1))
    say(f"types: {[len(full[n, w][0]['C']) for w, n in RUNS]}"); saved = pd.read_parquet(rep / "speed/types_mid/segment_types.parquet")
    for n in SIZES[:2]:
        o, m, e = full[n, OLD][0], G[OLD]["in"][n], saved[saved.plays_used == n]; assert np.array_equal(e.play, ids[seg[OLD].play][m]) and np.array_equal(e.type, o["lab"][m] + 1), "the old types are not the saved ones"
    # ---- 1. the cuts
    mean6 = lambda x: float(np.mean([x[g == p].mean() for p in SIX])); nc = {w: np.array([len(c) for c in cuts[w]]) for w in cuts}; stay = np.array([len(np.intersect1d(a, b)) for a, b in zip(cuts[OLD], cuts[NEW])]); by = lambda x, f: {**{p + (" (2 players)" if p == "LB" else ""): f(x[g == p].mean()) for p in POS}, "all six": f(mean6(x))}
    cut_t = pd.DataFrame([{"cuts per play": "old line, 9.35% of his max", **by(nc[OLD], f2)}, {"cuts per play": "new line, 0.4 yd/s", **by(nc[NEW], f2)}, {"cuts per play": "stay", **by(stay, f2)}, {"cuts per play": "go", **by(nc[OLD] - stay, f2)}, {"cuts per play": "new", **by(nc[NEW] - stay, f2)}, {"cuts per play": "plays with no cuts, old, %", **by(100. * (nc[OLD] == 0), f1)}, {"cuts per play": "plays with no cuts, new, %", **by(100. * (nc[NEW] == 0), f1)}, {"cuts per play": "plays where any cut changes, %", **by(100. * ((nc[OLD] != stay) | (nc[NEW] != stay)), f1)}])
    tot = {"old": int(nc[OLD][g != "LB"].sum()), "new": int(nc[NEW][g != "LB"].sum()), "stay": int(stay[g != "LB"].sum())}; TOPS = ([0, 2, 4, 6, 8, 99], ["under 2", "2 to 4", "4 to 6", "6 to 8", "over 8"]); tb = pd.cut(top, TOPS[0], right=False, labels=TOPS[1]).astype(str); ok6 = g != "LB"
    top_t = pd.DataFrame([{"his max, yd/s": k, "plays": int((q := (tb == k) & ok6).sum()), "0.4 yd/s is, % of his max (middle play)": f1(np.median(40 / top[q])), "old cuts per play": f2(nc[OLD][q].mean()), "new cuts per play": f2(nc[NEW][q].mean()), "stay": f2(stay[q].mean()), "go": f2((nc[OLD] - stay)[q].mean()), "new": f2((nc[NEW] - stay)[q].mean())} for k in TOPS[1]]); qs = (.05, .25, .5, .75, .95); LEN = []
    for lb, w, z in ((f"{a} line, {b}", w, l) for b, l in (("finished", False), ("last", True)) for a, w in ((OLD, OLD), (NEW, NEW))):
        t = seg[w]; t = t[(t["last"] == z) & (t.g != "LB")]; ww = group_weights(t.g.to_numpy()); q = lambda c: wquantile(t[c].to_numpy(float), ww, qs); LEN.append({"segments": lb, "number": len(t), "frames: 5%, 25%, middle, 75%, 95%": ", ".join(f"{x:.0f}" for x in q("frames")), "speed change, yd/s": ", ".join(map(f1, q("dv"))), "speed change, % of his max": ", ".join(f"{x:.0f}" for x in q("dp")), "under 6 frames, %": f1(100 * ww @ (t.frames < 6))})
    lenp = pd.DataFrame([{"middle length of finished segments, frames": w + " line", **{p: f"{seg[w][(seg[w].g == p) & ~seg[w]['last']].frames.median():.0f}" for p in POS}} for w in cuts])
    K = pd.DataFrame([(uid, w, i, *c) for uid, o in hold for w, i, _, _, _, cc in o for c in cc], columns=["play", "rule", "v", "in1", "in2", "in3", "r1", "r2", "r3", "move", "side", "pct"]); P = pd.DataFrame([(uid, *x[:5]) for uid, o in hold for x in o], columns=["play", "rule", "v", "scored", "cuts", "matched"]); who = pd.DataFrame({"play": ids, "position": g, "player": pn}); K, P = K.merge(who), P.merge(who); K6, P6 = K[K.position != "LB"], P[P.position != "LB"]; HT, HP, HS = [], [], []; pc = lambda x: f1(100 * x); six = HR.by_six
    for w in cuts:
        rng = np.random.default_rng(0)
        for i, m in enumerate(R.NOISE):
            t, z = K6[(K6.rule == w) & (K6.v == i)], P6[(P6.rule == w) & (P6.v == i)]; lo, hi = HR.boot(t, "in2", rng); a = z.assign(new=z.cuts - z.matched).groupby("position")[["new", "cuts", "scored"]].sum().reindex(SIX); np_ = z.groupby("position").size().reindex(SIX); b = t[t.in2]
            HT.append({"noise": f"{m:g}x", "line": w, "cuts scored": len(t), "come back within 2 frames, % (95%)": f"{pc(six(t, 'in2'))} ({pc(lo)} to {pc(hi)})", "random": pc(six(t, "r2")), "within 1": pc(six(t, "in1")), "within 3": pc(six(t, "in3")), "same frame, % of those that come back": pc(np.mean([(b.move[b.position == p] == 0).mean() for p in SIX])), "cuts per play before": f2((a.scored / np_).mean()), "after": f2((a.cuts / np_).mean()), "new, % of the cuts after": pc((a.new / a.cuts).mean())}); HP.append({"noise": f"{m:g}x", "line": w, **{p: pc(K[(K.rule == w) & (K.v == i) & (K.position == p)].in2.mean()) for p in POS}, "his max " + TOPS[1][0]: None})
            tt = t.play.map(dict(zip(ids, tb))); HP[-1].pop("his max " + TOPS[1][0]); HP[-1].update({f"his max {k}": pc(t.in2[tt == k].mean()) for k in TOPS[1]}); w_ = 1 / t.groupby("position").play.transform("size"); c = pd.cut(t.side, YDS[0], right=False, labels=YDS[1]); HS.append({"noise": f"{m:g}x", "line": w, **{k: f"{100 * np.average(t.in2[c == k], weights=w_[c == k]):.0f} ({(c == k).sum():,})" if (c == k).any() else "-" for k in YDS[1]}})
    srt = lambda x: pd.DataFrame(x).sort_values(["noise"], kind="stable"); assert HT[0]["come back within 2 frames, % (95%)"] == "95.4 (95.2 to 95.7)" and HT[1]["come back within 2 frames, % (95%)"] == "90.4 (90.0 to 90.7)" and HT[1]["random"] == "25.0", "the old noise check is not the hold report's"; say("cut tables")
    # ---- 2. separate groups
    P1, GR = [], []
    for (n, _), z in tests.items():
        i = R.rows(G[NEW], n); lab, hd = final[n, NEW]; c = np.bincount(lab); P1.append({"plays": n, "segments": len(i), "trees": len(z), "groups in the final tree": int((c > 0).sum()), "trees with a kept split, %": f"{100 * np.mean([len(a[0]) > 0 for a in z]):.0f}", "trees with a possible small type, %": f"{100 * np.mean([a[1] > 0 for a in z]):.0f}", "first split: middle p": f"{np.nanmedian([a[2] for a in z]):.2g}", "how often a kept split holds up in the other trees": f"{100 * np.mean([h['holdup'] for h in hd]):.0f}%" if hd else "-"}); t = seg[NEW].iloc[i]
        for k in np.flatnonzero(c) if (c > 0).sum() > 1 else ():
            e = t[lab == k]; GR.append({"plays": n, "group": int(k) + 1, "segments": len(e), "speed is higher at the end than at the start, %": f1(100 * e.up.mean()), "middle start, % of max": f"{100 * (e.v0 / e.top).median():.0f}", "middle end, % of max": f"{100 * (e.v1 / e.top).median():.0f}", "middle frames": f"{e.frames.median():.0f}"})
    # ---- 3. checks, as in the pilot
    B = S3.Boot(player, g); ci = lambda x: "{:+.1f} ({:+.1f} to {:+.1f})".format(x[0], *np.nanquantile(x[1:], [.025, .975]))
    def routes(w, n, lab):
        t, q = seg[w], G[w]; p = t.play.to_numpy(); ok = q["in"][n] & (t.g == "WR").to_numpy() & ~q["last"] & pd.notna(route[p]) & (t.i1.to_numpy() <= np.nan_to_num(throw[p], nan=-1)); x, at = np.unique(p[ok], return_inverse=True); r = pd.factorize(route[x])[0]; may = (player[x][:, None] != player[x]) & (game[x][:, None] != game[x])
        a, c = T.same_route(lab[ok], at, may, r); rng = np.random.default_rng(0); null = [100 * np.nanmean(np.subtract(*T.same_route(lab[ok], at, may, rng.permutation(r)))) for _ in range(N_LAB)]; return pd.DataFrame({"player": player[x][at], "g": "WR", "gain": 100 * (a - c)}), null
    def check(w, n):
        q = G[w]; o = full[n, w][0]; i = R.rows(q, n); e = seg[w].iloc[i]; h = [hv[n, w, k][0] for k in range(REPS)]; ok = Q.fits(o["gs"], o["ga"], W.LIMIT)[i]
        E = e[["player", "g"]].assign(own=100. * ok, other=100 * np.mean([x["other"][0] for x in h], 0), k0=100. * (o["noisy"][0][i] == o["lab"][i]), k1=100. * (o["noisy"][1][i] == o["lab"][i]), **{f"n{c}": 100. * (o["g2"][i] <= c * o["g1"][i]) for c in NEAR}); X, null = routes(w, n, o["lab"]); T1, sm = sizes(len(o["C"]), e.assign(lab=o["lab"][i], out=~ok, yd=e.frames))
        return {"o": o, "i": i, "t": e, "ok": ok, "m": {c: B.mean(E, c)["all"] for c in E.columns[2:]}, "pair": np.mean([x["pair"] for x in h], 0), "hn": [y for x in h for y in x["number"]], "gain": B.mean(X, "gain")["WR"], "used": 100 * X.gain.notna().mean(), "null": null, "types": T1, "sm": sm, "chance": 100 * np.mean([np.sum(pd.Series(o["lab"][i][e.g == k]).value_counts(normalize=True) ** 2) for k in SIX])}
    KK = {(w, n): check(w, n) for w, n in RUNS}; say("checks")
    def column(k):
        m, sm = k["m"], k["sm"]
        return {"segments that made the types": f"{len(k['i']):,}", "types": f"{sm['types']:,}", "types that hold 90% of segments": f"{sm['types holding 90%']:,}", "largest type, % of segments": f1(sm["largest type %"]), "types under 10 players": f"{sm['types under 10 players']:,}", "segments in those, %": f2(sm["segments in those %"]), "types with one segment": sm["one-segment types"], "segments within both limits, %": f1(m["own"][0]), "types with over 5% outside": f"{sm['types over 5% outside']:,}",
                "other half of the players: within both limits, %": f1(m["other"][0]), "types per half": f"{np.mean(k['hn']):.0f}", "match between the halves' types (1 = the same)": f2(k["pair"][0]), "pairs kept together by both halves, % (chance)": f"{k['pair'][1]:.1f} ({k['pair'][2]:.1f})", "second type within 1.1x of the nearest, %": f1(m["n1.1"][0]), "within 1.25x, %": f1(m["n1.25"][0]), "same type after 0.5x noise, %": f1(m["k0"][0]), "after 1x noise, %": f1(m["k1"][0]), "same type by chance, %": f1(k["chance"]),
                "WR: same type, same route, points above chance (95%)": ci(k["gain"]), "the same with shuffled routes": f"{np.mean(k['null']):+.2f}", "WR segments used, %": f1(k["used"])}
    big = pd.DataFrame({HEAD[r]: column(KK[r]) for r in RUNS}).rename_axis("").reset_index(); hr = lambda x: f"{np.mean(x):.0f} ({min(x)} to {max(x)})"
    grow = pd.DataFrame([{"run": HEAD[r], "types": KK[r]["sm"]["types"], "with half the players: average of 10 (range)": hr(KK[r]["hn"]), "types of 10 or more players": KK[r]["sm"]["types"] - KK[r]["sm"]["types under 10 players"], "types under 10 players": KK[r]["sm"]["types under 10 players"], "types holding 90%": KK[r]["sm"]["types holding 90%"]} for r in RUNS]); COLS = [(OLD, 8000), (NEW, 8000), (NEW, ALL)]; ex, small, one_pos, tail = {}, None, [], []
    for r in COLS:
        k = KK[r]; e, lab = k["t"], k["o"]["lab"][k["i"]]; ww = group_weights(e.g.to_numpy()); rng = np.random.default_rng(0); pm = pd.Series(e.top.to_numpy())
        for nm_, y in (("position", np.stack([(e.g == x).to_numpy(float) for x in SIX], 1)), ("his max, yd/s", pm.to_numpy()), ("his max, with each position's average taken out", (pm - pm.groupby(e.g.to_numpy()).transform("mean")).to_numpy()), ("frames", e.frames.to_numpy(float)), ("size of the speed change, % of his max", e.dp.to_numpy()), ("speed at the start, % of his max", (e.v0 / e.top).to_numpy()), ("where in the play it starts, %", e["where"].to_numpy())):
            ex.setdefault(nm_, {"explained, %": nm_})[HEAD[r] + " (shuffled labels)"] = f"{100 * Q.explained(lab, y, ww):.1f} ({100 * np.mean([Q.explained(rng.permutation(lab), y, ww) for _ in range(5)]):.1f})"
        tiny = (k["types"].players < TINY).reindex(range(len(k["o"]["C"]))).to_numpy()[lab]; D = pd.DataFrame({"w": ww, "tiny": tiny, "a": k["o"]["noisy"][0][k["i"]] != lab, "b": k["o"]["noisy"][1][k["i"]] != lab, "p": pd.cut(e.dp.to_numpy(), PCT[0], right=False, labels=PCT[1]), "y": pd.cut(e.dv.to_numpy(), YDS[0], right=False, labels=YDS[1])}); q = [{"speed change": f"{z}" + (" of his max" if c == "p" else ""), **{f"{h}: {HEAD[r]}": (f"{len(d):,}" if x is None else f1(100 * np.average(d[x], weights=d.w))) for h, x in (("segments", None), ("in tiny types, %", "tiny"), ("changes type after 0.5x noise, %", "a"), ("after 1x, %", "b"))}} for c in ("p", "y") for z, d in D.groupby(c, observed=False) if len(d)]
        small = pd.DataFrame(q) if small is None else small.merge(pd.DataFrame(q), on="speed change", how="outer", sort=False)
        Ty = k["types"]; by_ = e.assign(lab=lab).groupby("lab").top; a_ = Ty[Ty.segments >= 20]; ps = [f"{x} %" for x in SIX]; one_pos.append({"run": HEAD[r], "types of 20 or more segments": len(a_), "of those, over half one position": int((a_[ps].max(axis=1) > 50).sum()), "over half one player": int((a_["largest player's share %"] > 50).sum()), "his max inside a type, 90% point / 10% point: middle type": f2((by_.quantile(.9) / by_.quantile(.1)).reindex(a_.index).median()), "in all segments": f2(np.divide(*wquantile(e.top.to_numpy(), ww, [.9, .1])))})
        t, q = seg[r[0]], G[r[0]]; fit = Q.fits(k["o"]["gs"], k["o"]["ga"], W.LIMIT)
        for lb, z in (("finished", (t.g != "LB") & ~t["last"]), ("last segments", (t.g != "LB") & t["last"]), ("LB (only 2 players), finished", (t.g == "LB") & ~t["last"])):
            z = z.to_numpy() & q["in"][r[1]]; tail.append({"run": HEAD[r], "segments": lb, "number": int(z.sum()), "within both limits, %": f1(100 * pd.Series(fit[z]).groupby(t.g.to_numpy()[z]).mean().mean())})
    small = small.set_index("speed change").loc[[f"{z} of his max" for z in PCT[1]] + YDS[1]].reset_index(); small = small[["speed change", *sorted(small.columns[1:], key=lambda c: ["segments", "in tiny", "changes", "after"].index(next(z for z in ("segments", "in tiny", "changes", "after") if c.startswith(z))))]].fillna("-")
    # ---- 4. what is saved
    k = KK[NEW, ALL]; o, t, q, p = k["o"], seg[NEW], G[NEW], seg[NEW].play.to_numpy(); nt = len(o["C"]); A = o["A"] * Q.SCALE; Ty = k["types"]; i1, i2, g1, g2 = W.two_nearest(q["Z"], o["C"]); assert np.array_equal(i1, o["lab"]); gs, ga, gt = W.type_gaps(A); ii, jj = np.triu_indices(nt, 1); tiny = (Ty.players < TINY).to_numpy(); fit = Q.fits(o["gs"], o["ga"], W.LIMIT)
    pd.DataFrame({"type_a": ii + 1, "type_b": jj + 1, "speed_gap_pct": gs[ii, jj], "acceleration_gap": ga[ii, jj], "gap_together": gt[ii, jj]}).to_csv(od / "gaps_between_types.csv", index=False, float_format="%.4f"); np.savez_compressed(od / "average_curves.npz", **{f"{PNAME}|{n}": KK[NEW, n]["o"]["A"] * Q.SCALE for n in SIZES}); near = np.where(np.eye(nt, dtype=bool), np.inf, gt); nb = near.argmin(1); r_ = np.arange(nt)
    ja, sa = [np.concatenate([W.touches(one(fl, i), d.i0.to_numpy(), d.i1.to_numpy()) for i, d in t.groupby("play")]) for fl in (jf, sf)]
    def frame(n):
        k_ = KK[NEW, n]["o"]; a, b, x, y = W.two_nearest(q["Z"], k_["C"]); m = q["in"][n]; few = (KK[NEW, n]["types"].players < TINY).to_numpy(); return pd.DataFrame({"play": ids[p], "nfl_id": pn[p], "position": t.g, "segment": t.segment, "start": t.i0, "end": t.i1, "frames": t.frames, "his_max": t.top, "start_speed": t.v0, "end_speed": t.v1, "speed_change": t.dv, "plays_used": n, "type": a + 1, "speed_gap_pct": k_["gs"] * 10, "acceleration_gap": k_["ga"], "gap_together": x, "fits": Q.fits(k_["gs"], k_["ga"], W.LIMIT), "second_type": b + 1, "second_gap_together": y, "last_segment": t["last"], "used_to_make_types": m & ~t["last"] & (t.g != "LB"), "type_under_10_players": few[a], "position_jump": ja, "stuck_at_sideline": sa})[m]
    frame(ALL).drop(columns="plays_used").to_parquet(od / "segment_types.parquet", index=False); pd.concat([frame(n) for n in SIZES[:2]], ignore_index=True).to_parquet(od / "segment_types_4000_and_8000.parquet", index=False)
    D = Ty.rename(columns={"yd p10": "frames 10%", "yd median": "frames middle", "yd p90": "frames 90%"}); by_ = k["t"].assign(lab=o["lab"][k["i"]]).groupby("lab")
    for c, h in (("top", "his max yd/s"), ("dp", "speed change % of max"), ("dv", "speed change yd/s"), ("v0", "start speed yd/s"), ("v1", "end speed yd/s")):
        D[f"{h} middle"] = by_[c].median().reindex(D.index)
    D["first segments %"] = 100 * by_["first"].mean(); D["closest type"], D["gap to it: speed %"], D["gap to it: acceleration"], D["gap to it: together"] = nb + 1, gs[r_, nb], ga[r_, nb], gt[r_, nb]; D["segments with a jump"] = pd.Series(ja[k["i"]]).groupby(o["lab"][k["i"]]).sum().reindex(D.index).fillna(0).astype(int); D.rename_axis("type").reset_index().assign(type=lambda d: d.type + 1).to_csv(od / "types.csv", index=False, float_format="%.3f"); say("saved")
    share = lambda z: f"{100 * np.average(z):.0f}%"; cl = gt[r_, nb]; close_t = pd.DataFrame([{"types": lb, "number": int(m.sum()), "gap to the closest type, speed, % of max: middle (10 to 90%)": "{:.1f} ({:.1f} to {:.1f})".format(*np.quantile(gs[r_, nb][m], [.5, .1, .9])), "acceleration, yd/s²": "{:.2f} ({:.2f} to {:.2f})".format(*np.quantile(ga[r_, nb][m], [.5, .1, .9])), "together": "{:.2f} ({:.2f} to {:.2f})".format(*np.quantile(cl[m], [.5, .1, .9])), "closest type is within both limits": share((gs[r_, nb][m] <= W.PAIR[0]) & (ga[r_, nb][m] <= W.PAIR[1]))} for lb, m in (("all", np.ones(nt, bool)), ("10 or more players", ~tiny), ("under 10 players", tiny)) if m.any()])
    each = pd.DataFrame({"type": r_ + 1, "share, %": Ty["share %"].map(f2), "segments": Ty.segments.astype(int), "players": Ty.players.astype(int), "middle frames": Ty["yd median"].map(lambda x: f"{x:.0f}"), "closest type": nb + 1, "speed gap, %": [f1(x) for x in gs[r_, nb]], "accel. gap, yd/s²": [f2(x) for x in ga[r_, nb]], "together": [f2(x) for x in cl]})
    # ---- tiny types and jumps
    base = ~t["last"].to_numpy() & (t.g != "LB").to_numpy(); rows, pages = [], []
    for c in np.flatnonzero(tiny):
        z = np.flatnonzero(o["lab"] == c); mk = base[z]; f = z[mk]; w_ = np.r_[f, z[~mk]]; rows.append({"type": c + 1, "segments": len(f), "players": int(Ty.players[c]), "positions": ", ".join(f"{a} {b}" for a, b in t.g.iloc[f].value_counts().items()), "middle frames": f"{t.frames.iloc[f].median():.0f}", "middle his max": f1(t.top.iloc[f].median()), "closest type (gap together)": f"{nb[c] + 1} ({cl[c]:.2f})", "with a jump": f"{int(ja[f].sum())} of {len(f)}", "y stuck at the sideline": int(sa[f].sum()), "last segments and LB added afterward (with a jump)": f"{int((~mk).sum())} ({int(ja[z[~mk]].sum())})"}); R_ = []
        for j in w_:
            i = p[j]; R_.append((f"{t.g.iloc[j]}, play {ids[i]}, player {pn[i]}, segment {t.segment.iloc[j]}{'' if base[j] else (' (last segment)' if t['last'].iloc[j] else ' (LB)') + ', typed afterward'}. {'JUMP in the tracked position' if ja[j] else 'no jump'}{', y stuck at the sideline' if sa[j] else ''}", one(s, i), one(v, i), *raw[i], int(t.i0.iloc[j]), int(t.i1.iloc[j]), one(jf, i), top[i]))
        pages += [(f"Type {c + 1}: {len(f)} segments, {int(Ty.players[c])} players" + (f" (page {b // 5 + 1} of {-(-len(R_) // 5)})" if len(R_) > 5 else ""), A[c], R_[b:b + 5]) for b in range(0, len(R_), 5)]
    ft = base & tiny[o["lab"]]; jt_ = pd.DataFrame([{"finished segments": lb, "number": int(m.sum()), "with a jump": int(ja[m].sum()), "with a jump, %": f2(100 * ja[m].mean()), "y stuck at the sideline": int(sa[m].sum())} for lb, m in (("in types under 10 players", ft), ("in all other types", base & ~ft)) if m.any()])
    # ---- drawings
    sh = Ty["share %"].to_numpy(); perm = np.random.default_rng(0).permutation(len(k["i"])); lab, pl, Z = o["lab"][k["i"]], k["t"].player.to_numpy(), q["Z"][k["i"]] * Q.SCALE; show = []
    for c in range(nt):
        z = perm[lab[perm] == c]; z = z[np.sort(np.unique(pl[z], return_index=True)[1])][:12]; show.append((c, sh[c], Ty["yd median"][c], A[c], Z[z]))
    jobs = [(f"Limits {PNAME}, all plays: types {b + 1} to {min(b + SHOWN, nt)} of {nt} ({sh[b:b + SHOWN].sum():.1f}% of segments)\nOrange = the type's average. Blue = up to 12 random segments from different players. Title: share of segments, positions equal, and the middle length. Speed above, acceleration below.", show[b:b + SHOWN], od / f"types_page_{b // SHOWN + 1}.png") for b in range(0, nt, SHOWN)]
    row = {a: j for j, a in enumerate(ids)}; pp = [(g_, x, pn[row[x]], one(s, row[x]), one(v, row[x]), [(int(t.i0[c]), int(t.i1[c]), int(o["lab"][c]), bool(fit[c]), bool(t["last"][c])) for c in np.flatnonzero(p == row[x])], cuts[OLD][row[x]]) for g_, w_ in shown.items() for x in w_]
    with Pool(6) as pool:
        js = [pool.apply_async(draw_types, (j,)) for j in jobs] + [pool.apply_async(draw_plays, ((pp, od / "plays.pdf"),))] + ([pool.apply_async(draw_tiny, ((pages, od / "types_under_10_players.pdf"),))] if pages else []); [x.get() for x in js]
    say("drawings")
    # ---- report
    O = ["# Speed layer: a line of 0.4 yd/s for way 3, and the full run of types", "", *([f"**The full run has {nt} types, over the 200 you asked to be told about.** It is saved as it is.", ""] if nt > 200 else []), f"Way 3 with the new line, 0.4 yd/s for every player instead of 9.35% of his max. Types: limits {PNAME}, speed still in % of his max. Development players only. Types have numbers only, and these numbers have nothing to do with the old types' numbers. No recommendation. Settings: LOG.md, 2026-12-22. LB (2 players) isn't used to make types and isn't in the totals.", "", SUMMARY, "",
         "## 1. The new cuts", "", f"All 17,316 plays. Stay = same frame. Without LB: {tot['old']:,} old cuts, {tot['new']:,} cuts with the new line. {tot['stay']:,} old cuts stay ({100 * tot['stay'] / tot['old']:.1f}%), {tot['old'] - tot['stay']:,} go and {tot['new'] - tot['stay']:,} are new.", "", md(cut_t), "", "**By his max on the play**", "", md(top_t), "", "**Segments**", "", md(pd.DataFrame(LEN)), "", md(lenp), "",
         "### Do the cuts hold up under noise?", "", "The hold report's check, same noise, old line against new. A cut comes back if the noisy play has one within 2 frames.", "", md(srt(HT)), "", "By position and by his max (yd/s), % that come back within 2 frames:", "", md(srt(HP)), "", "By how much speed changes on the smaller side of the cut, % that come back within 2 frames (number of cuts):", "", md(srt(HS)), "",
         "## 2. The types at all three sizes", "", "Positions count equally. Finished segments only. The old middle pair was worked out again and gives exactly its saved types.", "", md(big), "", "## 3. Does the count still settle?", "", "Half the players = the 5 halvings in the checks (10 halves), with about half the plays.", "", md(grow), "",
         "## 4. Are there separate groups?", "", md(pd.DataFrame(P1)), "", *(["What is in the groups:", "", md(pd.DataFrame(GR)), ""] if GR else []), "## 5. How far apart are the types?", "", f"Gaps between average curves, all plays. Together = root of (speed gap / {W.PAIR[0]:g})² + (acceleration gap / {W.PAIR[1]:g})². Every pair: gaps_between_types.csv.", "", md(close_t), "",
         f"## 6. Types under {TINY} players", "", "A jump = a raw step in the tracked position that doesn't fit the vendor's own speed by over 3 yd/s, in the segment or within 2 frames of it. " + ("[Every segment with its whole play](types_under_10_players.pdf). Nothing was removed or merged." if len(rows) else "There are none."), "", *([md(jt_), "", md(pd.DataFrame(rows)), ""] if len(rows) else []),
         "## 7. What do the types sort by?", "", "How much of the differences between segments lies between types. In brackets: with shuffled labels.", "", md(pd.DataFrame(ex.values())), "", md(pd.DataFrame(one_pos)), "", "## 8. Small changes in speed", "", f"From the segment's start to its end. Tiny types = under {TINY} players.", "", md(small), "", "## 9. Last segments and LB", "", "They got a type afterward.", "", md(pd.DataFrame(tail)), "",
         "## 10. Every type and its closest type", "", md(each), "", "## Drawings and files", "", "- Every type: " + ", ".join(f"[page {i}]({j[-1].name})" for i, j in enumerate(jobs, 1)), "- [Plays](plays.pdf): the 42 random plays used before, with the new cuts and type numbers. Old cuts are marked too.", "- segment_types.parquet: every segment of all plays, with its type, both gaps, second closest type, frames, his max, start and end speed, and marks for last segments, for whether it helped make the types, and for jumps. The two smaller runs: segment_types_4000_and_8000.parquet.", "- types.csv: every type with positions, frames, his max and closest type. average_curves.npz: 20 speeds, then 20 accelerations.", ""]
    (od / "report.md").write_text("\n".join(O)); say("done")


SUMMARY = """## What we learned

**The new cuts**
- **Most cuts stay.** 97% of the old cuts are still there. Cuts per play go from 2.00 to 2.08, and 11% of plays change at all.
- **Fast players get more cuts, slow players fewer.** WRs go from 1.49 to 1.68 per play and OL from 2.31 to 2.14. At a max over 4.3 yd/s, 0.4 yd/s is less than the old line. Under it, it is more.
- **For the slowest players the line is now high.** With a max under 2 yd/s (222 plays), 0.4 yd/s is about 22% of his max, and cuts per play drop from 2.68 to 1.94.
- **The cuts hold up under noise as well as before:** 95.4% come back at 0.5x (95.4% before) and 90.2% at 1x (90.4% before). Small changes are still the weak spot. With under 0.5 yd/s on the smaller side, 67% come back at 1x, against 73% before.

**The types**
- **All plays give 136 types.** 64 of them hold 90% of segments. That is under your 200 mark.
- **The count still doesn't keep growing:** 131 types at 4,000 plays, 121 at 8,000 and 136 at all 17,316. It moves up and down by about as much as when half the players are used (107 to 121 on all plays). Types with 10 or more players stay at 106, 106 and 111.
- **More plays make the types steadier.** Types from two halves of the players match 0.45, 0.49 and 0.56 as plays are added. 97.7% of the other half's segments fit. 89.7% of segments keep their type after 0.5x noise, and 79.9% after 1x.
- **They are still slices of a continuous range.** The splitting test finds the same two groups as before (speed going up, speed going down) and nothing inside them. 44% of segments are almost as close to a second type (within 1.25x).
- **Neighboring types are close.** Of the types with 10 or more players, 99% have a closest type within both limits.
- **WR routes:** same type means same route 5.5 points more often than chance.

**The types under 10 players**
- **There are 25, with 77 segments (0.25%).**
- **Jumps in the tracked position explain some of them, not all.** 17 of the 77 segments (22%) have a jump, against 0.08% of all other segments. In 10 of the 25 types every segment has one, including 8 of the 9 types with a single segment. In 11 types no segment has one.
- The jump check only finds large jumps, so 'no jump' doesn't prove the tracking is right."""

if __name__ == "__main__":
    main()
