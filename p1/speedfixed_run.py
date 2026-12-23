"""Speed layer: way 3 without its side effect, and the types made again on all plays (LOG.md, 2026-12-22). Earlier results are only read.

    .venv/bin/python -m p1.speedfixed_run          -> out/reports/speed/types_fixed/
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # first: it sets the thread limits

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from matplotlib.backends.backend_pdf import PdfPages

from . import cutnoise, data, dip as DIP, pathcut_step3 as S3, pathcut_types as T, speedcut as C, speedfix as X, speedfull as W, speednocut, speedhold as H, speedhold_run as HR, speedtypes as Q, typesplit as TS
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import group_weights, wquantile
from .pathcut_step4 import HALVINGS, N_LAB, NEAR, REPS, SHOWN, sizes
from .speed_explore import BLUE, INK2, ORANGE, POS, name, pick, plt
from .speedfull_run import draw_tiny, draw_types
from .speedhold_run import PCT, YDS, md

SIX, ALL = R.SIX, 17316
SIZES, OLD, NEW, TINY = (ALL,), "old", "new", 10
RUNS = [(OLD, ALL), (NEW, ALL)]
HEAD = {(OLD, ALL): "current 136 (old rule)", (NEW, ALL): "new types (new rule)"}
PNAME = f"{W.PAIR[0]:g}% and {W.PAIR[1]:g} yd/s²"
f1, f2 = (lambda v: f"{v:.1f}"), (lambda v: f"{v:.2f}")


def match(a, b, g):
    """Two sortings of the same segments, compared inside each position and averaged, as in the check with two halves."""
    return np.mean([T.together(a[g == k], b[g == k]) for k in SIX], 0)


def init(G):
    """Workers of the pilot, with one limit and the old and new segments."""
    Q.LIMITS = (W.LIMIT,); R.VARIANTS.update({OLD: (OLD, "both"), NEW: (NEW, "both")}); R._init(G)


def w_hold(a):
    """The hold-up test's noise check on one play, with the old and the new line."""
    uid, s, noisy = a; out = []
    for v, f in ((OLD, W.cut), (NEW, X.cut)):
        orig = f(s); e = s[np.r_[0, orig, len(s) - 1]]; d = np.abs(np.diff(e)); side = np.minimum(d[:-1], d[1:]) if len(orig) else []
        for i, z in enumerate(noisy):
            new = f(z); hit = [H.match(orig, new, t) >= 0 for t in H.TOLS]; two = H.match(orig, new, 2); ch = H.by_chance(orig, len(new), len(s), 0, HR.DRAWS, (uid * 31 + i) % 2 ** 31)
            out.append((v, i, len(orig), len(new), int((two >= 0).sum()), [(*(h[j] for h in hit), *ch[j], abs(orig[j] - new[two[j]]) if two[j] >= 0 else -1, side[j], 100 * side[j] / s.max()) for j in range(len(orig))]))
    return uid, out


# ---------------------------------------------------------------- drawing
def draw_plays(a):
    """As before, with fixed spacing (the automatic one squashed a page)."""
    pages, f = a
    with PdfPages(f) as pdf:
        for page, (g, uid, player, s, v, seg, old) in enumerate(pages, 1):
            fig, ax = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True); fig.set_layout_engine("none"); fig.subplots_adjust(left=.06, right=.985, top=.865, bottom=.07, hspace=.06); k = np.arange(len(s))
            for m, (i0, i1, lab, fit, last) in enumerate(seg):
                for q, y in enumerate((s, v)):
                    ax[q].plot(k[i0:i1 + 1], y[i0:i1 + 1], color=INK2 if last else (BLUE, "#0d366b")[m % 2], lw=2.3, ls=(0, (4, 1.5)) if last else "-")
                    if i0:
                        ax[q].axvline(i0, color=ORANGE, lw=1.6)
                ax[0].annotate(f"{lab + 1}{'*' if last else ''}{'' if fit else ' x'}", ((i0 + i1) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=12, fontweight="bold", annotation_clip=False)
            ax[0].plot(old, np.zeros(len(old)), "^", ms=9, color=INK2, clip_on=False, zorder=5); ax[0].set_ylim(0, s.max() * 1.08); ax[0].set_ylabel("speed, yd/s"); ax[1].set_ylabel("acceleration, yd/s²"); ax[1].axhline(0, color=INK2, lw=.8); ax[1].set_xlabel("frames since the snap (0.1 s each)")
            fig.suptitle(f"Page {page}.  {name(g)}, play {uid}, player {player}.  His max: {s.max():.1f} yd/s\nOrange = cut with the new rule.  Gray triangle = cut with the old rule.  Number = type.  * and dashed = last segment.  x = over a limit", fontsize=10, y=.985); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------- run
def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "types_fixed"); rep = cfg["paths"]["out"] / "reports"
    F = pd.read_parquet(rep / "speed/explore/vectors.parquet"); start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; ids = F.play.to_numpy()[start]; s, v = F.speed.to_numpy(), F.acceleration.to_numpy(); top = np.maximum.reduceat(s, start); L = np.diff(off)
    u = data.game_units(cfg).set_index("unit_id").reindex(ids); assert len(ids) == ALL and u.nfl_id.notna().all(), "a play is not a development play"
    order = np.random.default_rng(0).permutation(ids); inn = {n: np.isin(ids, order[:n]) for n in SIZES}; shown = pick(u.reset_index(), np.random.default_rng(0))
    player, g = pd.factorize(u.nfl_id)[0], u.pos_group.to_numpy().astype(str); game = pd.factorize(u.game_id.astype(str) + "_" + u.play_id.astype(str))[0]; route = u.route_ran.to_numpy(object); throw = (u.pass_fi - u.snap_fi).to_numpy(float); pn = u.nfl_id.to_numpy()
    tr = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist(); nm = cutnoise.noise_model(cfg); say("plays")
    with Pool(10) as pool:
        r = pool.map(R.w_noise, [(t["id"], t["k"], t["x"], t["y"], nm) for t in tr], chunksize=100)
    ns = [[np.concatenate([x[m][d] for x in r]) for d in (0, 1)] for m in range(2)]; raw = [(t["x"][t["k"] >= 0], t["y"][t["k"] >= 0]) for t in tr]; jf = np.concatenate([W.jumps(t["x"], t["y"], t["s"])[t["k"] >= 0] for t in tr]); sf = np.concatenate([y.round(2) == W.SIDE for _, y in raw]); one = lambda z, i: z[off[i]:off[i + 1]]
    # ---- cuts, old and new
    cuts = {OLD: [W.cut(one(s, i)) for i in range(ALL)], NEW: [X.cut(one(s, i).copy()) for i in range(ALL)]}; saved = pd.read_parquet(rep / "speed/types_full/segment_types.parquet"); G, seg = {"table": DIP.null_table()}, {}
    for w, c in cuts.items():
        n = np.array([len(q) for q in c]); p = np.repeat(np.arange(ALL), n + 1); i0 = np.concatenate([np.r_[0, q] for q in c]).astype(int); i1 = np.concatenate([np.r_[q, l - 1] for q, l in zip(c, L)]).astype(int); a, b = off[p] + i0, off[p] + i1; last = np.r_[p[1:] != p[:-1], True]
        t = pd.DataFrame({"play": p, "i0": i0, "i1": i1, "frames": i1 - i0, "first": i0 == 0, "where": i0 / (L[p] - 1), "top": top[p], "v0": s[a], "v1": s[b], "dv": np.abs(s[b] - s[a]), "dp": 100 * np.abs(s[b] - s[a]) / top[p], "player": player[p], "g": g[p], "last": last, "up": s[b] > s[a]}); t["segment"] = t.groupby("play").cumcount() + 1; seg[w] = t
        G[w] = {"Z": Q.numbers(s, v, a, b, top[p]) / Q.SCALE, "N": [Q.numbers(x, y, a, b, np.maximum.reduceat(x, start)[p]) / Q.SCALE for x, y in ns], "player": player[p], "g": g[p], "last": last, "in": {m: inn[m][p] for m in SIZES}}; assert np.isfinite(G[w]["Z"]).all() and t.frames.min() >= C.MIN_LEN
    assert np.array_equal(saved.play, ids[seg[OLD].play]) and np.array_equal(saved.start, seg[OLD].i0) and np.array_equal(saved.end, seg[OLD].i1), "the old cuts are not the saved ones"
    up, on = np.unique(player, return_index=True); ug = g[on]; q6 = ug != "LB"; rng = np.random.default_rng(4); half = [up[q6][TS.halves(up[q6], ug[q6], rng)] for _ in range(HALVINGS)]; none = ((None, None),)
    with Pool(10, initializer=init, initargs=(G,)) as pool:
        hold = pool.map(w_hold, [(int(ids[i]), one(s, i), [one(z[0], i) for z in ns]) for i in range(ALL)], chunksize=200); say("cuts and the noise check")
        tests = {(ALL, w): [] for w in cuts}; jt = pool.imap_unordered(R.w_test, [(ALL, w, h, half[h]) for h in range(HALVINGS) for w in cuts], chunksize=2)
        y = pool.imap_unordered(R.w_halves, [(n, w, k, half[k], none) for w, n in RUNS[::-1] for k in range(REPS)], chunksize=1); full = dict(pool.imap_unordered(R.w_types, [(n, w, (None,)) for w, n in RUNS[::-1]], chunksize=1)); hv = dict(y)
        for k, o in jt:
            tests[k] += o
        final = dict(pool.imap_unordered(R.w_final, [(k, z, len(R.rows(G[k[1]], ALL))) for k, z in tests.items()], chunksize=1))
    say(f"types: {[len(full[n, w][0]['C']) for w, n in RUNS]}")
    assert np.array_equal(saved.type, full[ALL, OLD][0]["lab"] + 1), "the current 136 are not the saved ones"
    # ---- 1. the cuts
    mean6 = lambda x: float(np.mean([x[g == p].mean() for p in SIX])); nc = {w: np.array([len(c) for c in cuts[w]]) for w in cuts}; stay = np.array([len(np.intersect1d(a, b)) for a, b in zip(cuts[OLD], cuts[NEW])]); by = lambda x, f: {**{p + (" (2 players)" if p == "LB" else ""): f(x[g == p].mean()) for p in POS}, "all six": f(mean6(x))}
    cut_t = pd.DataFrame([{"cuts per play": "old rule", **by(nc[OLD], f2)}, {"cuts per play": "new rule", **by(nc[NEW], f2)}, {"cuts per play": "stay", **by(stay, f2)}, {"cuts per play": "go", **by(nc[OLD] - stay, f2)}, {"cuts per play": "new", **by(nc[NEW] - stay, f2)}, {"cuts per play": "plays with no cuts, old, %", **by(100. * (nc[OLD] == 0), f1)}, {"cuts per play": "plays with no cuts, new, %", **by(100. * (nc[NEW] == 0), f1)}, {"cuts per play": "plays where any cut changes, %", **by(100. * ((nc[OLD] != stay) | (nc[NEW] != stay)), f1)}])
    tot = {"old": int(nc[OLD][g != "LB"].sum()), "new": int(nc[NEW][g != "LB"].sum()), "stay": int(stay[g != "LB"].sum())}; TOPS = ([0, 2, 4, 6, 8, 99], ["under 2", "2 to 4", "4 to 6", "6 to 8", "over 8"]); tb = pd.cut(top, TOPS[0], right=False, labels=TOPS[1]).astype(str); ok6 = g != "LB"
    top_t = pd.DataFrame([{"his max, yd/s": k, "plays": int((q := (tb == k) & ok6).sum()), "0.4 yd/s is, % of his max (middle play)": f1(np.median(40 / top[q])), "old cuts per play": f2(nc[OLD][q].mean()), "new cuts per play": f2(nc[NEW][q].mean()), "stay": f2(stay[q].mean()), "go": f2((nc[OLD] - stay)[q].mean()), "new": f2((nc[NEW] - stay)[q].mean())} for k in TOPS[1]]); qs = (.05, .25, .5, .75, .95); LEN = []
    for lb, w, z in ((f"{a} rule, {b}", w, l) for b, l in (("finished", False), ("last", True)) for a, w in ((OLD, OLD), (NEW, NEW))):
        t = seg[w]; t = t[(t["last"] == z) & (t.g != "LB")]; ww = group_weights(t.g.to_numpy()); q = lambda c: wquantile(t[c].to_numpy(float), ww, qs); LEN.append({"segments": lb, "number": len(t), "frames: 5%, 25%, middle, 75%, 95%": ", ".join(f"{x:.0f}" for x in q("frames")), "speed change, yd/s": ", ".join(map(f1, q("dv"))), "speed change, % of his max": ", ".join(f"{x:.0f}" for x in q("dp")), "under 6 frames, %": f1(100 * ww @ (t.frames < 6))})
    lenp = pd.DataFrame([{"middle length of finished segments, frames": w + " rule", **{p: f"{seg[w][(seg[w].g == p) & ~seg[w]['last']].frames.median():.0f}" for p in POS}} for w in cuts])
    K = pd.DataFrame([(uid, w, i, *c) for uid, o in hold for w, i, _, _, _, cc in o for c in cc], columns=["play", "rule", "v", "in1", "in2", "in3", "r1", "r2", "r3", "move", "side", "pct"]); P = pd.DataFrame([(uid, *x[:5]) for uid, o in hold for x in o], columns=["play", "rule", "v", "scored", "cuts", "matched"]); who = pd.DataFrame({"play": ids, "position": g, "player": pn}); K, P = K.merge(who), P.merge(who); K6, P6 = K[K.position != "LB"], P[P.position != "LB"]; HT, HP, HS = [], [], []; pc = lambda x: f1(100 * x); six = HR.by_six
    for w in cuts:
        rng = np.random.default_rng(0)
        for i, m in enumerate(R.NOISE):
            t, z = K6[(K6.rule == w) & (K6.v == i)], P6[(P6.rule == w) & (P6.v == i)]; lo, hi = HR.boot(t, "in2", rng); a = z.assign(new=z.cuts - z.matched).groupby("position")[["new", "cuts", "scored"]].sum().reindex(SIX); np_ = z.groupby("position").size().reindex(SIX); b = t[t.in2]
            HT.append({"noise": f"{m:g}x", "rule": w, "cuts scored": len(t), "come back within 2 frames, % (95%)": f"{pc(six(t, 'in2'))} ({pc(lo)} to {pc(hi)})", "random": pc(six(t, "r2")), "within 1": pc(six(t, "in1")), "within 3": pc(six(t, "in3")), "same frame, % of those that come back": pc(np.mean([(b.move[b.position == p] == 0).mean() for p in SIX])), "cuts per play before": f2((a.scored / np_).mean()), "after": f2((a.cuts / np_).mean()), "new, % of the cuts after": pc((a.new / a.cuts).mean())}); HP.append({"noise": f"{m:g}x", "rule": w, **{p: pc(K[(K.rule == w) & (K.v == i) & (K.position == p)].in2.mean()) for p in POS}, "his max " + TOPS[1][0]: None})
            tt = t.play.map(dict(zip(ids, tb))); HP[-1].pop("his max " + TOPS[1][0]); HP[-1].update({f"his max {k}": pc(t.in2[tt == k].mean()) for k in TOPS[1]}); w_ = 1 / t.groupby("position").play.transform("size"); c = pd.cut(t.side, YDS[0], right=False, labels=YDS[1]); HS.append({"noise": f"{m:g}x", "rule": w, **{k: f"{100 * np.average(t.in2[c == k], weights=w_[c == k]):.0f} ({(c == k).sum():,})" if (c == k).any() else "-" for k in YDS[1]}})
    srt = lambda x: pd.DataFrame(x).sort_values(["noise"], kind="stable"); assert [h["come back within 2 frames, % (95%)"][:4] for h in HT[:2]] == ["95.4", "90.2"] and HT[1]["random"] == "25.2", "the old rule's noise check is not the one in types_full"; say("cut tables")
    # ---- 2. separate groups
    P1, GR = [], []
    for (n, w), z in tests.items():
        i = R.rows(G[w], n); lab, hd = final[n, w]; c = np.bincount(lab); P1.append({"run": HEAD[w, n], "segments": len(i), "trees": len(z), "groups in the final tree": int((c > 0).sum()), "trees with a kept split, %": f"{100 * np.mean([len(a[0]) > 0 for a in z]):.0f}", "trees with a possible small type, %": f"{100 * np.mean([a[1] > 0 for a in z]):.0f}", "first split: middle p": f"{np.nanmedian([a[2] for a in z]):.2g}", "how often a kept split holds up in the other trees": f"{100 * np.mean([h['holdup'] for h in hd]):.0f}%" if hd else "-"}); t = seg[w].iloc[i]
        for k in np.flatnonzero(c) if (c > 0).sum() > 1 else ():
            e = t[lab == k]; GR.append({"run": HEAD[w, n], "group": int(k) + 1, "segments": len(e), "speed is higher at the end than at the start, %": f1(100 * e.up.mean()), "middle start, % of max": f"{100 * (e.v0 / e.top).median():.0f}", "middle end, % of max": f"{100 * (e.v1 / e.top).median():.0f}", "middle frames": f"{e.frames.median():.0f}"})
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
    grow = pd.DataFrame([{"run": HEAD[r], "types": KK[r]["sm"]["types"], "with half the players: average of 10 (range)": hr(KK[r]["hn"]), "types of 10 or more players": KK[r]["sm"]["types"] - KK[r]["sm"]["types under 10 players"], "types under 10 players": KK[r]["sm"]["types under 10 players"], "types holding 90%": KK[r]["sm"]["types holding 90%"]} for r in RUNS]); COLS = RUNS; ex, small, one_pos, tail = {}, None, [], []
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
    # ---- new types against old, on segments that did not change
    ta, tb_ = (seg[w].assign(row=np.arange(len(seg[w])), type=full[ALL, w][0]["lab"], used=~seg[w]["last"].to_numpy() & (seg[w].g != "LB").to_numpy()) for w in (OLD, NEW)); J = ta.merge(tb_, on=["play", "i0", "i1"], suffixes=("", "_n")); assert (J["last"] == J.last_n).all()
    no, nn = len(full[ALL, OLD][0]["C"]), len(full[ALL, NEW][0]["C"]); u6 = J[J.used]; ww = group_weights(u6.g.to_numpy()); tab = np.zeros((no, nn)); np.add.at(tab, (u6.type, u6.type_n), ww); ro, cn = linear_sum_assignment(-tab); partner = np.full(no, -1); partner[ro] = cn
    AO, AN = (full[ALL, w][0]["A"] * Q.SCALE for w in (OLD, NEW)); gs_, ga_ = Q.gaps(AO[:, None], AN[None]); inside = (gs_ <= W.PAIR[0]) & (ga_ <= W.PAIR[1]); gt_ = np.hypot(gs_ / W.PAIR[0], ga_ / W.PAIR[1]); Ty_o = KK[OLD, ALL]["types"]; MT = []
    for lb, q in (("finished, used to make both", J.used), ("last segments", J["last"] & (J.g != "LB"))):
        q = J[q]; w_ = group_weights(q.g.to_numpy()); a_, b_ = q.type.to_numpy(), q.type_n.to_numpy(); m_ = match(a_, b_, q.g.to_numpy()); tot_ = int(((ta["last"] == (lb == "last segments")) & (ta.g != "LB")).sum())
        MT.append({"segments that didn't change": lb, "number": f"{len(q):,}", "% of the old rule's": f1(100 * len(q) / tot_), "match (1 = the same)": f2(m_[0]), "pairs kept together by both, % (chance)": f"{m_[1]:.1f} ({m_[2]:.1f})", "new type is the old type's partner, %": f1(100 * w_ @ (partner[a_] == b_)), "new type's average within both limits of the old type's, %": f1(100 * w_ @ inside[a_, b_]), "gap between the two averages, together: middle (90%)": "{:.2f} ({:.2f})".format(*wquantile(gt_[a_, b_], w_, [.5, .9]))})
    has = partner >= 0; pg = gt_[np.arange(no)[has], partner[has]]; big_ = (Ty_o.players >= TINY).reindex(range(no)).to_numpy()[has]
    PT = pd.DataFrame([{"old types": lb, "number": int(m.sum()), "partner within both limits": int(inside[np.arange(no)[has], partner[has]][m].sum()), "same average (gap together under 0.05)": int((pg[m] < .05).sum()), "gap to the partner, together: middle (90%)": "{:.2f} ({:.2f})".format(*np.quantile(pg[m], [.5, .9]))} for lb, m in (("all with a partner", np.ones(has.sum(), bool)), ("10 or more players", big_), ("under 10 players", ~big_))])
    pd.DataFrame({"old_type": np.arange(no)[has] + 1, "new_type": partner[has] + 1, "share_of_old_type_pct": 100 * tab[np.arange(no)[has], partner[has]] / np.maximum(tab.sum(1)[has], 1e-12), "speed_gap_pct": gs_[np.arange(no)[has], partner[has]], "acceleration_gap": ga_[np.arange(no)[has], partner[has]], "gap_together": pg}).to_csv(od / "old_and_new_types.csv", index=False, float_format="%.4f")
    # ---- 4. what is saved
    k = KK[NEW, ALL]; o, t, q, p = k["o"], seg[NEW], G[NEW], seg[NEW].play.to_numpy(); nt = len(o["C"]); A = o["A"] * Q.SCALE; Ty = k["types"]; i1, i2, g1, g2 = W.two_nearest(q["Z"], o["C"]); assert np.array_equal(i1, o["lab"]); gs, ga, gt = W.type_gaps(A); ii, jj = np.triu_indices(nt, 1); tiny = (Ty.players < TINY).to_numpy(); fit = Q.fits(o["gs"], o["ga"], W.LIMIT)
    pd.DataFrame({"type_a": ii + 1, "type_b": jj + 1, "speed_gap_pct": gs[ii, jj], "acceleration_gap": ga[ii, jj], "gap_together": gt[ii, jj]}).to_csv(od / "gaps_between_types.csv", index=False, float_format="%.4f"); np.savez_compressed(od / "average_curves.npz", **{f"{PNAME}|{n}": KK[NEW, n]["o"]["A"] * Q.SCALE for n in SIZES}); near = np.where(np.eye(nt, dtype=bool), np.inf, gt); nb = near.argmin(1); r_ = np.arange(nt)
    ja, sa = [np.concatenate([W.touches(one(fl, i), d.i0.to_numpy(), d.i1.to_numpy()) for i, d in t.groupby("play")]) for fl in (jf, sf)]
    def frame(n):
        k_ = KK[NEW, n]["o"]; a, b, x, y = W.two_nearest(q["Z"], k_["C"]); m = q["in"][n]; few = (KK[NEW, n]["types"].players < TINY).to_numpy(); return pd.DataFrame({"play": ids[p], "nfl_id": pn[p], "position": t.g, "segment": t.segment, "start": t.i0, "end": t.i1, "frames": t.frames, "his_max": t.top, "start_speed": t.v0, "end_speed": t.v1, "speed_change": t.dv, "plays_used": n, "type": a + 1, "speed_gap_pct": k_["gs"] * 10, "acceleration_gap": k_["ga"], "gap_together": x, "fits": Q.fits(k_["gs"], k_["ga"], W.LIMIT), "second_type": b + 1, "second_gap_together": y, "last_segment": t["last"], "used_to_make_types": m & ~t["last"] & (t.g != "LB"), "type_under_10_players": few[a], "position_jump": ja, "stuck_at_sideline": sa})[m]
    frame(ALL).drop(columns="plays_used").to_parquet(od / "segment_types.parquet", index=False)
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
    first = (od / "check.md").read_text().split("\n## The rule\n")[1].strip()
    O = ["# Speed layer: way 3 without its side effect, and the types made again", "", *([f"**There are {nt} types, over 200.** They are saved as they are.", ""] if nt > 200 else []), f"The line is still 0.4 yd/s. Only the rule that places the cuts changed. Types: limits {PNAME}, all 17,316 plays, everything else as before. Development players only. Types have numbers only, and new numbers have nothing to do with old ones. No recommendation. Settings: LOG.md, 2026-12-22. LB (2 players) isn't used to make types and isn't in the totals.", "", SUMMARY, "",
         "## 1. The new rule and the new cuts", "", "Going forward, a high point becomes a cut once speed has dropped 0.4 yd/s below it, and a low point once speed has risen 0.4 above it. The first move of 0.4 only sets the direction. The snap and the end are never cuts.", "", "### Checks of the rule", "", first.replace("\n## The 5%", "\n### The 5%"), "",
         "### Old rule against new", "", f"Stay = same frame. Without LB: {tot['old']:,} old cuts, {tot['new']:,} with the new rule. {tot['stay']:,} stay ({100 * tot['stay'] / tot['old']:.1f}%), {tot['old'] - tot['stay']:,} go and {tot['new'] - tot['stay']:,} are new.", "", md(cut_t), "", "**By his max on the play**", "", md(top_t), "", "**Segments**", "", md(pd.DataFrame(LEN)), "", md(lenp), "",
         "### Do the cuts hold up under noise?", "", "Same noise, old rule against new. A cut comes back if the noisy play has one within 2 frames.", "", md(srt(HT)), "", "By position and by his max (yd/s), % that come back within 2 frames:", "", md(srt(HP)), "", "By how much speed changes on the smaller side of the cut, to the neighboring cut, the snap or the end, % that come back within 2 frames (number of cuts):", "", md(srt(HS)), "",
         "## 2. The new types next to the current 136", "", "Positions count equally. Finished segments only. The 136 were worked out again and are exactly the saved ones.", "", md(big), "", "With half the players (5 halvings, 10 halves):", "", md(grow), "", "## 3. Do the new types match the old ones on segments that didn't change?", "", "Same play, start and end under both rules. Partner = types paired one to one so that the most segments stay together. The match is the same number as between two halves of the players in section 2. Every pair of partners: old_and_new_types.csv.", "", md(pd.DataFrame(MT)), "", md(PT), "",
         "## 4. Are there separate groups?", "", md(pd.DataFrame(P1)), "", *(["What is in the groups:", "", md(pd.DataFrame(GR)), ""] if GR else []), "## 5. How far apart are the types?", "", f"Gaps between average curves, all plays. Together = root of (speed gap / {W.PAIR[0]:g})² + (acceleration gap / {W.PAIR[1]:g})². Every pair: gaps_between_types.csv.", "", md(close_t), "",
         f"## 6. Types under {TINY} players", "", "A jump = a raw step in the tracked position that doesn't fit the vendor's own speed by over 3 yd/s, in the segment or within 2 frames of it. " + ("[Every segment with its whole play](types_under_10_players.pdf). Nothing was removed or merged." if len(rows) else "There are none."), "", *([md(jt_), "", md(pd.DataFrame(rows)), ""] if len(rows) else []),
         "## 7. What do the types sort by?", "", "How much of the differences between segments lies between types. In brackets: with shuffled labels.", "", md(pd.DataFrame(ex.values())), "", md(pd.DataFrame(one_pos)), "", "## 8. Small changes in speed", "", f"From the segment's start to its end. Tiny types = under {TINY} players.", "", md(small), "", "## 9. Last segments and LB", "", "They got a type afterward.", "", md(pd.DataFrame(tail)), "",
         "## 10. Every type and its closest type", "", md(each), "", "## Drawings and files", "", "- Every type: " + ", ".join(f"[page {i}]({j[-1].name})" for i, j in enumerate(jobs, 1)), "- [Plays](plays.pdf): the 42 random plays used before, with the new cuts and type numbers. The old rule's cuts are marked too.", "- segment_types.parquet: every segment of all plays, with its type, both gaps, second closest type, frames, his max, start and end speed, and marks for last segments, for whether it helped make the types, and for jumps.", "- types.csv: every type with positions, frames, his max and closest type. average_curves.npz: 20 speeds, then 20 accelerations.", ""]
    (od / "report.md").write_text("\n".join(O)); speednocut.main("types_fixed", NO_CUTS, WHY); say("done")


SUMMARY = """## What we learned

**The rule**
- **The side effect is gone.** In all 17,316 plays, every turn of at least 0.4 yd/s on both sides is found, and every cut has at least 0.4 on both sides. Play 99827 now has 3 cuts.
- **Backward gives the same cuts,** apart from ties in 53 plays (speed stays level at the top or bottom, so the first level frame differs).
- **The 3-frame minimum removes 132 of 35,634 cuts (0.4%).** 94 were too close to the snap or the end, and 38 were too close to another cut.
- **0.4 yd/s still fits.** The line for a fake cut in 5% of plays at 0.73x noise is 0.39 and 0.435 yd/s (0.38 and 0.425 with the old rule). At 0.4, 4.4 to 8.0% of made plays get a fake cut, against 3.8 to 6.7% before.

**The cuts**
- **Every old cut stays, and 246 are new** (0.7% more). None go. 1.2% of plays change, most often OL (2.1%).
- **They hold up under noise about as well as before:** 95.6% come back at 0.5x (95.4% before) and 90.5% at 1x (90.2%).

**The types**
- **There are 121 types now, against 136.** The number holding 90% of segments is almost the same (63 and 64). Types under 10 players go from 25 to 16.
- **So the count itself is not exact.** Adding 246 cuts moved it by 15. With half the players it runs from 104 to 138.
- **The checks barely move:** the other half's segments fit 97.7% (97.7% before), halves match 0.56 (0.56), and 89.5% keep their type after 0.5x noise (89.7%).
- **On segments that didn't change, most types carry over.** The match is 0.86, against 0.56 between two halves of the players. 88% of these segments are in the partner of their old type, and for 99% the new type's average is within both limits of the old one's. 67 of the 121 new types have almost the same average as their old partner.
- **Of the 33 segments in types under 10 players, 15 have a jump in the tracked position** (45%, against 0.09% of the others).
- **Plays with no cuts fit better:** 92.4%, against 88.7% before. OL goes from 80.8 to 92.4%."""
NO_CUTS = """**What we learned**

- **823 plays have no cuts** (4.5%, positions equal), plus 12 for LB. It was 860 with the old rule.
- **None of them has a turn of 0.4 yd/s on both sides anymore.** Before, 36 did.
- **92.4% are within both limits,** against 88.7% before. Other last segments are at 87.9% and finished segments at 98.0%.
- **OL and DL gain the most:** OL from 80.8 to 92.4%, DL from 84.3 to 89.5%. Both are still below their other last segments (96.6 and 92.5%), while WR, TE and DB are above theirs.
- **Low max speed still goes with a bad fit:** 63% with a max under 2 yd/s (19 plays), against 96% over 8.
- **They use 40 of the 121 types, and 17 hold 90%.**"""
WHY = "With the new rule, only the 3-frame minimum can remove such a cut."

if __name__ == "__main__":
    main()
