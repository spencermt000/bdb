"""Speed layer: the 121 types, the shared set and the plain-rule set side by side (LOG.md, 2026-12-23). Run speedstart and speedshared first.

    .venv/bin/python -m p1.speedshared_run          -> out/reports/speed/types_shared/
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import data, pathcut_step3 as S3, pathcut_step6 as S6, pathcut_types as T, speedcombine as B, speedcombine_grid as G, speedfull as W, speedshared as H, speedtypes as Q
from .common import load_config, out_dir
from .pathcut_step4 import N_LAB, NEAR, REPS
from .speed_explore import BLUE, INK2, ORANGE, name, pick, plt, save
from .speedhold_run import md
from .speedshared import COMBINE, GAME, MORE, SETS

SIX, KINDS = B.SIX, B.KINDS
SIDES = {"games": GAME, "combine": COMBINE}
WORST = ("TERYL_AUSTIN_DRILL_2", "SHORT_SHUTTLE", "THREE_CONE_DRILL", "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION")
SHOWN, EACH = 40, 8
f1, f2 = (lambda v: "-" if pd.isna(v) else f"{v:.1f}"), (lambda v: "-" if pd.isna(v) else f"{v:.2f}")


# ---------------------------------------------------------------- pieces
def burst(gap_a, seg, Z, A):
    """Hard burst: ends faster than it starts, over the acceleration limit with these types, stronger than its type's average."""
    size = lambda v: np.abs(v[:, Q.N_PT:]).mean(1); return (gap_a > W.PAIR[1]) & (seg.end_speed > seg.start_speed).to_numpy() & (size(Z) > size(A))


def holding(w, share=.9):
    """How many of the largest types hold this share of the weight."""
    v = np.sort(w)[::-1]; return int(np.searchsorted(np.cumsum(v) / v.sum(), share - 1e-12) + 1)


def table(seg, lab, w, nt, bursts, nearest, A):
    """One row per type, from the rows that made the types. w: the weights used to make them."""
    e = pd.DataFrame({"t": lab, "w": w, "side": seg.side.to_numpy(), "nfl": seg.nfl.to_numpy(), "b": bursts, "real": (seg.start == "real").to_numpy() & (seg.segment == 0).to_numpy(), "slow": (seg.start != "").to_numpy(), "frames": seg.frames.to_numpy(), "drill": seg.drill.to_numpy()}); cnt = lambda m, v=None: np.bincount(e.t[m], None if v is None else v[m], minlength=nt); g, c = (e.side == GAME).to_numpy(), (e.side == COMBINE).to_numpy(); every = np.ones(len(e), bool)
    wg, wc = cnt(g, e.w), cnt(c, e.w); i, gs, ga, tog, ok = nearest; pl = lambda m: e[m].groupby("t").nfl.nunique().reindex(range(nt), fill_value=0).to_numpy(); d = e[c].groupby("t").drill.value_counts().groupby("t").head(1).reset_index() if c.any() else pd.DataFrame(columns=["t", "drill", "count"]); d = d.set_index("t").reindex(range(nt)); size = np.abs(A[:, Q.N_PT:]).mean(1)
    t = pd.DataFrame({"type": np.arange(1, nt + 1), "share_pct": 100 * (wg + wc) / e.w.sum(), "from_games_pct": 100 * _d(wg, wg + wc), "game_segments": cnt(g), "combine_segments": cnt(c), "players": pl(every), "game_players": pl(g), "combine_players": pl(c), "middle_frames": e.groupby("t").frames.median().reindex(range(nt)).to_numpy(), "closest_of_the_121": i + 1, "speed_gap_pct": gs, "acceleration_gap": ga, "gap_together": tog, "within_both_limits": ok, "average_acceleration_size": size, "top_drill": d.drill.to_numpy(), "top_drill_pct_of_combine": 100 * d["count"].to_numpy(float) / np.maximum(cnt(c), 1), "slow_start_first_segments": cnt(e.real.to_numpy()), "segments_of_slow_start_reps": cnt(e.slow.to_numpy()), "game_bursts": cnt(g & bursts), "combine_bursts": cnt(c & bursts), "bursts_from_combine_pct": 100 * _d(cnt(c & bursts, e.w), cnt(bursts, e.w))}); t["mostly_from"] = np.where(t.from_games_pct > 50, "games", "combine"); return t


def _d(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def outside(lab, bad, w, side, nfl, nt):
    """Types where over 5% doesn't fit, by the new rule's three shares: whole, games, combine (sides with 10 or more players)."""
    out = [int((_d(np.bincount(lab, w * bad, nt), np.bincount(lab, w, nt)) > T.SHARE).sum())]
    for k in (GAME, COMBINE):
        m = side == k; p = pd.DataFrame({"t": lab[m], "n": nfl[m]}).groupby("t").n.nunique().reindex(range(nt), fill_value=0).to_numpy(); out.append(int(((_d(np.bincount(lab[m], (w * bad)[m], nt), np.bincount(lab[m], w[m], nt)) > T.SHARE) & (p >= H.BIG)).sum()))
    return out


# ---------------------------------------------------------------- drawings
def draw_types(a):
    head, show, f = a; n = -(-len(show) // 8); lim = max(8.0, 1.08 * max(np.abs(q[2][Q.N_PT:]).max() for q in show)); fig, ax = plt.subplots(2 * n, 8, figsize=(21, 4.7 * n + 1), sharex=True, layout="constrained", height_ratios=(1.15, 1) * n); u = np.linspace(0, 100, Q.N_PT)
    for j in range(8 * n):
        r, c = 2 * (j // 8), j % 8
        if j >= len(show):
            ax[r, c].axis("off"); ax[r + 1, c].axis("off"); continue
        title, ex, avg = show[j]
        for d in (0, 1):
            x, h = ax[r + d, c], slice(Q.N_PT * d, Q.N_PT * (d + 1))
            for col, z in zip((BLUE, ORANGE), ex):
                for e in z:
                    x.plot(u, e[h], color=col, lw=1, alpha=.5)
            x.plot(u, avg[h], color="black", lw=2.4); x.set_ylim(*((0, 103), (-lim, lim))[d])
            if d:
                x.axhline(0, color=INK2, lw=.7)
            if c:
                x.tick_params(labelleft=False)
            else:
                x.set_ylabel(("speed, % of max", "accel., yd/s²")[d])
        ax[r, c].set_title(title, fontsize=8.5)
    fig.suptitle(head, fontsize=12); fig.supxlabel("how far into the segment, % of its time", color=INK2); save(fig, f, 68)


def draw_examples(a):
    """Six plays or reps per page. kind: which types the numbers are."""
    pages, f, *kind = a; kind = kind[0] if kind else "shared type"
    with PdfPages(f) as pdf:
        for head, reps in pages:
            fig, ax = plt.subplots(4, 3, figsize=(17, 11), height_ratios=(1.2, 1) * 2); fig.subplots_adjust(left=.05, right=.985, top=.89, bottom=.05, hspace=.4, wspace=.13); [x.axis("off") for x in ax.ravel()]
            for j, (t, s, v, seg) in enumerate(reps):
                q, k = 2 * (j // 3), j % 3
                for r, y in enumerate((s, v)):
                    x = ax[q + r, k]; x.axis("on")
                    for m, (i0, i1, lab, fit, last, left) in enumerate(seg):
                        x.plot(np.arange(i0, i1 + 1), y[i0:i1 + 1], color=INK2 if last or left else (BLUE, "#0d366b")[m % 2], lw=2, ls=(0, (4, 1.5)) if last else (0, (1, 1)) if left else "-")
                        if i0:
                            x.axvline(i0, color=ORANGE, lw=1.3)
                        if not r:
                            x.annotate(f"{lab}{'*' if last else ''}{'s' if left else ''}{'' if fit else 'x'}", ((i0 + i1) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, 3 + 9 * (m % 2 if len(seg) > 6 else 0)), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", annotation_clip=False)
                ax[q, k].set_ylim(0, s.max() * 1.08); ax[q + 1, k].axhline(0, color=INK2, lw=.7); ax[q, k].set_title(t, loc="left", fontsize=9, pad=26); ax[q, k].set_ylabel("speed, yd/s"); ax[q + 1, k].set_ylabel("accel., yd/s²")
            fig.suptitle(head + "\nOrange = cut. Number = " + kind + ". * and dashed = last segment, or no cuts. s and dotted = slow start, left out of making types. x = over a limit. Frames since the snap or the rep's first frame", fontsize=10.5); pdf.savefig(fig); plt.close(fig)


def draw_worst(a):
    items, head, f = a; n = -(-len(items) // 4); fig, ax = plt.subplots(2 * n, 4, figsize=(19, 34 * n / 6), layout="constrained", height_ratios=(1.2, 1) * n); u = np.linspace(0, 1, Q.N_PT)
    for j, (t, s, v, i0, i1, m) in enumerate(items):
        q, k = 2 * (j // 4), j % 4; fr = np.arange(len(s))
        for x, y, z in ((ax[q, k], 100 * s / s.max(), m[:Q.N_PT]), (ax[q + 1, k], v, m[Q.N_PT:])):
            x.plot(fr, y, color="#a9a8a2", lw=1.3); x.plot(fr[i0:i1 + 1], y[i0:i1 + 1], color=BLUE, lw=2.5); x.plot(i0 + u * (i1 - i0), z, color=ORANGE, lw=2.2, ls=(0, (4, 2)))
        ax[q, k].set_ylim(0, 105); ax[q + 1, k].axhline(0, color=INK2, lw=.7); ax[q, k].set_title(t, loc="left", fontsize=9); ax[q, k].set_ylabel("speed, % of max"); ax[q + 1, k].set_ylabel("accel., yd/s²")
    fig.suptitle(head + "\nBlue = the segment, gray = the rest, orange = the type's average. Frames since the snap or the rep's first frame", fontsize=13); save(fig, f, 60)


# ---------------------------------------------------------------- run
def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "types_shared"); wk = od / "work"; seg = pd.read_parquet(wk / "segments.parquet"); n_ = np.load(wk / "numbers.npz"); Z, noisy = n_["Z"], (n_["half_noise"], n_["full_noise"]); z = np.load(wk / "types.npz"); half = [z[f"half|{r}"] for r in range(REPS)]
    full = {n: z[f"{n}|all|1"] for n in SETS}; hs = {n: [(a := z[f"{n}|{r}|{h}"], a, half[r] if h else np.setdiff1d(seg.nfl[seg.g != "LB"], half[r])) for r in range(REPS) for h in (1, 0)] for n in (*SETS, MORE)}
    side, six, used, nfl, g = seg.side.to_numpy(), (seg.g != "LB").to_numpy(), seg.used.to_numpy(), seg.nfl.to_numpy(), seg.g.to_numpy(str); w = np.zeros(len(seg)); w[used] = H.weights(g[used], side[used]); L = {n: W.two_nearest(Z, a) for n, a in full.items()}; E = {n: Q.gaps(Z, full[n][L[n][0]]) for n in SETS}; ok = {n: Q.fits(*E[n], W.LIMIT) for n in SETS}
    saved = pd.read_parquet(od.parent / "types_fixed/segment_types.parquet"); com = pd.read_parquet(od.parent / "combine/combine_segments.parquet"); gm = side == GAME; assert np.array_equal(L["the 121"][0][gm] + 1, saved.type) and np.array_equal(L["the 121"][0][~gm] + 1, com.type) and np.array_equal(seg.i0[gm], saved.start) and np.array_equal(seg.i0[~gm], com.start), "the 121 don't give the saved types"; say("the 121 give the saved types")
    fh = {n: B.fit_halves(Z, nfl, hs[n]) for n in hs}; pu, p = np.unique(nfl, return_inverse=True); boot = S3.Boot(p, g); base = pd.DataFrame({"player": p, "g": g}); say("fit on players not used")
    def fit(m, col="in", names=SETS, pooled=False):
        """Share that fits (positions equal, or every segment equal), and each set minus the 121."""
        e = base[m]; v = {n: 100 * fh[n][col].to_numpy()[m] for n in names}; f = (lambda x: S6.mean_ci(x, e.player.to_numpy(), boot.W)) if pooled else (lambda x: boot.mean(e.assign(x=x), "x")["all"]); return {n: f(v[n])[0] for n in names}, {n: f(v[n] - v["the 121"]) for n in names if n != "the 121"}
    def row(head, m, **k):
        a, d = fit(m, **k); return {**head, "segments": int(m.sum()), **{f"{n}, %": f1(x) for n, x in a.items()}, **{f"{n} minus the 121 (95%)": S6.ci(x) for n, x in d.items()}}
    kind = {k: (seg.kind == k).to_numpy() for k in KINDS}; mask = lambda s, k: (side == SIDES[s]) & kind[k] & six; TB = {}
    TB["fit"] = pd.DataFrame([row({"": s, "segments that are": k}, mask(s, k)) for s in SIDES for k in KINDS]); TB["fit_pooled"] = pd.DataFrame([row({"combine segments that are": k}, mask("combine", k), pooled=True) for k in KINDS]); more = fit(mask("games", "finished"), names=("the 121", MORE, "shared")), fit(mask("combine", "finished"), names=("the 121", MORE, "shared"))
    TB["more"] = pd.DataFrame([{"finished segments": s, **{f"{n}, %": f1(a[n]) for n in a}, f"shared minus {MORE}": f"{a['shared'] - a[MORE]:+.1f}"} for s, (a, _) in zip(SIDES, more)]); TB["position"] = pd.DataFrame([row({"finished": s, "position": x}, mask(s, "finished") & (g == x), pooled=True) for s in SIDES for x in SIX])
    TB["limit"] = pd.DataFrame([{"finished": s, "types": n, "over the speed limit, %": f1(fit(mask(s, "finished"), "over_speed")[0][n]), "over the acceleration limit, %": f1(fit(mask(s, "finished"), "over_acceleration")[0][n])} for s in SIDES for n in SETS])
    dr = seg.drill.to_numpy(str); nrep = seg[(side == COMBINE) & six].groupby("drill").id.nunique(); dm = lambda d, k="finished": mask("combine", k) & (dr == d); TB["worst"] = pd.DataFrame([row({"drill": d, "segments that are": k}, dm(d, k), pooled=True) for d in WORST for k in KINDS if dm(d, k).sum() >= 30] + [row({"drill": "all other drills", "segments that are": "finished"}, mask("combine", "finished") & ~np.isin(dr, WORST), pooled=True)])
    every = pd.DataFrame([row({"drill": d, "reps": int(nrep[d])}, dm(d), pooled=True) for d in nrep.index if nrep[d] >= S6.MIN_REPS and dm(d).sum()]); every.to_csv(od / "fit_by_drill.csv", index=False)
    # ---- the sets themselves
    lab = {n: L[n][0] for n in SETS}; ut = {}; CL, bursts = {}, burst(E["the 121"][1], seg, Z, full["the 121"][lab["the 121"]])
    for n in SETS:
        A = full[n]; i, _, g1, _ = W.two_nearest(A, full["the 121"]); gs, ga = Q.gaps(A * Q.SCALE, full["the 121"][i] * Q.SCALE); ut[n] = table(seg[used], lab[n][used], w[used], len(A), bursts[used], (i, gs, ga, g1, (gs <= W.PAIR[0]) & (ga <= W.PAIR[1])), A * Q.SCALE)
    U = ut["shared"]; sums = []
    for n in SETS:
        t = ut[n]; m = used if n != "the 121" else used & gm; wn = H.weights(g[m], side[m]); q = {s: np.bincount(lab[n][used & (side == k)], w[used & (side == k)], len(full[n])) for s, k in SIDES.items()}; o = outside(lab[n][used], ~ok[n][used], w[used], side[used], nfl[used], len(full[n])); pl = pd.DataFrame({"t": lab[n][m], "n": nfl[m]}).groupby("t").n.nunique().reindex(range(len(full[n])), fill_value=0); few = (pl < 10).to_numpy()
        sums.append({"": n, "types": len(full[n]), "types made from half the players: average (range)": f"{np.mean([len(a) for a, _, _ in hs[n]]):.0f} ({min(len(a) for a, _, _ in hs[n])} to {max(len(a) for a, _, _ in hs[n])})", "hold 90% in games": holding(q["games"]), "hold 90% in the combine": holding(q["combine"]), "used by games": int((q["games"] > 0).sum()), "used by the combine": int((q["combine"] > 0).sum()), "under 10 players (of those who made them)": int(few.sum()), "segments in those, %": f2(100 * np.bincount(lab[n][m], wn, len(few))[few].sum()), "one segment": int((np.bincount(lab[n][m], minlength=len(few)) == 1).sum()), "over 5% outside: whole": o[0], "of game segments": o[1], "of combine segments": o[2]})
    TB["sets"] = pd.DataFrame(sums).set_index("").T.rename_axis("").reset_index()
    # ---- games: does anything get worse?
    m = mask("games", "finished"); e = base[m]; un = data.game_units(cfg).set_index("unit_id").loc[np.unique(seg.id[gm])]; play = np.searchsorted(un.index.to_numpy(), seg.id.to_numpy()[m]); route, throw = un.route_ran.to_numpy(object), (un.pass_fi - un.snap_fi).to_numpy(float); game = pd.factorize(un.game_id.astype(str) + "_" + un.play_id.astype(str))[0]; gp = np.flatnonzero(gm); nl = {n: [Q.nearest(x[m[gp]], full[n])[0] for x in noisy] for n in SETS}
    q = (g[m] == "WR") & pd.notna(route[play]) & (seg.i1.to_numpy()[m] <= np.nan_to_num(throw[play], nan=-1)); up, rat = np.unique(play[q], return_inverse=True); rt = pd.factorize(route[up])[0]; pn = un.nfl_id.to_numpy()[up]; may = (pn[:, None] != pn) & (game[up][:, None] != game[up]); V, same = {}, {}
    for n in SETS:
        l = lab[n][m]; x, c = T.same_route(l[q], rat, may, rt); rng = np.random.default_rng(0); null = np.mean([100 * np.nanmean(np.subtract(*T.same_route(l[q], rat, may, rng.permutation(rt)))) for _ in range(N_LAB)]); wr = np.full(len(l), np.nan); wr[q] = 100 * (x - c); V[n] = {"k0": 100. * (nl[n][0] == l), "k1": 100. * (nl[n][1] == l), **{f"n{v}": 100. * (L[n][3][m] <= v * L[n][2][m]) for v in NEAR}, "wr": wr}; same[n] = {"null": null, "chance": 100 * np.mean([np.sum(pd.Series(l[g[m] == k]).value_counts(normalize=True) ** 2) for k in SIX])}
    pr = {(s, n): np.mean([[T.together(a[g[mk] == k], b[g[mk] == k]) for k in SIX] for r in range(REPS) for a, b in [[Q.nearest(Z[mk], hs[n][2 * r + h][0])[0] for h in (0, 1)]]], (0, 1)) for s in SIDES for mk in [mask(s, "finished")] for n in SETS}; say("games checks")
    def line(what, key, one="all"):
        a = {n: boot.mean(e.assign(x=V[n][key]), "x")[one] for n in SETS}; return {"": what, **{n: f1(a[n][0]) if key != "wr" else S6.ci(a[n]) for n in SETS}, **{f"{n} minus the 121 (95%)": S6.ci(a[n] - a["the 121"]) for n in SETS[1:]}}
    pl_ = lambda what, d: {"": what, **{n: d[n] for n in SETS}, "shared minus the 121 (95%)": "", "plain rule minus the 121 (95%)": ""}
    TB["games"] = pd.DataFrame([line("same type after 0.5x noise, %", "k0"), line("after 1x noise, %", "k1"), pl_("same type by chance, %", {n: f1(same[n]["chance"]) for n in SETS}), line("second type within 1.1x of the closest, %", "n1.1"), line("within 1.25x, %", "n1.25"), pl_("match between two halves' types, game segments (1 = the same)", {n: f2(pr["games", n][0]) for n in SETS}), pl_("pairs kept together by both halves, % (chance)", {n: f"{pr['games', n][1]:.1f} ({pr['games', n][2]:.1f})" for n in SETS}), pl_("match between two halves' types, combine segments", {n: f2(pr["combine", n][0]) for n in SETS}), line("WR: same type, same route, points above chance", "wr", "WR"), pl_("the same with shuffled routes", {n: f"{same[n]['null']:+.2f}" for n in SETS})])
    # ---- same drill, same type
    r, rt_, sr, _ = G.reps_ready(cfg); r["rep"] = np.arange(len(r)); r2 = r[r.pos_group != "LB"].copy(); pc = np.unique(r.nfl_id.astype(int)); r2["p"] = np.searchsorted(pc, r2.nfl_id.astype(int)); rng = np.random.default_rng(0); cnt = np.vstack([np.ones(len(pc), int), [np.bincount(rng.integers(len(pc), size=len(pc)), minlength=len(pc)) for _ in range(B.BOOT2)]]); one = np.ones((3, len(pc)), int); cg = seg[side == COMBINE]
    def jobs(head, a, l, rr, c_):
        gap = W.type_gaps(a * Q.SCALE)[2]; cc = cg.assign(type=l + 1); cc = cc[cc.rep.isin(rr.rep)]; return [(head, x, rr[rr.pos_group == x][["rep", "drill", "p", "years", "cuts"]], cc[cc.g == x][["rep", "segment", "type", "frames", "kind"]], gap, rr.drill.value_counts().to_dict(), c_) for x in SIX]
    J = [j for n in SETS for j in jobs(n, full[n], lab[n][side == COMBINE], r2, cnt)]; J2 = [j for n in SETS for k, (a, _, made) in enumerate(hs[n]) for j in jobs(f"{n}|{k}", a, Q.nearest(Z[side == COMBINE], a)[0], r2[~r2.nfl_id.astype(int).isin(made)], one)]
    with Pool(9) as pool:
        P2 = pd.DataFrame([x for y in pool.map(B.w_part2, J, chunksize=1) for x in y]); P3 = pd.DataFrame([x for y in pool.map(B.w_part2, J2, chunksize=2) for x in y])
    AV, AH = B.averages(P2), B.averages(P3); AV.to_csv(od / "same_drill_averages.csv", index=False, float_format="%.4f"); chk = pd.read_csv(od.parent / "combine/same_drill_averages.csv"); a, b = (t[(t["pairs from"] == "one from each") & (t.data == d)].reset_index(drop=True) for t, d in ((AV, "the 121"), (chk, "all reps"))); assert np.allclose(a.same, b.same, atol=1e-3) and np.allclose(a.lo, b.lo, atol=1e-3), "the 121 don't give the combine check's numbers"
    AH["set"] = AH.data.str.split("|").str[0]; SD = []
    for k in KINDS:
        for length in ("any length", "similar length"):
            for x in ("same type, %", "gap between types"):
                F = f2 if "gap" in x else f1; sg = "+.2f" if "gap" in x else "+.1f"
                for n in SETS:
                    c = lambda t: (t.kind == k) & (t.length == length) & (t.measure == x) & (t["pairs from"] == "one from each"); v = AV[c(AV) & (AV.data == n)].iloc[0]; h = AH[c(AH) & (AH.set == n)]; SD.append({"segments": k, "length": length, "measure": x, "types": n, "same drill": F(v.same), "other drills": F(v.other), "difference (95%)": f"{v.d:{sg}} ({v.lo:{sg}} to {v.hi:{sg}})", "same is x times other": f2(v.same / v.other), "half-player types: same / other": f"{F(h.same.mean())} / {F(h.other.mean())}", "x times": f2(h.same.mean() / h.other.mean())})
    SD = pd.DataFrame(SD); say("same drill, same type")
    # ---- where the types came from, and bursts
    U["burst_made_by_combine"] = U.bursts_from_combine_pct > 50; bg = np.flatnonzero(bursts & used & gm); bc = np.flatnonzero(bursts & used & ~gm); made = U.burst_made_by_combine.to_numpy(); ls = lab["shared"]; mostly = U.mostly_from == "combine"; far = ~U.within_both_limits; ptt = lambda idx, n: f1(100 * ok[n][idx].mean())
    BT = pd.DataFrame([{"hard bursts from": s, "segments": len(i), "plays or reps": seg.id.iloc[i].nunique(), "players": seg.nfl.iloc[i].nunique(), "of the finished segments that speed up, %": f2(100 * len(i) / (used & (side == SIDES[s]) & (seg.end_speed > seg.start_speed).to_numpy()).sum()), "in types that combine bursts made": int(made[ls[i]].sum()), "of those, in types mostly from the combine": int((made & mostly.to_numpy())[ls[i]].sum()), "fit with the shared types, %": ptt(i, "shared"), "with the plain rule, %": ptt(i, "plain rule"), "middle gap in acceleration, 121 / shared, yd/s²": f"{np.median(E['the 121'][1][i]):.2f} / {np.median(E['shared'][1][i]):.2f}"} for s, i in (("games", bg), ("combine", bc))])
    bl = seg.iloc[bg][["id", "nfl", "g", "segment", "i0", "i1", "his_max", "position_jump"]].rename(columns={"id": "play", "nfl": "player", "g": "position", "i0": "start", "i1": "end"}).assign(segment=lambda t: t.segment + 1, type_of_the_121=lab["the 121"][bg] + 1, acceleration_gap_121=E["the 121"][1][bg], shared_type=ls[bg] + 1, acceleration_gap_shared=E["shared"][1][bg], fits_shared=ok["shared"][bg], type_made_by_combine_bursts=made[ls[bg]]).sort_values("acceleration_gap_121", ascending=False); bl.to_csv(od / "game_bursts.csv", index=False, float_format="%.3f")
    BY = pd.DataFrame([{"shared type": x.type, "from games, %": f1(x.from_games_pct), "game bursts": x.game_bursts, "combine bursts": x.combine_bursts, "burst weight from the combine, %": f1(x.bursts_from_combine_pct), "all its game / combine segments": f"{x.game_segments:,} / {x.combine_segments:,}"} for x in U[U.game_bursts > 0].sort_values("game_bursts", ascending=False).head(15).itertuples()])
    onedrill = mostly & (U.top_drill_pct_of_combine > 50); slow = U.slow_start_first_segments / (U.game_segments + U.combine_segments) > .5; slow2 = U.segments_of_slow_start_reps / (U.game_segments + U.combine_segments) > .5; tot = U.game_segments + U.combine_segments; T8 = lambda q: f"{int(q.sum())} ({U.share_pct[q].sum():.1f}%)"; rng_ = pd.cut(U.from_games_pct, [-1, 0, 10, 25, 50, 75, 90, 99.9999, 101], labels=["none", "up to 10%", "10 to 25%", "25 to 50%", "50 to 75%", "75 to 90%", "90% or more", "all"])
    TB["from"] = pd.DataFrame([{"share of the type's weight from games": str(k), "types": int((rng_ == k).sum()), "their share of all weight, %": f1(U.share_pct[rng_ == k].sum()), "game segments": int(U.game_segments[rng_ == k].sum()), "combine segments": int(U.combine_segments[rng_ == k].sum()), "no close match in the 121": int((far & (rng_ == k)).sum())} for k in rng_.cat.categories])
    TB["counts"] = pd.DataFrame([{"shared types that": a, "number (share of all weight)": T8(q), "of 10 or more players": int((q & (U.players >= 10)).sum())} for a, q in (("come mostly from games", ~mostly), ("come mostly from the combine", mostly), ("have only game segments", U.combine_segments == 0), ("have only combine segments", U.game_segments == 0), ("have no close match in the 121", far), ("of those, mostly from the combine", far & mostly), ("come mostly from first segments of slow-start reps", slow), ("come mostly from slow-start reps, any segment", slow2), ("come mostly from the combine, and mostly from one drill", onedrill), ("combine bursts made", U.burst_made_by_combine))])
    show = lambda t: pd.DataFrame([{"type": x.type, "share, %": f2(x.share_pct), "from games, %": f1(x.from_games_pct), "game / combine segments": f"{x.game_segments:,} / {x.combine_segments:,}", "players": x.players, "closest of the 121": x.closest_of_the_121, "speed gap, %": f1(x.speed_gap_pct), "accel. gap, yd/s²": f2(x.acceleration_gap), "together": f2(x.gap_together), "within both": "yes" if x.within_both_limits else "NO", "most common drill (% of its combine segments)": f"{x.top_drill} ({x.top_drill_pct_of_combine:.0f})" if x.combine_segments else "-"} for x in t.itertuples()])
    # ---- tables to keep
    for n, f in (("shared", ""), ("plain rule", "_plain")):
        a = full[n] * Q.SCALE; gs, ga, tg = W.type_gaps(a); i, j = np.triu_indices(len(a), 1); pd.DataFrame({"type_a": i + 1, "type_b": j + 1, "speed_gap_pct": gs[i, j], "acceleration_gap": ga[i, j], "gap_together": tg[i, j]}).to_csv(od / f"gaps_between_types{f}.csv", index=False, float_format="%.3f"); ut[n].to_csv(od / f"types{f}.csv", index=False, float_format="%.3f")
    np.savez(od / "average_curves.npz", shared=full["shared"] * Q.SCALE, plain_rule=full["plain rule"] * Q.SCALE); S = seg.drop(columns=["rep"]).rename(columns={"id": "play_or_rep", "nfl": "nfl_id", "g": "position", "i0": "start_frame", "i1": "end_frame", "start": "slow_start_rep", "left_out": "left_out_slow_start", "used": "used_to_make_types"}).assign(side=np.where(gm, "game", "combine"), segment=seg.segment + 1, hard_burst=bursts)
    for n, f in (("shared", "shared"), ("plain rule", "plain"), ("the 121", "of_the_121")):
        S = S.assign(**{f"type_{f}": lab[n] + 1, f"speed_gap_pct_{f}": E[n][0] * Q.PAIRS[0][0], f"acceleration_gap_{f}": E[n][1], f"gap_together_{f}": L[n][2], f"fits_{f}": ok[n], f"second_type_{f}": L[n][1] + 1, f"second_gap_together_{f}": L[n][3]})
    S.assign(share_of_half_sets_that_fit=fh["shared"]["in"].to_numpy()).to_parquet(od / "segment_types.parquet", index=False); say("tables")
    # ---- drawings
    perm = np.random.default_rng(0).permutation(np.flatnonzero(used)); lp = ls[perm]; sh = []
    for c, x in enumerate(U.itertuples()):
        k = perm[lp == c]; ex = []
        for s in (GAME, COMBINE):
            v = k[side[k] == s]; v = v[np.sort(np.unique(nfl[v], return_index=True)[1])][:EACH]; ex.append(Z[v] * Q.SCALE)
        sh.append((f"type {x.type}: {x.share_pct:.2f}%, {x.middle_frames:.0f} frames\ngames {x.from_games_pct:.0f}% ({x.game_segments:,})\ncombine {100 - x.from_games_pct:.0f}% ({x.combine_segments:,})", ex, full["shared"][c] * Q.SCALE))
    pg = [(f"Shared types {b + 1} to {min(b + SHOWN, len(U))} of {len(U)}. Black = average. Blue = up to {EACH} random game segments, orange = up to {EACH} random combine segments, from different players.\nTitle: share of all segments and middle length, then the share from games and from the combine with the weights used to make the types (number of segments).", sh[b:b + SHOWN], od / f"types_page_{b // SHOWN + 1}.png") for b in range(0, len(U), SHOWN)]
    shown = pick(un.reset_index(), np.random.default_rng(0)); rng = np.random.default_rng(0); pages = []; sel = {}
    for d in WORST:
        q = r2[r2.drill == d]; sel[d] = q.iloc[rng.permutation(len(q))].drop_duplicates("nfl_id").head(12)
    q = r2[~r2.drill.isin(WORST)]; sel["random reps from other drills"] = q.iloc[rng.permutation(len(q))].drop_duplicates("drill").head(12); play_of = {k: t for k, t in seg[gm & seg.id.isin([i for v in shown.values() for i in v])].groupby("id")}; rep_of = {k: t for k, t in cg.groupby("rep")}; sg = lambda t: [(x.i0, x.i1, ls[x.Index] + 1, ok["shared"][x.Index], x.kind != "finished", x.left_out) for x in t.itertuples()]
    wi = {s: seg[used & (side == k)].assign(gap=L["shared"][2][used & (side == k)], type=ls[used & (side == k)] + 1, sp=E["shared"][0][used & (side == k)] * 10, ac=E["shared"][1][used & (side == k)]).sort_values("gap", ascending=False).drop_duplicates("id").head(24) for s, k in SIDES.items()}
    need = sorted({int(i) for v in shown.values() for i in v} | set(wi["games"].id.astype(int))); tr = data.game_trajectories(un.loc[need].reset_index(), cfg, pre_snap=True); G.assert_dev(tr); gsa = {}
    for t in tr:
        k = t["k"] >= 0; a, b = G.speed_accel(t["x"], t["y"]); gsa[t["id"]] = a[k], b[k]
    for d, t in sel.items():
        for b in range(0, len(t), 6):
            pages.append((f"Combine, {d}", [(f"{name(x.pos_group)}, rep {x.rep_id}, {x.draft_year}{', ' + x.drill[:34] if d.startswith('random') else ''}", *sr[x.rep], sg(rep_of[x.rep])) for x in t.iloc[b:b + 6].itertuples()]))
    pages += [(f"Games, {name(k)}", [(f"play {i}, player {un.nfl_id[i]}", *gsa[i], sg(play_of[i])) for i in v]) for k, v in shown.items()]; item = lambda s: [(f"{x.g}, {'play' if s == 'games' else x.drill[:30] + ', rep'} {x.id}, type {x.type}\nGaps {x.sp:.1f}%, {x.ac:.2f} yd/s²{', JUMP in the tracked position' if x.position_jump else ''}", *(gsa[x.id] if s == "games" else sr[x.rep]), x.i0, x.i1, full["shared"][x.type - 1] * Q.SCALE) for x in wi[s].itertuples()]
    with Pool(7) as pool:
        js = [pool.apply_async(draw_types, (j,)) for j in pg] + [pool.apply_async(draw_examples, ((pages, od / "examples.pdf"),))] + [pool.apply_async(draw_worst, ((item(s), f"The 24 finished {s} segments farthest from their shared type (at most one per {'play' if s == 'games' else 'rep'})", od / f"worst_24_{s}.png"),)) for s in SIDES]; [j.get() for j in js]
    say("drawings"); D = lambda k: md(TB[k]); ws = lambda s: md(wi[s][["g", "drill", "id", "frames", "his_max", "type", "sp", "ac", "position_jump"]].assign(his_max=lambda t: t.his_max.map(f1), sp=lambda t: t.sp.map(f1), ac=lambda t: t.ac.map(f2), position_jump=lambda t: t.position_jump.map({True: "yes", False: ""})).rename(columns={"g": "position", "id": "play or rep", "his_max": "his max", "sp": "speed gap, %", "ac": "accel. gap, yd/s²", "position_jump": "position jump"}).drop(columns=["drill"] if s == "games" else []))
    u_ = seg[used]; O = ["# Speed layer: one shared set of types for games and combine", "", SUMMARY, "", "## How to read this", "", f"Made from {int((u_.side == GAME).sum()):,} finished game segments ({u_.nfl[u_.side == GAME].nunique()} players) and {int((u_.side == COMBINE).sum()):,} finished combine segments ({u_.nfl[u_.side == COMBINE].nunique()} players). {u_.nfl.nunique()} players in all, LB left out. Positions count equally inside each side, and each side counts half.", "",
         "- **the 121** = made from games only, as saved.", "- **shared** = the new rule: split while over 5% of the game segments or over 5% of the combine segments don't fit (a side needs 10 players to count by itself, and the whole group always counts).", "- **plain rule** = the same segments and weights, with 5% of the whole group only.", "", "Fit = within 12.5% and 1.25 yd/s². Development players only. Types have numbers only. No pass mark, no recommendation. Neither set is chosen. Settings: LOG.md, 2026-12-23.", "",
         "## 1. Reps that begin with a sudden slowdown", "", (od / "step1.md").read_text().strip(), "", "## 2. The three sets", "", D("sets"), "", "The game and combine numbers use every finished segment, also for the 121. The last three rows count types where over 5% doesn't fit after every segment went to its closest type.", "",
         "## 3. Fit on players who didn't make the types", "", f"Types are made again from half of the players, {REPS} times, with the same halves for every set and a player's games and combine in the same half. Each segment is scored only with the sets its player didn't help make. Positions equal.", "", D("fit"), "", "The combine with every segment equal, as in the combine check (its numbers were 89.2, 83.4 and 90.2%, with halves of game players only):", "", D("fit_pooled"), "", "**Is it just the number of types?** Games only, but stopped at the number of types the shared set has in the same half (added by Claude):", "", D("more"), "", "**Which limit is broken** (positions equal):", "", D("limit"), "", "**The four worst drills of the combine check** (every segment equal; kinds with 30 or more segments)", "", D("worst"), "", "Every drill: fit_by_drill.csv.", "", "**By position**, finished (every segment equal)", "", D("position"), "",
         "## 4. Does anything get worse for games?", "", "Finished game segments, all players' types, positions equal. The match compares types made from two halves of the players.", "", D("games"), "", "## 5. Same drill, same type", "", "Pairs of reps from two different players at the same position, one rep from 2023-24 and one from 2025, as in the combine check. Its numbers come back exactly for the 121. The shared and plain-rule types were made from these same reps, so the last two columns repeat it with half-player types, only on players who didn't make them (fewer reps, so fewer drills).", "", md(SD), "", "All year mixes and measures: same_drill_averages.csv.", "",
         "## 6. Where did the shared types come from?", "", "Shares use the weights the types were made with. No close match = the closest 121 average is over 12.5% or 1.25 yd/s².", "", D("counts"), "", D("from"), "", "**Shared types with no close match in the 121** (largest first):", "", md(show(U[far])), "", "**Mostly from the combine, and mostly from one drill:**", "", md(show(U[onedrill])) if onedrill.any() else "None.", "", "## 7. Hard bursts", "", "A finished segment that ends faster than it starts, is over 1.25 yd/s² with the 121, and has stronger acceleration than its type's average.", "", md(BT), "", "Shared types with the most game bursts:", "", md(BY), "", f"The {min(40, len(bl))} hardest game bursts (all {len(bl)}: game_bursts.csv):", "", md(bl.head(40).assign(his_max=lambda t: t.his_max.map(f1), acceleration_gap_121=lambda t: t.acceleration_gap_121.map(f2), acceleration_gap_shared=lambda t: t.acceleration_gap_shared.map(f2), **{k: (lambda k: lambda t: t[k].map({True: "yes", False: ""}))(k) for k in ("position_jump", "fits_shared", "type_made_by_combine_bursts")}).rename(columns=lambda k: k.replace("_", " "))), "",
         "## 8. The worst segments", "", "Games ([drawing](worst_24_games.png)):", "", ws("games"), "", "Combine ([drawing](worst_24_combine.png)):", "", ws("combine"), "", "## 9. Every shared type", "", md(show(U)), "", "## Drawings and files", "", "- Every shared type: " + ", ".join(f"[page {i}]({j[2].name})" for i, j in enumerate(pg, 1)), "- [examples.pdf](examples.pdf): 12 reps of each of the four drills, 12 from other drills, and the 42 random plays used before", "- segment_types.parquet: every game and combine segment with its type in all three sets, both gaps, second closest type and marks", "- types.csv, types_plain.csv, average_curves.npz, gaps_between_types.csv, gaps_between_types_plain.csv, game_bursts.csv, fit_by_drill.csv, same_drill_averages.csv, starts.csv", ""]
    (od / "report.md").write_text("\n".join(O)); say("done")


SUMMARY = """**In short:** the shared set has 205 types. On players who didn't make the types, it fits 98.2% of finished combine segments, against 89.7% for the 121, and games fit a little better too (98.7 against 97.7%). The price is more types, and a game segment keeps its type a little less often under noise. Nothing is chosen, and this is not a recommendation.

**Step 1: reps that begin with a sudden slowdown**
- **It is a mix.** 45 of 5,344 reps start that way (0.8%): 11 look real, 31 don't, and 3 can't be told. Most are from 2024 (23) and 2025 (21), and the 40-yard dash (11) and short shuttle (7) have the most.
- **How it was checked:** in known slowdowns cut at the same kind of edge, the vendor's speed drops by at least half of ours 99.8% of the time. In the 31, it drops by under a quarter, mostly not at all.
- **As the user decided,** the first segments of the 31 and the 3 were left out of making types (26 finished ones), typed afterward and marked. The real ones stayed in.

**Step 2: the types**
- **121, 205 and 156 types:** games only, the new rule, and the plain 5% rule on everything together.
- **The count is not exact.** From half of the players, the new rule gives 167 to 216.
- **What the new rule changes:** 49 more types than the plain rule, and slightly better fit (0.4 points in games, 0.6 in the combine). Types where over 5% of the combine segments don't fit go from 12 to 3.
- **More types are needed for the same share:** 106 hold 90% of game segments (63 of the 121), and 90 hold 90% of combine segments (50 of the 121). 23 shared types have under 10 players, with 0.2% of the weight.

**Step 3: fit**
- **The four worst drills:** finished segments go from 70 to 76% with the 121 to 96 to 98%. The short shuttle's last segments go from 17 to 72%, still the lowest there.
- **It is not only the number of types.** Games-only types stopped at the same number fit the combine 92.9%, against 98.2% for the shared set. For games they do the same job (98.8 and 98.7%).

**Step 3: does anything get worse for games?**
- **Yes, a little:** 87.1% keep their type after 0.5x noise (89.5% with the 121) and 75.2% after 1x (79.6%). 48.6% are almost as close to a second type (44.6%).
- **No change:** types from two halves of the players match 0.51, as with the 121. The plain rule gives 0.58.
- **Better:** WR segments of the same type come from the same route 6.3 points more often than chance (5.4 with the 121).

**Step 3: same drill, same type** (one rep from 2023-24, one from 2025, finished segments)
- **An exact match is rarer, but so is a lucky one.** Same type 19.4% against 4.1% by chance (4.7 times), and with the 121 23.5 against 5.8% (4.1 times). At a similar length 27.9 against 9.7% (2.9 times), and 31.1 against 12.8% (2.4 times).
- **The gap between types tells the drills apart about equally well:** the same drill is at 0.58 of the chance gap with the shared set and 0.57 with the 121.
- **It also holds with types the players didn't make** (6.0 times chance, against 4.8 for the 121).
- Reps with no cuts get the same type less often (44.7 against 59.8%).

**Step 3: where the shared types came from**
- **114 come mostly from games and 91 mostly from the combine.** Only 23 have no combine segments and 5 have no game segments. Together those hold 0.8% of the weight.
- **18 have no close match in the 121** (1.6% of the weight). 14 of those come mostly from the combine, and the largest are mostly short shuttle, front start wave drill and three-cone.
- **36 come mostly from the combine and mostly from one drill** (9.1% of the weight). None come mostly from slow-start reps.
- **Hard bursts in games:** 386 segments in 370 plays (1.7% of the ones that speed up, against 12.6% in the combine). None of them fit the 121. 190 land in types that combine bursts made, and 63.7% of all 386 now fit. Some of the hardest are jumps in the tracked position, not real bursts."""

if __name__ == "__main__":
    main()
