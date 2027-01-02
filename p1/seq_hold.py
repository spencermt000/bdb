"""Trial sequences, M1: hold (CLAUDE_sequences.md section 5, LOG.md 2027-01-01). A sequence = the same item in windows that follow each other. Run seq_setup first.

    .venv/bin/python -m p1.seq_hold sample FOLDER    a tenth of the players, written to FOLDER/1_hold
    .venv/bin/python -m p1.seq_hold                  -> out/reports/seq/1_hold/
    .venv/bin/python -m p1.seq_hold pictures         -> the 12 plays and the chart"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time

import numba
import numpy as np
import pandas as pd

from . import check1_setup as S1, fixed4 as F, seq_setup as Q, together4 as T4, types3_make as K, types3_runs as X, types3_what as WH, v3final as V
from .feat3_setup import COL

MORE = 24                                                   # frames more in "still in it"


def half_views(name, R, S, n, A):
    """Sliding runs of 1 or 2 frames with a stronger type the same way close by, and runs on their own (4 frames or more, none close by): the rule of analysis 4."""
    l = name.split()[0]; v = A[COL[WH.SIZE[l]]].to_numpy(float); way = A[V.SIDE].map({"left": -1, "none": 0, "right": 1}).to_numpy(np.int64) if l == "angle" else np.sign(v).astype(np.int64); w = (S.weight() / n)[np.repeat(np.arange(len(n)), n)]
    size = np.r_[0, [F.quantile(np.abs(v[R.t == j]), w[R.t == j], np.array([.5]))[0] for j in range(1, R.t.max() + 1)]]; G = WH.stronger(size, WH.MORE[l]); a, ln, ty, p = X.runs(R.t, R.off); near = WH.near_runs(a, ln, ty, p, R.t, way, R.off, G); return (ln <= 2) & near, (ln >= 4) & ~near, size, G


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:4.0f} s  {z}", flush=True); numba.set_num_threads(10); od, sample = Q.where("1_hold"); W, U = Q.load(sample); m = len(U); games = (U.data == "games").to_numpy(); S = X.Sums(U.player.to_numpy(), U.position.to_numpy(str), games); pw = S.weight(); one, fr = np.ones(m), U.frames.to_numpy(); say(f"{m:,} plays, {U.player.nunique()} players")
    RD, RN = Q.readings(W, m), Q.readings(W, m, noisy=True); Q.seed(K.PICK_SEED); rng = np.random.default_rng(K.PICK_SEED); pr, npr = X.partners(U.rename(columns={"play": "id"}), np.random.default_rng(K.PICK_SEED)); O, LE, HM, TY, SI = [], [], [], [], []; say(f"other plays: middle {np.median(npr):.0f}, {(npr < Q.FEW).sum()} plays with under {Q.FEW}")
    for r, R in RD.items():
        n = np.diff(R.off); a, ln, ty, p = X.runs(R.t, R.off); own = ln * R.step; per = lambda v: np.bincount(p, v, m); nr = per(None); head = {"reading": r}
        def add(what, num, den, scale=100., **more):
            for s, z in S.draws(num, den).items(): O.append({**head, "what": what, **more, "side": s, **X.ends(scale * z[:, 0])})
        # how many, how long
        add("sequences per play", nr, one, 1.); add("windows per play", n, one, 1.); add("frames per play", fr, one, 1.); add("frames in a sequence, %", n * R.step, fr); add("holds the play cuts off at its end, %", one, nr); add("items that stay the same into the next window, %", n - nr, n - 1)
        sh = [X.runs(Q.shuffled(R.t, R.off, rng), R.off) for _ in range(Q.DRAWS_LUCK)]; add("sequences per play, shuffled", sum(np.bincount(z[3], minlength=m) for z in sh) / len(sh), one, 1.)
        for g, (lo, hi) in Q.GROUPS.items():
            f = lambda v: (v * R.step >= lo) & (v * R.step <= hi); add("time in this length, %", per(ln * f(ln)), n, group=g); add("sequences of this length, %", per(f(ln) * 1.), nr, group=g); add("time in this length, shuffled, %", sum(np.bincount(z[3], z[1] * f(z[1]), m) for z in sh) / len(sh), n, group=g)
        for s, q in (("both", one > 0), ("games", games), ("combine", ~games)): k = q[p]; z = F.quantile(own[k].astype(float), pw[p][k], np.array([.1, .5, .9])); LE.append({**head, "side": s, "10%": z[0], "middle": z[1], "90%": z[2], "touched, middle": z[1] + Q.M - R.step + 1 if R.step == 1 else z[1] + 1, "average": np.average(own[k], weights=pw[p][k]), "longest": own[k].max()})
        # how many different ones, and who has them
        both = np.unique(ty * 1000 + ln, return_inverse=True)[1]
        for kind, code in (("type", ty), ("type and length", both)):
            for s, q in (("both", one > 0), ("games", games), ("combine", ~games)):
                k = q[p]; u, c = np.unique(code[k], return_inverse=True); tm = np.bincount(c, (pw / n)[p][k] * ln[k]); who = pd.DataFrame({"c": c, "p": U.player.to_numpy()[p[k]]}).drop_duplicates().c.value_counts().reindex(range(len(u))).to_numpy(); HM.append({**head, "counted by": kind, "side": s, "different": len(u), "hold 90% of the time": T4.holding(tm, .9), "under 10 players": int((who < Q.MANY).sum()), "with 10 or more players, %": 100 * (who >= Q.MANY).mean(), "time in those, %": 100 * tm[who >= Q.MANY].sum() / tm.sum(), "players, middle": np.median(who)})
        for j in np.unique(ty):
            e = ty == j; k = ln[e] * R.step; z = F.quantile(k.astype(float), pw[p][e], np.array([.1, .5, .9])); TY.append({**head, "item": j, **(dict(zip(("speed type", "angle type"), map(int, Q.unpair(j)))) if r == "pairs fixed" else {}), "sequences": int(e.sum()), "players": U.player.to_numpy()[p[e]].size and len(np.unique(U.player.to_numpy()[p[e]])), "time, %": 100 * ((pw / n)[p][e] * ln[e]).sum() / ((pw / n)[p] * ln).sum(), "10%": z[0], "middle": z[1], "90%": z[2]})
        # luck
        go = Q.chance_to_go_on(R, pw, games); more = MORE // R.step; C = Q.still_in_it(R.t, R.off, pr, npr, go, more, Q.FEW)
        for l in range(more + 1):
            f = l * R.step; cnt = C[0][:, l]; f_ = {"frames more": f}; add("still in it, %", C[1][:, l], cnt, **f_); add("still in it, other players, %", C[2][:, l], cnt, **f_); add("still in it, pairs only, %", C[3][:, l], cnt, **f_); add("still in it, shuffled, %", cnt * Q.same_by_shuffle(R.t, R.off, l), cnt, **f_)
        c, same, luck = Q.far_apart(R); add("12 frames apart the same, %", same, c); add("12 frames apart the same, shuffled, %", luck, c)
        for s, z in S.draws(same, c).items(): O.append({**head, "what": "12 frames apart, minus shuffled", "side": s, **X.ends(100 * (z - S.draws(luck, c)[s])[:, 0])})
        # holds up
        new = np.zeros(len(R.t), bool); new[a] = True; b, bo = Q.borders(new, R); fo = np.r_[0, np.cumsum(fr)]; f0 = fo[p] + (a - R.off[p]) * R.step + R.start; f1 = f0 + own
        for nm, B in [("noise", RN[r])] + [(f"start {s} later", Q.readings(W, m, shift=s, which=(r,))[r]) for s in ((1, 2, 3) if R.step > 1 else ())]:
            a2, *_ = X.runs(B.t, B.off); new = np.zeros(len(B.t), bool); new[a2] = True; z = Q.back(b, bo, *Q.borders(new, B), np.diff(B.off), B.step, B.start, Q.DRAWS_LUCK); add(f"{nm}: borders that come back, %", z[:, 1], z[:, 0]); add(f"{nm}: by luck, %", z[:, 2], z[:, 0]); add(f"{nm}: borders per play", z[:, 3], one, 1.); d1, d2 = S.draws(z[:, 1], z[:, 0]), S.draws(z[:, 2], z[:, 0])
            for s in Q.SIDES: O.append({**head, "what": f"{nm}: gain over luck, %", "side": s, **X.ends(S1.gain(100 * d1[s][:, 0], 100 * d2[s][:, 0]))})
            k, ok = Q.kept(f0, f1, ty, Q.per_frame(B.t, B, fr)[0]); add(f"{nm}: keep their number, %", per(k * 1.), per(ok * 1.))
        # sliding only
        if R.step == 1:
            for nm, z in zip(("flicker", "passing through"), X.short(ln, ty, p)): add(f"{nm}, % of sequences", per(z * 1.), nr)
            Dt = X.apart(V.types(r)["averages"]); st = np.r_[np.searchsorted(p, np.arange(m)), len(p)]; add("sequences left if 1 and 2 frames joined", X.left_over(ln, ty, st, Dt, 2), one, 1.)
            A = pd.read_parquet(V.folder(r.replace(" ", "_")) / "windows.parquet"); A = W[["data", "play", "first_frame"]].merge(A[["data", "play", "first_frame", COL[WH.SIZE[r.split()[0]]], V.SIDE]], on=["data", "play", "first_frame"], how="left", validate="1:1"); hv, alone, size, G = half_views(r, R, S, n, A); add("half-views, % of sequences", per(hv * 1.), nr); add("half-views, % of time", per(ln * hv), n); add("on their own, % of sequences", per(alone * 1.), nr)
            for j in range(1, len(size)): e = ty == j; d = lambda v: S.draws(per((e & v) * 1.), per(e * 1.))["both"][0, 0] * 100; SI.append({**head, "type": j, "size, middle": size[j], "types that are stronger": " ".join(map(str, np.flatnonzero(G[j]))), "half-view, % of its sequences": d(hv), "on its own, % of its sequences": d(alone)})
        say(r)
    for f, v in (("numbers", O), ("lengths", LE), ("how_many", HM), ("items", TY), ("half_views", SI)): pd.DataFrame(v).to_csv(od / f"{f}.csv", index=False)
    say("saved")


# ================================================================ pictures
def chart(od):
    from .speed_explore import BLUE, INK, INK2, ORANGE, plt
    N = pd.read_csv(od / "numbers.csv"); N = N[N.side == "both"]; lines = (("still in it, %", "his own play", BLUE, "-", 2.4), ("still in it, other players, %", "other players", "#1baf7a", "-", 2), ("still in it, pairs only, %", "pairs only", ORANGE, "--", 2), ("still in it, shuffled, %", "shuffled", "#8a8982", ":", 2)); fig, ax = plt.subplots(1, 5, figsize=(18, 4.6), sharey=True)
    for a, r in zip(ax, Q.READINGS):
        for w, nm, c, s, lw in lines: q = N[(N.reading == r) & (N.what == w)]; a.plot(q["frames more"], q.value, color=c, ls=s, lw=lw, label=nm, marker="o" if r.endswith("fixed") else None, ms=5)
        a.set_title(r.capitalize() if r != "pairs fixed" else "Speed + angle pairs, fixed", loc="left", fontsize=11, color=INK); a.set_ylim(0, 102); a.set_xlim(0, 20.5); a.set_xticks(range(0, 21, 4)); a.grid(alpha=.3); a.spines[["top", "right"]].set_visible(False); a.set_xlabel("frames more", color=INK2)
    ax[0].set_ylabel("still in the same item, without a break, %", color=INK2); ax[0].legend(frameon=False, fontsize=9); fig.suptitle("How long does a hold go on, and how long by luck?", x=.01, ha="left", fontsize=14, color=INK); fig.tight_layout(); fig.savefig(od / "still_in_it.png", dpi=110); plt.close(fig)


def pictures():
    from .speed_explore import BLUE, INK, INK2, ORANGE, RAMP, plt
    od, _ = Q.where("1_hold"); chart(od); W, U = Q.load(); RD = Q.readings(W, len(U)); pick = pd.read_csv(Q.where("setup")[0] / "plays_for_pictures.csv")["at"].tolist(); Y = S1.load("noisy"); val = {"speed": (COL["1"], 9.), "angle": (COL["20"], 60.)}; mid = {s: pd.read_csv(V.folder(s.replace(" ", "_")) / "types.csv").set_index("type")[f"{val[s.split()[0]][0]}, 50%"] for s in V.SETS}; grey = "#dcdbd5"
    def block(a, x, y, w, h, s, t, edge=True): v = 0 if t == 0 else min(mid[s][t] / val[s.split()[0]][1], 1); a.add_patch(plt.Rectangle((x, y), w, h, fc=grey if t == 0 else RAMP(.08 + .84 * v), ec="#fcfcfb" if edge else "none", lw=1.6 if edge else 0)); return v if t else 0
    for page in range(3):
        fig = plt.figure(figsize=(17, 17)); G = fig.add_gridspec(4, 2, width_ratios=(1, 3.1), hspace=.36, wspace=.13, left=.04, right=.985, top=.915, bottom=.045); fig.suptitle(f"Trial sequences, M1 (hold): 4 of 12 plays picked at random ({page + 1} of 3)", x=.04, ha="left", fontsize=15, color=INK); fig.text(.04, .938, "Each strip is one reading, each block one trial sequence (the same item in windows that follow each other). Numbers = type, shown in blocks that are wide enough; numbers only mean something inside their own strip.\nDarker = the type has more speed (0 to 9 yd/s) or more turn (0 to 60°). In the pairs, the top half is the speed type and the bottom half the angle type. Light grey = standing still. Blank at the end = left over.", fontsize=10, color=INK2)
        for row, i in enumerate(pick[4 * page:4 * page + 4]):
            u = U.loc[i]; y = Y[(Y.data == u.data) & (Y.id == u.play)]; f = F.frames(y.k.to_numpy(), y.x.to_numpy(), y.y.to_numpy()); a = fig.add_subplot(G[row, 0]); x0, y0 = f[:, 0] - f[0, 0], f[:, 1] - f[0, 1]; a.plot(x0, y0, color="#b5b4ae", lw=1.6); a.plot(x0[::10], y0[::10], "o", color=BLUE, ms=5, label="every second"); a.plot(0, 0, "o", mfc="white", mec=ORANGE, mew=2, ms=9, label="start"); a.set_aspect("equal", "datalim"); a.margins(.1); a.grid(alpha=.25); a.tick_params(labelsize=8); a.set_xlabel("yd", fontsize=8); a.set_title(f"{u.position}, {'play' if u.data == 'games' else 'rep'} {u.play}, {'games' if u.data == 'games' else 'combine'}", loc="left", fontsize=10.5)
            if row == 0: a.legend(fontsize=8, frameon=False)
            a = fig.add_subplot(G[row, 1])
            for h, r in enumerate(Q.READINGS):
                R = RD[r]; t = R.t[R.off[i]:R.off[i + 1]]; b, ln, ty, _ = X.runs(t, np.array([0, len(t)])); yy = h * 1.12
                for b0, n0, z in zip(b * R.step, ln * R.step, ty):
                    if r == "pairs fixed":
                        s_, a_ = map(int, Q.unpair(z)); v1, v2 = block(a, b0, yy, n0, .46, "speed fixed", s_, False), block(a, b0, yy + .46, n0, .46, "angle fixed", a_, False); a.add_patch(plt.Rectangle((b0, yy), n0, .92, fc="none", ec="#fcfcfb", lw=1.6))
                        if n0 >= u.frames / 40: [a.text(b0 + n0 / 2, yy + d, w, ha="center", va="center", fontsize=7, color="white" if v > .5 else INK) for d, w, v in ((.24, s_, v1), (.7, a_, v2))]
                    else:
                        v = block(a, b0, yy, n0, .92, r, z)
                        if n0 >= max(u.frames / 40, 2): a.text(b0 + n0 / 2, yy + .47, z, ha="center", va="center", fontsize=7.5, color="white" if v > .5 else INK)
            a.set_xlim(0, u.frames); a.set_ylim(5 * 1.12, -.1); a.set_yticks([h * 1.12 + .46 for h in range(5)], [*Q.READINGS[:4], "pairs, fixed"], fontsize=9); a.tick_params(labelsize=8, length=0); a.set_xlabel("frame (10 per second)", fontsize=8)
            for z in a.spines.values(): z.set_visible(False)
        fig.savefig(od / f"plays_{page + 1}.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    pictures() if "pictures" in sys.argv else main()
