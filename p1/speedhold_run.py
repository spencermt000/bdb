"""Speed layer: do the cuts of way 3 hold up? (LOG.md, 2026-12-22). No types, no pass mark, no recommendation.

    .venv/bin/python -m p1.speedhold_run          -> out/reports/speed/hold/
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import cutnoise, data, speedcut as C, speedhold as H
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .speed_explore import BLUE, INK2, ORANGE, POS, name, pick, plt
from .speedcut_run import SIX

LEFT, FULL = "from what is left", "from the full play"
DRAWS, BOOT, CAP = 20, 500, 10
VERS = [(c, m) for c in H.CHANGES for m in ((LEFT,) if c in H.NOISE else (LEFT, FULL))]
PCT = ([0, 20, 40, 70, 101], ["under 20%", "20 to 40%", "40 to 70%", "over 70%"])
YDS = ([0, .5, 1, 2, 4, 99], ["under 0.5 yd/s", "0.5 to 1", "1 to 2", "2 to 4", "over 4"])
TOP = ([0, 2, 4, 6, 8, 99], ["under 2 yd/s", "2 to 4", "4 to 6", "6 to 8", "over 8"])

ROOM = ([0, 3, 6, 10, 20, 999], ["under 3 frames", "3 to 5", "6 to 9", "10 to 19", "20 or more"])


def md(t):
    return t.map(lambda v: f"{v:,}" if isinstance(v, (int, np.integer)) else v).to_markdown(index=False, disable_numparse=True)


def _init(nm):
    global NM
    NM = nm


def w_play(a):
    """One play: a row per original cut and version, and a row per version."""
    uid, k, x, y, s, orig = a; top = s.max(); ch = H.changed(k, x, y, NM, [20261223, uid]); v = s[np.r_[0, orig, len(s) - 1]]; side = np.minimum(np.abs(np.diff(v))[:-1], np.abs(np.diff(v))[1:]); cuts, plays = [], []; grid = C.set_frames(s, H.N)
    for i, (c, m) in enumerate(VERS):
        if ch[c] is None:
            plays.append((uid, i, 0, 0, 0, 0, 0., 0., 0, 0, True)); continue
        f, z = ch[c]; e = f + len(z) - 1; q = orig[(orig > f) & (orig < e)]; new = H.cut3(z, None if m == LEFT else top) + f; g = grid[(grid > f) & (grid < e)]; gn = C.set_frames(z, H.N) + f
        hit = [H.match(q, new, t) for t in H.TOLS]; two = hit[1]; ch3 = H.by_chance(q, len(new), len(z), f, DRAWS, (uid * 31 + i) % 2 ** 31); d = np.where(two >= 0, np.abs(q - new[two]) if len(new) else 0, -1); near = H.nearest(q, new); room = np.minimum(q - f, e - q)
        for j in range(len(q)):
            jj = np.searchsorted(orig, q[j]); cuts.append((uid, i, q[j], *(h[j] >= 0 for h in hit), *ch3[j], d[j], near[j], room[j] if c not in H.NOISE else 999, side[jj], 100 * side[jj] / top, j == (0 if c in H.FIRST else len(q) - 1)))
        plays.append((uid, i, len(q), len(new), int((two >= 0).sum()), len(g), *(float((H.match(g, gn, t) >= 0).sum()) for t in (2, 3)), len(z), z.max() / top - 1 if top > 0 else 0, False))
    return cuts, plays


def by_six(t, col, by="position"):
    return t.groupby(by)[col].mean().reindex(SIX).mean()


def boot(t, col, rng, denom=None):
    """95% range of the average of the six positions' shares, drawing players again within each position."""
    out = np.zeros(BOOT)
    for g in SIX:
        q = t[t.position == g]; a = np.c_[q.groupby("player")[col].sum(), q.groupby("player")[col].size() if denom is None else q.groupby("player")[denom].sum()].astype(float); w = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), BOOT) @ a; out += w[:, 0] / w[:, 1] / 6
    return np.quantile(out, [.025, .975])


# ---------------------------------------------------------------- drawings
def draw(a):
    pages, f = a
    with PdfPages(f) as pdf:
        for page, (g, uid, player, why, s, acc, orig, top, ch) in enumerate(pages, 1):
            fig, ax = plt.subplots(2, 4, figsize=(19, 7.6), sharex=True, sharey=True, layout="constrained"); k = np.arange(len(s))
            for a, c in zip(ax.ravel(), ("original", *H.CHANGES)):
                for q in orig:
                    a.axvline(q, color=INK2, lw=1.1, ls=(0, (4, 3)))
                a.plot(k, s, color="#a9a8a2", lw=1.5)
                if c == "original":
                    a.plot(k, s, color=BLUE, lw=2.2); a.plot(orig, s[orig], "o", ms=9, mfc=INK2, mec="white", mew=1.2, zorder=5); a.set_title(f"original: {len(orig)} cut{'s' * (len(orig) != 1)} at {', '.join(map(str, orig))}" if len(orig) else "original: 0 cuts"); continue
                if ch[c] is None:
                    a.set_title(f"{c}: too little left"); continue
                b, z = ch[c]; e = b + len(z) - 1; new = H.cut3(z) + b; a.plot(np.arange(b, e + 1), z, color=BLUE, lw=2.2); a.plot(new, z[new - b], "o", ms=9, mfc=ORANGE, mec="white", mew=1.2, zorder=5); t = f"{c}: " + (", ".join(map(str, new)) if len(new) else "0 cuts")
                if c not in H.NOISE:
                    alt = H.cut3(z, top) + b; a.plot(alt, z[alt - b], "o", ms=15, mfc="none", mec=ORANGE, mew=1.4, zorder=4)
                    for u, v in ((0, b), (e, len(s) - 1)):
                        if v > u:
                            a.axvspan(u, v, color="#e1e0d9", alpha=.55, lw=0)
                a.set_title(t)
            ax[0, 0].set_ylim(0, max([s.max(), *(ch[c][1].max() for c in H.CHANGES if ch[c])]) * 1.07 + 1e-6); fig.supxlabel("frames since the snap (0.1 s each)", color=INK2); fig.supylabel("speed, yd/s", color=INK2)
            fig.suptitle(f"Page {page}.  {name(g)}, play {uid}, player {player}: {why}.  His max: {top:.1f} yd/s\nDashed line = original cut.  Orange dot = cut after the change (his max from what is left).  Ring = the same with his max from the full play.  Shaded = removed", fontsize=10); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------- run
def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "speed", "hold"); nm = cutnoise.noise_model(cfg); F = pd.read_parquet(cfg["paths"]["out"] / "reports/speed/explore/vectors.parquet"); start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; T = F.iloc[start][["play", "player", "position"]].reset_index(drop=True)
    old = pd.read_parquet(cfg["paths"]["out"] / "reports/speed/cuts/segments.parquet", filters=[("way", "==", C.WAYS[2]), ("level", "==", 2)]); saved = {p: d.start.to_numpy()[1:] for p, d in old.sort_values(["play", "segment"]).groupby("play")}
    u = data.game_units(cfg); u = u[u.unit_id.isin(T.play)]; trs = data.game_trajectories(u, cfg, pre_snap=True); assert_dev(trs); assert len(trs) == len(T) == 17316; s = F.speed.to_numpy(); jobs, row = [], {}
    for t, a, b, p in zip(trs, off[:-1], off[1:], T.play):
        assert t["id"] == p and (t["k"] >= 0).sum() == b - a; q = H.cut3(s[a:b]); assert np.array_equal(q, saved[p]), "not the saved cuts"; row[p] = len(jobs); jobs.append((p, t["k"], t["x"], t["y"], s[a:b], q))
    with Pool(min(10, os.cpu_count() - 2), initializer=_init, initargs=(nm,)) as pool:
        r = pool.map(w_play, jobs, chunksize=100)
    T["top"] = np.maximum.reduceat(s, start); T["late"] = [j[4].argmax() >= len(j[4]) - 2 for j in jobs]; T["n"] = [len(j[5]) for j in jobs]; ver = lambda t: t.assign(change=pd.Categorical([VERS[i][0] for i in t.v], H.CHANGES), his_max=[VERS[i][1] for i in t.v]).merge(T, on="play")
    K = ver(pd.DataFrame([c for a, _ in r for c in a], columns=["play", "v", "cut", "in1", "in2", "in3", "r1", "r2", "r3", "move", "near", "room", "side", "pct", "outer"])); P = ver(pd.DataFrame([c for _, b in r for c in b], columns=["play", "v", "scored", "cuts", "matched", "grid", "g2", "g3", "frames", "max_change", "gone"]))
    P["new"] = P.cuts - P.matched; K.drop(columns=["top", "late", "n", "v"]).to_parquet(od / "cuts_after_changes.parquet", index=False); rng = np.random.default_rng(0); K6, P6 = K[K.position != "LB"], P[(P.position != "LB") & ~P.gone]
    # ---- tables
    A, M, W, Z = [], [], [], []; rn = lambda c, m: {"change": c, "his max": "-" if c in H.NOISE else m}; pc = lambda v: f"{100 * v:.1f}"
    for i, (c, m) in enumerate(VERS):
        t, p = K6[K6.v == i], P6[P6.v == i]; lo, hi = boot(t, "in2", rng); far = t[t.room >= C.MIN_LEN]; g = p.groupby("position")[["g2", "grid"]].sum()
        A.append(rn(c, m) | {"cuts scored": len(t), "within 2 frames, % (95%)": f"{pc(by_six(t, 'in2'))} ({pc(lo)} to {pc(hi)})", "random": pc(by_six(t, "r2")), "within 1": pc(by_six(t, "in1")), "random ": pc(by_six(t, "r1")), "within 3": pc(by_six(t, "in3")), "random  ": pc(by_six(t, "r3")), "set frames, within 2": pc((g.g2 / g.grid).reindex(SIX).mean())})
        b = t[t.in2]; w = 1 / t.groupby("position").position.transform("size"); near = np.quantile(t.near, [.5, .9, .95], weights=w, method="inverted_cdf"); f = lambda v: "no cut left" if np.isinf(v) else f"{v:.0f}"
        M.append(rn(c, m) | {**{f"moved {d}, %": pc(np.mean([(b.move[b.position == g] == d).mean() for g in SIX])) for d in (0, 1, 2)}, "average move": f"{by_six(b, 'move'):.2f}", "every cut, distance to the nearest new cut: middle": f(near[0]), "90% under": f(near[1]), "95% under": f(near[2])})
        q = p.groupby("position")[["new", "cuts", "scored", "play"]].agg({"new": "sum", "cuts": "sum", "scored": "sum", "play": "size"}).reindex(SIX); rnd = 1 - (t.groupby("position").r2.sum() / q.cuts)
        W.append(rn(c, m) | {"cuts per play before": f"{(q.scored / q.play).mean():.2f}", "after": f"{(q.cuts / q.play).mean():.2f}", "new cuts per play": f"{(q.new / q.play).mean():.2f}", "new, % of the cuts after": pc((q.new / q.cuts).mean()), "random": pc(rnd.mean())})
        if c not in H.NOISE:
            lost = t[~t.in2]; Z.append(rn(c, m) | {"cuts under 3 frames from a new end, %": pc(np.mean([(t.room[t.position == g] < 3).mean() for g in SIX])), "within 2 frames without them, %": pc(by_six(far, "in2")), "of the lost cuts, the one next to the new start or end, %": pc(by_six(lost, "outer")), "plays where his max changes by over 1%": pc(p.assign(q=p.max_change.abs() > .01).pipe(by_six, "q"))})
    def split(col, keys, t, changes=H.CHANGES):
        w = 1 / t.groupby(["v", "position"]).play.transform("size"); t = t.assign(w=w, a=w * t.in2, b=w * t.r2); g = t.groupby([col, "change"], observed=False)[["w", "a", "b"]].sum(); n = t[t.change == "noise 1x"].groupby(col, observed=False).size(); R = []; count = lambda k: {"cuts": int(n.get(k, 0))} if len(n) and n.sum() else {}
        for k in keys:
            R.append({"": name(k)} | count(k) | {c: f"{100 * g.a[k, c] / g.w[k, c]:.0f} ({100 * g.b[k, c] / g.w[k, c]:.0f})" if g.w[k, c] > 0 else "-" for c in changes})
        return md(pd.DataFrame(R))
    L6 = K6[K6.his_max == LEFT]; cutup = lambda v, g: pd.cut(v, g[0], right=False, labels=g[1]); L6 = L6.assign(bp=cutup(L6.pct, PCT), by=cutup(L6.side, YDS), bt=cutup(L6.top, TOP), br=cutup(L6.room, ROOM)); LL = K[K.his_max == LEFT]
    slow, late = LL.top < 2, LL.late; spec = LL[LL.position != "LB"]; spec = pd.concat([spec[q[spec.index]].assign(kind=n) for n, q in (("his max under 2 yd/s", slow), ("his max in the last 2 frames", late), ("all other plays", ~slow & ~late))]); np6 = T[T.position != "LB"]; cnt = ((np6.top < 2).sum(), np6.late.sum())
    # ---- plays to draw
    dist = L6.assign(d=np.minimum(L6.near, CAP)).groupby("play").d.mean(); shown = pick(u, np.random.default_rng(1), 3); used = {jobs[row[i]][0]: g for g, v in shown.items() for i in v}; who = set(T.player[T.play.isin(list(used))]); t = T[(T.n >= 2) & (T.position != "LB") & ~T.player.isin(who)].assign(d=lambda q: q.play.map(dist)).sort_values(["d", "play"], ascending=[False, True]).drop_duplicates("player").head(12)
    order = [(g, i, "random play") for g in POS for i in shown[g]] + [(q.position, q.play, f"one of the 12 where cuts move the most ({q.d:.1f} frames on average)") for q in t.itertuples()]; acc = F.acceleration.to_numpy(); pages, X = [], []
    for n, (g, i, why) in enumerate(order, 1):
        j = row[i]; _, k, x, y, z, q = jobs[j]; pages.append((g, i, T.player[j], why, z, acc[off[j]:off[j + 1]], q, z.max(), H.changed(k, x, y, nm, [20261223, i]))); X.append({"page": n, "position": g, "play": str(i), "player": str(T.player[j]), "why": why, "original cuts": len(q)})
    assert T.player[T.play.isin([o[1] for o in order])].is_unique; draw((pages, od / "plays.pdf"))
    gone = P[P.gone & (P.his_max == LEFT)].groupby("change", observed=False).size(); short = ", ".join(f"{c}: {n}" for c, n in gone.items() if n) or "none"; lb = K[(K.position == "LB") & (K.his_max == LEFT)]
    say = "In each cell: % that come back within 2 frames, and in brackets the same for random cuts. His max comes from what is left."
    O = ["# Speed layer: do the cuts of way 3 hold up?", "", f"Way 3 (acceleration crosses 0), 2-cut level, Y = {100 * H.Y:.2f}% of his max. {len(T):,} game plays, {T.player.nunique()} development players. No pass mark, no recommendation. Settings: LOG.md, 2026-12-22. **LB has only 2 players,** so it is left out of the totals and shown apart.", "", SUMMARY, "",
         "## 1. Do the same cuts come back?", "", "An original cut comes back if the changed play has a cut within 2 frames of it. Each cut is matched once. Only cuts in the part that is left are scored. Random = the same number of cuts, placed at random on the same play.", "", md(pd.DataFrame(A)), "",
         "**Set frames ignores speed,** so noise can't move its cuts, and it isn't a fair winner there. When the start is removed, its count starts again from the new first frame, so every cut shifts.", "", f"Plays with under 2 frames left after a change, not scored: {short}.", "",
         "## 2. How far do they move?", "", "The first four columns are only for the cuts that come back within 2 frames. The last three are for every scored cut. All in frames (0.1 s).", "", md(pd.DataFrame(M)), "", "## 3. New cuts", "", "New = a cut on the changed play that matches no original cut within 2 frames. A cut that moves farther than that counts as lost and as new.", "", md(pd.DataFrame(W)), "",
         "## 4. What happens near a new start or end", "", "A cut under 3 frames from a new start or end can't be made again, because segments are at least 3 frames long.", "", md(pd.DataFrame(Z)), "", "**By how far the cut is from the new start or end** (whichever is closer). " + say, "", split("br", ROOM[1], L6[~L6.change.isin(list(H.NOISE))], (*H.FIRST, *H.LAST)), "",
         "## 5. By position", "", say, "", split("position", SIX, L6), "", "LB, only 2 players:", "", split("position", ["LB"], lb), "", "## 6. By his max on the play", "", say, "", split("bt", TOP[1], L6), "",
         "## 7. By how much speed changes on either side of the cut", "", "The smaller of the two sides, on the original play. " + say, "", "**In % of his max**", "", split("bp", PCT[1], L6), "", "**In yd/s**", "", split("by", YDS[1], L6), "",
         "## 8. Plays where his max is less certain", "", f"{cnt[0]:,} plays with his max under 2 yd/s and {cnt[1]:,} with his max in the last 2 frames (LB left out). They are also in the totals above. " + say, "", split("kind", ["his max under 2 yd/s", "his max in the last 2 frames", "all other plays"], spec), "",
         "## Drawings", "", "[All plays](plays.pdf), one per page. The 12 where cuts move the most are picked to be the worst, so don't read them as typical.", "", md(pd.DataFrame(X)), "", "## Good to know", "", "- **Noise:** 1x is the project's noise model on x and y. It is added to tracking that already has some noise. For fast running, 1x is probably too much: an earlier sprint check put the limit near 0.5x at 7 to 9 yd/s and 0.3x above that. One draw per play.",
         "- **Start removed:** the removed frames still help smooth the first frames that are left, as pre-snap frames do, so speed itself doesn't change. **End removed:** speed is recomputed without the later frames.", "- **The 95% ranges** cover which players are in the data, not repeated noise draws.", "", "## Files", "", "- cuts_after_changes.parquet: every original cut under every change, with whether it came back and how far it moved.", ""]
    (od / "report.md").write_text("\n".join(O))


SUMMARY = """## What we learned

- **Most cuts come back.** Within 2 frames it is 95% with 0.5x noise and 90% with 1x. It is 97% and 90% with the first 5 and 10 frames removed, and 89%, 86% and 83% with the last 5, the last 10 and the last third removed. Random cuts come back 23 to 26% of the time.
- **Noise moves cuts a little.** Of the cuts that come back, 62% stay on the same frame at 0.5x and 47% at 1x. Most of the others move 1 frame, and the rest move 2 (13% at 1x).
- **Removing frames doesn't move cuts. It loses them.** Every cut that comes back is on the same frame as before. The lost ones are almost all next to the new start or end. A cut 10 or more frames away comes back at least 97% of the time. A cut 3 to 5 frames away comes back 44 to 85% of the time. One under 3 frames away can't come back, because of the 3-frame minimum.
- **His max changing hardly matters.** Using the max from what is left or from the full play gives the same result within 0.1 points, except for the last third (83.4 and 82.8%).
- **Small changes in speed are the weak spot.** With 1x noise, a cut with under 0.5 yd/s of change on its smaller side comes back 73% of the time, and one with 2 to 4 yd/s comes back 94%.
- **Cuts near the 9.35% line come and go two at a time.** When a small rise or fall drops just under the line, both of its cuts disappear (pages 21 and 22). When a small one goes just over it, two new cuts appear (page 17).
- **1x noise adds cuts.** Cuts per play go from 2.00 to 2.15, and 16% of the cuts after the change are new. Removing frames adds almost none.
- **Positions differ most when frames are removed.** With the last third removed, WR keeps 73% and DL 92%. With the first 10 frames removed, EDGE and DL keep 82% and WR 96%.
- **Less certain plays:** with his max under 2 yd/s, 84% come back at 1x noise, but random cuts do better there too (43%). With his max in the last 2 frames, cuts hold up about as well as elsewhere, except with the first 10 frames removed (83%, against 90%).

The start test is the easier one: speed doesn't change there, so it only checks the cutting rule."""

if __name__ == "__main__":
    main()
