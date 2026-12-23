"""Speed layer: the types pilot with a middle limit pair, 12.5% and 1.25 yd/s^2 (LOG.md, 2026-12-22). Same plays, seeds and checks as p1/speedtypes_run.py, whose results are only read.

    .venv/bin/python -m p1.speedtypes_mid          -> out/reports/speed/types_mid/
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # first: it sets the thread limits

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import cutnoise, data, pathcut_step3 as S3, pathcut_types as T, speedcut as C, speedtypes as Q, typesplit as TS
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import group_weights, wquantile
from .pathcut_step4 import HALVINGS, N_LAB, NEAR, REPS, SHOWN, sizes
from .speed_explore import BLUE, INK2, ORANGE, name, pick, plt
from .speedhold_run import PCT, YDS, md

SIX, SIZES, MAIN, FIRST = R.SIX, R.SIZES, R.MAIN, R.FIRST
PAIRS = (Q.PAIRS[0], (12.5, 1.25), Q.PAIRS[1])
LIMITS = tuple(a / Q.PAIRS[0][0] for a, _ in PAIRS)
PNAME = [f"{a:g}% and {b:g} yd/s²" for a, b in PAIRS]
MID, WIDE, TOP, ACROSS = 1, 2, 10, 9


def init(G):
    """Workers of the first pilot, with three limits instead of two."""
    Q.LIMITS = LIMITS; R._init(G)


def flow(a, b, w):
    """Where the segments of each type in a go in b -> one row per pair of types: share of a's type, share of b's type, segments. Largest share first."""
    d = pd.DataFrame({"a": a, "b": b, "w": w}); t = d.groupby(["a", "b"]).w.agg(["sum", "size"]).reset_index()
    t["share"] = 100 * t["sum"] / t.groupby("a")["sum"].transform("sum"); t["share_of_b"] = 100 * t["sum"] / t.b.map(d.groupby("b").w.sum()); t["n"] = t["size"]
    return t.sort_values(["a", "share", "b"], ascending=[True, False, True])[["a", "b", "share", "share_of_b", "n"]].reset_index(drop=True)


def draw_flow(a):
    """One page per 15% type: the type, then the middle types its segments go to."""
    pages, f = a; u = np.linspace(0, 100, Q.N_PT)
    with PdfPages(f) as pdf:
        for k, share, n, avg, ex, kids, rest in pages:
            fig, ax = plt.subplots(4, 5, figsize=(17, 11.5), sharex=True, sharey="row", layout="constrained", height_ratios=(1.15, 1, 1.15, 1))
            for j, (title, c, z) in enumerate([(f"{PNAME[WIDE]}: type {k + 1}\n{share:.1f}% of all segments", avg, ex)] + [(f"middle type {b + 1}\ngets {f'{s:.0f}' if s >= 1 else 'under 1'}% ({m} segments)", c, z) for b, s, m, c, z in kids]):
                r, col = 2 * (j // 5), j % 5
                for d in (0, 1):
                    x, h = ax[r + d, col], slice(Q.N_PT * d, Q.N_PT * (d + 1))
                    for e in z:
                        x.plot(u, e[h], color=BLUE, lw=.9, alpha=.45)
                    if j:
                        x.plot(u, avg[h], color=INK2, lw=1.6, ls=(0, (4, 2)))
                    x.plot(u, c[h], color=ORANGE, lw=2.8); x.set_ylim(*((0, 103), (-10.5, 8))[d])
                    if d:
                        x.axhline(0, color=INK2, lw=.7)
                    if not col:
                        x.set_ylabel(("speed, % of max", "accel., yd/s²")[d])
                ax[r, col].set_title(title, fontweight="bold" if not j else None)
            for j in range(len(kids) + 1, 10):
                ax[2 * (j // 5), j % 5].axis("off"); ax[2 * (j // 5) + 1, j % 5].axis("off")
            fig.suptitle(f"Where the {n:,} segments of type {k + 1} ({PNAME[WIDE]}) go with {PNAME[MID]}" + (f".  Not drawn: {rest[0]} more middle types with {rest[1]:.1f}% of them" if rest[0] else "") + "\nOrange = that type's average. Dashed gray = the average of the type in the first panel. Blue = up to 12 of these segments, random, from different players", fontsize=11)
            fig.supxlabel("how far into the segment, % of its time", color=INK2); pdf.savefig(fig); plt.close(fig)


def draw_plays(a):
    pages, f = a
    with PdfPages(f) as pdf:
        for page, (g, uid, player, used, s, v, seg) in enumerate(pages, 1):
            fig, ax = plt.subplots(2, 1, figsize=(12, 7.8), sharex=True, layout="constrained"); k = np.arange(len(s))
            for m, (i0, i1, labs, fit, last) in enumerate(seg):
                z = slice(i0, i1 + 1)
                for r, y in enumerate((s, v)):
                    ax[r].plot(k[z], y[z], color=INK2 if last else (BLUE, "#0d366b")[m % 2], lw=2.3, ls=(0, (4, 1.5)) if last else "-")
                    if i0:
                        ax[r].axvline(i0, color=ORANGE, lw=1.6)
                for j in range(3):
                    ax[0].annotate(f"{labs[j] + 1}{'*' if last else ''}{'' if fit[j] else ' x'}", ((i0 + i1) / 2, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 40 - 15 * j), textcoords="offset points", ha="center", va="center", fontsize=11, fontweight="bold" if j == MID else None, annotation_clip=False)
            for j in range(3):
                ax[0].annotate(f"{PAIRS[j][0]:g}%", (0, 1.0), xycoords="axes fraction", xytext=(-8, 40 - 15 * j), textcoords="offset points", ha="right", va="center", fontsize=10, color=INK2, fontweight="bold" if j == MID else None, annotation_clip=False)
            ax[0].set_ylim(0, s.max() * 1.08); ax[0].set_ylabel("speed, yd/s"); ax[1].set_ylabel("acceleration, yd/s²"); ax[1].axhline(0, color=INK2, lw=.8); ax[1].set_xlabel("frames since the snap (0.1 s each)")
            fig.suptitle(f"Page {page}.  {name(g)}, play {uid}, player {player}.  {used}\nNumbers = type, one row per limit pair (each pair has its own numbers).  * and dashed gray = last segment.  x = its nearest type is over a limit", fontsize=10); pdf.savefig(fig); plt.close(fig)


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "types_mid"); rep = cfg["paths"]["out"] / "reports"
    # ---- the same plays, noise and segments as the first pilot
    F = pd.read_parquet(rep / "speed/explore/vectors.parquet"); start = np.flatnonzero(F.frame.to_numpy() == 0); off = np.r_[start, len(F)]; ids = F.play.to_numpy()[start]; s, v = F.speed.to_numpy(), F.acceleration.to_numpy(); top = np.maximum.reduceat(s, start); L = np.diff(off)
    u = data.game_units(cfg).set_index("unit_id").reindex(ids); assert len(ids) == 17316 and u.nfl_id.notna().all(), "a play is not a development play"
    order = np.random.default_rng(0).permutation(ids); inn = {n: np.isin(ids, order[:n]) for n in SIZES}; shown = pick(u.reset_index(), np.random.default_rng(0)); draw = [i for w in shown.values() for i in w]; keep = inn[8000] | np.isin(ids, draw)
    player, g = pd.factorize(u.nfl_id)[0], u.pos_group.to_numpy().astype(str); game = pd.factorize(u.game_id.astype(str) + "_" + u.play_id.astype(str))[0]; route = u.route_ran.to_numpy(object); throw = (u.pass_fi - u.snap_fi).to_numpy(float)
    tr = data.game_trajectories(u[keep].reset_index(), cfg, pre_snap=True); assert_dev(tr); nm = cutnoise.noise_model(cfg)
    with Pool(10) as pool:
        r = pool.map(R.w_noise, [(t["id"], t["k"], t["x"], t["y"], nm) for t in tr], chunksize=100)
    ns = [[np.full(len(s), np.nan) for _ in (0, 1)] for _ in R.NOISE]; row = {p: j for j, p in enumerate(ids)}
    for t, x in zip(tr, r):
        j = row[t["id"]]
        for m in range(2):
            for d in (0, 1):
                ns[m][d][off[j]:off[j + 1]] = x[m][d]
    t = pd.read_parquet(rep / "speed/cuts/segments.parquet", filters=[("level", "==", 2), ("way", "==", C.WAYS[2])]); t["play"] = np.searchsorted(ids, t.play); t = t[keep[t.play]].sort_values(["play", "segment"]).rename(columns={"start": "i0", "end": "i1"})[["play", "i0", "i1"]].reset_index(drop=True)
    p = t.play.to_numpy(); a, b = off[p] + t.i0.to_numpy(), off[p] + t.i1.to_numpy(); last = np.r_[p[1:] != p[:-1], True]
    t = t.assign(frames=b - a, first=t.i0 == 0, where=t.i0 / (L[p] - 1), top=top[p], v0=s[a], v1=s[b], dv=np.abs(s[b] - s[a]), dp=100 * np.abs(s[b] - s[a]) / top[p], player=player[p], g=g[p], last=last)
    q = {"Z": Q.numbers(s, v, a, b, top[p]) / Q.SCALE, "N": [Q.numbers(x, y, a, b, np.maximum.reduceat(x, start)[p]) / Q.SCALE for x, y in ns], "player": player[p], "g": g[p], "last": last, "in": {n: inn[n][p] for n in SIZES}}; assert np.isfinite(q["Z"]).all() and all(np.isfinite(z).all() for z in q["N"])
    up, one = np.unique(player, return_index=True); ug = g[one]; q6 = ug != "LB"; rng = np.random.default_rng(4); half = [up[q6][TS.halves(up[q6], ug[q6], rng)] for _ in range(HALVINGS)]; say("segments and noisy versions")
    with Pool(10, initializer=init, initargs=({MAIN: q},)) as pool:
        y = pool.imap_unordered(R.w_halves, [(n, FIRST, k, half[k], ((None, None),) * 3) for n in SIZES[::-1] for k in range(REPS)], chunksize=1); full = dict(pool.imap_unordered(R.w_types, [(n, FIRST, (None,) * 3) for n in SIZES], chunksize=1)); hv = dict(y)
    # ---- the two earlier pairs must come out exactly as saved
    old = pd.read_parquet(rep / "speed/types/segment_types.parquet")
    for n in SIZES:
        for j in (0, 2):
            o = full[n, FIRST][j]; m = q["in"][n]; e = old[(old.plays_used == n) & (old.limits == PNAME[j])]
            assert np.array_equal(e.play, ids[p][m]) and np.array_equal(e.start, t.i0[m]) and np.array_equal(e.type, o["lab"][m] + 1) and np.array_equal(e.fits, Q.fits(o["gs"], o["ga"], LIMITS[j])[m]), f"{PNAME[j]}, {n} plays differ from the first pilot"
    say("both earlier pairs match the saved types")
    # ---- checks, as in the first pilot
    B = S3.Boot(player, g); ci = lambda x: "{:+.1f} ({:+.1f} to {:+.1f})".format(x[0], *np.nanquantile(x[1:], [.025, .975])); f1 = lambda x: f"{x:.1f}"
    def routes(n, lab):
        ok = q["in"][n] & (t.g == "WR").to_numpy() & ~last & pd.notna(route[p]) & (t.i1.to_numpy() <= np.nan_to_num(throw[p], nan=-1)); w, at = np.unique(p[ok], return_inverse=True); r = pd.factorize(route[w])[0]; may = (player[w][:, None] != player[w]) & (game[w][:, None] != game[w])
        x, c = T.same_route(lab[ok], at, may, r); rng = np.random.default_rng(0); null = [100 * np.nanmean(np.subtract(*T.same_route(lab[ok], at, may, rng.permutation(r)))) for _ in range(N_LAB)]; return pd.DataFrame({"player": player[w][at], "g": "WR", "gain": 100 * (x - c)}), null
    def check(n, j):
        o = full[n, FIRST][j]; i = R.rows(q, n); e = t.iloc[i]; h = [hv[n, FIRST, r][j] for r in range(REPS)]; ok = Q.fits(o["gs"], o["ga"], LIMITS[j])[i]
        E = e[["player", "g"]].assign(own=100. * ok, other=100 * np.mean([x["other"][0] for x in h], 0), k0=100. * (o["noisy"][0][i] == o["lab"][i]), k1=100. * (o["noisy"][1][i] == o["lab"][i]), **{f"n{c}": 100. * (o["g2"][i] <= c * o["g1"][i]) for c in NEAR}); W, null = routes(n, o["lab"]); T1, sm = sizes(len(o["C"]), e.assign(lab=o["lab"][i], out=~ok, yd=e.frames))
        return {"o": o, "i": i, "t": e, "ok": ok, "m": {c: B.mean(E, c)["all"] for c in E.columns[2:]}, "pair": np.mean([x["pair"] for x in h], 0), "hn": [y for x in h for y in x["number"]], "gain": B.mean(W, "gain")["WR"], "used": 100 * W.gain.notna().mean(), "null": null, "types": T1, "sm": sm, "chance": 100 * np.mean([np.sum(pd.Series(o["lab"][i][e.g == k]).value_counts(normalize=True) ** 2) for k in SIX])}
    K = {(n, j): check(n, j) for n in SIZES for j in range(3)}; say("checks")
    def column(k):
        m, sm = k["m"], k["sm"]
        return {"types": f"{sm['types']:,}", "types that hold 90% of segments": f"{sm['types holding 90%']:,}", "largest type, % of segments": f1(sm["largest type %"]), "types under 10 players": f"{sm['types under 10 players']:,}", "segments in those, %": f1(sm["segments in those %"]), "types with one segment": sm["one-segment types"], "segments within both limits, %": f1(m["own"][0]), "types with over 5% outside": f"{sm['types over 5% outside']:,}",
                "other half of the players: within both limits, %": f1(m["other"][0]), "types per half": f"{np.mean(k['hn']):.0f}", "match between the halves' types (1 = the same)": f"{k['pair'][0]:.2f}", "pairs kept together by both halves, % (chance)": f"{k['pair'][1]:.1f} ({k['pair'][2]:.1f})", "second type within 1.1x of the nearest, %": f1(m["n1.1"][0]), "within 1.25x, %": f1(m["n1.25"][0]), "same type after 0.5x noise, %": f1(m["k0"][0]), "after 1x noise, %": f1(m["k1"][0]), "same type by chance, %": f1(k["chance"]),
                "WR: same type, same route, points above chance (95%)": ci(k["gain"]), "the same with shuffled routes": f"{np.mean(k['null']):+.2f}", "WR segments used, %": f1(k["used"])}
    big = pd.DataFrame({f"{PNAME[j]}, {n:,} plays": column(K[n, j]) for j in range(3) for n in SIZES}).rename_axis("").reset_index(); hr = lambda x: f"{np.mean(x):.0f} ({min(x)} to {max(x)})"
    grow = pd.DataFrame([{"limits": PNAME[j], "4,000 plays, half the players: middle of 10 (range)": hr(K[4000, j]["hn"]), "4,000 plays": K[4000, j]["sm"]["types"], "8,000 plays, half the players": hr(K[8000, j]["hn"]), "8,000 plays": K[8000, j]["sm"]["types"], "types of 10 or more players, 4,000 then 8,000": " then ".join(str(K[n, j]["sm"]["types"] - K[n, j]["sm"]["types under 10 players"]) for n in SIZES), "types holding 90%, 4,000 then 8,000": " then ".join(str(K[n, j]["sm"]["types holding 90%"]) for n in SIZES)} for j in range(3)]).rename(columns=lambda c: c.replace("middle of 10", "average of 10"))
    # ---- what types sort by, small changes, every type and segment
    ex, small, every, one_pos, al, tail = {}, [], [], [], [], []
    for j in range(3):
        k = K[8000, j]; e, lab = k["t"], k["o"]["lab"][k["i"]]; w = group_weights(e.g.to_numpy()); rng = np.random.default_rng(0); pm = pd.Series(e.top.to_numpy())
        for nm_, y in (("position", np.stack([(e.g == x).to_numpy(float) for x in SIX], 1)), ("his max, yd/s", pm.to_numpy()), ("his max, with each position's average taken out", (pm - pm.groupby(e.g.to_numpy()).transform("mean")).to_numpy()), ("frames", e.frames.to_numpy(float)), ("size of the speed change, % of his max", e.dp.to_numpy()), ("speed at the start, % of his max", (e.v0 / e.top).to_numpy()), ("where in the play it starts, %", e["where"].to_numpy())):
            ex.setdefault(nm_, {"explained, %": nm_})[PNAME[j] + " (shuffled labels)"] = f"{100 * Q.explained(lab, y, w):.1f} ({100 * np.mean([Q.explained(rng.permutation(lab), y, w) for _ in range(5)]):.1f})"
        tiny = (k["types"].players < 10).reindex(range(len(k["o"]["C"]))).to_numpy()[lab]; W = pd.DataFrame({"w": w, "tiny": tiny, "a": k["o"]["noisy"][0][k["i"]] != lab, "b": k["o"]["noisy"][1][k["i"]] != lab, "p": pd.cut(e.dp.to_numpy(), PCT[0], right=False, labels=PCT[1]), "y": pd.cut(e.dv.to_numpy(), YDS[0], right=False, labels=YDS[1])})
        small.append(pd.concat([pd.DataFrame([{"speed change": f"{z}" + (" of his max" if c == "p" else ""), "segments": len(d), **{f"{h}: {PAIRS[j][0]:g}%": f1(100 * np.average(d[x], weights=d.w)) for h, x in (("in tiny types, %", "tiny"), ("changes type after 0.5x noise, %", "a"), ("after 1x noise, %", "b"))}} for z, d in W.groupby(c, observed=True)]) for c in ("p", "y")], ignore_index=True))
    sm = small[0].iloc[:, :2].copy()
    for h in range(3):
        for j in range(3):
            c = small[j].columns[2 + h]; sm[c] = small[j][c]
    for n in SIZES:
        j = MID; k = K[n, j]; e = k["t"].assign(lab=k["o"]["lab"][k["i"]]); D = k["types"].rename(columns={"yd p10": "frames 10%", "yd median": "frames middle", "yd p90": "frames 90%"}); by = e.groupby("lab")
        for c, h in (("top", "his max yd/s"), ("dp", "speed change % of max"), ("dv", "speed change yd/s")):
            for z, zn in ((.1, "10%"), (.5, "middle"), (.9, "90%")):
                D[f"{h} {zn}"] = by[c].quantile(z).reindex(D.index)
        D["first segments %"] = 100 * by["first"].mean(); a_ = D[D.segments >= 20]; pc = [f"{x} %" for x in SIX]; one_pos.append({"plays": n, "types of 20 or more segments": len(a_), "of those, over half one position": int((a_[pc].max(axis=1) > 50).sum()), "over half one player": int((a_["largest player's share %"] > 50).sum()), "his max inside a type, 90% point / 10% point: middle type": f"{(a_['his max yd/s 90%'] / a_['his max yd/s 10%']).median():.2f}", "in all segments": f"{np.divide(*wquantile(e.top.to_numpy(), group_weights(e.g.to_numpy()), [.9, .1])):.2f}"})
        every.append(D.rename_axis("type").reset_index().assign(type=lambda d: d.type + 1, plays_used=n, limits=PNAME[j]))
        o = k["o"]; m = q["in"][n]; fit = Q.fits(o["gs"], o["ga"], LIMITS[j]); al.append(pd.DataFrame({"play": ids[p], "nfl_id": u.nfl_id.to_numpy()[p], "position": t.g, "start": t.i0, "end": t.i1, "frames": t.frames, "his_max": t.top, "start_speed": t.v0, "end_speed": t.v1, "speed_change": t.dv, "speed_change_pct": t.dp, "starts_at_pct_of_play": 100 * t["where"], "plays_used": n, "limits": PNAME[j], "type": o["lab"] + 1, "speed_gap_pct": o["gs"] * 10, "acceleration_gap": o["ga"], "gap": o["g1"], "second_gap": o["g2"], "fits": fit, "last_segment": last, "used_to_make_types": m & ~last & (t.g != "LB")})[m])
    for lb, z in (("finished", (t.g != "LB") & ~last), ("last segments", (t.g != "LB") & last), ("LB (only 2 players), finished", (t.g == "LB") & ~last)):
        z = z.to_numpy() & q["in"][8000]; tail.append({"segments": lb, "number": int(z.sum()), **{f"within both limits, %: {PNAME[j]}": f1(100 * pd.Series(Q.fits(K[8000, j]["o"]["gs"], K[8000, j]["o"]["ga"], LIMITS[j])[z]).groupby(t.g.to_numpy()[z]).mean().mean()) for j in range(3)}})
    pd.concat(every, ignore_index=True).to_csv(od / "types.csv", index=False, float_format="%.3f"); pd.concat(al, ignore_index=True).to_parquet(od / "segment_types.parquet", index=False); np.savez_compressed(od / "average_curves.npz", **{f"{PNAME[MID]}|{n}": K[n, MID]["o"]["A"] * Q.SCALE for n in SIZES})
    # ---- where the wide types' segments go
    k, wd = K[8000, MID], K[8000, WIDE]; i, e = k["i"], k["t"]; a_, b_ = wd["o"]["lab"][i], k["o"]["lab"][i]; w = group_weights(e.g.to_numpy()); fl = flow(a_, b_, w); fl.assign(a=fl.a + 1, b=fl.b + 1).rename(columns={"a": f"type, {PNAME[WIDE]}", "b": f"type, {PNAME[MID]}", "share": "% of the first type's segments", "share_of_b": "% of the second type's segments", "n": "segments"}).to_csv(od / "where_segments_go.csv", index=False, float_format="%.2f")
    ws = wd["types"]["share %"].to_numpy(); rng = np.random.default_rng(0); perm = rng.permutation(len(i)); Z = q["Z"][i] * Q.SCALE; pl = e.player.to_numpy()
    def some(mask):
        z = perm[mask[perm]]; return Z[z[np.sort(np.unique(pl[z], return_index=True)[1])][:12]]
    pages, go = [], []
    for c in range(TOP):
        f = fl[fl.a == c]; kids = f.head(ACROSS); rest = f.iloc[ACROSS:]; cs = f.share.cumsum().to_numpy(); m = a_ == c
        gm = [Q.gaps(Z[m], lab[None])[d] for lab in (wd["o"]["A"][c] * Q.SCALE,) for d in (0, 1)]; gk = Q.gaps(Z[m], k["o"]["A"][b_[m]] * Q.SCALE)
        pages.append((c, ws[c], int(m.sum()), wd["o"]["A"][c] * Q.SCALE, some(m), [(int(x.b), x.share, int(x.n), k["o"]["A"][int(x.b)] * Q.SCALE, some(m & (b_ == x.b))) for x in kids.itertuples()], (len(rest), rest.share.sum())))
        go.append({f"type, {PNAME[WIDE]}": c + 1, "segments": int(m.sum()), "middle types with any": len(f), "types holding 90% of them": int(np.searchsorted(cs, 90 - 1e-9) + 1), "largest: middle type (share, %)": ", ".join(f"{int(x.b) + 1} ({x.share:.0f})" for x in f.head(6).itertuples()), "typical speed gap to its average, % of max: before, after": f"{np.median(gm[0]):.1f}, {np.median(gk[0]):.1f}", "acceleration gap, yd/s²: before, after": f"{np.median(gm[1]):.2f}, {np.median(gk[1]):.2f}"})
    # ---- drawings
    sh = k["types"]["share %"].to_numpy(); topk = np.argsort(-sh, kind="stable")[:SHOWN]; rng = np.random.default_rng(0); perm2 = rng.permutation(len(i)); show = []
    for c in topk:
        z = perm2[b_[perm2] == c]; z = z[np.sort(np.unique(pl[z], return_index=True)[1])][:12]; show.append((int(c), sh[c], k["types"]["yd median"][c], k["o"]["A"][c] * Q.SCALE, Z[z]))
    pp = []
    for g_, w_ in shown.items():
        for x in w_:
            r = row[x]; z = np.flatnonzero(p == r); o = [K[8000, j]["o"] for j in range(3)]; pp.append((g_, x, u.nfl_id.iloc[r], "In the 8,000 plays." if inn[8000][r] else "Not in the 8,000 plays the types were made from.", s[off[r]:off[r + 1]], v[off[r]:off[r + 1]], [(int(t.i0[c]), int(t.i1[c]), [int(y["lab"][c]) for y in o], [bool(Q.fits(y["gs"][c], y["ga"][c], l)) for y, l in zip(o, LIMITS)], bool(last[c])) for c in z]))
    head = f"Limits {PNAME[MID]}, 8,000 plays: {len(sh)} types, the {len(topk)} largest shown ({sh[topk].sum():.0f}% of segments)\nOrange = the type's average. Blue = up to 12 random segments from different players. Title: share of segments, positions equal, and the middle length. Speed above, acceleration below."
    with Pool(3) as pool:
        jobs = [pool.apply_async(R.draw_types, ((head, show, od / "types_12.5pct_1.25.png"),)), pool.apply_async(draw_flow, ((pages, od / "where_segments_go.pdf"),)), pool.apply_async(draw_plays, ((pp, od / "plays.pdf"),))]; [x.get() for x in jobs]
    say("drawings")
    D = ["# Speed layer: a middle limit pair, 12.5% and 1.25 yd/s²", "", "The same pilot as `../types/report.md`, with one more limit pair. Same segments (way 3), plays, seeds and checks. Development players only. Types have numbers only, and each pair has its own numbers. No recommendation. Settings: LOG.md, 2026-12-22. LB (2 players) isn't used to make types and isn't in the totals.", "", SUMMARY, "",
         "## All three pairs side by side", "", "A segment fits when both its gaps are within the limits. Positions count equally. Finished segments only. The two earlier pairs were worked out again and give exactly the saved types.", "", md(big), "", "- 'Same type by chance' gets smaller with more types, so compare each score with its own chance.", "",
         "## Does the count settle?", "", "The half-player counts come from the 5 halvings already in the checks (10 halves). A half has about half the plays, so 8,000 plays with half the players is about 4,000 plays.", "", md(grow), "",
         f"## Where the segments of the {TOP} largest 15% types go", "", f"8,000 plays. Before = with the 15% type's average, after = with the middle type's average (the middle segment's gap). [Drawn, one page per type](where_segments_go.pdf). The whole list: where_segments_go.csv.", "", md(pd.DataFrame(go)), "",
         "## What do the types sort by?", "", "How much of the differences between segments lies between types, 8,000 plays. In brackets: with shuffled labels.", "", md(pd.DataFrame(ex.values())), "", f"Middle pair only:", "", md(pd.DataFrame(one_pos)), "",
         "## Small changes in speed", "", "The change is from the segment's start to its end. Tiny types = under 10 players. 8,000 plays.", "", md(sm), "", "## Last segments and LB", "", "They got a type afterward. 8,000 plays.", "", md(pd.DataFrame(tail)), "",
         "## Separate groups", "", "The splitting test uses the same 40 numbers with the same balance, so its result is the one in the first report: two groups, speed going up and speed going down. It was not run again.", "",
         "## Drawings and files", "", "- [The 40 largest types](types_12.5pct_1.25.png)", f"- [Where the segments of the {TOP} largest 15% types go](where_segments_go.pdf)", f"- [Plays](plays.pdf): the same {len(pp)} random plays, with the type numbers of all three pairs (middle pair in bold).", "- segment_types.parquet, types.csv, average_curves.npz: as in the first pilot, for the middle pair.", ""]
    (od / "report.md").write_text("\n".join(D)); say("done")


SUMMARY = """## What we learned (8,000 plays unless it says otherwise)

- **The middle pair gives 129 types,** between 443 (10%) and 39 (15%). 69 of them hold 90% of segments. 23 have under 10 players and hold 0.7% of segments.
- **Its count barely moves from 4,000 to 8,000 plays:** 126, then 129. The types holding 90% of segments go from 71 to 69, and the types with 10 or more players from 100 to 106. The 10% pair keeps growing (331 to 443). The 15% pair doesn't (48 to 39).
- **That is a good sign, not proof that it has settled.** The count changes more with which players are used: from 99 to 137 between halves of the players on the 8,000 plays. With half the players on the 4,000 plays it is lower, 109 on average. Only more plays can show whether it stays near 129.
- **On most checks it falls between the other two.** 97.4% of the other half's segments fit. 88.7% of segments keep their type after 0.5x noise and 78.3% after 1x. WR segments of the same type share a route 5.2 points more often than chance.
- **On two checks it is nearer the 10% pair.** Types from the two halves of the players match 0.46 (0.38 and 0.59 for the others). 45% of segments are almost as close to a second type (47% and 38%).
- **What the extra detail looks like:** each of the 10 largest 15% types spreads mostly over 3 to 8 middle types, which hold 90% of its segments. The largest of them takes 30 to 58%. In the drawings they differ in where speed starts and ends, how early it changes, how strong the acceleration is, and whether speed levels off partway.
- **It isn't a clean split of the 15% types.** Some middle types take segments from several of them. Middle type 3, for example, takes from types 1, 2 and 3.
- **Segments sit closer to their type's average.** For the 10 largest 15% types, the typical speed gap drops from 4.0 to 7.3% of max down to 3.1 to 5.0%, and the acceleration gap from 0.51 to 0.78 yd/s² down to 0.40 to 0.66."""

if __name__ == "__main__":
    main()
