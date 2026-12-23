"""Speed layer: drawings of the plain-rule set, 156 types (LOG.md, 2026-12-23). Only reads; no types are made or changed. Run speedshared_run first.

    .venv/bin/python -m p1.speedplain          -> out/reports/speed/types_shared/plain/
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from . import data, speedcombine_grid as G, speedfull as W, speedshared_run as B, speedtypes as Q
from .common import load_config, out_dir
from .speed_explore import BLUE, INK2, ORANGE, name, pick, plt
from .speedhold_run import md

f1, f2, RED = B.f1, B.f2, "#e34948"
SHUTTLE = "SHORT_SHUTTLE"


def over(gs, ga):
    """Which limit a segment breaks, and by how much."""
    return ", ".join([f"speed by {gs - W.PAIR[0]:.1f}%"] * (gs > W.PAIR[0]) + [f"acceleration by {ga - W.PAIR[1]:.2f} yd/s²"] * (ga > W.PAIR[1])) or "none"


def afterward(x):
    """Why a segment got its type afterward ('' = it helped make the types)."""
    return "" if x.used else "LB" if x.g == "LB" else "slow start, left out" if x.left_out else {"last": "last segment", "no cuts": "no cuts"}[x.kind]


def shuttle_picks(t, n=12, seed=0):
    """n random rows from different players."""
    return t.iloc[np.random.default_rng(seed).permutation(len(t))].drop_duplicates("nfl").head(n)


def end_share(z, avg, last=5):
    """Per row, the share of the squared acceleration gap that is in the last points (last of 20)."""
    d = (z[:, Q.N_PT:] - avg[:, Q.N_PT:]) ** 2; return d[:, -last:].sum(1) / d.sum(1)


def draw_tiny(a):
    pages, f = a; u = np.linspace(0, 1, Q.N_PT)
    with PdfPages(f) as pdf:
        for title, avg, rows in pages:
            fig, ax = plt.subplots(len(rows), 3, figsize=(17, 3.1 * len(rows) + 1.2), layout="constrained", squeeze=False, width_ratios=(1.2, 1.2, 1))
            for r, (head, s, v, x, y, i0, i1, jump, made) in enumerate(rows):
                k = np.arange(len(s)); sl = slice(i0, i1 + 1); c_ = ORANGE if made else BLUE
                for c, (q, z) in enumerate(((s, avg[:Q.N_PT] * s.max() / 100), (v, avg[Q.N_PT:]))):
                    b = ax[r, c]; b.plot(k, q, color="#a9a8a2", lw=1.6); b.plot(k[sl], q[sl], color=c_, lw=2.8); b.plot(i0 + u * (i1 - i0), z, color=INK2, lw=1.4, ls=(0, (4, 2))); b.plot(k[jump], q[jump], "x", color=RED, ms=9, mew=2.2, zorder=6)
                ax[r, 0].set_ylabel("speed, yd/s"); ax[r, 1].set_ylabel("accel., yd/s²"); ax[r, 1].axhline(0, color=INK2, lw=.7); ax[r, 0].set_title(head, loc="left", fontsize=10); b = ax[r, 2]; b.plot(x, y, "-", color="#a9a8a2", lw=1.6); b.plot(x[sl], y[sl], "-o", color=c_, lw=2.2, ms=3); b.plot(x[0], y[0], "o", color="black", ms=6); b.plot(x[jump], y[jump], "x", color=RED, ms=9, mew=2.2, zorder=6); b.set_aspect("equal", "datalim"); b.set_ylabel("raw position, yd")
            for c in (0, 1):
                ax[-1, c].set_xlabel("frames since the snap or the rep's first frame")
            fig.suptitle(title + "\nOrange = a segment that made the type, blue = one typed afterward, gray = the rest, dashed = the type's average, black dot = first frame, red x = jump in the tracked position"); pdf.savefig(fig); plt.close(fig)


def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); sh = out_dir(cfg, "reports", "speed", "types_shared"); od = out_dir(cfg, "reports", "speed", "types_shared", "plain"); seg = pd.read_parquet(sh / "work/segments.parquet"); Z = np.load(sh / "work/numbers.npz")["Z"]; S = pd.read_parquet(sh / "segment_types.parquet"); A = np.load(sh / "average_curves.npz")["plain_rule"]; U = pd.read_csv(sh / "types_plain.csv"); assert len(A) == len(U) == 156 and np.array_equal(seg.id, S.play_or_rep) and np.array_equal(seg.i0, S.start_frame)
    # ---- the saved types, gaps and second types, worked out again
    cols = ["type", "speed_gap_pct", "acceleration_gap", "gap_together", "second_type", "second_gap_together", "fits"]; i, j, g1, g2 = W.two_nearest(Z, A / Q.SCALE); gs, ga = Q.gaps(Z * Q.SCALE, A[i]); new = (i + 1, gs, ga, g1, j + 1, g2, (gs <= W.PAIR[0]) & (ga <= W.PAIR[1])); missing = int(S[[f"{c}_plain" for c in cols]].isna().any(axis=1).sum()); same = all(np.allclose(S[f"{c}_plain"].to_numpy(float), v, atol=1e-6) for c, v in zip(cols, new)); assert not missing and same, "the saved plain-rule types are missing or different"
    seg = seg.assign(type=i + 1, sp=gs, ac=ga, gap=g1, fits=new[-1]); game = (seg.side == B.GAME).to_numpy(); used, nfl = seg.used.to_numpy(), seg.nfl.to_numpy(); say(f"{len(seg):,} segments have the saved type, gaps and second type")
    # ---- every type
    perm = np.random.default_rng(0).permutation(np.flatnonzero(used)); lp = i[perm]; show = []
    for c, x in enumerate(U.itertuples()):
        k = perm[lp == c]; ex = []
        for s in (True, False):
            v = k[game[k] == s]; v = v[np.sort(np.unique(nfl[v], return_index=True)[1])][:B.EACH]; ex.append(Z[v] * Q.SCALE)
        show.append((f"type {x.type}: {x.share_pct:.2f}%, {x.middle_frames:.0f} frames\ngames {x.from_games_pct:.0f}% ({x.game_segments:,})\ncombine {100 - x.from_games_pct:.0f}% ({x.combine_segments:,})", ex, A[c]))
    pg = [(f"Plain-rule types {b + 1} to {min(b + B.SHOWN, len(U))} of {len(U)}. Black = average. Blue = up to {B.EACH} random game segments, orange = up to {B.EACH} random combine segments, from different players.\nTitle: share of all segments and middle length, then the share from games and from the combine with the weights used to make the types (number of segments).", show[b:b + B.SHOWN], od / f"types_page_{b // B.SHOWN + 1}.png") for b in range(0, len(U), B.SHOWN)]
    # ---- which plays and reps are needed
    un = data.game_units(cfg).set_index("unit_id").loc[np.unique(seg.id[game])]; shown = pick(un.reset_index(), np.random.default_rng(0)); worst = {s: seg[used & (game == (s == "games"))].sort_values("gap", ascending=False).drop_duplicates("id").head(24) for s in B.SIDES}; few = U[U.players < 10]; tiny = seg[seg.type.isin(few.type)].assign(after=lambda t: [afterward(x) for x in t.itertuples()]); ls = seg[(seg.drill == SHUTTLE) & (seg.kind == "last") & (seg.g != "LB")]; bad = ls[~ls.fits].sort_values("gap", ascending=False); twelve = shuttle_picks(bad)
    need = sorted({int(p) for v in shown.values() for p in v} | set(worst["games"].id) | set(tiny.id[tiny.side == B.GAME])); tr = data.game_trajectories(un.loc[need].reset_index(), cfg, pre_snap=True); G.assert_dev(tr); T_ = {}
    for t in tr:
        k = t["k"] >= 0; a, b = G.speed_accel(t["x"], t["y"]); T_[True, t["id"]] = a[k], b[k], t["x"][k], t["y"][k], W.jumps(t["x"], t["y"], t["s"])[k]
    r, ct, sr, _ = G.reps_ready(cfg); T_.update({(False, t["id"]): (*sa, t["x"], t["y"], W.jumps(t["x"], t["y"], t["s"])) for t, sa in zip(ct, sr)}); get = lambda x: T_[x.side == B.GAME, x.id]; r["rep"] = np.arange(len(r)); r2 = r[r.pos_group != "LB"]; sg = lambda t: [(x.i0, x.i1, x.type, x.fits, x.kind != "finished", x.left_out) for x in t.itertuples()]
    # ---- the same examples as examples.pdf
    rng = np.random.default_rng(0); sel, pages = {}, []
    for d in B.WORST:
        q = r2[r2.drill == d]; sel[d] = q.iloc[rng.permutation(len(q))].drop_duplicates("nfl_id").head(12)
    q = r2[~r2.drill.isin(B.WORST)]; sel["random reps from other drills"] = q.iloc[rng.permutation(len(q))].drop_duplicates("drill").head(12); rep_of, play_of = dict(list(seg[~game].groupby("id"))), dict(list(seg[game & seg.id.isin([p for v in shown.values() for p in v])].groupby("id")))
    for d, t in sel.items():
        pages += [(f"Combine, {d}", [(f"{name(x.pos_group)}, rep {x.rep_id}, {x.draft_year}{', ' + x.drill[:34] if d.startswith('random') else ''}", *sr[x.rep], sg(rep_of[x.rep_id])) for x in t.iloc[b:b + 6].itertuples()]) for b in range(0, len(t), 6)]
    pages += [(f"Games, {name(k)}", [(f"play {p}, player {un.nfl_id[p]}", *T_[True, p][:2], sg(play_of[p])) for p in v]) for k, v in shown.items()]
    # ---- worst, shuttle, types under 10 players
    where = lambda x: f"play {x.id}" if x.side == B.GAME else f"{x.drill[:22]}, rep {x.id}, {x.year}"; item = lambda t: [(f"{x.g}, {where(x)}, type {x.type}\nGaps {x.sp:.1f}%, {x.ac:.2f} yd/s²{', JUMP in the tracked position' if x.position_jump else ''}", *get(x)[:2], x.i0, x.i1, A[x.type - 1]) for x in t.itertuples()]
    si = [(f"{x.g}, rep {x.id}, {x.year}, type {x.type}. Gaps {x.sp:.1f}%, {x.ac:.2f} yd/s²\nOver: {over(x.sp, x.ac)}{', JUMP' if x.position_jump else ''}", *get(x)[:2], x.i0, x.i1, A[x.type - 1]) for x in twelve.itertuples()]; tp = []
    for c in few.type:
        t = tiny[tiny.type == c].sort_values(["used", "side", "id", "i0"], ascending=[False, True, True, True]); rows = []
        for x in t.itertuples():
            s, v, px, py, jf = get(x); rows.append((f"{'GAME' if x.side == B.GAME else 'COMBINE'}, {x.g}, {where(x)}, player {x.nfl}, segment {x.segment + 1}\n{'made the type' if x.used else 'typed afterward: ' + x.after}. {'JUMP in the tracked position' if x.position_jump else 'No jump'}{'' if x.fits else '. Over: ' + over(x.sp, x.ac)}", s, v, px, py, x.i0, x.i1, jf, x.used))
        n = int(t.used.sum()); tp += [(f"Plain-rule type {c}: {n} segments made it ({int(few.set_index('type').players[c])} players), {len(t) - n} typed afterward" + (f" (page {b // 5 + 1} of {-(-len(rows) // 5)})" if len(rows) > 5 else ""), A[c - 1], rows[b:b + 5]) for b in range(0, len(rows), 5)]
    say("ready to draw")
    with Pool(8) as pool:
        js = [pool.apply_async(B.draw_types, (p,)) for p in pg] + [pool.apply_async(B.draw_examples, ((pages, od / "examples.pdf", "plain-rule type"),)), pool.apply_async(draw_tiny, ((tp, od / "types_under_10_players.pdf"),)), pool.apply_async(B.draw_worst, ((si, "12 random last segments of the short shuttle that don't fit their plain-rule type, from different players", od / "short_shuttle_last.png"),))] + [pool.apply_async(B.draw_worst, ((item(worst[s]), f"The 24 finished {'game' if s == 'games' else s} segments farthest from their plain-rule type (at most one per {'play' if s == 'games' else 'rep'})", od / f"worst_24_{s}.png"),)) for s in B.SIDES]; [x.get() for x in js]
    say("drawings")
    # ---- report
    yes = lambda b: "yes" if b else ""; tab = lambda t, drill: pd.DataFrame([{"position": x.g, **({"drill": x.drill} if drill else {}), "rep" if drill else "play": str(x.id), "type": x.type, "frames": x.frames, "his max": f1(x.his_max), "speed gap, %": f1(x.sp), "accel. gap, yd/s²": f2(x.ac), "over": over(x.sp, x.ac), "jump": yes(x.position_jump)} for x in t.itertuples()]); T1 = []
    for x in few.itertuples():
        t = tiny[tiny.type == x.type]; m = t[t.used]; T1.append({"type": x.type, "made by: game / combine segments": f"{x.game_segments} / {x.combine_segments}", "players": x.players, "who": ", ".join(f"{a} {b}" for a, b in m.g.value_counts().items()), "drills": ", ".join(f"{a} {b}" for a, b in m.drill[m.drill != ""].value_counts().items()) or "-", "with a jump": f"{int(m.position_jump.sum())} of {len(m)}", "over a limit": int((~m.fits).sum()), "typed afterward (with a jump)": f"{int((~t.used).sum())} ({int(t.position_jump[~t.used].sum())})"})
    ty = pd.DataFrame([{"type": a, "short shuttle last segments": len(t), "don't fit": int((~t.fits).sum())} for a, t in sorted(ls.groupby("type"), key=lambda z: -len(z[1]))]); mm = tiny[tiny.used]; bs, ba = bad.sp > W.PAIR[0], bad.ac > W.PAIR[1]; o = bad.ac[ba] - W.PAIR[1]; size = lambda v: np.abs(v[:, Q.N_PT:]).mean(1); zb, ab = Z[bad.index] * Q.SCALE, A[bad.type.to_numpy() - 1]; es = end_share(zb, ab); ends = zb[:, -1]; strong = size(Z[bad.index] * Q.SCALE) > size(A[bad.type.to_numpy() - 1]); w_ = {s: (int(t.position_jump.sum()), int((t.ac > W.PAIR[1]).sum()), int((t.sp > W.PAIR[0]).sum())) for s, t in worst.items()}; pd.DataFrame({"rep": bad.id, "player": bad.nfl, "position": bad.g, "year": bad.year, "type": bad.type, "speed_gap_pct": bad.sp, "acceleration_gap": bad.ac, "over_acceleration_by": np.maximum(bad.ac - W.PAIR[1], 0), "gap_in_last_quarter_pct": 100 * es, "over_speed_by": np.maximum(bad.sp - W.PAIR[0], 0), "drawn": bad.index.isin(twelve.index)}).to_csv(od / "short_shuttle_last.csv", index=False, float_format="%.3f")
    O = ["# Speed layer: the plain-rule set in drawings", "", "The 156 types made from games and combine with the plain 5% rule. Nothing was made again or changed, no set is chosen, and this is not a recommendation. How it compares with the 121 and the shared set: [report.md](../report.md). Settings: LOG.md, 2026-12-23.", "", "## In short", "",
         f"- **Everything was already saved.** All {len(seg):,} segments have their plain-rule type, both gaps and second closest type, and working them out again gives the same values.", f"- **Types under 10 players:** {len(few)}, made by {len(mm)} segments ({int((mm.side == B.GAME).sum())} from games, {int((mm.side == B.COMBINE).sum())} from the combine). {int(mm.position_jump.sum())} of the {len(mm)} have a jump in the tracked position. {int((~tiny.used).sum())} more segments got one of these types afterward.",
         f"- **Short shuttle, last segments:** {len(bad)} of {len(ls)} don't fit. {int((ba & ~bs).sum())} break only the acceleration limit, {int((bs & ~ba).sum())} only speed, {int((ba & bs).sum())} both. Over by {o.median():.2f} yd/s² in the middle, from {o.min():.2f} to {o.max():.2f}. In {int(strong.sum())} of the {len(bad)}, the acceleration is stronger than the type's average.", f"- **Where the miss is:** these segments stop while the player is still speeding up (middle {np.median(ends):.1f} yd/s² at the last point), and the type's average is near {np.median(ab[:, -1]):.1f} there, because finished segments end where speed stops rising. The last quarter of the segment holds {100 * np.median(es):.0f}% of the squared acceleration gap in the middle (an even spread would be 25%), and over half of it in {int((es > .5).sum())} of the {len(bad)}.", *[f"- **The 24 worst {'game' if s == 'games' else s} segments:** {b} are over the acceleration limit, {c} over the speed limit, and {a} have a jump." for s, (a, b, c) in w_.items()], "",
         "Fit here uses the full set, so it includes the players who made the types. In the main report, with types made by other players, 69.3% of these short shuttle segments fit.", "", "## Drawings", "", "- Every type: " + ", ".join(f"[page {n}]({p[2].name})" for n, p in enumerate(pg, 1)) + ". Blue = games, orange = combine", "- [examples.pdf](examples.pdf): the same plays and reps as for the shared set, with plain-rule numbers", "- [worst_24_games.png](worst_24_games.png), [worst_24_combine.png](worst_24_combine.png)", "- [types_under_10_players.pdf](types_under_10_players.pdf): every segment with its whole play or rep", "- [short_shuttle_last.png](short_shuttle_last.png)", "",
         "## Types under 10 players", "", "Players = among the segments that made the type. The numbers left of the last column are also only about those.", "", md(pd.DataFrame(T1)), "", "## Short shuttle: last segments that don't fit", "", "The 12 that are drawn (random, different players):", "", md(tab(twelve, True).drop(columns="drill")), "", f"All {len(bad)}: short_shuttle_last.csv. Their types:", "", md(ty), "", "## The 24 worst game segments", "", md(tab(worst["games"], False)), "", "## The 24 worst combine segments", "", md(tab(worst["combine"], True)), ""]
    (od / "report.md").write_text("\n".join(O)); say("done")


if __name__ == "__main__":
    main()
