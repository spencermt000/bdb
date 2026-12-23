"""Step 5, added section (LOG.md 2026-12-22): how long segments take, when they happen and on what plays. Frames and play
labels only describe segments here; nothing in this file makes, changes or names a type. Run after p1.pathcut_step5."""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import data, pathcut as C, pathcut_step5 as S5
from .common import load_config, out_dir, raw
from .fixedlen import assert_dev
from .fixedlen_an import wquantile
from .pathcut_step3 import POS
from .pathcut_step4 import md
from .preprocess import smooth

ST, DRAWS = C.Settings(), 10000
THROW = ("ends by the throw", "the throw falls inside it", "starts after the throw", "no throw on the play")
RESULT = {"C": "pass, complete (C)", "I": "pass, incomplete (I)", "IN": "pass, intercepted (IN)", "S": "sack (S)", "R": "quarterback run on a pass play (R)", None: "no pass result (a run by its description)"}
MARK = ("<!-- PLAYS START -->", "<!-- PLAYS END -->")


def times(k, s, still, y0, y1):
    """k: frames after the snap, s: yards at each; still: [(first, last)] rows. -> start, end, still steps per segment."""
    def first(v):                                       # first moment at yard v; just past a stop, the stop is already over
        j = np.clip(np.searchsorted(s, v - 1e-6), 0, len(s) - 1); p = np.maximum(j - 1, 0); d = s[j] - s[p]; w = np.where((d > 0) & (s[j] > v + 1e-6), (v - s[p]) / np.where(d > 0, d, 1), 1.0); return k[p] + np.clip(w, 0, 1) * (k[j] - k[p])
    a, b = first(np.asarray(y0, float)), first(np.asarray(y1, float)); n = np.zeros(len(y0))
    for p, q in still:
        n += (k[q] - k[p]) * ((s[p] >= y0 - 1e-6) & (s[p] < y1 - 1e-6))
    return a, b, n


def w_times(a):
    tr, y0, y1 = a; k, s, _ = C.frame_yards(tr, ST); q = np.asarray(tr["k"]) >= 0; x, y = smooth(tr["x"], tr["y"])[:2]; return np.c_[times(k, s, C.still_runs(x[q], y[q], ST), y0, y1)]


def throw_group(a, b, throw):
    return np.select([~np.isfinite(throw), b <= throw + 1e-9, a >= throw - 1e-9], [THROW[3], THROW[0], THROW[2]], THROW[1])


def match_weights(yd, tiny, big, pos=None):
    """Weight of each bigger-type segment when every tiny segment is compared with the average of its matches; tiny ones matched."""
    M = S5.matches(yd, yd, tiny, big, False)
    if pos is not None:
        M &= pos[big][None] == pos[tiny][:, None]
    n = M.sum(1); has = n > 0; return (M[has] / n[has][:, None]).sum(0) / max(has.sum(), 1), int(has.sum())


def by_chance(count, share, rng, draws=DRAWS):
    """How often random draws are at least as far from the common shares as these counts (total difference), in %."""
    n = int(count.sum()); d = np.abs(count - n * share).sum(); r = rng.multinomial(n, share / share.sum(), draws); return 100 * np.mean(np.abs(r - n * share).sum(1) >= d - 1e-9)


def labels(name, lab, clip_lab, tiny, big, w, clip_w, rng):
    """One row per label: counts and shares. clip_w: weight of each clip in the common share."""
    keys = pd.Series(clip_lab).value_counts().index.tolist(); keys += [k for k in pd.unique(lab) if k not in keys]; ct = np.array([(lab[tiny] == k).sum() for k in keys]); common = np.array([clip_w[clip_lab == k].sum() for k in keys]) / clip_w.sum(); nt = len(tiny); use = w > 0
    T = pd.DataFrame({name: keys, "tiny": ct, "tiny %": 100 * ct / nt, "expected if as common as on plays": nt * common, "plays": [(clip_lab == k).sum() for k in keys], "plays %": 100 * common, "bigger, same length": [((lab[big] == k) & use).sum() for k in keys], "bigger, same length %": [100 * w[lab[big] == k].sum() for k in keys],
                      "all bigger": [(lab[big] == k).sum() for k in keys], "all bigger %": [100 * np.mean(lab[big] == k) for k in keys]}); return T[(T[["tiny", "plays", "all bigger"]] > 0).any(axis=1)].reset_index(drop=True), by_chance(ct, common, rng)


def insert(report, section):
    """Puts the section before ## Files; replaces an earlier copy."""
    if MARK[0] in report:
        a, b = report.index(MARK[0]), report.index(MARK[1]) + len(MARK[1]); return report[:a] + section + report[b:]
    assert report.count("## Files") == 1; return report.replace("## Files", section + "\n\n## Files")


def run(cfg, workers):
    od = out_dir(cfg, "reports", "path", "step5"); t = pd.read_parquet(od / "segments.parquet"); u = data.game_units(cfg); ids = np.sort(pd.read_parquet(od.parent / "step4" / "segment_types.parquet", columns=["id"]).id.unique())
    u = u[u.unit_id.isin(ids)].sort_values("unit_id"); assert len(u) == len(ids) and set(t.id) <= set(ids); key = ["game_id", "play_id", "nfl_id"]; pp = pd.read_csv(raw(cfg, "player_play.csv"), usecols=key + ["pass_result", "play_description"], low_memory=False)
    u = u.merge(pp, on=key, how="left", validate="1:1").merge(pd.read_parquet(out_dir(cfg, "data") / "game_end.parquet"), on="unit_id", how="left", validate="1:1"); u["result"] = [RESULT[v if isinstance(v, str) else None] for v in u.pass_result]; u["ended"] = u.end_event.fillna("no play-ending event")
    none = u[u.pass_result.isna()]; assert not none.play_description.str.contains(r"\bpass\b|sacked|scrambles", case=False).any(); u["throw"] = (u.pass_fi - u.snap_fi).astype(float); at = np.searchsorted(u.unit_id.to_numpy(), t.id.to_numpy()); U = u.iloc[at].reset_index(drop=True); assert (U.unit_id.to_numpy() == t.id.to_numpy()).all() and (U.pos_group.to_numpy() == t.g.to_numpy()).all()
    # ---- frames
    P = pd.read_parquet(out_dir(cfg, "data") / "path_segments.parquet", columns=["method", "level", "id", "i0", "i1", "yd"], filters=[("method", "==", S5.M), ("level", "==", S5.L)]); h = P.assign(h=P.yd / (P.i1 - P.i0)).drop_duplicates("id").set_index("id").h.reindex(t.id).to_numpy(); y0, y1 = t.i0.to_numpy() * h, t.i1.to_numpy() * h; assert np.allclose(y1 - y0, t.yd) and t.id.is_monotonic_increasing
    trs = data.game_trajectories(u[u.unit_id.isin(t.id)].drop(columns=["throw"]), cfg, pre_snap=True); assert_dev(trs); trs = {q["id"]: q for q in trs}; v = np.unique(t.id); e = np.searchsorted(t.id.to_numpy(), np.r_[v, v[-1] + 1])
    with Pool(workers) as pool:
        r = np.concatenate(pool.map(w_times, [(trs[i], y0[e[k]:e[k + 1]], y1[e[k]:e[k + 1]]) for k, i in enumerate(v)], chunksize=50))
    a, b, still = r.T; throw = U.throw.to_numpy(); tg = throw_group(a, b, throw); q = pd.DataFrame({"id": t.id, "i0": t.i0, "i1": t.i1, "type": t.type, "tiny": t.tiny, "pos_group": t.g, "yd": t.yd, "start_frame": a, "end_frame": b, "frames": b - a, "still_frames": still, "moving_frames": b - a - still, "throw_frame": throw, "throw": tg,
                      "route": U.route_ran, "coverage_assignment": U.coverage_assignment_at_snap, "team_coverage": U.team_coverage_type, "pass_result": U.pass_result, "ended": U.ended}); assert (q.moving_frames > -1e-6).all(); q.to_parquet(od / "segment_plays.parquet", index=False)
    # ---- frames and when
    tiny, big = np.flatnonzero(t.tiny), np.flatnonzero(~t.tiny); yd = t.yd.to_numpy(); pos = t.g.to_numpy().astype(str); w, nm = match_weights(yd, tiny, big); assert nm == len(tiny); player = pd.factorize(U.nfl_id)[0]; pl = np.unique(player); rng = np.random.default_rng(0)
    cnt = np.r_[np.ones((1, player.max() + 1), int), [np.bincount(np.random.default_rng(i).choice(pl, len(pl)), minlength=player.max() + 1) for i in range(S5.BOOT)]]; W = S5.matches(yd, yd, tiny, big, False); used = int((w > 0).sum())
    ci = lambda d: "{:+.1f} ({:+.1f} to {:+.1f})".format(d[0], *np.nanquantile(d[1:], [.025, .975])); F = []
    for nm, x in (("frames, standing still included", b - a), ("standing-still frames", still), ("frames without standing still", b - a - still), ("starts, frames after the snap", a), ("ends, frames after the snap", b), ("length, yd", yd), ("has standing-still frames, %", 100. * (still > 0))):
        mt, mb, d = S5.compare(x, tiny, big, W, player, cnt); pc = nm.endswith("%"); g = lambda z, wt: "-" if pc else f"{wquantile(z, wt, [.5])[0]:.1f}"; one = np.ones
        F.append({"": nm, "tiny: average": mt, "tiny: middle": g(x[tiny], one(len(tiny))), "bigger, same length: average": mb, "bigger, same length: middle": g(x[big], w), "tiny - same length (95%)": ci(d), "all bigger: average": x[big].mean(), "all bigger: middle": g(x[big], one(len(big)))})
    n3 = pd.DataFrame({"": ["segments", "plays (clips)", "players"], **{c: [f"{len(i):,}", f"{t.id.iloc[i].nunique():,}", f"{len(np.unique(player[i])):,}"] for c, i in (("tiny", tiny), ("bigger, same length", big[w > 0]), ("all bigger", big))}})
    row = lambda lb, m: {"": lb, "tiny": int(m[tiny].sum()), "tiny %": 100 * m[tiny].mean(), "bigger, same length": int((m[big] & (w > 0)).sum()), "bigger, same length %": 100 * w[m[big]].sum(), "all bigger": int(m[big].sum()), "all bigger %": 100 * m[big].mean()}
    Th = pd.DataFrame([row(k, tg == k) for k in THROW]); fr = np.isfinite(throw); z = lambda m, i: 100 * m[i][fr[i]].mean(); Tw = pd.DataFrame([{"plays with a throw only": k, "tiny": int((tg[tiny] == k).sum()), "tiny %": z(tg == k, tiny), "bigger, same length %": 100 * w[(tg[big] == k)].sum() / w[fr[big]].sum(), "all bigger %": z(tg == k, big)} for k in THROW[:3]])
    bins = [0, 5, 10, 20, 30, 40, 60, np.inf]; Bn = pd.DataFrame([row(f"{lo} to {hi}" if np.isfinite(hi) else f"{lo} or more", (a >= lo) & (a < hi)) for lo, hi in zip(bins[:-1], bins[1:])])
    # ---- labels
    L, chance = {}, []
    for g, nm, c in (("WR", "route", "route_ran"), ("TE", "route", "route_ran"), ("DB", "coverage assignment at the snap", "coverage_assignment_at_snap"), ("DB", "team coverage", "team_coverage_type")):
        ti, bi, cl = tiny[pos[tiny] == g], big[pos[big] == g], u[u.pos_group == g][c].fillna("empty").to_numpy().astype(str); wp, m = match_weights(yd, ti, bi); L[g, nm], pr = labels(nm, U[c].fillna("empty").to_numpy().astype(str), cl, ti, bi, wp, np.ones(len(cl)), rng); chance.append({"position": g, "label": nm, "tiny segments": len(ti), "with a same-length match": m, "bigger, same length": int((wp > 0).sum()), "all bigger": len(bi), "plays": len(cl), "random draws this far off or more, %": pr})
    mix = pd.Series(pos[tiny]).value_counts(normalize=True); cw = (u.pos_group.map(mix).fillna(0) / u.pos_group.map(u.pos_group.value_counts())).to_numpy(float)
    for nm, c in (("result", "result"), ("how the clip ended", "ended")):
        L["all", nm], pr = labels(nm, U[c].to_numpy().astype(str), u[c].to_numpy().astype(str), tiny, big, w, cw, rng); chance.append({"position": "all", "label": nm, "tiny segments": len(tiny), "with a same-length match": len(tiny), "bigger, same length": used, "all bigger": len(big), "plays": len(u), "random draws this far off or more, %": pr})
    tb = lambda k: md(L[k], ".1f"); np_play = none.drop_duplicates(["game_id", "play_id"])
    R = [MARK[0], "## 5. When they happen, and on what plays", "", "Description only (added 2026-12-22). Frames and play labels were not used to make, change or name any type. One frame = 0.1 s. Bigger, same length = every tiny segment against the average of the bigger types' segments within 5% of its length, so its % is weighted and its count is the number of different segments used.", "", "<!-- PLAYS SUMMARY -->", "", md(n3), "",
         "### How long they take, and when", "", "From first reaching the segment's start to first reaching its end. A stop at the start of a segment counts in that segment. The first segment starts at the snap, so it includes any standing still before he moves.", "", md(pd.DataFrame(F), ".1f"), "", "Start of the segment, frames after the snap:", "", md(Bn, ".1f"), "", "### Before or after the throw", "", md(Th, ".1f"), "", md(Tw, ".1f"), "",
         "### Is it different from how common each label is?", "", f"Last column: how often {DRAWS:,} random draws of the same number of plays differ this much or more. Segments of one player or play are not fully independent, so read it loosely.", "", md(pd.DataFrame(chance), ".1f"), "",
         *(x for k, h in ((("WR", "route"), "WR: route"), (("TE", "route"), "TE: route"), (("DB", "coverage assignment at the snap"), "DB: coverage assignment at the snap"), (("DB", "team coverage"), "DB: team coverage")) for x in (f"### {h}", "", tb(k), "")),
         "### Pass or run, and how the play ended", "", f"**Almost every play in this data is a pass play, so pass against run can't be compared.** {len(none)} of the {len(u):,} clips ({len(np_play)} plays) have no pass result, and none of their descriptions mentions a pass, sack or scramble. Plays % uses the same mix of positions as the tiny segments.", "", tb(("all", "result")), "", "The event that ended the clip (paths stop there):", "", tb(("all", "how the clip ended")), "", "Every segment's frames and labels: segment_plays.parquet.", MARK[1]]
    f = od / "report.md"; f.write_text(insert(f.read_text(), "\n".join(R))); print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); run(load_config(), ap.parse_args().workers)
