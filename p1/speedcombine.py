"""Speed layer, combine check, parts 1 and 2: do the 121 types fit combine reps, and does the same drill give different players similar types? (LOG.md, 2026-12-23)
Nothing is made or changed here. Run speedcombine_grid and speedcombine_checks first.

    .venv/bin/python -m p1.speedcombine          -> out/reports/speed/combine/
"""
import time
from multiprocessing import Pool

from . import speedtypes_run as R  # first: it sets the thread limits

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from numba import njit
from scipy import sparse

from . import data, pathcut as C, pathcut_step6 as S6, pathcut_types as T, speedcombine_grid as G, speedfix as X, speedfull as W, speedtypes as Q, typesplit as TS
from .common import load_config, out_dir
from .fixedlen import assert_dev
from .fixedlen_an import group_weights
from .pathcut_step4 import HALVINGS, REPS
from .pathcut_step5 import ST
from .preprocess import smooth
from .speed import speed_accel
from .speed_explore import BLUE, INK2, ORANGE, POS, name, plt, save
from .speedhold_run import md

SIX, KINDS = [p for p in POS if p != "LB"], ("finished", "last", "no cuts")
YEARS = ("2023-24", G.LATER)
FRAMES, TOP, SIMILAR, BOOT, BOOT2 = .05, .05, 1.1, 300, 200
MEASURES = ("same type, %", "gap between types", "same type, closest match, %", "gap, closest match", "same number of segments, %")
MIX = ("both 2023-24", "both 2025", "one from each")
SHOW = ["position", "drill", "reps"]
f1, f2 = (lambda v: "-" if pd.isna(v) else f"{v:.1f}"), (lambda v: "-" if pd.isna(v) else f"{v:.2f}")


# ---------------------------------------------------------------- segments and fit
def w_game(t):
    """Speed and acceleration from the snap on, without and with the grid, and whether the play begins standing still."""
    k = t["k"] >= 0; f = lambda x, y: tuple(q[k].copy() for q in speed_accel(x, y)); r = C.still_runs(*smooth(t["x"][k], t["y"][k])[:2], ST); return f(t["x"], t["y"]), f(*G.on_grid(t["x"], t["y"], [20261226, int(t["id"])])), bool(r) and r[0][0] == 0


def segments(sa, cuts):
    """One row per segment, and its 40 scaled numbers. rep = position in the list."""
    rows, Z = [], []
    for i, ((s, a), c) in enumerate(zip(sa, cuts)):
        e = np.r_[0, c, len(s) - 1]; n = len(e) - 1; Z.append(Q.numbers(s, a, e[:-1], e[1:], np.full(n, s.max())) / Q.SCALE); rows += [(i, k, e[k], e[k + 1], s.max(), s[e[k]], s[e[k + 1]], "no cuts" if n == 1 else "last" if k == n - 1 else "finished") for k in range(n)]
    t = pd.DataFrame(rows, columns=["rep", "segment", "i0", "i1", "his_max", "start_speed", "end_speed", "kind"]); t["frames"] = t.i1 - t.i0; return t, np.concatenate(Z)


def fit_121(Z, A):
    i, j, g1, g2 = W.two_nearest(Z, A); gs, ga = Q.gaps(Z, A[i]); size = lambda v: np.abs(v[:, Q.N_PT:]).mean(1); return pd.DataFrame({"stronger": size(Z) > size(A[i]), "type": i + 1, "speed_gap_pct": gs * 10, "acceleration_gap": ga, "gap_together": g1, "second_type": j + 1, "second_gap_together": g2, "fits_121": Q.fits(gs, ga, W.LIMIT)})


def fit_halves(Z, nfl, sets):
    """Averages over the half-player sets a segment's own player did not help make."""
    n, S = np.zeros(len(Z), int), {k: np.zeros(len(Z)) for k in ("in", "over_speed", "over_acceleration", "gap_half")}
    for c, A, made in sets:
        ok = ~np.isin(nfl, made); lab, g, _ = Q.nearest(Z[ok], c); gs, ga = Q.gaps(Z[ok], A[lab]); n[ok] += 1
        for k, v in zip(S, (Q.fits(gs, ga, W.LIMIT), ~Q.fits(gs, 0 * ga, W.LIMIT), ~Q.fits(0 * gs, ga, W.LIMIT), g / W.LIMIT)):
            S[k][ok] += v
    assert (n > 0).all(); return pd.DataFrame({**{k: v / n for k, v in S.items()}, "sets": n})


def _init(q):
    global D
    D = q


def w_set(a):
    """One half-player set: types made exactly as in types_fixed."""
    r, inA, side = a; m = np.isin(D["player"], inA) == side; Z, g = D["Z"][m], D["g"][m]; S = Q.Slicer(Z, group_weights(g), 1 + r); S.full = Z; c, A = Q.make(S, group_weights(g), W.LIMIT, None, "both"); return c, A, np.unique(D["player"][m])


def match(a, b):
    """Sparse rows of a x rows of b: same position and kind, frames within 5% (or 1), his max within 5%."""
    R_, K = [], []
    for key in a[["g", "kind"]].drop_duplicates().itertuples(index=False):
        i, j = (np.flatnonzero((t.g == key.g) & (t.kind == key.kind)) for t in (a, b)); j = j[np.argsort(b.frames.to_numpy()[j], kind="stable")]; y, v = b.frames.to_numpy()[j], a.frames.to_numpy()[i]; d = np.maximum(1, FRAMES * v) + 1e-9; lo, hi = np.searchsorted(y, v - d), np.searchsorted(y, v + d, "right")
        r = np.repeat(i, hi - lo); c = j[np.concatenate([np.arange(p, q) for p, q in zip(lo, hi)] or [np.zeros(0, int)]).astype(int)]; k = np.abs(b.his_max.to_numpy()[c] / a.his_max.to_numpy()[r] - 1) <= TOP + 1e-9; R_.append(r[k]); K.append(c[k])
    R_, K = np.concatenate(R_), np.concatenate(K); return sparse.csr_matrix((np.ones(len(R_)), (R_, K)), shape=(len(a), len(b)))


# ---------------------------------------------------------------- same drill, same types
@njit(cache=True)
def pair_scores(off, typ, frames, gap, ratio):
    """Every two reps: first with first and so on (same type, gap), and the closest match in the other rep. NaN = nothing to compare. Same rules as path step 6."""
    n = len(off) - 1; S = np.full((n, n, 4), np.nan); ok = lambda i, j: ratio == 0 or max(frames[i], frames[j]) <= ratio * min(frames[i], frames[j]) + 1e-9
    for a in range(n):
        for b in range(a):
            e = d = 0.0; c = 0
            for k in range(min(off[a + 1] - off[a], off[b + 1] - off[b])):
                i, j = off[a] + k, off[b] + k
                if ok(i, j):
                    e += typ[i] == typ[j]; d += gap[typ[i], typ[j]]; c += 1
            if c:
                S[a, b, 0] = S[b, a, 0] = 100 * e / c; S[a, b, 1] = S[b, a, 1] = d / c
            e = d = 0.0; c = 0
            for u, w in ((a, b), (b, a)):
                for i in range(off[u], off[u + 1]):
                    best = np.inf; same = False
                    for j in range(off[w], off[w + 1]):
                        if ok(i, j):
                            best = min(best, gap[typ[i], typ[j]]); same = same or typ[i] == typ[j]
                    if best < np.inf:
                        d += best; e += same; c += 1
            if c:
                S[a, b, 2] = S[b, a, 2] = 100 * e / c; S[a, b, 3] = S[b, a, 3] = d / c
    return S


def total(S, a, b, w):
    """Sum of S and number of pairs a x b under every draw of players."""
    Z = S[np.ix_(a, b)]; ok = np.isfinite(Z); f = lambda V: ((w[:, a] @ V) * w[:, b]).sum(1); return f(np.where(ok, Z, 0.0)), f(ok.astype(float))


def _div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def drill_years(S, dr, late, w):
    """One drill at one position -> {mix of years: (same drill, other drills, pairs)}, chance always with the same mix of years. S is NaN for two reps of one player."""
    out = {}; I = [np.flatnonzero(dr & (late == k)) for k in (False, True)]; O = [np.flatnonzero(~dr & (late == k)) for k in (False, True)]
    for m, (y, z) in zip(MIX, ((0, 0), (1, 1), (0, 1))):
        s, n = total(S, I[y], I[z], w); o, k = total(S, I[y], O[z], w)
        if y != z:
            o2, k2 = total(S, I[z], O[y], w); o, k = o + o2, k + k2
        else:
            s, n = s / 2, n / 2
        out[m] = (_div(s, n), _div(o, k), n, s)
    n = np.stack([out[m][2] for m in MIX]); o = np.stack([out[m][1] for m in MIX]); use = (n > 0) & np.isfinite(o); out["all pairs"] = (_div(sum(np.where(use[i], out[m][3], 0) for i, m in enumerate(MIX)), (n * use).sum(0)), _div(np.where(use, n * np.nan_to_num(o), 0).sum(0), (n * use).sum(0)), n.sum(0), None); return out


def same_player(S, pl, late, w):
    """Among reps of players with 2 or more: pairs of one player against pairs of two players from the same years, weighted the same way. -> one player, two players, players used"""
    a, b, tot = 0.0, 0.0, 0.0; who = set()
    for y in (False, True):
        i = np.flatnonzero(late == y)
        if len(i) < 2:
            continue
        Z = S[np.ix_(i, i)]; p = pl[i]; u, v = np.triu_indices(len(i), 1); ok = np.isfinite(Z[u, v]); u, v = u[ok], v[ok]; one = p[u] == p[v]; who |= set(p[u[one]]); n1 = w[:, i][:, u[one]].sum(1); s1 = w[:, i][:, u[one]] @ Z[u, v][one]; w2 = w[:, i][:, u[~one]] * w[:, i][:, v[~one]]; m2 = _div(w2 @ Z[u, v][~one], w2.sum(1)); g = np.isfinite(m2); a = a + np.where(g, s1, 0); b = b + np.where(g, n1 * np.nan_to_num(m2), 0); tot = tot + np.where(g, n1, 0)
    return (_div(a, tot), _div(b, tot), len(who)) if who else (None, None, 0)


def w_part2(a):
    """One position: every drill, kind, length rule and measure."""
    head, p, r, c, gap, nrep, cnt = a; vc = r.drill.value_counts(); keep = sorted(x for x in vc.index if vc[x] >= S6.MIN_POS and nrep.get(x, 0) >= S6.MIN_REPS); r = r[r.drill.isin(keep)].reset_index(drop=True); at = pd.Series(np.arange(len(r)), index=r.rep); c = c[c.rep.isin(at.index)]; pl = r.p.to_numpy(); late = (r.years == YEARS[1]).to_numpy(); w = cnt[:, pl].astype(float); one = pl[:, None] == pl[None]; out = []
    for kind in KINDS:
        t = c[c.kind == kind].sort_values(["rep", "segment"]); off = np.r_[0, np.cumsum(np.bincount(at[t.rep].to_numpy(), minlength=len(r)))]
        for rule, ratio in (("any length", 0.0), ("similar length", SIMILAR)):
            S = pair_scores(off, t.type.to_numpy() - 1, t.frames.to_numpy(float), gap, ratio); sets = [(m, S[..., k]) for k, m in enumerate(MEASURES[:4])] if kind == "finished" else [(m, S[..., k]) for k, m in enumerate(MEASURES[:2])]
            if kind == "finished" and ratio == 0:
                n = r.cuts.to_numpy(); sets.append((MEASURES[4], np.where(np.eye(len(r), dtype=bool), np.nan, 100.0 * (n[:, None] == n[None]))))
            for m, V in sets:
                U = np.where(one, np.nan, V); has = np.isfinite(U).any(1)
                for x in keep:
                    dr = (r.drill == x).to_numpy(); y = drill_years(U, dr, late, w); each = min(int((has & dr & (late == k)).sum()) for k in (False, True)); i = np.flatnonzero(dr); two = pd.Series(pl[i]).duplicated(keep=False).to_numpy(); q = i[two]; b1, b2, who = same_player(V[np.ix_(q, q)], pl[q], late[q], w[:, q]) if len(q) > 1 else (None, None, 0)
                    for mix, (s, o, k, _) in y.items():
                        out.append({"data": head, "position": p, "drill": x, "reps": len(i), "kind": kind, "length": rule, "measure": m, "pairs from": mix, "used": bool((has & dr).sum() >= S6.MIN_POS if mix == "all pairs" else each >= S6.MIN_POS), "pairs": int(k[0]), "same": s, "other": o})
                    out.append({"data": head, "position": p, "drill": x, "reps": len(q), "kind": kind, "length": rule, "measure": m, "pairs from": "one player against two", "used": who >= S6.MIN_POS, "pairs": who, "same": b1, "other": b2})
    return out


def averages(R2):
    """Drills equal inside a position, positions equal."""
    rows = []
    for key, t in R2[R2.used].groupby(["data", "kind", "length", "measure", "pairs from"], sort=False):
        a, b, d, n = [], [], [], []
        for _, q in t.groupby("position"):
            s, o = np.stack(q.same), np.stack(q.other); ok = np.isfinite(s[:, 0] - o[:, 0]); s, o = s[ok], o[ok]
            if not ok.any():
                continue
            n.append(len(s)); a.append(np.nanmean(s[:, 0])); b.append(np.nanmean(o[:, 0])); d.append(np.nanmean(s - o, 0))
        d = np.nanmean(np.stack(d), 0); rows.append({**dict(zip(["data", "kind", "length", "measure", "pairs from"], key)), "drills": sum(n), "positions": len(n), "same": np.mean(a), "other": np.mean(b), "d": d[0], "lo": np.nanquantile(d[1:], .025), "hi": np.nanquantile(d[1:], .975)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- drawings
def draw_drills(a):
    pages, f = a
    with PdfPages(f) as pdf:
        for head, reps in pages:
            fig, ax = plt.subplots(4, 3, figsize=(17, 11), height_ratios=(1.2, 1) * 2); fig.set_layout_engine("none"); fig.subplots_adjust(left=.05, right=.985, top=.9, bottom=.05, hspace=.38, wspace=.13); [x.axis("off") for x in ax.ravel()]
            for j, (t, s, v, seg) in enumerate(reps):
                q, k = 2 * (j // 3), j % 3
                for r, y in enumerate((s, v)):
                    x = ax[q + r, k]; x.axis("on")
                    for m, (i0, i1, lab, fit, last) in enumerate(seg):
                        x.plot(np.arange(i0, i1 + 1), y[i0:i1 + 1], color=INK2 if last else (BLUE, "#0d366b")[m % 2], lw=2, ls=(0, (4, 1.5)) if last else "-")
                        if i0:
                            x.axvline(i0, color=ORANGE, lw=1.3)
                        if not r:
                            x.annotate(f"{lab}{'*' if last else ''}{'' if fit else 'x'}", ((i0 + i1) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, 3 + 9 * (m % 2 if len(seg) > 7 else 0)), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", annotation_clip=False)
                ax[q, k].set_ylim(0, s.max() * 1.08); ax[q + 1, k].axhline(0, color=INK2, lw=.7); ax[q, k].set_title(t, loc="left", fontsize=9, pad=26); ax[q, k].set_ylabel("speed, yd/s"); ax[q + 1, k].set_ylabel("accel., yd/s²")
            fig.suptitle(head + "\nOrange = cut. Number = type. * and dashed = last segment, or a rep with no cuts. x = over a limit. Frames since the rep's first frame", fontsize=11); pdf.savefig(fig); plt.close(fig)


def draw_worst(a):
    items, head, f = a; fig, ax = plt.subplots(12, 4, figsize=(19, 34), layout="constrained", height_ratios=(1.2, 1) * 6); u = np.linspace(0, 1, Q.N_PT)
    for j, (t, s, v, i0, i1, m) in enumerate(items):
        q, k = 2 * (j // 4), j % 4; fr = np.arange(len(s))
        for x, y, z in ((ax[q, k], 100 * s / s.max(), m[:Q.N_PT]), (ax[q + 1, k], v, m[Q.N_PT:])):
            x.plot(fr, y, color="#a9a8a2", lw=1.3); x.plot(fr[i0:i1 + 1], y[i0:i1 + 1], color=BLUE, lw=2.5); x.plot(i0 + u * (i1 - i0), z, color=ORANGE, lw=2.2, ls=(0, (4, 2)))
        ax[q, k].set_ylim(0, 105); ax[q + 1, k].axhline(0, color=INK2, lw=.7); ax[q, k].set_title(t, loc="left", fontsize=9); ax[q, k].set_ylabel("speed, % of max"); ax[q + 1, k].set_ylabel("accel., yd/s²")
    fig.suptitle(head + "\nBlue = the segment, gray = the rest of the rep, orange = the type's average. Frames since the rep's first frame", fontsize=13); save(fig, f, 62)


# ---------------------------------------------------------------- run
def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "combine"); fx = od.parent / "types_fixed"
    z = np.load(fx / "average_curves.npz"); A = z[z.files[0]] / Q.SCALE; nt = len(A); assert nt == 121; gp = pd.read_csv(fx / "gaps_between_types.csv"); gap = np.zeros((nt, nt)); gap[gp.type_a - 1, gp.type_b - 1] = gap[gp.type_b - 1, gp.type_a - 1] = gp.gap_together
    # ---- games: exactly the saved segments and types
    saved = pd.read_parquet(fx / "segment_types.parquet"); ids = np.sort(saved.play.unique()); u = data.game_units(cfg).set_index("unit_id").reindex(ids); tr = data.game_trajectories(u.reset_index(), cfg, pre_snap=True); assert_dev(tr); assert [t["id"] for t in tr] == ids.tolist()
    with Pool(9) as pool:
        out = pool.map(w_game, [{k: t[k] for k in ("id", "k", "x", "y")} for t in tr], chunksize=300)
    gs_, gg, gst = [o[0] for o in out], [o[1] for o in out], np.array([o[2] for o in out]); say("games read")
    def games(sa):
        t, Z = segments(sa, [X.cut(s) for s, _ in sa]); i = t.rep.to_numpy(); return t.assign(nfl=u.nfl_id.to_numpy()[i].astype(int), g=u.pos_group.to_numpy()[i].astype(str)), Z
    g, Zg = games(gs_); g = pd.concat([g, fit_121(Zg, A)], axis=1); ok = (len(g) == len(saved) and np.array_equal(ids[g.rep], saved.play) and np.array_equal(g.i0, saved.start) and np.array_equal(g.i1, saved.end) and np.array_equal(g.type, saved.type) and np.array_equal(g.second_type, saved.second_type) and np.allclose(g.gap_together, saved.gap_together, atol=1e-6)); assert ok, "the games do not give the saved types"
    g2, Zg2 = games(gg); g2 = pd.concat([g2, fit_121(Zg2, A)], axis=1); g["starts_still"] = gst[g.rep]; say("games give the saved types")
    # ---- combine
    r, rt, sa, cuts = G.reps_ready(cfg); fact = pd.read_parquet(od / "reps.parquet").set_index("rep_id").loc[r.rep_id]; r["rep"] = np.arange(len(r)); r["marked"], r["starts_still"] = fact.marked.to_numpy(), fact.starts_still.to_numpy()
    def combine(sa, cuts, rr):
        t, Z = segments(sa, cuts); q = rr.iloc[t.rep].reset_index(drop=True); t["rep"] = q.rep; t = t.assign(rep_id=q.rep_id, nfl=q.nfl_id.astype(int), g=q.pos_group, drill=q.drill, year=q.draft_year, years=q.years, marked=q.marked, starts_still=q.starts_still); return pd.concat([t, fit_121(Z, A)], axis=1), Z
    c, Zc = combine(sa, cuts, r); at = np.flatnonzero(r.years == YEARS[1]); sa25 = [speed_accel(*G.on_grid(rt[i]["x"], rt[i]["y"], [20261226, int(r.rep_id[i])])) for i in at]; cut25 = [X.cut(s) for s, _ in sa25]; c25, Z25 = combine(sa25, cut25, r.iloc[at].reset_index(drop=True)); jump = [W.jumps(t["x"], t["y"], t["s"]) for t in rt]; c["position_jump"] = [bool(jump[i][max(a - 2, 0):b + 3].any()) for i, a, b in zip(c.rep, c.i0, c.i1)]
    # ---- half-player types, made again
    player = pd.factorize(u.nfl_id)[0]; ug_ = u.pos_group.to_numpy().astype(str); up, on = np.unique(player, return_index=True); q6 = ug_[on] != "LB"; rng = np.random.default_rng(4); half = [up[q6][TS.halves(up[q6], ug_[on][q6], rng)] for _ in range(HALVINGS)][:REPS]; nfl_of = u.nfl_id.to_numpy()[on].astype(int); m = ((g.kind == "finished") & (g.g != "LB")).to_numpy()
    with Pool(10, initializer=_init, initargs=({"Z": Zg[m], "player": player[g.rep[m]], "g": g.g.to_numpy()[m]},)) as pool:
        H = pool.map(w_set, [(k, h, s) for k, h in enumerate(half) for s in (True, False)], chunksize=1)
    sets = [(a, b, nfl_of[p]) for a, b, p in H]; nh = [len(a) for a, _, _ in sets]
    for t, Z in ((c, Zc), (g, Zg), (g2, Zg2), (c25, Z25)):
        t[["in", "over_speed", "over_acceleration", "gap_half", "sets"]] = fit_halves(Z, t.nfl.to_numpy(), sets).to_numpy()
    six = lambda v, t: float(np.mean([v[(t.g == p).to_numpy()].mean() for p in SIX])); gm = g[m]; other = 100 * six(gm["in"].to_numpy(), gm); lab = [Q.nearest(Zg[m], s[0])[0] for s in sets]; pair = np.mean([np.mean([T.together(lab[2 * k][(gm.g == p).to_numpy()], lab[2 * k + 1][(gm.g == p).to_numpy()])[0] for p in SIX]) for k in range(REPS)]); again = f"{np.mean(nh):.0f} types per half ({min(nh)} to {max(nh)}), {other:.1f}% of the other half's segments fit, match {pair:.2f}"; assert again == "116 types per half (104 to 138), 97.7% of the other half's segments fit, match 0.56", again
    say(f"half-player types: {again}")
    # ---- players drawn again, matches with games
    pu = np.unique(np.r_[c.nfl, g.nfl]); rng = np.random.default_rng(0); cnt = np.vstack([np.ones(len(pu), int), [np.bincount(rng.integers(len(pu), size=len(pu)), minlength=len(pu)) for _ in range(BOOT)]]); r["p"] = np.searchsorted(pu, r.nfl_id.to_numpy().astype(int))
    for t in (c, g, g2, c25):
        t["p"] = np.searchsorted(pu, t.nfl)
    M = match(c, g); E = S6.matched(M, {"in": g["in"].to_numpy(float)}, g.p.to_numpy(), cnt)["in"]; Eg = S6.matched(match(c, g2), {"in": g2["in"].to_numpy(float)}, g2.p.to_numpy(), cnt)["in"]; say("matched with games"); not_lb = (c.g != "LB").to_numpy(); ga = g[g.g != "LB"]
    ci = lambda t: S6.ci(100 * S6.mean_ci(t["in"].to_numpy(float), t.p.to_numpy(), cnt), ".1f")
    def row(head, m, E=E):
        t = c[m]; o = {**head, "segments": len(t), "players": t.nfl.nunique(), "fit, % (95%)": ci(t) if len(t) else "-", "with a game match": 0, "their fit, %": "-", "matched games, %": "-", "difference (95%)": "-"}
        if len(t) and np.isfinite(E[m][:, 0]).any():
            a, b, d, k = S6.against(t["in"].to_numpy(float), E[m], t.p.to_numpy(), cnt); o |= {"with a game match": k, "their fit, %": f1(100 * a), "matched games, %": f1(100 * b), "difference (95%)": S6.ci(100 * d)}
        return o
    kk = {k: (c.kind == k).to_numpy() & not_lb for k in KINDS}; TB = {}; each = lambda col, vals, extra=True: pd.DataFrame([row({"segments that are": k, "": n}, kk[k] & (c[col] == v).to_numpy() & extra) for k in KINDS for n, v in vals])
    TB["all"] = pd.DataFrame([{**row({"segments that are": k}, kk[k]), "games, all, %": f1(100 * ga["in"][ga.kind == k].mean()), "over the speed limit, %": f1(100 * c.over_speed[kk[k]].mean()), "over the acceleration limit, %": f1(100 * c.over_acceleration[kk[k]].mean()), "fit with the 121, %": f1(100 * c.fits_121[kk[k]].mean()), "games with the 121, %": f1(100 * ga.fits_121[ga.kind == k].mean())} for k in KINDS] + [row({"segments that are": f"LB, {k}"}, ((c.g == "LB") & (c.kind == k)).to_numpy()) for k in KINDS]).fillna("-")
    TB["position"] = each("g", [(p, p) for p in SIX]); TB["years"] = each("years", [(y, y) for y in YEARS]); TB["marked"] = pd.DataFrame([row({"segments that are": k, "": n}, kk[k] & q) for k in KINDS for n, q in (("all reps", True), ("without marked reps", ~c.marked.to_numpy()), ("only marked reps", c.marked.to_numpy()))])
    first = (c.segment == 0).to_numpy(); st = c.starts_still.to_numpy(); TB["starts"] = pd.DataFrame([row({"segments that are": n, "the rep begins": b}, kk[k] & first & (st == s)) for n, k in (("first and finished", "finished"), ("reps with no cuts", "no cuts")) for b, s in (("standing still", True), ("moving", False))]); games_ = set(g.nfl); mine = c.nfl.isin(games_).to_numpy(); TB["players"] = pd.DataFrame([row({"segments that are": k, "players who are": n}, kk[k] & q) for k in KINDS for n, q in (("also in the games", mine), ("only in the combine", ~mine))])
    val = lambda t, k: f1(100 * t["in"][(t.kind == k) & (t.g != "LB")].mean()); y25 = (c.years == YEARS[1]).to_numpy(); TB["grid"] = pd.DataFrame([{"segments that are": k, "games, %": val(g, k), "games put on the grid, %": val(g2, k), "2025 reps, %": val(c[y25], k), "2025 reps put on the grid, %": val(c25, k), "2023-24 reps (on the grid), %": val(c[~y25], k), "2023-24 minus matched games": row({}, kk[k] & ~y25)["difference (95%)"], "2023-24 minus matched games put on the grid": row({}, kk[k] & ~y25, Eg)["difference (95%)"]} for k in KINDS])
    nrep = r[r.pos_group != "LB"].drill.value_counts(); dr = pd.DataFrame([row({"drill": d, "kind": k, "reps": int(nrep[d])}, kk[k] & (c.drill == d).to_numpy()) for k in KINDS for d in nrep.index if (kk[k] & (c.drill == d).to_numpy()).any()]); dp = pd.DataFrame([row({"drill": d, "position": p, "kind": k}, q) for k in KINDS for (d, p) in c[not_lb][["drill", "g"]].drop_duplicates().sort_values(["drill", "g"]).itertuples(index=False) if (q := kk[k] & ((c.drill == d) & (c.g == p)).to_numpy()).any()]); dp.to_csv(od / "fit_by_drill_and_position.csv", index=False); num = lambda s: s.str.split(" ").str[0].astype(float); by = lambda k: (q := dr[dr.kind == k]).iloc[np.argsort(num(q["fit, % (95%)"]), kind="stable")].drop(columns="kind")
    TB["drill"], TB["drill_last"] = by("finished"), by("last"); nc = pd.DataFrame([{"drill": d, "reps": n, "no cuts, %": f1(100 * (r.cuts[(r.drill == d) & (r.pos_group != "LB")] == 0).mean())} for d, n in nrep.items()]); TB["drill_none"] = nc[nc["no cuts, %"].astype(float) > 0].merge(by("no cuts").drop(columns="reps"), on="drill").sort_values("no cuts, %", key=lambda s: s.astype(float), ascending=False)
    bad = lambda t: t["in"] < .5; q4 = c[kk["finished"]]; d4 = [d for d in dr[dr.kind == "finished"].drill if nrep[d] >= S6.MIN_REPS and q4["in"][q4.drill == d].mean() < .75]; i4 = q4.drill.isin(d4); lows = f"{len(d4)} drills with {S6.MIN_REPS} or more reps fit under 75% ({', '.join(d4)}). They hold {100 * i4.mean():.0f}% of finished segments and {100 * bad(q4[i4]).sum() / bad(q4).sum():.0f}% of the misfits. Fit without them: {100 * q4['in'][~i4].mean():.1f}%."; mid = lambda s: float(s.median()) if len(s) else np.nan; TB["misfits"] = pd.DataFrame([{"": n, "misfits": len(t := q[bad(q)]), "of all, %": f1(100 * len(t) / len(q)), "over speed only, %": f1(100 * ((t.over_speed >= .5) & (t.over_acceleration < .5)).mean()), "over acceleration only, %": f1(100 * ((t.over_speed < .5) & (t.over_acceleration >= .5)).mean()), "over both, %": f1(100 * ((t.over_speed >= .5) & (t.over_acceleration >= .5)).mean()), "over acceleration: stronger than the type's average, %": f1(100 * (o := t[t.over_acceleration >= .5]).stronger.mean()), "over acceleration: ends faster than it starts, %": f1(100 * (o.end_speed > o.start_speed).mean()), "middle frames": f"{mid(t.frames):.0f}", "middle frames, those that fit": f"{mid(q[~bad(q)].frames):.0f}", "middle max, yd/s": f1(mid(t.his_max)), "middle max, those that fit": f1(mid(q[~bad(q)].his_max)), "with a position jump, %": f1(100 * t.position_jump.mean()) if "position_jump" in t else "-"} for n, q in [(f"combine, {k}", c[kk[k]]) for k in KINDS] + [(f"games, {k}", ga[ga.kind == k]) for k in KINDS]]); say("fit tables")
    # ---- types used
    cf, gf = c[kk["finished"]], ga[ga.kind == "finished"]; mix = cf.g.value_counts(normalize=True); wt = (gf.g.map(mix) / gf.g.map(gf.g.value_counts())).to_numpy(float); Mf = match(cf, gf); nW = np.asarray(Mf.sum(1)).ravel(); wl = np.asarray((sparse.diags(np.where(nW > 0, 1 / np.maximum(nW, 1), 0)) @ Mf).sum(0)).ravel() / (nW > 0).sum(); bc = lambda t, w=None: np.bincount(t.type.to_numpy() - 1, w, minlength=nt); inc = np.array([np.bincount(cf.p, cf.type == t, minlength=len(pu)) for t in range(1, nt + 1)]); ing = np.array([np.bincount(gf.p, wt * (gf.type == t), minlength=len(pu)) for t in range(1, nt + 1)]); a_ = cnt @ inc.T; b_ = cnt @ ing.T; dif = 100 * (a_ / a_.sum(1)[:, None] - b_ / b_.sum(1)[:, None])
    U = pd.DataFrame({"type": np.arange(1, nt + 1), "combine segments": bc(cf), "combine, %": 100 * bc(cf) / len(cf), "games, same positions, %": 100 * bc(gf, wt), "games, matched, %": 100 * bc(gf, wl), "difference (95%)": [S6.ci(dif[:, k], "+.2f") for k in range(nt)], "combine players": cf.groupby("type").nfl.nunique().reindex(range(1, nt + 1), fill_value=0).to_numpy(), "most common drills": ["; ".join(f"{a} {b}" for a, b in cf.drill[cf.type == t].value_counts().head(3).items()) for t in range(1, nt + 1)], "last segments": bc(c[kk["last"]]), "reps with no cuts": bc(c[kk["no cuts"]]), "game segments": bc(gf), "d": dif[0]})
    U.drop(columns="d").to_csv(od / "types_used.csv", index=False, float_format="%.3f"); few = pd.read_csv(fx / "types.csv").players.to_numpy() < 10; rng = np.random.default_rng(0); un = [nt - len(np.unique(rng.choice(gf.type, len(cf), p=wt / wt.sum()))) for _ in range(200)]; zero = bc(cf) == 0; h90 = lambda v: int((np.cumsum(np.sort(v)[::-1]) / v.sum() < .9).sum() + 1); used = f"Types with no finished combine segment: {zero.sum()} of {nt} ({(zero & few).sum()} of them have under 10 players in games). As many random game segments at the same positions would leave {np.mean(un):.0f} ({np.quantile(un, .025):.0f} to {np.quantile(un, .975):.0f}). Types that hold 90%: {h90(bc(cf))} in the combine, {h90(bc(gf, wt))} in games at the same positions."; fmt = lambda t: t.drop(columns=["d", "last segments", "reps with no cuts", "game segments"]).assign(**{k: t[k].map(f2) for k in ("combine, %", "games, same positions, %", "games, matched, %")}); TB["more"], TB["less"] = fmt(U.sort_values("d", ascending=False).head(12)), fmt(U.sort_values("d").head(12)).drop(columns="most common drills")
    never = ", ".join(map(str, U.type[zero & (bc(gf) > 0)])); keepc = ["rep_id", "nfl", "g", "year", "drill", "kind", "segment", "i0", "i1", "frames", "his_max", "start_speed", "end_speed", "type", "speed_gap_pct", "acceleration_gap", "gap_together", "fits_121", "second_type", "second_gap_together", "in", "over_speed", "over_acceleration", "sets", "starts_still", "marked", "position_jump"]
    c[keepc].rename(columns={"nfl": "nfl_id", "g": "position", "i0": "start", "i1": "end", "in": "share_of_half_sets_that_fit", "over_speed": "share_over_speed", "over_acceleration": "share_over_acceleration", "sets": "half_sets_used", "marked": "rep_has_constant_stretch"}).assign(segment=c.segment + 1).to_parquet(od / "combine_segments.parquet", index=False); say("types used")
    # ---- part 2
    r2 = r[r.pos_group != "LB"]; on = pd.concat([c[~y25], c25], ignore_index=True); r25 = r2.copy(); r25.loc[r25.years == YEARS[1], "cuts"] = pd.Series([len(q) for q in cut25], index=at).reindex(r25.index[r25.years == YEARS[1]]).to_numpy(); jobs = []
    for head, rr, cc in (("all reps", r2, c), ("without marked reps", r2[~r2.marked], c[~c.marked]), ("2025 put on the grid", r25, on)):
        jobs += [(head, p, rr[rr.pos_group == p][["rep", "drill", "p", "years", "cuts"]], cc[cc.g == p][["rep", "segment", "type", "frames", "kind"]], gap, rr.drill.value_counts().to_dict(), cnt[:BOOT2 + 1]) for p in SIX]
    with Pool(9) as pool:
        P2 = pd.DataFrame([x for y in pool.map(w_part2, jobs, chunksize=1) for x in y])
    AV = averages(P2); csv = P2[P2.same.notna()].copy(); d_ = [s - o for s, o in zip(csv.same, csv.other)]; csv["difference"], csv["low"], csv["high"] = [d[0] for d in d_], [np.nanquantile(d[1:], .025) if np.isfinite(d[1:]).any() else np.nan for d in d_], [np.nanquantile(d[1:], .975) if np.isfinite(d[1:]).any() else np.nan for d in d_]; csv["same"], csv["other"] = csv.same.map(lambda v: v[0]), csv.other.map(lambda v: v[0]); csv.to_csv(od / "same_drill.csv", index=False, float_format="%.4f"); AV.to_csv(od / "same_drill_averages.csv", index=False, float_format="%.4f"); say("part 2")
    order = {k: i for i, k in enumerate((*MIX, "all pairs"))}; res = lambda x: (lambda f, s: f"{f(x.d) if s else f(x.d)} ({f(x.lo)} to {f(x.hi)})")((lambda v: f"{v:+.2f}") if "gap" in x.measure else (lambda v: f"{v:+.1f}"), 1); fm = lambda m: f2 if "gap" in m else f1
    def part(data_, kind=None, length=None, frm=None, cols=("kind", "length", "measure")):
        t = AV[(AV.data == data_)]; t = t[t["pairs from"].isin([frm] if frm else order)]; t = t[(t.kind == kind) if kind else True] if kind else t; t = t[t.length == length] if length else t; return pd.DataFrame([{**{k: getattr(x, k) if k != "from" else getattr(x, "_4") for k in cols}, "drills": x.drills, "same drill": fm(x.measure)(x.same), "other drills": fm(x.measure)(x.other), "difference (95%)": res(x)} for x in t.rename(columns={"pairs from": "frm"}).itertuples()])
    def mixes(kind, length):
        t = AV[(AV.data == "all reps") & (AV.kind == kind) & (AV.length == length) & AV["pairs from"].isin(order)].sort_values("pairs from", key=lambda s: s.map(order), kind="stable"); t = t.assign(o=t.measure.map(list(MEASURES).index)).sort_values(["o"], kind="stable"); return pd.DataFrame([{"measure": x["measure"], "pairs from": x["pairs from"], "drills": x["drills"], "same drill": fm(x["measure"])(x["same"]), "other drills": fm(x["measure"])(x["other"]), "difference (95%)": res(x)} for _, x in t.iterrows()])
    side = []
    for kind, length, meas in AV[["kind", "length", "measure"]].drop_duplicates().itertuples(index=False):
        o = {"segments": kind, "length": length, "measure": meas}
        for h in ("all reps", "without marked reps", "2025 put on the grid"):
            t = AV[(AV.data == h) & (AV.kind == kind) & (AV.length == length) & (AV.measure == meas) & (AV["pairs from"] == "one from each")]; o[h] = f"{fm(meas)(t.same.iloc[0])} / {fm(meas)(t.other.iloc[0])}, {res(t.iloc[0])}" if len(t) else "-"
        side.append(o)
    one = pd.DataFrame([{"segments": x["kind"], "length": x["length"], "measure": x["measure"], "drills": x["drills"], "positions": x["positions"], "one player": fm(x["measure"])(x["same"]), "two players": fm(x["measure"])(x["other"]), "difference (95%)": res(x)} for _, x in AV[(AV.data == "all reps") & (AV["pairs from"] == "one player against two")].iterrows()])
    pa = pd.read_csv(od.parent.parent / "path/step6/same_drill.csv"); pa = pa[pa.drill.str.startswith("ALL") & (pa["segments used"] == "finished")]; names = dict(zip(MEASURES, (*S6.METRICS, "same number of segments"))); PT = []
    for length, l2 in (("any length", "any length"), ("similar length", "within 10% length")):
        for m_ in MEASURES:
            q = pa[(pa["length rule"] == l2) & (pa.measure == names[m_])]; s = AV[(AV.data == "all reps") & (AV.kind == "finished") & (AV.length == length) & (AV.measure == m_)].set_index("pairs from")
            if len(q) and len(s):
                a, b = q["same drill"].mean(), q["other drills"].mean(); y, o_ = s.loc["all pairs"], s.loc["one from each"]; F = fm(m_); PT.append({"length": length, "measure": m_, "path: same / other drills": f"{a:.1f} / {b:.1f}" + ("% of length" if "gap" in m_ else ""), "path, same is x times other": f2(a / b), "speed, all pairs": f"{F(y.same)} / {F(y.other)}", "speed, all pairs, x times": f2(y.same / y.other), "speed, one from each": f"{F(o_.same)} / {F(o_.other)}", "speed, one from each, x times": f2(o_.same / o_.other)})
    D2 = csv[(csv.data == "all reps") & (csv.kind == "finished") & (csv.length == "any length") & csv.used]; dt = []
    for (p, d), t in D2.groupby(["position", "drill"]):
        o = {"position": p, "drill": d, "reps": int(t.reps.max())}
        for frm in ("one from each", "all pairs"):
            for m_ in (MEASURES[0], MEASURES[1], MEASURES[4]):
                q = t[(t["pairs from"] == frm) & (t.measure == m_)]; o[f"{frm}: {m_}"] = f"{fm(m_)(q.same.iloc[0])} / {fm(m_)(q.other.iloc[0])}" if len(q) else "-"
        q = t[(t["pairs from"] == "one from each") & (t.measure == MEASURES[1])]; o["one from each: gap, difference (95%)"] = f"{q.difference.iloc[0]:+.2f} ({q.low.iloc[0]:+.2f} to {q.high.iloc[0]:+.2f})" if len(q) else "-"; o["s"] = q.difference.iloc[0] if len(q) else 9; dt.append(o)
    dt = pd.DataFrame(dt).sort_values(["position", "s"]).drop(columns="s")
    # ---- drawings
    rng = np.random.default_rng(0); pages = []; rows_ = {k: t for k, t in c.groupby("rep")}
    for d in sorted(nrep.index):
        q = r2[r2.drill == d]; q = q.iloc[rng.permutation(len(q))].drop_duplicates("nfl_id").head(6); pages.append((f"{d}: {len(q)} random reps from different players", [(f"{name(x.pos_group)}, rep {x.rep_id}, {x.draft_year}", *sa[x.rep], [(a, b, t, f, l != "finished") for a, b, t, f, l in rows_[x.rep][["i0", "i1", "type", "fits_121", "kind"]].itertuples(index=False)]) for x in q.itertuples()]))
    worst = lambda m: c[m].sort_values("gap_together", ascending=False).drop_duplicates("rep").head(24); item = lambda t: [(f"{x.g}, {x.drill[:34]}\nrep {x.rep_id}, {x.year}, {x.kind}, type {x.type}. Gaps {x.speed_gap_pct:.1f}%, {x.acceleration_gap:.2f} yd/s²{', JUMP' if x.position_jump else ''}", *sa[x.rep], x.i0, x.i1, A[x.type - 1] * Q.SCALE) for x in t.itertuples()]; w1, w2 = worst(kk["finished"]), worst(kk["last"] | kk["no cuts"])
    with Pool(3) as pool:
        js = [pool.apply_async(draw_drills, ((pages, od / "drills.pdf"),)), pool.apply_async(draw_worst, ((item(w1), "The 24 finished combine segments farthest from their type", od / "worst_24.png"),)), pool.apply_async(draw_worst, ((item(w2), "The 24 last segments and reps with no cuts farthest from their type", od / "worst_24_last_and_no_cuts.png"),))]; [j.get() for j in js]
    say("drawings"); wt_ = lambda t: t[["g", "drill", "year", "kind", "frames", "his_max", "type", "speed_gap_pct", "acceleration_gap", "position_jump"]].rename(columns={"g": "position", "speed_gap_pct": "speed gap, %", "acceleration_gap": "accel. gap, yd/s²", "his_max": "his max"}).assign(**{"his max": t.his_max.map(f1), "speed gap, %": t.speed_gap_pct.map(f1), "accel. gap, yd/s²": t.acceleration_gap.map(f2)})
    nr = len(r2); S = lambda k: md(TB[k]); old = (od / "part0_grid.md").read_text().split("## Game plays on the 1/30-yd grid")[1].split("## Cuts per combine rep")[0].strip().replace("\n## ", "\n### ")
    O = ["# Speed layer: do the 121 types fit the combine, and does the same drill give similar types?", "", SUMMARY, "", "## How to read this", "", f"{nr:,} reps of {r2.nfl_id.nunique()} development players (LB, {r[r.pos_group == 'LB'].nfl_id.nunique()} players, shown apart), cut like the games. {int(kk['finished'].sum()):,} finished segments, {int(kk['last'].sum()):,} last segments, {int(kk['no cuts'].sum()):,} reps with no cuts. The three kinds are never mixed.", "",
         f"Fit = share within both limits, with the half-player types and only the sets the segment's own player didn't help make. The sets were made again and give the numbers of types_fixed: {again}. The game segments give exactly the saved types.", "", "Matched games = game segments of the same position and kind, within 5% of the frames (or 1 frame) and 5% of his max. 95% intervals draw players again. No pass mark, no recommendation. Settings: LOG.md, 2026-12-23.", "",
         "## Part 0: the grid", "", "More: [part0_grid.md](part0_grid.md).", "", old, "", "## Checks before the types", "", (od / "checks.md").read_text().strip(), "",
         "## Part 1: do the types fit?", "", S("all"), "", "**The grid's effect on fit**", "", S("grid"), "", "**2023-24 and 2025**", "", S("years"), "", "**With and without marked reps** (a constant stretch in the raw positions)", "", S("marked"), "", "**By position**", "", S("position"), "", "**How the rep begins**", "", S("starts"), "", "**Players who are only in the combine**", "", S("players"), "", "### By drill, finished segments", "", "Worst fit first. Drill and position together: fit_by_drill_and_position.csv.", "", S("drill"), "", "### By drill, last segments", "", S("drill_last"), "", "### By drill, reps with no cuts", "", "Drills without any are left out.", "", S("drill_none"), "",
         "### What doesn't fit", "", "Misfit = fits in under half of the sets used.", "", S("misfits"), "", "Stronger = the average size of the acceleration over the segment, up or down, is bigger than in the type's average.", "", lows, "", "The 24 worst finished segments ([drawing](worst_24.png)):", "", md(wt_(w1)), "", "The worst last segments and reps with no cuts: [drawing](worst_24_last_and_no_cuts.png).", "", "### Which types are used?", "", "Finished segments.", "", used, "", f"Never used in the combine but used in games: {never}.", "", "Used more in the combine than in games at the same positions:", "", S("more"), "", "Used less:", "", S("less"), "", "All types: types_used.csv.", "",
         "## Part 2: does the same drill give different players similar types?", "", f"Pairs of reps from two different players at the same position. Chance = pairs from different drills with the same mix of years. Drills equal, then positions equal. Drills with {S6.MIN_REPS} or more reps, {S6.MIN_POS} or more at the position and {S6.MIN_POS} or more with a segment to compare (for the three mixes: {S6.MIN_POS} or more in both year groups). A lower gap means more alike. Gap 1 = as far apart as one full limit.", "", "**One rep from each** (the result to trust most), and how it changes without marked reps and with the 2025 reps put on the grid. Same drill / other drills, difference (95%):", "", md(pd.DataFrame(side)), "", "**Finished segments, by years**", "", md(mixes("finished", "any length")), "", "Similar length:", "", md(mixes("finished", "similar length")), "", "**Last segments, by years**", "", md(mixes("last", "any length")), "", "Similar length:", "", md(mixes("last", "similar length")), "", "**Reps with no cuts, by years**", "", "Both reps have no cuts.", "", md(mixes("no cuts", "any length")), "", "Similar length:", "", md(mixes("no cuts", "similar length")), "",
         "### One player twice, against two players", "", f"Same drill and position. Both sides come from players who did it at least twice, and from the same years. Drills with {S6.MIN_POS} or more such players.", "", md(one), "", "### Next to the path layer", "", "Finished segments. Path numbers from step 6. Its gap is in % of length and ours in limits, so compare the x times columns. Path's chance pairs did not have the same mix of years.", "", md(pd.DataFrame(PT)), "", "### By drill", "", "Finished segments, any length. Same drill / other drills.", "", md(dt), "", "Everything: same_drill.csv.", "",
         "## Drawings and files", "", "- [drills.pdf](drills.pdf): 6 random reps per drill from different players. [12 random reps](random_reps.png)", "- [worst_24.png](worst_24.png), [worst_24_last_and_no_cuts.png](worst_24_last_and_no_cuts.png), [raw_steps.png](raw_steps.png)", "- combine_segments.parquet: every combine segment with its type, both gaps, second closest type and marks", "- fit_by_drill_and_position.csv, types_used.csv, same_drill.csv, same_drill_averages.csv, years_by_drill_position.csv, cuts_by_drill_position_year.csv, reps.parquet", ""]
    (od / "report.md").write_text("\n".join(O)); say("done")


SUMMARY = """**In short:** the types fit 89% of finished combine segments, against 97% of matched game segments. The misses are almost all in acceleration. The same drill gives different players clearly more similar types than chance, also when the two reps come from differently made data. Nothing was changed, and this is not a recommendation.

**The two checks**
- **The 2023-24 positions look rounded one by one.** Rounding each position of the 2025 reps gives almost the same picture (constant stretches in 11.5% of reps, against 10.0% in 2023 and 10.5% in 2024). Rounding the steps does not (52%). So Part 0 copied the right thing and was not run again. Constant stretches come from the rounding when speed is nearly steady. One difference is left: the line drill has fewer of them (20 to 21%) than the copy (32%).
- **370 reps are marked,** 7% of all. No 2025 rep is one of them. Leaving them out hardly changes any main result. In one of them, rep 756, he doesn't move at all for 52 steps, inside a long wait at the start.
- **2025 has 0.23 fewer cuts per rep at the same drill and position, and slightly fewer per second (0.37 against 0.38).** The 2025 reps are 2.2 frames shorter, and at the same rate that is only about 0.08 cuts. Putting 2025 on the grid shrinks the difference to 0.20. The rest is not explained. Fewer 2025 reps begin standing still (26 against 35%), but that hardly goes with the difference in cuts. His max and the speed at the end are about the same.

**Part 1: do the types fit?**
- **Finished segments: 89.2% fit.** Those with a game match: 89.5%, against 96.7% for the matched games.
- **The grid is not the reason.** 2025, which is on no grid, fits 90.1%, and 2023-24 88.8%. Putting games on the grid lowers their fit by 0.2 points, and 2025 by 0.9.
- **Acceleration is the limit they break:** 93% of finished misfits break only that one. In 88% of those over it, the acceleration is stronger than in the type's average.
- **Four drills fit only 71 to 74%:** TERYL_AUSTIN_DRILL_2, SHORT_SHUTTLE, THREE_CONE_DRILL and FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION. They hold 21% of finished segments and 54% of the misfits. Without them, 93.5% fit.
- **Last segments: 83.4% fit,** close to matched games overall, but not by position: DB 14 points higher, OL 19 lower.
- **Reps with no cuts: 90.2% fit,** but only 316 of 1,321 have a game match. The 40-yard dash has almost none.
- 16 of the 121 types are never used by a finished combine segment. 12 of those are types with under 10 players.
- Players who are only in the combine fit as well as the others.

**Part 2: same drill, same types?** (pairs with one rep from 2023-24 and one from 2025)
- **Finished segments: same type 23.5% of the time, against 5.8% for different drills.** The gap between their types is 1.34 against 2.36, where 1 is one full limit.
- **Length alone does not explain it.** At a similar length: 31.1 against 12.8%, gap 0.97 against 1.88.
- **Last segments** 31.3 against 7.6%, **reps with no cuts** 59.8 against 14.7%. The number of segments is the same 55.2% of the time, against 16.0%.
- **Pairs from the same years look more alike** (28% in 2023-24, 38% in 2025, against 23.5%). So part of the likeness inside a year group may come from how the data was made or how the drill was run that year.
- **It is not true for every drill.** Of 49 drill and position pairs, 41 are clearly closer than chance. OL SCREEN_DRILL and TE BLOCK_EXPLOSION are not closer at all.
- **The same player twice is hardly more alike than two players:** 29.3 against 27.0% for finished segments, which could be chance. The gap is slightly smaller (1.35 against 1.49). They have the same number of segments a little more often (64.9 against 61.1%), and reps with no cuts get the same type a little more often (79.3 against 74.9%).
- **Next to the path layer:** path gives the same type more often (31 against 9% by chance, speed 28 against 5% over all pairs). Compared with chance, speed is ahead (5.4 times against 3.4). There are 181 path types and 121 speed types, so read this loosely."""

if __name__ == "__main__":
    main()
