"""Path strategy step 4 (CLAUDE.md): turn segments into types. Types get numbers only; nothing is chosen here."""
import argparse
import os
import re
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import cutnoise, data, dip as DIP, pathcut_step3 as S3, pathcut_types as T, typesplit as TS  # noqa: E402
from .common import load_config, out_dir  # noqa: E402
from .fixedlen import assert_dev  # noqa: E402
from .fixedlen_an import BLUE, INK, INK2, ORANGE, SURF, _plt, group_weights, wquantile  # noqa: E402

METHODS, LEVELS, POS = S3.METHODS, S3.LEVELS, S3.POS
LIMITS = (0.02, 0.04)
HALVINGS, REPS, N_LAB, SHOWN, NEAR = 100, 5, 10, 40, (1.1, 1.25)
VARIANTS = ("method", "shuffled, same limit", "shuffled, same number", "A, same limit", "A, same number")
pct = lambda v: f"{100 * v:g}%"


# ---------------------------------------------------------------- workers
def _init(G):
    global _G
    _G = G


def fit_part(s, players=None):
    """Rows the types are made from: no last segments, no LB."""
    q = _G[s]; ok = ~q["last"] & (q["g"] != "LB"); return np.flatnonzero(ok if players is None else ok & np.isin(q["player"], players))


def w_test(a):
    """Part 1: one halving in both directions."""
    s, h, inA = a; q = _G[s]; i = fit_part(s); X, p, g = q["X"][i], q["player"][i], q["g"][i]; A = np.isin(p, inA); w = TS.group_weights(g); out = []
    for d, mask in enumerate((A, ~A)):
        t, memb = T.one_tree(X, w, p, g, mask, _G["table"], 2 * h + d); r = t.nodes[0]
        out.append((TS.splits_of(t, memb), len(TS.splits_of(t, memb, "possible")), r.get("p", np.nan), r.get("D", np.nan), t.m))
    return s, out


def w_types(a):
    """Part 2, all players: types of every requested (limit, number), and every segment and its noisy version sorted."""
    s, want = a; q = _G[s]; i = fit_part(s); S = T.Slicer(q["X"][i], group_weights(q["g"][i])); out = {}
    for limit, n in want:
        C = S.types(limit, n); lab, flip, g1, g2 = T.nearest(q["X"], C); N = q["N"]; ok = np.isfinite(N).all(1); z = np.full(len(N), -1); z[ok] = T.nearest(N[ok], C)[0]
        out[limit, n] = {"C": C, "lab": lab, "flip": flip, "g1": g1, "g2": g2, "noisy": z}
    return s, out


def w_halves(a):
    """Part 2, each half's players on their own: does the other half fit, and do both make the same types?"""
    s, r, inA, want = a; q = _G[s]; i = fit_part(s); X, g = q["X"][i], q["g"][i]; A = np.isin(q["player"][i], inA); S = [T.Slicer(X[m], group_weights(g[m]), seed=1 + r) for m in (A, ~A)]; out = {}
    for limit, n in want:
        C = [t.types(limit, k) for t, k in zip(S, n or (None, None))]; L = [T.nearest(X, c) for c in C]; hit = [x[2] <= limit for x in L]
        out[limit, n] = {"number": tuple(len(c) for c in C), "other": np.where(A, hit[1], hit[0]), "own": np.where(A, hit[0], hit[1]), "pair": np.mean([T.together(L[0][0][g == k], L[1][0][g == k]) for k in POS if (g == k).sum() > 1], 0)}
    return s, r, out


# ---------------------------------------------------------------- drawings
def draw_types(a):
    m, l, limit, C, show, total, share, f = a
    plt, _ = _plt(); n = C.shape[1] // 2; R = max(int(np.ceil(len(show) / 2)), 1); fig, axs = plt.subplots(R, 12, figsize=(24, 1.15 * R + 1.4), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for r, (k, w, ex) in enumerate(show):
        row = axs[r % R, 6 * (r // R): 6 * (r // R) + 6]; Y = [C[k]] + [np.r_[x[:n], x[n:] * (-1 if fl else 1)] for x, fl, *_ in ex]
        lo, hi = min(y[:n].min() for y in Y) - 0.05, max(y[:n].max() for y in Y) + 0.05; side = max(max(np.abs(y[n:]).max() for y in Y) * 1.15, 0.14)
        for c, y in enumerate(Y):
            ax = row[c]; ax.axis("on"); ax.plot(y[:n], y[n:], color=ORANGE if c == 0 else BLUE, lw=2.4 if c == 0 else 1.5); ax.plot(0, 0, "o", ms=5, mfc=SURF, mec=INK)
            ax.set_xlim(lo, hi); ax.set_ylim(-side, side); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"type {k + 1}: {100 * w:.1f}%" if c == 0 else f"{ex[c - 1][2]}, {ex[c - 1][3]:.1f} yd", fontsize=8, color=INK if c == 0 else INK2)
    fig.suptitle(f"{m}, {l}, limit {pct(limit)}: {total} types" + (f", the {len(show)} largest shown ({100 * share:.0f}% of segments)" if total > len(show) else "")
                 + "\nOrange = the type's average shape, blue = random segments from different players, all at the same size, mirrored ones flipped back. Slices of a continuous range.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / (1.15 * R + 1.4))); fig.savefig(f, dpi=65); plt.close(fig)


def draw_plays(a):
    l, limit, pages, f = a
    plt, _ = _plt(); from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(f) as pdf:
        for q, (g, i, P, cuts) in enumerate(pages):
            mid = (P.min(0) + P.max(0)) / 2; half = max(np.ptp(P, axis=0).max() / 2 * 1.15, 1.5); fig, axs = plt.subplots(1, 3, figsize=(18, 6.8))
            for ax, m in zip(axs, METHODS):
                for j, (u, w, k, last) in enumerate(cuts[m]):
                    c = (BLUE, "#0d366b")[j % 2]; ax.plot(*P[u:w + 1].T, color=c, lw=2.6, ls=":" if last else "-"); h = (u + w) // 2; d = P[min(h + 2, len(P) - 1)] - P[max(h - 2, 0)]; d = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-9)
                    ax.annotate(f"{k}{'*' if last else ''}", P[h], xytext=16 * d, textcoords="offset points", ha="center", va="center", fontsize=11, color=c, bbox=dict(fc=SURF, ec="none", pad=0.8, alpha=0.8)); ax.plot(*P[u], "o", color=ORANGE, ms=6, mec=SURF, zorder=4)
                ax.plot(*P[0], "o", mfc=SURF, mec=INK, ms=9, zorder=5); ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_aspect("equal"); ax.grid(color="#e1e0d9", lw=0.6); ax.set_title(m, fontsize=12)
            fig.suptitle(f"{l}, limit {pct(limit)}. {g}, play {q + 1} of {len(pages)}, id {i}.   Number = type (each method has its own numbers), dotted and * = last segment, white dot = start, orange dot = cut", fontsize=11, color=INK2)
            fig.tight_layout(); pdf.savefig(fig)
            if q == 1:
                fig.savefig(f.with_name(f.stem + "_example.png"), dpi=70)
            plt.close(fig)


# ---------------------------------------------------------------- tables
def sizes(t, seg):
    """seg: rows used to make the types, with lab and out (farther than the limit from its type). -> one row per type, and a summary."""
    w = group_weights(seg.g.to_numpy()); s = seg.assign(w=w); by = s.groupby("lab"); R = pd.DataFrame({"share %": 100 * by.w.sum(), "segments": by.size(), "players": by.player.nunique(), "plays": by.play.nunique()})
    R["largest player's share %"] = 100 * s.groupby(["lab", "player"]).size().groupby("lab").max() / R.segments
    R["outside the limit %"] = 100 * (s.w * s.out).groupby(s.lab).sum() / by.w.sum(); over = R["outside the limit %"] > 5
    pw = s.pivot_table(index="lab", columns="g", values="w", aggfunc="sum", fill_value=0.0).reindex(columns=POS, fill_value=0.0); pw = pw.div(pw.sum(axis=1), axis=0)
    for k in POS:
        R[f"{k} %"] = 100 * pw[k]
    for n, q in (("yd p10", .1), ("yd median", .5), ("yd p90", .9)):
        R[n] = by.yd.quantile(q)
    over = over.reindex(range(t), fill_value=False); R = R.reindex(range(t)); R[["share %", "segments", "players", "plays"]] = R[["share %", "segments", "players", "plays"]].fillna(0); sh = np.sort(R["share %"])[::-1] / 100; big = R[R.segments >= 20]; few = R.players < 10; r = R["yd p90"] / R["yd p10"]
    a = wquantile(s.yd.to_numpy(), w, [.1, .9])
    return R, {"types": t, "segments within the limit %": 100 * (1 - (s.w * s.out).sum() / w.sum()), "types over 5% outside": int(over.sum()), "segments in types over 5% outside %": R["share %"][over].sum(), "largest type %": 100 * sh[0], "types holding 90%": int(np.searchsorted(np.cumsum(sh), 0.9) + 1), "one-segment types": int((R.segments <= 1).sum()), "types under 10 players": int(few.sum()), "segments in those %": R["share %"][few].sum(),
               "types of 20+ segments": len(big), "of those, one player over half": int((big["largest player's share %"] > 50).sum()), "of those, one position over half": int((big[[f"{k} %" for k in POS]].max(axis=1) > 50).sum()),
               "length p90/p10 within a type": wquantile(r[seg.lab].to_numpy(), w, [.5])[0], "over all segments": a[1] / a[0]}


def md(t, f=".1f"):
    q = t.copy()
    for c in q:
        if q[c].dtype.kind == "f":
            q[c] = q[c].map(lambda v: "-" if not np.isfinite(v) else format(v, f))
        elif q[c].dtype.kind in "iu":
            q[c] = q[c].map("{:,}".format)
    return q.fillna("-").to_markdown(index=False, disable_numparse=True)


def check6(report):
    """The check 6 table of a saved report."""
    t = [x for x in report.read_text().split("### Check 6")[1].split("## Drawings")[0].splitlines() if x.startswith("|")]; c = lambda x: [v.strip() for v in x.strip("|").split("|")]
    return pd.DataFrame([c(x) for x in t[2:]], columns=c(t[0]))


def settle(Z, pilots, sizes=(1500, 4000, 8000)):
    """Types, and types holding 90% of segments, at every number of plays."""
    k = ["level", "limit", "method", "types of"]; v = ["types", "types holding 90%"]; W = Z[Z["types of"].isin(["method", "shuffled, same limit", "A, same limit"])][k + v].reset_index(drop=True); T4 = {"all": W}
    for n in sizes:
        o = check6(pilots / str(n) / "report.md")[k + v]; o[v] = o[v].apply(lambda c: c.str.replace(",", "").astype(int)); T4[f"{n:,}"] = W[k].merge(o, how="left", validate="1:1"); assert T4[f"{n:,}"].notna().all().all()
    names = [f"{n:,}" for n in sizes] + ["all"]; out = []
    for c, h in zip(v, ("All types", "Types holding 90% of segments")):
        R = W[k].copy()
        for n in names:
            R[f"{n} plays"] = T4[n][c]
        R["growth 8,000 to all %"] = 100 * (R["all plays"] / R["8,000 plays"] - 1); out += [f"### {h}, by number of plays", "", md(R), ""]
    return out


def match_pilot(t, X, C, ids, pilot, m, l, limit):
    """Sorts the same segments with this run's types and the pilot's, next to chance."""
    C0 = np.load(pilot / "average_shapes.npz")[f"{m}|{l}|{pct(limit)}"]; i = np.flatnonzero(~t["last"].to_numpy() & (t.g != "LB").to_numpy()); a, b = nearest_labels(X[i], C), nearest_labels(X[i], C0); g = t.g.to_numpy()[i]
    seen = np.isin(ids[t.play.to_numpy()[i]], pd.read_parquet(pilot / "segment_types.parquet", columns=["id"]).id.unique()); R = []
    for nm, w in (("all segments", np.ones(len(i), bool)), ("plays in the 8,000", seen), ("plays not in the 8,000", ~seen)):
        r = np.mean([T.together(a[w & (g == k)], b[w & (g == k)]) for k in POS if (w & (g == k)).sum() > 1], 0); R.append({"segments": nm, "number": int(w.sum()), "ARI": f"{r[0]:.2f}", "pairs kept together %": r[1], "by chance %": r[2]})
    return [f"### {m}, {l}, {pct(limit)}: do the full-run types match the 8,000-play types?", "", f"The same segments sorted with both ({len(C)} types and {len(C0)} types). ARI: 0 = chance, 1 = the same types. The 8,000 plays are part of the full set and mostly the same players, so this is an easier test than check 2.", "", md(pd.DataFrame(R)), ""]


def nearest_labels(X, C):
    return T.nearest(X, C)[0]


# ---------------------------------------------------------------- run
def run(cfg, plays, workers, halvings):
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:6.0f} s  {s}", flush=True); od = out_dir(cfg, "reports", "path", "step4", *(["pilot", str(plays)] if plays else []))
    D = S3.Data(cfg, plays); B = S3.Boot(D.player, D.g); sets, seed = {}, 100
    for l in LEVELS:                                          # the same seeds as step 3, so the same shuffles
        for m in (*METHODS, "A"):
            sets[m, l] = D.cuts[m, l]
            if m != "A":
                sets[f"{m} shuffled", l] = S3.shuffle(D.cuts[m, l], np.random.default_rng(seed + 1)); seed += S3.N_SHUF + 1
    segs, G = {}, {"table": DIP.null_table()}
    for s, t in sets.items():
        segs[s], x = D.segs(t); G[s] = {"X": x["same size"], "player": segs[s].player.to_numpy(), "g": segs[s].g.to_numpy().astype(str), "last": segs[s]["last"].to_numpy()}
    if not plays:
        old = pd.read_parquet(od.parent / "step3" / "queries.parquet", columns=["method", "level", "set", "play", "i0", "i1"])
        for (m, l), t in segs.items():
            k = "real" if "shuffled" not in m else "shuffled 1"; o = old[(old.method == m.replace(" shuffled", "")) & (old.level == l) & (old.set == k)]
            assert len(o) and len(o.merge(t[["play", "i0", "i1"]])) == len(o), f"{m} {l}: not the segments of step 3"
    say(f"{len(D.ids)} plays, segments ready")
    trs = data.game_trajectories(data.game_units(cfg).query("unit_id in @D.ids"), cfg, pre_snap=True); assert_dev(trs); trs = {t["id"]: t for t in trs}; assert len(trs) == len(D.ids)
    J = pd.concat([t.assign(set=i, row=np.arange(len(t)))[~t["last"]] for i, t in enumerate(segs.values())], ignore_index=True).sort_values("play", kind="stable"); p = J.play.to_numpy(); at = np.searchsorted(p, np.arange(len(D.ids) + 1)); a, b = (J.i0 * D.h[p]).to_numpy(), (J.i1 * D.h[p]).to_numpy()
    with Pool(workers, initializer=S3._init, initargs=(cutnoise.noise_model(cfg),)) as pool:
        r = pool.map(S3.w_noise, [(trs[i], a[at[n]:at[n + 1]], b[at[n]:at[n + 1]], D.throw[n]) for n, i in enumerate(D.ids)], chunksize=50)
    N = np.concatenate([x for x, _ in r]); yd_throw = np.array([y for _, y in r]); N = N[:, :-1] / N[:, -1:]; js, jr = J.set.to_numpy(), J.row.to_numpy()
    for i, s in enumerate(segs):
        z = np.full((len(segs[s]), 2 * S3.N_PT), np.nan); z[jr[js == i]] = N[js == i]; G[s]["N"] = z
    say("noisy versions")
    up, first = np.unique(D.player, return_index=True); ug = D.g[first]; q = ug != "LB"; rng = np.random.default_rng(4); half = [up[q][TS.halves(up[q], ug[q], rng)] for _ in range(max(halvings, REPS))]
    with Pool(workers, initializer=_init, initargs=(G,)) as pool:
        tests = {s: [] for s in segs}
        for s, out in pool.imap_unordered(w_test, [(s, h, half[h]) for h in range(halvings) for s in segs], chunksize=1):
            tests[s] += out
        say("part 1: splitting test"); base = [(x, None) for x in LIMITS]
        full, hv = {}, {}
        ms = [s for s in segs if s[0] in METHODS]; bs = [s for s in segs if s[0] not in METHODS]
        x = pool.imap_unordered(w_types, [(s, base) for s in ms], chunksize=1); y = pool.imap_unordered(w_halves, [(s, r, half[r], base) for s in ms for r in range(REPS)], chunksize=1)
        full.update(x); hv.update({(s, r): o for s, r, o in y}); say("part 2: methods")
        of = lambda s: [(s[0].replace(" shuffled", ""), s[1])] if s[0] != "A" else [(m, s[1]) for m in METHODS]; uniq = lambda v: list(dict.fromkeys(v))
        x = pool.imap_unordered(w_types, [(s, uniq(base + [(c, len(full[m][c, None]["C"])) for m in of(s) for c in LIMITS])) for s in bs], chunksize=1)
        y = pool.imap_unordered(w_halves, [(s, r, half[r], uniq(base + [(c, hv[m, r][c, None]["number"]) for m in of(s) for c in LIMITS])) for s in bs for r in range(REPS)], chunksize=1)
        full.update(x); hv.update({(s, r): o for s, r, o in y})
    say("part 2: baselines")
    # ---- part 1 table
    P1 = []
    for l in LEVELS:
        for m in (*METHODS, *(f"{m} shuffled" for m in METHODS), "A"):
            z = tests[m, l]; lab, kept = TS.consensus([x[0] for x in z], int((~segs[m, l]["last"] & (segs[m, l].g != "LB")).sum())); hold = TS.holdup([x[0] for x in z]) if any(x[0] for x in z) else []
            pv = np.array([x[2] for x in z]); P1.append({"level": l, "segments of": m, "trees": len(z), "groups in the final tree": len(np.unique(lab)), "trees with a kept split %": 100 * np.mean([len(x[0]) > 0 for x in z]), "trees with a possible small type %": 100 * np.mean([x[1] > 0 for x in z]),
                                                            "first split: median p": f"{np.nanmedian(pv):.3g}", "smallest p": f"{np.nanmin(pv):.3g}", "hold-up of kept splits": np.mean([h["holdup"] for h in hold]) if hold else np.nan, "leaf sizes": " / ".join(f"{c:,}" for c in np.bincount(lab) if c)})
            if len(np.unique(lab)) > 1:
                np.savez(od / f"part1_{m.replace(' ', '_')}_{l}.npz", lab=lab)
    P1 = pd.DataFrame(P1)
    # ---- part 2 checks
    w0 = D.g == "WR"; route = pd.factorize(D.route)[0]; wp = np.flatnonzero(w0 & pd.notna(D.route)); wi = np.full(len(D.ids), -1); wi[wp] = np.arange(len(wp)); info = {}; rows, big, every = [], [], []
    for s, t in segs.items():
        pl = t.play.to_numpy(); q = (wi[pl] >= 0) & ~t["last"].to_numpy() & (t.i1.to_numpy() * D.h[pl] <= yd_throw[pl] + 1e-6); u = np.unique(wi[pl[q]]); info[s] = q, u, np.searchsorted(u, wi[pl[q]])
    oks = {}
    def routes(s, lab):
        q, u, at = info[s]
        if s not in oks:
            a, b = D.player[wp[u]], D.game[wp[u]]; oks[s] = (a[:, None] != a) & (b[:, None] != b)
        r = route[wp[u]]; x, c = T.same_route(lab[q], at, oks[s], r); rng = np.random.default_rng(0); null = [np.nanmean(np.subtract(*T.same_route(lab[q], at, oks[s], rng.permutation(r)))) for _ in range(N_LAB)] if s[0] in METHODS else [np.nan]
        return pd.DataFrame({"player": D.player[wp[u]][at], "x": 100 * x, "c": 100 * np.where(np.isfinite(x), c, np.nan), "gain": 100 * (x - c)}), 100 * np.array(null)
    memo = {}
    def check(s, key, hkeys):
        if (s, key) in memo:
            return memo[s, key]
        t = segs[s]; o = full[s][key]; i = np.flatnonzero(~t["last"].to_numpy() & (t.g != "LB").to_numpy()); f = t.iloc[i].assign(lab=o["lab"][i], out=o["g1"][i] > key[0]); limit = key[0]; h = [hv[s, r][hkeys[r]] for r in range(REPS)]; z = o["noisy"][i]
        E = f[["player", "g"]].assign(fit=100 * np.mean([x["other"] for x in h], 0), own=100 * np.mean([x["own"] for x in h], 0), keep=np.where(z >= 0, 100.0 * (z == o["lab"][i]), np.nan), **{f"near {c}": 100.0 * (o["g2"][i] <= c * o["g1"][i]) for c in NEAR})
        M = {c: B.mean(E, c)["all"] for c in ("fit", "own", "keep", *(f"near {c}" for c in NEAR))}; R, null = routes(s, o["lab"]); n = R.gain.notna()
        g = B.mean(R.assign(g="WR"), "gain")["WR"] if n.any() else np.full(S3.BOOT + 1, np.nan); T1, sm = sizes(len(o["C"]), f); w = f.groupby("g").lab.apply(lambda v: float((v.value_counts(normalize=True) ** 2).sum()))
        memo[s, key] = M, np.mean([x["pair"] for x in h], 0), np.mean([x["number"] for x in h]), g, R, null, T1, sm, 100 * w.reindex(POS).mean(), 100 * n.mean(); return memo[s, key]
    ci = lambda v: "{:+.1f} ({:+.1f} to {:+.1f})".format(v[0], *np.nanquantile(v[1:], [.025, .975])) if np.isfinite(v[0]) else "-"
    for l in LEVELS:
        for c in LIMITS:
            for m in METHODS:
                n = len(full[m, l][c, None]["C"]); hn = [(c, hv[(m, l), r][c, None]["number"]) for r in range(REPS)]; none = [(c, None)] * REPS; ref = None
                for v, s, key, hk in zip(VARIANTS, ((m, l), *[(f"{m} shuffled", l)] * 2, *[("A", l)] * 2), ((c, None), (c, None), (c, n), (c, None), (c, n)), (none, none, hn, none, hn)):
                    M, pair, hnum, g, R, null, T1, sm, chance, used = check(s, key, hk); head = {"level": l, "limit": pct(c), "method": m, "types of": v}; ref = (M, g) if ref is None else ref
                    rows.append(head | {"types": sm["types"], "types per half": hnum, "own half within limit %": M["own"][0], "other half within limit %": M["fit"][0], "pairs kept together %": pair[1], "by chance %": pair[2], "ARI": f"{pair[0]:.2f}",
                                        "second type within 1.25x %": M["near 1.25"][0], "within 1.1x %": M["near 1.1"][0], "same type after noise %": M["keep"][0], "by chance % ": chance, "WR same route %": R.x.mean(), "chance %": R.c.mean(), "above chance": ci(g), "WR segments used %": used,
                                        "shuffled labels": f"{np.mean(null):+.2f}" if s[0] in METHODS else "-", "d fit": "-" if v == "method" else ci(ref[0]["fit"] - M["fit"]), "d noise": "-" if v == "method" else ci(ref[0]["keep"] - M["keep"]), "d route": "-" if v == "method" else ci(ref[1] - g)})
                    big.append(head | sm)
                    if v == "method":
                        every.append(T1.rename_axis("type").reset_index().assign(type=lambda d: d.type + 1, method=m, level=l, limit=c))
    say("checks"); R, Z = pd.DataFrame(rows), pd.DataFrame(big); pd.concat(every, ignore_index=True).to_csv(od / "types.csv", index=False, float_format="%.3f")
    out = []
    for (m, l) in ms:
        t = segs[m, l]
        for c in LIMITS:
            o = full[m, l][c, None]; out.append(pd.DataFrame({"method": m, "level": l, "limit": c, "id": D.ids[t.play], "nfl_id_code": t.player, "pos_group": t.g, "i0": t.i0, "i1": t.i1, "yd": t.yd, "type": o["lab"] + 1, "mirrored": o["flip"], "gap": o["g1"], "second_gap": o["g2"], "last_segment": t["last"], "used_to_make_types": ~t["last"] & (t.g != "LB")}))
    pd.concat(out, ignore_index=True).drop(columns="nfl_id_code").to_parquet(od / "segment_types.parquet", index=False)
    np.savez_compressed(od / "average_shapes.npz", **{f"{m}|{l}|{pct(c)}": full[m, l][c, None]["C"] for m, l in ms for c in LIMITS})
    # ---- drawings
    jobs, pj = [], []; txt = (out_dir(cfg, "reports", "path", "step1") / "report.md").read_text().split("## Plays drawn")[1]; ids = [int(z.split("|")[3].replace(",", "")) for z in txt.splitlines() if re.match(r"\| [A-Z]+ ", z)]; ids = [i for i in ids if i in set(D.ids)]
    for (m, l) in ms:
        t = segs[m, l]; f = np.flatnonzero(~t["last"].to_numpy() & (t.g != "LB").to_numpy())
        for c in LIMITS:
            o = full[m, l][c, None]; sh = memo[(m, l), (c, None)][6]["share %"].to_numpy() / 100; top = np.argsort(-sh, kind="stable")[:SHOWN]; rng = np.random.default_rng(0); show = []; order = f[rng.permutation(len(f))]; ol = o["lab"][order]
            for k in top:
                j = order[ol == k]; j = j[np.unique(t.player.to_numpy()[j], return_index=True)[1]]; j = j[rng.permutation(len(j))[:5]]; show.append((int(k), sh[k], [(G[m, l]["X"][x], o["flip"][x], t.g.iloc[x], t.yd.iloc[x]) for x in j]))
            jobs.append((m, l, c, o["C"], show, len(o["C"]), sh[top].sum(), od / f"types_{l}_{m.replace(' ', '_')}_{100 * c:g}pct.png"))
    for l in LEVELS:
        for c in LIMITS:
            pages = []
            for i in ids:
                n = int(np.searchsorted(D.ids, i)); cuts = {}
                for m in METHODS:
                    t = segs[m, l]; j = np.flatnonzero(t.play.to_numpy() == n); cuts[m] = [(int(t.i0.iloc[x]), int(t.i1.iloc[x]), int(full[m, l][c, None]["lab"][x]) + 1, bool(t["last"].iloc[x])) for x in j]
                pages.append((D.g[n], i, D.F[D.off[n]:D.off[n + 1]], cuts))
            pj.append((l, c, pages, od / f"plays_{l}_{100 * c:g}pct.pdf"))
    with Pool(min(workers, 8)) as pool:
        x = pool.map_async(draw_types, jobs, chunksize=1); y = pool.map_async(draw_plays, pj, chunksize=1); x.get(); y.get()
    # ---- report
    L = ["# Path strategy, step 4: segments into types", "", f"{len(D.ids):,} game plays, {len(set(D.player))} development players. Settings: LOG.md, 2026-12-22. No pass mark, no winner. Types have numbers only.", "", "<!-- SUMMARY -->", "",
         "## Part 1. Are there separate groups?", "", "The splitting test only splits at a real gap, checked on players it was not found on. 1 group = no gap found. Known limits from the made-up data (LOG.md, 2026-12-21): it does not find rare groups, or groups under about 4 SD apart. **So one group does not prove there are no groups.**", "", md(P1, ".2f"), "",
         "## Part 2. Slices by closeness", "", "**These types are slices of a continuous range, not natural groups.** A group is split while more than 5% of it (positions weigh equally) is farther than the limit from its average shape.", "",
         "### Number of types", "", md(R[R["types of"].isin(["method", "shuffled, same limit", "A, same limit"])].pivot_table(index=["level", "limit"], columns=["types of", "method"], values="types", sort=False).pipe(lambda d: d.set_axis([f"{b}" if a == "method" else f"{b} {a.split(',')[0]}" if a[0] == "s" else f"A{b}" for a, b in d.columns], axis=1)).drop(columns=[f"A{m}" for m in METHODS[1:]]).rename(columns={f"A{METHODS[0]}": "A"}).astype(int).reset_index()), ""]
    if not plays:
        L += settle(Z, od / "pilot") + match_pilot(segs["C yards", "few"], G["C yards", "few"]["X"], full["C yards", "few"][0.04, None]["C"], D.ids, od / "pilot" / "8000", "C yards", "few", 0.04)
    q = Z[Z["types of"] == "method"]; L += ["### Tiny types, and types that do not meet the limit", "", "Every segment ends in the type with the nearest average shape, so the 5% may not hold exactly afterward. Baselines are in check 6.", "", md(q[["level", "limit", "method", "types", "one-segment types", "types holding 90%", "segments within the limit %", "types over 5% outside", "segments in types over 5% outside %"]]), ""]
    c1 = ["level", "limit", "method", "types of", "types", "types per half", "own half within limit %", "other half within limit %", "d fit", "pairs kept together %", "by chance %", "ARI"]; c2 = ["level", "limit", "method", "types of", "types", "second type within 1.25x %", "within 1.1x %", "same type after noise %", "by chance % ", "d noise"]
    c3 = ["level", "limit", "method", "types of", "types", "WR same route %", "chance %", "above chance", "WR segments used %", "d route", "shuffled labels"]; ren = {"d fit": "method - this (95%)", "d noise": "method - this (95%)", "d route": "method - this (95%)"}
    L += ["### Check 1 and 2: other players", "", f"Types made on half the players, {REPS} random halvings. ARI: 0 = chance, 1 = the same types.", "", md(R[c1].rename(columns=ren)), "", "### Check 3 and 4: borders and noise", "", md(R[c2].rename(columns=ren)), "",
          "### Check 5: WR routes", "", "Percentage points above chance. Segments whose type no other play has are left out.", "", md(R[c3].rename(columns=ren)), "", "### Check 6: sizes, players, positions, lengths", "", "Every type is in types.csv.", "", md(Z), "",
          "## Drawings", "", "- Types: " + ", ".join(f"[{j[-1].stem[6:]}]({j[-1].name})" for j in jobs), "- Whole plays: " + ", ".join(f"[{j[-1].stem[6:]}]({j[-1].name})" for j in pj), "",
          "## Files", "", "- segment_types.parquet: every segment with its type, side (mirrored), gap, yards, and marks for last segments and for whether it was used to make the types.", "- types.csv: every type. average_shapes.npz: their average shapes.", ""]
    (od / "report.md").write_text("\n".join(L)); R.to_csv(od / "checks.csv", index=False); say("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plays", type=int); ap.add_argument("--workers", type=int, default=9); ap.add_argument("--halvings", type=int, default=HALVINGS); a = ap.parse_args()
    run(load_config(), a.plays, a.workers, a.halvings)
