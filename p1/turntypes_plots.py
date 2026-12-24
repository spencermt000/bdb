"""Drawings and report of p1.turntypes_run, from its saved numbers.

    .venv/bin/python -m p1.turntypes_plots [report]       report = only the text
"""
import sys
from multiprocessing import Pool

from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import numpy as np
import pandas as pd

from . import speedshared as H_, turntypes as K
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, md, plt, save
from .turning_run import SIX, even

COL = (BLUE, ORANGE, "#2a7f62", "#8a4fbf", "#b3261e", "#8c6d1f"); PLAYS = (("OL", 58005), ("WR", 1024), ("WR", 24898), ("DB", 95296)); COMMON, EACH = 12, 6
folder = lambda v: K.name(v).replace(", ", "_").replace("°", "deg")
xs = lambda s: np.maximum(s, 1.)                            # slopes under 1 sit on the left border
KEY = {"games": "play", "combine": "rep_id"}


def curves(an, need):
    """need: data -> ids. -> (data, id) -> x, y, running total."""
    out = {}
    for w, ids in need.items():
        C = pd.read_parquet(an / f"v1/part1/curves_{w}.parquet", columns=[KEY[w], "frame", "x", "y", "turned"], filters=[(KEY[w], "in", sorted(set(map(int, ids))))]).sort_values([KEY[w], "frame"])
        for i, z in C.groupby(KEY[w]): out[w, int(i)] = z.x.to_numpy(), z.y.to_numpy(), z.turned.to_numpy(float)
    return out


def _init(p, t, c): global P, T, C; P, T, C = p, t, c


def ground(ax, H):
    x, y, h = H; ax.pcolormesh(x, y, h.T, cmap="Greys", vmin=0, vmax=np.nanquantile(h, .995) * 1.6, rasterized=True); ax.set_xscale("log"); ax.set(xlim=(1, 2000), ylim=(0, 200)); ax.set_xticks([1, 10, 100, 1000], ["1 or less", "10", "100", "1000"]); ax.grid(False)


def behind(P):
    F = P[P.used_to_make_types]; w = even((F.data + F.position).to_numpy().astype(str)); x, y = np.logspace(0, np.log10(2000), 90), np.linspace(0, 200, 81); h = np.histogram2d(xs(F.slope), F.amount, bins=(x, y), weights=w)[0]; h[h == 0] = np.nan; return x, y, h


def dots(ax, t, big, only=None):
    s, a, w = xs(t["slope, deg/s"]), np.minimum(t["amount turned, °"], 199), t["share, %"]; ax.scatter(s, a, s=big * w + 3, facecolor=BLUE, alpha=.45, edgecolor=INK, lw=.5)
    for i in range(len(t) if only is None else min(only, len(t))): ax.annotate(int(t.type.iloc[i]), (s.iloc[i], a.iloc[i]), ha="center", va="center", fontsize=8.5 if i < 30 else 6.5, color=INK, clip_on=True)


def one(a):
    od, v, H = a; t = T[v]; nm = K.name(v); f = od / "versions" / folder(v)
    fig, ax = plt.subplots(figsize=(14, 9), layout="constrained"); ground(ax, H); dots(ax, t, 220); ax.set(xlabel="slope, deg/s (log scale)", ylabel="amount turned, °"); hi = int((t["amount turned, °"] > 199).sum()); ax.set_title(f"{K.KINDS[v[0]].capitalize()} {nm}: {len(t)} types. Circle size = share of pieces (positions and sides equal). Gray = the pieces, darker = more." + (f" {hi} types over 199° are drawn at the top." if hi else ""), loc="left"); save(fig, f / "map.png", 70)
    F = P[P.used_to_make_types]; lab = F[f"type {nm}"].to_numpy(); fig, ax = plt.subplots(COMMON, EACH + 1, figsize=(20, 34), layout="constrained")
    for r in range(COMMON):
        if r >= len(t): [q.axis("off") for q in ax[r]]; continue
        for q, i in zip(ax[r], shown(F, lab, r + 1)):
            z = F.iloc[i]; x, y, tt = C[z["data"], int(z.id)]; p, e = int(z.first_frame), int(z.last_frame); k = np.arange(max(p - 5, 0), min(e + 6, len(x))); d = tt[p:e + 1] - tt[p]; sg = -1 if d[-1] < 0 else 1; m = min(p + 1, len(x) - 1); th = np.arctan2(y[m] - y[p], x[m] - x[p]); X, Y = (x[k] - x[p]) * np.cos(th) + (y[k] - y[p]) * np.sin(th), sg * (-(x[k] - x[p]) * np.sin(th) + (y[k] - y[p]) * np.cos(th)); X, Y = -Y, X; j = (k >= p) & (k <= e); c = COL[list(shown(F, lab, r + 1)).index(i)]
            q.plot(X, Y, color=INK2, lw=1, alpha=.5); q.plot(X[j], Y[j], color=c, lw=2.6, marker="o", ms=3); q.plot(0, 0, "s", ms=9, mfc="none", mec=INK); q.set_aspect("equal", "datalim"); q.set_title(f"{z['data']}, {z.position} {int(z.id)}{', start' if z.is_start_piece else ''}{', slow' if z.is_slow_piece else ''}\n{z.amount:.0f}°, {z.slope:.0f} deg/s, {z.length_s:.1f} s", fontsize=8.5); q.tick_params(labelsize=7); ax[r, EACH].plot(np.arange(len(d)) / 10, sg * d, color=c, lw=1.8, marker="o", ms=2.5)
        ax[r, 0].set_ylabel(f"type {r + 1}\n{t['amount turned, °'].iloc[r]:.0f}°, {t['slope, deg/s'].iloc[r]:.0f} deg/s\n{t['share, %'].iloc[r]:.1f}% of pieces\nyards", fontsize=11); ax[r, EACH].set_title("running total, ° (against seconds)", fontsize=8.5); hi = ax[r, EACH].get_ylim()[1]; ax[r, EACH].set_ylim(min(ax[r, EACH].get_ylim()[0], -5), max(hi, 40))
    fig.suptitle(f"{nm}: the 12 most common types, 6 random pieces each from different players (seed 0).\nEvery piece starts at the square going up, flipped so it ends up turning left. Thin = half a second before and after. Scales differ.", fontsize=13); save(fig, f / "common_types.png", 50)
    fig, ax = plt.subplots(len(PLAYS), 2, figsize=(18, 22), layout="constrained", gridspec_kw={"width_ratios": (1.5, 1)})
    for (g, i), (q, p) in zip(PLAYS, ax):
        x, y, tt = C["games", i]; Z = P[(P.data == "games") & (P.id == i)].sort_values("piece"); h = int(Z.first_frame.iloc[0]); r = tt - tt[h]; r[:h] = 0; q.plot(np.arange(len(r)), r, color=INK2, lw=3, alpha=.35); p.plot(x, y, color=INK2, lw=1, ls=":"); lo, hi = r.min(), r.max(); pad = max(hi - lo, 40) * .22; q.set_ylim(lo - pad, hi + pad)
        for j, z in enumerate(Z.itertuples()):
            b, e = z.first_frame, z.last_frame; c = COL[j % 4]; n = getattr(z, "_fields"); ty = Z[f"type {nm}"].iloc[j]; ok = Z[f"fits {nm}"].iloc[j]; q.axvspan(b, e, color=c, alpha=.07, lw=0); q.plot(np.arange(b, e + 1), r[b:e + 1], color=c, lw=2.4); p.plot(x[b:e + 1], y[b:e + 1], color=c, lw=2.6, marker="o", ms=3.2); m = (b + e) // 2; s = f"type {ty}{'' if ok else ' (no fit)'}\n{z.amount:.0f}°, {z.slope:.0f}/s"
            q.annotate(s, ((b + e) / 2, r[m]), textcoords="offset points", xytext=(0, 14 if j % 2 else -34), ha="center", fontsize=9, color=c, fontweight="bold"); p.annotate(f"{ty}", (x[m], y[m]), textcoords="offset points", xytext=(8, 5 if j % 2 else -11), fontsize=10, color=c, fontweight="bold")
        p.plot(x[0], y[0], "s", ms=11, mfc="none", mec=INK, mew=1.5); p.set_aspect("equal", "datalim"); q.set_title(f"{g}, play {i}: {len(Z)} piece{"s" if len(Z) > 1 else ""}. The last one is cut off by the end of the play.", loc="left"); q.set(xlabel="frames since the snap (0.1 s each)", ylabel="running total, °"); p.set(xlabel="yards", ylabel="yards")
    fig.suptitle(f"{nm}: each piece with its type number, amount turned and slope. Square = snap. Colors only tell pieces apart."); save(fig, f / "plays.png", 58)


def shown(F, lab, ty):
    """6 random pieces of a type, different players when it has them."""
    i = np.random.default_rng([0, ty]).permutation(np.flatnonzero(lab == ty)); pl = F.player.to_numpy()[i]; first = np.sort(np.unique(pl, return_index=True)[1]); rest = np.setdiff1d(np.arange(len(i)), first); return i[np.r_[first, rest][:EACH].astype(int)]


SUMMARY = """# Angle layer: types from the pieces, 18 versions

A comparison only. No version is chosen, nothing is locked, no settled data changed. 85,121 finished pieces made the types (61,105 from games, 24,016 from the combine). The 22,440 pieces cut off by the end and the 760 LB pieces were typed afterward and are marked. Development players only. The 60 plays to mark are out.

**A** = the splitting rule. **B** = the plain grid. "15°, x1.5" = amount within 15°, slope within a factor of 1.5 (or 10 deg/s).

## Plain answer

**A doesn't beat the plain grid. Every version fits new players, but none holds up well against tracking noise. With the direction saved beside them, the types lose about a point at most against the raw numbers. Without direction, all of them lose.**

**Which versions hold up?**

| | A, tightest (10°, x1.25) | A, loosest (20°, x2) | B, tightest | B, loosest |
|:--|--:|--:|--:|--:|
| Types | 156 | 30 | 107 | 27 |
| Types that hold 90% of pieces | 62 | 14 | 36 | 8 |
| Pieces of new players that fit, games / combine | 99.5 / 99.5% | 99.0 / 99.2% | 100 / 100% | 100 / 100% |
| Keep their type after 0.5x noise | 47% | 64% | 59% | 75% |
| After 1x noise | 32% | 51% | 46% | 64% |
| Almost as close to a second type | 19% | 18% | 22% | 18% |
| Largest type holds | 12% | 16% | 25% | 30% |

- **Fit:** good everywhere, 98.7% or more in A, for every position too (97.6% or more). In B every piece in a square fits by design.
- **Noise is the weak spot.** At best 75% of pieces keep their type after 0.5x noise. For comparison, it was 91% for the path types and 88% for the speed types. Luck alone gives 4 to 17%.
- **Part of that is the cuts, not the types.** When the noisy piece has about the same length (75% of pieces), 56 to 81% keep their type. When it doesn't, 19 to 55% do.
- **A needs more types than B at every pair of limits,** and keeps fewer pieces in place after noise (8 to 12 points at 0.5x). With A stopped at B's number of types, it still does worse after noise and fits no better.
- **Why:** splitting in two goes on until a group fits, so it ends with groups smaller than the limits allow. The squares are exactly as large as allowed.

**What does each version cost?**
- **Tight limits** cost steadiness and many types. **Loose limits** cost detail: in B at 20°, x2, three types hold 63% of all pieces.
- **B puts all gentle pieces in one type.** Its largest type holds 25 to 30% of pieces. A splits the crowded gentle part more, and its largest type holds 12 to 22%.
- **B can't be made differently by other players,** so its two halves always match (1.00). A's match 0.84 to 0.94, where 1 is the same and 0 is luck.

**What do the types lose against the raw numbers?**

| | Routes | Position |
|:--|--:|--:|
| Path + speed | 41.9% | 53.8% |
| + direction of the path segments | 49.7% | 66.6% |
| + angle types only: A / B | 50.1 to 51.2 / 50.5 to 51.3% | 65.4 to 66.6 / 65.9 to 66.6% |
| + angle types with their direction: A / B | 52.2 to 53.3 / 52.6 to 53.4% | 66.5 to 67.4 / 66.8 to 67.5% |
| + raw angle numbers | 53.3% | 67.7% |

- **With direction:** they lose 0 to 1.2 points for routes and 0.2 to 1.2 for position. For routes, 17 of 18 versions can't be told apart from the raw numbers. Only A at 10°, x1.25 is clearly behind (-1.2, -2.0 to -0.3).
- **For position, 6 versions lose nothing clear** (0.2 to 0.4 points): both methods at 15° and 20° with x2, and B at 15°, x1.5 and 10°, x2. The other 12 lose 0.6 to 1.2 points.
- **Without direction:** all lose 2.1 to 3.3 points for routes and 1.1 to 2.2 for position. That is mostly the direction that's missing, not the labels: raw amount and slope alone also lose 2.1 and 1.1.
- **The types alone still help a little for routes** (+0.3 to +1.5 points over the direction of the path segments). For position they add nothing, and some make it slightly worse.
- **A against B:** no clear difference for routes. For position, B is clearly ahead in 3 of 18 comparisons, by about half a point, and A in none.

**Noise against the limits**
- **The typical move is inside every limit in games:** 3.5° and a factor of 1.12 at 0.5x, 6.3° and 1.23 at 1x. In the combine 4.0° and 1.14, then 6.9° and 1.27, so **x1.25 is tighter than the typical move there at 1x**.
- **But many pieces move much more.** At 0.5x, noise moves 15 to 29% of game pieces past at least one limit, and at 1x 25 to 46%. In the combine 18 to 35% and 29 to 50%. The rule allows 5%, so by that measure **all 9 pairs are tighter than the noise**, 10° with x1.25 the most.
- **Amount is hit about as hard as slope.** 0.5x noise moves 21, 13 and 9% of game pieces past 10, 15 and 20°, and 19, 13 and 8% past x1.25, x1.5 and x2.

**With and without start and slow pieces**
- **Without slow pieces the types are steadier:** 53 to 81% keep their type after 0.5x noise (47 to 75% with them). Leaving out start pieces changes little.
- **Yes, some types are mostly slow pieces:** 11 to 43 per version, holding 12 to 17% of pieces. They are mostly the steep ones, over about 150 deg/s. A quarter of all pieces are slow.
- **Made again without slow pieces,** there are 6 to 25 fewer types.

**Games and combine:** 84 to 100% of types are used by both, and they hold over 99.8% of pieces. The one-sided types are rare ones, at most 33 pieces each. They are listed below.

**More pieces:** from half to all plays, the number of types goes from 145 to 156 at the tightest A and stays at 30 at the loosest. In B 101 to 107 and 26 to 27. The types that hold 90% of pieces stay almost the same from an eighth of the plays on.

## What is shaky

- **These are slices of a smooth spread,** as with path and speed. There are no natural borders. The curved lines on the maps are pieces of 1, 2, 3... frames, where slope is just amount / length.
- **B's borders are arbitrary.** They start at 0. Another start gives other squares, and I didn't try any.
- **B's perfect fit and match come from how it is built.** They don't show that B found something.
- **Very short pieces:** 17% of the pieces are 0.3 s or shorter, and 72% of those are slow. Their slope can be over 1,000 deg/s because he turned around at almost no speed. That is mostly not real turning.
- **The types leave out length and variance on purpose,** but amount and slope together almost give the length.
- **Fit says little here,** because every version was built to fit. Noise and the raw numbers tell more.
- **The splitting rule can depend on luck in where it starts.** The number of types doesn't always go down when limits get looser or plays fewer (A at 15°, x1.5: 73 types on half the plays, 71 on all).
- **Many comparisons were made at once,** so a gap that is only just clear may be luck.
- **Path and speed types were made from all players,** also those being predicted. The angle types were not.
- **Noise was added once per play,** on tracking that already has its own noise.
"""

CHOICES = """- **Slope scale for splitting A:** 1 step = the limit everywhere. Deg/s up to 10 / ln(factor) (45, 25 and 14 deg/s), then factors. Fit is always checked with your exact rule.
- **Grid B:** starts at 0. Amount squares are two limits wide. A slope square starting at e has its middle at the larger of e + 10 and e x factor, and ends at the larger of middle + 10 and middle x factor. The type's numbers are the middle of the square. Squares with no pieces aren't types. A new piece in an empty square gets the closest type.
- **Which type a piece gets in A:** the smallest combined gap (both gaps in limits, squared and added), as for the 156 speed types.
- **New players:** players split at random into two halves inside position, 5 times. Types from one half, scored on the other, both ways.
- **Halves match:** both halves' types given to the same pieces. 1 = the same, 0 = luck.
- **Almost as close:** the second type is within 1.25x of the closest one.
- **Noise:** the saved noisy copies from turns/pieces, cut again. A piece's copy is the noisy piece that covers most of it. If it goes the other way, only its size counts, because left and right are the same.
- **More pieces:** a random eighth, quarter and half of the plays, 3 times each.
- **With and without:** first the same types with those pieces not counted, then types made again without them.
- **Mostly slow** = over half of its pieces touch a frame under 0.5 yd/s.
- **Route and position test:** same model, settings, folds and 1,000 redraws as in turns/useful. For each fold, types are made again without the players being predicted, games and combine. Types enter as before: number of pieces, how often each type, and the 1st, 2nd and 3rd. For routes the pieces are cut again at the throw.
- **Extra comparisons I added:** raw amount and slope only, direction without types, A at B's number of types (after the sample run), noise split by whether the piece kept its length, and luck (after the full run).
- **Numbers:** type 1 is the most common, counted with positions and sides equal. The numbers of two versions have nothing to do with each other.
- **Direction in `pieces_typed.parquet`:** separate columns for games (from his own way) and combine (from his first direction). The other one is always empty.
"""


def report(od):
    t = lambda n: pd.read_csv(od / f"{n}.csv"); m = lambda d, f=".1f": md(d.fillna("").astype(object) if d.isna().any().any() else d, f); C = t("compare"); two = lambda d: d.assign(**{c: d[c].map("{:.2f}".format) for c in d if c == "halves match"}); C = two(C); a = C[C.counted == "all pieces"].drop(columns=["kind", "amount limit", "slope limit", "counted"]); RP = t("route_and_position"); RP["version"] = RP.version.fillna("-"); X = [SUMMARY, "## Choices that weren't in the request\n", CHOICES, "\n## Drawings\n"]
    X += ["Every type of a version, as circles on the pieces. One large map per version, the 12 most common types and the four plays are in `versions/<version>/` (`map.png`, `common_types.png`, `plays.png`, `types.csv`).\n", "![](maps_A_splitting.png)\n", "![](maps_B_grid.png)\n"]
    X += ["\n## Every version\n", m(a[["version", "types", "hold 90%", "hold 95%", "under 10 players", "their pieces, %", "fit, %", "unseen players fit, games, %", "unseen players fit, combine, %", "halves match", "types in a half"]]), "", m(a[["version"] + [c for c in a if "noise" in c or "0.5x, %" in c or "1x, %" in c or "within" in c]]), "", m(a[["version", "used in both, % of types", "games only", "combine only", "pieces in types used by both, %", "mostly slow types", "pieces in them, %"]])]
    X += ["\n**A with B's number of types**\n", m(two(t("same_number"))), "\n**Unseen players, fit by position**\n", m(t("unseen_fit_by_position").query("counted == 'all pieces'").drop(columns="counted")), "\n**More pieces, more types?**\n", m(t("more_pieces"))]
    X += ["\n## Noise\n\n**How far it moves both numbers**\n", m(t("noise_moves"), ".2f"), "\n**Pieces moved farther than the limit**\n", m(t("noise_against_limits")), "\n**Pieces that keep their type, by whether the noisy piece has the same length (within a frame), and by luck**\n", m(t("noise_and_length"))]
    X += ["\n## Without start and slow pieces\n\n**The same types, those pieces not counted**\n", m(C[C.counted != "all pieces"][["version", "counted", "types", "hold 90%", "under 10 players", "unseen players fit, games, %", "unseen players fit, combine, %", "keep their type, 0.5x noise, %", "keep their type, 1x noise, %", "second type within 1.25x, %", "halves match", "used in both, % of types", "mostly slow types"]]), "\n**Types made again without them**\n", m(two(t("made_again")))]
    X += ["\n## Do the types keep what the numbers had?\n"]
    for q in ("WR route", "position"): z = RP[RP.question == q]; X += [f"\n**{q}**\n", m(z[["set", "version", "score, %", "95% range", "over direction of the path segments", "over direction of the path segments, range", "against raw angle numbers (all)", "against raw angle numbers (all), range"]]), "", m(z[z.version != "-"][["set", "version", "against raw amount and slope, same direction", "against raw amount and slope, same direction, range", "over direction beside the pieces", "over direction beside the pieces, range", "A minus B", "A minus B, range"]]), ""]
    O = t("one_side_only"); X += ["\n## Types only one side uses\n\nType number (amount turned, slope, pieces). All 18 versions, finished pieces.\n"]
    for v in K.VERSIONS:
        z = O[O.version == K.name(v)]; X.append(f"- **{K.name(v)}:** " + ("none" if not len(z) else "; ".join(f"{s}: " + ", ".join(f"{int(r['type'])} ({r['amount turned, °']:.0f}°, {r['slope, deg/s']:.0f}/s, {int(r['pieces'])})" for _, r in y.iterrows()) for s, y in z.groupby("used in"))))
    X += ["\n## Pieces typed afterward\n", m(t("typed_afterward"))]; (od / "report.md").write_text("\n".join(X) + "\n")


def lasting(an, od):
    """Pieces that keep their type after noise, split by whether the noisy piece has the same length (both cuts came back, or moved together) within a frame. Beside it, luck."""
    Q = pd.read_parquet(an / "turns/pieces/pieces.parquet"); P_ = pd.read_parquet(od / "pieces_typed.parquet"); assert (Q.id.to_numpy() == P_.id.to_numpy()).all(); m = P_.used_to_make_types.to_numpy(); Q = Q[m]; P_ = P_[m]; w = H_.weights(P_.position.to_numpy().astype(str), (P_["data"] == "combine").to_numpy().astype(int)); O = []
    for v in K.VERSIONS:
        nm = K.name(v); C = pd.read_csv(od / "versions" / folder(v) / "types.csv")[["amount turned, °", "slope, deg/s"]].to_numpy(); lab = P_[f"type {nm}"].to_numpy() - 1; W = np.bincount(lab, w); r = {"version": nm}
        for n in ("0.5x", "1x"):
            N = np.abs(Q[[f"n_amount_{n}", f"n_slope_{n}"]].to_numpy(float)); ok = np.isfinite(N).all(1); l2 = K.give(v, np.nan_to_num(N), C)[0]; k = l2 == lab; same = np.abs(Q[f"n_frames_{n}"] - Q.frames).to_numpy() <= 1; pc = lambda i: 100 * np.average(k[i], weights=w[i]); r |= {f"{n}: same length, % of pieces": 100 * np.average(same[ok], weights=w[ok]), f"{n}: they keep their type, %": pc(ok & same), f"{n}: the others, %": pc(ok & ~same), f"{n}: by luck, %": 100 * float(W @ (np.bincount(l2[ok], w[ok], len(W)) / w[ok].sum()))}
        O.append(r)
    pd.DataFrame(O).to_csv(od / "noise_and_length.csv", index=False, float_format="%.4f"); return pd.DataFrame(O)


def main():
    an = out_dir(load_config(), "reports", "angle"); od = an / "types"
    if "report" not in sys.argv:
        lasting(an, od); P_ = pd.read_parquet(od / "pieces_typed.parquet"); T_ = {v: pd.read_csv(od / "versions" / folder(v) / "types.csv") for v in K.VERSIONS}; F = P_[P_.used_to_make_types]; ids = {"games": [i for _, i in PLAYS], "combine": []}
        for v in K.VERSIONS:
            lab = F[f"type {K.name(v)}"].to_numpy()
            for r in range(min(COMMON, len(T_[v]))): z = F.iloc[shown(F, lab, r + 1)]; [ids[w].extend(z.id[z["data"] == w]) for w in ids]
        C_ = curves(an, ids); H = behind(P_)
        for k in K.KINDS:
            fig, ax = plt.subplots(3, 3, figsize=(20, 15), layout="constrained", sharex=True, sharey=True)
            for q, p in zip(ax.ravel(), K.PAIRS): t = T_[(k, *p)]; ground(q, H); dots(q, t, 90, 12); q.set_title(f"{K.name((k, *p))}: {len(t)} types", loc="left")
            [q.set_ylabel("amount turned, °") for q in ax[:, 0]]; [q.set_xlabel("slope, deg/s (log scale)") for q in ax[-1]]; fig.suptitle(f"{k}. {K.KINDS[k].capitalize()}: every type at its amount turned and slope. Circle size = share of pieces. Gray = the pieces. The 12 most common are numbered."); save(fig, od / f"maps_{k}_{K.KINDS[k]}.png", 65)
        with Pool(9, initializer=_init, initargs=(P_, T_, C_)) as pool: pool.map(one, [(od, v, H) for v in K.VERSIONS], chunksize=1)
    report(od)


if __name__ == "__main__":
    main()
