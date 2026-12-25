"""v3.0 features, step 3: the curve and the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.feat3_adds_report     -> out/reports/v3/features/step3/curve.png, report.md"""
import numpy as np
import pandas as pd

from .check1_setup_report import md
from .common import load_config, out_dir
from .feat3_adds import BESIDE, BOTH, LAYERS, SIZE
from .feat3_related import LIST
from .feat3_related_report import BOTH as MIX, ELSE, FROM, SPEED, TURNS
from .speed_explore import INK, INK2, plt, save

KINDS = (SPEED, TURNS, MIX, ELSE); SHOWN = {MIX: "speeds and turns"}; COLOR = dict(zip(KINDS, ("#2a78d6", "#eb6834", "#008a17", "#6a4ce2")))
GOOD, UNSTEADY = .8, .03
num = lambda c: c.split()[0]; short = lambda L: ", ".join(num(c) for c in L) or "none"; pc = lambda v: f"{100 * max(v, 0):.0f}%"; pc1 = lambda v: f"{100 * max(v, 0):.1f}%"; two = lambda a, b: f"{pc(a)} / {pc(b)}"
AVERAGED = [c for c in LIST if c not in BESIDE]; FROMS = {c: FROM[num(c)][0] for c in LIST}; nice = lambda c: c + " (size only)" if c == SIZE else c


def point(B, l, o, k, side="both"):
    """What one list rebuilds: feature -> seed 1, seed 2."""
    return B[(B.list == l) & (B.order_of_seed == o) & (B.features_in == k) & (B.side == side)].set_index("feature")


def mean(Z, s, kind=None): return Z.loc[[c for c in AVERAGED if kind in (None, FROMS[c])], f"seed_{s}"].clip(lower=0).mean()


def curve(B, f):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True, gridspec_kw={"width_ratios": [6.8, 4.8], "wspace": .12})
    for ax, l in zip(axes, LAYERS):
        ks = range(len(LAYERS[l]), 2, -1); ends = []
        for kind in (None, *KINDS):
            for s in (1, 2): y = [100 * mean(point(B, l, s, k), s, kind) for k in ks]; ax.plot(ks, y, color=COLOR.get(kind, INK), lw=2.6 if kind is None else 2, ls="-" if s == 1 else (0, (2, 2)), marker="o" if s == 1 else None, ms=6)
            y1 = [100 * mean(point(B, l, 1, k), 1, kind) for k in ks]; ends.append([y1[-1], kind])
        ends.sort(key=lambda e: e[0]); at = [e[0] for e in ends]
        for i in range(1, len(at)): at[i] = max(at[i], at[i - 1] + 4.5)
        for y, (_, kind) in zip(at, ends): n = sum(kind in (None, FROMS[c]) for c in AVERAGED); ax.text(2.88, y, f"{'all' if kind is None else SHOWN.get(kind, kind)} ({n})", va="center", fontsize=10, color=INK, fontweight="bold" if kind is None else "normal")
        ax.set_xlim(len(LAYERS[l]) + .2, 1.2); ax.set_xticks(list(ks)); ax.set_ylim(0, 103); ax.set_xlabel("features still in"); ax.set_title(f"From the {l} list", loc="left", fontsize=12); ax.tick_params(labelleft=True)
    axes[0].set_ylabel("rebuilt, average, %"); h = [plt.Line2D([], [], color=COLOR.get(k, INK), lw=2, label=SHOWN.get(k, k) or "all") for k in (None, *KINDS)] + [plt.Line2D([], [], color=INK2, lw=2, ls=q, label=f"seed {s}") for s, q in ((1, "-"), (2, (0, (2, 2))))]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(.04, .915), ncol=7, frameon=False, fontsize=9.5); fig.suptitle("What is lost when features are taken out one at a time", x=.045, y=.99, ha="left", fontsize=15); fig.text(.045, .925, f"Average share rebuilt of the {len(AVERAGED)} columns, by what each is worked out from. A feature still in counts as 100%. 59 and 60 are left out, 19 counts by its size.", fontsize=10, color=INK2); fig.subplots_adjust(left=.055, right=.98, top=.82, bottom=.09); save(fig, f, 110)


def answer(N):
    A, B, F, U = (N[k] for k in "ABFU"); own = lambda l, k: pc(1 - A[(A.kind == "back") & (A.layer == l) & (A.side == "both") & (A.feature.map(num) == k)].replaceable.mean()); al = lambda l, k, q=None: pc((mean(point(B, l, 1, k), 1, q) + mean(point(B, l, 2, k), 2, q)) / 2); real = [c for c in N["out"] if c not in BESIDE]; low = real[0]; one = lambda l, k: pc(F[l].seed_1[next(c for c in LIST if num(c) == k)])
    return f"""## Plain answer

- **Hardly anything was lost by dropping features in step 2.** Both lists together rebuild the {len(real)} dropped columns that aren't saved beside at {pc(min(U.seed_1[c] for c in real))} or better. The lowest is {low}, which needs his body weight.
- **Can't be rebuilt well: {short(N["poor"])}** ({pc(U.seed_1[N["poor"][0]])}). 59 is just over the line ({pc(U.seed_1[BESIDE[0]])}). Both are places in the play and are saved beside each window anyway, so they aren't lost.
- **Speed: 7, 17 and 36 have something of their own** ({own("speed", "7")}, {own("speed", "17")} and {own("speed", "36")}). For 17, noise could explain most of it. The other 5 can be guessed at 97% or more from the rest.
- **Angle: 24 and 53 have the most of their own** ({own("angle", "24")} and {own("angle", "53")}). 20 has {own("angle", "20")}, and noise could explain most of that. 34, 36 and 38 can each be guessed at 99% from the rest, because 38 is worked out from 34 and 36. With 38 out, 34 falls to 89% and 36 to 58%.
- **Where the curve drops:** in speed, from {al("speed", 5)} with 5 features to {al("speed", 4)} with 4 (1 average speed goes) and {al("speed", 3)} with 3 (36 goes). In angle, from {al("angle", 5)} with 5 to {al("angle", 4)} with 4 (34 goes) and {al("angle", 3)} with 3 (20 goes).
- **Both seeds agree everywhere.** The largest gap is {100 * max(N["gap"], N["gapB"]):.1f} points, and the order is the same. Nothing is marked unsteady.
- Nothing was dropped. **You pick the list for each layer.**"""


def reading(N):
    F = N["F"]; r = lambda l, k: pc(F[l].seed_1[next(c for c in LIST if num(c) == k)])
    return f"""**Reading it**
- **Easy to guess doesn't mean useless.** Two features that explain each other both look replaceable, but only one of them can go. That is why the order below matters more than this table.
- **"Could be noise" says little when almost nothing is a feature's own.** For 9, 10, 34, 36, 38 and 41a there is about 1% or less to explain. It matters for 17 and 20. It is a "could be", not proof: noise measured in step 1 isn't always the same noise the model misses.
- **24 is not marked, but it is noisy.** Noise is {pc(1 - .789 ** 2)} of it, a bit under half of what is its own.
- **The straight line is far behind for 1, 15, 17, 20 and 36,** so those links are real but bent.
- **The layers aren't fully separate.** The angle list guesses 1 average speed at {r("angle", "1")}, and the speed list guesses 20 net turn, size only at {r("speed", "20")}. The turning in the speed list comes mostly through 36: without it, turning falls from 70 to 39%."""


def limits(N):
    return """## What this step can't tell

- **If a feature is useful.** Something of its own can still say nothing about football. That is step 4.
- **If the order is the best one.** It takes out one at a time, never two together. Taking out 38 first or 36 first is almost a tie in the angle layer (99.6 and 99.5%), and the rest of the order could then differ.
- **If the model missed a link.** A stronger model could guess more, so "its own" may be a bit too high.
- **How large a miss is in real units.** Everything is in ranks, so a miss among slow windows counts as much as one among fast ones.
- The ranges are narrow because there are many windows. They cover other players from the same data, not other seasons or trackers.

## Choices that weren't in the request

1. Ranks are guessed, not the raw values, as in step 2.
2. One model for games and combine together, scored apart.
3. 40,000 learning windows per seed. Other learning windows change nothing by more than 0.4 points (see the checks).
4. "Could be noise" = noise is half or more of what is its own. "Can't be rebuilt well" = under 80%.
5. 41a and 41b both count in the averages. So does 19, whose size is exactly 20.
6. Sliding windows: the main table and the order, not the curve."""


def main():
    d = out_dir(load_config(), "reports", "v3", "features"); od = d / "step3"; A, O, B, K = (pd.read_csv(od / f"{f}.csv") for f in ("adds", "order", "rebuilt", "checks")); assert not K.wrong.any(); step1 = pd.read_csv(d / "step1/features.csv"); curve(B, od / "curve.png")
    def main_table(kind, l):
        kept = step1[step1.kind == {"back": "back to back", "sliding": "sliding"}[kind]].set_index("feature").order_05; rows = []
        for c in LAYERS[l]:
            a, b = (A[(A.kind == kind) & (A.layer == l) & (A.feature == c) & (A.side == "both") & (A.seed == s)].iloc[0] for s in (1, 2)); own = 1 - (a.replaceable + b.replaceable) / 2; noise = 1 - kept[c] ** 2; m = (["could be noise"] if noise >= own / 2 else []) + (["unsteady"] if abs(a.replaceable - b.replaceable) > UNSTEADY else [])
            rows.append({"Feature": c, "Replaceable, seed 1 / 2": f"{pc1(a.replaceable)} / {pc1(b.replaceable)}", "95% range, seed 1": f"{pc1(a.low)} to {pc1(a.high)}", "95% range, seed 2": f"{pc1(b.low)} to {pc1(b.high)}", "Straight line, seed 1 / 2": two(a.line, b.line), "Its own": pc1(own), "Noise in it": pc1(noise), "Mark": ", ".join(m)})
        return rows
    def sides(l): v = lambda c, g, s: A[(A.kind == "back") & (A.layer == l) & (A.feature == c) & (A.side == g) & (A.seed == s)].replaceable.iloc[0]; return md(pd.DataFrame([{"Feature": c, **{g[0].upper() + g[1:] + ", seed 1 / 2": two(v(c, g, 1), v(c, g, 2)) for g in ("games", "combine")}} for c in LAYERS[l]]))
    def order(kind, l):
        Z = O[(O.kind == kind) & (O.layer == l)]; go = {s: list(Z[(Z.order_of_seed == s) & Z.goes].feature) for s in (1, 2)}; rows = []
        for s in (1, 2) if go[1] != go[2] else (1,):
            for z in Z[(Z.order_of_seed == s) & Z.goes].itertuples(): q = Z[(Z.order_of_seed == s) & (Z.step == z.step) & ~Z.goes].nlargest(1, f"seed_{s}").iloc[0]; rows.append({**({"Order of": f"seed {s}"} if go[1] != go[2] else {}), "Step": z.step + 1, "Goes out": z.feature, "Replaceable then, seed 1 / 2": f"{pc1(z.seed_1)} / {pc1(z.seed_2)}", "Next closest": f"{q.feature} ({pc1(q[f'seed_{s}'])})"})
        last = {s: [c for c in LAYERS[l] if c not in go[s]] for s in (1, 2)}; return md(pd.DataFrame(rows)) + f"\n\nThe last 3: {short(last[1])}" + ("" if last[1] == last[2] else f" (seed 1), {short(last[2])} (seed 2)") + (". Both seeds take them out in the same order." if go[1] == go[2] else ". **The seeds split** at step " + str(next(i for i in range(len(go[1])) if go[1][i] != go[2][i]) + 1) + ".")
    def lost(l):
        rows = []; same = all(set(O[(O.kind == "back") & (O.layer == l) & (O.order_of_seed == 1) & O.goes & (O.step == i)].feature) == set(O[(O.kind == "back") & (O.layer == l) & (O.order_of_seed == 2) & O.goes & (O.step == i)].feature) for i in range(9))
        for o in (1,) if same else (1, 2):
            for k in range(len(LAYERS[l]), 2, -1): Z = point(B, l, o, k); w = Z.loc[AVERAGED]; worst = w.assign(m=(w.seed_1.clip(lower=0) + w.seed_2.clip(lower=0)) / 2).nsmallest(5, "m"); rows.append({**({} if same else {"Order of": f"seed {o}"}), "Still in": k, "Which": short([c for c in LAYERS[l] if Z.in_list[c]]), "All": two(mean(Z, 1), mean(Z, 2)), **{SHOWN.get(q, q).capitalize(): two(mean(Z, 1, q), mean(Z, 2, q)) for q in KINDS}, "5 worst": ", ".join(f"{num(c)} ({pc(r.m)})" for c, r in worst.iterrows())})
        return md(pd.DataFrame(rows))
    F = {"speed": point(B, "speed", 1, 8), "angle": point(B, "angle", 1, 6), "both": point(B, "both", 0, len(BOTH))}; G = {g: point(B, "both", 0, len(BOTH), g) for g in ("games", "combine")}; U = F["both"]; out = [c for c in LIST if c not in BOTH]; out = sorted(out, key=lambda c: min(U.seed_1[c], U.seed_2[c])); poor = [c for c in out if min(U.seed_1[c], U.seed_2[c]) < GOOD]
    cell = lambda Z, c: "in the list" if Z.in_list[c] else two(Z.seed_1[c], Z.seed_2[c]); dropped = md(pd.DataFrame([{"Dropped feature": nice(c), "Worked out from": SHOWN.get(FROMS[c], FROMS[c]), "Both lists": f"{pc1(U.seed_1[c])} / {pc1(U.seed_2[c])}", "Games": cell(G["games"], c), "Combine": cell(G["combine"], c), "Speed list": cell(F["speed"], c), "Angle list": cell(F["angle"], c), "Mark": "**can't be rebuilt well**" if c in poor else ""} for c in out]))
    by = md(pd.DataFrame([{"Worked out from": SHOWN.get(q, q) or "**All**", "Columns": len(L := [c for c in AVERAGED if q in (None, FROMS[c])]), "of them dropped": sum(c in out for c in L), **{n: two(mean(F[l], 1, q), mean(F[l], 2, q)) for n, l in (("Speed list", "speed"), ("Angle list", "angle"), ("Both lists", "both"))}, "Both lists, dropped ones only": "-" if not (dr := [c for c in L if c in out]) else two(U.loc[dr, "seed_1"].mean(), U.loc[dr, "seed_2"].mean())} for q in (*KINDS, None)]))
    T = {(k, l): main_table(k, l) for k in ("back", "sliding") for l in LAYERS}; gap = max(abs(g.replaceable.iloc[0] - g.replaceable.iloc[1]) for _, g in A[A.side == "both"].groupby(["kind", "layer", "feature"])); gB = B[(B.side == "both")]; gapB = (gB.seed_1 - gB.seed_2).abs().max(); odd = gB[(gB.seed_1 - gB.seed_2).abs() > UNSTEADY]
    N = dict(A=A, B=B, F=F, poor=poor, out=out, U=U, pc=pc, pc1=pc1, two=two, mean=mean, nice=nice, short=short, gap=gap, gapB=gapB, odd=odd)
    (od / "report.md").write_text(f"""# v3.0 features, step 3: what does each feature add that the others don't?

{answer(N)}

## The main table

**Replaceable** = how much of the feature's spread the others in its layer can guess, on players the model hasn't seen. **Its own** = the rest. **Noise in it** = from step 1, at 0.5x. **Could be noise** = that is half or more of what is its own.

### Speed layer

{md(pd.DataFrame(T['back', 'speed']))}

### Angle layer

{md(pd.DataFrame(T['back', 'angle']))}

{reading(N)}

### Games and combine apart

{sides('speed')}

{sides('angle')}

## Taking them out one at a time

Only the order. Nothing is dropped.

### Speed layer

{order('back', 'speed')}

### Angle layer

{order('back', 'angle')}

## What is lost

![curve](curve.png)

How well the features still in rebuild all {len(LIST)} columns of step 2 (37 features, 41 has two versions). Averages leave out 59 and 60. Always seed 1 / seed 2.

### From the speed list

{lost('speed')}

### From the angle list

{lost('angle')}

### From the full lists, by what a feature is worked out from

{by}

- A feature that is in the list counts as 100%.

## Which dropped features can't be rebuilt?

From both full lists together. **Can't be rebuilt well** = under {pc(GOOD)} in either seed, a line set before the run. Always seed 1 / seed 2.

{dropped}

## Sliding windows

### Speed layer

{md(pd.DataFrame(T['sliding', 'speed']))}

{order('sliding', 'speed')}

### Angle layer

{md(pd.DataFrame(T['sliding', 'angle']))}

{order('sliding', 'angle')}

{limits(N)}

## Checks

{md(pd.DataFrame({"Check": K.check, "Wrong": K.wrong.map('{:,}'.format), "Of": K.of.map('{:,}'.format), "Note": K.note.fillna("")}))}

Every number: `adds.csv` (main table), `order.csv` (the order), `rebuilt.csv` (what is lost, also for games and combine).
""")
    print("report written; can't be rebuilt:", short(poor), f"; largest gap between seeds {gap:.3f}, rebuilding {gapB:.3f}")


if __name__ == "__main__":
    main()
