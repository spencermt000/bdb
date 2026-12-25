"""v3.0 features, step 2: the two grids and the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.feat3_related_report     -> out/reports/v3/features/step2/grid.png, tells.png, report.md"""
import numpy as np
import pandas as pd

from .check1_setup_report import md
from .common import load_config, out_dir
from .feat3_related import COVER, LINE, LINES, LIST, NAMES, NEARLY, SPEEDS, STEADY, TIME, grid
from .feat3_setup import COL
from .speed_explore import INK, INK2, RAMP, plt, save

BACK = "back to back"
SPEED, TURNS, BOTH, ELSE = "speeds only", "turns only", "both", "something else"
FROM = {"1": (SPEED, "the 5 speeds"), "2": (SPEED, "the first speed"), "3": (SPEED, "the last speed"), "4": (SPEED, "the 5 speeds"), "5": (SPEED, "the 5 speeds"), "6": (SPEED, "the 4 steps of the path. A step is speed x time, so no turn is in it"), "7": (SPEED, "the 5 speeds, and his top speed in the **whole play**"), "8": (SPEED, "the 5 speeds"),
        "9": (SPEED, "the first and last speed"), "10": (SPEED, "the first and last speed"), "11": (SPEED, "the 5 speeds"), "12": (SPEED, "the 5 speeds"), "13": (SPEED, "the 4 speed changes"), "14": (SPEED, "the 4 speed changes"), "15": (SPEED, "the 4 speed changes"), "17": (SPEED, "the first, middle and last speed"),
        "19": (TURNS, "the 4 turns, with their side"), "20": (TURNS, "the 4 turns"), "21": (TURNS, "the 4 turns"), "22": (TURNS, "the 4 turns"), "23": (BOTH, "the 4 turns ÷ the distance run"), "24": (TURNS, "the 4 turns"), "27": (BOTH, "the 5 points of the path ÷ the distance run"), "28": (BOTH, "the first and last point of the path"), "29": (BOTH, "the first and last point ÷ the distance run"),
        "34": (BOTH, "speed x turn"), "35": (BOTH, "speed x turn"), "36": (BOTH, "speed changes, and speed x turn"), "37": (BOTH, "speed changes, and speed x turn"), "38": (BOTH, "speed changes, and speed x turn"), "39": (BOTH, "the first and last speed ÷ the 4 turns"), "40": (ELSE, "the 5 speeds, and **body weight**"), "41a": (SPEED, "speed x speed change"), "41b": (ELSE, "speed x speed change, and **body weight**"),
        "44": (SPEED, "the 5 speeds"), "53": (ELSE, "the first and last point, the distance run, and **where he started**"), "59": (ELSE, "**place in the play:** the path before the window"), "60": (ELSE, "**place in the play:** where he started and where the window starts"), "58": (ELSE, "**place in the play:** the time")}


def picture(G, order, fams, f, title, sub, both):
    G = G.loc[order, order]; n = len(order); fig, ax = plt.subplots(figsize=(17, 14.6)); ax.grid(False); im = ax.imshow(G.to_numpy(float).clip(0, 1), cmap=RAMP, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            v = G.iat[i, j]
            if i != j and v >= .5: ax.text(j, i, f"{v:.2f}".lstrip("0") if v < .995 else "1", ha="center", va="center", fontsize=7, color="white" if v > .62 else INK)
        ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, color="#f0efec"))
    at = {c: i for i, c in enumerate(order)}
    for t in fams: a, b = min(at[c] for c in t), max(at[c] for c in t); ax.add_patch(plt.Rectangle((a - .5, a - .5), b - a + 1, b - a + 1, fill=False, ec="#eb6834", lw=2.4))
    ax.set_xticks(range(n), order, rotation=60, ha="right", fontsize=8.5); ax.set_yticks(range(n), order, fontsize=8.5); ax.set_xticks(np.arange(n + 1) - .5, minor=True); ax.set_yticks(np.arange(n + 1) - .5, minor=True); ax.grid(which="minor", color="#fcfcfb", lw=1); ax.tick_params(which="both", length=0); [s.set_visible(False) for s in ax.spines.values()]
    if not both: ax.set_ylabel("this feature tells ...", fontsize=11); ax.set_xlabel("... this much about this feature", fontsize=11)
    c = fig.colorbar(im, ax=ax, shrink=.45, pad=.015); c.outline.set_visible(False); fig.suptitle(title, x=.012, y=.994, ha="left", va="top", fontsize=15); fig.text(.012, .97, sub, fontsize=10.5, color=INK2, va="top"); fig.tight_layout(rect=(0, 0, 1, .955)); save(fig, f, 100)


def main():
    d = out_dir(load_config(), "reports", "v3", "features"); od = d / "step2"; P, T, F, K = (pd.read_csv(od / f"{f}.csv") for f in ("pairs", "top_by_speed", "families", "checks")); assert not K.wrong.any(); S = pd.read_csv(d / "step1/features.csv").query("kind == @BACK").set_index("feature"); kept, blank = S.order_05, S.blank
    q = {g: P[(P.kind == BACK) & (P.group == g)] for g in ("both", "games", "combine")}; D = q["both"]; G = {g: grid(v, NAMES) for g, v in q.items()}; W = grid(D, NAMES, "tells"); fam = lambda l, k=BACK: [list(v.feature) for _, v in F[(F.kind == k) & (F.line == l)].groupby("family", sort=False)]; A = fam(LINE); used = {c for t in A for c in t}; alone = [c for c in LIST if c not in used]; r2, r3 = "{:.2f}".format, "{:.3f}".format; p0 = lambda v: f"{100 * max(v, 0):.0f}%"; num = lambda c: c.split()[0]; short = lambda L: ", ".join(num(c) for c in L) or "none"; name = lambda L: ", ".join(L)
    big = sorted(A, key=len, reverse=True); order = [c for t in big for c in t] + alone + [TIME]
    picture(G["both"], order, A, od / "grid.png", "How close every two features are", f"The larger of the two rank correlations, plus or minus ignored. 1 = the same order. Orange = a family: every pair is {LINE} or more. Numbers under 0.5 are left out. Back to back, games and combine half each.", True); picture(W, order, A, od / "tells.png", "How much one feature tells about another", "Read a row: how much of the column's spread the row's feature explains, on players not used for it. Not the same in both directions. Orange = the families. Numbers under 0.5 are left out.", False)
    worked = md(pd.DataFrame([{"Feature": c, "Worked out from": FROM[num(c)][0], "In detail": FROM[num(c)][1]} for c in NAMES]))
    tab = []
    for i, t in enumerate(A, 1):
        rows = []
        for c in t: o = [x for x in t if x != c]; near = [x for x in LIST if x not in t and G["both"].at[c, x] >= LINE]; rows.append({"Feature": c, "Order kept, 0.5x": r2(kept[c]), "Blank": f"{blank[c]:.0f}%", "Weakest link in the family": r2(min(G["both"].loc[c, o])), "It tells about the others (lowest to highest)": f"{p0(min(W.loc[c, o]))} to {p0(max(W.loc[c, o]))}", "They tell about it (lowest to highest)": f"{p0(min(W.loc[o, c]))} to {p0(max(W.loc[o, c]))}", "Also close to, outside": short(near)})
        lo = {g: min(G[g].at[x, y] for x in t for y in t if x != y) for g in ("games", "combine")}; tab.append(f"### Family {i}: {short(t)}\n\nWeakest pair in games {lo['games']:.2f}, in the combine {lo['combine']:.2f}.\n\n{md(pd.DataFrame(rows))}")
    one = [(a, b, x, y, z) for r in D.itertuples() for a, b, x, y, z in ((r.a, r.b, r.a_tells_b, r.b_tells_a, r.close), (r.b, r.a, r.b_tells_a, r.a_tells_b, r.close)) if x >= COVER > y]; cov = md(pd.DataFrame([{"This one": a, "covers": b, "It tells": p0(x), "The other way": p0(y), "Closeness": r2(z)} for a, b, x, y, z in one]))
    L = D[(D.a != TIME) & (D.b != TIME)]; near = L[(L.close >= NEARLY) & (L.close < LINE)].sort_values("close", ascending=False); mark = lambda r: min(kept[r.a], kept[r.b]) < STEADY; maybe = [r for r in near.itertuples() if mark(r)]; copy = md(pd.DataFrame([{"Pair": f"{r.a} / {r.b}", "Closeness": f"{r.close:.3f}", "Order kept": f"{kept[r.a]:.3f} / {kept[r.b]:.3f}", "Mark": "could be a copy" if mark(r) else ""} for r in near.itertuples()]))
    single = md(pd.DataFrame([{"Feature": c, "Order kept, 0.5x": r2(kept[c]), "Blank": f"{blank[c]:.0f}%", "Closest to": (z := G["both"].loc[c, LIST].drop(c)).idxmax(), "Closeness": r2(z.max())} for c in alone])); tm = G["both"].loc[TIME, LIST].sort_values(ascending=False)
    lines = md(pd.DataFrame([{"Line": l, "Families": len(fam(l)), "Which": "; ".join(short(t) for t in fam(l)), "Not in a family": short([c for c in LIST if c not in {x for t in fam(l) for x in t}])} for l in LINES]))
    t = T[T.kind == BACK]; sp = t.pivot(index=["a", "b"], columns="group", values="close"); keys = list(dict.fromkeys(zip(t.a, t.b))); speed = md(pd.DataFrame([{"Pair": f"{a} / {b}", "All": r2(G["both"].at[a, b]), **{s[0].upper() + s[1:]: r2(sp.loc[(a, b), s]) for s in SPEEDS}} for a, b in keys])); g2 = md(pd.DataFrame([{"Pair": f"{r.a} / {r.b}", "Both": r3(r.close), "Games": r3(G["games"].at[r.a, r.b]), "Combine": r3(G["combine"].at[r.a, r.b])} for r in L.sort_values("close", ascending=False).itertuples() if len({r.close >= LINE, G["games"].at[r.a, r.b] >= LINE, G["combine"].at[r.a, r.b] >= LINE}) > 1]))
    sl = grid(P[(P.kind != BACK) & (P.group == "both")], NAMES); df = (sl - G["both"]).abs(); at = df.stack().idxmax(); same = {l: fam(l) == fam(l, "sliding") for l in LINES}
    (od / "report.md").write_text(f"""# v3.0 features, step 2: how related are they?

## Plain answer

- **Most of the features are copies of another one.** At the 0.9 line, {len(used)} of the {len(LIST)} columns fall into {len(A)} families. The other {len(alone)} are in no family: {name(alone)}.
- **Two of those {len(alone)} still have one near-copy:** 14 hardest speed-up is {r2(G['both'].at[COL['14'], COL['9']])} close to 9 net speed change, and 15 hardest brake is {r2(G['both'].at[COL['15'], COL['44']])} close to 44 when he's slowest. They don't fit the rest of those families.
- **The two largest families:** {len(big[0])} features that all say how fast he is ({short(big[0])}), and {len(big[1])} that all say how much he turns ({short(big[1])}).
- **Some copies only go one way.** Two features can be close only when plus and minus are ignored. 9 net speed change tells {p0(W.at[COL['9'], COL['11']])} about 11 speed range, but 11 tells only {p0(W.at[COL['11'], COL['9']])} about 9, because it can't say if he sped up or slowed down. The same goes for 10 against 12, and for 19 against every other turning feature. **In those families it matters which one stays.**
- **{len(maybe)} pairs just under the line could still be copies,** hidden by noise.
- Nothing was dropped and no feature was marked as the best. **You pick who stays, and make the split into speed and angle.**

## What each feature is worked out from

Facts from the definitions (§4.2), not a proposal for the layers.

{worked}

## The families, at 0.9

In a family, **every** pair is 0.9 or closer. "Order kept" and "Blank" are from step 1.

{chr(10).join(x + chr(10) for x in tab)}
**Reading it**
- **It tells about the others:** how much of the others' spread this one explains, on players not used for it. A low number means it is missing something that another one has.
- **They tell about it:** low means the others can't replace it.
- **Also close to, outside:** 0.9 or closer to a feature of another family, but not to all of that family.

### Not in a family

{single}

**58 time since the start** (its own row) is closest to {name(tm.index[:2])}: {tm.iloc[0]:.2f} and {tm.iloc[1]:.2f}. Everything else is under {tm.iloc[2] + .005:.2f}.

## The full grid

![grid](grid.png)

![tells](tells.png)

## One-way covers

This one tells 81% or more about the other, and the other way it is less. 81% is what a rank correlation of 0.9 would give.

{cov}

- 39 speed lost per degree turned and 44 when he's slowest are easy to cover, because they take the same value in more than half of the windows.

## Just under the line: 0.80 to 0.90

**Could be a copy** = one of the two has order kept under 0.95, so noise may hide how close they are.

{copy}

## Other lines

{lines}

- The way families are joined matters a little. The two closest groups go together first, so a feature that fits two families ends up in one. "Also close to" shows the other.

## The 30 closest pairs, by speed

{speed}

- **Start, end, highest and lowest speed are only near-copies over the whole range of speeds.** Among windows of about the same speed they differ clearly: 4 and 5 are {r2(sp.loc[(COL['4'], COL['5']), SPEEDS[0]])} close under 2 yd/s, and {r2(G['both'].at[COL['4'], COL['5']])} over all windows. Part of that drop is normal, because a narrow range always lowers a correlation.
- The turning pairs, 11 / 13, 9 / 11, 34 / 35 and 36 / 37 stay close at every speed.

## Games and combine apart

Pairs that are over 0.9 in one and under it in another:

{g2}

- 7 % of his top speed in that play is a near-copy of the speeds in the combine, but not in games.

## Sliding windows

{'The families are the same at all three lines' if all(same.values()) else 'The families are the same at ' + ' and '.join(str(l) for l in LINES if same[l]) + ', and differ at ' + ' and '.join(str(l) for l in LINES if not same[l]) + ' (' + '; '.join('sliding: ' + ' | '.join(short(t) for t in fam(l, 'sliding') if t not in fam(l)) for l in LINES if not same[l]) + ')'}. The largest change for any pair is {df.max().max():.2f} ({num(at[0])} and {num(at[1])}).

## What this step can't tell

- **If a feature is useful.** Two features can both be useless and still be different.
- **If a mix of features replaces one.** This only looks at two at a time. For example, 9 is exactly 3 - 2, but it isn't close to either of them. That is step 3.
- **How blank windows compare.** A pair only uses windows where both have a value. For 39 and 44 that is {100 * D.windows[(D.a == COL['39']) & (D.b == COL['44'])].iloc[0] / D.windows.max():.0f}% of windows, mostly slower and more bent movement.
- **Close isn't the same.** At 0.9, about a fifth of the spread is still different.
- Rank correlations on windows: a player has many windows, so small differences between two numbers in the tables don't mean much.

## Choices that weren't in the request

1. Families are joined closest first.
2. "Covers" = 81% one way and less the other way.
3. "Just under 0.9" = 0.80 to 0.90. Order kept is the 0.5x number for games and combine together.
4. 58 is in the grids, but in no family.
5. In "how much A tells about B", equal values stay in one group, so features with few values have fewer than 20 groups.

## Checks

{md(pd.DataFrame({"Check": K.check, "Wrong": K.wrong.map('{:,}'.format), "Of": K.of.map('{:,}'.format)}))}

Every pair, also for games, combine and sliding: `pairs.csv`. Families at every line: `families.csv`.
""")
    print("report written", len(maybe), short(alone))


if __name__ == "__main__":
    main()
