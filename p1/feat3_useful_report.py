"""v3.0 features, step 4: the picture and the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.feat3_useful_report     -> out/reports/v3/features/step4/without.png, report.md"""
import pandas as pd

from . import feat3_useful as U
from .check1_setup_report import md
from .common import load_config, out_dir
from .feat3_adds_report import AVERAGED, FROMS, KINDS, SHOWN, nice, num, pc
from .fixed4seq_run import POS
from .speed_explore import INK2, plt, save

TESTS = ("routes", "drills", "position"); T_ = {"routes": "Routes (WR)", "drills": "Drills", "position": "Position"}
sg = lambda v: f"{v:+.1f}"; clear = lambda r: r.low > 0 or r.high < 0


def picture(O, f):
    q = O[(O.kind == "without")]; keys = list(dict.fromkeys(zip(q.a, q.b))); y, at, last = {}, 0., None
    for a, b in keys: at += 0 if last in (None, b) else .9; y[a] = at; at += 1; last = b
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.6), sharey=True); lim = 6.4
    for ax, t in zip(axes, TESTS):
        for r in q[q.test == t].itertuples(): ax.plot([r.low, r.high], [y[r.a]] * 2, color="#2a78d6", lw=2, solid_capstyle="round"); ax.plot(r.diff_, y[r.a], "o", ms=8, color="#2a78d6", mec="#fcfcfb", mew=1.2); ax.text(max(r.high, r.diff_) + .25, y[r.a], sg(r.diff_), va="center", fontsize=9, zorder=5, bbox={"fc": "#fcfcfb", "ec": "none", "pad": 1})
        ax.axvline(0, color=INK2, lw=1); ax.set_xlim(-lim, 4); ax.set_title(T_[t], loc="left", fontsize=12); ax.set_xlabel("points, without it - with it"); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(y.values()), [f"{a.split(' list')[0]}, without {U.name(a.split()[-1])}" for a in y], fontsize=9.5); axes[0].invert_yaxis(); fig.suptitle("What happens when one feature is taken out", x=.01, y=.985, ha="left", fontsize=15); fig.text(.01, .925, "How often the same route, drill or position is the closer play. Left of 0 = worse without it. Lines = 95% range over players.", fontsize=10, color=INK2); fig.subplots_adjust(left=.275, right=.985, top=.84, bottom=.08, wspace=.07); save(fig, f, 110)


def main():
    d = out_dir(load_config(), "reports", "v3", "features"); od = d / "step4"; R, O, L, SC, SZ, K, H = (pd.read_csv(od / f"{f}.csv") for f in ("results", "differences", "lost", "scaling", "sizes", "checks", "empty_pairs")); assert not K.wrong.any(); O = O.rename(columns={"diff": "diff_"}); M = O[(O.check == "main") & (O.what == "closer") & O.test.isin(TESTS)]; picture(M, od / "without.png")
    val = {(r.check, r.test, r.what, r.row): r for r in R.itertuples()}; dif = {(r.check, r.test, r.what, r.a, r.b): r for r in O.itertuples()}
    v = lambda r, t, w="closer", c="main": f"{val[c, t, w, r].value:.1f}" if (c, t, w, r) in val else "same"
    vr = lambda r, t: f"{val['main', t, 'closer', r].value:.1f} ({val['main', t, 'closer', r].low:.1f} to {val['main', t, 'closer', r].high:.1f})"
    x = lambda a, b, t, c="main": dif[c, t, "closer", a, b]; xs = lambda a, b, t, c="main": sg(x(a, b, t, c).diff_); xr = lambda a, b, t: "same" if ("main", t, "closer", a, b) not in dif else f"{sg((r := x(a, b, t)).diff_)} ({sg(r.low)} to {sg(r.high)})" + ("" if clear(r) else ", unclear")
    # tables
    top = md(pd.DataFrame([{"Row": r, **{T_[t]: vr(r, t) for t in TESTS}, "10 closest: routes": v(r, "routes", "ten"), "drills": v(r, "drills", "ten"), "position": v(r, "position", "ten")} for r in (*U.MAIN, U.SIX, U.AVG, U.TYPES)] + [{"Row": "chance", **{T_[t]: "50" for t in TESTS}, "10 closest: routes": v("chance", "routes", "ten"), "drills": v("chance", "drills", "ten"), "position": v("chance", "position", "ten")}]))
    diffs = lambda kind: md(pd.DataFrame([{"Row": a, "Against": b, **{T_[t]: xr(a, b, t) for t in TESTS}} for a, b, k in U.differences() if k == kind]))
    alone = md(pd.DataFrame([{"Feature alone": U.name(r.split()[0]), **{T_[t]: vr(r, t) for t in TESTS}} for r in U.rows() if r.endswith(" alone")])); every = md(pd.DataFrame([{"Row": r, **{f"{t}, {w}": v(r, t, w) for w in ("closer", "ten") for t in TESTS}} for r in (*U.rows(), U.SIX, U.AVG, U.TYPES)]).rename(columns=lambda c: c.replace("ten", "10 closest")))
    seeds = md(pd.DataFrame([{"Row": a, "Against": b, **{T_[t]: " / ".join(xs(a, b, t, c) for c in ("main", "seed 1", "seed 2")) for t in TESTS}} for a, b, k in U.differences() if k in ("without", "added back", "swap")]))
    logs = md(pd.DataFrame([{"Row": a, **{T_[t]: f"{xs(a, b, t)} / {xs(a, b, t, 'no logs')}" for t in TESTS}} for a, b, k in U.differences() if k == "without" and a.split()[-1] in U.ASKED]))
    ck = [("no logs", "features as they are, no logs"), ("start moved 2 frames", "windows start 2 frames later"), ("slip of one window", "a window may meet the one before or after"), ("labels shuffled", "labels shuffled")]; other = md(pd.DataFrame([{"Check": n, "Row": r, **{T_[t]: v(r, t, "closer", c) for t in TESTS}} for c, n in ck for r in (*U.MAIN, U.SIX) if (c, "routes", "closer", r) in val] + [{"Check": "routes cut at the throw before smoothing", "Row": r, "Routes (WR)": v(r, "routes", "closer", "cut before smoothing"), "Drills": "", "Position": ""} for r in U.MAIN]))
    B = L[(L.side == "both")]; mean = lambda l, k, s: B[(B.list == l) & B.feature.isin([c for c in AVERAGED if k in (None, FROMS[c])])][f"seed_{s}"].mean(); old = pd.read_csv(d / "step3/rebuilt.csv"); old = old[(old.side == "both") & (old.order_of_seed != 2)]; was = {"speed list": old[(old.list == "speed") & (old.features_in == 8)], "angle list": old[(old.list == "angle") & (old.features_in == 6)], "both lists": old[old.list == "both"]}; lost = md(pd.DataFrame([{"From": l, "Features": len(U.rows()[l]), "All": f"{pc(mean(l, None, 1))} / {pc(mean(l, None, 2))}", "Before, with the full list after step 2": pc(was[l][was[l].feature.isin(AVERAGED)].seed_1.mean()), **{SHOWN.get(k, k).capitalize(): f"{pc(mean(l, k, 1))} / {pc(mean(l, k, 2))}" for k in KINDS}, "5 worst": ", ".join(f"{num(r.feature)} ({pc(r.seed_1)})" for r in B[(B.list == l) & B.feature.isin(AVERAGED)].nsmallest(5, "seed_1").itertuples())} for l in U.MAIN]))
    both = B[B.list == "both lists"].set_index("feature"); poor = [c for c in both.index if min(both.seed_1[c], both.seed_2[c]) < .8]; four = ", ".join(f"{num(S)} {pc(both.seed_1[S])}" for S in (U.name(k) for k in ("10", "15", "38", "41a")))
    scale = md(pd.DataFrame([{"Feature": r.feature, "Prepared": {"plain": "as it is", "log": "log(value + floor)", "sign x log": "sign x log(1 + size / floor)"}[r.prepared], "Floor": "" if r.prepared == "plain" else f"{r.floor:.2f}", "Lopsided before / after": f"{r._7:.1f} / {r._8:.1f}", "Cut off": f"{r._9:.1f}%", "Blank": f"{r._10:.0f}%"} for r in SC.itertuples()]))
    pos = md(pd.DataFrame([{"Row": r, **{p: v(r, p) for p in POS}} for r in (*U.MAIN, *(f"speed list without {k}" for k in ("17", "36")), *(f"angle list without {k}" for k in ("24", "36")), U.SIX, U.AVG)])); size = md(SZ[SZ.check == "main"][["test", "plays", "players", "labels"]].rename(columns=str.capitalize)); n = len(M); hit = sum(clear(r) for r in M.itertuples()); tiny = sum(clear(r) and abs(r.diff_) < 1 for r in M.itertuples()); s_, a_, b_ = U.MAIN
    def say(k, l): a = f"{l} without {k}"; return ", ".join(f"{t} {xs(a, l, t)}" + ("" if clear(x(a, l, t)) else " (unclear)") for t in TESTS)
    (od / "report.md").write_text(f"""# v3.0 features, step 4: are the lists useful?

How often is the play with the same route, drill or position the closer one? **50% is chance.** Differences are in points.

## Plain answer

- **Both lists say something about football.** Speed list: routes {v(s_, 'routes')}%, drills {v(s_, 'drills')}%, position {v(s_, 'position')}%. Angle list: {v(a_, 'routes')}, {v(a_, 'drills')} and {v(a_, 'position')}%.
- **Together they do about as well as layer 4's 6 features on routes ({v(b_, 'routes')} and {v(U.SIX, 'routes')}%) and drills ({v(b_, 'drills')} and {v(U.SIX, 'drills')}%), and better on position ({v(b_, 'position')} and {v(U.SIX, 'position')}%).**
- **Average speed alone is hard to beat.** It does better than both lists on drills ({v(U.AVG, 'drills')}%) and better than both together on position ({v(U.AVG, 'position')}%). On routes it gets {v(U.AVG, 'routes')}%, and the difference is unclear. Among the 10 closest plays the lists do find more: {v(b_, 'routes', 'ten')} against {v(U.AVG, 'routes', 'ten')}% for routes and {v(b_, 'drills', 'ten')} against {v(U.AVG, 'drills', 'ten')}% for drills.
- **Your three:**
  - **17 first half against second half, taken out of speed:** {say('17', s_)}. All three go up without it.
  - **24 tightening or opening up, taken out of angle:** {say('24', a_)}. All three go up without it. For routes and position most of that comes from the log (without logs {xs('angle list without 24', a_, 'routes', 'no logs')} and {xs('angle list without 24', a_, 'position', 'no logs')}). For drills it doesn't.
  - **36 average total acceleration:** taken out of speed: {say('36', s_)}. Taken out of angle: {say('36', a_)}. All go down. It matters most for position in the angle list. In both lists together: {say('36', b_)}.
- **7's top speed got almost no help from after the throw.** In the lists the whole-play version changes routes and position by {max(abs(x(f'{l}, 7 from the whole play', l, t).diff_) for l in (s_, b_) for t in ('routes', 'position')):.1f} points at most, and the difference is unclear.
- **The lists still rebuild nearly everything:** both together {pc(mean(b_, None, 1))} of the 37 features on average, the same as before step 3.
- **A feature that lowers a score here isn't a bad feature.** It can describe something real that routes, drills and position don't depend on. These scores check the lists, they don't choose them.

## First: what is lost with these exact lists

Seed 1 / seed 2. Averages leave out 59 and 60, and 19 counts by its size, as in step 3.

{lost}

- The 4 features that stopped after step 3 are rebuilt by both lists together: {four}.
- Under 80% from both together: {', '.join(nice(c) for c in poor)} ({pc(both.seed_1[poor[0]])}). It is saved beside each window.

## The lists next to the old numbers

With the 95% range over players. **10 closest** = share of the 10 closest plays with the same label.

{top}

- The three old rows were made again here and match the saved numbers exactly.
- Layer 4 has 6 features, the lists 5, 5 and 9.

{diffs('before')}

- "Unclear" = the range includes 0.

## Taking out one feature

![without](without.png)

{diffs('without')}

**With logs / without logs,** for the three you asked about:

{logs}

- **17 and 24 are close to 0 in many windows.** The log spreads small values out, so small, partly noisy differences count for more. That is why both versions are here.
- **36 is in both lists.** In both lists together it counts once, so taking it out of only one of them changes nothing. The row "both lists without 36" takes it out of both.

## Adding back, and 41a in place of 9

{diffs('added back')}

{diffs('swap')}

- For angle, adding 38 back gives the full list after step 2.
- 41a in place of 9 scores a little higher in all three. The step 3 reasons for 9 (simpler, less noise) aren't tested by this.

## Both lists together, and each list alone

{diffs('both')}

- **More features isn't always better here.** Every feature counts the same, so the angle features take weight away from the speed features. For position, both together do worse than speed alone.

## 7 and the throw

The main rows use his top speed up to the throw. Here is the whole play against that.

{diffs('throw')}

- Drills have no throw, so nothing changes there.
- Among the 10 closest, the whole play helps position by about 1 point, so there is a little help from after the throw.

## Each feature alone

{alone}

## Seeds

All plays (position: pick 1) / seed 1 / seed 2.

{seeds}

- Routes and drills used every play before, so there was nothing to pick. Seeds 1 and 2 each use a random two thirds of the plays, so they overlap and look a bit steadier than they are. For position they are the two other random picks from before.

## How many differences are luck?

**{hit} of the {n} differences in the tables above have a range that leaves out 0. About {n * .05:.0f} would be expected by luck alone,** so most aren't luck. They overlap a lot, though: many rows share the same features and plays. And {tiny} of the {hit} are under 1 point. Clear doesn't mean large.

## By position, drills

{pos}

{size}

## Other checks

{other}

## How each feature was prepared

Then cut off at 0.1 and 99.9% and divided by the spread. Every feature in a row has the same weight.

{scale}

- **Floor** = the middle size that tracking noise (0.5x) gives on straight steady runs.
- 1, 7, 38 and 53 go in as they are, because they have limits. 53 is still lopsided: most windows go nearly straight away from the start.
- 10, 15, 38 and 41a are only used in the "added back" and "in place of 9" rows.

## What this step can't tell

- **If a list describes movement well.** It only shows whether same routes, drills and positions end up close.
- **Position isn't pure movement.** A receiver and a lineman have different jobs, so their speeds differ. That is why average speed alone does well.
- **What a better weighting would give.** Every feature counts the same here, as in layer 4.
- **Direction is not used,** and neither is the side of a turn.
- **Nothing here is a fresh test.** Steps 1 to 3 used the same development players. The ranges cover other players like these, not other seasons.

## Choices that weren't in the request

1. Routes are smoothed on the whole play, as before. Cutting at the throw first gives the same (see Other checks).
2. A moving window against a still one gets the average gap between two random moving windows with the same features. Layer 4 used a slightly different average.
3. Two plays with no window to compare get the average gap. It only happens with 53 alone, in {int(H[(H.check == 'main') & (H.test == 'routes')].iloc[0, 3]) if len(H) else 0} of {int(H[(H.check == 'main') & (H.test == 'routes')].iloc[0, 4]):,} pairs for routes.
4. Rows for both lists without 17 and without 24, and the rows without logs for your three.
5. Scaling is set on back-to-back windows that aren't still. Layer 4 also left out its slowest pieces.

## Checks

{md(pd.DataFrame({"Check": K.check, "Wrong": K.wrong.map('{:,}'.format), "Of": K.of.map('{:,}'.format), "Note": K.note.fillna("")}))}

## Every row

{every}

Everything: `results.csv`, `differences.csv` (all with ranges), `lost.csv`, `scaling.csv`.
""")
    print("report written", hit, "of", n, "clear,", tiny, "under 1 point; poor:", poor)


if __name__ == "__main__":
    main()
