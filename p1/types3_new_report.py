"""v3.0 analyses 6: the report, old next to new (CLAUDE_v3.0_analyses.md section 13).

    .venv/bin/python -m p1.types3_new_report"""
import pandas as pd

from .common import load_config, out_dir

L3, LAY = (.5, .75, 1.), ("speed", "angle")
MIX = "9 no squeeze, 20 larger floor"


def md(rows): return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True)


def main():
    old = out_dir(load_config(), "reports", "v3", "analyses"); od = old / "6_new_types"; rd = lambda f: {"old": pd.read_csv(old / f), "new": pd.read_csv(od / f)}; P = ("old", "new")
    A, E, R, LN, M, N, T4, SZ = map(rd, ("1_same_types/agreement.csv", "2_what_fixed_misses/events_table.csv", "3_reading_a_play/runs.csv", "3_reading_a_play/lengths.csv", "3_reading_a_play/same_later.csv", "3_reading_a_play/noise.csv", "4_the_types/types.csv", "1_same_types/sizes.csv"))
    S = pd.read_csv(od / "5_slow_types/types.csv"); G = pd.read_csv(od / "5_slow_types/groups.csv"); FR = pd.read_csv(od / "5_slow_types/from_old_types.csv"); C = pd.read_csv(od / "6_same_label_closer/scores.csv"); C = C[C.what == "closer"].set_index(["kind", "list", "test", "version"]); ND = pd.read_csv(od / "1_same_types/near_the_line_0.75.csv")
    def one(D, col="value", **k):
        for c, v in k.items(): D = D[D[c.replace("_", " ")] == v]
        assert len(D) == 1, (k, len(D)); return D[col].iloc[0]
    ag = lambda p, l, q, g, c="value", s="both": one(A[p], c, layer=l, limit=q, side=s, group=g); run = lambda p, l, q, w, r="sliding", s="both": one(R[p], layer=l, limit=q, side=s, what=w, reading=r); no = lambda p, l, q, w, r="sliding": one(N[p], layer=l, limit=q, side="both", what=w, reading=r); ty = lambda p, l, q, r: one(SZ[p], "types", layer=l, set=r, limit=q, on="all windows", side="both")
    ab = lambda f, d=0: " → ".join(f"{f(p) + 0:.{d}f}" for p in P); two = lambda f, d=0: {f"{l}, {q:g}": ab(lambda p: f(p, l, q), d) for l in LAY for q in L3}
    ln = lambda p, l, q, r="sliding": one(LN[p][LN[p]["type"].isna()] if "type" in LN[p] else LN[p], "50%", layer=l, limit=q, reading=r)
    later = lambda p, l, q, n: one(M[p][M[p]["types from"] == "sliding"], "minus luck", layer=l, limit=q, side="both", **{"frames_later": n})
    ev = lambda p, k, r, q, w: one(E[p], f"{r} {q:g}: {w}, %", kind=k, events="all", side="both"); KIND = {"sharp turn": "turn", "hard brake": "brake", "hard speed-up": "speed-up"}
    lost = md([{"": f"{KIND[k]}, {r}", **{f"{q:g}: another type": ab(lambda p: ev(p, k, r, q, "other type")) + "%" for q in L3}, **{f"{q:g}: not a close one": ab(lambda p: ev(p, k, r, q, "not a close type")) + "%" for q in L3}} for k in KIND for r in ("fixed", "sliding")])
    same = md([{"": n, **two(lambda p, l, q: ag(p, l, q, g), 2)} for n, g in (("**fixed and sliding**", "fixed and sliding"), ("fixed and sliding without the fixed windows", "fixed and sliding without fixed"), ("fixed, another start frame", "other start frame"), ("fixed and sliding, same half of the players", "fixed and sliding, same half"), ("fixed, other half of the players", "other players, fixed"), ("sliding, other half of the players", "other players, sliding"), ("sliding, other random start", "sliding, other random start"))])
    reading = md([{"sliding": n, **two(f, d)} for n, f, d in (("runs per play", lambda p, l, q: run(p, l, q, "runs per play"), 1), ("middle run, frames", ln, 0), ("flicker, % of runs", lambda p, l, q: run(p, l, q, "flicker, share of runs"), 0), ("passing through, % of runs", lambda p, l, q: run(p, l, q, "passing through, share of runs"), 0), ("same type 4 frames later, points over luck", lambda p, l, q: later(p, l, q, 4), 0), ("same type 9 frames later, points over luck", lambda p, l, q: later(p, l, q, 9), 1), ("same type 15 frames later, points over luck", lambda p, l, q: later(p, l, q, 15), 1), ("borders back after 0.5x noise, %", lambda p, l, q: no(p, l, q, "came back, %"), 0), ("the same by luck, %", lambda p, l, q: no(p, l, q, "by luck, %"), 0), ("gain over luck, %", lambda p, l, q: no(p, l, q, "gain over luck, %"), 0))]); fixr = md([{"fixed": n, **two(lambda p, l, q: f(p, l, q), 1)} for n, f in (("runs per play", lambda p, l, q: run(p, l, q, "runs per play", "fixed")), ("borders back after 0.5x noise, %", lambda p, l, q: no(p, l, q, "came back, %", "fixed")), ("gain over luck, %", lambda p, l, q: no(p, l, q, "gain over luck, %", "fixed")))])
    counts = md([{"types": f"{l}, {r}", **{f"{q:g}": ab(lambda p: ty(p, l, q, r)) for q in L3}} for l in LAY for r in ("fixed", "sliding")])
    def table(l):
        O = []
        for r in T4["new"][T4["new"].layer == l].to_dict("records"):
            f = FR[(FR.layer == l) & (FR.reading == "sliding") & (FR.limit == .75) & (FR["new type"] == r["type"])].sort_values("of the new type, %", ascending=False); f = f[f["of the new type, %"] >= 20]; s = one(S, "under 2 yd/s, %", types_from="new", layer=l, reading="sliding", limit=.75, type=r["type"]); x = r["size, middle"]
            if l == "speed": x = one(sp, "middle 9 net speed change", type=r["type"])
            O.append({"type": r["type"], "time": f"{r['share of time, %']:.0f}%", "turn" if l == "angle" else "speed change, yd/s": f"{x:.0f}°" if l == "angle" else f"{x:+.1f}", "under 2 yd/s": f"{s:.0f}%", "middle run": f"{r['run, middle length']:.0f}", "keeps type, 0.5x": f"{r['keeps its type, %']:.0f}%", "on its own / half-view": f"{r['on its own, stronger, % of runs']:.0f} / {r['half-view, stronger, % of runs']:.0f}%", "draft's rule": f"{r[chr(111) + 'n its own, stronger, draft' + chr(39) + 's rule, % of runs']:.0f} / {r['half-view, stronger, draft' + chr(39) + 's rule, % of runs']:.0f}%", "windows next to a stronger one (luck)": f"{r['next to a stronger one, % of windows']:.0f}% ({r['next to a stronger one, by luck, %']:.0f}%)", "came from old types": ", ".join(f"{int(a)} ({b:.0f}%)" for a, b in zip(f["old type"], f["of the new type, %"])), "page": f"[page](4_the_types/pages/{l}_{int(r['type']):02d}.png)"})
        return md(O)
    sp = pd.read_csv(od / "1_same_types/types_and_partners.csv"); sp = sp[(sp.layer == "speed") & (sp.set == "sliding") & (sp.limit == .75)]
    s0 = S[(S["types from"] == "new") & (S.limit == .75) & (S.reading == "sliding")]; sl = s0[s0["slow type"]]; u = lambda l: "°" if l == "angle" else ""; d = lambda l: 1 if l == "angle" else 2
    def row(r, z):
        l = r["layer"]; k = d(l); same_ = r["covered by faster windows, %"]; return {"type": f"{l} {r['type']}", "noise": z, "moves": f"{r['yards, middle']:.1f} yd", "keeps type (luck)": f"{r[f'{z} keeps, %']:.0f}% ({r[f'{z} luck, %']:.0f}%)", "were in it before": f"{r[f'{z} was in it before, %']:.0f}%", "others mostly to": f"{r[f'{z} others go mostly to']:.0f} ({r[f'{z} share of the others, %']:.0f}%, {'close' if r[f'{z} that one is close'] else 'not close'})", "change, middle / 90%": f"{r[f'{z} change, middle']:.{k}f} / {r[f'{z} change, 90%']:.{k}f}{u(l)}", "faster windows": f"{r[f'{z} faster ones: change, middle']:.{k}f} / {r[f'{z} faster ones: change, 90%']:.{k}f}{u(l)}", "side flips": f"{r[f'{z} flips, %']:.0f}%", "type covered": f"{same_:.0f}%"}
    slow = {l: md([row(r, z) for r in sl[sl.layer == l].to_dict("records") for z in ("0.5x", "1x")]) for l in LAY}; g = lambda l, w, z, c="keeps, %", q=.75: one(G, c, types_from="new", layer=l, reading="sliding", limit=q, noise=z, windows=w, side="both"); rg = lambda c, l, z: f"{sl[sl.layer == l][f'{z} {c}'].min():.0f} to {sl[sl.layer == l][f'{z} {c}'].max():.0f}"
    grp = md([{"": f"{l}, windows {w}", "0.5x": f"{g(l, f'windows {w}', '0.5x'):.0f}%", "1x": f"{g(l, f'windows {w}', '1x'):.0f}%", "luck": f"{g(l, f'windows {w}', '0.5x', 'luck, %'):.0f}%"} for l in LAY for w in ("in slow types", "in other types", "under 2 yd/s", "from 2 yd/s")]); shaky = s0[(~s0["slow type"]) & (s0.layer == "angle")].sort_values("0.5x keeps, %").head(4); allslow = md([{"": f"{l}, {r}, {q:g}", "slow types": len(k), "time": f"{k['share, %'].sum():.0f}%", "keeps, 0.5x": f"{k['0.5x keeps, %'].min():.0f} to {k['0.5x keeps, %'].max():.0f}%", "keeps, 1x": f"{k['1x keeps, %'].min():.0f} to {k['1x keeps, %'].max():.0f}%"} for l in LAY for r in ("fixed", "sliding") for q in L3 for k in [S[(S["types from"] == "new") & S["slow type"] & (S.layer == l) & (S.reading == r) & (S.limit == q)]]])
    V = (("as now", "old"), (MIX, "**9 no squeeze, 20 larger floor**"), ("larger floor", "both larger floor"), ("no squeeze", "both no squeeze")); sc = md([{"both lists": f"{t}, {n}", V[0][1]: f"{C.at[(k, 'both lists', t, 'as now'), 'value']:.1f}%", **{n2: (lambda z: f"{z['value']:.1f}% ({z['against now'] + 1e-9:+.1f}, {z['against now low'] + 1e-9:+.1f} to {z['against now high'] + 1e-9:+.1f})")(C.loc[(k, "both lists", t, v)]) for v, n2 in V[1:]}} for t in ("routes", "drills", "position") for k, n in (("back to back", "fixed"), ("sliding", "sliding"))]); mx = lambda t, k, li="both lists": C.at[(k, li, t, MIX), "against now"]
    big = lambda s: ND[(ND.set == s) & ND["share of windows, %"].between(17, 19)]["outside, %"].iloc[0]; av = lambda l, c: s0[(s0.layer == l) & ~s0["slow type"]][c].median(); ck = pd.concat([pd.read_csv(f).assign(part=f.parent.name) for f in [od / "checks.csv", *sorted(od.glob("*/checks.csv"))]]); assert not ck.wrong.any(); rng = lambda p, l: [later(p, l, q, n) for q in L3 for n in range(9, 16) if ((M[p]["frames later"] == n)).any()]
    t17, t6, t15 = (sl[(sl.layer == "angle") & (sl.type == j)].iloc[0] for j in (17, 6, 15)); a4, a7 = (sl[(sl.layer == "speed") & (sl.type == j)].iloc[0] for j in (4, 7)); hv = lambda p, l, n: T4[p][(T4[p].layer == l)].set_index("type")
    text = (f"""# Analysis 6: do the earlier answers still hold with the new types?

New preparation: **9 net speed change** without a squeeze, **20 net turn** with a floor of 8.6°. Everything else is the same. **Trial types.** No limit is picked and no version is saved. "→" always means old → new, at limits 0.5, 0.75 and 1.0.

## What changed and what didn't

**Still true**
- **Fixed and sliding give almost the same angle types** at 0.75 and 1.0 ({ab(lambda p: ag(p, 'angle', .75, 'fixed and sliding'), 2)} and {ab(lambda p: ag(p, 'angle', 1., 'fixed and sliding'), 2)}, 1 = the same).
- **No type exists only because of sliding.** At 0.75 every sliding type has a fixed type close to it. The largest gap is {T4['new']['gap to the fixed type'].max():.2f}, against a limit of 0.75. It was {T4['old']['gap to the fixed type'].max():.2f}.
- **How sliding reads a play:** mostly the same. Still little flicker ({run('new', 'speed', .75, 'flicker, share of runs'):.0f}% of speed runs and {run('new', 'angle', .75, 'flicker, share of runs'):.0f}% of angle runs at 0.75), and the gain over luck for borders after noise is the same or a bit higher. The largest change: angle at 1.0 has fewer runs per play ({ab(lambda p: run(p, 'angle', 1., 'runs per play'), 1)}).
- **After about 9 frames, his type says little about his type later** (at most {max(rng('new', 'speed') + rng('new', 'angle')):.1f} points over luck).
- **WR routes:** no change ({mx('routes', 'sliding'):+.1f} points).

**Changed**
- **Fixed and sliding agree less for speed at 0.75:** {ab(lambda p: ag(p, 'speed', .75, 'fixed and sliding'), 2)}. Another start frame does the same ({ab(lambda p: ag(p, 'speed', .75, 'other start frame'), 2)}), so this isn't about sliding. One group with 18% of the time sits right on the 5% line: {big('fixed'):.1f}% outside in fixed (split) and {big('sliding'):.1f}% in sliding (kept).
- **At 1.0 the speed types are steadier:** {ab(lambda p: ag(p, 'speed', 1., 'fixed and sliding'), 2)}.
- **At 0.75 with fixed types, a fixed window loses the type of a sharp event about twice as often:** turns {ab(lambda p: ev(p, 'sharp turn', 'fixed', .75, 'other type'))}%, brakes {ab(lambda p: ev(p, 'hard brake', 'fixed', .75, 'other type'))}%, speed-ups {ab(lambda p: ev(p, 'hard speed-up', 'fixed', .75, 'other type'))}%. A likely reason: sharp and mild now have different types, so there is more to lose. For speed-ups the other type is nearly always a close one. With sliding types, brakes hardly change ({ab(lambda p: ev(p, 'hard brake', 'sliding', .75, 'other type'))}%).
- **Drills lose {-mx('drills', 'sliding'):.1f} points and position gains {mx('position', 'sliding'):.1f}** (sliding, both lists together).
- **There are now slow angle types at 0.75:** 3 of 17, {sl[sl.layer == 'angle']['share, %'].sum():.0f}% of the time. Before, the sliding types had none.

**Can the slow types be trusted?**
- **Speed 4 and 7: they hold up.** They keep {a4['0.5x keeps, %']:.0f} and {a7['0.5x keeps, %']:.0f}% of their windows at 0.5x noise, {a4['1x keeps, %']:.0f} and {a7['1x keeps, %']:.0f}% at 1x. Noise changes them about as much as faster windows with the same speed change.
- **Angle 6 and 15: the type holds up, the exact turn less.** {t6['0.5x keeps, %']:.0f} and {t15['0.5x keeps, %']:.0f}% stay at 0.5x, {t6['1x keeps, %']:.0f} and {t15['1x keeps, %']:.0f}% at 1x. The turn moves by {t6['0.5x change, middle']:.0f} and {t15['0.5x change, middle']:.0f}° in the middle.
- **Angle 17 is the weakest slow one.** {t17['0.5x keeps, %']:.0f}% stay at 0.5x and {t17['1x keeps, %']:.0f}% at 1x. One in ten windows changes by more than {t17['0.5x change, 90%']:.0f}° (0.5x) or {t17['1x change, 90%']:.0f}° (1x), and left and right swap in {t17['0.5x flips, %']:.0f} and {t17['1x flips, %']:.0f}%. He moves only about {t17['yards, middle']:.1f} yd in the window. "He turned a lot here" survives. How much and to which side is less sure.
- **The shakiest angle types aren't the slow ones.** Types {', '.join(str(int(x)) for x in shaky.type)} keep only {shaky['0.5x keeps, %'].min():.0f} to {shaky['0.5x keeps, %'].max():.0f}% at 0.5x and {shaky['1x keeps, %'].min():.0f} to {shaky['1x keeps, %'].max():.0f}% at 1x. They are small turns ({shaky['size, middle'].min():.0f} to {shaky['size, middle'].max():.0f}° in the middle).
- This is a lower limit on doubt: the saved track already has its own noise in it.

**This can't show** if the new types make better words for phase 2.

## 1. Are they the same types?

{counts}

How much two sets agree (1 = the same, 0 = chance):

{same}

- For another start frame this is the average of 6 pairs. At speed 0.75 they run from {ag('new', 'speed', .75, 'other start frame', 'smallest'):.2f} to {ag('new', 'speed', .75, 'other start frame', 'largest'):.2f}. Start frames that split the group on the 5% line agree with each other, and so do the ones that keep it. The groups: `1_same_types/near_the_line_0.75.csv`.
- At speed 0.5 fixed and sliding also agree less ({ab(lambda p: ag(p, 'speed', .5, 'fixed and sliding'), 2)}), and at angle 0.5 ({ab(lambda p: ag(p, 'angle', .5, 'fixed and sliding'), 2)}).
- For angle at 1.0 the types now hardly depend on which players made them ({ab(lambda p: ag(p, 'angle', 1., 'other players, sliding'), 2)}).

## 2. What do fixed windows miss?

The events and how much of them is left in the fixed window are the same as before: {one(E['new'], 'left, %', kind='sharp turn', events='all', side='both'):.0f}% of a turn, {one(E['new'], 'left, %', kind='hard brake', events='all', side='both'):.0f}% of a brake, {one(E['new'], 'left, %', kind='hard speed-up', events='all', side='both'):.0f}% of a speed-up. How often the best fixed window gets another type than the event itself:

{lost}

- "fixed" and "sliding" = which set of types is used. The window is a fixed one both times.
- **"Not a close one" depends on the ruler,** and the ruler changed: 45 and 90° are 0.93 apart now, and were 0.58. "Another type" doesn't depend on it.
- The number of types matters too: angle has more types at 0.75 now. By how far the event is off, by position and by size: `2_what_fixed_misses/events_table.csv`.

## 3. Reading a play

{reading}

{fixr}

- **Speed, from 9 frames on:** it was {min(rng('old', 'speed')):.1f} to {max(rng('old', 'speed')):.1f} points from luck, now {min(rng('new', 'speed')):.1f} to {max(rng('new', 'speed')):.1f}. Before, the same speed type came back less often than luck at 0.75.
- More types give more runs and shorter ones. Compare the gain over luck, not the raw shares.
- Three plays: [1](3_reading_a_play/plays_1.png), [2](3_reading_a_play/plays_2.png), [3](3_reading_a_play/plays_3.png).

## 4. The sliding types at 0.75

**Speed: {len(T4['new'][T4['new'].layer == 'speed'])} types**

{table('speed')}

![Speed](4_the_types/map_speed.png)

**Angle: {len(T4['new'][T4['new'].layer == 'angle'])} types**

{table('angle')}

![Angle](4_the_types/map_angle.png)

- New numbers aren't old numbers. The last column but one says which old types the windows came from (20% or more).
- **On its own** = a run of 4 or more frames with no stronger one within 3 frames. **Half-view** = a run of 1 or 2 frames with one. "Draft's rule" counts more types as stronger.
- 0% half-view for speed 2, 4 and 11 and angle 15 and 17 is by definition: they have no stronger type.
- Angle 15 and 17 are short: {T4['new'].query("layer == 'angle' and type == 15")['passed through (1 or 2 frames), % of runs'].iloc[0]:.0f} and {T4['new'].query("layer == 'angle' and type == 17")['passed through (1 or 2 frames), % of runs'].iloc[0]:.0f}% of their runs last 1 or 2 frames. So a very sharp turn is a moment, not a stretch.

## 5. The slow types

Slow type = more than half of its windows are under 2 yd/s.

**Angle** (change = how much the turn changes, with its side)

{slow['angle']}

**Speed** (change = how much the speed change changes, yd/s)

{slow['speed']}

- **Faster windows** = windows from 2 yd/s up with about the same turn or speed change, whatever their type. **Type covered** = how much of the type has enough of those. For angle 15 and 17 that is only {t15['covered by faster windows, %']:.0f} and {t17['covered by faster windows, %']:.0f}%, because players hardly ever turn that much at speed. Read those two comparisons with care.
- **Were in it before** = of the noisy windows in this type, how many were in it without noise.
- 1x is there because players standing still wobble at about 0.73x of this noise. The truth for slow windows is probably between the two.

How many windows keep their type:

{grp}

- Slow windows do lose their angle type more often. But that is mostly outside the slow types. Slow windows that turn 60° or more keep their type {g('angle', 'under 2 yd/s, 60° or more', '0.5x'):.0f}% of the time at 0.5x and {g('angle', 'under 2 yd/s, 60° or more', '1x'):.0f}% at 1x (from 2 yd/s up: {g('angle', 'from 2 yd/s, 60° or more', '0.5x'):.0f} and {g('angle', 'from 2 yd/s, 60° or more', '1x'):.0f}%).

All limits:

{allslow}

- **At 0.5 it is different:** some slow types keep hardly more than a third of their windows. Every type: `5_slow_types/types.csv`.

## 6. Same label closer, with both lists together

{sc}

- 50% is chance. In brackets: the difference from old, with its range over 1,000 redraws of players.
- The mix lies between its two parents. It keeps about two thirds of what no squeeze gives position ({mx('position', 'sliding'):+.1f} of {C.at[('sliding', 'both lists', 'position', 'no squeeze'), 'against now']:+.1f}) and loses about half of what it costs on drills ({mx('drills', 'sliding'):+.1f} of {C.at[('sliding', 'both lists', 'drills', 'no squeeze'), 'against now']:+.1f}).
- Scores use the prepared numbers, not the types.

## How it was made

- The code of analyses 1 to 5 with one switch (`V3_PREP=new`). Without the switch it gives all the saved tables of analyses 1 to 4 again. Nothing saved before was overwritten.
- The fixed and sliding types are exactly the ones analysis 5 made.
- {len(ck)} checks with separate code, all right. No test players, none of the 60 plays to mark.
- One check was wrong at first: it handled turns more than 360° apart badly, which put 2 of 80 numbers off by up to 0.14°. The mistake was in the check, not in the results.
- Games and combine apart: in the tables of every part.
- Code: `p1/types3_new.py`, `types3_new_check.py`, `types3_new_report.py`. Log: `LOG.md`, 2026-12-25.
"""); (od / "report.md").write_text(text.replace("-0.0,", "0.0,").replace("+0.0,", "0.0,")); print(len(ck), "checks")


if __name__ == "__main__":
    main()
