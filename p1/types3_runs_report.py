"""v3.0 analyses 3: the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.types3_runs_report     -> out/reports/v3/analyses/3_reading_a_play/report.md, same_later.png"""
import pandas as pd

from .check1_setup_report import md
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, plt
from .types3_runs import BINS, NO

LAYERS, LIMITS = ("speed", "angle"), (.5, .75, 1.)


def chart(L, f):
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True); q = L[(L.side == "both") & (L["types from"] == "sliding")]
    for r, l in enumerate(LAYERS):
        for c, k in enumerate(LIMITS):
            a, t = ax[r, c], q[(q.layer == l) & (q.limit == k)]; a.axvspan(.5, 3.5, color="#e1e0d9", lw=0); a.axvspan(3.5, 8.5, color="#f1f0ea", lw=0); a.plot(t["frames later"], t.luck, color=INK2, lw=2, ls="--", label="luck: other players"); a.plot(t["frames later"], t.same, color=BLUE, lw=2, label="the same play"); a.set_title(f"{l.capitalize()}, limit {k:g} ({t.types.iloc[0]} types)", loc="left", fontsize=11, color=INK); a.set_ylim(0, 100); a.set_xlim(.5, 15.5); a.grid(alpha=.3); a.spines[["top", "right"]].set_visible(False)
            if r == 0: a.text(2, 95, "share\nmoves", ha="center", va="top", fontsize=8, color=INK2); a.text(6, 95, "share smoothing", ha="center", va="top", fontsize=8, color=INK2); a.text(12, 95, "share nothing", ha="center", va="top", fontsize=8, color=INK2)
            if r == 1: a.set_xlabel("frames later")
            if c == 0: a.set_ylabel("the same type, %")
    ax[1, 0].legend(frameon=False, fontsize=9, loc="upper right"); fig.suptitle("How often is it still the same type?", x=.01, ha="left", fontsize=14, color=INK); fig.tight_layout(); fig.savefig(f, dpi=110); plt.close(fig)


def main():
    od = out_dir(load_config(), "reports", "v3", "analyses", "3_reading_a_play"); rd = lambda f: pd.read_csv(od / f"{f}.csv"); R, H, L, B, V, C = map(rd, ("runs", "lengths", "same_later", "noise", "cuts", "checks")); assert not C.wrong.any(); chart(L, od / "same_later.png"); ix = ["layer", "limit", "reading", "side", "what"]; r_, b_, v_ = (t.set_index(ix) for t in (R, B, V)); h = H.set_index(["layer", "limit", "reading"]); la = L[L.side == "both"].set_index(["layer", "limit", "types from", "frames later"])
    r = lambda l, k, w, s="sliding", side="both": r_.at[(l, k, s, side, w), "value"]; b = lambda l, k, w, s="sliding": b_.at[(l, k, s, "both", w), "value"]; v = lambda l, k, w, s="sliding": v_.at[(l, k, s, "both", w), "value"]; heads = [(l, k) for l in LAYERS for k in LIMITS]; nm = lambda l, k: f"{l.capitalize()} {k:g}"; tab = lambda rows: md(pd.DataFrame([{"": n, **{nm(l, k): f(l, k) for l, k in heads}} for n, f in rows])); tri = lambda f, l: " / ".join(f(l, k) for k in LIMITS); fx = "fixed"; m = lambda l, k, j, n="sliding", c="minus luck": la.at[(l, k, n, j), c]
    many = tab([("**Sliding runs**", lambda l, k: f"{r(l, k, 'runs per play'):.1f}"), ("Fixed windows, equal neighbors joined", lambda l, k: f"{r(l, k, 'runs per play', fx):.1f}"), ("Fixed windows", lambda l, k: f"{r(l, k, 'windows per play', fx):.1f}"), ("Sliding windows", lambda l, k: f"{r(l, k, 'windows per play'):.1f}"), ("v1.0 pieces", lambda l, k: f"{r(l, k, 'v1.0 pieces per play'):.1f}")])
    ln = tab([(f"{s.capitalize()}: middle (10 to 90%)", lambda l, k, s=s: f"{h.at[(l, k, s), '50%']:.0f} ({h.at[(l, k, s), '10%']:.0f} to {h.at[(l, k, s), '90%']:.0f})") for s in ("sliding", "fixed")] + [(f"Sliding: time in runs of {n}", lambda l, k, n=n: f"{r(l, k, f'time in runs of {n}'):.0f}%") for n in BINS])
    fl = tab([(f"{a}, share of {c}", lambda l, k, a=a, c=c: f"{r(l, k, f'{a.lower()}, share of {c}'):.1f}%") for a in ("Flicker", "Passing through") for c in ("runs", "time")] + [("Runs per play as they are", lambda l, k: f"{r(l, k, 'runs per play'):.1f}"), *[(f"left if {w} joined the closer neighbor", lambda l, k, w=w: f"{r(l, k, f'runs left if {w} joined'):.1f}") for w in ("runs of 1 frame", "runs of 1 and 2 frames")]])
    J = (1, 2, 3, 4, 6, 8, 9, 10, 12, 15); lat = tab([(f"{j} later", lambda l, k, j=j: f"{la.at[(l, k, 'sliding', j), 'same']:.0f}% / {la.at[(l, k, 'sliding', j), 'luck']:.0f}%") for j in J]); wo = tab([(f"{j} later, {n}", lambda l, k, j=j, t=t: f"{m(l, k, j, t):+.1f} ({m(l, k, j, t, 'minus luck low'):+.1f} to {m(l, k, j, t, 'minus luck high'):+.1f})") for j in (4, 8, 9, 12, 15) for n, t in (("all 4 features", "sliding"), ("without 7 and 53", NO))])
    ns = tab([(f"{s.capitalize()}: {n}", lambda l, k, s=s, w=w: f"{b(l, k, w, s):.0f}%") for s in ("sliding", "fixed") for n, w in (("borders that come back", "came back, %"), ("by luck", "by luck, %"), ("gain over luck", "gain over luck, %"), ("new ones in the noisy copy", "new ones, share of the noisy copy's, %"), ("windows that keep their type", "windows that keep their type, %"))]); ct = tab([(f"{s.capitalize()}: {n}", lambda l, k, s=s, w=w: f"{v(l, k, f'{w}, %', s):.0f}% / {v(l, k, f'{w}, by luck, %', s):.0f}%") for s in ("sliding", "fixed") for n, w in (("borders near a v1.0 cut / by luck", "borders near a cut"), ("v1.0 cuts near a border / by luck", "cuts near a border"))])
    sd = md(pd.DataFrame([{"": f"{w[0].upper() + w[1:]}{u}, {s}", **{nm(l, k): f"{r(l, k, w, 'sliding', s):.1f}" for l, k in heads}} for w, u in (("runs per play", ""), ("time in runs of 8 or more", ", %"), ("flicker, share of runs", ", %"), ("passing through, share of runs", ", %")) for s in ("games", "combine")])); far = la[la.index.get_level_values(3) >= 9]; far1 = far.xs("sliding", level=2)["minus luck"]; far2 = far.xs(NO, level=2)["minus luck"]
    (od / "report.md").write_text(f"""# Analysis 3: what does a play look like when sliding reads it?

Do sliding types stay the same for a while, or do they flicker? This is about the **reading**: sliding windows with the sliding types, next to fixed windows with the fixed types. **Trial types**, nothing is picked, and nothing was joined or dropped.

A **run** = the same type in windows that follow each other.

## Plain answer

- **They don't flicker much.** Jumping to another type for 1 or 2 frames and back is {tri(lambda l, k: f"{r(l, k, 'flicker, share of runs'):.0f}%", "speed")} of the speed runs (limits 0.5 / 0.75 / 1.0) and {tri(lambda l, k: f"{r(l, k, 'flicker, share of runs'):.0f}%", "angle")} of the angle runs. That is 1 to 3% of the time.
- **They do pass through types a lot.** Runs of 1 or 2 frames between two different types are {tri(lambda l, k: f"{r(l, k, 'passing through, share of runs'):.0f}%", "speed")} of the speed runs and {tri(lambda l, k: f"{r(l, k, 'passing through, share of runs'):.0f}%", "angle")} of the angle runs. These may be the half-views of analysis 4.
- **How long a run is depends on the limit.** The middle run is {tri(lambda l, k: f"{h.at[(l, k, 'sliding'), '50%']:.0f}", "speed")} frames for speed and {tri(lambda l, k: f"{h.at[(l, k, 'sliding'), '50%']:.0f}", "angle")} for angle. A wider limit makes longer runs because there are fewer types. That alone is not a win.
- **Staying the same is short.** Up to 3 frames later the windows share moves, so they have to look alike. 4 frames later they share only some smoothing, and the lead over luck is still {min(m(l, k, 4) for l, k in heads):.0f} to {max(m(l, k, 4) for l, k in heads):.0f} points. It is nearly gone by 8. Between 4 and 8 this can't separate smoothing from a movement that really lasts. **From 9 frames on, the same type comes back no more often than in other players' plays** ({far1.min():+.1f} to {far1.max():+.1f} points against luck).
- **Leaving out 7 and 53 doesn't change that** ({far2.min():+.1f} to {far2.max():+.1f} points). The only place they seem to help a little is angle at 1.0, 5 to 11 frames later.
- **The borders between runs are fairly steady.** With 0.5x noise, {min(b(l, k, "came back, %") for l, k in heads):.0f} to {max(b(l, k, "came back, %") for l, k in heads):.0f}% come back within 0.2 s. Luck is high too ({min(b(l, k, "by luck, %") for l, k in heads):.0f} to {max(b(l, k, "by luck, %") for l, k in heads):.0f}%), because there are so many borders.
- **They land near v1.0 cuts a bit more often than luck,** by {min(v(l, k, "borders near a cut, minus luck") for l, k in heads):.0f} to {max(v(l, k, "borders near a cut, minus luck") for l, k in heads):.0f} points. Most borders are not at a v1.0 cut, because there are many more of them.

**So a long run is not proof of one long movement.** Runs can still be pieces to build on: their borders are steady and there are fewer of them than windows. But how long a run lasts is partly the overlap, most of all for short runs.

**This can't show** if the runs are good words for phase 2, or which limit is best.

## How many

Per play, on average.

{many}

- Sliding has more runs than fixed at every limit, most of all at 0.5. At 1.0 they are close for speed.
- All have more pieces than the v1.0 layer, which only cuts where something changes clearly.

## How long

In frames (10 per second). A fixed window counts as 4 frames, so its runs can't be shorter. **Don't compare the two directly.**

{ln}

## Flicker and passing through

**Flicker** = 1 or 2 frames with the same type on both sides. **Passing through** = 1 or 2 frames with different types on the two sides.

{fl}

The last three rows only count. Nothing was joined in the data.

## Is it really the same, or just overlap?

![The same type later](same_later.png)

The same type so many frames later / luck. Luck = other players at the same position, at that same later time in a play of similar length (combine: the same drill).

{lat}

- Dark grey in the picture: the windows share moves. Light grey: only smoothing. White: nothing.
- For speed the line even dips a little under luck after 9 frames. A likely reason, not tested: a type says he is speeding up or slowing down, and that has usually passed by then.
- Luck itself is high at 1.0, because the few types are large.
- **This is an average over all moments.** It doesn't mean nobody keeps a type for long, only that it happens about as often as his position and the time in the play would give anyway.

### With and without features 7 and 53

Points above luck. 7 uses the top speed of the whole play and 53 his start point, so windows of one play could look alike just because of them. Here the types were made again without them, for this test only: {" / ".join(str(la.at[("speed", k, NO, 1), "types"]) for k in LIMITS)} speed types and {" / ".join(str(la.at[("angle", k, NO, 1), "types"]) for k in LIMITS)} angle types.

{wo}

## Do the borders hold up with noise?

0.5x tracking noise. Luck = as many borders at random places in the play.

{ns}

The gain over luck is a bit larger for sliding than for fixed at every limit. It grows with the limit for both. Sliding also makes more new borders at 0.5, 0.75 and 1.0 for angle, and at 0.5 and 0.75 for speed.

## Do the borders land where something happens?

Within 0.2 s of a v1.0 speed cut (speed) or angle cut (angle). Luck = all borders of the play moved by the same number of frames.

{ct}

At 0.75, nearly every v1.0 speed cut has a border next to it ({v("speed", .75, "cuts near a border, %"):.0f}%, luck {v("speed", .75, "cuts near a border, by luck, %"):.0f}%). That is the largest lead over luck of the three limits, for speed and for angle. The v1.0 cuts are no truth, they are another way of reading the same track.

## Games and combine

{sd}

The combine has more runs, because reps are longer, and more time in long runs. The picture is the same.

## 12 plays

2 per position, picked at random.

![Plays 1 to 4](plays_1.png)

![Plays 5 to 8](plays_2.png)

![Plays 9 to 12](plays_3.png)

## How it was made

- 22,443 plays of 430 players, without LB. Still counts as a type (0). Players the same inside positions, positions the same, games and combine half each. Ranges are 95%, from redrawing players.
- Checks: all {len(C)} OK, with separate code: runs, flicker, passing through, borders near cuts, the same type later (luck there from all other plays instead of 100) and borders after noise. No test player and none of the 60 plays to mark.
- All numbers: `runs.csv`, `lengths.csv`, `same_later.csv`, `noise.csv`, `cuts.csv`. Settings: `LOG.md`, 2026-12-24.
""")
    print((od / "report.md").read_text())


if __name__ == "__main__":
    main()
