"""v3.0 analyses 5: the report and pictures, from the saved tables (LOG.md, 2026-12-25).

    .venv/bin/python -m p1.types3_squeeze_report     -> out/reports/v3/analyses/5_squeeze/report.md, ranges_*.png"""
import pandas as pd

from .check1_setup_report import md
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, plt
from .types3_squeeze import AGAIN, BANDS, OWN, VERSIONS

NM = {"angle": "turn", "speed": "speed change"}; HEAD = {"as now": "1. As now", "larger floor": "2. Larger floor", "square root": "3. Square root", "no squeeze": "4. No squeeze"}; SAY = {"30 to 60": "30 to 60°", "60 to 90": "60 to 90°", "over 90": "90° and more", "lost": "1.5 yd/s or more lost", "gained": "1.5 yd/s or more gained"}
LIM = (.5, .75, 1.)


def picture(T, reading, limit, f):
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.6), sharey="row")
    for r, l in enumerate(("angle", "speed")):
        for c, v in enumerate(VERSIONS):
            a, n = ax[r, c], NM[l]; t = T[(T.version == v) & (T.layer == l) & (T.reading == reading) & (T.limit == limit)].sort_values(f"{n}, 50%"); x = range(len(t)); col = [ORANGE if s > 50 else BLUE for s in t["under 2 yd/s, %"]]; lw = max(2.5, 100 / len(t))
            a.vlines(x, t[f"{n}, 10%"], t[f"{n}, 90%"], color=col, lw=lw, alpha=.45); a.scatter(x, t[f"{n}, 50%"], color=col, s=9 + 3 * lw, zorder=3); a.axhspan(30, 185, color="#f1f0ea", zorder=0) if l == "angle" else [a.axhspan(*q, color="#f1f0ea", zorder=0) for q in ((1.5, 3.2), (-3.2, -1.5))]; a.set_ylim(*((0, 185) if l == "angle" else (-3.2, 3.2))); a.set_xticks([]); a.set_title(f"{HEAD[v]}", loc="left", fontsize=11, color=INK); a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", alpha=.3)
            if c == 0: a.set_ylabel("turn, °" if l == "angle" else "speed change, yd/s")
    h = [plt.Line2D([], [], color=c, lw=6, alpha=.6, label=t) for c, t in ((BLUE, "most of it from 2 yd/s up"), (ORANGE, "most of it under 2 yd/s (direction is shaky)"))]; fig.legend(handles=h, loc="upper right", frameon=False, fontsize=10, ncol=2); fig.suptitle(f"How wide is every type? {reading.capitalize()}, limit {limit:g}, the same number of types", x=.01, ha="left", fontsize=13, color=INK); fig.text(.01, .925, "Bar = 10 to 90% of its windows, dot = middle, sorted by the middle. Shaded = sharp.", fontsize=10, color=INK2); fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(f, dpi=100); plt.close(fig)


def main():
    od = out_dir(load_config(), "reports", "v3", "analyses", "5_squeeze"); rd = lambda f: pd.read_csv(od / f"{f}.csv"); T, O, I, S, C = map(rd, ("types", "sharp_and_noise", "sets", "scores", "checks")); assert not C.wrong.any(); O["band"] = O.band.fillna(""); same = lambda D: D[(D["mode"] == "same number") | (D.version == "as now")]; k = ["layer", "reading", "limit", "version"]
    Tn, On, In = map(same, (T, O, I))
    for r in ("sliding", "fixed"):
        for q in LIM: picture(Tn, r, q, od / f"ranges_{r}_{q:g}.png")
    o = On[On.side == "both"].set_index([*k, "windows", "band", "what"]).sort_index(); ol = O[(O.side == "both") & (O["mode"] == "same limit")].set_index([*k, "windows", "band", "what"]).sort_index(); L1, L2, W = "in a mild type, line, %", "in a mild type, half the line, %", "width of the type it is in"
    v = lambda l, b, w, ver, q=.75, r="sliding", s="all", D=o: D.at[(l, r, q, ver, s, b, w), "value"]; row = lambda f, name: {"": name, **{HEAD[z]: f(z) for z in VERSIONS}}; tab = lambda rows: md(pd.DataFrame(rows)); i = In.set_index(k); il = I[I["mode"] == "same limit"].set_index(k); keep = lambda l, z, q, D=o, r="sliding": D.at[(l, r, q, z, "all", "", "keeps its type, %"), "value"]
    d = {"angle": "{:.0f}°", "speed": "{:.1f}"}
    sharp = lambda l, D=o, r="sliding", q=.75: tab([row(lambda z: f"{v(l, b, L1, z, q, r, D=D):.0f}% / {v(l, b, L2, z, q, r, D=D):.0f}%", SAY[b]) for b in BANDS[l]]); width = lambda l, D=o: tab([row(lambda z: d[l].format(v(l, b, W, z, D=D)), SAY[b]) for b in BANDS[l]])
    slow = tab([row(lambda z: f"{v('angle', b, L1, z, s=s):.0f}% / {v('angle', b, L2, z, s=s):.0f}%, {v('angle', b, W, z, s=s):.0f}°", f"{SAY[b]}, {s}") for b in BANDS["angle"] for s in ("under 2 yd/s", "from 2 yd/s")])
    lims = lambda l: tab([row(lambda z: f"{v(l, b, L1, z, q, r):.0f}% / {v(l, b, L2, z, q, r):.0f}%, " + d[l].format(v(l, b, W, z, q, r)), f"{SAY[b]}, {r}, {q:g}") for b in BANDS[l] for r in ("sliding", "fixed") for q in LIM])
    many = tab([row(lambda z: f"{il.at[(l, r, q, z), 'types']}, {il.at[(l, r, q, z), 'largest, %']:.0f}%", f"{l.capitalize()}, {r}, {q:g}") for l in ("angle", "speed") for r in ("sliding", "fixed") for q in LIM])
    noise = tab([row(lambda z: f"{keep(l, z, q, D, r):.0f}% ({J.at[(l, r, q, z), 'keeps by luck, %']:.0f}%)", f"{l.capitalize()}, {r}, {q:g}, {n}") for l in ("angle", "speed") for r in ("sliding", "fixed") for q in LIM for D, J, n in ((ol, il, "same limit"), (o, i, "same number"))])
    s_ = S[S.what == "closer"].set_index(["kind", "list", "test", "version"]); sc = tab([{"": f"{l.capitalize()}, {t}, {n}", HEAD["as now"]: f"{s_.at[(kd, l, t, 'as now'), 'value']:.1f}%", **{HEAD[z]: (lambda e: f"{e['against now']:+.1f} ({e['against now low']:+.1f} to {e['against now high']:+.1f})")(s_.loc[(kd, l, t, z)]) for z in VERSIONS[1:]}} for l in ("angle list", "speed list", "both lists") for t in ("routes", "drills", "position") for kd, n in (("back to back", "fixed"), ("sliding", "sliding"))]); ds = lambda l, t, z: f"{s_.at[('back to back', l, t, z), 'against now']:+.1f}"
    Q = Tn[(Tn.reading == "sliding") & (Tn.limit == .75)]
    def types(l):
        O_ = []; n = NM[l]; f = (lambda x: f"{x:.0f}") if l == "angle" else (lambda x: f"{x + 0:.1f}")
        for z in VERSIONS:
            for r in Q[(Q.layer == l) & (Q.version == z)].sort_values(f"{n}, 50%", key=abs, ascending=False).to_dict("records"): O_.append({"version": HEAD[z], "share of time": f"{r['share, %']:.0f}%", f"{n}: 10%": f(r[f"{n}, 10%"]), "middle": f(r[f"{n}, 50%"]), "90%": f(r[f"{n}, 90%"]), "from 2 yd/s up": "–" if pd.isna(r[f"{n}, from 2 yd/s, 50%"]) else f"{f(r[f'{n}, from 2 yd/s, 10%'])} to {f(r[f'{n}, from 2 yd/s, 90%'])}", "under 2 yd/s": f"{r['under 2 yd/s, %']:.0f}%"})
        return tab(O_)
    big = lambda z: Q[(Q.layer == "angle") & (Q.version == z)].sort_values("share, %").iloc[-1]; brake = lambda z: Q[(Q.layer == "speed") & (Q.version == z)].sort_values("speed change, 50%").iloc[0]; shaky = lambda z: int((Q[(Q.layer == "angle") & (Q.version == z)]["under 2 yd/s, %"] > 90).sum()); rg = lambda e, n, f: f"{e[f'{n}, 10%']:{f}} to {e[f'{n}, 90%']:{f}}"; a_ = OT = O[(O.version == AGAIN) & (O["mode"] == "same limit") & (O.side == "both") & (O.windows == "all")].merge(O[(O.version == "as now") & (O.side == "both") & (O.windows == "all")], on=["layer", "reading", "limit", "windows", "band", "what"]); chance = (OT.value_x - OT.value_y).abs()[~OT.what.str.startswith("width")].max(); N3 = VERSIONS[1:]
    (od / "report.md").write_text(f"""# Analysis 5: do milder squeezes keep sharp and mild movements apart?

Four ways to prepare **20 net turn** and **9 net speed change**. Everything else is the same. **Trial types.** Nothing is picked and nothing is saved as a version.

Unless it says something else: sliding, limit 0.75, every version with **the same number of types** (13 for speed, 13 for angle).

## Plain answer

- **Did the types get narrower? For turn, yes.** So the squeeze was the main reason. A window that turns 30 to 60° used to sit in a type {v("angle", "30 to 60", W, "as now"):.0f}° wide. Now that is {" / ".join(f'{v("angle", "30 to 60", W, z):.0f}' for z in N3)}° (larger floor / square root / no squeeze). For 60 to 90° the larger floor doesn't help: {v("angle", "60 to 90", W, "as now"):.0f}° now, then {" / ".join(f'{v("angle", "60 to 90", W, z):.0f}' for z in N3)}°. Its sharpest types are still wide.
- **Turns of 60° and more hardly end up in a mild type anymore.** For 60 to 90° it goes from {v("angle", "60 to 90", L1, "as now"):.0f}% to {" / ".join(f'{v("angle", "60 to 90", L1, z):.0f}' for z in N3)}%, for 90° and more from {v("angle", "over 90", L1, "as now"):.0f}% to 0%. (Mild type = more than half of it turns less than 30°.)
- **Turns of 30 to 60° are still often with milder ones:** {v("angle", "30 to 60", L1, "as now"):.0f}% now, {" / ".join(f'{v("angle", "30 to 60", L1, z):.0f}' for z in N3)}% in the new versions.
- **For speed, only no squeeze changes much at this limit.** The hardest braking type goes from {rg(brake("as now"), "speed change", ".1f")} yd/s to {rg(brake("no squeeze"), "speed change", ".1f")}. With the larger floor and the square root it stays {rg(brake("larger floor"), "speed change", ".1f")} and {rg(brake("square root"), "speed change", ".1f")}. So the squeeze matters more for speed than expected, but the two mild changes are too small to fix it. At limit 0.5 they do help.
- **It costs little in the scores.** The angle list loses {ds("angle list", "drills", "larger floor")[1:]} / {ds("angle list", "drills", "square root")[1:]} / {ds("angle list", "drills", "no squeeze")[1:]} points on drills and gains {ds("angle list", "position", "larger floor")[1:]} / {ds("angle list", "position", "square root")[1:]} / {ds("angle list", "position", "no squeeze")[1:]} on position. Routes don't change. The speed list doesn't lose anywhere.
- **Noise isn't worse at the same number of types.** Angle windows that keep their type: {keep("angle", "as now", .75):.0f}% now, {" / ".join(f'{keep("angle", z, .75):.0f}' for z in N3)}%. Speed: {keep("speed", "as now", .75):.0f}%, then {" / ".join(f'{keep("speed", z, .75):.0f}' for z in N3)}%.
- **What no squeeze gives up is the mild end.** Its largest angle type holds {big("no squeeze")["share, %"]:.0f}% of the time and goes from {rg(big("no squeeze"), "turn", ".0f")}° (now the largest holds {big("as now")["share, %"]:.0f}%). And {shaky("no squeeze")} of its 13 angle types are more than 90% windows under 2 yd/s, where direction is shaky ({shaky("larger floor")} with the larger floor, {shaky("square root")} with the square root, {shaky("as now")} now).

**This can't show** which version makes better words for phase 2. It also can't say if telling 5 from 12° apart matters less than telling 40 from 90° apart. That is your choice.

## How wide is every type?

![Sliding, 0.75](ranges_sliding_0.75.png)

The other limits and the fixed windows: [sliding 0.5](ranges_sliding_0.5.png), [sliding 1.0](ranges_sliding_1.png), [fixed 0.5](ranges_fixed_0.5.png), [fixed 0.75](ranges_fixed_0.75.png), [fixed 1.0](ranges_fixed_1.png). All ranges: `types.csv`.

**Width of the type a sharp window is in** (10 to 90%, averaged over the same sharp windows in every version). Turn:

{width("angle")}

Speed change, yd/s:

{width("speed")}

## Where do sharp windows go?

The share that ends up in a type where more than half of the windows are mild. First number: mild = under 30° or 1.5 yd/s. Second number: under half of that, 15° or 0.75 yd/s.

**Turn**

{sharp("angle")}

**Speed change**

{sharp("speed")}

- **The first number is all or nothing for speed.** Hardly any type has a middle above 1.5 yd/s, so one type crossing that line moves it a lot. The widths and the second number say more.
- 30 to 60° is just above the 30° line. A type from 20 to 40° counts as mild there, but it isn't badly mixed. The second number shows that.

### Turns under 2 yd/s apart

Share in a mild type (30° / 15°), and the width of that type for windows at that speed.

{slow}

- **From 2 yd/s up, the types were never that wide:** {v("angle", "30 to 60", W, "as now", s="from 2 yd/s"):.0f}° for turns of 30 to 60°. That hardly changes. What does change there is where the sharp ones go.
- **Most of the extra width came from slow windows,** as section 12.1 said.

### At every limit

Share in a mild type (first line / half of it), and the width.

**Turn**

{lims("angle")}

**Speed change**

{lims("speed")}

- **Limit 1.0 is too wide for any of them to keep 30 to 60° apart.** For speed, not even no squeeze gives a type of its own to hard braking there.
- Fixed and sliding say nearly the same. The one clear exception is speed gained with no squeeze at 0.75, where one type is just on either side of the line.

## How many types, and how large is the largest?

At the same limit, without stopping at the same number.

{many}

A milder squeeze makes more angle types at 0.5 and 0.75, because sharp turns now lie further apart. That is why the comparison above is at the same number.

## Do windows keep their type with noise?

0.5x noise, in brackets by luck.

{noise}

No version is clearly less steady. Angle is steadier in the new versions mostly at 0.5, at most 6 points. Where the largest type is larger (no squeeze, and all new ones at 1.0 with the same limit), part of that is luck.

## Same label closer

How often a play with the same label is closer than one with another label (50% = chance). These use the features, not the types. The new versions are shown as the difference from now, on the same redraws of players.

{sc}

## Every type at limit 0.75, sliding

Sorted by the size of the middle.

**Angle, turn in degrees**

{types("angle")}

**Speed, speed change in yd/s**

{types("speed")}

## How it was made

- 22,443 plays of 430 players. LB and still windows left out. Weights as in analysis 4. The cut-off and the spread of each version are set on the fixed windows, as now (`scaling_tried.json`). `features/final/scaling.json` was only read.
- **Floors:** 8.6° and 0.17 yd/s, from the noise test.
- **How much is chance?** Version 1 made again with another random start moves the shares by at most {chance:.1f} points. That doesn't cover other players.
- **A mistake I fixed:** at first version 1 didn't give the saved angle types, because I worked out the weights before leaving out the windows with a blank 53. Now it gives the saved types and all 108 saved scores exactly.
- Checks: all {len(C)} OK, with separate code.
- Tables: `types.csv`, `sharp_and_noise.csv` (with games and combine apart, and ranges), `sets.csv`, `scores.csv`. Settings: `LOG.md`, 2026-12-25.
""")


if __name__ == "__main__":
    main()
