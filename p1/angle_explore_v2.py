"""Angle layer, first look, with defense turned around (LOG.md, 2026-12-23): 0 = the way each side goes. No cuts, types or scoring.

    .venv/bin/python -m p1.angle_explore_v2       -> out/reports/angle/explore_v2/
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .angle import DEFENSE, WIDTH, own_way
from .angle_explore import POS, rate_axis, rate_line, report, run, use, workers
from .common import load_config, out_dir
from .speed_explore import BLUE, INK, INK2, ORANGE, md, name, pick, save

SLOW, AGAIN = 1.0, 2.0                                      # yd/s: drops under SLOW, later over AGAIN


def slows_and_goes(speed):
    """Is there a frame under SLOW with an earlier one at SLOW or more, and a later one over AGAIN?"""
    s = np.asarray(speed); before = np.maximum.accumulate(s) >= SLOW; after = np.maximum.accumulate(s[::-1])[::-1] > AGAIN
    return bool(((s < SLOW) & before & after).any())


def compare(F, od):
    """Every frame against the first version. Stops if anything changed that should not have."""
    a = pd.read_parquet(od.parent / "explore" / "vectors.parquet"); b = F.rename(columns={"rate": "rate_of_turn", "rate_unsigned": "rate_of_turn_unsigned"}); key = ["player", "play", "position", "frame"]
    assert a[key].equals(b[key]); far = lambda x, y: float(np.nanmax(np.abs(x - y))); D = a.position.isin(DEFENSE).to_numpy(); cols = ["direction", "angle", "signed_angle", "rate_of_turn", "rate_of_turn_unsigned"]
    assert all(a[c].isna().equals(b[c].isna()) for c in cols); circle = lambda x: np.abs((x + 180) % 360 - 180)
    last = (a.frame == a.groupby("play").frame.transform("max")).to_numpy(); half = np.isclose(a.rate_of_turn_unsigned, np.where(last, 1800, 900), atol=1e-4, rtol=0)      # half a turn: clockwise or not can't be said
    r = {"frames": len(a), "speed, largest change": far(a.speed, b.speed), "unsigned rate, largest change": far(a.rate_of_turn_unsigned, b.rate_of_turn_unsigned),
         "offense: angle, largest change": far(a.angle[~D], b.angle[~D]), "offense: signed rate, largest change": far(a.rate_of_turn[~D], b.rate_of_turn[~D]),
         "defense: new angle against 180 - old": far(b.angle[D], 180 - a.angle[D]), "defense: new direction against 360 - old": float(np.nanmax(circle(b.direction[D] + a.direction[D]))),
         "defense: new signed angle against 180 - old": float(np.nanmax(circle(b.signed_angle[D] - 180 + a.signed_angle[D]))), "defense: new rate against minus the old": far(b.rate_of_turn[D & ~half], -a.rate_of_turn[D & ~half])}
    print(json.dumps(r, indent=1)); assert all(v < 1e-6 for k, v in r.items() if k != "frames"); assert np.array_equal(a.speed, b.speed)
    return r | {"defense: frames with exactly half a turn, no sign to compare": int((half & D).sum())}


def plot_slow(P, ids, g, od, words):
    fig, ax = plt.subplots(4, len(ids), figsize=(3.5 * len(ids), 13.5), layout="constrained", height_ratios=(3.4, 2, 2, 2), squeeze=False); last = max(P[i].frame.max() for i in ids); top = np.ceil(max(P[i].speed.max() for i in ids))
    for j, i in enumerate(ids):
        d = P[i]; q = (d.speed < SLOW).to_numpy(); a = ax[0, j]; cx, cy = (d.x.min() + d.x.max()) / 2, (d.y.min() + d.y.max()) / 2; h = max(np.ptp(d.x), np.ptp(d.y), 6) / 2 * 1.12
        a.plot(d.x, d.y, color=BLUE, lw=1.8); a.plot(d.x[q], d.y[q], "o", color=ORANGE, ms=5, label=f"slow frame, under {SLOW:g} yd/s"); a.plot(d.x.iloc[0], d.y.iloc[0], "s", ms=8, mfc="none", mec=INK, mew=1.5, label="snap"); a.plot(d.x.iloc[-1], d.y.iloc[-1], "x", ms=8, color=INK, mew=2, label="end")
        a.set(xlim=(cx - h, cx + h), ylim=(cy - h, cy + h), xticks=np.arange(np.ceil((cx - h) / 5) * 5, cx + h, 5), yticks=np.arange(np.ceil((cy - h) / 5) * 5, cy + h, 5)); a.set_aspect("equal"); a.tick_params(labelbottom=False, labelleft=False, length=0)
        for s in (0, WIDTH):
            if cy - h < s < cy + h: a.axhline(s, color=INK2, lw=2)
        a.set_title(f"play {i}, player {d.player.iloc[0]}\nlines every 5 yd")
        ax[1, j].plot(d.frame, d.angle, color=BLUE, lw=1.6); ax[1, j].set(ylim=(0, 180), yticks=range(0, 181, 45)); rate_line(ax[2, j], d.frame, d.rate, color=BLUE, lw=1.6); rate_axis(ax[2, j])
        ax[3, j].plot(d.frame, d.speed, color=BLUE, lw=1.6); ax[3, j].set(ylim=(0, top)); ax[3, j].set_xlabel("frames since the snap")
        for r in (1, 2, 3):
            ax[r, j].set_xlim(-1, last + 1); ax[r, j].tick_params(labelleft=j == 0, labelbottom=r == 3)
            for k in d.frame[q]: ax[r, j].axvspan(k - .5, k + .5, color=ORANGE, alpha=.22, lw=0)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=3, frameon=False); ax[0, 0].set_ylabel("path on the field\n(his own way is to the right)"); ax[1, 0].set_ylabel(f"angle, degrees\n(0 = {words})"); ax[2, 0].set_ylabel("rate of turn, deg/s\n(plus = clockwise)"); ax[3, 0].set_ylabel("speed, yd/s")
    fig.suptitle(f"{name(g)}: 6 random plays where speed drops under {SLOW:g} yd/s and later goes over {AGAIN:g} yd/s. Orange = slow frames. Triangles: the rate is outside the plot."); save(fig, od / f"7_slow_and_go_{g}.png")


TEXT = {
    "title": "# Angle layer: a first look at angle and rate of turn, with defense turned around",
    "defs": ["- **Angle:** 0 = moving the way his own side goes, 90 = straight to a sideline, 180 = straight back. Left and right count the same. The offense's way is toward the end zone it attacks. The defense's way is the opposite, toward the offense's backfield.",
             "- **Signed angle:** the same, but plus = clockwise from his side's way and minus = the other side.", "- **Rate of turn:** how fast the direction changes, in deg/s. Plus = clockwise on the field, for everyone."],
    "care": ["- **Signed angle is on a circle:** -180 and 180 are the same way. OL and DB are often near both ends, so their middle signed angle is not a common direction for them.",
             "- **0 is a different way on the field for offense and defense.** An offensive and a defensive player running side by side have angles that add up to 180. The \"everyone\" plots mix the two."],
    "flip": "Plays going left were flipped so every offense goes left to right. Then defense was turned half a turn, in every play.", "column": "turned around (defense)",
    "mirror": "- **Nothing is mirrored in this version.** Players are only turned by half a turn, so left, right and clockwise are as on the field.",
    "summary": """## What the plots show

- **WR, TE, EDGE and DL start the way their own side goes.** For the first 2 s their middle angle is 14 to 22 degrees for WR, 29 to 39 for TE, 15 to 33 for EDGE and 17 to 26 for DL.
- **OL and DB start the other way.** For the first 2 s the middle angle is 141 to 163 degrees for OL and 122 to 147 for DB.
- **EDGE, DL and OL turn around between about 2.5 and 4 s.** EDGE and DL go from about 40 to 45 degrees to about 120, and to about 135 at 5 s. OL goes from 147 to 69, and to 46 at 5 s. Their middle rate of turn is highest at about 3 s (42 to 46 deg/s).
- **WR, TE and DB move toward sideways.** From 2 s to 4 s the middle angle goes from 22 to 59 for WR, 34 to 62 for TE and 147 to 108 for DB.
- **Rate of turn depends strongly on speed.** At 4 to 6 yd/s, 95% of frames turn slower than 41 to 62 deg/s, depending on position. Under 0.5 yd/s that number is 559 to 729 deg/s.
- **Nearly all impossible-looking rates are on slow frames.** 9,823 frames (1.0%) are over 360 deg/s, and 9,774 of them are under 1 yd/s. Only 1 is over 2 yd/s. Only 10 are near a jump in the tracked position. When a player is almost still, tracking wobble can swing the direction, and so can a real stop and turn. These numbers don't separate the two.
- **Slowing down and going again is common for some positions:** 43% of DL plays, 36% of OL and EDGE, 23% of DB, 17% of TE and 12% of WR. In all 42 drawn plays, the fastest turn of the play is on a slow frame (the plays were picked for having slow frames).
- **How much of each position is slow varies a lot.** 52% of OL frames are under 2 yd/s, against 19% for WR.
- **The all-frames plots look like one connected cloud** at every position, but most have more than one dark area along the angle (for EDGE and DL: near 0, and a weaker one above about 105. For OL: near 180, and a weaker one below about 75). No test for separate groups was run.
- **Our direction agrees with the vendor's:** the middle difference is 0.7 degrees on frames over 1 yd/s. 171 of 840,600 frames differ by more than 30 degrees, and 140 of those are under 2 yd/s."""}


def extra(od):
    c = json.loads((od / "check_against_first.json").read_text()); n = pd.read_csv(od / "slow_and_go.csv")
    return ["## Slowing down and going again", "", f"6 random plays per position (seed 1) where speed drops under {SLOW:g} yd/s and later goes back over {AGAIN:g} yd/s: " + ", ".join(f"[{g}](7_slow_and_go_{g}.png)" for g in POS) + ".", "",
            "- **Rows:** the path on the field, then angle, rate of turn and speed over time. Orange marks every frame under 1 yd/s, also at the start of the play.", "- **The path** is turned so his own way is to the right, which matches angle 0. Each play has its own zoom, with a line every 5 yd.",
            "- **Which plays count:** after the snap there is a frame at 1 yd/s or more, then one under 1, then one over 2. The first part is needed because most plays start slow, so almost all would count without it.", "", "How many plays do this:", "", md(n, ".1f"), "",
            "## Checked against the first version", "", f"On all {c['frames']:,} frames: speed is identical, and unsigned rate changes by less than 0.000001 deg/s (rounding in the computer). Offense is unchanged. For defense, the angle is 180 minus the old one and the rate is the old one with the opposite sign. {c['defense: frames with exactly half a turn, no sign to compare']} defense frames turn by exactly half a circle, so their sign means nothing in either version.", ""]


def main():
    use(own_way, "the way his side goes"); cfg = load_config(); od = out_dir(cfg, "reports", "angle", "explore_v2"); F, u = run(od, cfg)
    (od / "check_against_first.json").write_text(json.dumps(compare(F, od), indent=1))
    ok = F.groupby("play").speed.agg(slows_and_goes); v = u[u.unit_id.isin(ok.index[ok])]; shown = pick(v, np.random.default_rng(1)); assert all(len(i) == 6 for i in shown.values())
    n = pd.DataFrame([{"position": name(g), "plays": int((u.pos_group == g).sum()), "slow, then over 2 yd/s": int((v.pos_group == g).sum())} for g in POS]); n["% of plays"] = n.iloc[:, 2] / n.plays * 100; n["drawn plays"] = [", ".join(map(str, shown[g])) for g in POS]
    n.to_csv(od / "slow_and_go.csv", index=False, float_format="%.3f"); P = {i: d for i, d in F[F.play.isin(sum(shown.values(), []))].groupby("play")}
    pd.read_csv(od / "flipped.csv").rename(columns={"mirrored (defense)": TEXT["column"]}).to_csv(od / "flipped.csv", index=False)
    with workers() as pool:
        pool.starmap(plot_slow, [({i: P[i] for i in shown[g]}, shown[g], g, od, "the way his side goes") for g in POS])
    report(od, TEXT, extra(od))


if __name__ == "__main__":
    main()
