"""Speed layer: a closer look at plays with no cuts, from the saved full run (LOG.md, 2026-12-22). Nothing is cut or typed here.

    .venv/bin/python -m p1.speednocut          -> section 11 of out/reports/speed/types_full/report.md
"""
import re

import numpy as np
import pandas as pd

from . import speedtypes as Q
from .common import load_config
from .speed_explore import BLUE, INK2, ORANGE, POS, name, plt, save
from .speedfull import PAIR
from .speedhold_run import md

SIX = [p for p in POS if p != "LB"]
KINDS = ["plays with no cuts", "other last segments", "finished segments", "finished first segments"]
BINS = ([0, 10, 20, 30, 40, 10 ** 6], ["under 10", "10 to 19", "20 to 29", "30 to 39", "40 or more"])
START, END = "## 11. Plays with no cuts", "## Drawings and files"
f1 = lambda x: "-" if pd.isna(x) else f"{x:.1f}"


def split(a):
    """The four groups of segments. A play with no cuts is a play with one segment."""
    one = (a.groupby("play").segment.transform("size") == 1).to_numpy(); last = a.last_segment.to_numpy()
    return dict(zip(KINDS, (a[one], a[last & ~one], a[~last], a[~last & (a.segment == 1).to_numpy()])))


def six(t, col):
    """Average over the six positions, each counting the same."""
    return t[t.position != "LB"].groupby("position")[col].mean().mean()


def insert(text, section):
    """Puts the section before the list of files, replacing an earlier copy of it."""
    text = re.sub(re.escape(START) + r".*?(?=" + re.escape(END) + ")", "", text, flags=re.S); assert text.count(END) == 1
    return text.replace(END, section.rstrip() + "\n\n" + END)


def draw(rows, V, A, head, f):
    fig, ax = plt.subplots(6, 4, figsize=(19, 21), layout="constrained", height_ratios=(1.2, 1) * 3)
    for j, r in enumerate(rows.itertuples()):
        s, v = V[r.play]; k = np.arange(len(s)); u = np.linspace(0, len(s) - 1, Q.N_PT); m = A[r.type - 1]; i, c = 2 * (j // 4), j % 4
        for x, y, z in ((ax[i, c], 100 * s / s.max(), m[:Q.N_PT]), (ax[i + 1, c], v, m[Q.N_PT:])):
            x.plot(k, y, color=BLUE, lw=2.3); x.plot(u, z, color=ORANGE, lw=2.3, ls=(0, (4, 2)))
        ax[i, c].set_ylim(0, 105); ax[i + 1, c].axhline(0, color=INK2, lw=.7); ax[i + 1, c].set_ylim(-8, 8); ax[i + 1, c].set_xlabel("frames since the snap")
        ax[i, c].set_title(f"{name(r.position)}, play {r.play}, type {r.type}\nhis max {r.his_max:.1f} yd/s. Gaps {r.speed_gap_pct:.1f}% and {r.acceleration_gap:.2f} yd/s²{'' if r.fits else '  x'}", loc="left", fontsize=10)
        if c == 0:
            ax[i, c].set_ylabel("speed, % of his max"); ax[i + 1, c].set_ylabel("acceleration, yd/s²")
    fig.suptitle(head + "\nBlue = the whole play. Orange, dashed = the type's average. x = over a limit", fontsize=13); save(fig, f, 75)


def main():
    od = load_config()["paths"]["out"] / "reports/speed/types_full"; a = pd.read_parquet(od / "segment_types.parquet"); a["fit"] = 100.0 * a.fits
    a["miss_s"], a["miss_a"] = 100.0 * (a.speed_gap_pct > PAIR[0]), 100.0 * (a.acceleration_gap > PAIR[1]); a["up"] = 100.0 * (a.end_speed > a.start_speed); a["tiny"] = 100.0 * a.type_under_10_players; a["length"] = pd.cut(a.frames, BINS[0], right=False, labels=BINS[1]).astype(str)
    g = split(a); z = g[KINDS[0]]; plays = a.drop_duplicates("play").position.value_counts(); col = lambda p: "LB (2 players)" if p == "LB" else p
    n = pd.DataFrame([{"position": col(p), "plays": f"{plays[p]:,}", "with no cuts": int((q := z[z.position == p]).shape[0]), "% of plays": f1(100 * len(q) / plays[p]), "players": q.nfl_id.nunique(), "middle frames": f"{q.frames.median():.0f}", "middle max, yd/s": f1(q.his_max.median()), "faster at the end than at the start, %": f1(q.up.mean())} for p in POS])
    fit = pd.DataFrame([{"within both limits, % (number)": k, **{col(p): f"{f1(t.fit[t.position == p].mean())} ({(t.position == p).sum():,})" for p in POS}, "all six": f1(six(t, "fit"))} for k, t in g.items()])
    why = pd.DataFrame([{"segments": k, "over the speed limit, %": f1(six(t, "miss_s")), "over the acceleration limit, %": f1(six(t, "miss_a")), "faster at the end than at the start, %": f1(six(t, "up")), "in types under 10 players, %": f"{six(t, 'tiny'):.2f}", "middle frames": f"{t.frames[t.position != 'LB'].median():.0f}"} for k, t in g.items()])
    ln = pd.DataFrame([{"frames": b, **{k: f"{f1(q.fit.mean())} ({len(q):,})" if len(q := t[(t.length == b) & (t.position != "LB")]) else "-" for k, t in g.items()}} for b in BINS[1]])
    share = {k: 100 * pd.concat([t.type[t.position == p].value_counts(normalize=True) for p in SIX], axis=1).reindex(range(1, a.type.max() + 1)).fillna(0).mean(axis=1) for k, t in g.items()}; o = share[KINDS[0]].sort_values(ascending=False); z6 = z[z.position != "LB"]
    Ty = pd.read_csv(od / "types.csv").set_index("type"); ty = pd.DataFrame([{"type": k, "plays with no cuts": int((z6.type == k).sum()), **{f"{h}, %": f1(share[h][k]) for h in KINDS}, "no cuts, within both limits, %": f1(z6.fit[z6.type == k].mean()), "the type's middle frames": f"{Ty['frames middle'][k]:.0f}"} for k in o.index[:15]])
    top = pd.DataFrame([{"position": col(p), "different types": q.type.nunique(), "five most common types (% of its plays with no cuts)": ", ".join(f"{k} ({x:.0f})" for k, x in (100 * q.type.value_counts(normalize=True).sort_index().sort_values(ascending=False, kind="stable")).head(5).items())} for p in POS if len(q := z[z.position == p])])
    cum = o.cumsum().to_numpy(); need = int((cum < 90).sum() + 1); worst = z6.sort_values("gap_together", ascending=False).head(12); rnd = z6.sort_values("play").iloc[np.random.default_rng(0).choice(len(z6), 12, replace=False)]
    F = pd.read_parquet(od.parent / "explore/vectors.parquet", filters=[("play", "in", [int(x) for x in (*worst.play, *rnd.play)])]); V = {p: (t.speed.to_numpy(), t.acceleration.to_numpy()) for p, t in F.sort_values(["play", "frame"]).groupby("play")}; c = np.load(od / "average_curves.npz"); A = c[next(k for k in c if k.endswith(f"|{len(plays) and a.play.nunique()}"))]
    for r in (*worst.itertuples(), *rnd.itertuples()):  # the drawn curves must give the saved gaps
        s, v = V[r.play]; assert len(s) == r.frames + 1; e = Q.numbers(s, v, np.array([0]), np.array([len(s) - 1]), np.array([s.max()]))[0] - A[r.type - 1]; assert np.allclose([np.sqrt((e[:20] ** 2).mean()), np.sqrt((e[20:] ** 2).mean())], [r.speed_gap_pct, r.acceleration_gap], atol=1e-3)
    draw(rnd, V, A, "12 random plays with no cuts", od / "no_cuts_random.png"); draw(worst, V, A, "The 12 plays with no cuts that fit worst (largest gap together)", od / "no_cuts_worst.png")
    sec = [START, "", "A play with no cuts is one segment, from the snap to the end of the play. It is saved as a last segment, so it didn't help make the types. Totals count the six positions equally and leave out LB. Finished first segments are there because they also start at the snap. No cuts or types were changed.", "", SUMMARY, "", "**How many**", "", md(n), "", "**Do they fit?**", "", md(fit), "", md(why), "", "**By length in frames** (all segments together, positions not weighted)", "", md(ln), "",
           "**Which types they get**", "", f"{z6.type.nunique()} of the {a.type.max()} types are used, and {need} of them hold 90%. By position:", "", md(top), "", "The 15 most common types, with the share of each kind of segment that gets them:", "", md(ty), "", "**Drawings:** [12 random](no_cuts_random.png), [the 12 that fit worst](no_cuts_worst.png)", ""]
    p = od / "report.md"; p.write_text(insert(p.read_text(), "\n".join(sec))); print("\n".join(sec)); print(worst[["play", "position", "frames", "his_max", "miss_s", "miss_a"]].to_string(), "\n", (z6.his_max < 2).sum(), z6[z6.his_max < 2].fit.mean(), z6[z6.his_max >= 2].fit.mean())


SUMMARY = "<!-- SUMMARY -->"

if __name__ == "__main__":
    main()
