"""Drawings for all four layers together: the 16 pairs of moments and three charts (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.together4_plots"""
from . import speedtypes_run as R0  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import fixed4 as F, together as G
from .common import load_config
from .together4_run import LAYERS, SIDES, where
from .together_run import allowed, tracking

C = {"path": "#2a78d6", "speed": "#eb6834", "angle": "#179f72", "layer 4": "#7a5cc0"}; GRAY, INK, MUTED = "#c9c9c9", "#1a1a1a", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9.5, "axes.titlelocation": "left"})


def piece_at(b, f):
    """Start and end frame of the piece at frame f."""
    b = np.asarray(b); i = min(np.searchsorted(b[:-1], f, "right") - 1, len(b) - 2); return int(b[i]), int(b[i + 1])


def moment(t, a):
    """Everything to draw one moment: the play turned so the layer 4 piece starts upward (bending right), its speed, and the pieces of the other layers around it."""
    f = F.frames(t["k"], t["x"], t["y"]); h = np.radians(f[a, 3]); d = f[:, :2] - f[a, :2]; q = np.c_[d[:, 0] * np.cos(h) - d[:, 1] * np.sin(h), d[:, 0] * np.sin(h) + d[:, 1] * np.cos(h)]; q[:, 0] *= -1 if q[a + 4, 0] < 0 else 1; L = G.path_layer(t["k"], t["x"], t["y"], G.settled()[0]); _, _, e = G.speed_layer(t["k"], t["x"], t["y"]); kn = G.angle_layer(t["k"], t["x"], t["y"])[2]; return q, f[:, 2], {l: piece_at(b, a + 2) for l, b in zip(LAYERS, (L["frame"], e, kn))}


def draw_pairs(od, tr, T, kind, file, title):
    q = T[T.kind == kind]; fig = plt.figure(figsize=(15, 17)); out = fig.subfigures(4, 2, wspace=.02, hspace=.03); fig.suptitle(title, x=.012, y=1.035, ha="left", fontsize=13, fontweight="bold"); fig.text(.012, 1.012, "Turned so each layer 4 piece starts upward and bends right. Purple = the layer 4 piece (0.4 s). Lines beside the path = the path (blue) and angle (green) pieces around it. Below: speed in yd/s over time, with the speed piece in orange.", fontsize=9, color=MUTED)
    for sf, r in zip(out.ravel(), q.to_dict("records")):
        ax = sf.subplots(2, 2, gridspec_kw={"height_ratios": [2.6, 1], "wspace": .12, "hspace": .16, "left": .05, "right": .98, "top": .83, "bottom": .08}); M = [moment(tr[r["data"], r[f"id_{w}"]], int(r[f"first_frame_{w}"])) for w in "ab"]; R = 0
        for z, sp, P in M: lo, hi = min(P["path"][0], P["angle"][0]), max(P["path"][1], P["angle"][1]) + 1; R = max(R, np.ptp(z[lo:hi], axis=0).max() / 2)
        R = R * 1.12 + .3; top = max(max(m[1]) for m in M) * 1.08; sf.text(.05, .96, f"{r['data'].capitalize()}: gap in layer 4 {r['gap in layer 4']:.1f}, gap in the other three {r['gap in the other three (1 = average)']:.1f} (1 = average)", fontsize=9.5, fontweight="bold")
        for j, (w, (z, sp, P)) in enumerate(zip("ab", M)):
            a = int(r[f"first_frame_{w}"]); u = ax[0, j]; lo, hi = min(P["path"][0], P["angle"][0]), max(P["path"][1], P["angle"][1]) + 1; c = (z[lo:hi].min(0) + z[lo:hi].max(0)) / 2; u.plot(*z.T, color=GRAY, lw=1.6); nv = np.gradient(z, axis=0); nv = np.c_[-nv[:, 1], nv[:, 0]] / np.maximum(np.hypot(*nv.T), 1e-3)[:, None]
            for l, s in (("path", .035), ("angle", -.035)): i = slice(P[l][0], P[l][1] + 1); u.plot(*(z[i] + s * R * 2 * nv[i]).T, color=C[l], lw=1.6)
            u.plot(*z[a:a + 5].T, color=C["layer 4"], lw=4.5, solid_capstyle="round"); u.plot(*z[0], "o", mfc="white", mec=INK, ms=5); u.set(xlim=(c[0] - R * 1.35, c[0] + R * 1.35), ylim=(c[1] - R, c[1] + R), xticks=[], yticks=[], aspect="equal"); [v.set_visible(False) for v in u.spines.values()]; n = 1 if R < 4 else 5; x0, y0 = c[0] + R * 1.3 - n, c[1] - R * .97; u.plot([x0, x0 + n], [y0, y0], color=INK, lw=1.5); u.text(x0 + n / 2, y0 + R * .03, f"{n} yd", ha="center", va="bottom", fontsize=8, color=MUTED)
            u.set_title(f"{r[f'position_{w}']} {r[f'id_{w}']}, {a / 10:.1f} s: layer 4 type {r[f'name_{w}']}\npath {r[f'path_{w}']}, speed {r[f'speed_{w}']}, angle {r[f'angle_{w}']}", fontsize=8.5); v = ax[1, j]; s = np.arange(len(sp)) / 10; v.plot(s, sp, color=GRAY, lw=1.6); i = slice(P["speed"][0], P["speed"][1] + 1); v.plot(s[i], sp[i], color=C["speed"], lw=2); v.plot(s[a:a + 5], sp[a:a + 5], color=C["layer 4"], lw=4.5, solid_capstyle="round"); v.set(ylim=(0, top), xlim=(0, s[-1])); v.tick_params(labelsize=7.5, length=2)
    fig.savefig(od / file, dpi=110, bbox_inches="tight", facecolor="white"); plt.close(fig)


def fig_overlap(od):
    O = pd.read_csv(od / "tables/1_overlap.csv"); O = O[(O.moments == "main") & (O.guessed == "layer 4")].fillna({"shuffled": ""}); N = ["path types", "speed types", "angle types", "all three", "all three and how far into each piece"]; fig, ax = plt.subplots(1, 2, figsize=(11, 3), sharey=True, sharex=True)
    for a, s in zip(ax, SIDES):
        for i, n in enumerate(N):
            z = O[(O.data == s) & (O["from"] == n)].set_index("shuffled"); v = z.loc[""]; a.barh(i, v["uncertainty gone, %"], height=.55, color=C["layer 4"]); a.plot([v.low, v.high], [i, i], color=INK, lw=1.2); a.text(v.high + 1.5, i, f"{v['uncertainty gone, %']:.0f}", va="center", color=INK)
            if "play" in z.index: a.plot([max(z.loc["play", "uncertainty gone, %"], 0)] * 2, [i - .36, i + .36], color="#8a8a8a", lw=2)
        a.set(title=s.capitalize(), xlim=(0, 100), yticks=range(len(N)), yticklabels=N, xlabel="% of the uncertainty about the layer 4 type that is gone"); a.invert_yaxis() if a is ax[0] else None; a.tick_params(length=0)
    ax[0].text(0, -.32, "Gray mark: the same with types shuffled inside the play. Black line: 95% range.", transform=ax[0].transAxes, fontsize=8, color=MUTED); fig.savefig(od / "overlap.png", dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig)


def fig_cuts(od):
    O = pd.read_csv(od / "tables/3_cuts.csv"); fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for a, s in zip(ax, SIDES):
        for l in LAYERS:
            z = O[(O.data == s) & (O.cuts == "real") & (O.layer == l)].sort_values("borders later"); a.fill_between(z["borders later"], z.low, z.high, color=C[l], alpha=.15, lw=0); a.plot(z["borders later"], z.difference, color=C[l], lw=2, marker="o", ms=5, label=f"{l} cuts"); m = O[(O.data == s) & (O.cuts == "moved") & (O.layer == l)]; a.plot(0, m.difference, "_", color=C[l], ms=16, mew=2.5)
        a.axhline(0, color=GRAY, lw=1); a.set(title=s.capitalize(), xticks=range(-2, 3), xticklabels=["2 before", "1 before", "at the cut", "1 after", "2 after"])
    ax[0].set_ylabel("type changes more often, points"); ax[1].legend(frameon=False, loc="upper right", bbox_to_anchor=(1.32, 1)); ax[0].text(0, -.2, "Layer 4 borders around a cut, against all other borders. Short flat marks: the same cuts moved to random places.", transform=ax[0].transAxes, fontsize=8, color=MUTED); fig.savefig(od / "cuts.png", dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig)


def fig_turns(od):
    W = pd.read_csv(od / "tables/4_profile.csv"); W["d"] = W["share, %"] - W["random order, %"]; fig, ax = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
    for a, s in zip(ax, SIDES):
        z = W[W.data == s].pivot(index="type", columns="pieces from the turn", values="d"); m = a.imshow(z, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f1f1f1", "#d6452a"]), vmin=-25, vmax=25, aspect="auto"); [a.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 17 else INK) for (i, j), v in np.ndenumerate(z.to_numpy()) if abs(v) >= 3]; a.set(title=s.capitalize(), xticks=range(9), xticklabels=[f"{int(u):+d}" if u else "turn" for u in z.columns], yticks=range(19), yticklabels=["still", *range(1, 19)], xlabel="layer 4 pieces from the middle of the turn (0.4 s each)"); a.tick_params(length=0); a.grid(False); [v.set_visible(False) for v in a.spines.values()]
    ax[0].set_ylabel("layer 4 type"); fig.colorbar(m, ax=ax, shrink=.6, label="points above or below random order"); fig.savefig(od / "fast_turns.png", dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig)


def main():
    cfg = load_config(); od, _ = where(); T = pd.read_csv(od / "tables/6_pairs.csv", dtype={"name_a": str, "name_b": str}); u, r = allowed(cfg); ids = lambda s: set(T[T.data == s][["id_a", "id_b"]].to_numpy().ravel()); from .together_view import find; U = find(cfg, sorted(ids("games")), sorted(ids("combine"))); tr = {(t["data"], t["id"]): t for t in tracking(cfg, *U)}
    draw_pairs(od, tr, T, "same layer 4, others different", "pairs_same_layer4.png", "Same layer 4 type, very different types in the other three layers"); draw_pairs(od, tr, T, "others the same, layer 4 different", "pairs_other_way.png", "Same path, speed and angle type, very different layer 4 types"); fig_cuts(od); fig_turns(od)
    if (od / "tables/1_overlap.csv").exists(): fig_overlap(od)
    print("drawn")


if __name__ == "__main__":
    main()
