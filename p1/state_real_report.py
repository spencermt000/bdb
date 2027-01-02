"""State models, the small test on real plays: report and pictures from the saved tables (LOG.md 2027-01-01).

    .venv/bin/python -m p1.state_real_report     -> report.md next to the tables

The words are in state_real_words.md, the tables are made here."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import state_real as R, state_setup as S
from .check1_setup_report import md
from .common import load_config, out_dir
from .speed_explore import GRID, INK, INK2, SURF, plt

RAMP = LinearSegmentedColormap.from_list("speed", ["#e8f0fb", "#9cc3f2", "#257de0", "#0b3d80"]); TOP = 9.          # one hue: light = slow, dark = fast
EVENT = {"hard brake": ("v", "#ec4647"), "hard speed-up": ("^", "#008a17"), "sharp turn": ("D", "#f2a600")}
f = lambda v, d=0, u="": "" if pd.isna(v) else f"{v:.{d}f}{u}"


def strip(a, y, z, speed):
    at = 0
    for k, n in S.stays([z])[["state", "length"]].itertuples(index=False):
        a.barh(y, n / 10, left=(at + S.EDGE) / 10, height=.74, color=RAMP(min(speed[k] / TOP, 1.)), edgecolor=SURF, lw=1.4)
        if n >= 3: a.text((at + n / 2 + S.EDGE) / 10, y, str(k), ha="center", va="center", fontsize=6.5, color=INK if speed[k] < 5 else "white")
        at += n


def pictures(od, G, N, T, D):
    """12 plays of 12 players at random, 6 per position."""
    U, E = D["U"], R.events(D["U"]); rng = np.random.default_rng(R.SEED + 1); see = np.concatenate(D["see"])[:, 0]; lab = np.concatenate(D["labels"]); ph = [{k: see[lab[:, j] == k].mean() for k in np.unique(lab[:, j])} for j in (0, 1)]; Z = [(f"fit {n[0]}", {r["type"]: r["speed, yd/s"] for r in T[T.fit == n].to_dict("records")}, [z.astype(int) + 1 for z in G[n]["start", int(N.loc[n, "start read"]), 0]["read"]]) for n in R.FITS]; O = []
    for p in S.POSITIONS:
        pick = []
        for i in rng.permutation(np.flatnonzero(U.position == p)):
            if U.player[i] not in set(U.player[pick]): pick.append(int(i))
            if len(pick) == 6: break
        fig = plt.figure(figsize=(17, 13), layout="constrained"); outer = fig.add_gridspec(2, 3)
        for c, i in enumerate(pick):
            g = outer[c // 3, c % 3].subgridspec(3, 1, height_ratios=(1.7, 1, 1.5)); x, y = D["xy"][i]; v = D["see"][i]; t = (np.arange(len(v)) + S.EDGE) / 10; a = fig.add_subplot(g[0]); a.plot(x, y, color=INK2, lw=1.6); a.plot(x[0], y[0], "o", color=INK, ms=6); a.set_aspect("equal", "datalim"); a.set_title(f"{p}, {'game play' if U.data[i] == 'games' else 'combine rep'} {U.play[i]}", loc="left"); a.grid(color=GRID, lw=.6); b = fig.add_subplot(g[1]); b.plot(t, v[:, 0], color=INK2, lw=1.6); b.set_ylim(0, 11.5); b.set_ylabel("yd/s"); b.grid(color=GRID, lw=.6)
            for k, (m, col) in EVENT.items():
                q = E[(E.play == i) & E.main & (E.kind == k)]["at"].to_numpy(); q = q[(q >= 0) & (q < len(v))]
                if len(q): b.scatter((q + S.EDGE) / 10, v[q, 0], marker=m, s=44, color=col, edgecolor=SURF, zorder=3); a.scatter(x[q + S.EDGE], y[q + S.EDGE], marker=m, s=44, color=col, edgecolor=SURF, zorder=3)
            d = fig.add_subplot(g[2], sharex=b); [strip(d, -j, D["labels"][i][:, j], ph[j]) for j in (0, 1)]; [strip(d, -2 - j, z[i], sp) for j, (_, sp, z) in enumerate(Z)]; d.set_yticks([-j for j in range(2 + len(Z))], ["phase 1 speed", "phase 1 angle", *[n for n, _, _ in Z]], fontsize=8); d.tick_params(axis="y", length=0); d.set_xlabel("s"); O.append({"position": p, "data": U.data[i], "play": U.play[i]})
        h = [plt.Line2D([], [], marker=m, color=c, ls="", ms=7, label=k) for k, (m, c) in EVENT.items()] + [plt.Rectangle((0, 0), 1, 1, color=RAMP(q / TOP), label=f"type that averages {q} yd/s") for q in (0, 3, 6, 9)]; fig.legend(handles=h, loc="outside lower center", ncols=7, frameon=False); fig.suptitle(f"6 {p} plays at random. Number = type, only comparable inside a row. Dot = start", fontsize=11); fig.savefig(od / f"plays_{p}.png", dpi=80); plt.close(fig)
    pd.DataFrame(O).to_csv(od / "picture_plays.csv", index=False)


def main():
    od = R.where(); N = pd.read_csv(od / "numbers.csv").set_index("fit"); T = pd.read_csv(od / "each_type.csv"); C = pd.read_csv(od / "checks.csv"); assert not C.wrong.any(); D = R.data(); U = D["U"]; G = pickle.loads((od / "work" / "fits.pkl").read_bytes()); t = {"checks": str(len(C))}; F = list(R.FITS); g = lambda n, c, d=0, u="": f(N.loc[n, c], d, u); tab = lambda rows: md(pd.DataFrame([{"": name, **{n: fn(n) for n in F}} for name, fn in rows]))
    q = U.groupby(["position", "data"]).agg(plays=("play", "size"), players=("player", "nunique"), frames=("frames", "sum")).reset_index(); t["sample"] = md(q)
    t["stays"] = tab([(f"{n}{s or ', all'}", lambda k, c=c, s=s, d=d: g(k, c + s, d)) for s in ("", ", games", ", combine") for n, c, d in (("Stays per play", "stays per play", 1), ("Length, middle, frames", "length, middle", 0), ("Length, 10%", "length, 10%", 0), ("Length, 90%", "length, 90%", 0))] + [("Types used, of 32", lambda k: g(k, "states used")), ("Types that hold 90% of the time", lambda k: g(k, "hold 90% of time")), ("Types with fewer than 10 players", lambda k: g(k, "tiny"))])
    one = pd.read_csv(out_dir(load_config(), "reports", "state", "1_dial") / "scorecard.csv"); two = pd.read_csv(out_dir(load_config(), "reports", "state", "2_steady") / "scorecard.csv"); made = two[two.dial == R.DIAL].set_index(["kind", "input", "rule", "types"])
    def m(n, kind, c, d=2): w, r = R.FITS[n]; return " / ".join(f(made.at[(kind, w, "motion rule" if r else "values", K), c], d) for K in (16, 64))
    words = (("steady", "Made-up, steady changes, 16 / 64 types"), ("lengths", "Made-up, states with lengths, 16 / 64 types"), ("none", "Made-up, no states, 16 / 64 types")); t["halves"] = tab([("**Real plays, 32 types**", lambda k: f"**{g(k, 'halves', 2)}** ({g(k, 'halves, lowest', 2)} to {g(k, 'halves, highest', 2)})"), *[(w, lambda k, s=s: m(k, s, "other half")) for s, w in words], ("Real plays, other start", lambda k: f"{g(k, 'other start', 2)} (lowest {g(k, 'other start, lowest', 2)})")])
    t["kept"] = tab([(f"{a}, {c} of 5", lambda k, u=u, c=c: f"{g(k, f'{u}, {c} of 5')} types, {g(k, f'{u}, {c} of 5, time %')}% of the time") for u, a in (("loose", "Found again"), ("strict", "Strict")) for c in (3, 5)])
    t["madekept"] = tab([(f"{w}, {a}, {c} of 5", lambda k, s=s, u=u, c=c: m(k, s, f"{u}, {c}+ splits", 0)) for s, w in (words[0], words[2]) for u, a in (("loose", "found again"), ("strict", "strict")) for c in (3, 5)])
    t["events"] = md(pd.DataFrame([{"events": f"{k}{'' if w == 'main' else ', all'}", "number": g(F[0], f"{w}, {k}: number"), **{f"{n}: borders on one (luck)": f"{g(n, f'{w}, {k}: borders')}% ({g(n, f'{w}, {k}: borders, luck')}%)" for n in F}, **{f"{n}: events with a border (luck)": f"{g(n, f'{w}, {k}: events')}% ({g(n, f'{w}, {k}: events, luck')}%)" for n in F}} for w in ("main", "all") for k in ("any", *R.KINDS)]))
    t["short"] = tab([(f"Time in short stays between longer ones, {c} frames or fewer", lambda k, c=c: g(k, f"short {c}: time, %", 1, "%")) for c in R.SHORT] + [(f"Share of all stays, {c} frames or fewer", lambda k, c=c: g(k, f"short {c}: stays, %", 0, "%")) for c in R.SHORT])
    for j, n in enumerate(F):
        q = T[T.fit == n].sort_values("speed, yd/s"); t[f"types{j + 1}"] = md(pd.DataFrame({"type": q.type, "game time": q["game time, %"].map(lambda v: f(v, 1, "%")), "combine time": q["combine time, %"].map(lambda v: f(v, 1, "%")), "WR / DB": [f"{f(a)} / {f(b)}%" for a, b in zip(q["WR, %"], q["DB, %"])], "players": q.players, "speed, yd/s": q["speed, yd/s"].map(lambda v: f(v, 1)), "speed change, yd/s per s": q["speed change, yd/s per s"].map(lambda v: f"{v:+.1f}"), "turn, deg/s": q["turn, deg/s"].map(lambda v: f(v)), "middle length": q["middle length"].map(lambda v: f(v)), "found again, of 5": q["found again"], "strict, of 5": q["found again, strict"]}))
    w = np.repeat((U.position == "WR").to_numpy(), [len(z) for z in D["D"]]); t["wr"] = f(100 * w.mean()); t["db"] = f(100 - 100 * w.mean()); pictures(od, G, N, T, D); out = Path(__file__).with_name("state_real_words.md").read_text(); pd.Series(t).to_json(od / "work" / "tables.json")
    for a, b in t.items(): out = out.replace("{{" + a + "}}", b)
    assert "{{" not in out; (od / "report.md").write_text(out)


if __name__ == "__main__":
    main()
