"""State models on the 80 real players, more starts and all four combinations: report and pictures (LOG.md 2027-01-01).

    .venv/bin/python -m p1.state_more_report     -> report.md next to the tables"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
from pathlib import Path

import pandas as pd

from . import state_more as M, state_real as R, state_real_report as P
from .check1_setup_report import md
from .common import load_config, out_dir
from .speed_explore import GRID, INK2, plt

f = P.f; COL = ("#257de0", "#ec4647", "#008a17", "#b06a00")


def main():
    od = M.where(); N = pd.read_csv(od / "numbers.csv").set_index("fit"); T = pd.read_csv(od / "each_type.csv"); B = pd.read_csv(od / "more_starts.csv"); L = pd.read_csv(od / "each_start.csv"); C = pd.read_csv(od / "checks.csv"); assert not C.wrong.any(); F = list(M.FITS); D = R.data(); g = lambda n, c, d=0, u="": f(N.loc[n, c], d, u); tab = lambda rows: md(pd.DataFrame([{"": name, **{n: fn(n) for n in F}} for name, fn in rows])); t = {"checks": str(len(C))}
    b = lambda n, w, k: B[(B.fit == n) & (B.what == w) & (B.starts == k)].iloc[0]; t["starts"] = tab([(f"{'Same players' if w == 'same players' else 'Two halves'}, best of {k}", lambda n, w=w, k=k: f"{b(n, w, k)['agree']:.2f} ({b(n, w, k)['10%']:.2f} to {b(n, w, k)['90%']:.2f})") for w, q in (("same players", (1, 2, 5, 10)), ("two halves", (1, 2, 3, 4))) for k in q])
    made = pd.concat([pd.read_csv(out_dir(load_config(), "reports", "state", "2_steady") / "scorecard.csv")]); made = made[made.dial == R.DIAL].set_index(["kind", "input", "rule", "types"])
    def m(n, kind): w, r = M.FITS[n]; return " / ".join(f(made.at[(kind, w, "motion rule" if r else "values", K), "other half"], 2) for K in (16, 64))
    t["made"] = tab([("**Real plays, 1 start, 32 types**", lambda n: f"**{b(n, 'two halves', 1)['agree']:.2f}**"), ("Made-up, steady changes, 16 / 64 types", lambda n: m(n, "steady")), ("Made-up, no states, 16 / 64 types", lambda n: m(n, "none")), ("Real plays, 4 starts", lambda n: f"{b(n, 'two halves', 4)['agree']:.2f}")])
    l = L.groupby("fit"); t["each"] = tab([("The best start agrees with the other 19, on average", lambda n: f(L[(L.fit == n) & (L["behind the best"] > 0)]["agrees with the best"].mean(), 2)), ("and with the second best", lambda n: f(L[L.fit == n].sort_values("behind the best")["agrees with the best"].iloc[1], 2)), ("Second best is behind by (log score)", lambda n: f(L[L.fit == n].sort_values("behind the best")["behind the best"].iloc[1])), ("The middle start is behind by", lambda n: f(l.get_group(n)["behind the best"].median())), ("Last round still gained, middle start", lambda n: f(l.get_group(n)["last round gained"].median(), 1))])
    t["kept"] = tab([(f"{a}, {c} of 5", lambda n, u=u, c=c: f"{g(n, f'{u}, {c} of 5')} types, {g(n, f'{u}, {c} of 5, time %')}% of the time") for u, a in (("loose", "Found again"), ("strict", "Strict")) for c in (3, 5)])
    t["stays"] = tab([("Stays per play", lambda n: g(n, "stays per play", 1)), ("Stays per play, games / combine", lambda n: f"{g(n, 'stays per play, games', 1)} / {g(n, 'stays per play, combine', 1)}"), ("Length in frames, middle (10% to 90%)", lambda n: f"{g(n, 'length, middle')} ({g(n, 'length, 10%')} to {g(n, 'length, 90%')})"), ("Types used, of 32", lambda n: g(n, "states used")), ("Types that hold 90% of the time", lambda n: g(n, "hold 90% of time")), ("Fewest players of a type", lambda n: str(T[T.fit == n].players.min())), ("Time in short stays between longer ones, 5 frames or fewer", lambda n: g(n, "short 5: time, %", 1, "%"))])
    t["events"] = tab([("Borders on an event (luck)", lambda n: f"{g(n, 'main, any: borders')}% ({g(n, 'main, any: borders, luck')}%)"), *[(f"{'Events' if k == 'any' else k.capitalize() + 's'} with a border (luck)", lambda n, k=k: f"{g(n, f'main, {k}: events')}% ({g(n, f'main, {k}: events, luck')}%)") for k in ("any", *R.KINDS)]])
    for j, n in enumerate(F):
        q = T[T.fit == n].sort_values("speed, yd/s"); t[f"types{j + 1}"] = md(pd.DataFrame({"type": q.type, "game time": q["game time, %"].map(lambda v: f(v, 1, "%")), "combine time": q["combine time, %"].map(lambda v: f(v, 1, "%")), "WR / DB": [f"{f(x)} / {f(y)}%" for x, y in zip(q["WR, %"], q["DB, %"])], "players": q.players, "speed, yd/s": q["speed, yd/s"].map(lambda v: f(v, 1)), "speed change, yd/s per s": q["speed change, yd/s per s"].map(lambda v: f"{v:+.1f}"), "turn, deg/s": q["turn, deg/s"].map(lambda v: f(v)), "middle length": q["middle length"].map(lambda v: f(v)), "found again, of 5": q["found again"], "strict, of 5": q["found again, strict"]}))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained", sharey=True)
    for a, w, s in zip(ax, ("same players", "two halves"), ("Same players, other starts", "Two halves of the players")):
        for n, c, mk in zip(F, COL, "os^D"): q = B[(B.fit == n) & (B.what == w)]; a.plot(range(len(q)), q["agree"], marker=mk, color=c, lw=2, ms=7, label=n); a.set_xticks(range(len(q)), q.starts)
        a.set_title(s, loc="left"); a.set_xlabel("best of how many starts"); a.grid(color=GRID, lw=.6); a.set_ylim(0, 1)
    ax[0].set_ylabel("agreement (1 = same, 0 = chance)", color=INK2); ax[1].legend(frameon=False, loc="upper left", fontsize=9); fig.savefig(od / "more_starts.png", dpi=90); plt.close(fig)
    R.data(); R.STARTS, R.FITS = M.STARTS, M.FITS; P.pictures(od, pickle.loads((od / "work" / "fits.pkl").read_bytes()), N, T, D); out = Path(__file__).with_name("state_more_words.md").read_text()
    for a, v in t.items(): out = out.replace("{{" + a + "}}", v)
    assert "{{" not in out; (od / "report.md").write_text(out)


if __name__ == "__main__":
    main()
