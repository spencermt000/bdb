"""Type lengths, step 1: the report and its pictures, from the saved tables (LOG.md, 2027-01-01).

    .venv/bin/python -m p1.state_dial_report [sample FOLDER]     -> out/reports/state/1_dial/report.md

The words are in state_dial_words.md, the tables are made here."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import state_dial as L, state_made as M, state_setup as S
from .check1_setup_report import md
from .speed_explore import GRID, INK2, SURF, plt
from .state_made_report import EIGHT, KIND, strip

NAME = {"D": "D. Plain frame", "C": "C. Features"}
OFF = {0.: "off"} | {d: f"{d:g}x" for d in L.DIALS[1:]}
COLOR, MARK = dict(zip(L.RULES, EIGHT)), dict(zip(L.RULES, "os"))


def lines(od, T, name, rows, title, top=None):
    """One row of panels per (label, kind, column, extra lines), one column per input and number of types. Two lines: values and motion rule."""
    fig, ax = plt.subplots(len(rows), 4, figsize=(14, 2.9 * len(rows)), sharey="row", layout="constrained", squeeze=False)
    for i, (label, kind, c, extra) in enumerate(rows):
        for j, (w, K) in enumerate((w, K) for w in L.INPUTS for K in L.SIZES):
            a = ax[i, j]
            for u in L.RULES: q = T[(T.kind == kind) & (T.input == w) & (T.types == K) & (T.rule == u)]; a.plot(range(len(q)), q[c], color=COLOR[u], marker=MARK[u], lw=2, ms=7, mec=SURF, label=u)
            for e, text in extra: y = T[(T.kind == kind)][e].iloc[0]; a.axhline(y, color=INK2, lw=1, ls=":"); a.text(-.15, y, text, ha="left", va="bottom", fontsize=8, color=INK2)
            a.set_xticks(range(5), list(OFF.values())); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
            if not i: a.set_title(f"{NAME[w]}, {K} types")
            if i == len(rows) - 1: a.set_xlabel("dial")
            if not j: a.set_ylabel(label)
        ax[i, 0].set_ylim(0, top)
    ax[0, 0].legend(frameon=False, loc="best"); fig.suptitle(title, fontsize=10); fig.savefig(od / f"{name}.png", dpi=90); plt.close(fig)


def plays(od, G, T, sample, kind, K=16, which="D"):
    """Four plays of one kind, the four fits at three settings of the dial."""
    D = L.data(kind, sample); n = np.array([len(D["see"][i]) for i in D["new"]]); pick = np.random.default_rng([M.SEED, 11, M.KINDS.index(kind)]).choice(D["new"][(n >= 35) & (n <= 80)], 4, replace=False); ROWS = [(u, d) for u in L.RULES for d in (0., 1., 100.)]; fig, ax = plt.subplots(2, 4, figsize=(17, 6.2), height_ratios=(1, 2.4), layout="constrained")
    for j, i in enumerate(pick):
        x, y = D["xy"][i]; v = len(D["see"][i]); a = ax[0, j]; a.plot((np.arange(v) + S.EDGE) / 10, np.hypot(np.gradient(x), np.gradient(y))[2:-2] * 10, color=INK2, lw=1.6); a.set_title(f"play {i + 1}"); a.set_ylabel("" if j else "speed, yd/s"); a.set_ylim(0, 12.5); a = ax[1, j]; names = []
        if kind != "none": strip(a, 0, D["truth"][i], lambda k: EIGHT[k]); names = ["truth"]
        for u, d in ROWS:
            b = T[(T.kind == kind) & (T.input == which) & (T.rule == u) & (T.dial == d) & (T.types == K)]["start read"].iloc[0]; Z = G[kind, which, u, d, K]["start", b, 0]["read"]; to = S.matched([Z[q].astype(int) for q in D["fit"]], [D["truth"][q] for q in D["fit"]], K)[1] if kind != "none" else np.arange(K); z = Z[i].astype(int); y0, at = -len(names), 0
            for k, m in S.stays([z])[["state", "length"]].itertuples(index=False): a.barh(y0, m / 10, left=(at + S.EDGE) / 10, height=.72, color=EIGHT[to[k] % 8], edgecolor=SURF, lw=1.2); m >= 3 and a.text((at + m / 2 + S.EDGE) / 10, y0, str(to[k] + 1), ha="center", va="center", fontsize=7, bbox=dict(boxstyle="round,pad=.12", fc=SURF, ec="none")); at += m
            names.append(f"{u}, dial {OFF[d]}")
        a.set_yticks(-np.arange(len(names)), names if not j else [""] * len(names)); a.tick_params(axis="y", length=0); a.set_xlabel("s"); [b.set_xlim(0, (v + 4) / 10) for b in ax[:, j]]
    fig.suptitle(f"{KIND[kind]}: plain frame, {K} types" + (", named after the true state they mostly are. A cut inside one number = two found types" if kind != "none" else ", numbers mean something only inside a row"), fontsize=10); fig.savefig(od / f"plays_{kind}.png", dpi=85); plt.close(fig)


def main():
    od, sample = L.where(); T = pd.read_csv(od / "scorecard.csv"); C = pd.read_csv(od / "checks.csv"); assert not C.wrong.any(); G = pickle.loads((od / "work" / "fits.pkl").read_bytes()); ix = T.set_index(L.CELL).sort_index(); f = lambda v, d=0, u="": "" if pd.isna(v) else f"{v:.{d}f}{u}"; t = {}
    def tab(rows, w, K, kinds=M.KINDS):
        """Rows = measures, columns = rule and dial, cells = one number per kind."""
        return md(pd.DataFrame([{f"{w}, {K} types": n, **{f"{'values' if u == 'values' else 'rule'}, {OFF[d]}": " / ".join(f(ix.at[(k, w, u, d, K), c], p, e) for k in (one or kinds)) for u in L.RULES for d in L.DIALS}} for n, c, p, e, one in rows]))
    two = M.KINDS[:2]; main_ = [("Found length, frames", "found", 1, "", two), ("Middle miss against the whole stay", "middle miss, whole", 1, "", two), ("against the settled part", "middle miss, settled", 1, "", two), ("Found stays that hold 2 or more true ones", "too long, %", 0, "%", two), ("time in them", "time in too long, %", 0, "%", two), ("Right near borders", "right near borders, %", 0, "%", two), ("only settled frames", "right near borders, settled, %", 0, "%", two), ("Right away from borders", "right away from borders, %", 0, "%", two), ("True borders found", "true borders found, %", 0, "%", two), ("by luck", "true borders found, luck", 0, "%", two), ("Found borders that are true", "found borders that are true, %", 0, "%", two), ("by luck", "found borders that are true, luck", 0, "%", two), ("Same as the truth", "same as the truth", 2, "", two),
        ("Two halves agree", "other half", 2, "", None), ("lowest of 5", "other half, lowest", 2, "", None), ("Other start", "other start", 2, "", None), ("Stays per play", "stays per play", 1, "", None), ("Middle length of a stay, frames", "length, middle", 0, "", None), ("Keeps its type at 0.5x noise", "keeps type at 0.5x, %", 0, "%", None), ("at 1x", "keeps type at 1x, %", 0, "%", None), ("Borders back at 0.5x noise", "borders back at 0.5x, %", 0, "%", None), ("by luck", "borders back at 0.5x, luck", 0, "%", None), ("Time in types that look like they have a length", "time in states with own length, %", 0, "%", None), ("Types used", "states used", 0, "", None), ("Types that hold 90% of the time", "hold 90% of time", 0, "", None), ("Fit on new plays, per frame", "new plays, per frame", 2, "", None)]
    for w in L.INPUTS:
        for K in L.SIZES: t[f"{w}{K}"] = tab(main_, w, K); t[f"keep{w}{K}"] = tab([(f"{c}{n}", p.format(c), 0, e, None) for c in L.RULE for n, p, e in (("", "kept, {}", ""), (", time in them", "time in kept, {}, %", "%"))], w, K)
    O = []
    for w in L.INPUTS:
        for K in L.SIZES:
            for u in L.RULES:
                for d in L.DIALS:
                    g = lambda k, c: ix.at[(k, w, u, d, K), c]; O.append({"input, types": f"{w}, {K}", "fit": f"{u}, dial {OFF[d]}", "found length": f"{g('lengths', 'found'):.1f}", "miss, whole / settled": f"{g('lengths', 'middle miss, whole'):.0f} / {g('lengths', 'middle miss, settled'):.0f}", "right near / away": f"{g('lengths', 'right near borders, %'):.0f} / {g('lengths', 'right away from borders, %'):.0f}%", "halves: lengths / coin / none": " / ".join(f"{g(k, 'other half'):.2f}" for k in M.KINDS), "gap, lengths - none": f"{g('lengths', 'other half') - g('none', 'other half'):+.2f}", "time in stays that hold 2 or more": f"{g('lengths', 'time in too long, %'):.0f}%", "stays per play, no states": f"{g('none', 'stays per play'):.1f}"})
    t["short"] = md(pd.DataFrame(O)); E = pd.read_csv(od / "each_length.csv"); E = E[(E.kind == "lengths") & (E.input == "D") & (E.types == 16)]; W = E.pivot_table(index="state", columns=["rule", "dial"], values="found"); b = E.groupby("state")[["whole", "settled"]].mean()
    t["each"] = md(pd.DataFrame([{"true state": k, "whole": f"{b.whole[k]:.1f}", "settled": f"{b.settled[k]:.1f}", **{f"{'values' if u == 'values' else 'rule'}, {OFF[d]}": f"{W.at[k, (u, d)]:.1f}" for u in L.RULES for d in L.DIALS}} for k in b.index])); t["checks"] = str(len(C)); pd.Series(t).to_json(od / "work" / "tables.json")
    T["gap"] = T.apply(lambda r: r["other half"] - ix.at[("none", *[r[c] for c in L.CELL[1:]]), "other half"], axis=1)
    lines(od, T, "lengths", [("found length, frames", "lengths", "found", [("whole", "whole stay"), ("settled", "settled part")]), ("time in stays that hold\n2 or more true ones, %", "lengths", "time in too long, %", []), ("stays per play,\nno states", "none", "stays per play", [])], "How long the stays get when the dial is turned")
    lines(od, T, "halves", [("two halves agree,\nstates with lengths", "lengths", "other half", []), ("two halves agree,\nno states", "none", "other half", []), ("the gap", "lengths", "gap", [])], "Do two halves give the same types? Good = high on top, low in the middle", top=1)
    if not sample: [plays(od, G, T, sample, k) for k in M.KINDS]
    w = Path(__file__).with_name("state_dial_words.md").read_text()
    for a, b in t.items(): w = w.replace("{{" + a + "}}", b)
    assert "{{" not in w; (od / "report.md").write_text(w)


if __name__ == "__main__":
    main()
