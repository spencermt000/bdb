"""Type lengths, step 1b: the report and its pictures, from the saved tables (LOG.md, 2027-01-02).

    .venv/bin/python -m p1.state_steady_report [sample FOLDER]     -> report.md next to the tables

The words are in state_steady_words.md, the tables are made here."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import state_dial as L, state_made as M, state_setup as S, state_steady as Y
from .check1_setup_report import md
from .speed_explore import GRID, INK2, SURF, plt
from .state_dial_report import COLOR, MARK, NAME, OFF
from .state_made_report import EIGHT, KIND

KIND = KIND | {"steady": "steady changes", "fresh none": "no states, fresh plays"}
FITS = [(u, d) for u in L.RULES for d in L.DIALS]
f = lambda v, d=0, u="": "" if pd.isna(v) else f"{v:.{d}f}{u}"


def short(ix, kind, none="none"):
    """The short table of step 1 for one kind, with the rows for changes."""
    O = []
    for w in L.INPUTS:
        for K in L.SIZES:
            for u, d in FITS:
                if (kind, w, u, d, K) not in ix.index: continue
                g = lambda c, k=kind: ix.at[(k, w, u, d, K), c] if (k, w, u, d, K) in ix.index else np.nan; c = "changes"; s = "settled parts"
                O.append({"input, types": f"{w}, {K}", "fit": f"{u}, dial {OFF[d]}", "changes: found (luck)": f"{f(g(f'{c}: found, %'))}% ({f(g(f'{c}: found, luck'))}%)", "changes: length / true": f"{f(g(f'{c}: found length'), 1)} / {f(g(f'{c}: true length'), 1)}", "rest: found (luck)": f"{f(g(f'{s}: found, %'))}% ({f(g(f'{s}: found, luck'))}%)", "rest: length / true": f"{f(g(f'{s}: found length'), 1)} / {f(g(f'{s}: true length'), 1)}", "same type: same kind / same way / opposite": " / ".join(f(g(f"{n}, same type, %")) for n in ("same kind", "other kind same way", "opposite way")) + "%", "borders found (luck)": f"{f(g('borders with changes: found, %'))}% ({f(g('borders with changes: found, luck'))}%)", "borders that are true (luck)": f"{f(g('borders with changes: true, %'))}% ({f(g('borders with changes: true, luck'))}%)", "halves (no states)": f"{f(g('other half'), 2)} ({f(g('other half', none), 2)})", "stays that swallow 2 or more, time": f"{f(g('time in too long, %'))}%", "stays per play": f(g("stays per play"), 1)})
    return md(pd.DataFrame(O))


def lines(od, T, name, rows, title, kinds):
    """Rows of panels (label, column, luck column), columns = kind and number of types, plain frame on top of features is left to the tables: one picture per input."""
    for w in L.INPUTS:
        C = [(k, K) for k in kinds for K in L.SIZES]; fig, ax = plt.subplots(len(rows), len(C), figsize=(3.6 * len(C), 2.7 * len(rows)), sharey="row", layout="constrained", squeeze=False)
        for i, (label, c, luck) in enumerate(rows):
            for j, (k, K) in enumerate(C):
                a = ax[i, j]
                for u in L.RULES:
                    q = T[(T.kind == k) & (T.input == w) & (T.types == K) & (T.rule == u)]
                    if len(q) < 5: continue
                    a.plot(range(5), q[c], color=COLOR[u], marker=MARK[u], lw=2, ms=7, mec=SURF, label=u)
                    if luck: a.plot(range(5), q[luck], color=COLOR[u], lw=1.2, ls=":", label=f"{u}, by luck" if "luck" in luck else f"{u}, true length")
                a.set_xticks(range(5), list(OFF.values())); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True)
                if not i: a.set_title(f"{KIND[k]}, {K} types", fontsize=9)
                if i == len(rows) - 1: a.set_xlabel("dial")
                if not j: a.set_ylabel(label)
            ax[i, 0].set_ylim(0, None); ax[i, 0].legend(frameon=False, loc="best", fontsize=7)
        fig.suptitle(f"{title}. {NAME[w]}", fontsize=10); fig.savefig(od / f"{name}_{w}.png", dpi=85); plt.close(fig)


def plays(od, G, T, sample, K=16, w="D"):
    """Four plays of steady changes, the four fits at three settings of the dial."""
    D = L.data("steady", sample); n = np.array([len(D["truth"][i]) for i in D["new"]]); pick = np.random.default_rng([M.SEED, 30]).choice(D["new"][(n >= 35) & (n <= 80)], 4, replace=False); ROWS = [(u, d) for u in L.RULES for d in (0., 1., 100.)]; fig, ax = plt.subplots(3, 4, figsize=(17, 8), height_ratios=(1, 1, 2.6), layout="constrained")
    for j, i in enumerate(pick):
        v = D["raw"][i]; t = (np.arange(len(v)) + S.EDGE) / 10; ax[0, j].plot(t, v[:, 0], color=INK2, lw=1.6); ax[0, j].set_ylim(0, 10.5); ax[0, j].set_title(f"play {i + 1}"); ax[1, j].plot(t, np.exp(v[:, 2]) - S.FLOOR, color=INK2, lw=1.6); ax[1, j].set_ylim(0, 200); a = ax[2, j]; R = [("truth", D["truth"][i], np.arange(8))]
        for u, d in ROWS: b = int(T[(T.kind == "steady") & (T.input == w) & (T.rule == u) & (T.dial == d) & (T.types == K)]["start read"].iloc[0]); Z = G["steady", w, u, d, K]["start", b, 0]["read"]; R.append((f"{u}, dial {OFF[d]}", Z[i].astype(int), S.matched([Z[q].astype(int) for q in D["fit"]], [D["truth"][q] for q in D["fit"]], K)[1]))
        for y, (_, z, to) in enumerate(R):
            at = 0
            for k, m in S.stays([z])[["state", "length"]].itertuples(index=False): a.barh(-y, m / 10, left=(at + S.EDGE) / 10, height=.72, color=EIGHT[to[k]], edgecolor=SURF, lw=1.2); m >= 3 and a.text((at + m / 2 + S.EDGE) / 10, -y, str(to[k] + 1), ha="center", va="center", fontsize=7, bbox=dict(boxstyle="round,pad=.12", fc=SURF, ec="none")); at += m
        a.set_yticks(-np.arange(len(R)), [r[0] for r in R] if not j else [""] * len(R)); a.tick_params(axis="y", length=0); a.set_xlabel("s"); [b.set_xlim(0, (len(v) + 4) / 10) for b in ax[:, j]]
    ax[0, 0].set_ylabel("speed, yd/s"); ax[1, 0].set_ylabel("turn, deg/s"); fig.suptitle("steady changes: plain frame, 16 types, named after the movement they mostly are. " + ", ".join(f"{i + 1} {n}" for i, n in enumerate(Y.NAME)), fontsize=9); fig.savefig(od / "plays_steady.png", dpi=85); plt.close(fig)


def span(m): return f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} h"


def main():
    od, sample = Y.where(); T = pd.read_csv(od / "scorecard.csv"); C = pd.read_csv(od / "checks.csv"); assert not C.wrong.any(); ix = T.set_index(L.CELL).sort_index(); t = {"checks": str(len(C)), "truestays": f(np.mean([len(S.stays([z])) for z in L.data("steady", sample)["truth"]]), 1)}; lines_ = [("changes found as\nstays of their own, %", "changes: found, %", "changes: found, luck"), ("found length of changes,\nframes", "changes: found length", "changes: true length"), ("stays per play", "stays per play", None)]
    for k in ("steady", "lengths", "coin"): t[k] = short(ix, k) if k in T.kind.values else ""
    O = []
    for w in L.INPUTS:
        for K in L.SIZES:
            for u, d in FITS:
                r = {"input, types": f"{w}, {K}", "fit": f"{u}, dial {OFF[d]}"}
                for k in ("steady", "lengths", "coin", "none", "fresh none"): r[KIND[k]] = f"{f(ix.at[(k, w, u, d, K), 'stays per play'], 1)} ({f(ix.at[(k, w, u, d, K), 'length, middle'])})" if (k, w, u, d, K) in ix.index else ""
                O.append(r)
    t["stays"] = md(pd.DataFrame(O)); E = pd.read_csv(od / "each_part.csv"); q = E[(E.kind == "steady") & (E.types == 16)]; O = []
    for w in L.INPUTS:
        for k in range(8):
            r = {"input": w, "movement": Y.NAME[k]}
            for u, d in [(u, d) for u in L.RULES for d in (0., 1., 10.)]: g = q[(q.input == w) & (q.what == k) & (q.rule == u) & (q.dial == d)].iloc[0]; r["true"] = f(g["true length"], 1); r[f"{'values' if u == 'values' else 'rule'}, {OFF[d]}"] = f"{f(g['found, %'])}%, {f(g['found length'], 1)}"
            O.append(r)
    t["each"] = md(pd.DataFrame(O)); H = pd.read_csv(od / "each_type.csv"); top = int(H.splits.max())
    for K in L.SIZES:
        O = []
        for w in L.INPUTS:
            for u, d in FITS:
                for name in ("loose", "strict"): O.append({"input": w, "fit": f"{u}, dial {OFF[d]}", "version": "found again" if name == "loose" else "strict", **{f"in {c}{'+' if c < top else ''} of {top}": " / ".join(f"{f(ix.at[(k, w, u, d, K), f'{name}, {c}+ splits'])} ({f(ix.at[(k, w, u, d, K), f'time, {name}, {c}+ splits, %'])}%)" if (k, w, u, d, K) in ix.index else "" for k in ("steady", "lengths", "none")) for c in range(1, top + 1)}})
        t[f"keep{K}"] = md(pd.DataFrame(O))
    if (od / "times.csv").exists():
        X = pd.read_csv(od / "times.csv"); O, P = [], []
        for size in ("made-up", "real"):
            q = X[X["size"] == size].groupby(["input", "rule", "dial"]).seconds.mean(); side = X[X["size"] == size]["side by side"].iloc[0]
            for (w, u, d), s in q.items(): O.append({"size": size, "input": w, "fit": f"{u}, dial {OFF[d]}", "one half-fit": f"{s:.0f} s", "one split": f"{2 * s:.0f} s", **{f"{n} splits": span(2 * s * n / side / 60) for n in (10, 20, 50, 100)}})
            for n, m in (("one fit", q.mean()), ("the four fits, one input", q.mean() * 4), ("the four fits, both inputs", q.mean() * 8)): P.append({"size": size, "for": n, **{f"{c} splits": span(2 * m * c / side / 60) for c in (10, 20, 50, 100)}})
        t["times"], t["sums"], t["frames"] = md(pd.DataFrame(O)), md(pd.DataFrame(P)), f"{X[X['size'] == 'real'].frames.mean():,.0f}"
    lines(od, T, "changes", lines_, "Changes, when the dial is turned", [k for k in ("steady", "lengths") if k in T.kind.values])
    if not sample: plays(od, pickle.loads((od / "work" / "fits.pkl").read_bytes()), T, sample)
    w = Path(__file__).with_name("state_steady_words.md").read_text(); pd.Series(t).to_json(od / "work" / "tables.json")
    for a, b in t.items(): w = w.replace("{{" + a + "}}", b)
    assert "{{" not in w; (od / "report.md").write_text(w)


if __name__ == "__main__":
    main()
