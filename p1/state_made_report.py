"""State models, E0: the report and its pictures, from the saved tables (LOG.md, 2027-01-01).

    .venv/bin/python -m p1.state_made_report     -> out/reports/state/0_made_up/report.md

The words are in state_made_words.md, the tables are made here."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import state_made as M, state_setup as S
from .check1_setup_report import md
from .speed_explore import GRID, INK, INK2, SURF, plt

EIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
KIND = {"lengths": "states with lengths", "coin": "states, coin lengths", "none": "no states"}


def strip(a, y, z, color):
    """One row of stays. The number in a stay is its state, so that color is never alone."""
    at = 0
    for k, n in S.stays([z])[["state", "length"]].itertuples(index=False):
        a.barh(y, n / 10, left=(at + S.EDGE) / 10, height=.72, color=color(k), edgecolor=SURF, lw=1.2)
        if n >= 3: a.text((at + n / 2 + S.EDGE) / 10, y, str(k + 1), ha="center", va="center", fontsize=7, color=INK, bbox=dict(boxstyle="round,pad=.12", fc=SURF, ec="none"))
        at += n


def plays(od, G, best, kind, pick):
    D = M.data(od, kind); ROWS = [(w, l) for w in ("D", "C", "AB") for l in (False, True)]; fig, ax = plt.subplots(3, 4, figsize=(17, 9), height_ratios=(2, 1, 2.2), layout="constrained")
    for j, i in enumerate(pick):
        x, y = D["xy"][i]; v = D["levels"]["as made"]["D"][i][:, 0]; t = (np.arange(len(v)) + S.EDGE) / 10; a = ax[0, j]; a.plot(x - x[0], y - y[0], color=INK2, lw=1.6); a.plot(0, 0, "o", color=INK, ms=6); a.set_aspect("equal", "datalim"); a.set_title(f"play {i + 1}"); a.set_xlabel("yd"); a = ax[1, j]; a.plot(t, np.hypot(np.gradient(x), np.gradient(y))[2:-2] * 10, color=INK2, lw=1.6); a.set_ylabel("" if j else "speed, yd/s"); a.set_ylim(0, 12.5); a = ax[2, j]; names = []
        if kind != "none": strip(a, 0, D["truth"][i], lambda k: EIGHT[k]); names = ["truth"]
        for w, l in ROWS:
            key = (kind, w, l, 8); Z = G[key]["start", best[key], 0]["read"]; to = S.matched([Z[q] for q in D["fit"]], [D["truth"][q] for q in D["fit"]], 8)[0] if kind != "none" else np.arange(8); strip(a, -len(names), to[Z[i]], lambda k: EIGHT[k]); names.append(f"{w}, {'durations' if l else 'plain'}")
        a.set_yticks(-np.arange(len(names)), names if not j else [""] * len(names)); a.tick_params(axis="y", length=0); a.set_xlabel("s"); [b.set_xlim(0, (len(v) + 4) / 10) for b in ax[1:, j]]
    fig.suptitle(f"{KIND[kind]}: 8 states" + (", found states are renamed to the true state they fit best" if kind != "none" else ", numbers mean something only inside a row"), fontsize=10); fig.savefig(od / f"plays_{kind}.png", dpi=85); plt.close(fig)


def spreads(od, E):
    """Every found state: the spread of its stays next to a coin."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, layout="constrained")
    for a, (w, n) in zip(ax, (("D", "D. Plain frame"), ("C", "C. Features"), ("AB", "AB. Labels and closeness"))):
        for x, k in enumerate(M.KINDS):
            for d, (l, c, m) in enumerate((("plain", EIGHT[0], "o"), ("durations", EIGHT[1], "s"))): q = E[(E.input == w) & (E.kind == k) & (E.model == l) & (E.states == 8) & E.spread.notna()]; a.scatter(x + (d - .5) * .32 + np.linspace(-.09, .09, len(q)), q.spread, s=42, color=c, marker=m, edgecolor=SURF, lw=1, label=l if not x else None, zorder=3)
        a.axhline(1, color=INK2, lw=1); a.text(2.48, 1.01, "a coin", ha="right", va="bottom", fontsize=8, color=INK2); a.set_xticks(range(3), [KIND[k].replace(", ", ",\n") for k in M.KINDS]); a.set_title(n); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True); a.set_xlim(-.5, 2.5)
    ax[0].set_ylabel("spread of its stays / spread from a coin"); ax[0].set_ylim(0, None); ax[0].legend(frameon=False, loc="upper left"); fig.savefig(od / "own_length.png", dpi=95); plt.close(fig)


def sizes(od, T):
    """Plain model: does the fit on new plays flatten at 8?"""
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for a, w in zip(ax, ("D", "C", "AB")):
        for k, c, m in zip(M.KINDS, EIGHT, "os^"): q = T[(T.input == w) & (T.kind == k) & (T.model == "plain")]; a.plot(range(len(q)), q["new plays, per frame"] - q["new plays, per frame"].iloc[0], color=c, lw=2, marker=m, ms=7, mec=SURF, label=KIND[k])
        a.set_xticks(range(5), M.SIZES[False]); a.set_xlabel("number of states"); a.set_title(f"{w}. {S.INPUTS[w]}"); a.grid(axis="y", color=GRID, lw=.7); a.axvline(1, color=INK2, lw=.8, ls=":")
    ax[0].set_ylabel("fit on new plays, per frame,\nabove 4 states"); ax[0].legend(frameon=False); fig.savefig(od / "how_many.png", dpi=95); plt.close(fig)


def near_borders(od, G, best):
    """Frames in the right state on new plays, by how far the nearest true border is. Found states go by the true state they mostly are."""
    O = []
    for K in M.CORE:
        for w in ("D", "C", "AB"):
            for l in (False, True):
                row = {"states": K, "input, model": f"{w}, {'durations' if l else 'plain'}"}
                for kind in M.KINDS[:2]:
                    D = M.data(od, kind); Z = G[kind, w, l, K]["start", best[kind, w, l, K], 0]["read"]; to = S.matched([Z[i] for i in D["fit"]], [D["truth"][i] for i in D["fit"]], K)[1]; far, ok = [], []
                    for i in D["new"]: z = D["truth"][i]; b = np.flatnonzero(np.diff(z)) + .5; far.append(np.abs(np.arange(len(z))[:, None] - b).min(1) if len(b) else np.full(len(z), 99.)); ok.append(to[Z[i]] == z)
                    far, ok = np.concatenate(far), np.concatenate(ok); row |= {f"{KIND[kind]}: within 0.3 s of a true border": f"{100 * ok[far < 3].mean():.0f}%", f"{KIND[kind]}: farther": f"{100 * ok[far >= 3].mean():.0f}%"}
                O.append(row)
    return md(pd.DataFrame(O))


def whole_and_settled(od, G, best):
    """Added 2027-01-01 (type lengths): lengths next to the whole true stay and next to its settled part, where the speed doesn't change anymore."""
    from .state_dial import lengths_found, near
    A, B = [], []
    for K in M.CORE:
        for w in ("D", "C", "AB"):
            for l in (False, True):
                a = {"states": K, "input, model": f"{w}, {'durations' if l else 'plain'}"}; b = dict(a)
                for kind in M.KINDS[:2]:
                    D = M.data(od, kind); T = D["truth"]; ok = [M.settled(kind, i, len(z) + 2 * S.EDGE)[0] for i, z in enumerate(T)]; Z = G[kind, w, l, K]["start", best[kind, w, l, K], 0]["read"]; f = lengths_found(Z, T, ok); a |= {f"{KIND[kind]}: whole / settled": f"{f.whole.mean():.1f} / {f.settled.mean():.1f}", f"{KIND[kind]}: found": f"{f.found.mean():.1f}"}
                    if kind == "lengths": g = f[f.state == 0]; a |= {"state 1: whole / settled": f"{g.whole.mean():.1f} / {g.settled.mean():.1f}", "state 1: found": f"{g.found.mean():.1f}"}
                    to = S.matched([Z[i] for i in D["fit"]], [T[i] for i in D["fit"]], K)[1]; g = np.concatenate([to[Z[i]] == T[i] for i in D["new"]]); c, q = near([T[i] for i in D["new"]]), np.concatenate([ok[i] for i in D["new"]]); b |= {f"{KIND[kind]}: near a border, settled": f"{100 * g[c & q].mean():.0f}%", f"{KIND[kind]}: near a border, still changing": f"{100 * g[c & ~q].mean():.0f}%"}
                A.append(a); B.append(b)
    return md(pd.DataFrame(A)), md(pd.DataFrame(B))


def main():
    od, _ = M.where(); T, E, N, P, R, C, H = (pd.read_csv(od / f"{f}.csv") for f in ("scorecard", "each_state", "new_plays_difference", "phase_1_types", "truth", "checks", "spread_check")); assert not C.wrong.any(); G = pickle.loads((od / "work" / "fits.pkl").read_bytes()); best = {(r["kind"], r["input"], r["model"] == "durations", r["states"]): r["start read"] for r in T.to_dict("records")}
    ix = T.set_index(["kind", "input", "model", "states"]); f = lambda v, d=0, u="": "" if pd.isna(v) else f"{v:.{d}f}{u}"
    def tab(rows, K, kinds=M.KINDS):
        """Rows = measures, columns = input and model, cells = one number per kind."""
        O = []
        for name, c, d, u in rows: O.append({f"{K} states": name, **{f"{w}, {m}": " / ".join(f(ix.at[(k, w, m, K), c], d, u) for k in kinds) for w in ("D", "C", "AB") for m in ("plain", "durations")}})
        return md(pd.DataFrame(O))
    truth = [("Frames in the right state, closest true one", "frames right, closest true state, %", 0, "%"), ("Same as the truth (1 = the same, 0 = chance)", "same as the truth", 2, ""), ("True borders found within 0.2 s", "true borders found, %", 0, "%"), ("by luck", "true borders found, luck", 0, "%"), ("Found borders that are true", "found borders that are true, %", 0, "%"), ("by luck", "found borders that are true, luck", 0, "%"), ("Stays per play", "stays per play", 1, "")]
    own = [("Spread of the stays against a coin (1 = a coin)", "spread against a coin", 2, ""), ("Time in states that look like they have a length", "time in states with own length, %", 0, "%"), ("Every 4th frame: spread against a coin", "every 4th frame: spread against a coin", 2, ""), ("Every 4th frame: time in states with a length", "every 4th frame: time in states with own length, %", 0, "%")]
    steady = [("Stays: middle length, frames", "length, middle", 0, ""), ("10%", "length, 10%", 0, ""), ("90%", "length, 90%", 0, ""), *[(f"Time in stays of {g}", f"time in {g}, %", 0, "%") for g in S.GROUPS], ("States used", "states used", 0, ""), ("States that hold 90% of the time", "hold 90% of time", 0, ""), ("Tiny states", "tiny", 0, ""), ("Other half (1 = the same)", "other half", 2, ""), ("lowest of 5", "other half, lowest", 2, ""), ("Other start", "other start", 2, ""), ("lowest of 4", "other start, lowest", 2, ""), ("Keeps its state at 0.5x noise", "keeps state at 0.5x, %", 0, "%"), ("at 1x", "keeps state at 1x, %", 0, "%"), ("Borders back at 0.5x noise", "borders back at 0.5x, %", 0, "%"), ("by luck", "borders back at 0.5x, luck", 0, "%"), ("Borders back at 1x", "borders back at 1x, %", 0, "%"), ("by luck", "borders back at 1x, luck", 0, "%"), ("Rebuild: speed change", "rebuild speed change, %", 0, "%"), ("Rebuild: turn", "rebuild turn, %", 0, "%"), ("Knowing a stay narrows down the next", "follows, %", 0, "%"), ("in random order", "follows, random order", 0, "%"), ("Every 4th frame: same states", "every 4th frame: same states", 2, "")]
    d = N.assign(v=[f"{a:+.3f} ({b:+.3f} to {c:+.3f})" for a, b, c in zip(N["per frame"], N.low, N.high)]).pivot(index=["input", "states"], columns="kind", values="v")[list(M.KINDS)].rename(columns=KIND).reset_index(); q = E[(E.states == 8) & (E.kind == "lengths") & (E.model == "durations") & (E.input.isin(["D", "C", "AB"]))]; L = []
    for r in R[R.kind == "lengths"].to_dict("records"): L.append({"true state": r["state"] + 1, "speed, yd/s": r["speed"], "turn, deg/s": f(r["turn"]), "true length (spread)": f"{f(r['average'], 1)} ({f(r['sd'], 1)})", **{f"found, {w}": "; ".join(f"{f(a, 1)} ({f(b, 1)})" for a, b in q[(q.input == w) & (q["true state"] == r["state"] + 1)][["average", "sd"]].to_numpy()) for w in ("D", "C", "AB")}, **{f"in the model, {w}": "; ".join(f"{f(a, 1)} ({f(b, 1)})" for a, b in q[(q.input == w) & (q["true state"] == r["state"] + 1)][["average in the model", "spread in the model"]].to_numpy()) for w in ("D", "C", "AB")}})
    X = H.round(2); X["what"] = X.what.map(KIND | {"real": "real WR and DB"}); ph = P.assign(kind=P.kind.map(KIND)).round(0); t = {"truth8": tab(truth, 8, M.KINDS[:2]), "truth16": tab(truth, 16, M.KINDS[:2]), "own8": tab(own, 8), "own16": tab(own, 16), "steady8": tab(steady, 8), "steady16": tab(steady, 16), "new": md(d), "lengths": md(pd.DataFrame(L)), "spread": md(X), "phase1": md(ph), "checks": str(len(C)), "near": near_borders(od, G, best)}; Z = pd.read_csv(od / "from_the_truth.csv"); a, b = "from the truth: ", "per frame"; t["fromtruth"] = md(pd.DataFrame({"plays": Z.kind.map(KIND), "input, model": Z.input + ", " + Z.model, "fit on fitted plays: usual starts": Z[f"fitted plays, {b}"].round(2), "from the truth": Z[f"{a}fitted plays, {b}"].round(2), "same as the truth: usual starts": Z["same as the truth"].round(2), "ends up, from the truth": Z[f"{a}same as the truth"].round(2)}))
    t["sizes"] = md(pd.DataFrame([{"input": w, "plays": KIND[k], **{f"{n} states": f(ix.at[(k, w, "plain", n), "new plays, per frame"], 2) for n in M.SIZES[False]}} for w in ("D", "C", "AB") for k in M.KINDS]))
    t["settled"], t["nearsettled"] = whole_and_settled(od, G, best)
    pd.Series(t).to_json(od / "work" / "tables.json")
    for j, k in enumerate(M.KINDS): n = np.array([len(z) for z in M.data(od, k)["see"]]); new = M.data(od, k)["new"]; ok = new[(n[new] >= 35) & (n[new] <= 80)]; plays(od, G, best, k, np.random.default_rng([M.SEED, 10, j]).choice(ok, 4, replace=False))
    spreads(od, E); sizes(od, T); w = Path(__file__).with_name("state_made_words.md").read_text()
    for a, b in t.items(): w = w.replace("{{" + a + "}}", b)
    assert "{{" not in w; (od / "report.md").write_text(w)


if __name__ == "__main__":
    main()
