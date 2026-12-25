"""Can the path layer be dropped? The report, from the saved tables (LOG.md, 2026-12-24). The words are in p1/pathneeded_words.md.

    .venv/bin/python -m p1.pathneeded_report     -> out/reports/phase1_check/path_needed/report.md"""
from pathlib import Path

import pandas as pd

from .common import load_config, out_dir
from .pathneeded import CORE, DIFFS, ROWS

LONG = {"1": "1: speed + angle + layer 4", "2": "2: 1 + path", "2 half": "2, path at half weight", "3": "3: 1 + look-back", "4": "4: speed + layer 4", "5": "5: 4 + look-back", "4 + path": "speed + layer 4 + path", "look-back": "look-back alone", "direction": "direction alone", "layer 4": "layer 4 alone", "3, 1 s": "3, look-back 1 s", "3, 1.5 s": "3, look-back 1.5 s", "3, groups": "3, look-back in 16 groups", "5, 1 s": "5, look-back 1 s", "5, 1.5 s": "5, look-back 1.5 s", "5, groups": "5, look-back in 16 groups"}
MAIN, SHOWN = ("routes", "drills", "position"), ("1", "2", "2 half", "3", "4", "5", "4 + path", "look-back", "direction", "layer 4")
WO, WI = "without direction", "with direction"
LINE = (("2", "1"), ("2 half", "1"), ("3", "2"), ("3", "2 half"), ("3", "1"))
ASK = {("2", "1"): "2 - 1", ("2 half", "1"): "2 (half) - 1", ("3", "1"): "3 - 1", ("3", "2"): "3 - 2", ("3", "2 half"): "3 - 2 (half)", ("5", "4"): "5 - 4", ("5", "2"): "5 - 2", ("4 + path", "4"): "speed + layer 4 + path, minus 4", ("5", "4 + path"): "5 minus speed + layer 4 + path", ("1", "4"): "1 - 4"}


def md(d): return pd.DataFrame(d).to_markdown(index=False, disable_numparse=True)
def v(q, sign=False, rg=True): return "" if not len(q) else (lambda z: (f"{z['diff']:+.1f}" if sign else f"{z['value']:.1f}") + ((f" ({z.low:+.1f} to {z.high:+.1f})" if sign else f" ({z.low:.1f} to {z.high:.1f})") if rg else ""))(q.iloc[0])


def tables(od):
    R, D, S, L, N, F, B, C = (pd.read_csv(od / f"{k}.csv") if (od / f"{k}.csv").exists() else None for k in ("results", "differences", "sizes", "line", "noise_moves", "lookback_facts", "same_as_before", "checks")); O = {}; R["label"] = R.label.astype(str)
    a = lambda **k: R[(R[list(k)] == pd.Series(k)).all(axis=1)]; idx = R.set_index(["check", "test", "label", "what", "how", "row", "direction"]).sort_index(); jd = D.set_index(["check", "test", "label", "what", "how", "a", "b", "direction"]).sort_index()
    get = lambda c, t, r, d, w="closer", h="strict", l="all": idx.loc[[k]] if (k := (c, t, l, w, h, r, d)) in idx.index else idx.iloc[:0]; dif = lambda c, t, x, d, w="closer", h="strict", l="all": jd.loc[[k]] if (k := (c, t, l, w, h, *x, d)) in jd.index else jd.iloc[:0]; use = (("routes", WO), ("routes", WI), ("drills", WO), ("drills", WI), ("position", WO))
    O["LINE"] = md([{"Question": q.question, "The numbers say": "yes" if q.passes else "no", "What decided it": q.why} for q in L.itertuples()]); O["LINED"] = md([{"Difference": ASK[x], **{f"{t}, {d}": v(dif("start 0", t, x, d), True) for t, d in use}} for x in LINE])
    O["MAIN"] = md([{"Compared by": LONG[r], **{f"{t}, {d}": v(get("start 0", t, r, d)) for t in MAIN for d in (WO, WI)}} for r in SHOWN]); O["TEN"] = md([{"Compared by": LONG[r] if r != "chance" else "chance", **{f"{t}, {d}": v(get("start 0", t, r, d, "ten"), rg=False) for t in MAIN for d in (WO, WI)}} for r in (*SHOWN, "chance")])
    O["DIFF"] = md([{"Difference": ASK[x], **{f"{t}, {d}": v(dif("start 0", t, x, d), True) for t in MAIN for d in (WO, WI)}} for x in ASK]); O["DIFFTEN"] = md([{"Difference": ASK[x], **{f"{t}, {d}": v(dif("start 0", t, x, d, "ten"), True) for t in MAIN for d in (WO, WI)}} for x in ASK]); O["DIFFSLIP"] = md([{"Difference": ASK[x], **{f"{t}, {d}": v(dif("start 0", t, x, d, h="slip"), True) for t in MAIN for d in (WO, WI)}} for x in ASK])
    O["STARTS"] = md([{"Difference": ASK[x], "Test": f"{t}, {d}", **{f"start {s}": v(dif(f"start {s}", t, x, d), True) for s in range(4)}} for x in LINE for t, d in use]); O["PICKS"] = md([{"Difference": ASK[x], **{n: v(dif("start 0", t, x, WO), True) for n, t in (("pick 1 (main)", "position"), ("pick 2", "position, pick 2"), ("pick 3", "position, pick 3"))}} for x in LINE])
    O["SPANS"] = md([{"Look-back": n, **{f"{t}, {d}": f"{v(dif('start 0', t, (r, '1'), d), True)}" for t, d in use}} for n, r in (("1 s", "3, 1 s"), ("1.5 s", "3, 1.5 s"), ("2 s (main)", "3"), ("2 s in 16 groups", "3, groups"))]); O["SPANS2"] = md([{"Look-back": n, **{f"{t}, {d}": f"{v(dif('start 0', t, (r, '2'), d), True)}" for t, d in use}} for n, r in (("1 s", "3, 1 s"), ("1.5 s", "3, 1.5 s"), ("2 s (main)", "3"), ("2 s in 16 groups", "3, groups"))])
    O["FULL"] = md([{"Difference": ASK[x], **{f"{t}, {d}": v(dif("windows with a full 2 s", t, x, d), True) for t, d in use}} for x in LINE])
    for k, t in (("BYROUTE", "routes"), ("BYPOS", "position")): O[k] = md([{t[:-1].capitalize() if t == "routes" else "Position": l, "Plays": f"{int(get('start 0', t, '1', WO, l=l).plays.iloc[0]):,}", **{f"{n}, {d}": v(dif("start 0", t, x, d, l=l), True) if n else "" for d in ((WO, WI) if t == "routes" else (WO,)) for n, x in (("2 - 1", ("2", "1")), ("3 - 1", ("3", "1")), ("3 - 2", ("3", "2")))}} for l in sorted(a(check="start 0", test=t, what="closer", how="strict", row="1", direction=WO).label.unique()) if l != "all"])
    dp = [(p, l) for p in ("WR", "TE", "OL", "DL", "EDGE", "DB") for l in ["all", *sorted(x for x in a(check="start 0", test=p, what="closer", how="strict", row="1", direction=WO).label.unique() if x != "all")]]; O["BYDRILL"] = md([{"Position": p, "Drill": l, "Row 1": v(get("start 0", p, "1", WO, l=l), rg=False), "2 - 1": v(dif("start 0", p, ("2", "1"), WO, l=l), True), "3 - 1": v(dif("start 0", p, ("3", "1"), WO, l=l), True), "3 - 2": v(dif("start 0", p, ("3", "2"), WO, l=l), True)} for p, l in dp])
    ns = ("start 0", "noise 0.5x", "noise 1x"); O["NOISE"] = md([{"Difference": ASK[x], "Test": f"{t}, {d}", **{("clean" if c == "start 0" else c): v(dif(c, t, x, d), True) for c in ns}} for x in LINE for t, d in use]); O["NOISEROWS"] = md([{"Compared by": LONG[r], **{f"{t}, {'clean' if c == 'start 0' else c}": v(get(c, t, r, WO), rg=False) for t in MAIN for c in ns}} for r in SHOWN]); O["YEARS"] = md([{"Difference": ASK[x], "Direction": d, **{f"{y}, {c}": v(dif(f"{c}, {y}", "drills", x, d), True) for y in ("2023-24", "2025") for c in ("clean", "noise 0.5x", "noise 1x")}} for x in LINE for d in (WO, WI)])
    O["MOVES"] = md([{"Noise": z["noise"], "Data": z["data"], "Windows": z["windows"], "Number": f"{z['number']:,}", "Distance number moves, 90% under": f"{z['ratio moves, 90% under']:.3f}", "Net turn moves, middle": f"{z['turn moves, degrees, middle']:.1f}°", "90% under": f"{z['turn moves, degrees, 90% under']:.1f}°", "Look-back appears or goes": f"{z['look-back appears or goes, %']:.1f}%"} for _, z in N.iterrows()]); O["MOVESB"] = md([{"Noise": z["noise"], "Data": z["data"], **{n: f"{z[f'{k}: moves, % of a random gap']:.0f}%" for n, k in (("Look-back", "look-back"), ("Path", "path"), ("Angle", "angle"), ("Speed", "speed"), ("Layer 4", "type"))}} for _, z in N[N.windows == "all"].iterrows()])
    O["SIZES"] = md([{"Test": z.test, "Plays": f"{z.plays:,}", "Players": z.players, "Labels": z.labels} for z in S[S.check == "start 0"].drop_duplicates("test").itertuples()]); O["FACTS"] = md([{"Look-back": z["look-back"], **{n: f"{z[n]:.1f}" for n in ("early, games, %", "early, combine, %", "none, games, %", "none, combine, %")}} for _, z in F.iterrows()])
    O["CHECKS"] = "" if C is None else md([{"Check": z.check, "Wrong": f"{z.wrong:,} of {z.of:,}", "Note": "" if pd.isna(z.note) else z.note} for z in C.itertuples()]); return O


def main():
    od = out_dir(load_config(), "reports", "phase1_check", "path_needed"); s = (Path(__file__).parent / "pathneeded_words.md").read_text()
    for k, x in tables(od).items(): assert s.count(f"<<{k}>>") == 1, k; s = s.replace(f"<<{k}>>", x)
    assert "<<" not in s; (od / "report.md").write_text(s); print(f"{od / 'report.md'}: {len(s.splitlines())} lines")


if __name__ == "__main__":
    main()
