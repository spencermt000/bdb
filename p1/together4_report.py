"""All four layers together: report.md from the saved tables and p1/together4_words.md.

    .venv/bin/python -m p1.together4_report"""
from . import speedtypes_run as R0  # noqa: F401

import re
from pathlib import Path

import pandas as pd

from .fixed4dir_report import md
from .together4_run import LAYERS, SIDES, where

CHOICES = """- A moment is one layer 4 piece, read at its middle frame.
- Overlap is given as uncertainty gone, next to how often the most likely type is right.
- "How far into each piece" was added, because long pieces hold different moments.
- A cut belongs to the closest layer 4 border: from 2 frames before it to 1 frame after.
- Before and after a turn = the 3 pieces next to it. The beats look 2 pieces before and after, and the turn's own pieces count too.
- The lines for slowing, speeding up and turning come from earlier rounds (0.4 yd/s and 22°).
- Two comparisons were added after seeing the first numbers: real minus moved cuts, and random order with the turn kept.
- "Very different" = the top tenth of gaps between random pairs. For the other three layers, their gaps are averaged together."""


def main():
    od, _ = where(); r = lambda f: pd.read_csv(od / f"tables/{f}.csv"); w = {"choices": CHOICES}; f1, f0 = (lambda v: f"{v:.1f}"), (lambda v: f"{v:.0f}"); rg = lambda v, a, b, c, s="": f"{v[a]:{s}.1f} ({v[b]:{s}.1f} to {v[c]:{s}.1f})"
    o = r("1_overlap").fillna({"shuffled": ""}); g = lambda *k: o[(o.data == k[0]) & (o.moments == k[1]) & (o.guessed == k[2]) & (o["from"] == k[3]) & (o.shuffled == k[4])]; N = [f"{l} types" for l in LAYERS] + ["all three", "all three and how far into each piece"]; T = []
    for s in SIDES:
        for n in N: a = g(s, "main", "layer 4", n, "").iloc[0]; b, c = (g(s, *k) for k in (("main", "layer 4", n, "play"), ("rest", "layer 4", n, ""))); T.append({"": s, "known": n, "uncertainty gone, %": rg(a, "uncertainty gone, %", "low", "high"), "shuffled inside the play": f1(b.iloc[0, 6]) if len(b) else "not run", "guessed right, %": f1(a["guessed right, %"]), "always the most common, %": f1(a["always the most common, %"]), "cut-off pieces: uncertainty gone, %": f1(c.iloc[0, 6]) if len(c) else "not run"})
    w["known"] = md(pd.DataFrame(T)); w["back"] = md(pd.DataFrame([{"": s, "guessed from layer 4": f"{l} type", "uncertainty gone, %": rg(g(s, "main", l, "layer 4 types", "").iloc[0], "uncertainty gone, %", "low", "high"), "shuffled inside the play": f1(g(s, "main", l, "layer 4 types", "play").iloc[0, 6])} for s in SIDES for l in LAYERS]))
    t = r("2_features_left").fillna({"shuffled": ""}); t = t[t.shuffled == ""]; F_ = list(dict.fromkeys(t.feature)); w["left"] = md(pd.DataFrame([{"": s, "known": n, **{f: f0(t[(t.data == s) & (t.known == n) & (t.feature == f)]["left, %"].iloc[0]) for f in F_}} for s in SIDES for n in (*N[:4], "layer 4's own types")]))
    c, d = r("3_cuts"), r("3_cuts_real_minus_moved"); c = c[(c.cuts == "real") & (c["borders later"] == 0)].set_index(["data", "layer"]); w["cuts"] = md(pd.DataFrame([{"": v.data, "cuts of": v.layer, "changes at a cut, %": f1(c.loc[(v.data, v.layer), "changes at a cut, %"]), "elsewhere, %": f1(c.loc[(v.data, v.layer), "elsewhere, %"]), "difference": f"{c.loc[(v.data, v.layer), 'difference']:+.1f}", "beyond moved cuts, points": rg(v, "real minus moved, points", "low", "high", "+")} for _, v in d.iterrows()]))
    x = r("4_fast_turns"); w["turns"] = " and ".join(f"{x[(x.data == s) & (x.when == 'during')].turns.iloc[0]:,} ({s})" for s in SIDES); w["types"] = md(pd.DataFrame([{"": s, **{p: ", ".join(f"{int(v.type)} ({v.difference:+.0f})" for v in x[(x.data == s) & (x.when == p) & (x.low > 0) & (x.difference >= 3)].sort_values("difference", ascending=False).itertuples()) for p in ("before", "during", "after")}} for s in SIDES]))
    b = r("4_beats"); q = b[b.what.str.startswith("fast turns")]; w["beats"] = md(pd.DataFrame([{"": v["data"], "fast turns with": v["what"][16:].replace(", %", ""), "%": rg(v, "value", "low", "high"), "random order": f0(v["random order"]), "random order, turn kept": f0(v["turn kept, the rest in random order"]), "beyond that, points": rg(v, "minus that, difference", "minus that, low", "minus that, high", "+")} for _, v in q.iterrows()])); h = lambda a: " and ".join(f"{b[(b.data == s) & b.what.str.startswith(a)].value.iloc[0]:.0f}% of the time ({s})" for s in SIDES); w["there"], w["any"] = h("beats in the strings"), h("any turning")
    k = r("5_combinations"); w["combos"] = md(pd.DataFrame({"": k["data"], "types": k.types, "different combinations": k["different combinations"].map("{:,}".format), "hold half of the frames": k["hold half of the frames"].map("{:,}".format), "hold 90%": k["hold 90%"].map("{:,}".format), "largest, % of frames": k["largest, % of frames"].map(f1)}))
    txt = Path(__file__).with_name("together4_words.md").read_text(); e = set(re.findall(r"\{(\w+)\}", txt)); assert e == set(w), e ^ set(w)
    for a, v in w.items(): txt = txt.replace("{" + a + "}", v)
    assert " nan " not in txt, "a blank number"; (od / "report.md").write_text(txt); print(len(txt))


if __name__ == "__main__":
    main()
