"""Combine to games: report.md from the saved tables and p1/fixed4match_words.md.

    .venv/bin/python -m p1.fixed4match_report"""
from . import speedtypes_run as R0  # noqa: F401

import re
from pathlib import Path

import pandas as pd

from .common import load_config, out_dir
from .fixed4dir_report import md


def main():
    od = out_dir(load_config(), "reports", "layers", "fixed4_combine_to_games"); r = lambda n: pd.read_csv(od / f"tables/{n}.csv"); f = lambda v, a="score, %", b="low", c="high", s="": f"{v[a]:{s}.1f} ({v[b]:{s}.1f} to {v[c]:{s}.1f})"; w = {}; T = lambda rows: md(pd.DataFrame(rows))
    w["scores"] = T([{"row": v["row"], "closer to himself, %": f(v), "right pairing beats swapped, %": f(v, "right pairing beats swapped, %", "swapped low", "swapped high"), "closest at his position, % (luck 2.7)": f(v, "closest at his position, %", "closest low", "closest high")} for _, v in r("scores").iterrows()])
    w["shuffled"] = T([{"row": v["row"], "real, %": f"{v['score, %']:.1f}", "average of 300 shuffles": f"{v['average of 300 shuffles']:.1f}", "95% of the shuffles": f"{v['95% of shuffles, low']:.1f} to {v['high']:.1f}", "shuffles at least as high, %": f"{v['shuffles at least as high, %']:.0f}"} for _, v in r("shuffled").iterrows()]); w["differences"] = T([{"first": v["first"], "minus": v["minus"], "difference": f(v, "difference", s="+")} for _, v in r("differences").iterrows()])
    two = lambda t, a, b, val=f: T([{b: k, **{str(c): val(z[z[a] == c].iloc[0]) if len(z[z[a] == c]) else "" for c in dict.fromkeys(t[a])}} for k in dict.fromkeys(t[b]) for z in [t[t[b] == k]]])
    i = r("inside"); s = r("scores").assign(inside="combine to games"); w["inside"] = two(pd.concat([i.assign(inside="inside " + i.inside), s[s.row.isin(i.row)]]), "inside", "row"); w["few"] = two(r("inside_few"), "inside, at least 3 pieces of a type", "row"); p = r("by_position"); n = p.groupby("position").players.first(); p["position"] = [f"{q} ({n[q]})" for q in p.position]; w["position"] = two(p, "position", "row"); w["listed"] = two(r("listed_position").query("position == 'DL'"), "compared", "row"); w["checks"] = two(r("checks"), "row", "check")
    txt = Path(__file__).with_name("fixed4match_words.md").read_text(); e = set(re.findall(r"\{(\w+)\}", txt)); assert e == set(w), e ^ set(w)
    for a, v in w.items(): txt = txt.replace("{" + a + "}", v)
    assert "nan" not in txt, "a blank number"; (od / "report.md").write_text(txt); print(len(txt))


if __name__ == "__main__":
    main()
