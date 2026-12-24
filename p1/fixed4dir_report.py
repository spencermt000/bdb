"""Layer 4 with direction: report.md from the saved tables and p1/fixed4dir_words.md (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.fixed4dir_report"""
from . import speedtypes_run as R0  # noqa: F401

import re
from pathlib import Path

import pandas as pd

from .fixed4dir import NAMES
from .fixed4dir_run import ALL3, ALL4, BASE, DIR, EXACT, L4, NO, ORDER, SIX, SL, STR, S18, plus, where


def md(t):
    return t.to_markdown(index=False, disable_numparse=True)


def main():
    od, _ = where(); tb = od / "tables"; rd = lambda n: pd.read_csv(tb / f"{n}.csv"); R, O = rd("results"), rd("differences"); w = {}; f1 = lambda v: f"{v:.1f}"; star = lambda c: "\\*" if str(c) == "True" else ""
    q = R[(R.check == "start 0") & (R.label == "all")].set_index(["description", "how", "what"]); r = lambda k: f"{q.loc[k].value:.1f} ({q.loc[k].low:.1f} to {q.loc[k].high:.1f})"
    w["main"] = md(pd.DataFrame([{"compared by": d, "same one closer, strict": r((d, STR, "closer")), "with a slip": f1(q.loc[d, SL, "closer"].value), "10 closest, strict": f1(q.loc[d, STR, "ten"].value), "10 closest, slip": f1(q.loc[d, SL, "ten"].value)} for d in ORDER]))
    o = O[(O.check == "start 0") & (O.label == "all")].set_index(["a", "b", "how", "what"]); z = lambda k: f"{o.loc[k, 'diff']:+.1f} ({o.loc[k, 'low']:+.1f} to {o.loc[k, 'high']:+.1f}){star(o.loc[k, 'clear'])}"; D = [*[(plus(d), d) for d in BASE], (plus(L4), DIR), *[(plus(L4), plus(d)) for d in (S18, SIX, ALL3)], (plus(ALL4), plus(ALL3)), (plus(S18), DIR), (plus(SIX), DIR), (plus(ALL3), DIR)]
    w["dif"] = md(pd.DataFrame([{"first": a, "minus second": b, "same one closer, strict": z((a, b, STR, "closer")), "with a slip": z((a, b, SL, "closer")), "10 closest, strict": z((a, b, STR, "ten"))} for a, b in D]))
    e = R[(R.check == "start 0") & (R.label != "all")].set_index(["label", "description", "how", "what"]).sort_index(); y = O[(O.check == "start 0") & (O.a == plus(L4)) & (O.b == L4) & (O.how == STR)].set_index(["label", "what"]); T = []
    for l in sorted(set(R.label) - {"all"}, key=lambda l: -y.loc[(l, "closer"), "diff"]):
        v, t = y.loc[(l, "closer")], y.loc[(l, "ten")]; T.append({"route": l, "plays": int(e.loc[(l, L4, STR, "closer")].plays), "without": f1(e.loc[(l, L4, STR, "closer")].value), "with direction": f1(e.loc[(l, plus(L4), STR, "closer")].value), "change": f"{v['diff']:+.1f} ({v.low:+.1f} to {v.high:+.1f}){star(v.clear)}", "direction alone": f1(e.loc[(l, DIR, STR, "closer")].value), "10 closest: without": f1(e.loc[(l, L4, STR, "ten")].value), "with": f1(e.loc[(l, plus(L4), STR, "ten")].value) + star(t.clear), "chance": f1(e.loc[(l, "chance", NO, "ten")].value)})
    w["routes"] = md(pd.DataFrame(T)); m = rd("how_many_types"); w["many"] = md(pd.DataFrame({"": m.data, "types with direction": m["types with direction"], "hold 90% of pieces": m["hold 90%"], "the 18 alone: hold 90%": m["18 types, hold 90%"], "largest, %": m["largest, %"].map(f1), "tiny (under 10 players)": m.tiny}))
    g = rd("group_shares").set_index("data"); w["groups"] = "; ".join(f"{d} " + ", ".join(f"{g.loc[d, n]:.0f}" for n in NAMES) + "%" for d in g.index); w["rare"] = str(int(rd("types_with_direction").players.min())); k = rd("keeps_its_direction"); s = k.set_index(["change", "slow frames", "data"]); w["gkeep"], w["ckeep"] = (f"{s.loc[('0.5x noise', 'no slow frame', d), 'same group']:.0f}" for d in ("games", "combine")); b = lambda v, a, l: f"{v[a]:.0f} ({v[l]:.0f})"
    w["keep"] = md(pd.DataFrame([{"change": c, "slow frames": n, "": {"both": "games and combine"}.get(d, d), "pieces": f"{v.pieces:,.0f}", "same type": b(v, "same type", "luck, type"), "same type and group": b(v, "same type and group", "luck, both"), "same group": b(v, "same group", "luck, group"), "same or touching group": f"{v['same or touching group']:.1f} ({v['luck, touching']:.0f})"} for c in ("0.5x noise", "1x noise", "moved 1 frame") for n, d in (("no slow frame", "both"), ("no slow frame", "games"), ("no slow frame", "combine"), ("one", "both"), ("2 to 4", "both")) for v in [s.loc[(c, n, d)]]]))
    x = rd("first_direction"); w["first"] = md(pd.DataFrame({"first direction taken from": x["first direction"].str.replace("now:", "old rule:"), "forties: middle angle to the fast part": x["forties: middle angle to the fast part"].map(lambda v: f"{v:.0f}°"), "forties: over 22.5° off, %": x["forties: over 22.5 degrees off, %"].map(f1), "all drills, 0.5x noise: same group, %": x["all drills, 0.5x noise: same group, %"].map(f1)}))
    p = rd("groups_by_position_and_route"); h = lambda t, n: md(pd.DataFrame({n: t.which, "": t.part, **{f"{i + 1}: {c}°": t[c].map(lambda v: f"{v:.0f}") for i, c in enumerate(NAMES)}, "players": t.players})); w["where_"] = h(p[p.what == "position"], "position"); w["where_r"] = h(p[p.what == "route"].sort_values(["which", "part"], ascending=[True, False]), "route"); b_ = rd("first_direction_by_drill"); w["short"] = str(int(b_["never 2 yards"].iloc[0])); c = b_[b_.reps >= 30]; c = pd.concat([c[:16], c[c.drill == "FORTY_YARD_DASH"]]); w["bydrill"] = md(pd.DataFrame({"drill": c.drill.str.replace("_", " ").str.lower(), "reps": c.reps.map(lambda v: f"{v:,}"), "turns over 22.5° inside, %": c.iloc[:, 4].map(lambda v: f"{v:.0f}"), "angle to the first yard's line: middle": c["from the first yard, middle"].map(lambda v: f"{v:.0f}°"), "90% are under": c["from the first yard, 90%"].map(lambda v: f"{v:.0f}°"), "uncertain, %": c["uncertain, %"].map(f1)})); w["still"] = f"{rd('facts').iloc[0, 0]:.0f}"
    txt = Path(__file__).with_name("fixed4dir_words.md").read_text(); assert set(re.findall(r"\{(\w+)\}", txt)) == set(w), set(re.findall(r"\{(\w+)\}", txt)) ^ set(w)
    for a, v in w.items(): txt = txt.replace("{" + a + "}", v)
    assert "nan" not in txt.replace("unan", ""), "a blank number"; (od / "report.md").write_text(txt); print(len(txt))


if __name__ == "__main__":
    main()
