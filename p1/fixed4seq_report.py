"""Layer 4, analysis 2: report.md from the saved tables (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.fixed4seq_report      (sample OUT for the small sample)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .fixed4_report import md
from .fixed4an_plots import nice
from .fixed4seq_run import ALL3, ALL4, L4, LEN, MIX, MIXG, NO, ORDER, POS, S18, SH, SIX, SL, STR, STARTS, where

S0 = [f"start {s}" for s in STARTS]
rng_ = lambda r: "" if r is None or pd.isna(r.value) else f"{r.value:.1f} ({r.low:.1f} to {r.high:.1f})"
dif = lambda r: "" if r is None or pd.isna(r["diff"]) else f"{r['diff']:+.1f} ({r.low:+.1f} to {r.high:+.1f})"


def clear(t):
    """One row per start: same side of 0 and every range leaves it out."""
    return len(t) == 4 and bool((t.low > 0).all() or (t.high < 0).all())


def load(od):
    rd = lambda n: pd.read_csv(od / f"tables/{n}.csv", keep_default_na=False, na_values=["", "nan"]); return {n: rd(n) for n in ("results", "differences", "sizes", "label_against_label", "plays", "still", "speed_groups", "twelve_plays")}


def main():
    od, _ = where(); D = load(od); R, X = D["results"], D["differences"]; A = R[R.label == "all"].set_index(["check", "group", "what", "description", "how"]).sort_index(); w = {}
    def get(c, g, what, d, h):
        k = (c, g, what, d, h if d not in (MIX, MIXG, LEN, "chance") else NO); return A.loc[[k]].iloc[0] if k in A.index else None
    def main_table(g): return md(pd.DataFrame([{"compared by": d, "same one closer, strictly in time": rng_(get("start 0", g, "closer", d, STR)), "with a slip of one": "same" if d in (MIX, MIXG, LEN) else rng_(get("start 0", g, "closer", d, SL)), "of the 10 closest, strictly": rng_(get("start 0", g, "ten", d, STR)), "with a slip": "same" if d in (MIX, MIXG, LEN) else rng_(get("start 0", g, "ten", d, SL))} for d in ORDER] + [{"compared by": "**chance**", "same one closer, strictly in time": "50", "with a slip of one": "50", "of the 10 closest, strictly": rng_(get("start 0", g, "ten", "chance", NO)), "with a slip": ""}]))
    w["games"], w["combine"] = main_table("games"), main_table("combine")
    Z = X[X.label == "all"]
    def difs(g):
        O = []
        for a, b in Z[["a", "b"]].drop_duplicates().itertuples(index=False):
            if a == b: continue
            o = {"first": a, "minus": b}
            for what, n in (("closer", "same one closer"), ("ten", "10 closest")):
                for h, m in ((STR, "strict"), (SL, "slip")): t = Z[(Z.group == g) & (Z.a == a) & (Z.b == b) & (Z.what == what) & (Z.how == h) & Z.check.isin(S0)]; q = t[t.check == "start 0"]; o[f"{n}, {m}"] = (dif(q.iloc[0]) + ("*" if clear(t) else "")) if len(q) else ""
            O.append(o)
        o = {"first": "layer 4 types with a slip", "minus": "strictly in time"}
        for what, n in (("closer", "same one closer"), ("ten", "10 closest")): t = Z[(Z.group == g) & (Z.how == "slip minus strict") & (Z.what == what) & Z.check.isin(S0)]; o[f"{n}, strict"] = dif(t[t.check == "start 0"].iloc[0]) + ("*" if clear(t) else "")
        return md(pd.DataFrame(O + [o]).fillna(""))
    w["dif_games"], w["dif_combine"] = difs("games"), difs("combine")
    s = D["sizes"]; s = s[s.plays > 0]; q = s[s.check == "start 0"]; w["sizes"] = md(pd.DataFrame({"group": q.group.replace("games", "WR, games"), "plays scored": q.plays.astype(int), "players": q.players.astype(int), "routes or drills": q.labels.astype(int), "possible partners, middle": q["partners, middle"].astype(int), "pieces both have, middle": q["shared pieces, middle"].astype(int), "plays not scored": q["plays not scored"].astype(int)})); w["plays"] = md(D["plays"])
    show = (L4, SH, MIXG, S18, SIX, ALL3, ALL4, LEN); one = lambda c, g, d, h=STR, what="closer": (lambda r: "" if r is None else f"{r.value:.1f}")(get(c, g, what, d, h)); C = [*S0, "start 0 against start 2", "0.5x noise", "length within 90%", "ended at the throw", "still: largest gap", "labels shuffled"]
    w["checks"] = "\n\n".join(f"*{t}, {h}*\n\n" + md(pd.DataFrame([{"compared by": d, **{c: one(c, g, d, h) for c in C if g == "games" or c != "ended at the throw"}} for d in show if h == STR or d not in (MIXG, LEN)])) for g, t in (("games", "WR routes, games"), ("combine", "drills, combine")) for h in (STR, SL))
    f = ("path types", "speed types", "angle types", ALL3, "layer 4 + path types", "layer 4 + speed types", "layer 4 + angle types", ALL4, L4); w["throw"] = md(pd.DataFrame([{"compared by": d, "whole play cut and typed": rng_(get("start 0", "games", "closer", d, STR)), "play ended at the throw": rng_(get("ended at the throw", "games", "closer", d, STR)), "10 closest, whole": one("start 0", "games", d, what="ten"), "10 closest, ended": one("ended at the throw", "games", d, what="ten")} for d in f])); e = Z[(Z.check == "ended at the throw") & (Z.group == "games") & (Z.how == STR)]; w["throw_dif"] = md(pd.DataFrame([{"first": r.a, "minus": r.b, "what": {"closer": "same one closer", "ten": "10 closest"}[r.what], "difference": f"{r.diff:+.1f} ({r.low:+.1f} to {r.high:+.1f})"} for r in e.itertuples() if (r.a, r.b) in ((ALL4, ALL3), (L4, ALL3), (L4, S18), (L4, "path types"), (L4, "speed types"), (L4, "angle types"), ("layer 4 + path types", "path types"), ("layer 4 + speed types", "speed types"), ("layer 4 + angle types", "angle types"))]))
    B = R[(R.check == "start 0") & (R.label != "all")]; b = B.set_index(["group", "label", "what", "description", "how"]).sort_index()
    def by(g, d, l, what, h=STR): k = (g, l, what, d, h if d not in (MIX, MIXG, LEN, "chance") else NO); return b.loc[[k]].iloc[0]
    M = D["label_against_label"]; J = M[(M.description == L4) & (M.how == STR)]
    def mixed(g, l): t = J[(J.group == g) & (J.label == l) & J["same is closer"].notna()].sort_values("same is closer").head(2); return ", ".join(f"{nice(o)} ({v:.0f})" for o, v in zip(t.other, t["same is closer"]))
    rows = lambda g: [{**({"position": g} if g != "games" else {}), ("route" if g == "games" else "drill"): nice(l), "players": int(by(g, L4, l, "closer").players), "plays": int(by(g, L4, l, "closer").plays), "layer 4 types": rng_(by(g, L4, l, "closer")), "with a slip": f"{by(g, L4, l, 'closer', SL).value:.1f}", "speed groups": f"{by(g, S18, l, 'closer').value:.1f}", "6 features": f"{by(g, SIX, l, 'closer').value:.1f}", "all 3 layers": f"{by(g, ALL3, l, 'closer').value:.1f}", "10 closest, layer 4 (chance)": f"{by(g, L4, l, 'ten').value:.0f} ({by(g, 'chance', l, 'ten').value:.0f})", "most mixed with": mixed(g, l)} for l in sorted(B[B.group == g].label.unique())]
    w["routes"] = md(pd.DataFrame(sorted(rows("games"), key=lambda r: -float(r["layer 4 types"].split()[0])))); w["drills"] = md(pd.DataFrame([r for g in POS if (B.group == g).any() for r in rows(g)]))
    w["positions"] = md(pd.DataFrame([{"position": g, **{d: rng_(get("start 0", g, "closer", d, STR)) for d in (L4, MIXG, S18, SIX, ALL3, ALL4, LEN)}, "layer 4 with a slip": rng_(get("start 0", g, "closer", L4, SL))} for g in POS]))
    Y = ("both 2023-24", "both 2025", "one of each"); w["years"] = md(pd.DataFrame([{"position": g, "compared by": d, **{y: rng_(get(f"years: {y}", g, "closer", d, STR)) for y in Y}} for g in ("combine", *POS) for d in ((L4, S18, SIX, ALL3, LEN) if g == "combine" else (L4,))])); q = s[s.check.str.startswith("years")]; w["year_sizes"] = md(pd.DataFrame([{"position": g, **{y: (lambda t: f"{int(t.plays.iloc[0])} plays, {int(t.players.iloc[0])} players" if len(t) else "")(q[(q.group == g) & (q.check == f"years: {y}")]) for y in Y}} for g in POS]))
    P = ("pieces 1 to 3", "pieces 4 to 6", "piece 4 on", "whole shared time"); w["when"] = md(pd.DataFrame([{"where": {"games": "WR routes, games", "combine": "drills, combine"}[g], "compared by": d, **{n: rng_(get(f"when: {p}", g, "closer", d, STR)) for n, p in zip(("first 1.2 s", "1.2 to 2.4 s", "1.2 s on", "whole shared time"), P)}} for g in ("games", "combine") for d in (L4, S18, SIX, ALL3, LEN)]))
    w["still"] = md(D["still"].round(2)); t = D["twelve_plays"]; t["same route"] = t["same route"].astype(bool); w["twelve_n"] = f"{int(t['same route'].sum())} of {len(t)}"; w["twelve"] = md(pd.DataFrame([{"play": p, "route": g.route.iloc[0], **{f"closest {int(a)}": f"{'**' if m else ''}{l}{'**' if m else ''} ({v:.2f})" for a, l, v, m in zip(g.place, g["its route"], g.gap, g["same route"])}} for p, g in t.groupby("play", sort=False)]))
    c = pd.read_csv(od / "checks/second_calculation.csv"); w["second"] = f"{len(c)}"
    w["still_gap"] = f"{D['still'].iloc[0, 1]:.2f}"
    f = Path(__file__).with_name("fixed4seq_words.md")
    if not f.exists(): (od / "tables.md").write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in w.items())); print("tables only"); return
    txt = f.read_text()
    for k, v in w.items(): assert "{" + k + "}" in txt, k; txt = txt.replace("{" + k + "}", str(v))
    assert "{" not in txt and "nan" not in txt.lower(), [l for l in txt.splitlines() if "nan" in l.lower() or "{" in l][:5]; (od / "report.md").write_text(txt); print(len(txt))


if __name__ == "__main__":
    main()
