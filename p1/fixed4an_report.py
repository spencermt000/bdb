"""Layer 4, analysis 1: report.md from the saved tables (LOG.md, 2026-12-23).

    .venv/bin/python -m p1.fixed4an_report
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .fixed4_report import md
from .fixed4an_plots import nice, read
from .fixed4an_run import AS, BOTH, POS, SEQ, SPEED, where

HOWS = [AS, SPEED, BOTH]; START = [f"start {s}" for s in range(4)]
f1 = lambda v: "" if pd.isna(v) else f"{v:.1f}"
pt = lambda v: "" if pd.isna(v) else f"{v:+.1f}"
ty = lambda t: "still" if t == 0 else str(int(t))


def three(O, part, scope, position=""):
    """Findings that are solid and point the same way in all three comparisons, largest first."""
    x = O[(O.part == part) & (O.scope == scope) & (O.position == position)]; k = ["cell", "type"]; m = x.pivot(index=k, columns="how", values="m")[HOWS]; s = x.pivot(index=k, columns="how", values="solid")[HOWS].fillna(False).astype(bool); a = x[x.how == AS].set_index(k)[["share", "players", "pieces", "slow_pct"]]; t = m.join(a)[s.all(axis=1) & (np.sign(m).nunique(axis=1) == 1)]; return t.reindex(t[BOTH].abs().sort_values(ascending=False).index).reset_index()


def show(t, first):
    return pd.DataFrame({first: t.cell.map(nice), "type": t.type.map(ty), "share %": t.share.map(f1), **{h: t[h].map(pt) for h in HOWS}, "players": t.players.astype(int), "pieces": t.pieces.astype(int), "% slow, this type": t.slow_pct.map(f1)})


def main():
    od, _ = where(); D = read(od); O, FO, tb = D["O"], D["F"], D["tb"]; O["solid"] = O.solid.astype(bool); O["thin"] = O.thin.astype(bool); w = {}; rd = lambda n: pd.read_csv(tb / f"{n}.csv", keep_default_na=False, na_values=["", "nan", "inf"])
    w["n_pieces"] = f"{len(pd.read_parquet(od / 'pieces_with_marks.parquet', columns=['type'])):,}"
    T = D["types"]; T = T[T.data == "both"].set_index("type").loc[D["order"]]; rg = lambda c, f: [f"{f.format(r[c + ' 50'])} ({f.format(r[c + ' 10'])} to {f.format(r[c + ' 90'])})" for _, r in T.iterrows()]
    w["types"] = md(pd.DataFrame({"type": [ty(t) for t in T.index], "share %": T.share.map(f1).to_list(), "net turn, degrees": rg("net_turn", "{:.0f}"), "net speed change, yd/s": rg("net_speed_change", "{:+.1f}"), "average speed, yd/s": rg("speed", "{:.1f}"), "starts at, s": rg("seconds", "{:.1f}"), "% in first 0.8 s": T["first 0.8 s"].map(f1).to_list(), "% slow": T.slow.map(f1).to_list(), "% shape mark": (T["rise and fall"] + T["dip"]).map(f1).to_list(), "players": T.players.astype(int).to_list(), "pieces": T.pieces.astype(int).to_list()}))
    slow = O[(O.how == AS) & O.position.isin(["", "all"])].assign(v=lambda t: t.share * t.slow_pct.fillna(0) / 100).groupby(["part", "scope", "cell"]).v.sum()
    S = ("games, by the throw", "games, after the throw", "combine"); x = O[(O.part == "positions") & (O.how == AS) & O.scope.isin(S)].drop_duplicates(["scope", "cell"]).set_index(["cell", "scope"]); w["who"] = md(pd.DataFrame([{"position": p, **{s: f"{int(x.loc[(p, s)].players)} players, {int(x.loc[(p, s)].pieces):,} pieces, {slow[('positions', s, p)]:.1f}% slow" for s in S}} for p in POS]))
    w["pos"] = "\n\n".join(f"*{s}*\n\n" + md(show(three(O, "positions", s).head(8), "position")) for s in S)
    p = rd("players"); p = p[(p.start == 0)]; q = rd("players").assign(ok=lambda t: t.low > 0).groupby(["data", "how", "position"]).ok.all(); w["players"] = md(pd.DataFrame({"data": p.data, "compared": p.how, "position": p.position, "players": p.players.astype(int), "himself": p.himself.map("{:.2f}".format), "same position": p["same position"].map("{:.2f}".format), "other positions": p["other positions"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}"), "same position minus himself": [f"{r['diff']:.3f} ({r.low:.3f} to {r.high:.3f})" for _, r in p.iterrows()], "clear at all four starts": ["yes" if q[(r.data, r.how, r.position)] else "no" for r in p.itertuples()]}))
    x = O[(O.part == "when") & (O.scope == "time since the snap") & O.position.isin(["", "all"])]; A_, B_ = (x[x.how == h].set_index(["type", "cell"]) for h in (AS, SPEED)); times = ["under 0.8", "0.8 to 1.6", "1.6 to 2.4", "2.4 to 3.2", "3.2 or later"]; cell = lambda t, c: f"{A_.loc[(t, c)].share:.1f}% ({pt(A_.loc[(t, c)].m)}{'*' if A_.loc[(t, c)].solid else ''}, {pt(B_.loc[(t, c)].m) if (t, c) in B_.index else ''}{'*' if (t, c) in B_.index and B_.loc[(t, c)].solid else ''})" if (t, c) in A_.index else ""
    w["when"] = md(pd.DataFrame([{"type": ty(t), **{c: cell(t, c) for c in times}} for t in D["order"]])) + "\n\nTimes are seconds since the snap. In brackets: points as it is, then at the same speed. * = solid. Average of the four starts."
    x = O[(O.part == "when") & (O.scope == "before and after the throw") & (O.cell == "after") & O.position.isin(["", "all"])]; m = x.pivot(index="type", columns="how", values="m"); s = x[(x.how == BOTH) & x.solid].type; m = m.loc[s]; m = m.reindex(m[BOTH].sort_values(ascending=False).index); w["throw"] = md(pd.DataFrame({"type": [ty(t) for t in m.index], **{h: m[h].map(pt).to_list() for h in HOWS}}))
    w["routes"] = md(show(three(O, "routes", "all").head(16), "route")); x = O[(O.part == "routes") & (O.scope == "all") & (O.type == 1)].set_index(["cell", "how"]); w["route_n"] = md(pd.DataFrame([{"route": r, "players": int(x.loc[(r, AS)].players), "pieces": int(x.loc[(r, AS)].pieces), "% slow": f1(slow[("routes", "all", r)]), "% covered at the same speed and time": f"{x.loc[(r, BOTH)].covered:.0f}" if (r, BOTH) in x.index else "0"} for r in sorted(x.index.get_level_values(0).unique())]))
    z = rd("same_type_same_label"); z["type"] = z.type.astype(str); ok = z.assign(ok=(z.low > 0) | (z.high < 0), up=np.sign(z["diff"])).groupby(["what", "position", "how", "type"]).agg(ok=("ok", "all"), up=("up", "nunique"), n=("ok", "size")); good = ok.ok & (ok.up == 1) & (ok.n == 4); z0 = z[z.start == 0]
    line = lambda r, a: {**a, "same %": f1(r.same), "chance %": f1(r.chance), "points": f"{r['diff']:+.1f} ({r.low:+.1f} to {r.high:+.1f})", "clear at all four starts": "yes" if good[(r.what, r.position, r.how, r.type)] else "no", "players": int(r.players), "pieces": int(r.pieces)}
    a = z0[(z0.what == "same route")]; allr = a[a.type == "all"]; per = a[(a.how == BOTH) & (a.type != "all") & (a.players >= 10) & (a.pieces >= 100)].copy(); per = per.reindex(per["diff"].sort_values(ascending=False).index); w["same_route"] = md(pd.DataFrame([line(r, {"compared": r.how}) for _, r in allr.iterrows()])) + "\n\nEach type, same speed and time:\n\n" + md(pd.DataFrame([line(r, {"type": ty(int(r.type))}) for _, r in per.iterrows()]))
    a = z0[(z0.what == "same drill") & (z0.type == "all") & (z0.how == BOTH)]; w["same_drill"] = md(pd.DataFrame([line(r, {"position": r.position}) for _, r in a.iterrows()]))
    y = rd("combine_by_year"); y["position"] = y.position.fillna(""); y = y[(y.part == "drills") & (y.scope == "all") & (y.position == "all")]; fl = y.pivot(index=["cell", "type"], columns="how", values="years_flag"); t = three(O, "drills", "all", "all"); hold = [(fl.loc[(r.cell, r.type), HOWS] == "holds in 2025").all() for r in t.itertuples()]; t = t[hold]; w["n_ok"] = str(len(t)); t = t.reindex(t[HOWS].abs().min(axis=1).sort_values(ascending=False).index); w["drills"] = md(show(t.head(20), "drill"))
    y = y[(y.how == SPEED) & (y.solid.astype(bool)) & (y.years_flag == "could be the rounding")].copy(); y["m"] = y[START].mean(axis=1); y = y.reindex(y.m.abs().sort_values(ascending=False).index).head(10); w["flags"] = md(pd.DataFrame({"drill": y.cell.map(nice), "type": y.type.map(ty), "points, all years": y.m.map(pt), "2023-24": y["diff 2023-24"].map(pt), "2025": y["diff 2025"].map(pt), "players 2023-24": y["players 2023-24"].astype(int), "players 2025": y["players 2025"].astype(int)}))
    F = FO[FO.position == "all"].copy(); [F.__setitem__(c, F[c].fillna(False).astype(bool)) for c in ("solid", "thin", "left")]; e = F[~F.thin]; w["follow_n"] = md(pd.DataFrame([{"where": s, "chance": h, "pairs tested": len(g), "solid": int(g.solid.sum()), "left": int(g.left.sum()), "left, more often": int((g.left & (g.log2 > 0)).sum()), "left, less often or never": int((g.left & ~(g.log2 > 0)).sum())} for s in SEQ for h in (AS, SPEED) for g in [e[(e.scope == s) & (e.how == h)]]]).replace({AS: "shuffled inside the play", SPEED: "same, only inside a speed group"}))
    g = F[(F.how == SPEED) & F.left & (F.log2 > 0)].assign(x=lambda t: 2 ** t.log2, k=lambda t: 2 ** t["log2 skipped"]); X, K, N = (g.pivot(index=["cell", "type"], columns="scope", values=c)[list(SEQ)].dropna() for c in ("x", "k", "pieces")); X = X.reindex(X.min(axis=1).sort_values(ascending=False).index); w["follow"] = md(pd.DataFrame([{"first piece": ty(i[0]), "next piece": ty(i[1]), **{s: f"{X.loc[i, s]:.1f}" for s in SEQ}, "one skipped": " / ".join(f"{v:.1f}" for v in K.loc[i])} for i in X.index]))
    w["strong"] = md(rd("strongest")[["finding"]].assign(finding=lambda t: t.finding.str.replace("_", " ")))
    M = rd("marks"); M = M[~M.scope.isin(["drill"])]; M = M[~M.cell.isin(["ANGLE", "WHEEL"])]; c = {str(i): f"{v} s" for i, v in enumerate(times)}; V = M.pivot_table(index=["scope", "cell"], columns="mark", values="share", sort=False).reset_index(); w["marks"] = md(pd.DataFrame({"by": V.scope, "": V.cell.map(lambda v: c.get(str(v), v)), "rise and fall": V["rise and fall"].map(f1), "dip": V["dip"].map(f1)}))
    n = O[((O["low 0"] > 0) | (O["high 0"] < 0)) & ~O.solid & ~O.thin & O.position.isin(["", "all"])]; w["n_not"], w["n_flip"] = f"{len(n):,}", f"{(~n.same_way.astype(bool)).sum():,}"; b = O[~O.thin & O.position.isin(["", "all"])]; k = ["part", "scope"]; u = pd.DataFrame({"tested": b.groupby(k, sort=False).size(), "solid": b[b.solid].groupby(k).size(), "not solid, but clear at the normal start": n.groupby(k).size(), "changes direction": n[~n.same_way.astype(bool)].groupby(k).size()}).fillna(0).astype(int).reset_index(); w["not_n"] = md(u) + "\n\nThe three comparisons are counted together."
    n = n[n.how.isin([AS, SPEED]) & n.scope.isin([*S, "all", "time since the snap"])].assign(a=lambda t: t["start 0"].abs()).sort_values("a", ascending=False).groupby("part", sort=False).head(5).sort_values(["part", "a"], ascending=[True, False]); w["not_ex"] = md(pd.DataFrame({"part": n.part, "where": n.scope, "compared": n.how, "group": n.cell.map(nice), "type": n.type.map(ty), **{c: n[c].map(pt) for c in START}}))
    lk = D["luck"]; w["luck_d"] = f"{lk[(lk.part == 'drills') & (lk.how == BOTH)]['solid by luck'].iloc[0]:.0f}"; mk = pd.read_parquet(od / "pieces_with_marks.parquet"); w["dip"] = f"{100 * mk[mk.dip].type.isin([17, 18]).mean():.0f}"
    txt = Path(__file__).with_name("fixed4an_words.md").read_text()
    for k_, v in w.items(): assert "{" + k_ + "}" in txt, k_; txt = txt.replace("{" + k_ + "}", v)
    assert "{" not in txt and "nan" not in txt.lower().replace("finance", ""), [l for l in txt.splitlines() if "nan" in l.lower() or "{" in l][:5]; (od / "report.md").write_text(txt); print(len(txt))


if __name__ == "__main__":
    main()
