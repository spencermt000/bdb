"""Phase 1 check, step 1: the report, from the saved tables (LOG.md, 2026-12-24). The words are in p1/check1_pieces_words.md.

    .venv/bin/python -m p1.check1_pieces_report     -> out/reports/phase1_check/step1/report.md"""
from pathlib import Path

import pandas as pd

from .check1_pieces import CHANGES, EDGE, FIRST, LAST, NOISE
from .common import load_config, out_dir

NAME = {"path": "Path, saved cut", "path corner": "Path, its corner", "speed": "Speed", "angle": "Angle"}
SHORT = {"path": "Path", "path corner": "Path corner", "speed": "Speed", "angle": "Angle"}
CH = {c: c[0].upper() + c[1:] for c in CHANGES}
CD = ["games", "combine"]


def md(d): return pd.DataFrame(d).to_markdown(index=False, disable_numparse=True)
def f(v, n=1): return "" if pd.isna(v) else f"{v:,.{n}f}"
def rg(z, c, n=1): return "" if pd.isna(z.get(c)) else f"{z[c]:.{n}f} ({z[c + ', low']:.{n}f} to {z[c + ', high']:.{n}f})"


def tables(od):
    T, N, M, E, B, W, L = (pd.read_csv(od / f"{k}.csv", keep_default_na=False, na_values=["", "nan"]) for k in ("cuts_back", "new_cuts", "made_main", "made_nothing", "made_by_size", "path_old_rule", "left_out")); at = T[T.table == "main"].set_index(["row", "change", "data"]); nw = N.set_index(["row", "change", "data"]); O = {}
    mark = lambda z: f(z["came back"]) + ("*" if z.players < 20 else "")
    def main(tab, sides, changes):
        a = T[T.table == tab].set_index(["row", "change", "data"]); return md([{"Row": NAME[r], "Change": CH[c], "Data": s, "Cuts": f(a.loc[(r, c, s)].cuts, 0), "Came back": rg(z := a.loc[(r, c, s)], "came back"), "Other plays": f(z["other plays"]), "Random cuts": f(z["random cuts"]), "Gain over other plays": rg(z, "gain over other plays"), "Gain over random cuts": f(z["gain over random cuts"])} for r in NAME for c in changes for s in sides])
    O["MAIN"] = main("main", CD, CHANGES); O["FEW"] = md([{"Change": CH[c], "Data": s, **{SHORT[r]: f"{f(at.loc[(r, c, s)]['came back'])} / {f(b.loc[(r, c, s)]['came back'])}" for r in NAME}} for b in [T[T.table == "main, few others in"].set_index(["row", "change", "data"])] for c in CHANGES for s in CD])
    q = L.groupby(["row", "data"])[["cuts", "left out: fewer than 5 others"]].sum(); O["LEFT"] = md([{"Row": NAME[r], **{f"{s}: left out": f"{100 * q.loc[(r, s)].iloc[1] / q.loc[(r, s)].iloc[0]:.2f}%" for s in CD}} for r in NAME])
    O["YEARS"] = md([{"Row": NAME[r], "Change": CH[c], **{s: rg(at.loc[(r, c, s)], "came back") for s in ("games", "combine 2023-24", "combine 2025")}, **{f"{s}: gain": f(at.loc[(r, c, s)]["gain over other plays"]) for s in ("games", "combine 2023-24", "combine 2025")}} for r in NAME for c in NOISE])
    O["TOL"] = md([{"Row": NAME[r], "Change": CH[c], "Data": s, "0.1 s": f(z["within 0.1 s"]), "0.2 s": f(z["came back"]), "0.3 s": f(z["within 0.3 s"]), "Same frame": f(z["same frame, % of those back"]), "Moved, s (middle)": f(z["moved, s (middle size)"], 2), "Moved, s (average, + = later)": f(z["moved, s (average, + = later)"], 3)} for r in NAME for c in CHANGES for s in CD for z in [at.loc[(r, c, s)]]])
    O["NEW"] = md([{"Row": NAME[r], "Change": CH[c], "Data": s, "Cuts per play before": f(z["cuts before"], 2), "After": f(z["cuts after"], 2), "New cuts per play": rg(z, "new cuts", 2)} for r in NAME if r != "path corner" for c in CHANGES for s in CD for z in [nw.loc[(r, c, s)]]])
    e = T[T.table == "from the edge"].set_index(["row", "change", "data", "group"]); O["EDGE"] = md([{"Row": NAME[r], "Change": CH[c], "Data": s, **{g: (f"{f(z['came back'])} [{f(z['other plays'])}]" + ("*" if z.players < 20 else "")) if (r, c, s, g) in e.index and pd.notna((z := e.loc[(r, c, s, g)]).get("came back")) else "" for g in EDGE}} for c in (*FIRST, *LAST) for r in NAME for s in CD])
    a = T[T.table == "every cut left"].set_index(["row", "change", "data"]); O["ALL"] = md([{"Change": CH[c], "Data": s, **{SHORT[r]: f"{f(at.loc[(r, c, s)]['came back'])} / {f(a.loc[(r, c, s)]['came back'])}" for r in NAME}} for c in (*FIRST, *LAST) for s in CD])
    def split(tab, rows, changes, sides=CD, order=None):
        t = T[(T.table == tab)]; Z = []
        for r in rows:
            for s in sides:
                for c in changes:
                    q = t[(t.row == r) & (t.data == s) & (t.change == c)].set_index("group"); g = order or list(q.index); Z.append({"Row": NAME[r], "Change": CH[c], "Data": s, **{k: (f"{mark(q.loc[k])} [{f(q.loc[k]['other plays'])}]" if k in q.index and pd.notna(q.loc[k]["came back"]) else "") for k in g}})
        return md(Z)
    O["POS"] = split("position", NAME, NOISE, ("games", "combine 2023-24", "combine 2025"), ["WR", "TE", "DB", "EDGE", "DL", "OL"]); O["POSR"] = split("position", NAME, (*FIRST, *LAST), CD, ["WR", "TE", "DB", "EDGE", "DL", "OL"]); some = ("noise 0.5x", "noise 1x", "first 10 frames removed", "last 10 frames removed"); O["SPEED"] = split("speed at the cut", NAME, some)
    O["SIZE"] = "\n\n".join(split("size", rs, some) for rs in (("path", "path corner"), ("speed",), ("angle",))); O["LB"] = md([{"Change": CH[c], "Data": s, **{SHORT[r]: f"{100 * z:.1f}" if (z := LBK.get((r, c, s))) is not None else "" for r in NAME}} for c in CHANGES for s in CD])
    O["OLD"] = md([{"Change": CH[z["change"]], "Within 0.5 yd, now": f(z["within 0.5 yd, %"]), "Old report": f(z["old report, %"])} for _, z in W.iterrows()])
    lv = ("no noise", "0.5x", "1x"); O["MADE"] = md([{"Set": z["set"], "Row": SHORT[z.row], "Plays": z["plays with"], "Noise": z.noise, "Right cuts": f(z["right cuts"], 0), "Found": rg(z, "found, %"), "Found by random cuts": f(z["found by random cuts, %"]), "Invented per play": rg(z, "invented per play", 2), "By random cuts": f(z["invented per play by random cuts"], 2)} for r, w in (("path", "all"), ("angle", "all"), ("speed", "without turns"), ("speed", "with turns")) for n in lv for _, z in M[(M.row == r) & (M["plays with"] == w) & (M.noise == n)].rename(columns={"row": "row_"}).assign(row=r).iterrows()])
    O["LATE"] = md([{"Row": SHORT[r], "Plays": w, "Noise": n, "Late, s: average": f(z["late, s: average"], 2), "Middle": f(z["late, s: middle"], 2), "90% under": f(z["late, s: 90%"], 2), "After its corner, s: middle": f(z["after its corner, s: middle"], 2)} for r, w in (("path", "all"), ("angle", "all"), ("speed", "without turns"), ("speed", "with turns")) for n in lv for _, z in M[(M["row"] == r) & (M["plays with"] == w) & (M.noise == n)].iterrows()])
    O["WHERE"] = md([{"Row": SHORT[r], "Noise": n, "Inside a turn": f(z["invented inside a turn"], 2), "Outside": f(z["invented outside"], 2), "Of these in a slow bend": f(z["of these in a slow bend"], 2)} for r in ("path", "angle") for n in lv for _, z in M[(M["row"] == r) & (M.noise == n)].iterrows()]) + "\n\n" + md([{"Row": "Speed", "Plays": w, "Noise": n, "At a change under 0.4 yd/s": f(z["invented at a small change"], 2), "Elsewhere": f(z["invented elsewhere"], 2), "Of these in a turn": f(z["of these in a turn"], 2)} for w in ("without turns", "with turns") for n in lv for _, z in M[(M["row"] == "speed") & (M["plays with"] == w) & (M.noise == n)].iterrows()])
    E["key"] = E.row + "|" + E.plays; O["NOTHING"] = md([{"Row": SHORT[k.split("|")[0]], "Plays": k.split("|")[1], "Number": f(q.number.iloc[0], 0), **{f"{n}: invented per play": f(q.set_index("noise").loc[n]["invented per play"], 2) for n in lv}, **{f"{n}: plays with one": f(q.set_index("noise").loc[n]["plays with one, %"]) + "%" for n in lv}} for k, q in E.groupby("key", sort=False)])
    def grid(q, order=None, unit=""): p = q.pivot(index="size", columns="length", values="found, %"); lk = q.pivot(index="size", columns="length", values="by random cuts, %"); ix = order or sorted(p.index, key=lambda v: float(v)); co = [c for c in (LEN if order else sorted(p.columns, key=float)) if c in p.columns]; return md([{"Size": f"{i}{unit}", **{(c if order else f"{float(c):.1f} s"): ("" if pd.isna(p.loc[i, c]) else f"{p.loc[i, c]:.0f} [{lk.loc[i, c]:.0f}]") for c in co}} for i in ix if i in p.index])
    LEN = ["0.5 s or less", "0.6 to 1.2 s", "1.3 to 3 s", "over 3 s"]; SP = ["under 0.8 yd/s", "0.8 to 1.6 yd/s", "1.6 to 3 yd/s", "3 yd/s and over"]; h = B[B.noise == "0.5x"]; O["GRID_PATH"] = grid(h[h.row == "path"], unit=" deg"); a = h[h.row == "angle"].copy(); a["w"] = a["right cuts"]; a = a.groupby(["size", "length"]).apply(lambda q: pd.Series({c: (q[c] * q.w).sum() / q.w.sum() for c in ("found, %", "by random cuts, %")}), include_groups=False).reset_index(); O["GRID_ANGLE"] = grid(a, unit=" deg"); O["GRID_SPEED"] = "\n\n".join(f"{w[0].upper() + w[1:]}:\n\n" + grid(h[(h.row == "speed") & (h["plays with"] == w)], SP) for w in ("without turns", "with turns")); O["SLOPE"] = md([{"Noise": n, **{g: f"{z['found, %']:.0f} [{z['by random cuts, %']:.0f}]" for g, z in B[(B.row == "angle, by change of slope") & (B.noise == n)].set_index("size").iterrows()}} for n in lv]); return O


LBK = {}


def main():
    od = out_dir(load_config(), "reports", "phase1_check", "step1"); K = pd.read_parquet(od / "scored.parquet"); D = pd.read_parquet(od.parent / "setup/plays.parquet"); K = K[K.fits & K.play.isin(D.index[D.is_LB])]; K["data"] = D.data.to_numpy()[K.play]; LBK.update(K.groupby(["row", "change", "data"]).hit.mean().to_dict()); O = tables(od); C = pd.read_csv(od / "checks.csv") if (od / "checks.csv").exists() else pd.DataFrame(columns=["check", "wrong", "of", "note"]); O["CHECKS"] = md([{"Check": z.check, "Wrong": f"{z.wrong:,} of {z.of:,}", "Note": "" if pd.isna(z.note) else z.note} for z in C.itertuples()]); s = (Path(__file__).parent / "check1_pieces_words.md").read_text()
    for k, v in O.items(): assert s.count(f"<<{k}>>") == 1, k; s = s.replace(f"<<{k}>>", v)
    assert "<<" not in s; (od / "report.md").write_text(s); print(f"{od / 'report.md'}: {len(s.splitlines())} lines")


if __name__ == "__main__":
    main()
