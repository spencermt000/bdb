"""The viewer with both fixes and old B9 (LOG.md, 2026-12-23). One HTML file, no internet needed. Needs p1.framemap2_final.

    .venv/bin/python -m p1.framemap2_view                        the 54 plays of layers/together -> out/reports/layers/frame_map_2/viewer.html
    .venv/bin/python -m p1.framemap2_view 58005 1024 rep:12      any other development plays or reps -> viewer_mine.html (or --out FILE)
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import framemap as F, framemap2 as M, framemap_view as V1, together as G, together_view as W
from .common import load_config
from .framemap2_cut import folder, old
from .together_run import tracking

ABOUT = {"count": "Count up: type and frames so far in each piece", "fill": "Fill in: cut-off pieces get an estimated length", "old": "Old B9: built without cut-off pieces"}


@lru_cache(1)
def model():
    """Scaling, centers and map sample of the three versions, the length tables, and from where a piece can be trusted."""
    od = folder()[0]; z, o, L = np.load(od / "model.npz"), np.load(old() / "model.npz"), np.load(od / "lengths.npz"); D = F.saved_distances(); out = {}
    for v in M.VERSIONS: g = (lambda k: o[{"centers": "centers|B9", "map": "map|B9"}.get(k, k)]) if v == "old" else (lambda k, v=v: z[f"{v}|{k}"]); s = F.Space(M.AS[v], *(g(f"fit_{k}") for k in "TPS"), D); out[v] = (s, g("centers"), s.vectors(*(g(f"map_{k}") for k in "TPS")), g("map"))
    return out, [M.Lengths(L[f"{l}_type"], L[f"{l}_frames"], d) for l, d in zip(G.LAYERS, D)], json.loads((od / "too_short.json").read_text())


def add_map(rec, t):
    """Adds the three maps and the estimated lengths to one record of the viewer."""
    T, P, S, O, _ = F.values(t["k"], t["x"], t["y"], t["left"], t["defense"]); mod, tb, short = model(); X, L = M.values2(T, P, S, O, tb); ok = (T > 0).all(1); rec["usable"] = int((~O.any(1) & ok).sum()); rec["map"], rec["est"] = {}, {}
    for v, (s, C, Q, XY) in mod.items():
        c, xy = np.zeros(len(T), int), np.full((len(T), 2), np.nan)
        if ok.any(): q = tuple(a[ok] for a in X[v]); c[ok] = s.nearest(*q, C)[0][:, 0] + 1; xy[ok] = F.on_map(*s.nearest(*q, Q, 5), XY)
        rec["map"][v] = {"c": c.tolist(), "xy": [None if not np.isfinite(p).all() else [round(float(a), 2) for a in p] for p in xy]}
    for j, l in enumerate(G.LAYERS):
        if len(L[j]): e = int(np.rint(np.exp(S[int(L[j][-1, 0]), j]))); rec["est"][l] = [*(round(float(a), 1) for a in L[j][-1, 1:4]), e, bool(e < (short[l] or 1e9)), int(L[j][-1, 4])]
    return rec


def background():
    """The picture of every map and a few numbers about each cluster. Saved once."""
    od, wk = folder(); f, src = wk / "background.json", wk / "frames_placed.parquet"
    if f.exists() and f.stat().st_mtime > src.stat().st_mtime: return json.loads(f.read_text())
    d = pd.read_parquet(src, columns=[f"{c}_{v}" for v in M.VERSIONS for c in ("cluster", "map_x", "map_y")]); C = pd.read_csv(od / "clusters.csv"); out = {}
    for v in M.VERSIONS:
        q = C[C.run == v].sort_values("cluster"); im, box, at = V1.picture(d[[f"map_x_{v}", f"map_y_{v}"]].to_numpy(), d[f"cluster_{v}"].to_numpy(int), len(q)); n = lambda r, a: "held" if r["held, %"] > 50 and a.startswith("angle") else f"{r[a]:.1f} s"
        out[v] = {"short": M.VERSIONS[v], "name": ABOUT[v], "image": im, "box": box, "at": at, "color": V1.colors(len(q)), "about": [f"{r['share of frames, %']:.0f}% of frames, {r['recovered now, %']:.0f}% of them recovered now<br>Usually {r['speed, yd/s']:.1f} yd/s, turning {r['turning, °/s']:.0f}°/s<br>So far: path {n(r, 'path so far, s')}, speed {n(r, 'speed so far, s')}, angle {n(r, 'angle so far, s')}<br>{r['real / slid']:.2f} times as common as when slid" for _, r in q.iterrows()]}
    f.write_text(json.dumps(out)); return out


def page():
    """Round 1's page with dashed cut-off pieces, estimated lengths and the new buttons."""
    p = V1.page()
    for a, b, n in (("up = clockwise; thin straight lines = the fitted lines", "up = clockwise, thin = fitted", 1),
                    ("'stroke-width':j?1.1:l=='angle'?2.4:2.6,'stroke-linejoin':'round'})", "'stroke-width':j?1.1:l=='angle'?2.4:2.6,'stroke-linejoin':'round',class:i==piece(l).length-1?'cut':'','stroke-dasharray':i==piece(l).length-1?'5 4':'none'})", 1),
                    ("const cur=E(s,'line',{y1:T-6", "const guess=E(s,'text',{x:W-Rr,y:15,'text-anchor':'end',class:'t guess'},'');const cur=E(s,'line',{y1:T-6", 1), ("strip[l]={X,", "strip[l]={guess,X,", 1), ("drawNow(l)}\n", "drawNow(l);cutOff(l)}\n", 1),
                    ("b.textContent=r;b.dataset.r=r;b.title=DATA.map[r].name", "b.textContent=DATA.map[r].short;b.dataset.r=r;b.title=DATA.map[r].name", 1), ("onclick=()=>{R0=r;drawMap();showMap()}", "onclick=()=>{R0=r;drawMap();show()}", 1), ("Empty dots: placed afterward.", "Empty dots: a piece is cut off by the end.", 1),
                    ("f>=D.usable?`Placed afterward: the ${o.join(' and ')} piece${o.length>1?'s are':' is'} cut off by the end, so its length and position are not real.`:''", "f>=D.usable?`Cut off by the end: ${o.join(' and ')}. `+(R0=='old'?'Placed afterward, with a length and position that are not real.':R0=='fill'?'Its length and position are estimated.':'Only the frames so far are used.'):''", 1),
                    ("const cuts=t=>", "function cutOff(l){const P=piece(l),q=P[P.length-1],e=D.est[l],g=strip[l].guess,p=$('n_'+l).querySelector('p');if(!q||!e||f<q.a){g.textContent='';return}const s=v=>(v/10).toFixed(1);g.textContent=R0=='fill'?`estimated ${s(e[0])} s`:'cut off';p.textContent='Cut off after '+s(e[3])+' s'+(R0=='fill'?`, estimated ${s(e[0])} s (${s(e[1])} to ${s(e[2])})`:'')+(e[4]?'. Too short to trust the type':'')}\nconst cuts=t=>", 1),
                    ("<title>Three layers and the frame map</title>", "<title>Three layers and the frame map, round 2</title>", 1)):
        assert p.count(a) == n, (p.count(a), a); p = p.replace(a, b)
    return p


def build(P, file):
    z = json.dumps({"plays": P, "map": background(), **W.types_used(P)}, separators=(",", ":")).replace("</", "<\\/"); q = page(); assert q.count("/*DATA*/") == 1; Path(file).write_text(q.replace("/*DATA*/", z)); return file


def main():
    a = argparse.ArgumentParser(description="The viewer with both fixes: a number is a game play, rep:NUMBER a combine rep. Without plays: the 54 of layers/together."); a.add_argument("plays", nargs="*"); a.add_argument("--out"); a = a.parse_args(); cfg = load_config()
    if a.plays: ask = [(i, "Combine" if i.startswith("rep:") else "Games", None) for i in dict.fromkeys(a.plays)]
    else: L = pd.read_csv(old().parent / "together" / "plays_shown.csv"); ask = [(("rep:" if r[0] == "combine" else "") + str(r[1]), r[2], None if pd.isna(r[4]) else [int(round(r[4] * 10)), int(round(r[5] * 10)), r[2].replace("Turns: ", "")]) for r in L.itertuples(index=False)]
    ids = list(dict.fromkeys(i for i, _, _ in ask)); by = {("rep:" if t["data"] == "combine" else "") + str(t["id"]): t for t in tracking(cfg, *W.find(cfg, [int(i) for i in ids if not i.startswith("rep:")], [int(i[4:]) for i in ids if i.startswith("rep:")]))}; P = [add_map(W.record(by[i], m, W.label(by[i]), t), by[i]) for i, m, t in ask]; f = Path(a.out or ("viewer_mine.html" if a.plays else "viewer.html")); print(build(P, f if f.is_absolute() else folder()[0] / f))


if __name__ == "__main__":
    main()
