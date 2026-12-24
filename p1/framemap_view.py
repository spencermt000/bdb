"""The viewer of the three layers with the frame map on it. One HTML file, no internet needed (LOG.md, 2026-12-23). Needs p1.framemap_final.

    .venv/bin/python -m p1.framemap_view                        the 54 plays of layers/together -> out/reports/layers/frame_map/viewer.html
    .venv/bin/python -m p1.framemap_view 58005 1024 rep:12      any other development plays or reps -> viewer_mine.html (or --out FILE)
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import argparse
import base64
import io
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import framemap as F, together_view as W
from .common import load_config, out_dir
from .together_run import tracking

NAME = {"A6": "Labels, no length", "A9": "Labels, with length", "B6": "Distances between types, no length", "B9": "Distances between types, with length"}
COLOR = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#7a4a1e", "#4bb8e8", "#8f9a1c", "#1f3b73", "#a3218e", "#8c8c8c", "#c9a27a", "#0b6e6e")


def colors(k): return [COLOR[i % len(COLOR)] for i in range(k)]


@lru_cache(1)
def folder(): return out_dir(load_config(), "reports", "layers", "frame_map")


@lru_cache(1)
def model():
    """The saved scaling, centers and map sample of every run."""
    z = np.load(folder() / "model.npz"); dist = F.saved_distances(); fit = [z[f"fit_{k}"] for k in "TPS"]; at = [z[f"map_{k}"] for k in "TPS"]; out = {}
    for q in F.RUNS: s = F.Space(q, *fit, dist); out[q] = (s, z[f"centers|{q}"], s.vectors(*at), z[f"map|{q}"])
    return out


def place(T, P, S):
    """Any frames -> per run: cluster (0 = can't be placed) and place on the map."""
    ok = (T > 0).all(1); out = {}
    for q, (s, C, X, XY) in model().items():
        c, xy = np.zeros(len(T), int), np.full((len(T), 2), np.nan)
        if ok.any(): v = (T[ok], P[ok], S[ok]); c[ok] = s.nearest(*v, C)[0][:, 0] + 1; xy[ok] = F.on_map(*s.nearest(*v, X, 5), XY)
        out[q] = (c, xy)
    return out


def add_map(rec, t):
    """Adds the map to one record of the viewer."""
    T, P, S, O, _ = F.values(t["k"], t["x"], t["y"], t["left"], t["defense"]); rec["usable"] = int((~O.any(1) & (T > 0).all(1)).sum()); rec["map"] = {q: {"c": c.tolist(), "xy": [None if not np.isfinite(p).all() else [round(float(v), 2) for v in p] for p in xy]} for q, (c, xy) in place(T, P, S).items()}; return rec


def picture(xy, c, k, size=760):
    """All frames as one faint picture: color of the most common cluster in a dot, stronger where there are more frames. -> PNG address, box (x0, y0, width), middle of each cluster."""
    ok = np.isfinite(xy).all(1) & (c > 0); xy, c = xy[ok], c[ok] - 1; lo, hi = xy.min(0), xy.max(0); w = float((hi - lo).max() * 1.05); lo = (lo + hi) / 2 - w / 2; g = np.minimum(((xy - lo) / w * size).astype(int), size - 1); N = np.stack([np.bincount(g[c == j, 1] * size + g[c == j, 0], minlength=size * size) for j in range(k)]); n = N.sum(0); rgb = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in colors(k)])[N.argmax(0)]; a = np.where(n > 0, 60 + 95 * np.minimum(np.log1p(n) / np.log1p(np.quantile(n[n > 0], .98)), 1), 0); im = np.c_[rgb, a].reshape(size, size, 4)[::-1].astype(np.uint8)
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(im).save(b, "PNG", optimize=True); mid = []
    for j in range(k):
        q = xy[c == j]
        if not len(q): mid.append(None); continue
        H = np.histogram2d(*((q - lo) / w * 40).T, bins=40, range=[[0, 40]] * 2)[0]; H = sum(np.roll(H, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1)); i = np.unravel_index(H.argmax(), H.shape); mid.append([round(float(lo[d] + (i[d] + .5) * w / 40), 2) for d in range(2)])
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), [round(float(v), 3) for v in (*lo, w)], mid


def background():
    """The map of every run, with a few numbers about each cluster. Saved once, reused for any other play."""
    f = folder() / "work" / "background.json"; src = folder() / "work" / "frames_placed.parquet"
    if f.exists() and f.stat().st_mtime > src.stat().st_mtime: return json.loads(f.read_text())
    d = pd.read_parquet(src, columns=[f"{c}_{q}" for q in F.RUNS for c in ("cluster", "map_x", "map_y")]); C = pd.read_csv(folder() / "clusters.csv"); out = {}
    for q in F.RUNS:
        z = C[C.run == q].sort_values("cluster"); im, box, at = picture(d[[f"map_x_{q}", f"map_y_{q}"]].to_numpy(), d[f"cluster_{q}"].to_numpy().astype(int), len(z)); out[q] = {"name": NAME[q], "image": im, "box": box, "at": at, "color": colors(len(z)), "about": [f"{r['share of frames, %']:.0f}% of frames<br>Usually {r['speed, yd/s']:.1f} yd/s, turning {r['turning, °/s']:.0f}°/s<br>Place in piece: path {r['path position']:.2f}, speed {r['speed position']:.2f}, angle {'held' if r['held, %'] > 50 else format(r['angle position'], '.2f')}<br>Length: path {r['path piece, s']:.1f} s, speed {r['speed piece, s']:.1f} s, angle {'held' if r['held, %'] > 50 else format(r['angle piece, s'], '.1f') + ' s'}<br>{r['real / slid']:.2f} times as common as when slid" for _, r in z.iterrows()]}
    f.write_text(json.dumps(out)); return out


def page():
    """The page of layers/together with the map panel put in."""
    p, add = W.PAGE.read_text(), Path(__file__).with_name("framemap_view.html").read_text(); css, js = re.search(r"<style>(.*)</style>\s*<script>(.*)</script>", add, re.S).groups()
    for a, b, n in (("</style></head>", css + "</style></head>", 1), ('<div class="field" id="field"></div></main>', '<div id="right"><div class="field" id="field"></div><div class="field" id="map"></div></div></main>', 1), ("$('next').disabled=nextCut()==null", "$('next').disabled=nextCut()==null;showMap()", 1), ("drawField();show()", "drawField();drawMap();show()", 2), ("rows();let grp={}", js + "\nrows();let grp={}", 1), ("<title>Three layers, one play</title>", "<title>Three layers and the frame map</title>", 1)): assert p.count(a) == n, a; p = p.replace(a, b)
    return p


def build(P, file):
    z = json.dumps({"plays": P, "map": background(), **W.types_used(P)}, separators=(",", ":")).replace("</", "<\\/"); q = page(); assert q.count("/*DATA*/") == 1; Path(file).write_text(q.replace("/*DATA*/", z)); return file


def main():
    a = argparse.ArgumentParser(description="The viewer with the frame map: a number is a game play, rep:NUMBER a combine rep. Without plays: the 54 of layers/together."); a.add_argument("plays", nargs="*"); a.add_argument("--out"); a = a.parse_args(); cfg = load_config(); key = lambda t: ("rep:" if t["data"] == "combine" else "") + str(t["id"])
    if a.plays: ask = list(dict.fromkeys(a.plays)); menu = {i: ("Combine" if i.startswith("rep:") else "Games", None) for i in ask}
    else:
        L = pd.read_csv(out_dir(cfg, "reports", "layers", "together") / "plays_shown.csv"); ask, menu = [], {}
        for r in L.itertuples(index=False): i = ("rep:" if r[0] == "combine" else "") + str(r[1]); t = None if pd.isna(r[4]) else [int(round(r[4] * 10)), int(round(r[5] * 10)), r[2].replace("Turns: ", "")]; ask.append(i); menu[i, len(ask)] = (r[2], t)
    by = {key(t): t for t in tracking(cfg, *W.find(cfg, list(dict.fromkeys(int(i) for i in ask if not i.startswith("rep:"))), list(dict.fromkeys(int(i[4:]) for i in ask if i.startswith("rep:")))))}; P = [add_map(W.record(by[i], *((m := menu.get(i) or menu[i, n + 1])[0], W.label(by[i]), m[1])), by[i]) for n, i in enumerate(ask)]; f = Path(a.out or ("viewer_mine.html" if a.plays else "viewer.html")); print(build(P, f if f.is_absolute() else folder() / f))


if __name__ == "__main__":
    main()
