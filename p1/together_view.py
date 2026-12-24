"""The synced viewer: one HTML file, no internet needed (LOG.md, 2026-12-23). Pieces and types come from the settled layers.

    .venv/bin/python -m p1.together_view 58005 1024 rep:12      any development plays or reps -> out/reports/layers/together/viewer_mine.html
    .venv/bin/python -m p1.together_view 58005 --out my.html    another file name
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, pathcut_step3 as S3, together as G, turnv1 as V
from .angle import own_way, signed_angle
from .angle_types import wrap
from .common import load_config, out_dir
from .fs4b import MERGE
from .together_run import tracking

PAGE = Path(__file__).with_name("together_view.html")


def shape(L, i, flip, most=80):
    """Points of a path piece as its type sees it: from 0, turned, same size, mirrored if its type match was. Evenly spaced by yards."""
    a, b = L["e"][i], L["e"][i + 1]; n = min(b - a + 1, most); X = S3.shapes(L["P"], np.array([0, len(L["P"])]), np.zeros(1, int), np.array([a]), np.array([b]), n, G.ST.closed_yd)[0][0] / ((b - a) * L["h"]); return np.c_[X[:n], X[n:] * (-1 if flip else 1)]


def record(t, menu, label, turn=None):
    """Everything the page needs for one play."""
    k, x, y = t["k"], t["x"], t["y"]; r = lambda v, d=3: [None if not np.isfinite(z) else round(float(z), d) for z in v]; game = t["data"] == "games"
    L = G.path_layer(k, x, y, G.settled()[0]); pt, flip = G.path_types(L); s, a, e = G.speed_layer(k, x, y); st = G.speed_types(s, a, e); c, h, kn, v, tot = G.angle_layer(k, x, y); A = V.cut_and_type(k, x, y, t["left"], t["defense"]); n = len(s); end = lambda i, m: ["ended by the play" if game else "ended by the rep"] if i == m - 1 else []
    X, Y, d = own_way(c["x"], c["y"], t["left"], t["defense"], c["direction"]) if game else (c["x"], c["y"], c["direction"]); d = signed_angle(d) if game else wrap(d - d[min(h, n - 1)])
    return {"menu": menu, "label": label, "game": game, "n": n, "hold": int(h), "x": r(X), "y": r(Y), "yards": r(L["yards"]), "speed": r(s), "acc": r(a), "top": float(s.max()), "dir": r(d, 1), "total": [None] * int(h) + r(tot, 2) if len(tot) else [None] * n, "fit": [[int(p), round(float(q), 2)] for p, q in zip(kn, v)], "turn": turn,
            "path": [{"a": int(L["frame"][i]), "b": int(L["frame"][i + 1]), "type": int(pt[i]), "from": float(L["at"][i]), "yd": float(L["at"][i + 1] - L["at"][i]), "shape": [r(p) for p in shape(L, i, flip[i])], "marks": end(i, len(pt))} for i in range(len(pt))],
            "speed_": [{"a": int(e[i]), "b": int(e[i + 1]), "type": int(st[i]), "marks": end(i, len(st))} for i in range(len(st))],
            "angle": [{"a": int(p.first_frame), "b": int(p.last_frame), "type": int(p.type), "side": 1 if p.side == "+" else -1, "marks": [w for w, o in (("start", p.is_start_piece), ("slow", p.is_slow_piece), ("cut off by the end", p.cut_off_by_the_end)) if o]} for p in A.itertuples()]}


def types_used(P):
    """The usual shape of every type that is needed. Path: average shape. Speed: average curves (% of max, yd/s^2). Angle: middle amount and slope, and the borders of its square."""
    d = load_config()["paths"]["out"] / "reports"; _, C, _ = G.settled(); S = np.load(d / "speed/types_shared/average_curves.npz")["plain_rule"]; q = V.types(); M = V.middle(q); ea, _, es, _ = V.lines(M.max(0) * 2); used = lambda l: sorted({p["type"] for x in P for p in x[l]})
    return {"path": {t: np.c_[C[t - 1, :20], C[t - 1, 20:]].round(4).tolist() for t in used("path")}, "speed": {t: S[t - 1].round(2).tolist() for t in used("speed_")}, "angle": {t: [*M[t - 1].round(2).tolist(), *ea[q[t - 1, 0]:][:2].tolist(), *es[q[t - 1, 1]:][:2].round(1).tolist()] for t in used("angle")}}


def build(P, file):
    """P: list of records -> one HTML file."""
    z = json.dumps({"plays": P, **{k: v for k, v in types_used(P).items()}}, separators=(",", ":")).replace("</", "<\\/"); page = PAGE.read_text(); assert page.count("/*DATA*/") == 1; Path(file).write_text(page.replace("/*DATA*/", z)); return file


def find(cfg, games, reps):
    """Rows of the plays and reps asked for. Stops on anything that isn't a development play, and on the 60 plays to mark."""
    mark = set(pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play); bad = sorted(set(games) & mark)
    if bad: raise SystemExit(f"Left out: {bad} are among the 60 plays to mark.")
    u, r = data.game_units(cfg), data.drill_reps(cfg); r["drill"] = r.drill_name.replace(MERGE); no = sorted(set(games) - set(u.unit_id)) + [f"rep:{i}" for i in sorted(set(reps) - set(r.rep_id))]
    if no: raise SystemExit(f"Not development plays, or they don't exist: {no}")
    return u.set_index("unit_id").loc[list(games)].reset_index(), r.set_index("rep_id").loc[list(reps)].reset_index()


def label(t):
    return f"{t['position']} {t['id']}" + (f", {t['route'].lower().replace('_', ' ')} route" if t["route"] and t["route"] != "NONE" else "") if t["data"] == "games" else f"{t['drill'].replace('_', ' ').lower()}, {t['position']} rep {t['id']}"


def main():
    a = argparse.ArgumentParser(description="Builds the viewer for any development plays: a number is a game play, rep:NUMBER a combine rep."); a.add_argument("plays", nargs="+"); a.add_argument("--out", default="viewer_mine.html"); a = a.parse_args(); ask = list(dict.fromkeys(a.plays)); cfg = load_config(); u, r = find(cfg, [int(i) for i in ask if not i.startswith("rep:")], [int(i[4:]) for i in ask if i.startswith("rep:")]); by = {("rep:" if t["data"] == "combine" else "") + str(t["id"]): t for t in tracking(cfg, u, r)}; f = Path(a.out); f = f if f.is_absolute() else out_dir(cfg, "reports", "layers", "together") / f; print(build([record(by[i], "Combine" if i.startswith("rep:") else "Games", label(by[i])) for i in ask], f))


if __name__ == "__main__":
    main()
