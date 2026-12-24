"""The synced viewer with all four layers: one HTML file, no internet needed (LOG.md, 2026-12-23). The old viewer (p1.together_view) stays as it is.

    .venv/bin/python -m p1.together4_view                       the same 54 plays -> out/reports/layers/together_4/viewer.html
    .venv/bin/python -m p1.together4_view 58005 1024 rep:12     any development plays or reps -> viewer_mine.html
    .venv/bin/python -m p1.together4_view 58005 --out my.html   another file name
"""
from . import speedtypes_run as R  # noqa: F401  first: it sets the thread limits

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import fixed4 as F, layer4v1 as V4, together_view as W
from .common import load_config, out_dir
from .together_run import tracking

PAGE = Path(__file__).with_name("together4_view.html")


def four(t):
    """Layer 4's pieces of one play, with each piece's own path at the same size (first direction up, turned to the right) and its speed since the start."""
    A = V4.cut_and_type(t["k"], t["x"], t["y"], t["left"], t["defense"]); f = F.frames(t["k"], t["x"], t["y"]); side = V4.COLUMNS[t["data"] == "games"]; O = []
    for p in A.itertuples():
        z = f[p.first_frame:p.last_frame + 1]; h = np.radians(z[0, 3]); d = z[:, :2] - z[0, :2]; q = np.c_[(d[:, 0] * np.cos(h) - d[:, 1] * np.sin(h)) * (-1 if p.signed_net_turn < 0 else 1), d[:, 0] * np.sin(h) + d[:, 1] * np.cos(h)] / max(p.distance_yd, 1e-9); g = int(getattr(p, side[1])); a = getattr(p, side[0]); marks = ([f"{a:.0f}° from his {'own way' if t['data'] == 'games' else 'first direction'}"] if g else []) + [w for w, o in (("slow", p.is_slow_piece), ("rise and fall", p.is_rise_and_fall), ("dip", p.is_dip), ("first direction uncertain", p.first_direction_uncertain and p.piece == 1)) if o]
        O.append({"a": int(p.first_frame), "b": int(p.last_frame), "type": int(p.type), "group": g, "name": getattr(p, side[2]), "marks": marks, "path": None if p.is_still else q.round(3).tolist(), "change": (z[:, 2] - z[0, 2]).round(3).tolist()})
    return O


def record(t, menu, label, turn=None):
    return {**W.record(t, menu, label, turn), "four": four(t)}


def build(P, file):
    s = np.load(out_dir(load_config(), "reports", "layers", "fixed4_v1_final") / "usual_shapes.npz"); u = {j + 1: [s[k][j].round(3).tolist() for k in ("sideways", "forward", "speed_change")] for j in range(18)}; z = json.dumps({"plays": P, **W.types_used(P), "four": u}, separators=(",", ":")).replace("</", "<\\/"); page = PAGE.read_text(); assert page.count("/*DATA*/") == 1 and "NaN" not in z; Path(file).write_text(page.replace("/*DATA*/", z)); return file


def w_record(a): return record(*a)


def main():
    a = argparse.ArgumentParser(description="The viewer with all four layers. Without plays: the usual 54. A number is a game play, rep:NUMBER a combine rep."); a.add_argument("plays", nargs="*"); a.add_argument("--out", default=None); a = a.parse_args(); cfg = load_config(); od = out_dir(cfg, "reports", "layers", "together_4")
    if a.plays: ask = [(("combine", int(i[4:])) if i.startswith("rep:") else ("games", int(i)), "Combine" if i.startswith("rep:") else "Games", None) for i in dict.fromkeys(a.plays)]
    else:
        S = pd.read_csv(cfg["paths"]["out"] / "reports/layers/together/plays_shown.csv"); ask = [((r.data, int(r.number)), r["in the menu"], None if np.isnan(r["turn from, s"]) else [round(10 * r["turn from, s"]), round(10 * r["to, s"]), r["in the menu"].split(": ")[1]]) for _, r in S.iterrows()]
    u, r = W.find(cfg, sorted({k[1] for k, *_ in ask if k[0] == "games"}), sorted({k[1] for k, *_ in ask if k[0] == "combine"})); tr = {(t["data"], t["id"]): t for t in tracking(cfg, u, r)}
    with Pool(min(6, len(ask))) as pool: P = pool.map(w_record, [(tr[k], m, W.label(tr[k]), t) for k, m, t in ask])
    f = Path(a.out or ("viewer_mine.html" if a.plays else "viewer.html")); f = f if f.is_absolute() else od / f; print(build(P, f), len(P), "plays,", round(f.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
