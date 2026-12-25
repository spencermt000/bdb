"""Phase 1 check, step 0: the shared setup (CLAUDE_phase1_check.md section 3, LOG.md 2026-12-24). Plays, pieces, noisy copies, and the rules for time, chance and ranges that steps 1 to 8 read. The v1.0 layers are only read.

    .venv/bin/python -m p1.check1_setup sample FOLDER    every 40th play, written to FOLDER
    .venv/bin/python -m p1.check1_setup                  -> out/reports/phase1_check/setup/

Frame = frames since the snap (combine: since the rep's first frame), 10 per second."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import cutnoise as N, fixed4seq as Q, layer4v1 as L4, pieces as P, speedshared as H, together as G, together4 as T4, turnv1 as V
from .common import load_config, out_dir
from .phase2_agree import corners
from .preprocess import smooth
from .splits import load_splits
from .together_run import allowed, check, tracking

SEED, LEVELS = 20261226, {"05": .5, "1": 1.}                # noisy copies: columns x_05, y_05, x_1, y_1
WITHIN, GROUPS, SHARE, FEW, TINY, DRAWS = .2, 18, .8, 5, 10, 1000
LAYERS = ("path", "speed", "angle", "layer 4")
ROWS = (*LAYERS, "average speed", "direction")              # length is a column of path, speed and angle
KEY = ["data", "id"]


def where():
    if "sample" in sys.argv: d = Path(sys.argv[sys.argv.index("sample") + 1]); d.mkdir(parents=True, exist_ok=True); return d, True
    return out_dir(load_config(), "reports", "phase1_check", "setup"), False


# ================================================================ for steps 1 to 8
def load(*what):
    """Any of "plays", "pieces", "noisy", "others"."""
    d = out_dir(load_config(), "reports", "phase1_check", "setup"); z = [pd.read_parquet(d / f"{w}.parquet") for w in what]; return z[0] if len(z) == 1 else z


def came_back(a, b, within=WITHIN):
    """Cuts a (frames) and the cuts b of the changed play, one to one, closest first, at most `within` seconds apart. -> for every a: which b (-1 = gone), seconds moved (+ = later, blank if gone)."""
    a, b = np.asarray(a, float), np.asarray(b, float); j = P.pair(a, b, within * 10) if len(a) and len(b) else np.full(len(a), -1); s = np.full(len(a), np.nan); q = j >= 0; s[q] = (b[j[q]] - a[q]) / 10; return j, s


def others(D, moment, tested=None, rows=None, who=True):
    """Other players' plays to compare with, for the main chance.

    D: plays (data, player, position, drill, frames). moment: seconds since the start, one number or one per row asked. tested: "drill" or "position" is then not held the same. rows: positions in D that are asked (default all).
    Same side, same position, combine also the same drill, nearly the same length (the shorter has 80% of the longer), and still running at that moment.
    -> list of positions in D (None without who), how many there are, fewer than FEW. A play that has itself ended by then has none."""
    assert tested in (None, "drill", "position"); rows = np.arange(len(D)) if rows is None else np.asarray(rows); f = np.broadcast_to(np.rint(np.asarray(moment, float) * 10).astype(int), len(rows)); n, pl = D.frames.to_numpy(), D.player.to_numpy(); g = D.data.astype(str)
    if tested != "position": g = g + "|" + D.position.astype(str)
    if tested != "drill": g = g + "|" + D.drill.astype(str)
    g = pd.factorize(g)[0]; order = np.lexsort((n, g)); edge = np.r_[0, np.cumsum(np.bincount(g))]; no = np.array([n[order[a:b]] for a, b in zip(edge[:-1], edge[1:])], dtype=object) if len(edge) > 2 else [n[order]]; W, m = [], np.zeros(len(rows), int)
    for k, (i, t) in enumerate(zip(rows, f)):
        z, a = no[g[i]], edge[g[i]]; w = order[:0]
        if n[i] > t: lo = max(np.searchsorted(z, SHARE * n[i] - 1e-9), np.searchsorted(z, t, "right")); hi = np.searchsorted(z, n[i] / SHARE + 1e-9, "right"); w = order[a + lo:a + max(hi, lo)]; w = w[pl[w] != pl[i]]
        m[k] = len(w)
        if who: W.append(w)
    return (W if who else None), m, m < FEW


def gain(real, luck):
    """Share of the possible gain over luck. Both in %. -> %."""
    real, luck = np.asarray(real, float), np.asarray(luck, float); return 100 * (real - luck) / (100 - luck)


def ranges(v, player, position, draws=DRAWS, seed=SEED, every=False):
    """v: rows x columns. Players the same inside positions, positions the same, LB out. Put differences in their own column: every column uses the same redraws. -> value, low, high per column (or every redraw, the first row = as it is)."""
    v = np.asarray(v, float); v = v[:, None] if v.ndim == 1 else v; player, position = np.asarray(player), np.asarray(position, str); q = position != "LB"; u, first, i = np.unique(player[q], return_index=True, return_inverse=True); pos = position[q][first]; Z = T4.over_positions(T4.per_player(v[q], i, len(u)), pos, T4.redraws(pos, draws, seed)); return Z if every else np.stack([Z[0], *np.nanquantile(Z[1:], (.025, .975), 0)])


def noisy_copy(x, y, nm, level, data, i):
    """One play with tracking noise. The same draw at every level, so 1x is the wobble of 0.5x twice as large."""
    return N.add_tracking_noise(x, y, nm, level, np.random.default_rng([SEED, int(data == "combine"), int(i)]))


# ================================================================ making it
def cut_all(k, x, y, left, defense):
    """One play through the four layers. -> path layer, its types and mirrored, speed borders and types, angle pieces, layer 4 pieces, frames."""
    L = G.path_layer(k, x, y, G.settled()[0]); t, flip = G.path_types(L); s, a, e = G.speed_layer(k, x, y); return L, t, flip, e, G.speed_types(s, a, e), V.cut_and_type(k, x, y, left, defense), L4.cut_and_type(k, x, y, left, defense), len(s)


def w_play(a):
    t, nm, B, try_noise = a; k, x, y = t["k"], t["x"], t["y"]; key = {"data": t["data"], "id": t["id"]}; L, pt, flip, e, st, A, F, n = cut_all(k, x, y, t["left"], t["defense"]); assert len(L["yards"]) == n; O = []; m = len(pt); no = lambda j: np.full(j, np.nan)
    row = lambda layer, first, last, ty, length, unit, fin, value, corner=None: O.append(pd.DataFrame({"layer": layer, "piece": np.arange(1, len(ty) + 1), "first_frame": first, "last_frame": last, "type": ty, "length": length, "unit": unit, "finished": fin, "value": value, "corner_frame": no(len(ty)) if corner is None else corner}))
    open_end = lambda j: np.arange(j) < j - 1
    if m: row("path", L["frame"][:-1], L["frame"][1:], pt, np.diff(L["at"]), "yd", open_end(m), no(m), np.r_[corners(L)[0], np.nan])
    row("speed", e[:-1], e[1:], st, np.diff(e), "frames", open_end(len(st)), no(len(st))); a_, b_ = A.first_frame.to_numpy(), A.last_frame.to_numpy()
    if len(A): row("angle", a_, b_, A.type, b_ - a_, "frames", ~A.cut_off_by_the_end.to_numpy(), no(len(A)))
    a_, b_, c, j = F.first_frame, F.last_frame, L4.COLUMNS[t["left"] is not None], len(F)
    if j: row("layer 4", a_, b_, F.type, no(j), "", True, no(j)); row("average speed", a_, b_, np.digitize(F.average_speed, B) + 1, no(j), "", True, F.average_speed.to_numpy()); row("direction", a_, b_, F[c[1]], no(j), "", True, F[c[0]].to_numpy())
    Z = {f"{w}_{l}": v for l, q in LEVELS.items() for w, v in zip("xy", noisy_copy(x, y, nm, q, t["data"], t["id"]))}; bad = 0
    if try_noise:
        for l in LEVELS:
            z = cut_all(k, Z[f"x_{l}"], Z[f"y_{l}"], t["left"], t["defense"]); bad += z[-1] != n or not len(z[4])
    old = {"path": pd.DataFrame({"i0": L["e"][:-1], "i1": L["e"][1:], "type": pt}).assign(**key), "speed": pd.DataFrame({"i0": e[:-1], "i1": e[1:], "type": st}).assign(**key), "angle": A[["first_frame", "last_frame", "type"]].assign(**key)}
    return pd.concat(O, ignore_index=True).assign(**key), pd.DataFrame({"k": k, "x": x, "y": y, **Z}).assign(**key), {**key, "frames": n}, old, F.assign(**key), bad


def plays_table(cfg, u, r, frames):
    c = ["data", "id", "player", "position", "fold", "game_id", "play_id", "throw_frame", "route", "coverage", "drill", "draft_year"]; txt = lambda s, q: s.where(q & s.notna(), "").astype(str); pos = u.pos_group
    g = pd.DataFrame({"data": "games", "id": u.unit_id, "player": u.nfl_id, "position": pos, "fold": u.split, "game_id": u.game_id, "play_id": u.play_id, "throw_frame": (u.pass_fi - u.snap_fi).astype(float), "route": txt(u.route_ran, pos.isin(["WR", "TE"])), "coverage": txt(u.coverage_assignment_at_snap, pos == "DB"), "drill": "", "draft_year": 0})
    d = pd.DataFrame({"data": "combine", "id": r.rep_id, "player": r.nfl_id, "position": r.pos_group, "fold": r.split, "game_id": 0, "play_id": 0, "throw_frame": np.nan, "route": "", "coverage": "", "drill": r.drill, "draft_year": r.draft_year}); D = pd.concat([g[c], d[c]], ignore_index=True).merge(frames, on=KEY, validate="1:1")
    D["fold"] = D.fold.str.removeprefix("fold").astype(int); D["is_LB"] = D.position == "LB"; D["years"] = np.where(D.data == "games", "games", np.where(D.draft_year == 2025, "combine 2025", "combine 2023-24")); return D


def tiny_types(cfg):
    """Types with under 10 players, as saved with each layer."""
    r = cfg["paths"]["out"] / "reports"; return {"path": (z := pd.read_csv(r / "path/step5/all_types.csv")).type[z.players < TINY], "speed": (z := pd.read_csv(r / "speed/types_shared/types_plain.csv")).type[z.players < TINY], "angle": (z := pd.read_csv(r / "angle/v1_final/types.csv")).type[z.players < TINY], "layer 4": (z := pd.read_csv(r / "layers/fixed4_v1_final/types.csv")).type[z.players < TINY]}


def speed_borders(cfg):
    """The 18 average speed groups: same weight each, positions equal, games and combine half each."""
    z = pd.read_parquet(cfg["paths"]["out"] / "reports/layers/fixed4_v1_final/pieces.parquet", columns=["data", "position", "average_speed", "is_LB"]); z = z[~z.is_LB]; b, mid = Q.equal_groups(z.average_speed.to_numpy(), H.weights(z.position.to_numpy(str), (z.data == "combine").to_numpy(int)), GROUPS); return b, mid


def still_wobble(tr, D):
    """How far still players drift from a straight line: stretches of 2 s or more under 0.5 yd/s, by kind of data."""
    yr = D.set_index(KEY).years; got = {}
    for t in tr:
        z = smooth(t["x"], t["y"]); res = N.still_residuals([{"x": t["x"], "y": t["y"], "s": np.hypot(z[2], z[3])}])
        if res: q = got.setdefault(yr[t["data"], t["id"]], {}).setdefault(t["player"], []); q += res
    O = []; rng = np.random.default_rng(SEED)
    for w, by in sorted(got.items(), key=lambda v: v[0] != "games"):
        S = np.array([[sum((r ** 2).sum() for r in v), sum(map(len, v))] for v in by.values()]); b = rng.multinomial(len(S), np.full(len(S), 1 / len(S)), DRAWS) @ S; lo, hi = np.quantile(np.sqrt(b[:, 0] / b[:, 1]), (.025, .975)); O.append({"data": w, "still stretches": sum(len(v) for v in by.values()) // 2, "players": len(S), "wobble, yd": np.sqrt(S[:, 0].sum() / S[:, 1].sum()), "low": lo, "high": hi})
    return pd.DataFrame(O)


def how_many(D):
    """For every play and second it runs: how many other plays it has."""
    O = []
    for s in range(int(D.frames.max() - 1) // 10 + 1):
        i = np.flatnonzero(D.frames.to_numpy() > 10 * s); _, m, few = others(D, s, rows=i, who=False); O.append(D.iloc[i][[*KEY, "position", "drill"]].assign(second=s, others=m, few=few))
    return pd.concat(O, ignore_index=True)


def others_table(O):
    """By position and drill, at each second."""
    O = O.assign(few=O.few.astype(int)); g = O.groupby(["data", "position", "drill", "second"]); return g.agg(**{"plays": ("others", "size"), "middle": ("others", "median"), "smallest": ("others", "min"), "plays with fewer than 5": ("few", "sum")}).reset_index()


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:5.0f} s  {z}", flush=True); cfg = load_config(); od, sample = where(); C = []; note = lambda n, bad, of, more="": (C.append({"check": n, "wrong": int(bad), "of": int(of), "note": more}), say(f"{'ok ' if not bad else 'BAD'} {n}: {bad:,} of {of:,} {more}"))
    u, r = allowed(cfg); tr = tracking(cfg, u, r); nm = N.noise_model(cfg); say(f"{len(u):,} plays, {len(r):,} reps")
    if sample: tr = tr[::40]
    b, mid = speed_borders(cfg); old = pd.read_csv(cfg["paths"]["out"] / "reports/layers/fixed4_sequences/tables/speed_groups.csv")["from"].to_numpy()[1:]; note("average speed groups: borders other than in fixed4_sequences", (np.abs(b - old) > 1e-6).sum(), len(b)); pd.DataFrame({"group": np.arange(1, GROUPS + 1), "from": np.r_[0, b], "average speed": mid}).to_csv(od / "speed_groups.csv", index=False)
    with Pool(9) as pool: out = pool.map(w_play, [(t, nm, b, sample or i % 40 == 0) for i, t in enumerate(tr)], chunksize=50)
    say("every play cut")
    made = {l: pd.concat([o[3][l] for o in out], ignore_index=True) for l in G.LAYERS}; T = check(cfg, made); say("\n" + T.to_string())
    for z in T.itertuples(index=False): note(f"{z[0]}, {z[1]}: cuts and types made again equal the saved ones", z[6] + (not z[5]) * max(z[3], 1), z[3], f"{z[2]:,} plays")
    F = pd.concat([o[4] for o in out], ignore_index=True); S = pd.read_parquet(cfg["paths"]["out"] / "reports/layers/fixed4_v1_final/pieces.parquet"); S = S.merge(F[KEY].drop_duplicates(), on=KEY).sort_values([*KEY, "piece"]).reset_index(drop=True); F = F.sort_values([*KEY, "piece"]).reset_index(drop=True); same = len(S) == len(F); bad = np.ones(len(F), bool)
    if same:
        bad[:] = False
        for c in F.columns.intersection(S.columns): p, q = F[c], S[c]; bad |= ~np.isclose(p.to_numpy(float, na_value=np.nan), q.to_numpy(float, na_value=np.nan), atol=1e-6, equal_nan=True) if pd.api.types.is_float_dtype(p) else (p.astype(str) != q.astype(str)).to_numpy()
    note("layer 4: pieces, types, direction and features made again equal the saved ones", bad.sum(), len(F), f"{F.drop_duplicates(KEY).shape[0]:,} plays"); note("noisy copies that a layer can't cut", sum(o[5] for o in out), 2 * (len(tr) if sample else len(tr[::40])), "1 play in 40, both levels")
    assert not any(c["wrong"] for c in C), "something differs from the saved layers"
    D = plays_table(cfg, u, r, pd.DataFrame([o[2] for o in out])); X = pd.concat([o[0] for o in out], ignore_index=True); Z = pd.concat([o[1] for o in out], ignore_index=True); X = X.merge(D[[*KEY, "player", "position", "is_LB"]], on=KEY, how="left", validate="m:1"); X["type"] = X.type.astype(int); X["tiny_type"] = False
    for l, t in tiny_types(cfg).items(): X.loc[X.layer == l, "tiny_type"] = X.type[X.layer == l].isin(t)
    X = X[[*KEY, "player", "position", "is_LB", "layer", "piece", "first_frame", "last_frame", "type", "length", "unit", "value", "corner_frame", "finished", "tiny_type"]]
    # who is in it
    sp = load_splits(cfg).set_index("nfl_id").split; mk = pd.read_csv(cfg["paths"]["out"] / "reports/angle/turns/cutting/plays_to_mark.csv").play; note("test players, or players in no split", (sp.reindex(D.player.unique()).fillna("test") == "test").sum(), D.player.nunique()); note("marked plays in plays, pieces or noisy copies", sum(q[q.data == "games"].id.isin(mk).sum() for q in (D, X, Z)), len(mk)); note("LB without the mark", (X.is_LB != (X.position == "LB")).sum(), len(X)); note("plays and noisy copies are not the same plays", len(set(map(tuple, D[KEY].to_numpy())) ^ set(map(tuple, Z[KEY].drop_duplicates().to_numpy()))), len(D))
    # the noise itself
    worst = 0
    for t in tr[::200]:
        q = Z[(Z.id == t["id"]) & (Z.data == t["data"])]
        for l, v in LEVELS.items(): xx, yy = noisy_copy(t["x"], t["y"], nm, v, t["data"], t["id"]); worst += not (np.array_equal(xx, q[f"x_{l}"]) and np.array_equal(yy, q[f"y_{l}"]))
    note("noisy copies made a second time differ", worst, 2 * len(tr[::200])); size = []
    for l, v in LEVELS.items():
        for w, q in Z.groupby("data"): sd = np.sqrt((np.r_[q[f"x_{l}"] - q.x, q[f"y_{l}"] - q.y] ** 2).mean()); size.append({"data": w, "noise": f"{v:g}x", "size, yd": sd, "planned, yd": nm["sd"] * v})
    size = pd.DataFrame(size); note("noise is not the planned size (within 3%)", (np.abs(size["size, yd"] / size["planned, yd"] - 1) > .03).sum(), len(size), ", ".join(f"{a} {b_} {c:.4f}" for a, b_, c in zip(size.data, size.noise, size["size, yd"]))); d = np.r_[Z.x_1 - Z.x - 2 * (Z.x_05 - Z.x), Z.y_1 - Z.y - 2 * (Z.y_05 - Z.y)]; note("1x is not twice 0.5x (beyond rounding)", (np.abs(d) > .0151 + 1e-9).sum(), len(d)); size.to_csv(od / "noise_size.csv", index=False)
    still_wobble(tr, D).to_csv(od / "noise_source.csv", index=False); say("still players")
    O = how_many(D); others_table(O).to_csv(od / "others.csv", index=False); say("other plays counted")
    q = X.assign(side=X.data); cnt = q.groupby(["layer", "side", "position"]).agg(plays=("id", "nunique"), players=("player", "nunique"), pieces=("type", "size"), finished=("finished", "sum"), tiny=("tiny_type", "sum"), types=("type", "nunique")).reset_index(); q = q[~q.is_LB]; a = q.groupby(["layer", "side"]).agg(plays=("id", "nunique"), players=("player", "nunique"), pieces=("type", "size"), finished=("finished", "sum"), tiny=("tiny_type", "sum"), types=("type", "nunique")).reset_index(); a["position"] = "all without LB"; pd.concat([a, cnt]).to_csv(od / "counts.csv", index=False)
    D.to_parquet(od / "plays.parquet", index=False); X.to_parquet(od / "pieces.parquet", index=False); Z[[*KEY, "k", "x", "y", *[f"{w}_{l}" for l in LEVELS for w in "xy"]]].to_parquet(od / "noisy.parquet", index=False); O[[*KEY, "second", "others", "few"]].to_parquet(od / "others.parquet", index=False); pd.DataFrame(C).to_csv(od / "checks.csv", index=False); say("saved"); assert not any(c["wrong"] for c in C), "a check failed"


if __name__ == "__main__":
    main()
