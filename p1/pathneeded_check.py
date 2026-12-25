"""Can the path layer be dropped? Main numbers worked out again with separate, plain code (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.pathneeded_check     -> out/reports/phase1_check/path_needed/checks.csv"""
import math
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .check1_setup import load
from .common import load_config, out_dir
from .phase2_check import facing, smooth_all

PARTS = {"1": "SAL", "2": "SALP", "2 half": "SALp", "3": "SALB", "4": "SL", "5": "SLB", "4 + path": "SLP", "look-back": "B", "layer 4": "L"}
CODE = {"L": "type", "S": "speed", "A": "angle", "P": "path"}


def w_numbers(a):
    """Look-back of one play from raw x and y, window by window, with plain loops."""
    k, x, y, use = a; z = int((k < 0).sum()); S = smooth_all(x, y)[z:]; P = S[:, :2].tolist(); held = facing(smooth_all(x, y), z)[1]; O = []; d = [math.degrees(math.atan2(a, b)) % 360 if math.hypot(a, b) >= 1e-6 else None for a, b in S[:, 2:4].tolist()]; last = next((q for q in d if q is not None), 0.)
    for i, q in enumerate(d): last = d[i] = last if q is None else q                  # exactly still: the last good direction, as in layer 4
    u = [(b - a + 180) % 360 - 180 for a, b in zip(d[:-1], d[1:])]
    for e in range(4, use + 1, 4):
        b = max(0, e - 20); far = sum(math.dist(P[i], P[i + 1]) for i in range(b, e)); O.append((far, math.dist(P[b], P[e]) / far if far > 1e-6 else 1., abs(sum(u[b:e])), any(abs(q) > 179.99 for q in u[b:e]), b < held))
    return O


def distance(z, I, use, player, part, T):
    """Plays x plays: average gap over the pieces both have, piece by piece with arrays."""
    n = z["n"][I]; m = n.max(); pad = lambda v, fill: np.array([np.r_[v[o:o + k], np.full((m - k, *v.shape[1:]), fill)] for o, k in zip(z["off"][I], n)]); S = np.zeros((len(I),) * 2); both = np.minimum.outer(n, n)
    if part == "B": h, X = pad(z["has"], 0), pad(z["X"].astype(float), 0); g = float(z["gapB"][0, 1])
    else: c = pad(z[CODE[part] if part != "d" else "dir"], 0)
    for k in range(m):
        if part == "B": a = np.where(h[:, None, k] & h[None, :, k], np.sqrt(((X[:, None, k] - X[None, :, k]) ** 2).sum(2)), np.where(h[:, None, k] == h[None, :, k], 0, g))
        else: a = T[part][c[:, None, k], c[None, :, k]]
        S += np.where(both > k, a, 0)
    lo, hi = np.minimum.outer(use, use), np.maximum.outer(use, use); ok = (lo >= .8 * hi - 1e-9) & (player[:, None] != player); return np.where(ok, np.round(S / both, 6), np.nan), ok


def score(M, ok, lab, player):
    """Per play: share of (same label, other label) pairs where the same one is closer, every partner player the same, never both from one player. -> per play, blank if not scored."""
    M = M.astype(np.float32); out = np.full(len(M), np.nan)
    for i in range(len(M)):
        q = np.flatnonzero(ok[i]); s, o = q[lab[q] == lab[i]], q[lab[q] != lab[i]]
        if len(q) < 20 or not len(o) or len(np.unique(player[s])) < 5: continue
        ws, wo = (1 / np.unique(player[v], return_inverse=True, return_counts=True)[2][np.unique(player[v], return_inverse=True)[1]] for v in (s, o)); u, v = M[i, s][:, None], M[i, o][None]; W = ws[:, None] * wo * (player[s][:, None] != player[o]); out[i] = (W * ((u < v) + .5 * (u == v))).sum() / W.sum()
    return out


def w_test(a):
    name, z, I, plays, T, share = a; Z = plays.iloc[I]; player, use = Z.player.to_numpy(), Z.use.to_numpy(float); lab = (Z.position if name == "position" else Z.label).to_numpy(str); d = share / share.sum(); G = 45. * np.abs(np.subtract.outer(np.arange(5), np.arange(5))); off_ = np.outer(d, d) * (1 - np.eye(5)); Td = np.full((6, 6), (off_ * G).sum() / off_.sum()); Td[1:, 1:] = G; Td[0, 0] = 0; T = {**T, "d": Td}; D = {}; O = []
    for k in "SALPBd": D[k], ok = distance(z, I, use, player, k, T)
    ave = lambda v: v / np.nanmean(v)
    for row, parts in PARTS.items():
        M = sum((.5 if p == "p" else 1) * ave(D[p.upper()]) for p in parts)
        for w in (0, 1):
            s = score(ave(M) + ave(D["d"]) if w else M, ok, lab, player); q = np.isfinite(s); t = pd.DataFrame({"s": s[q], "p": player[q], "g": Z.position.to_numpy(str)[q]}); v = t.groupby(["g", "p"]).s.mean().groupby("g").mean().mean() if name == "position" else t.groupby("p").s.mean().mean(); O.append((name, row, "with direction" if w else "without direction", 100 * v))
    return O


def main():
    t0 = time.time(); od = out_dir(load_config(), "reports", "phase1_check", "path_needed"); z = dict(np.load(od / "work.npz")); Z = pd.read_parquet(od / "plays.parquet"); R = pd.read_csv(od / "results.csv"); O = []; say = lambda n, bad, of, more="": (O.append({"check": n, "wrong": int(bad), "of": int(of), "note": more}), print(f"{time.time() - t0:4.0f} s  {'ok ' if not bad else 'BAD'} {n}: {bad:,} of {of:,} {more}", flush=True))
    # who is in it
    P = load("plays"); P = P if isinstance(P, pd.DataFrame) else P[0]; key = set(zip(P.data[~P.is_LB], P.id[~P.is_LB])); say("plays that are not development plays, are marked, or LB", sum(k not in key for k in zip(Z.data, Z.id)), len(Z))
    # look-back from raw x and y
    pick = np.random.default_rng(6).choice(len(Z), 400, replace=False); Y = load("noisy"); Y = Y if isinstance(Y, pd.DataFrame) else Y[0]; thr = P.set_index(["data", "id"]).throw_frame; J = []; Y = Y.merge(Z.iloc[pick][["data", "id"]], on=["data", "id"]); Y = {k: v for k, v in Y.groupby(["data", "id"])}
    for i in pick: q = Y[Z.data[i], Z.id[i]]; q = q[q.k <= thr[Z.data[i], Z.id[i]]] if Z.data[i] == "games" else q; J.append((q.k.to_numpy(), q.x.to_numpy(), q.y.to_numpy(), int(Z.use[i])))
    with Pool(9) as pool: mine = pool.map(w_numbers, J, chunksize=10)
    m = np.concatenate([np.array(v).reshape(-1, 5) for v in mine]); r = np.concatenate([np.arange(z["off"][i], z["off"][i] + z["n"][i]) for i in pick]); say("look-back: distance, ratio, net turn from raw x and y", (np.abs(m[:, 0] - z["far"][r]) > 1e-3).sum() + (np.abs(m[:, 1] - z["ratio"][r]) > 1e-3).sum() + ((q := np.abs(m[:, 2] - z["turn"][r]) > .05) & (m[:, 3] == 0)).sum(), 3 * len(r), f"{len(pick)} plays, {int((q & (m[:, 3] == 1)).sum())} ties: an exact half turn, left or right"); c = Z.data.to_numpy()[z["at"][r]]; h = z["has"][r] == 1; print({w: f"{100 * (m[:, 4] == 1)[h & (c == w)].mean():.0f}% of look-backs start while he still stands" for w in ("games", "combine")})
    # the scores
    T = np.load(load_config()["paths"]["out"] / "reports/layers/fixed4_sequences/work/gap_tables.npz"); T = {k: T[v] for k, v in CODE.items()}; POS = ["WR", "TE", "OL", "DL", "EDGE", "DB"]; sh = lambda names: np.bincount(np.concatenate([z["dir"][z["off"][i]:z["off"][i] + z["n"][i]] for t in names for i in z[f"rows|{t}"]]), minlength=6)[1:]; slim = {k: v for k, v in z.items() if "|" not in k}
    with Pool(8) as pool: out = [o for q in pool.imap_unordered(w_test, [(t, slim, z[f"rows|{t}"], Z, T, sh([t] if t not in POS else POS)) for t in ("routes", "position", *POS)]) for o in q]
    N = pd.DataFrame(out, columns=["test", "row", "direction", "mine"]); d = N[N.test.isin(POS)].groupby(["row", "direction"], as_index=False).mine.mean().assign(test="drills"); N = pd.concat([N, d]); q = R[(R.check == "start 0") & (R.label == "all") & (R.how == "strict") & (R.what == "closer")]; M = N.merge(q, on=["test", "row", "direction"])
    for t in ("routes", "drills", "position"): e = M[M.test == t]; g = (e.mine - e.value).abs(); say(f"{t}: same one closer, every row", (g > .02).sum(), len(e), f"largest difference {g.max():.4f} points")
    # the line, read again by hand from the table of differences
    D = pd.read_csv(od / "differences.csv"); D = D[(D.check == "start 0") & (D.label == "all") & (D.how == "strict") & (D.what == "closer")]; D["use"] = ((D.test.isin(["routes", "drills"])) | ((D.test == "position") & (D.direction == "without direction"))); D = D[D.use]; f = lambda a, b: D[(D.a == a) & (D.b == b)]; a = pd.concat([f("2", "1"), f("2 half", "1")]); b = pd.concat([f("3", "2"), f("3", "2 half")]); c = f("3", "1"); V = [len(a) == 10 and (a.high < 1).all(), len(b) == 10 and (b.low > -1).all(), len(c) == 5 and (c.low > 0).any() and not (c.high < 0).any()]; say("the line read again", sum(bool(x) != bool(y) for x, y in zip(V, pd.read_csv(od / "line.csv").passes)), 3)
    s = R[(R.check == "labels shuffled") & (R.label == "all") & (R.what == "closer") & R.test.isin(["routes", "drills", "position"])]; say("shuffled labels: more than 1.5 points from 50%", (s.value.sub(50).abs() > 1.5).sum(), len(s), f"{s.value.min():.1f} to {s.value.max():.1f}%"); b = pd.read_csv(od / "same_as_before.csv"); say("known rows from the earlier reports", (b.difference > .01).sum(), len(b), f"largest difference {b.difference.max():.4f} points")
    pd.DataFrame(O).to_csv(od / "checks.csv", index=False); print("ALL OK" if not any(o["wrong"] for o in O) else "SOMETHING DIFFERS")


if __name__ == "__main__":
    main()
