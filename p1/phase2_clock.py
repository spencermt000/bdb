"""Phase 2, A4: how much of the frame row is only time since the snap, position and side.    .venv/bin/python -m p1.phase2_clock     -> out/reports/phase2/A4"""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import speedshared as H, together4 as T4
from .common import load_config, out_dir
from .phase2_rows import DRAWS, LAYERS, POSITIONS, SEED, SETS, SIDES, Rows

LEAN = (5., 20., 100., 500., 2500.)
KERNEL = np.ones(5) / 5


def tables(v, cell, fold, C):
    """Sum and count per cell and fold. v without blanks."""
    k = cell * 5 + fold; return np.bincount(k, v, C * 5).reshape(C, 5), np.bincount(k, minlength=C * 5).reshape(C, 5).astype(float)


def smooth(S): return np.apply_along_axis(lambda q: np.convolve(q, KERNEL, "same"), -1, S)


def clock(S, N, lean):
    """S, N: groups x frames of the learning players. -> prediction per group and frame: his own frame, leaning on 5 frames, leaning on all times."""
    a = S.sum(1, keepdims=True) / np.maximum(N.sum(1, keepdims=True), 1e-9); p = (smooth(S) + 20 * a) / (smooth(N) + 20); return (S + lean * p) / (N + lean)


def predict(v, group, frame, fold, G, F, label=None, L=0):
    """Predictions for unseen players: time and group; with a label too if given; the group's average alone. The leans are picked on the next fold, learning from the other three."""
    S, N = tables(v, group * F + frame, fold, G * F); S, N = S.reshape(G, F, 5), N.reshape(G, F, 5); out, plain, more = np.zeros(len(v)), np.zeros(len(v)), np.zeros(len(v))
    if label is not None: SL, NL = tables(v, (group * L + label) * F + frame, fold, G * L * F); SL, NL = SL.reshape(G * L, F, 5), NL.reshape(G * L, F, 5); gl = group * L + label
    for f in range(5):
        i, t = fold == f, fold == (f + 1) % 5; tr = [k for k in range(5) if k not in (f, (f + 1) % 5)]; al = [k for k in range(5) if k != f]; err = lambda p: ((v[t] - p) ** 2).mean() if t.any() else 0.
        s, n = S[:, :, tr].sum(2), N[:, :, tr].sum(2); best = min(LEAN, key=lambda l: err(clock(s, n, l)[group[t], frame[t]])); P = clock(S[:, :, al].sum(2), N[:, :, al].sum(2), best); out[i] = P[group[i], frame[i]]; plain[i] = (S[:, :, al].sum((1, 2)) / np.maximum(N[:, :, al].sum((1, 2)), 1))[group[i]]
        if label is not None:
            q = np.repeat(clock(s, n, best), L, 0); a, b = SL[:, :, tr].sum(2), NL[:, :, tr].sum(2); w = lambda a, b, q, l: (smooth(a) + l * q) / (smooth(b) + l); l1 = min(LEAN, key=lambda l: err(w(a, b, q, l)[gl[t], frame[t]])); more[i] = w(SL[:, :, al].sum(2), NL[:, :, al].sum(2), np.repeat(P, L, 0), l1)[gl[i], frame[i]]
    return out, plain, more


def explained(v, w, player, fold, preds, D):
    """Share of the spread explained, per prediction: the value and its 95% range over redraws of players."""
    m = np.zeros(len(v))
    for f in range(5): t = fold != f; m[~t] = np.average(v[t], weights=w[t]) if t.any() else 0
    T = D @ np.bincount(player, w * (v - m) ** 2, D.shape[1]); O = []
    for p in preds: r = 100 * (1 - (D @ np.bincount(player, w * (v - p) ** 2, D.shape[1])) / np.maximum(T, 1e-300)); O.append((r[0], *np.quantile(r[1:], (.025, .975))))
    return O


def one(R, c, m, label):
    """One column in one set of frames."""
    v = R.V[c].astype(float); m = m & np.isfinite(v); Z = R.Z; v = v[m]; side = (Z.data.to_numpy()[m] == "combine").astype(int); po = Z.position.to_numpy()[m]; pn = np.searchsorted(POSITIONS, po); fr = Z.frame.to_numpy(int)[m]; fold = Z.fold.to_numpy()[m]; G, F = 12, int(fr.max()) + 1; g = side * 6 + pn; o = {"column": c, "used": int(m.sum())}
    if v.std() < 1e-9: return None
    p, pl, _ = predict(v, g, fr, fold, G, F); up, who = np.unique(Z.player.to_numpy()[m], return_inverse=True); pos = po[np.unique(who, return_index=True)[1]]; D = T4.redraws(pos, DRAWS, SEED); w = H.weights(po, side)
    for n, q in (("both", np.ones(len(v), bool)), ("games", side == 0), ("combine", side == 1)):
        if not q.any() or v[q].std() < 1e-9: o |= {f"explained, {n}, %": np.nan, f"low, {n}": np.nan, f"high, {n}": np.nan, f"position alone, {n}, %": np.nan}; continue
        a, b = explained(v[q], w[q], who[q], fold[q], (p[q], pl[q]), D); o |= {f"explained, {n}, %": a[0], f"low, {n}": a[1], f"high, {n}": a[2], f"position alone, {n}, %": b[0]}
    for n, s, names in (("route", 0, "route"), ("drill", 1, "drill")):
        l = label[names][m]; q = (side == s) & (l != "")
        if q.sum() < 1000 or v[q].std() < 1e-9: continue
        u, li = np.unique(l[q], return_inverse=True); a, _, b = predict(v[q], g[q], fr[q], fold[q], G, F, li, len(u)); x, y = explained(v[q], w[q], who[q], fold[q], (a, b), D); o |= {f"time and position, {n} frames, %": x[0], f"with {n}, %": y[0], f"with {n}, low": y[1], f"with {n}, high": y[2]}
    return o


def main():
    t0 = time.time(); od = out_dir(load_config(), "reports", "phase2", "A4"); R = Rows(); label = {n: R.Z[n].to_numpy(str) for n in ("route", "drill")}; print(f"{time.time() - t0:.0f} s  {len(R.Z):,} frames, {len(R.V)} columns", flush=True); jobs = [(c, s) for s in SETS for c in R.V]
    with ThreadPoolExecutor(10) as ex: O = list(ex.map(lambda j: (lambda o: None if o is None else {"frames": j[1], **o})(one(R, j[0], R.used(j[1]), label)), jobs))
    C = pd.DataFrame([o for o in O if o]); own = {}
    for f, B in R.blocks.items():
        for b, cs in B.items():
            for c in cs: own.setdefault(c, []).append((f, b))
    C.insert(1, "block", C.column.map(lambda c: own[c][0][1] if c in own else "path, not in the distance")); C.insert(2, "in", C.column.map(lambda c: " and ".join(f for f, _ in own[c]) if c in own else "saved beside it")); C["flag, games"] = (C["explained, both, %"] > 50) | (C["explained, games, %"] > 50); C["flag, combine"] = (C["explained, both, %"] > 50) | (C["explained, combine, %"] > 50); C.to_csv(od / "columns.csv", index=False)
    N = [c for c in C if c.startswith(("explained", "position alone", "time and position", "with ")) and c.endswith("%")]; E = []
    for s in SETS:
        q = C[C.frames == s].set_index("column")
        for f, B in R.blocks.items():
            for b, cs in {**B, **({"whole row": sum(B.values(), [])} if len(B) > 1 else {})}.items():
                k = [c for c in cs if c in q.index]; w = np.array([R.scale[f][c]["weight"] ** 2 for c in k]); x = q.loc[k, N].to_numpy(float); ok = np.isfinite(x); W = ok * w[:, None]; E.append({"frames": s, "row": f, "block": b, "columns": len(k), "flagged, games": int(q.loc[k, "flag, games"].sum()), "flagged, combine": int(q.loc[k, "flag, combine"].sum()), **dict(zip(N, (W * np.nan_to_num(x)).sum(0) / np.maximum(W.sum(0), 1e-12)))})
    E = pd.DataFrame(E); E.to_csv(od / "blocks.csv", index=False); print(f"{time.time() - t0:.0f} s  done"); print(E.round(1).to_string()); print(C[C["flag, games"] | C["flag, combine"]].round(1).to_string())


if __name__ == "__main__":
    main()
