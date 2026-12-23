"""Speed layer: the rises and falls tracking wobble makes by itself, and what lines they give for way 3 (LOG.md, 2026-12-22). Nothing is chosen here.

    .venv/bin/python -m p1.speedline_run          -> out/reports/speed/line/
"""
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from . import cutnoise, data, dip as DIP, speedcut as C, speedline as Q  # noqa: E402
from .common import load_config, out_dir  # noqa: E402
from .fixedlen import assert_dev  # noqa: E402
from .fixedlen_an import group_weights, wquantile  # noqa: E402
from .speed import speed_accel  # noqa: E402
from .speed_explore import BLUE, INK, INK2, ORANGE, POS, name, pick, plt, save  # noqa: E402
from .speedhold_run import md  # noqa: E402

SIX = POS[:6]
TARGETS, BOOT, MULTS, PLAY_S = (.10, .05, .01), 500, np.round(np.arange(0, 1.01, .1), 1), 5.6
UNIT = ("yd/s", "% of his max")
TOPS = ([0, 4, 6, 8, 99], ["under 4", "4 to 6", "6 to 8", "over 8"])
SPEEDS = ([-1, 1, 2, 4, 6, 8, 99], ["under 1", "1 to 2", "2 to 4", "4 to 6", "6 to 8", "over 8"])
CLIMB, NEAR = "sprints: climb", "sprints: near the top"
COLORS = ("#1baf7a", "#eda100", "#2a78d6", "#0d366b", "#e87ba4", "#e34948", "#4a3aa7", "#8a6a2f")
f1, f2 = (lambda v: f"{v:.1f}"), (lambda v: f"{v:.2f}")


def _init(nm, mults):
    global NM, LEVELS
    NM, LEVELS = nm, mults


def both(s, known):
    """Cuts and fake cuts at every line, both units -> (2 units, cuts / fake, lines)."""
    return np.array([Q.count(s, known, Q.YARDS), Q.count(s, known, Q.SHARES / 100 * s.max())], np.int32)


def w_still(a):
    """Biggest rise or fall of a set player, and of a perfectly still player with the noise model, same frames."""
    uid, k, x, y = a; p = Q.still_part(x, y, k)
    if p is None:
        return None
    sl = slice(*p); f = lambda X, Y: max(Q.biggest(speed_accel(X, Y)[0][sl])); s = speed_accel(x, y)[0]; m = len(x[k <= 0]) + 2; z = np.zeros(m); raw = Q.turns_moves(s[sl], np.zeros(p[1] - p[0]))[2]
    return uid, p[1] - p[0], f(x, y), s[sl].mean(), s[k >= 0].max(), np.abs(raw).tolist(), [f(*Q.noisy(z, z, NM, v, [20261224, uid])) for v in MULTS]


def w_sprint(a):
    rid, x, y = a; s = speed_accel(x, y)[0]; n = len(s); up = np.arange(n) * 1e3; made = Q.rebuild(x, y, s, Q.rising(s)); sim = [speed_accel(*Q.noisy(*made, NM, v, [20261224, rid], Q.GRID))[0] for v in MULTS]; out = []
    for p in Q.sprint_parts(x, y, s):
        if p is None:
            out.append(None); continue
        sl = slice(*p); z = s[sl]; b, e, d, real = Q.turns_moves(z, up[sl]); c = np.array([Q.count(z, up[sl], Q.YARDS), Q.count(z, up[sl], Q.SHARES / 100 * s.max())], np.int32); out.append((p[1] - p[0], c, Q.biggest(z)[0], [Q.biggest(v[sl])[0] for v in sim], np.c_[np.abs(d), (z[b] + z[e]) / 2][~real]))
    return rid, s.max(), out


def w_play(a):
    """A real play: cuts at every line, every rise and fall. Then the made plays."""
    uid, k, x, y = a; q = k >= 0; s = speed_accel(x, y)[0]; v = s[q]; z = np.zeros(len(v)); real = both(v, z)[:, 0]; moves = np.abs(Q.turns_moves(v, z)[2]); made = []
    for large in Q.LARGE:
        new = s.copy(); new[q], cuts = Q.flatten(v, large); X, Y = Q.rebuild(x, y, s, new); known = new[q]
        calm = speed_accel(*Q.noisy(X, Y, NM, 0.0, [20261224, uid]))[0][q]
        for m in LEVELS:
            w = speed_accel(*Q.noisy(X, Y, NM, m, [20261224, uid]))[0][q]; 
            for ref in (known, calm):                                # all fakes, then only what the noise adds
                b, e, d, ok = Q.turns_moves(w, ref); f = ~ok; n = both(w, ref); made.append((n[:, 1], np.c_[np.abs(d), (known[b] + known[e]) / 2][f].astype(np.float32), w.max(), len(cuts), np.abs(w - known)[2:-2].mean() if len(w) > 4 else 0))
    return uid, real, moves.astype(np.float32), made


# ---------------------------------------------------------------- numbers
class Set:
    """One source: a row per stretch or play, with its fake cuts at each line."""

    def __init__(self, label, fakes, g, player, seconds, top, whole):
        self.label, self.g, self.top, self.whole = label, g, top, whole; self.F = np.asarray(fakes); self.sec = seconds; self.six = [np.flatnonzero(g == p) for p in SIX]; self.player = player

    def table(self, u, sub=None):
        """Per position: (players, plays with a fake cut at each line), and plays, fake cuts, seconds."""
        out = []
        for i in self.six:
            i = i if sub is None else i[sub[i]]
            if not len(i):
                continue
            p = pd.factorize(self.player[i])[0]; n = p.max() + 1; f = self.F[i, u]; add = lambda v: np.stack([np.bincount(p, c, n) for c in np.asarray(v, float).T], 1); out.append((add(f > 0), add(f), np.bincount(p, minlength=n).astype(float), np.bincount(p, self.sec[i], n)))
        return out

    def curves(self, u, w=None, sub=None):
        """Share of stretches, share of 5.6 s plays, fake cuts per 5.6 s, at each line; positions equal. w: how often each player is drawn, per position."""
        a, b, c = [], [], []
        for j, (hit, f, n, sec) in enumerate(self.table(u, sub) if sub is not None else self._t(u)):
            v = np.ones(len(n)) if w is None else w[j]; h = v @ hit / (v @ n); a.append(h); b.append(h if self.whole else Q.per_play(h, v @ sec / (v @ n))); c.append(v @ f / (v @ sec) * PLAY_S)
        return np.mean(a, 0), np.mean(b, 0), np.mean(c, 0)

    def _t(self, u):
        self.c = getattr(self, "c", {}); self.c[u] = self.c.get(u) or self.table(u); return self.c[u]

    def lines(self, u):
        """Lines for the targets, with 95% ranges from drawing players again."""
        L = (Q.YARDS, Q.SHARES)[u]; best = [Q.line_at(self.curves(u)[1], L, t) for t in TARGETS]; rng = np.random.default_rng(0); n = [len(t[2]) for t in self._t(u)]; B = []
        for _ in range(BOOT):
            s = self.curves(u, [rng.multinomial(k, np.full(k, 1 / k)) for k in n])[1]; B.append([Q.line_at(s, L, t) for t in TARGETS])
        return best, np.sort(B, 0)[[int(.025 * BOOT), int(.975 * BOOT) - 1]].T


def pos_mean(v, g):
    return float(np.mean([v[g == p].mean() for p in SIX if (g == p).any()]))


def multiple(real, sim, g, player):
    """The share of the noise model whose average equals the real average, with a 95% range. sim: one column per multiple."""
    def at(w):
        r, m = np.mean([[w[g == p] @ real[g == p] / w[g == p].sum()] for p in SIX]), np.mean([w[g == p] @ sim[g == p] / w[g == p].sum() for p in SIX], 0)
        return 0.0 if r <= m[0] else (np.inf if r >= m[-1] else float(np.interp(r, m, MULTS)))
    rng = np.random.default_rng(0); pc = pd.factorize(player)[0]; draws = [at(rng.multinomial(pc.max() + 1, np.full(pc.max() + 1, 1 / (pc.max() + 1)))[pc].astype(float) + 1e-9) for _ in range(BOOT)]
    return at(np.ones(len(real))), np.sort(draws)[[int(.025 * BOOT), int(.975 * BOOT) - 1]]


def quant(v, w, q=(.5, .9, .99)):
    return [float(z) for z in wquantile(np.asarray(v, float), w, q)] if len(v) else [np.nan] * len(q)


def fmt(v, u):
    L = (Q.YARDS, Q.SHARES)[u]; return f"over {L[-1]:g}" if not np.isfinite(v) else (f2(v) if u == 0 else f1(v)) + (" or less" if v <= L[0] else "")


# ---------------------------------------------------------------- drawings
def draw_curves(sets, asked, alone, f):
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5), sharey=True, layout="constrained"); two = ("-", (0, (5, 2)))
    for u in (0, 1):
        L = (Q.YARDS, Q.SHARES)[u]
        for a, (title, group, color, ls) in zip(ax[u], (("sprints, turned into 5.6 s plays", sets, COLORS[:2], ("-", "-")), ("made plays, all fakes (solid: large = 20%, dashed: 40%)", asked, (BLUE, BLUE, ORANGE, ORANGE), two * 2), ("made plays, noise alone (solid: large = 20%, dashed: 40%)", alone, (BLUE, BLUE, "#1baf7a", "#1baf7a", ORANGE, ORANGE), two * 3))):
            for s, c, l in zip(group, color, ls):
                a.plot(L, 100 * s.curves(u)[1], color=c, lw=2.2, ls=l, label=s.label.split(": ")[1])
            for t in TARGETS:
                a.axhline(100 * t, color=INK2, lw=.7)
            if u:
                a.axvline(100 * Q.TODAY, color=INK, lw=1.2, ls=":"); a.text(100 * Q.TODAY, 97, " today, 9.35%", va="top")
            a.set_title(title); a.set_xlabel(f"line, {UNIT[u]}"); a.set_xlim(0, (1.6, 24)[u]); a.set_ylim(0, 100); a.legend(frameon=True, facecolor="white", edgecolor="none", loc="center right")
        ax[u, 0].set_ylabel("5.6 s plays with at least one fake cut, %")
    fig.suptitle("Fake cuts at each line. Thin gray lines: 10, 5 and 1% of plays"); save(fig, f)


def density(v, w, grid, bw=.08):
    h, e = np.histogram(np.log10(v), np.linspace(-5, 2.6, 1521), weights=w); c = (e[1:] + e[:-1]) / 2; return np.array([(h * np.exp(-.5 * ((c - x) / bw) ** 2)).sum() for x in grid]) / (bw * np.sqrt(2 * np.pi)) / h.sum()


def draw_moves(M, T, f):
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.6), layout="constrained"); out = []
    for u in (0, 1):
        x = np.linspace(*((-2.5, 1.1), (-1.4, 2.0))[u], 361); every = []
        for i, g in enumerate(("all six", *SIX)):
            m = M[M.g != "LB"] if i == 0 else M[M.g == g]; v = m["size"].to_numpy() if u == 0 else m.pct.to_numpy(); q = v > 0; w = group_weights(m.g.to_numpy())[q] if i == 0 else np.full(q.sum(), 1 / q.sum()); y = density(v[q], w, x); every.append((g, y))
            top = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > .02 * y.max())) + 1; gaps = [(a + int(y[a:b].argmin()), min(y[a], y[b])) for a, b in zip(top[:-1], top[1:])]; gaps = [z for z in gaps if y[z[0]] < .9 * z[1]]; out.append({"unit": UNIT[u], "position": g, "rises and falls": len(v), "middle": f2(quant(v, np.ones(len(v)), (.5,))[0]), "most common size": f"{10 ** x[y.argmax()]:.2g}", "low points at least 10% deep (height, % of the lower peak)": ", ".join(f"{10 ** x[a]:.2g} ({100 * y[a] / b:.0f}%)" for a, b in gaps) or "none"})
        a = ax[u, 0]; a.plot(10 ** x, every[0][1], color=BLUE, lw=2.4); a.fill_between(10 ** x, every[0][1], color=BLUE, alpha=.12); a.set_title("all six positions"); a.set_ylabel("how common (log scale of size)")
        for j, (g, y) in enumerate(every[1:]):
            ax[u, 1].plot(10 ** x, y, color=COLORS[j], lw=1.8, label=g)
        ax[u, 1].set_title("by position"); ax[u, 1].legend(frameon=False)
        for a in ax[u, :2]:
            a.set_xscale("log"); a.set_xlabel(f"size of the rise or fall, {UNIT[u]}"); a.set_ylim(0, None)
        L = (Q.YARDS, Q.SHARES)[u]
        for j, p in enumerate(SIX):
            c = T[u][p]; ax[u, 2].plot(L, c, color=COLORS[j], lw=1.8, label=p); ax[u, 3].plot(np.sqrt(L[1:] * L[:-1]), -np.diff(c) / np.diff(np.log(L)), color=COLORS[j], lw=1.6)
        ax[u, 2].set_title("cuts per real play at each line"); ax[u, 2].set_xlabel(f"line, {UNIT[u]}"); ax[u, 3].set_title("cuts lost as the line rises (per step on a log scale)"); ax[u, 3].set_xscale("log"); ax[u, 3].set_xlabel(f"line, {UNIT[u]}"); ax[u, 2].set_ylim(0, None); ax[u, 3].set_ylim(0, None)
    if len(out):
        fig.suptitle("All rises and falls in the real plays. A dip between two humps would be a natural line")
    save(fig, f); return pd.DataFrame(out)


def draw_made(rows, f):
    fig, ax = plt.subplots(3, 4, figsize=(18, 10), layout="constrained")
    for a, (title, s, new, w) in zip(ax.ravel(), rows):
        k = np.arange(len(s)); a.plot(k, s, color="#a9a8a2", lw=2); a.plot(k, new, color=BLUE, lw=2); a.plot(k, w, color=ORANGE, lw=1.1); a.set_title(title); a.set_ylim(0, None)
    for a in ax[-1]:
        a.set_xlabel("frames since the snap")
    ax[0, 0].plot([], [], color="#a9a8a2", label="real speed"); ax[0, 0].plot([], [], color=BLUE, label="flattened (known)"); ax[0, 0].plot([], [], color=ORANGE, label="rebuilt, with 1x noise"); ax[0, 0].legend(frameon=True, facecolor="white", edgecolor="none"); save(fig, f)


def draw_plays(pages, f):
    with PdfPages(f) as pdf:
        for n, (g, uid, player, s, rows) in enumerate(pages, 1):
            fig, ax = plt.subplots(1, 2, figsize=(18, 10), sharey=True, layout="constrained"); k = np.arange(len(s)); top = s.max(); step = .07 * top
            for u in (0, 1):
                a = ax[u]; a.plot(k, s, color=BLUE, lw=2.4)
                for q in rows[u][0][2]:
                    a.plot([q, q], [0, s[q]], color=INK2, lw=1, ls=(0, (4, 3)))
                for j, (label, line, cuts) in enumerate(rows[u]):
                    y = -step * (j + 1); a.axhline(y, color="#d5d4cd", lw=1); a.plot(cuts, np.full(len(cuts), y), "o", ms=8, color=INK if j == 0 else ORANGE, mec="white", mew=1); a.text(-.012, y, f"{label}: {line}", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, color=INK if j == 0 else INK2, fontweight="bold" if j == 0 else None)
                a.set_ylim(-step * (len(rows[u]) + .8), top * 1.05); a.set_yticks([t for t in range(0, int(top) + 1)]); a.tick_params(axis="y", labelleft=False, labelright=True); a.set_xlabel("frames since the snap (0.1 s each)"); a.set_title(f"5% lines in {UNIT[u]}")
            ax[1].yaxis.set_label_position("right"); ax[1].set_ylabel("speed, yd/s"); fig.suptitle(f"Page {n}.  {name(g)}, play {uid}, player {player}.  His max: {top:.1f} yd/s.  Dots = cuts, one row per line.  Black and dashed = today's 9.35%"); pdf.savefig(fig); plt.close(fig)


# ---------------------------------------------------------------- run
def main():
    t0 = time.time(); say = lambda s: print(f"{time.time() - t0:5.0f} s  {s}", flush=True); cfg = load_config(); od = out_dir(cfg, "reports", "speed", "line"); rep = cfg["paths"]["out"] / "reports"; nm = cutnoise.noise_model(cfg)
    ids = np.sort(pd.read_parquet(rep / "speed/explore/vectors.parquet", columns=["play"]).play.unique()); U = data.game_units(cfg); U = U[U.unit_id.isin(ids)].set_index("unit_id").reindex(ids); assert len(ids) == 17316 and U.nfl_id.notna().all()
    tr = data.game_trajectories(U.reset_index(), cfg, pre_snap=True); assert_dev(tr); D = data.drill_trajectories(data.drill_reps(cfg, drills=["FORTY_YARD_DASH"]), cfg); assert_dev(D); G = U.pos_group.to_numpy().astype(str); P = pd.factorize(U.nfl_id)[0]; at = {i: j for j, i in enumerate(ids)}; plays = [(t["id"], t["k"], t["x"], t["y"]) for t in tr]
    with Pool(10, initializer=_init, initargs=(nm, ())) as pool:
        st = [r for r in pool.map(w_still, plays, chunksize=200) if r]; sp = pool.map(w_sprint, [(d["id"], d["x"], d["y"]) for d in D], chunksize=20)
    si = np.array([at[r[0]] for r in st]); sg, spl = G[si], P[si]; real, sim, stop = np.array([r[2] for r in st]), np.array([r[6] for r in st]), np.array([r[4] for r in st]); m0, mci = multiple(real, sim, sg, spl); low = float(np.round(m0, 2)); assert np.isfinite(m0); say(f"still: {len(st)}, the model at {low}x")
    levels = (0.0, low, .5, 1.0)
    with Pool(12, initializer=_init, initargs=(nm, levels)) as pool:
        R = pool.map(w_play, plays, chunksize=50)
    assert [r[0] for r in R] == [t[0] for t in plays] and [r[0] for r in R] == ids.tolist(); say("made plays")
    sec = np.array([(t["k"] >= 0).sum() for t in tr]) / 10; vec = pd.read_parquet(rep / "speed/explore/vectors.parquet", columns=["play", "speed"]); s_all = vec.speed.to_numpy(); off = np.r_[np.flatnonzero(np.r_[True, np.diff(vec.play.to_numpy()) != 0]), len(vec)]; top = np.maximum.reduceat(s_all, off[:-1])
    dg = np.array([d["pos_group"] for d in D]); dp = pd.factorize(np.array([d["nfl_id"] for d in D]))[0]; sets, sizes, mult = [], [], {}
    for j, lab in enumerate((CLIMB, NEAR)):
        i = np.array([k for k, r in enumerate(sp) if r[2][j]]); z = [sp[k][2][j] for k in i]; sets.append(Set(lab, [q[1][:, 1] for q in z], dg[i], dp[i], np.array([q[0] for q in z]) / 10, np.array([sp[k][1] for k in i]), False)); mult[lab] = (np.array([q[2] for q in z]), np.array([q[3] for q in z]), dg[i], dp[i]); sizes.append((lab, [q[4] for q in z]))
    made = {}
    for a, large in enumerate(Q.LARGE):
        for b, m in enumerate(levels):
            for c in (0, 1):
                z = [r[3][2 * (a * len(levels) + b) + c] for r in R]; q = Set(f"made plays, {'noise alone' if c else 'all fakes'}: {m:g}x, large {100 * large:.0f}%", [v[0] for v in z], G, P, sec, np.array([v[2] for v in z]), True); q.moves = [v[1] for v in z]; q.off = np.array([v[4] for v in z]); made[large, m, c] = q
    asked, alone = [made[l, m, 0] for m in (.5, 1.0) for l in Q.LARGE], [made[l, m, 1] for m in (.5, low, 1.0) for l in Q.LARGE]; main_ = sets + asked + alone; draw_curves(sets, asked, alone, od / "fake_cuts_by_line.png")
    # ---- sizes of the fakes
    rows = []; w = group_weights(sg); allm = np.concatenate([r[5] for r in st]); wm = np.repeat(w, [len(r[5]) for r in st]); tm = np.repeat(stop, [len(r[5]) for r in st])
    def size_row(lab, v, pct, wv, big, bigp, wb, n):
        a, b, c, d = quant(v, wv), quant(pct, wv), quant(big, wb, (.5, .9, .95, .99)), quant(bigp, wb, (.5, .9, .95, .99)); return {"source": lab, "stretches or plays": n, "fake rises and falls": len(v), "size, yd/s: middle, 90%, 99%": ", ".join(map(f2, a)), "size, % of his max": ", ".join(map(f1, b)), "biggest in each, yd/s: middle, 90%, 95%, 99%": ", ".join(map(f2, c)), "biggest, % of his max": ", ".join(map(f1, d))}
    rows.append(size_row("standing still (0.6 s)", allm, 100 * allm / tm, wm, real, 100 * real / stop, w, len(st)))
    def moves_row(s, mv):
        n = np.array([len(v) for v in mv]); W = group_weights(s.g); v = np.concatenate([z[:, 0] for z in mv]); ww = np.repeat(W, n); tt = np.repeat(s.top, n); last = [(s.F[:, u] > 0) for u in (0, 1)]; hi = [np.where(l.any(1), (Q.YARDS, Q.SHARES)[u][l.shape[1] - 1 - l[:, ::-1].argmax(1)], 0) for u, l in enumerate(last)]; return size_row(s.label, v, 100 * v / tt, ww, hi[0], hi[1], W, len(mv))
    rows += [moves_row(s, mv) for s, (_, mv) in zip(sets, sizes)] + [moves_row(q, q.moves) for q in [made[l, 0.0, 0] for l in Q.LARGE] + asked + alone]
    # ---- does the size depend on speed, his max, position?
    dep = {"speed": [], "his max": [], "position": []}; band = lambda v, B: pd.cut(v, B[0], right=False, labels=B[1]).astype(str)
    for s, mv in [(sets[0], sizes[0][1]), (sets[1], sizes[1][1])] + [(made[.2, m, 1], made[.2, m, 1].moves) for m in (.5, low, 1.0)]:
        n = np.array([len(v) for v in mv]); z = np.concatenate(mv).astype(float); ww = np.repeat(group_weights(s.g), n); tt = np.repeat(s.top, n); gg = np.repeat(s.g, n); keep = gg != "LB"
        for key, lab, order in (("speed", band(z[:, 1], SPEEDS), SPEEDS[1]), ("his max", band(tt, TOPS), TOPS[1]), ("position", gg, SIX)):
            r = {"source": s.label}
            for o in order:
                q = (lab == o) & keep; r[o] = "{:.2f} / {:.2f}, {:.1f}%".format(*quant(z[q, 0], ww[q], (.5, .95)), quant(100 * z[q, 0] / tt[q], ww[q], (.95,))[0]) if q.sum() >= 50 else "-"
            dep[key].append(r)
    r = {k: {"source": "standing still, biggest per play"} for k in ("his max", "position")}
    for key, lab, order in (("his max", band(stop, TOPS), TOPS[1]), ("position", sg, SIX)):
        for o in order:
            q = (lab == o) & (sg != "LB"); r[key][o] = "{:.2f} / {:.2f}, {:.1f}%".format(*quant(real[q], w[q], (.5, .95)), quant(100 * real[q] / stop[q], w[q], (.95,))[0])
        dep[key].insert(0, r[key])
    steady = []
    for s in main_:
        for key, order, lab in (("his max", TOPS[1], band(s.top, TOPS)), ("position", SIX, s.g)):
            v = []
            for u in (0, 1):
                L = (Q.YARDS, Q.SHARES)[u]; v.append([Q.line_at(s.curves(u, sub=lab == o)[1], L, .05) if ((lab == o) & (s.g != "LB")).sum() >= 100 else None for o in order])
            ok = [i for i, z in enumerate(v[0]) if z is not None and np.isfinite(z) and np.isfinite(v[1][i])]; rat = [max(z[i] for i in ok) / min(z[i] for i in ok) if len(ok) > 1 else np.nan for z in v]
            steady.append({"key": key, "source": s.label, **{o: "-" if a is None else f"{fmt(a, 0)} / {fmt(b, 1)}%" for o, a, b in zip(order, *v)}, "highest / lowest: yd/s": "-" if len(ok) < 2 else f2(rat[0]), "highest / lowest: %": "-" if len(ok) < 2 else f2(rat[1])})
    say("sizes")
    # ---- by line, and the lines
    shown = [[.1, .2, .3, .4, .5, .6, .8, 1.0, 1.5], [1, 2, 3, 4, 5, 6, 8, 9.5, 12, 15, 20]]; by = []
    for u in (0, 1):
        k = [int(np.abs((Q.YARDS, Q.SHARES)[u] - v).argmin()) for v in shown[u]]; t = []
        for s in main_:
            _, b, c = s.curves(u); t.append({"source": s.label, **{f"{v:g}": f"{100 * b[i]:.0f}% ({c[i]:.2f})" if 100 * b[i] >= .95 or b[i] == 0 else f"{100 * b[i]:.1f}% ({c[i]:.2f})" for v, i in zip(shown[u], k)}})
        by.append(pd.DataFrame(t))
    pd.concat([pd.DataFrame({"source": s.label, "unit": UNIT[u], "line": (Q.YARDS, Q.SHARES)[u], "share_of_stretches": a, "share_of_plays": b, "fake_cuts_per_5.6s": c}) for s in sets + [q for (_, m, c), q in made.items() if m or not c] for u in (0, 1) for a, b, c in [s.curves(u)]]).to_csv(od / "fake_cuts_by_line.csv", index=False, float_format="%.5f")
    LN = {(i, u): s.lines(u) for i, s in enumerate(main_) for u in (0, 1)}; lt = [{"source": s.label, **{f"{UNIT[u]}, {100 * t:.0f}%": f"{fmt(LN[i, u][0][j], u)} ({fmt(LN[i, u][1][j][0], u)} to {fmt(LN[i, u][1][j][1], u)})" for u in (0, 1) for j, t in enumerate(TARGETS)}} for i, s in enumerate(main_)]; say("lines")
    # ---- real plays at those lines
    cut = lambda u, L: C.cut_all(s_all, off, 2, L / 100) if u else None
    def cuts_at(u, L):
        out = [C.crosses_zero(s_all[a:b], L / 100 if u else L / t) for a, b, t in zip(off[:-1], off[1:], top)]; n = np.array([len(c) for c in out]); return np.concatenate(out) + np.repeat(off[:-1], n), n
    now, nn = cuts_at(1, 100 * Q.TODAY); old = pd.read_parquet(rep / "speed/cuts/segments.parquet", filters=[("level", "==", 2), ("way", "==", C.WAYS[2]), ("last", "==", False)]).sort_values(["play", "segment"]); assert np.array_equal(now, off[np.searchsorted(ids, old.play)] + old.end.to_numpy()), "today's cuts differ from the saved ones"
    ofp = lambda c: np.searchsorted(off, c, "right") - 1; real_t = [[], []]; memo = {}
    def real_row(u, L, lab):
        c, n = memo.setdefault((u, L), cuts_at(u, L)); stay, new = np.isin(now, c), ~np.isin(c, now); per = lambda c_: np.mean([np.isin(ofp(c_), np.flatnonzero(G == p)).sum() / (G == p).sum() for p in SIX]); return {"line from": lab, "line": f"{fmt(L, u)} yd/s" if u == 0 else ("9.35%" if L == 100 * Q.TODAY else f"{L:.1f}%"), **{p + (" (2 players)" if p == "LB" else ""): f2(n[G == p].mean()) for p in POS}, "all six": f2(pos_mean(n, G)), "plays with no cuts, %": f1(100 * pos_mean(n == 0, G)), "today's cuts per play that stay": f2(per(now[stay])), "go": f2(per(now[~stay])), "new": f2(per(c[new])), "today's cuts that stay, %": f1(100 * per(now[stay]) / per(now))}
    for u in (0, 1):
        real_t[u].append(real_row(1, 100 * Q.TODAY, "today"))
        for i, s in enumerate(main_):
            for j, t in enumerate(TARGETS):
                L = LN[i, u][0][j]
                if np.isfinite(L) and not (j and L == LN[i, u][0][j - 1]):
                    t = [100 * z for z, l in zip(TARGETS, LN[i, u][0]) if l == L]; real_t[u].append(real_row(u, L, f"{s.label}, {', '.join(f'{z:.0f}' for z in t)}%"))
    pd.concat([pd.DataFrame(t).assign(unit=UNIT[u]) for u, t in enumerate(real_t)]).to_csv(od / "real_plays_at_each_line.csv", index=False); say("real plays")
    # ---- all rises and falls, no line
    mv = [r[2] for r in R]; n = np.array([len(v) for v in mv]); M = pd.DataFrame({"size": np.concatenate(mv).astype(float), "g": np.repeat(G, n), "player": np.repeat(P, n), "top": np.repeat(top, n)}); M["pct"] = 100 * M["size"] / M.top; RC = np.stack([r[1] for r in R]); T = [{p: RC[G == p, u].mean(0) for p in SIX} for u in (0, 1)]; hump = draw_moves(M, T, od / "all_rises_and_falls.png"); tab = DIP.null_table(); rng = np.random.default_rng(0); pv = []
    for u, c in enumerate(("size", "pct")):
        for p in SIX:
            z = M[(M.g == p) & (M[c] > 0)]; v = np.log10(z[c].to_numpy()); pv.append(float(DIP.pvalue(DIP.dip(v), DIP.n_eff(v, z.player.to_numpy(), rng), tab)))
    hump["dip test p"] = [x for u in (0, 1) for x in ["-", *(f"{v:.2g}" for v in pv[6 * u:6 * u + 6])]]; hump["per play"] = [f1(n[G != "LB"].mean()) if g == "all six" else f1(n[G == g].mean()) for g in hump.position]
    # ---- drawings
    pk = {g: v[:3] for g, v in pick(U.reset_index(), np.random.default_rng(0)).items()}; pages = []; short = {CLIMB: "sprints, climb", NEAR: "sprints, near the top"}
    for g, v in pk.items():
        for i in v:
            j = at[i]; s = s_all[off[j]:off[j + 1]]; rr = [[("today", "9.35%", C.crosses_zero(s, Q.TODAY))] for _ in (0, 1)]
            for u in (0, 1):
                for k, q in enumerate(main_):
                    L = LN[k, u][0][1]; rr[u].append((short.get(q.label, q.label.replace("made plays, ", "")), fmt(L, u) + ("" if u == 0 else "%"), C.crosses_zero(s, L / 100 if u else L / s.max()) if np.isfinite(L) else np.zeros(0, int)))
            pages.append((g, i, U.nfl_id.iloc[j], s, rr))
    draw_plays(pages, od / "plays.pdf"); ex = []
    for g in SIX:
        for large in Q.LARGE:
            _, k, x, y = plays[at[pk[g][0]]]; q = k >= 0; s = speed_accel(x, y)[0]; new = s.copy(); new[q] = Q.flatten(s[q], large)[0]; ex.append((f"{g}, play {pk[g][0]}, large = {100 * large:.0f}%", s[q], new[q], speed_accel(*Q.noisy(*Q.rebuild(x, y, s, new), nm, 1.0, [20261224, pk[g][0]]))[0][q]))
    draw_made(ex, od / "made_plays.png"); say("drawings")
    # ---- report
    mr = [{"source": "standing still: biggest rise or fall", "real average, yd/s": f"{pos_mean(real, sg):.3f}", **{f"model at {v:g}x": f"{pos_mean(sim[:, i], sg):.3f}" for i, v in enumerate(MULTS) if v in (0, .1, .2, .3, .5, 1)}, "multiple that matches (95%)": f"{m0:.2f} ({mci[0]:.2f} to {mci[1]:.2f})"}]; bypos = {"position": "multiple"}; tail = {"position": "95% point of the biggest, real, yd/s"}; mod = {"position": f"the same, model at {MULTS[round(10 * low)]:g}x"}
    for p in SIX:
        i = sg == p; h = float(np.interp(real[i].mean(), sim[i].mean(0), MULTS)); bypos[p] = f2(h) if real[i].mean() < sim[i, -1].mean() else "over 1"; tail[p], mod[p] = f2(np.quantile(real[i], .95)), f2(np.quantile(sim[i, round(10 * low)], .95))
    for lab in (CLIMB, NEAR):
        a, b, g_, p_ = mult[lab]; m, ci = multiple(a, b, g_, p_); mr.append({"source": f"{lab}: biggest fall", "real average, yd/s": f"{pos_mean(a, g_):.3f}", **{f"model at {v:g}x": f"{pos_mean(b[:, i], g_):.3f}" for i, v in enumerate(MULTS) if v in (0, .1, .2, .3, .5, 1)}, "multiple that matches (95%)": f"{'over 1' if not np.isfinite(m) else f2(m)} ({f2(ci[0])} to {'over 1' if not np.isfinite(ci[1]) else f2(ci[1])})"})
    cnt = pd.DataFrame([{"source": "standing still", **{p: int((sg == p).sum()) for p in POS}, "players": len(np.unique(spl)), "average length, s": f1(np.mean([r[1] for r in st]) / 10)}] + [{"source": s.label, **{p: int((s.g == p).sum()) for p in POS}, "players": len(np.unique(s.player)), "average length, s": f1(s.sec.mean())} for s in sets] + [{"source": "made plays (each version)", **{p: int((G == p).sum()) for p in POS}, "players": len(np.unique(P)), "average length, s": f1(sec.mean())}])
    chk = pd.DataFrame([{"made plays": s.label.replace("made plays, all fakes: ", ""), "average distance from the known speed, yd/s": f"{pos_mean(s.off, s.g):.3f}", "plays with a fake cut at 0.1 yd/s, %": f1(100 * s.curves(0)[0][4]), "at 0.3": f1(100 * s.curves(0)[0][14]), "at 0.6": f1(100 * s.curves(0)[0][29])} for (_, _, c), s in made.items() if not c])
    lb = pd.DataFrame([{"source": s.label, "LB plays or stretches": int((s.g == "LB").sum()), **{f"with a fake cut, %: line {v} yd/s": f1(100 * (s.F[s.g == "LB", 0, int(np.abs(Q.YARDS - v).argmin())] > 0).mean()) for v in (.2, .4, .6)}} for s in main_]); st5 = pd.DataFrame(steady)
    D_ = ["# Speed layer: how big is the wobble, and what line does it give?", "", "Way 3 cuts where speed turns, if speed then changes by at least the line. Today's line, 9.35% of his max, came from matching a cut rate. This measures what tracking wobble does by itself. Development players only. No recommendation. Settings: LOG.md, 2026-12-22. No saved cuts or types were changed.", "", SUMMARY, "",
          "## What each source can and can't tell", "", *SOURCES, md(cnt), "", "LB has 2 players in games and is never in the totals.", "",
          "## Which lines give a fake cut in 10, 5 and 1% of plays?", "", "**All fakes** = every extra rise or fall in a made play, as asked. **Noise alone** = only those the noise adds. In brackets: 95% range from drawing players again. Six positions count equally. For sprints, stretches are turned into 5.6 s plays.", "", md(pd.DataFrame(lt)), "", "![Fake cuts by line](fake_cuts_by_line.png)", "",
          "## A range of lines", "", "Share of plays with at least one fake cut, and in brackets fake cuts per 5.6 seconds. Every line: fake_cuts_by_line.csv.", "", *[z for u in (0, 1) for z in (f"**Line in {UNIT[u]}**", "", md(by[u]), "")],
          "## How big are the fake rises and falls?", "", "With no line at all, so most are tiny. The biggest in each stretch or play is what a line has to beat (0 = none). For sprints and made plays it is the highest line that still gives a fake cut.", "", md(pd.DataFrame(rows)), "",
          "## How much of the noise model does the real tracking show?", "", "The average biggest wobble, next to made players with the noise model. For sprints, 0x is what their 1/30-yd grid does alone.", "", md(pd.DataFrame(mr)), "", "Standing still, by position:", "", md(pd.DataFrame([bypos, tail, mod])), "",
          "## Does the size depend on speed, his max or position?", "", "Each cell: middle / 95% point in yd/s, then the 95% point in % of his max. Under 50 fake rises and falls: left empty.", "", *[z for k, h in (("speed", "How fast he is moving, yd/s"), ("his max", "His max on the play, yd/s"), ("position", "Position")) for z in (f"**{h}**", "", md(pd.DataFrame(dep[k])), "")],
          "### Which unit stays steadier?", "", "The 5% line worked out apart for each group (yd/s / % of his max). The closer the last two columns are to 1, the steadier the unit. Under 100 plays: left empty.", "", *[z for k in ("his max", "position") for z in (f"**By {k}**", "", md(st5[st5.key == k].drop(columns="key").dropna(axis=1)), "")],
          "## All rises and falls in the real plays, with no line", "", "Peaks and low points are read from a smoothed curve on a log scale. The dip test asks whether there is more than one hump (a small p means yes).", "", md(hump), "", "![All rises and falls](all_rises_and_falls.png)", "",
          "## Real plays at each line", "", "Cuts per play by position. Stay, go and new are compared with today's cuts, per play, same frame.", "", *[z for u in (0, 1) for z in (f"**Lines in {UNIT[u]}**", "", md(pd.DataFrame(real_t[u])), "")],
          "## Checks", "", "**Made plays.** 0x = rebuilt with no noise added, only positions rounded to 0.01 yd. Fake cuts there come from smoothing around bends, not from tracking.", "", md(chk), "", "![Made plays](made_plays.png)", "", "**LB, apart**", "", md(lb), "", "## Drawings", "", f"[plays.pdf](plays.pdf): 3 random plays per position (the first 3 of the 6 used before). Each source has its own 5% line, so each has its own row of cuts under the curve.", ""]
    (od / "report.md").write_text("\n".join(D_).replace(" or less%", "% or less")); say("done")


SUMMARY = """## What we learned

- **Tracking wobble is small.** The sources that can give a line put the one for a fake cut in 5% of plays between 0.27 and 0.57 yd/s, counting only fakes that noise makes. For a player with a max of 4 yd/s, today's 9.35% is 0.37 yd/s. For one with a max of 9, it is 0.84.
- **yd/s looks like the steadier unit.** Standing still, the size of the biggest wobble (95% point) goes from 0.37 yd/s for slow players (max under 4) to 0.24 for fast ones (over 8), 1.5 times. In % of his max it goes from 12.3 to 2.7%, 4.6 times.
  The made plays say the same (the 5% line varies 1.04 to 1.14 times in yd/s, 2.4 to 3.0 times in %), but that is partly built in: the noise model gives every player the same noise in yards.
- **So one line in % is not equally strict for everyone.** In the made plays with 0.5x noise, the 5% line is about 8 to 10% of his max for players under 4 yd/s and about 3% for those over 8.
- **Today's line, 9.35%,** gives a fake cut in about 1 to 19% of made plays from noise alone. It depends most on how much noise there really is: 1 to 3% of plays at 0.5x, 4 to 8% at 0.73x, 10 to 19% at 1x.
- **The sources disagree on how much noise there is.** Standing still matches 0.73x of the noise model. Near top speed in sprints it is 0.22x. Both are upper limits, because real movement is in them too.
  Standing still runs from 0.38x (WR) to 0.95x (DL). Tracking alone should not depend on position, so part of that is probably players shifting while set.
- **The two choices of "large" disagree when every extra cut counts** (5% line at 0.5x: 0.38 and 0.80 yd/s), **but nearly agree for noise alone** (0.27 and 0.30). Even with no noise, the made plays have fake cuts. Flattening takes a player through sharp bends faster than he ran them, and smoothing then makes a dip. That comes from how the plays are made, not from tracking.
- **There is no natural line in the real plays.** The sizes of all rises and falls form one smooth range, with no dip between small and large, at every position and in both units. The data doesn't pick a line by itself.
- **What a line in yd/s would change:** at 0.38 yd/s (5% line for 0.73x, large = 20%) there are 2.10 cuts per play, against 2.00 today. WRs get more (1.70 against 1.49) and OL fewer (2.18 against 2.31). 98% of today's cuts stay."""
SOURCES = ["- **Standing still can't give a line.** Tracking starts about 1 second before the snap, and about 0.6 s is left after smoothing. That shows the size of the wobble, but not how many 5.6 s plays would get a fake cut. It is used to find how much of the noise model fits, and that amount (0.73x) is one of the noise levels in the made plays.",
           "- **The sprint climb can't give a line either.** While speed climbs fast, wobble almost never turns it around: 0.5% of 5.6 s plays at 0.1 yd/s. It only shows that wobble makes no cuts while a player clearly speeds up.",
           "- **Sprints near the top can give a line,** but the stretches are about 1.9 s, so shares for 5.6 s plays are worked out as if stretches were independent. The 1/30-yd grid alone makes 0.059 of the 0.078 yd/s average biggest fall. Small real dips, such as strides, are in it too. The 1% line rests on a handful of sprints.",
           "- **Made plays can give a line,** but only as good as the noise model, which was made from still players in the same games. So they are not independent of standing still. An earlier check found the model too strong for sideways wobble at high speed.", ""]

if __name__ == "__main__":
    main()
