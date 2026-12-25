"""v3.0 analyses 2: what do fixed windows miss? (CLAUDE_v3.0_analyses.md section 6, LOG.md 2026-12-24.) Run types3_make first. About the reading: both readings use the same trial types.

    .venv/bin/python -m p1.types3_miss            -> out/reports/v3/analyses/2_what_fixed_misses/
    .venv/bin/python -m p1.types3_miss pictures   -> the 12 events

An event = a full window (4 moves) where something sharp is at its largest. Its fixed windows = the one or two that share a move with it."""
from . import speedtypes_run as R0  # noqa: F401  first: it sets the thread limits

import sys
import time

import numpy as np
import pandas as pd

from . import cutnoise, feat3_final as X3, fixed4 as F, together4 as T4, turncut as TC, types3_make as K
from .common import load_config
from .feat3_setup import COL

DRAWS, NEAR, EARLY, SLOW_TURN, HALF_LEFT = 1000, 3, 5, 2., .75
KINDS = {"sharp turn": ("angle", 30.), "hard brake": ("speed", 1.5), "hard speed-up": ("speed", 1.5)}
GROUPS = {"sharp turn": ((30, 60), (60, 90), (90, np.inf)), "hard brake": ((1.5, 2), (2, 2.5), (2.5, np.inf)), "hard speed-up": ((1.5, 2), (2, 2.5), (2.5, np.inf))}
SAVED = K.SAVED; SIDES = ("both", "games", "combine")


# ================================================================ events
def amount(kind, W):
    """How much of this kind each window has, and which way (turns only). Still windows have nothing: their direction is only wobble."""
    v, way = _amount(kind, W); return np.where(W.is_still, 0, v), way


def _amount(kind, W):
    if kind == "sharp turn": return W[COL["20"]].to_numpy(float), np.select([W["19 side"] == "right", W["19 side"] == "left"], [1, -1], 0)
    v = W[COL["9"]].to_numpy(float); return (-v if kind == "hard brake" else v), np.ones(len(v), int)


def moved(v, play, by, blank):
    """v of the window that starts `by` frames later in the same play, `blank` where there is none."""
    j = np.arange(len(v)) + by; ok = (j >= 0) & (j < len(v)); j = np.where(ok, j, 0); return np.where(ok & (play[j] == play), v[j], blank)


def find(v, play, ok, least):
    """Rows of the events: the largest within 3 frames on both sides (the first one if equal), and at least `least`. ok: windows that count."""
    u = np.where(ok, v, -np.inf); q = u >= least
    for s in range(1, NEAR + 1): q &= (u > moved(u, play, -s, -np.inf)) & (u >= moved(u, play, s, -np.inf))
    return np.flatnonzero(q)


def fixed_of(i, first, play):
    """events x 2: rows of the fixed windows that share a move with window i (-1 if there is none), and how many moves they share."""
    off = first[i] % F.M; a = i - off; b = np.where(off > 0, a + F.M, -1); ok = (b >= 0) & (b < len(play)); ok[ok] = play[b[ok]] == play[i[ok]]; return np.c_[a, np.where(ok, b, -1)], np.c_[F.M - off, np.where(ok, off, 0)]


def left(i, C, share, v, way):
    """How much of the full window each fixed window has (0 to 1, 0 if it goes the other way), and the column of the best one (most shared moves if none has any)."""
    s = np.where(C >= 0, np.maximum(v[C], 0) * (way[C] == way[i][:, None]) / v[i][:, None], 0); return s, np.where(s.max(1) > 0, s.argmax(1), share.argmax(1))


def close_types(C, limit):
    """(types + 1) x (types + 1): the same type, or averages within the limit. Type 0 (still) is close to nothing else."""
    D = np.eye(len(C) + 1, dtype=bool); D[1:, 1:] |= F.between(C / np.sqrt(C.shape[1])) <= limit; return D


def lost(t, i, C, best, near):
    """For windows i: is the best fixed window's type another one, not even a close one, is the type in none of the fixed windows, nor a close one? -> n x 4."""
    f, c = t[i], np.where(C >= 0, t[C], -1); b = c[np.arange(len(i)), best]; close = np.where(c >= 0, near[f[:, None], np.maximum(c, 0)], False); return np.c_[b != f, ~near[f, b], (c != f[:, None]).all(1), ~close.any(1)]


LOST = ("other type", "not a close type", "never seen", "nor a close one")


# ================================================================ numbers
class Score:
    """Players the same inside positions, positions the same, games and combine half each, with redraws of players."""

    def __init__(self, W, draws=DRAWS):
        p = K.one_position(W); self.pos = p.to_numpy(str); self.n = len(p); self.D = T4.redraws(self.pos, draws, K.HALF_SEED); self.pl = np.searchsorted(p.index.to_numpy(), W.player.to_numpy()); self.games = (W.data == "games").to_numpy()

    def __call__(self, v, i):
        """v: rows x columns for windows i (blank = left out, a whole row at a time). -> side: value, low, high (3 x columns)."""
        v = np.asarray(v, float); out = {}; Z = {}
        for s, m in (("games", self.games[i]), ("combine", ~self.games[i])): Z[s] = T4.over_positions(T4.per_player(v[m], self.pl[i[m]], self.n), self.pos, self.D) if m.any() else np.full((len(self.D), v.shape[1]), np.nan)
        Z["both"] = (Z["games"] + Z["combine"]) / 2
        for s in SIDES:
            with np.errstate(all="ignore"): out[s] = np.stack([Z[s][0], *np.nanquantile(Z[s][1:], (.025, .975), axis=0)]) if np.isfinite(Z[s][0]).any() else np.full((3, v.shape[1]), np.nan)
        return out


def load():
    """All windows without LB in play order, the types of every window, and the averages."""
    su, _ = K.where("setup"); A = X3.load("sliding", used=False); T = {l: pd.read_parquet(su / f"windows_{l}.parquet") for l in K.LAYERS}
    for t in T.values(): assert (t[["play", "first_frame"]].to_numpy() == A[["play", "first_frame"]].to_numpy()).all()
    m = ~A.is_LB.to_numpy(); A = A[m].reset_index(drop=True); T = {l: t[m].reset_index(drop=True) for l, t in T.items()}; play = A.groupby(["data", "play"], sort=False).ngroup().to_numpy(); first = A.first_frame.to_numpy().astype(int); assert (np.diff(play) >= 0).all() and (np.diff(first)[np.diff(play) == 0] == 1).all() and (first[np.r_[True, np.diff(play) > 0]] == 0).all()
    return A, T, K.load_types(su), play, first


def events(kind, A, play, first):
    """-> table of events with their row, group and how they line up."""
    layer, least = KINDS[kind]; v, way = amount(kind, A); i = find(v, play, ~A.is_still.to_numpy(), least); C, share = fixed_of(i, first, play); s, best = left(i, C, share, v, way); last = np.append(np.flatnonzero(np.diff(play)), len(play) - 1); after = first[last][play[i]] - first[i]; slow = (A[COL["1"]].to_numpy()[i] < SLOW_TURN) & (kind == "sharp turn")
    E = pd.DataFrame({"kind": kind, "row": i, "off": first[i] % F.M, "size": v[i], "left": s.max(1), "cut in two": s.max(1) < HALF_LEFT, "group": np.select([first[i] < EARLY, after < NEAR, slow], ["first 0.5 s", "end of the play", "turns under 2 yd/s"], "main")}); return E, C, best


def main():
    t0 = time.time(); say = lambda z: print(f"{time.time() - t0:4.0f} s  {z}", flush=True); od, _ = K.where("2_what_fixed_misses"); A, T, M, play, first = load(); S = Score(A); last = np.append(np.flatnonzero(np.diff(play)), len(play) - 1); after = first[last][play] - first; say(f"{len(A):,} windows, {len(last):,} plays"); O, Q, all_ = [], [], []
    near = {q: close_types(C, q[2]) for q, C in M.items() if q[1] in SAVED}; per_play = {}
    for kind, (layer, _) in KINDS.items():
        E, C, best = events(kind, A, play, first); i = E.row.to_numpy(); t = {(s, k): T[layer][f"{s} {k:g} type"].to_numpy().astype(int) for s in SAVED for k in K.LIMITS}; L = {q: lost(t[q], i, C, best, near[layer, *q]) for q in t}; names = ["left, %", "cut in two, %", *[f"{s} {k:g}: {n}, %" for s, k in t for n in LOST]]; V = 100 * np.c_[E.left, E["cut in two"], *[L[q] for q in t]]
        for q in t:
            for j, n in enumerate(LOST): E[f"{q[0]} {q[1]:g}: {n}"] = L[q][:, j]
        E = pd.concat([E, A.loc[i, ["data", "play", "player", "position", "first_frame"]].reset_index(drop=True), pd.Series(A[COL["1"]].to_numpy()[i], name="average speed")], axis=1); all_.append(E); main_ = (E.group == "main").to_numpy(); cuts = [("all", main_)] + [(f"off {o}", main_ & (E.off == o).to_numpy()) for o in range(4)] + [("off 1 to 3", main_ & (E.off > 0).to_numpy())] + [(f"size {a:g} to {b:g}" if b < np.inf else f"size over {a:g}", main_ & (E["size"] >= a).to_numpy() & (E["size"] < b).to_numpy()) for a, b in GROUPS[kind]] + [(p, main_ & (E.position == p).to_numpy()) for p in np.unique(E.position)] + [(g, (E.group == g).to_numpy()) for g in ("first 0.5 s", "end of the play", "turns under 2 yd/s")]
        for n, m in cuts:
            if not m.any(): continue
            z = S(V[m], i[m])
            for s in SIDES:
                w = m if s == "both" else m & (E.data == s).to_numpy(); O.append({"kind": kind, "events": n, "side": s, "count": int(w.sum()), "players": E.player[w].nunique(), **{f"{c}{x}": z[s][j, u] for u, c in enumerate(names) for j, x in enumerate(("", " low", " high"))}})
        # ordinary moments: the same question for every window that isn't near an event of this kind
        ev = np.zeros(len(A), bool); ev[i] = True; q = ~A.is_still.to_numpy() & (first >= EARLY) & (after >= NEAR)
        for d in range(-NEAR, NEAR + 1): q &= ~moved(ev, play, d, False).astype(bool)
        fast = A[COL["1"]].to_numpy() >= SLOW_TURN
        for word, r in (("ordinary moments", np.flatnonzero(q & (fast | (kind != "sharp turn")))), *([("ordinary moments under 2 yd/s", np.flatnonzero(q & ~fast))] if kind == "sharp turn" else [])):
            CR, sh = fixed_of(r, first, play); U = np.concatenate([lost(t[k], r, CR, sh.argmax(1), near[layer, *k])[:, 2:] for k in t], 1); z = S(100 * U, r)
            for s in SIDES: O.append({"kind": kind, "events": word, "side": s, "count": int(len(r) if s == "both" else (A.data.to_numpy()[r] == s).sum()), **{f"{c}{x}": z[s][j, u] for u, c in enumerate([f"{a} {b:g}: {n}, %" for a, b in t for n in LOST[2:]]) for j, x in enumerate(("", " low", " high"))}})
        for n, m in (("has one", main_), ("has one cut in two", main_ & E["cut in two"].to_numpy())): per_play[kind, n] = np.bincount(play[i[m]], minlength=len(last)) > 0
        say(f"{kind}: {main_.sum():,} main events of {len(E):,}, {100 * E['cut in two'][main_].mean():.0f}% cut in two")
    for n in ("has one", "has one cut in two"): per_play["any", n] = np.any([per_play[k, n] for k in KINDS], 0)
    z = S(100 * np.stack(list(per_play.values()), 1), last)
    for u, (k, n) in enumerate(per_play):
        for s in SIDES: Q.append({"kind": k, "plays": n, "side": s, "value": z[s][0, u], "low": z[s][1, u], "high": z[s][2, u]})
    pd.DataFrame(O).to_csv(od / "events_table.csv", index=False); pd.DataFrame(Q).to_csv(od / "plays_table.csv", index=False); pd.concat(all_, ignore_index=True).to_parquet(od / "events.parquet", index=False); made_up(od, M, near); say("made-up plays"); say("saved")


# ================================================================ made-up plays
LEAD, NOISES = 20, 100


def track(kind, size, speed):
    """2 s straight, the movement spread evenly over 4 moves from frame 20, 2 s straight on. -> k, x, y."""
    n = np.arange(2 * LEAD + F.M + 1); done = np.clip((n - LEAD) / F.M, 0, 1); s = speed + done * {"sharp turn": 0, "hard brake": -size, "hard speed-up": size}[kind]; return TC.positions(s, done * size * (kind == "sharp turn"), 0.)


def read(k, x, y, scale, M):
    """One made-up play: every window's amount of each kind, way, and types."""
    N = X3.new_play(k, x, y, scale); return {q: amount(q, N) for q in KINDS}, {(l, s, c): np.where(N.is_still, 0, K.give(K.prepared(N, l), C)[0] + 1) for (l, s, c), C in M.items()}


def made_up(od, M, near):
    scale, nm = X3.scaling(), cutnoise.noise_model(load_config()); M = {q: C for q, C in M.items() if q[1] in SAVED}; O = []
    for kind, (layer, _) in KINDS.items():
        for size in ((30, 60, 90, 135) if kind == "sharp turn" else (1.5, 2., 2.5)):
            for speed in (3, 5, 7):
                k, x, y = track(kind, size, speed); clean = read(k, x, y, scale, M); rng = np.random.default_rng([K.PICK_SEED, list(KINDS).index(kind), int(10 * size), speed]); noisy = [read(k, *cutnoise.add_tracking_noise(x, y, nm, .5, rng), scale, M) for _ in range(NOISES)]
                for (l, s, c) in M:
                    if l != layer: continue
                    right = clean[1][l, s, c][LEAD]; nr = near[l, s, c]
                    def one(a, off):
                        """Best fixed window's type, and is the right type (or a close one) in the fixed reading, with fixed windows that start `off` frames before the movement?"""
                        (v, way), t = a[0][kind], a[1][l, s, c]; w = np.array([LEAD - off, LEAD - off + F.M][:1 + (off > 0)]); z = np.where(way[w] == way[LEAD], np.maximum(v[w], 0), 0); return t[w][z.argmax()], right in t[w], nr[right, t[w]].any(), z.max() / v[LEAD]
                    r = [one(clean, o) for o in range(4)]; u = np.array([[one(a, o)[1:3] for o in range(4)] for a in noisy]).mean(0); sl = np.array([(right in a[1][l, s, c][LEAD - NEAR:LEAD + NEAR + 1], nr[right, a[1][l, s, c][LEAD - NEAR:LEAD + NEAR + 1]].any()) for a in noisy]).mean(0)
                    O.append({"kind": kind, "size": size, "speed": speed, "types": s, "limit": c, "measured": clean[0][kind][0][LEAD], "right type": right, **{f"type, {o} off": r[o][0] for o in range(4)}, "different types": len({q[0] for q in r}), **{f"left, {o} off": r[o][3] for o in range(4)}, **{f"right seen, {o} off": r[o][1] for o in range(4)}, **{f"close seen, {o} off": r[o][2] for o in range(4)}, **{f"noise, right seen, {o} off, %": 100 * u[o, 0] for o in range(4)}, **{f"noise, close seen, {o} off, %": 100 * u[o, 1] for o in range(4)}, "sliding: right seen": right in clean[1][l, s, c][LEAD - NEAR:LEAD + NEAR + 1], "noise, sliding: right seen, %": 100 * sl[0], "noise, sliding: close seen, %": 100 * sl[1]})
    pd.DataFrame(O).to_csv(od / "made_up.csv", index=False)


# ================================================================ pictures
def pictures():
    from .check1_setup import load as noisy
    from .fixed4_plots import turned
    from .speed_explore import BLUE, INK, INK2, ORANGE, plt
    od, _ = K.where("2_what_fixed_misses"); A, T, _, play, first = load(); E = pd.read_parquet(od / "events.parquet"); E = E[E.group == "main"]; rng = np.random.default_rng(K.PICK_SEED); used, P = set(), []
    for kind in KINDS:
        for how in ("picked at random", "picked from those cut in two"):
            q = E[(E.kind == kind) & (E["cut in two"] | (how == "picked at random"))]; q = q.iloc[rng.permutation(len(q))]; q = q[~q.player.isin(used)].drop_duplicates("player").head(2); used |= set(q.player); P += [(kind, how, r) for r in q.itertuples()]
    Y = noisy("noisy"); assert len(used) == 12
    for kind in KINDS:
        layer = KINDS[kind][0]; unit = "°" if layer == "angle" else " yd/s"; v = amount(kind, A)[0] * (amount(kind, A)[1] if layer == "angle" else 1); fig = plt.figure(figsize=(17, 9.6)); G = fig.add_gridspec(3, 4, height_ratios=(3, 2.2, 1.7), hspace=.32, wspace=.22, left=.055, right=.99, top=.87, bottom=.05); word = {"sharp turn": "turn in the window", "hard brake": "speed lost in the window", "hard speed-up": "speed gained in the window"}[kind]
        fig.suptitle(f"{kind.capitalize()}: 4 events. Orange = the fixed windows, blue = the full window and the sliding ones", x=.055, ha="left", fontsize=14, color=INK)
        for c, (_, how, r) in enumerate([p for p in P if p[0] == kind]):
            i = r.row; f0 = first[i]; n = i - f0 + np.arange((play == play[i]).sum()); y = Y[(Y.data == r.data) & (Y.id == r.play)]; f = F.frames(y.k.to_numpy(), y.x.to_numpy(), y.y.to_numpy()); X, Z = turned(f, f0); lo, hi = max(f0 - 10, 0), min(f0 + 14, len(f) - 1); sg = np.sign(v[i])
            a = fig.add_subplot(G[0, c]); a.plot(X[lo:hi + 1], Z[lo:hi + 1], color="#b5b4ae", lw=1.5); fx = np.arange(0, len(f), F.M); fx = fx[(fx >= lo) & (fx <= hi)]; a.plot(X[lo:hi + 1], Z[lo:hi + 1], "o", color="#b5b4ae", ms=3); a.plot(X[f0:f0 + 5], Z[f0:f0 + 5], color=BLUE, lw=5, alpha=.45, solid_capstyle="round", label="full window"); a.plot(X[fx], Z[fx], "o", mfc="white", mec=ORANGE, mew=2, ms=8, label="a fixed window starts"); a.set_aspect("equal", "datalim"); a.xaxis.set_major_locator(plt.MaxNLocator(6, integer=True)); a.margins(.12); a.set_title(f"{r.position}, {r.data}, {'play' if r.data == 'games' else 'rep'} {r.play}\n{how}", loc="left", fontsize=10); a.set_xlabel("yd", fontsize=8); a.tick_params(labelsize=8); a.grid(alpha=.25)
            if c == 0: a.legend(fontsize=8, frameon=False, loc="best")
            b = fig.add_subplot(G[1, c]); w = n[(n - i + f0 >= lo) & (n - i + f0 + 4 <= hi)]; b.axhline(0, color="#b5b4ae", lw=.8); b.plot(first[w] + 2, sg * v[w], color=BLUE, lw=2, label="sliding, at the window's middle"); b.plot(f0 + 2, sg * v[i], "o", color=BLUE, ms=9)
            for u, j in enumerate(w[first[w] % F.M == 0]): b.plot([first[j], first[j] + 4], [sg * v[j]] * 2, color=ORANGE, lw=4, solid_capstyle="butt", label="fixed, over its 4 moves" if u == 0 else None)
            b.axhline(HALF_LEFT * abs(v[i]), color=INK2, lw=1, ls=":"); b.text(lo, HALF_LEFT * abs(v[i]), " 75% of the full window", fontsize=7.5, color=INK2, va="bottom"); b.set_xlim(lo - .5, hi + .5); b.xaxis.set_major_locator(plt.MaxNLocator(6, integer=True)); b.set_title(f"{abs(v[i]):.{0 if layer == 'angle' else 1}f}{unit} in full, {100 * r.left:.0f}% left in a fixed window ({r.off} off)", loc="left", fontsize=9.5); b.tick_params(labelsize=8); b.grid(alpha=.25); b.set_ylabel(word + (", °" if layer == "angle" else ", yd/s"), fontsize=8)
            if c == 0: b.legend(fontsize=7.5, frameon=False, loc="lower right")
            t = fig.add_subplot(G[2, c]); t.set_xlim(lo - .5, hi + .5); t.set_ylim(6, 0); t.set_yticks(np.arange(6) + .5, [f"{x}, {k:g}" for k in K.LIMITS for x in ("fixed", "sliding")] if c == 0 else [""] * 6, fontsize=8); t.set_xlabel("frame. Numbers = trial types (made from sliding windows)", fontsize=8); t.tick_params(labelsize=8, length=0); t.xaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
            for m, k in enumerate(K.LIMITS):
                ty = T[layer][f"sliding {k:g} type"].to_numpy(); full = ty[i]
                for j in w:
                    same = ty[j] == full
                    if first[j] % F.M == 0: t.add_patch(plt.Rectangle((first[j] + .06, 2 * m + .08), 3.88, .84, fc="#fbe3d6" if same else "white", ec=ORANGE, lw=1)); t.text(first[j] + 2, 2 * m + .5, ty[j], ha="center", va="center", fontsize=8.5, color=INK, weight="bold" if same else "normal")
                    if same: t.add_patch(plt.Rectangle((first[j] + 1.52, 2 * m + 1.08), .96, .84, fc="#d5e5f8", ec="none"))
                    t.text(first[j] + 2, 2 * m + 1.5, ty[j], ha="center", va="center", fontsize=6.2, color=INK, weight="bold" if j == i else "normal")
            for z in t.spines.values(): z.set_visible(False)
        fig.text(.055, .935, "Path turned so that he runs up at the start of the full window. In the bottom rows, a shaded number is the type of the full window.", fontsize=10, color=INK2); fig.savefig(od / f"{kind.replace(' ', '_')}.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    pictures() if "pictures" in sys.argv else main()
