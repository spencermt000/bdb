"""Can the path layer be dropped? Look-back numbers, the rows and the user's line (CLAUDE_phase1_check.md section 5a, LOG.md 2026-12-24). No files here."""
import numpy as np

from . import cutnoise, fixed4 as F, fixed4seq as Q
from .angle import short_way

SPANS = {"1 s": 10, "1.5 s": 15, "2 s": 20}
MAIN, SHORT, CAPS, STEP = "2 s", 1., (.001, .999), 4                # main look-back; under 1 yd = none; 4 x 4 groups
LINE = 1.                                                          # points

# parts: S speed, A angle, L layer 4, P path, B look-back (B1, B15 shorter, BG in 16 groups)
ROWS = {"1": "SAL", "2": "SALP", "2 half": "SALp", "3": "SALB", "4": "SL", "5": "SLB", "4 + path": "SLP", "look-back": "B", "layer 4": "L", "3, 1 s": ("S", "A", "L", "B1"), "3, 1.5 s": ("S", "A", "L", "B15"), "3, groups": ("S", "A", "L", "BG"), "5, 1 s": ("S", "L", "B1"), "5, 1.5 s": ("S", "L", "B15"), "5, groups": ("S", "L", "BG")}
CORE = ("1", "2", "2 half", "3", "4", "5", "4 + path", "look-back", "layer 4")
DIRECTION = "direction"
DIFFS = (("2", "1"), ("2 half", "1"), ("3", "1"), ("3", "2"), ("3", "2 half"), ("5", "4"), ("5", "2"), ("4 + path", "4"), ("5", "4 + path"), ("1", "4"), ("3, 1 s", "1"), ("3, 1.5 s", "1"), ("3, groups", "1"), ("3, 1 s", "2"), ("3, 1.5 s", "2"), ("3, groups", "2"), ("5, groups", "4"))


# ---------------------------------------------------------------- look-back
def lookback(f, off, play, last, m):
    """f: frames x 4 of all plays behind each other. off: first row of every play. play, last: play and last frame of every window. m: frames back.
    -> yards traveled, straight line / traveled, net turn without sign, early (less than m frames there are)."""
    d = np.hypot(np.diff(f[:, 0]), np.diff(f[:, 1])); t = short_way(np.diff(f[:, 3])); cd, ct = np.r_[0, np.cumsum(d)], np.r_[0, np.cumsum(t)]; e = off[play] + last; a = off[play] + np.maximum(last - m, 0)
    far = cd[e] - cd[a]; ok = far > 1e-6; return far, np.where(ok, np.minimum(np.hypot(*(f[e, :2] - f[a, :2]).T) / np.where(ok, far, 1), 1), 1), np.abs(ct[e] - ct[a]), last < m


def floors(speeds, nm, m, seed=20261225, extra=5):
    """What tracking noise alone gives on straight runs (0.5x), as for layer 4's features: middle of 1 - ratio and of net turn."""
    rng = np.random.default_rng(seed); n = m + 1 + 2 * extra; O = []
    for v in speeds: a = rng.uniform(0, 2 * np.pi); d = v / F.FS * np.arange(n); x, y = cutnoise.add_tracking_noise(50 + d * np.sin(a), 25 + d * np.cos(a), nm, .5, rng); f = F.frames(np.arange(n), x, y)[extra:extra + m + 1]; _, r, t, _ = lookback(f, np.zeros(1, int), np.zeros(1, int), np.array([m]), m); O.append((1 - r[0], t[0]))
    return np.median(O, 0)


def logged(ratio, turn, floor): return np.log(np.c_[np.maximum(1 - ratio, 0), turn] + floor)


def fit(ratio, turn, w, floor):
    """Scale from windows with a look-back: cut off at 0.1 and 99.9%, divided by the spread."""
    V = logged(ratio, turn, floor); c = np.array([F.quantile(v, w, CAPS) for v in V.T]); V = np.clip(V, c[:, 0], c[:, 1]); w = w / w.sum(); return {"floor": floor, "low": c[:, 0], "high": c[:, 1], "mean": (m := w @ V), "sd": np.sqrt(w @ (V - m) ** 2)}


def scaled(ratio, turn, sc):
    """Two numbers with the same weight: the plain distance is their RMS gap."""
    return (np.clip(logged(ratio, turn, sc["floor"]), sc["low"], sc["high"]) - sc["mean"]) / sc["sd"] * np.sqrt(.5)


def random_gap(X, w, n=200_000, seed=0):
    """Average distance between two random windows."""
    rng = np.random.default_rng(seed); i, j = rng.choice(len(X), (2, n), p=w / w.sum()); return float(np.hypot(*(X[i] - X[j]).T).mean())


def groups(X, w):
    """4 groups of equal weight per number -> borders, gaps between the 16 groups, share of each."""
    b, mid = zip(*[Q.equal_groups(v, w, STEP) for v in X.T]); M = np.array([(p, q) for p in mid[0] for q in mid[1]]); g = in_group(X, b) - 1; return b, np.hypot(*(M[:, None] - M[None]).transpose(2, 0, 1)), np.bincount(g, w, STEP ** 2) / w.sum()


def in_group(X, b): return 1 + STEP * np.digitize(X[:, 0], b[0]) + np.digitize(X[:, 1], b[1])


# ---------------------------------------------------------------- rows
def mix(parts, row):
    """Equal parts, each divided by its average over the compared pairs. A small p = path at half weight."""
    r = ROWS[row]
    if len(r) == 1: return parts[r[0]]
    return sum((.5 if k == "p" else 1.) * (parts[k.upper()] / np.nanmean(parts[k.upper()], dtype=float)) for k in r).astype(np.float32)


def positions_equal(A, player, position, cnt):
    """Players inside a position, then positions the same. A: plays x draws."""
    return np.mean([Q.per_player(A[position == p], player[position == p], cnt) for p in np.unique(position)], 0)


# ---------------------------------------------------------------- the line
def judge(R):
    """R: {(test, direction yes or no, 'a - b'): (value, low, high)}, tests routes, drills, position. -> list of (question, passes, what decided it)."""
    use = [("routes", False), ("routes", True), ("drills", False), ("drills", True), ("position", False)]; go = [(k, h, R[(*k, h)][2]) for h in ("2 - 1", "2 half - 1") for k in use]; rep = [(k, h, R[(*k, h)][1]) for h in ("3 - 2", "3 - 2 half") for k in use]; own = [(k, R[(*k, "3 - 1")]) for k in use]
    say = lambda v: "; ".join(v) or "nothing"; nm = lambda k: k[0] + (" with direction" if k[1] else "")
    bad = [f"{nm(k)}, {h}: top {t:+.1f}" for k, h, t in go if not t < LINE]; bad2 = [f"{nm(k)}, {h}: bottom {t:+.1f}" for k, h, t in rep if not t > -LINE]; up, down = [nm(k) for k, v in own if v[1] > 0], [nm(k) for k, v in own if v[2] < 0]
    return [("Path can go", not bad, "over the line: " + say(bad)), ("Look-back can replace path", not bad2, "under the line: " + say(bad2)), ("Look-back earns its place", bool(up) and not down, f"fully above 0: {say(up)}. Fully below 0: {say(down)}")]
