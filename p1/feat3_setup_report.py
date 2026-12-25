"""v3.0 features, step 0: the page of small pictures and the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.feat3_setup_report     -> out/reports/v3/features/setup/spread.png, report.md"""
import numpy as np
import pandas as pd

from . import feat3_setup as S
from .check1_setup_report import md, n
from .common import load_config, out_dir
from .speed_explore import BLUE, INK2, ORANGE, plt, save

ORDER, ALL = ("WR", "TE", "DB", "EDGE", "DL", "OL", "LB"), "all without LB"
COUNTED = {"8": np.arange(5) / 5, "25": np.arange(4), "42": np.arange(1, 5), "43": np.arange(1, 5), "44": np.arange(1, 6)}      # only a few possible values
SIDES = (("games", BLUE), ("combine", ORANGE))


def pictures(X, f):
    """One small picture per feature: share of windows, positions equal, still windows and LB out."""
    fig, A = plt.subplots(8, 6, figsize=(17, 19.5)); A = A.ravel(); w = X.weight.to_numpy(); d = X.data.to_numpy(str); units = {q[0]: q[1] for q in S.FEATURES}
    for ax, c in zip(A, S.NAMES):
        v, k = X[c].to_numpy(float), c.split()[0]; ok = np.isfinite(v); few = COUNTED.get(k)
        if few is None: lo, hi = S.F.quantile(v[ok], w[ok], .005), S.F.quantile(v[ok], w[ok], .995); edge = np.linspace(lo, hi, 41) if k != "58" else np.arange(-.2, hi + .4, .4)     # 58 only has steps of 0.4 s
        for j, (s, col) in enumerate(SIDES):
            q = ok & (d == s); t = w[q].sum()
            if few is None: h = np.histogram(v[q], edge, weights=w[q])[0] / t * 100; ax.stairs(h, edge, color=col, lw=1.6)
            else: gap = few[1] - few[0]; ax.bar(few + (j - .5) * .38 * gap, [100 * w[q & np.isclose(v, z)].sum() / t for z in few], .34 * gap, color=col); ax.set_xticks(few)
        u = units[c]; blank = 100 * w[~ok].sum() / w.sum(); ax.set_title(c, loc="left", fontsize=9.5); ax.set_xlabel(f"{u}{', ' if u and blank >= .05 else ''}{f'blank in {blank:.0f}%' if blank >= .05 else ''}", fontsize=8); ax.set_ylim(0); ax.tick_params(labelsize=7.5); ax.grid(axis="x", visible=False)
    A[-1].axis("off"); A[-1].legend(handles=[plt.Line2D([], [], color=c, lw=3, label=s.capitalize()) for s, c in SIDES], loc="center left", frameon=False, fontsize=12)
    fig.suptitle("How each feature is spread out: % of windows, back to back", x=.01, y=.992, ha="left", va="top", fontsize=15); fig.text(.01, .979, "Positions count equally. Still windows and LB are out. The most extreme 0.5% on each side is cut off. Blank windows are not drawn. 58 is not one of the 45.", fontsize=10, color=INK2, va="top"); fig.tight_layout(rect=(0, 0, 1, .965), h_pad=1.1); save(fig, f, 110)


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "v3", "features", "setup"); C, K, Q, P = (pd.read_csv(od / f"{f}.csv", keep_default_na=False, na_values=["nan"]) for f in ("counts", "checks", "checks_windows", "spread")); assert not K.wrong.any() and not Q.wrong.any(); X = S.load("back"); pictures(X, od / "spread.png")
    at = C.set_index(["kind", "data", "position"]); rows = [(s, p) for s in ("games", "combine") for p in (*ORDER[:-1], ALL, "LB")]; b, l = "back to back", "sliding"
    t = md(pd.DataFrame([{"Side": s, "Position": p, "Plays": n(at.loc[(b, s, p)].plays), "Players": n(at.loc[(b, s, p)].players), **{f"{k.capitalize()}: {c}": n(v) for k in (b, l) for c, v in (("windows", at.loc[(k, s, p)].windows), ("still", at.loc[(k, s, p)].still))}} for s, p in rows]))
    seven = md(pd.DataFrame([{"Side": s, "Position": p, "Plays": n(at.loc[(l, s, p)].plays_blank_7), "Back to back": n(at.loc[(b, s, p)].blank_7), "Sliding": n(at.loc[(l, s, p)].blank_7), "Of those, not still": n(at.loc[(l, s, p)].blank_7_not_still)} for s, p in rows]))
    z = P[P.kind == b].set_index("feature"); y = P[P.kind == l].set_index("feature"); one = lambda v: f"{v:.1f}%"; blank = md(pd.DataFrame([{"Feature": f, "Blank when": w, "Games": one(z.blank_games[f]), "Combine": one(z.blank_combine[f]), "Both": one(z.blank[f]), "Both, sliding": one(y.blank[f])} for f, _, _, w in sorted(S.FEATURES, key=lambda q: -z.blank[q[0]]) if z.blank[f] > 0]))
    chk = K[~K.check.str.contains("blank where")]; every = K[K.check.str.contains("blank where")]; checks = md(pd.concat([pd.DataFrame({"Check": chk.check, "Wrong": chk.wrong.map(n), "Of": chk.of.map(n)}), pd.DataFrame([{"Check": f"blank only where §4.2 says, all {len(every)} columns", "Wrong": n(every.wrong.sum()), "Of": n(every.of.sum())}, {"Check": "200 windows again from the raw csv with separate code, all 47 columns", "Wrong": n(Q.wrong.sum()), "Of": n(Q.windows.sum())}])]))
    first = X[X.first_frame == 0]; share = 100 * first.weight.sum() / X.weight.sum(); wob = z.loc[S.COL["66"]]; half = K[K.check.str.startswith("mirrored")].note.iloc[0]; tot = lambda k, s: at.loc[(k, s, ALL)].windows + at.loc[(k, s, "LB")].windows
    (od / "report.md").write_text(f"""# v3.0 features, step 0: the features are built

## Plain answer

- **All 45 features are measured on every window, and every check passes.** {n(tot(b, 'games') + tot(b, 'combine'))} windows back to back and {n(tot(l, 'games') + tot(l, 'combine'))} sliding, from 17,256 game plays and 5,344 combine reps.
- **Feature 7 is almost never blank.** Only one play has a top speed under 0.5 yd/s: {n(at.loc[(l, 'games', ALL)].blank_7)} sliding windows, {n(at.loc[(b, 'games', ALL)].blank_7)} back to back. All of them are still windows, which are left out anyway.
- **A few other features are blank a lot.** 42 when he brakes hardest is blank in {z.blank[S.COL['42']]:.0f}% of windows, 43, 26, 39 and 32 in {z.blank[S.COL['32']]:.0f} to {z.blank[S.COL['43']]:.0f}%. That is your blank lines at work, not an error, but it matters in steps 2 and 3.
- Nothing was compared, ranked or dropped here.

## How each feature is spread out

![spread](spread.png)

## Windows per position and side

"Still" windows (all 5 frames under 0.5 yd/s) are part of the window counts here. They are saved and marked, and stay out of steps 1 to 4. LB is in no total.

{t}

## Blank windows of feature 7

Blank when his top speed in that play is under 0.5 yd/s.

{seven}

## Blank windows of the other features

Still windows and LB out. Positions count equally, games and combine half each. Features that are not listed are never blank.

{blank}

## Good to know for the next steps

- **6 distance run is almost 1 average speed again:** correlation {np.corrcoef(X[S.COL['1']], X[S.COL['6']])[0, 1]:.4f}. It isn't in your list of exact links (§3).
- **In the first window of a play, 53 is exactly 29, and 59, 60 and 58 are 0.** That is {share:.0f}% of the back-to-back windows.
- **66 wobble is about twice as large in the combine** (middle {wob['combine 50']:.4f} yd, games {wob['games 50']:.4f}). Step 1's position grid test is the place to find out why.
- **25 switches between left and right is 0 in {100 * X.weight[X[S.COL['25']] == 0].sum() / X.weight.sum():.0f}% of windows.**

## What this step can't tell

- Whether a feature is any good, noisy, or a copy of another one.
- **7 now looks at the whole play,** also after the window. A jog can be 100% in a slow play. It goes over 100% in {100 * X.weight[X[S.COL['7']] > 100].sum() / X.weight.sum():.1f}% of windows, because the top speed has to be held for 3 frames.
- **40 and 41b carry his body weight,** which never changes for a player. They can look unique only because of that.
- **An exact half turn has no left or right.** {half.split('(')[1].split(' ')[0]} of the sliding windows have one, all with a frame under 0.5 yd/s. 19 then takes the side of the turn next to it, as in layer 4.

## Choices that weren't in the request

1. 41: speed is the average speed of that move.
2. 42, 43, 44: the first one counts if two are equal. Same for 32 and 41.
3. 25: turns under 2° are skipped, then changes of side are counted in what is left.
4. 32: only 3 places are possible, because a window has 3 frames between its ends. It is also blank where 27 bulge is blank.
5. 53, 59, 60: the start is the snap frame (combine: first frame), on the smoothed path.
6. 7 and 10 are in %.
7. Body weight is the combine weight in pounds x 0.45359237. All 433 players have one.

## Checks

{checks}

- **Mirrored plays:** {half}. The ties are only feature 19.
- **The 200 windows** are 100 from games and 100 from the combine, 25 from each of the four starts in both, one per play, without still windows and LB. Two more random sets of 200 were checked the same way, also with nothing wrong.

## Files

`windows.parquet` has every sliding window. `shift` 0 = back to back. `load("back")` and `load("sliding")` in `p1/feat3_setup.py` leave out still windows and LB and add the weights. `features.csv` says how each feature is made, `spread.csv` has the 5, 50 and 95% values.
""")
    print("report written")


if __name__ == "__main__":
    main()
