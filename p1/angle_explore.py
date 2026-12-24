"""Angle layer, first look at the numbers (LOG.md, 2026-12-23): vectors, plots and tables. No cuts, types or scoring.

    .venv/bin/python -m p1.angle_explore          -> out/reports/angle/explore/ (first version: 0 = the offense's way for everyone)
    .venv/bin/python -m p1.angle_explore_v2       -> out/reports/angle/explore_v2/ (0 = each side's own way; uses the functions here)
"""
import json
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from . import data  # noqa: E402
from .angle import DEFENSE, angle, direction, short_way, signed_angle, standardize, turn_rate, vectors  # noqa: E402
from .common import load_config, out_dir, raw  # noqa: E402
from .fixedlen import assert_dev  # noqa: E402
from .speed_explore import BLUE, INK, INK2, LEAST, ORANGE, POS, Q, RAMP, SURF, md, name, pick, save  # noqa: E402

A_BIN, R_BIN, S_BIN = 5, 20, 0.25
R_DRAWN = 360                                               # plots show rates from -360 to 360 deg/s; tables use every value
FAST, VERY_FAST = 360, 720                                  # impossible-looking, set before running
WHAT = {"angle": "angle, degrees", "signed_angle": "signed angle, degrees", "rate": "rate of turn, deg/s", "rate_unsigned": "rate of turn without its sign, deg/s"}
PCT = {5: "5%", 25: "25%", 50: "middle", 75: "75%", 95: "95%"}


WAY = {"turn": standardize, "words": "the way the offense goes"}


def use(turn, words):
    """Pick the version: how players are turned, and what 0 means in the plots. Also run in every worker process."""
    WAY.update(turn=turn, words=words)


def workers():
    return Pool(6, use, (WAY["turn"], WAY["words"]))


# ---------------------------------------------------------------- numbers
def one_play(t, end, left):
    """All numbers of one play (frames 0 to `end`), and how the last 3 frames change if the frames after the end are used."""
    defense = t["pos_group"] in DEFENSE; x, y, vendor = WAY["turn"](t["x"], t["y"], left, defense, t["dir"]); q = t["k"] <= end
    k, d, r = vectors(t["k"][q], x[q], y[q]); _, rd, rr = vectors(t["k"][q], x[q], y[q], "R1"); n = len(k)
    assert np.array_equal(k, np.arange(n))
    step = np.r_[np.nan, np.hypot(np.diff(t["x"]), np.diff(t["y"]))]; post = q & (t["k"] >= 0)
    jump = np.abs(step * 10 - t["s"])[post] > 3                                         # the vendor's speed is a check only, never a value
    near = np.convolve(jump, np.ones(9), "full")[4:4 + n] > 0
    f = {"player": np.full(n, t["nfl_id"]), "play": np.full(n, t["id"]), "position": np.full(n, t["pos_group"], object), "frame": k, "direction": d, "angle": angle(d), "signed_angle": signed_angle(d),
                      "rate": r, "rate_unsigned": np.abs(r), "raw_direction": rd, "raw_rate": rr, "vendor": vendor[post], "x": x[post], "y": y[post], "jump": jump, "near_jump": near}   # arrays, joined into one table in build
    e = None
    if (~q).sum() >= 3:                                                                 # enough later frames for the last 3 to be fully two-sided
        fd = direction(x, y); fr = turn_rate(fd); j = np.flatnonzero(q)[-3:]
        e = np.c_[[2, 1, 0], np.abs(short_way(fd[j] - d[-3:])), np.abs(fr[j] - r[-3:])]
    return f, e


def build(cfg):
    s = pd.read_parquet(out_dir(cfg, "reports", "speed", "explore") / "vectors.parquet", columns=["player", "play", "position", "frame", "speed"]); ids = np.sort(s.play.unique()); assert len(ids) == 17316
    u = data.game_units(cfg).query("unit_id in @ids").reset_index(drop=True); assert len(u) == len(ids), "a play is not a development play"
    keys = ["game_id", "play_id", "nfl_id"]; w = u.merge(pd.read_csv(raw(cfg, "player_play.csv"), usecols=[*keys, "play_direction"]), on=keys, how="left", validate="1:1")
    assert w.play_direction.isin(["left", "right"]).all(); left = dict(zip(w.unit_id, w.play_direction == "left"))
    end = pd.read_parquet(out_dir(cfg, "data") / "game_end.parquet").set_index("unit_id").end_k.reindex(ids).fillna(np.inf).to_dict()
    trs = data.game_trajectories(u, cfg, pre_snap=True, clip_end=False); assert_dev(trs)
    with workers() as pool:                                                               # smoothing play by play is the slow part
        out = pool.starmap(one_play, [(t, end[t["id"]], left[t["id"]]) for t in trs], chunksize=500)
    F = pd.DataFrame({c: np.concatenate([f[c] for f, _ in out]) for c in out[0][0]}); n = len(F); assert n == len(s), "not the same frames as the speed layer"
    F = F.merge(s, on=["player", "play", "position", "frame"], how="left", validate="1:1"); assert len(F) == n and F.speed.notna().all() and set(F.position) == set(POS)
    assert np.array_equal(F.direction.isna(), F.speed < 1e-6), "blank directions are not the exactly still frames"
    W = w.assign(left=w.play_direction == "left").groupby("pos_group").left.agg(["size", "sum"]).loc[list(POS)].reset_index(); W.columns = ["position", "plays", "flipped"]
    W = pd.concat([W, pd.DataFrame([["all", W.plays.sum(), W.flipped.sum()]], columns=W.columns)], ignore_index=True)
    W["% flipped"] = W.flipped / W.plays * 100; W["mirrored (defense)"] = np.where(W.position.isin(DEFENSE), "yes", "no"); W.loc[W.position == "all", "mirrored (defense)"] = ""
    return F, np.concatenate([e for _, e in out if e is not None]), u, W


def spread(F, subset):
    """Same rows and percentiles as the speed explore. Blanks are left out."""
    T = []; w = (1 / F.groupby("position").position.transform("size")).to_numpy(); no_lb = (F.position != "LB").to_numpy()
    for n, d, v in [(name(g), F[F.position == g], None) for g in POS] + [("all 7, counted equally", F, w), ("all without LB, counted equally", F[no_lb], w[no_lb])]:
        for c in WHAT:
            x = d[c].to_numpy(); ok = np.isfinite(x); x = x[ok]
            p = np.percentile(x, Q) if v is None else np.quantile(x, np.array(Q) / 100, weights=v[ok], method="inverted_cdf")
            T.append({"frames used": subset, "what": c, "position": n, "players": d.player.nunique(), "plays": d.play.nunique(), "frames": int(ok.sum()), "lowest": x.min()} | {PCT[q]: b for q, b in zip(Q, p)} | {"highest": x.max()})
    return pd.DataFrame(T)


def by_frame(F):
    out = []
    for g, h in F.groupby("position"):
        a = h.groupby("frame"); t = a.size().rename("plays left").to_frame()
        for c in ("angle", "rate_unsigned"):
            t = t.join(a[c].quantile(np.array(Q) / 100).unstack().set_axis([f"{c} {q}%" for q in Q], axis=1))
        out.append(t.reset_index().assign(position=g))
    return pd.concat(out)[["position", "frame", "plays left", *[f"{c} {q}%" for c in ("angle", "rate_unsigned") for q in Q]]]


# ---------------------------------------------------------------- plots
def past_north(k, d):
    """A 0 to 360 line that leaves at one edge and comes back at the other where it goes past north, instead of a false vertical line."""
    k, d = np.asarray(k, float), np.asarray(d, float); X, Y = [k[0]], [d[0]]
    for a, b, u, v in zip(k[:-1], k[1:], d[:-1], d[1:]):
        if abs(v - u) > 180:
            out, back = (360, 0) if u > v else (0, 360); near = abs(out - u); m = a + (b - a) * near / max(near + abs(v - back), 1e-9); X += [m, m, m]; Y += [out, np.nan, back]
        X.append(b); Y.append(v)
    return X, Y


def rate_line(a, x, r, **kw):
    r = np.asarray(r, float); x = np.asarray(x, float); a.plot(x, np.clip(r, -R_DRAWN, R_DRAWN), **kw)
    for m, s in ((r > R_DRAWN, "^"), (r < -R_DRAWN, "v")):
        a.plot(x[m], np.full(m.sum(), np.sign((s == "^") - .5) * R_DRAWN * .96), s, color=kw.get("color", BLUE), ms=5, ls="none")


def rate_axis(a):
    a.axhline(0, color=INK2, lw=.8); a.set(ylim=(-R_DRAWN, R_DRAWN), yticks=range(-360, 361, 120))


def plot_single(P, shown, od):
    z = pd.concat([P[i] for v in shown.values() for i in v]); xl = (0, z.frame.max()); top = np.ceil(z.speed.max())
    for g, ids in shown.items():
        fig, ax = plt.subplots(2, 6, figsize=(18, 5.8), sharex=True, layout="constrained")
        for j, i in enumerate(ids):
            d = P[i]
            for r in (0, 1):
                b = ax[r, j].twinx(); b.plot(d.frame, d.speed, color=INK2, lw=1.2, alpha=.35); b.set(ylim=(0, top)); b.grid(False); b.tick_params(labelright=j == 5, length=0)
                if j == 5: b.set_ylabel("speed, yd/s (faint gray)")
                ax[r, j].set_zorder(b.get_zorder() + 1); ax[r, j].patch.set_visible(False); ax[r, j].tick_params(labelleft=j == 0, labelbottom=r == 1)
            ax[0, j].plot(d.frame, d.angle, color=BLUE, lw=1.6); ax[0, j].set(xlim=xl, ylim=(0, 180), yticks=range(0, 181, 45)); rate_line(ax[1, j], d.frame, d.rate, color=BLUE, lw=1.6); rate_axis(ax[1, j])
            ax[0, j].set_title(f"play {i}\nplayer {d.player.iloc[0]}"); ax[1, j].set_xlabel("frames since the snap (0.1 s each)")
        ax[0, 0].set_ylabel(f"angle, degrees\n(0 = {WAY['words']})"); ax[1, 0].set_ylabel("rate of turn, deg/s\n(plus = clockwise)")
        fig.suptitle(f"{name(g)}: the same 6 plays as in the speed explore. Triangles: the rate is outside the plot."); save(fig, od / f"1_single_plays_{g}.png")


def plot_lines(P, shown, od):
    for g, ids in shown.items():
        fig, ax = plt.subplots(2, 3, figsize=(13, 8.4), sharex=True, sharey=True, layout="constrained")
        for a, i in zip(ax.ravel(), ids):
            d = P[i]; q = d[["angle", "rate"]].to_numpy(copy=True); out = np.abs(q[:, 1]) > R_DRAWN; q[:, 1] = np.clip(q[:, 1], -R_DRAWN, R_DRAWN); rate_axis(a)
            seg = np.stack([q[:-1], q[1:]], 1); ok = np.isfinite(seg).all((1, 2))
            lc = a.add_collection(LineCollection(seg[ok], array=(d.frame.to_numpy()[1:] / d.frame.max() * 100)[ok], cmap=RAMP, norm=plt.Normalize(0, 100), lw=1.8))
            a.plot(q[out, 0], q[out, 1] * .97, "D", ms=4, color=INK2, ls="none", label="rate outside the plot"); first = np.flatnonzero(np.isfinite(q).all(1))[0]
            a.plot(*q[first], "o", ms=9, mfc=ORANGE, mec=SURF, mew=1.5, zorder=5, label="first frame"); a.set(xlim=(0, 180), xticks=range(0, 181, 45), title=f"play {i}, player {d.player.iloc[0]}, {len(d)} frames")
        ax[0, 0].legend(frameon=False, loc="upper right"); fig.colorbar(lc, ax=ax, label="how far into the play, % of its frames", shrink=.6)
        fig.supxlabel(f"angle, degrees (0 = {WAY['words']})", color=INK2); fig.supylabel("rate of turn, deg/s (plus = clockwise)", color=INK2); fig.suptitle(f"{name(g)}: the same 6 plays, frames joined in order"); save(fig, od / f"3_plays_as_lines_{g}.png")


AX = {"rate": (np.arange(-R_DRAWN, R_DRAWN + 1, R_BIN), "rate of turn, deg/s (plus = clockwise)")}


def density(F, cx, cy):
    """% of a position's frames in each box, and the % outside the drawn range."""
    ax = AX | {"angle": (np.arange(0, 181, A_BIN), f"angle, degrees (0 = {WAY['words']})"), "speed": (np.arange(0, np.ceil(F.speed.max()) + S_BIN / 2, S_BIN), "speed, yd/s")}; H, O = {}, {}
    for g, d in F.dropna(subset=[cx, cy]).groupby("position"):
        H[g] = np.histogram2d(d[cx], d[cy], (ax[cx][0], ax[cy][0]))[0] / len(d) * 100; O[g] = 100 - H[g].sum()
        far = (d.rate.abs() > R_DRAWN).mean() * 100 if "rate" in (cx, cy) else 0; assert np.isclose(O[g], far, atol=1e-6)
    return ax[cx], ax[cy], H, O


def plot_density(D, counts, label, f, od):
    (xe, xl), (ye, yl), H, O = D; H7 = np.mean([H[g] for g in POS], 0); norm = LogNorm(1e-4, max(h.max() for h in (*H.values(), H7))); has = "rate" in yl
    def one(a, h, t):
        m = a.pcolormesh(xe, ye, np.where(h > 0, np.maximum(h, 1e-4), np.nan).T, cmap=RAMP, norm=norm, rasterized=True); a.set_title(t)
        if has: rate_axis(a)
        if "angle" in xl: a.set_xticks(range(0, 181, 45))
        return m
    side = lambda v: f"\n{v:.1f}% are outside the plot" if has else ""; lab = f"% of frames in each {label} box (log scale)"
    fig, a = plt.subplots(figsize=(8.8, 6.6), layout="constrained"); fig.colorbar(one(a, H7, "Everyone, the 7 positions counted equally (LB has only 2 players)" + side(np.mean([O[g] for g in POS]))), label=lab); a.set(xlabel=xl, ylabel=yl); save(fig, od / f"{f}_everyone.png")
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.6), sharex=True, sharey=True, layout="constrained")
    for a, g in zip(ax.ravel(), POS):
        m = one(a, H[g], f"{name(g)}: {counts[g]:,} frames" + side(O[g]))
    ax[1, 3].axis("off"); ax[0, 3].tick_params(labelbottom=True); fig.colorbar(m, ax=ax, label=lab, shrink=.7); fig.supxlabel(xl, color=INK2); fig.supylabel(yl, color=INK2); save(fig, od / f"{f}_positions.png")


def plot_by_frame(B, od):
    fig, ax = plt.subplots(3, 7, figsize=(22, 9.5), sharex=True, sharey="row", layout="constrained", height_ratios=(3, 3, 1.5))
    for j, g in enumerate(POS):
        d = B[(B.position == g) & (B["plays left"] >= LEAST)]
        for r, c in enumerate(("angle", "rate_unsigned")):
            a = ax[r, j]; a.fill_between(d.frame, d[f"{c} 5%"], d[f"{c} 95%"], color="#cde2fb", lw=0, label="middle 90%"); a.fill_between(d.frame, d[f"{c} 25%"], d[f"{c} 75%"], color="#86b6ef", lw=0, label="middle 50%"); a.plot(d.frame, d[f"{c} 50%"], color="#0d366b", lw=2, label="middle value")
        ax[2, j].plot(d.frame, d["plays left"], color=INK2, lw=1.8); ax[2, j].set_yscale("log"); ax[2, j].set_xlabel("frames since the snap"); ax[0, j].set_title(name(g)); ax[2, j].annotate(f"{d['plays left'].iloc[0]:,} at the snap", (.03, .08), xycoords="axes fraction", color=INK2)
    ax[0, 0].set(ylim=(0, 180), yticks=range(0, 181, 45)); ax[1, 0].set_ylim(0, None); ax[1, 6].legend(frameon=False, loc="upper right")
    ax[0, 0].set_ylabel(f"angle, degrees\n(0 = {WAY['words']})"); ax[1, 0].set_ylabel("rate of turn without its sign, deg/s"); ax[2, 0].set_ylabel("plays left (log)"); fig.suptitle(f"By frame since the snap, drawn while {LEAST} or more plays are left"); save(fig, od / "4_by_frame.png")


def two_rows(plays, titles, sup, f, od, mark=None):
    """Direction and rate from raw and smoothed x and y, with speed faint behind."""
    fig, ax = plt.subplots(2, len(plays), figsize=(3.6 * len(plays), 7), sharex="col", layout="constrained", squeeze=False)
    for j, d in enumerate(plays):
        for r in (0, 1):
            b = ax[r, j].twinx(); b.plot(d.frame, d.speed, color=INK2, lw=1.2, alpha=.35); b.set_ylim(0, 12); b.grid(False); b.tick_params(labelright=j == len(plays) - 1, length=0)
            if j == len(plays) - 1: b.set_ylabel("speed, yd/s (faint gray)")
            ax[r, j].set_zorder(b.get_zorder() + 1); ax[r, j].patch.set_visible(False); ax[r, j].tick_params(labelleft=j == 0)
        ax[0, j].plot(*past_north(d.frame, d.raw_direction), color=ORANGE, lw=1.3, label="raw x and y"); ax[0, j].plot(*past_north(d.frame, d.direction), color=BLUE, lw=1.7, label="smoothed (S1)"); ax[0, j].set(ylim=(0, 360), yticks=range(0, 361, 90), title=titles[j])
        rate_line(ax[1, j], d.frame, d.raw_rate, color=ORANGE, lw=1.2); rate_line(ax[1, j], d.frame, d.rate, color=BLUE, lw=1.7); rate_axis(ax[1, j]); ax[1, j].set_xlabel("frames since the snap")
        if mark is not None:
            for r in (0, 1): ax[r, j].axvline(mark[j], color=INK, lw=1, ls=":")
    ax[0, 0].legend(frameon=False); ax[0, 0].set_ylabel(f"direction, degrees\n(90 = {WAY['words']})"); ax[1, 0].set_ylabel("rate of turn, deg/s"); fig.suptitle(sup); save(fig, od / f)


# ---------------------------------------------------------------- tables
def tables(F, E):
    pos = list(POS); T = pd.concat([spread(d, n) for n, d in (("all", F), ("over 1 yd/s", F[F.speed > 1]), ("over 2 yd/s", F[F.speed > 2]))], ignore_index=True)
    low = F.assign(a=F.speed < 1, b=F.speed < 2, c=F.direction.isna(), d=F.rate.isna()).groupby("position").agg(frames=("a", "size"), a=("a", "mean"), b=("b", "mean"), c=("c", "sum"), d=("d", "sum")).loc[pos].reset_index()
    low = pd.concat([low, pd.DataFrame([{"position": "all 7, counted equally", "frames": len(F), "a": low.a.mean(), "b": low.b.mean(), "c": low.c.sum(), "d": low.d.sum()}])]); low[["a", "b"]] *= 100
    low.columns = ["position", "frames", "% under 1 yd/s", "% under 2 yd/s", "no direction (exactly still)", "no rate of turn"]
    V = F[F.speed > 1].copy(); V["off"] = short_way(V.direction - V.vendor); V["size"] = V.off.abs(); r = []
    for g, d in [(name(g), V[V.position == g]) for g in POS] + [("all frames together", V)]:
        big = d["size"] > 30; r.append({"position": g, "frames over 1 yd/s": len(d), "middle, with sign": d.off.median(), "middle size": d["size"].median(), "95% of sizes under": d["size"].quantile(.95), "over 30°": int(big.sum()), "% over 30°": big.mean() * 100, "of those, under 2 yd/s": int((big & (d.speed < 2)).sum())})
    vendor = pd.DataFrame(r); left = F.groupby("play").frame.transform("max") - F.frame; r = []
    for lim in (FAST, VERY_FAST):
        q = F.rate_unsigned > lim; r.append({"rate of turn": f"over {lim} deg/s", "frames": int(q.sum()), "% of all": q.mean() * 100, "plays": F.play[q].nunique(), "within 4 frames of a jump": int((q & F.near_jump).sum()), "under 1 yd/s": int((q & (F.speed < 1)).sum()), "1 to 2 yd/s": int((q & F.speed.between(1, 2)).sum()), "over 2 yd/s": int((q & (F.speed > 2)).sum()),
                                             "in the last 3 frames": int((q & (left < 3)).sum()), "from raw x and y": int((F.raw_rate.abs() > lim).sum())} | {g: int((q & (F.position == g)).sum()) for g in POS})
    odd = pd.DataFrame(r); X = F.assign(d=np.abs(short_way(F.direction - F.raw_direction)), r=(F.rate - F.raw_rate).abs()); sm = []
    for n, h in (("all", X), ("over 1 yd/s", X[X.speed > 1])):
        a = h.groupby("position")[["d", "r"]]; t = pd.concat([a.median(), a.quantile(.95)], axis=1).loc[pos].reset_index(); t.columns = ["position", "direction: middle difference", "rate: middle difference", "direction: 95% of frames under", "rate: 95% of frames under"]; t.insert(0, "frames used", n); sm.append(t)
    E = pd.DataFrame(E, columns=["before", "d", "r"]); q95 = lambda v: v.quantile(.95); e = E.groupby("before").agg(plays=("d", "size"), d50=("d", "median"), d95=("d", q95), r50=("r", "median"), r95=("r", q95)).reset_index(); e["before"] = ["last frame", "one before", "two before"]
    e.columns = ["frame", "plays", "direction: middle change", "direction: 95% of frames under", "rate: middle change", "rate: 95% of frames under"]
    bands = [-1, .5, 1, 2, 4, 6, 8, 99]; names = ["under 0.5", "0.5 to 1", "1 to 2", "2 to 4", "4 to 6", "6 to 8", "over 8"]
    g = F.groupby([pd.cut(F.speed, bands, labels=names).rename("speed, yd/s"), "position"], observed=True).rate_unsigned; by_speed = g.quantile(.95).unstack()[pos].reset_index()
    return T, low, vendor, odd, pd.concat(sm), e, by_speed


def run(od, cfg):
    """All numbers, tables and plots into od. Returns every frame and the plays."""
    F, E, u, W = build(cfg)
    F[["player", "play", "position", "frame", "direction", "angle", "signed_angle", "rate", "rate_unsigned", "speed"]].rename(columns={"rate": "rate_of_turn", "rate_unsigned": "rate_of_turn_unsigned"}).to_parquet(od / "vectors.parquet", index=False)
    shown = pick(u, np.random.default_rng(0)); P = {i: d for i, d in F[F.play.isin([i for v in shown.values() for i in v])].groupby("play")}
    B = by_frame(F); B.to_csv(od / "by_frame.csv", index=False, float_format="%.3f")
    tops = [d.sort_values("rate_unsigned", ascending=False).drop_duplicates("play").head(6) for d in (F, F[F.speed > 1])]; counts = F.position.value_counts().to_dict(); jobs = []
    with workers() as pool:                                                               # plots do not depend on each other
        go = lambda f, *a: jobs.append(pool.apply_async(f, a)); go(plot_single, P, shown, od); go(plot_lines, P, shown, od); go(plot_by_frame, B, od)
        first = [(g, shown[g][0]) for g in POS if g != "LB"]; go(two_rows, [P[i] for _, i in first], [f"{g}, play {i}" for g, i in first], "Smoothing check: the same plays from raw and from smoothed x and y. Triangles: the rate is outside the plot.", "5_smoothing_check.png", od)
        for t, n, f in zip(tops, ("all frames", "frames over 1 yd/s"), ("6_largest_rates.png", "6_largest_rates_over_1_yds.png")):
            go(two_rows, [F[F.play == w.play] for w in t.itertuples()], [f"{w.position}, play {w.play}\nframe {w.frame}: {w.rate:+.0f} deg/s at {w.speed:.2f} yd/s" for w in t.itertuples()], f"The largest rates of turn, {n}, one per play (dotted line)", f, od, t.frame.tolist())
        for cx, cy, lab, f in (("angle", "rate", f"{A_BIN}° by {R_BIN} deg/s", "2a_angle_rate"), ("angle", "speed", f"{A_BIN}° by {S_BIN} yd/s", "2b_angle_speed"), ("speed", "rate", f"{S_BIN} yd/s by {R_BIN} deg/s", "2c_speed_rate")):
            go(plot_density, density(F, cx, cy), counts, lab, f, od)
        T, low, vendor, odd, sm, e, by_speed = tables(F, E); [j.get() for j in jobs]
    T.to_csv(od / "spread.csv", index=False, float_format="%.3f")
    for n, t in (("flipped", W), ("slow_frames", low), ("vendor_check", vendor), ("impossible_looking", odd), ("smoothing", sm), ("play_end", e), ("rate_by_speed", by_speed)):
        t.to_csv(od / f"{n}.csv", index=False, float_format="%.3f")
    pd.concat([t.assign(among=n) for t, n in zip(tops, ("all frames", "over 1 yd/s"))])[["among", "position", "play", "player", "frame", "rate", "raw_rate", "speed", "near_jump"]].to_csv(od / "largest_rates.csv", index=False, float_format="%.3f")
    (od / "counts.json").write_text(json.dumps({"plays": F.play.nunique(), "players": F.player.nunique(), "frames": len(F), "jumps": int(F.jump.sum()), "jump_plays": int(F.play[F.jump].nunique()), "near_jump": int(F.near_jump.sum()), "still_plays": int(F.play[F.direction.isna()].nunique()), "shown": shown}, indent=1))
    return F, u


def main():
    cfg = load_config(); od = out_dir(cfg, "reports", "angle", "explore"); run(od, cfg); report(od)


# ---------------------------------------------------------------- report
SUMMARY = """## What the plots show

- **Two groups of positions start in opposite directions.** EDGE, DL and OL start by moving back toward the offense's own end zone: their middle angle is 141 to 165 degrees for the first 2 s. WR, TE and DB mostly move the way the offense goes: 14 to 58 degrees.
- **EDGE, DL and OL then turn around between about 2.5 and 4 s.** Their middle angle falls from about 135 to 147 at 2.5 s to about 60 to 70 at 4 s, and to about 45 at 5 s. Their middle rate of turn is highest at about 3 s (42 to 46 deg/s).
- **WR, TE and DB drift the other way.** From 2 s to 4 s the middle angle goes from 22 to 59 for WR, 34 to 62 for TE and 33 to 72 for DB.
- **Rate of turn depends strongly on speed.** At 4 to 6 yd/s, 95% of frames turn slower than 41 to 62 deg/s, depending on position. Under 0.5 yd/s that number is 559 to 729 deg/s.
- **Nearly all impossible-looking rates are on slow frames.** 9,823 frames (1.0%) are over 360 deg/s, and 9,774 of them are under 1 yd/s. Only 1 is over 2 yd/s. Only 10 are near a jump in the tracked position. When a player is almost still, tracking wobble can swing the direction, and so can a real stop and turn. These numbers don't separate the two.
- **How much of each position is slow varies a lot.** 52% of OL frames are under 2 yd/s, against 19% for WR.
- **The all-frames plots look like one connected cloud** at every position, but most have more than one dark area along the angle (for EDGE, DL and OL: near 180, and a weaker one below about 75). No test for separate groups was run.
- **Our direction agrees with the vendor's:** the middle difference is 0.7 degrees on frames over 1 yd/s. 171 of 840,600 frames differ by more than 30 degrees, and 140 of those are under 2 yd/s."""


FIRST = {"title": "# Angle layer: a first look at angle and rate of turn", "summary": SUMMARY, "column": "mirrored (defense)", "flip": "Plays going left were flipped so every offense goes left to right.",
         "defs": ["- **Angle:** 0 = moving the way the offense goes, 90 = straight to a sideline, 180 = straight back. Left and right count the same.", "- **Signed angle:** the same, but plus = clockwise from the offense's way and minus = the other side.", "- **Rate of turn:** how fast the direction changes, in deg/s. Plus = clockwise."],
         "care": ["- **Signed angle is on a circle:** -180 and 180 are the same way. EDGE, DL and OL are often near both ends, so their middle signed angle (near 0) is not a common direction for them.", "- **Defense is mirrored,** so clockwise for a defender in these files is counterclockwise on the field."],
         "mirror": "- **Mirroring the defense only swaps their sides.** The flip alone already puts \"the same way as the offense\" at 90 for them. Angle and unsigned rate don't change."}


def report(od, X=FIRST, extra=()):
    """X: the sentences that depend on what 0 means. extra: more sections, before the impossible-looking values."""
    c = json.loads((od / "counts.json").read_text()); t = {n: pd.read_csv(od / f"{n}.csv") for n in ("flipped", "slow_frames", "vendor_check", "impossible_looking", "smoothing", "play_end", "rate_by_speed", "largest_rates", "spread")}
    pics = lambda n: ", ".join(f"[{g}]({n}_{g}.png)" for g in POS); cols = ["position", "players", "plays", "frames", "lowest", *PCT.values(), "highest"]
    sp = lambda sub, w: md(t["spread"].query("`frames used` == @sub and what == @w")[cols], ".1f"); big = t["largest_rates"].astype({"play": str, "player": str}).rename(columns={"rate": "rate, deg/s", "raw_rate": "rate from raw, deg/s", "speed": "speed, yd/s", "near_jump": "near a jump"})
    L = [X["title"], "", f"{c['plays']:,} game plays, {c['players']} development players, {c['frames']:,} frames. Look only: nothing was cut, sorted, removed, typed or scored. Settings: LOG.md, 2026-12-23. **LB has only 2 players.**", "",
         *X["defs"], "", X["summary"], "",
         "## Read these with care", "", X["care"][0],
         "- **Angle is folded at 0 and 180.** A player who turns steadily through straight ahead gives an angle that falls to 0 and rises again, with no change in his turning.", "- **The sign of the rate is not \"angle going up\".** Clockwise raises the angle on one side and lowers it on the other.",
         X["care"][1], "- **Rate can't read over 900 deg/s** (1,800 on the last frame), because the shortest way around is never more than 180 degrees.", "",
         "## Plays flipped", "", X["flip"], "", md(t["flipped"].fillna(""), ".1f"), "", "## Slow frames", "", md(t["slow_frames"], ".1f"), "",
         f"The frames with no direction ({c['still_plays']} plays) have a smoothed velocity of exactly 0. They are blank in the file and left out of the tables below. Nothing was filled in.", ""]
    for sub in ("all", "over 1 yd/s", "over 2 yd/s"):
        L += [f"## Spread by position, {'all frames' if sub == 'all' else 'only frames ' + sub}", ""] + (["Every frame counts the same inside a position. 5% to 95% is the middle 90%.", ""] if sub == "all" else ["Only the frame itself has to be this fast. Its rate still uses the frames before and after it.", ""] if sub == "over 1 yd/s" else [])
        for w, n in WHAT.items(): L += [f"**{n[0].upper() + n[1:]}**", "", sp(sub, w), ""]
    L += ["## Rate of turn by speed", "", "95% of frames turn slower than this, in deg/s (sign ignored):", "", md(t["rate_by_speed"], ".0f"), "",
          "## Plots", "", f"1. Single plays, 6 per position (LB: 3 from each of its 2 players), the same plays as in the speed explore: {pics('1_single_plays')}",
          "2. All frames, log color: angle and rate of turn ([everyone](2a_angle_rate_everyone.png), [each position](2a_angle_rate_positions.png)), angle and speed ([everyone](2b_angle_speed_everyone.png), [each position](2b_angle_speed_positions.png)), speed and rate of turn ([everyone](2c_speed_rate_everyone.png), [each position](2c_speed_rate_positions.png)).",
          f"3. The same plays as lines: {pics('3_plays_as_lines')}", f"4. [By frame since the snap](4_by_frame.png), drawn while {LEAST} or more plays are left. Every frame is in by_frame.csv. Later frames come only from long plays, so a change late in the plot can also be a change in which plays are left.",
          "5. [Smoothing check](5_smoothing_check.png)", "6. The largest rates of turn: [all frames](6_largest_rates.png), [frames over 1 yd/s](6_largest_rates_over_1_yds.png)", "",
          "Rates are drawn from -360 to 360 deg/s so the middle can be seen. About 1% of frames are outside: the share is written on each all-frames plot, and single plays mark them at the edge. In the angle and speed plots, the darker box at 90 degrees near speed 0 comes from positions being saved to 0.01 yd: a player who is almost still often moves only in y.", "",
          *extra, "## Impossible-looking values", "", "Limits set before running: 360 and 720 deg/s, sign ignored. None was removed.", "", md(t["impossible_looking"]), "", f"Jumps are found as in the speed explore: a raw step that differs from the vendor's own speed by more than 3 yd/s ({c['jumps']} steps in {c['jump_plays']} plays, the same as there).", "",
          "The largest, one per play:", "", md(big.astype({"rate from raw, deg/s": object}).fillna("blank"), ".2f"), "", "## Against the vendor's direction", "", "Ours minus the vendor's, shortest way, in degrees. Frames over 1 yd/s. The vendor's direction is used only for this check.", "", md(t["vendor_check"], ".3f"), "",
          "## Smoothing", "", "Size of the difference between raw and smoothed (S1). Direction in degrees, rate in deg/s:", "", md(t["smoothing"], ".1f"), "", "The raw positions are already smooth when they come from the vendor, so 'raw' here is not unprocessed tracking.", "",
          "**The last two frames of a play are less certain,** because the play is cut at its end before smoothing. This is how much they change if the later frames are used:", "", md(t["play_end"], ".1f"), "",
          "## Small choices", "", "- **Rate of turn in the plots is the signed one,** except by frame, which uses the size as you asked.", "- **Boxes:** 5 degrees, 20 deg/s and 0.25 yd/s. \"Everyone\" counts the 7 positions equally.", "- **The first frame's rate uses the frame before the snap,** as acceleration does in the speed layer.",
          "- **Added to what you asked for:** the largest rates among frames over 1 yd/s, the smoothing table for frames over 1 yd/s, and the table of rate by speed.", X["mirror"], "",
          "## Files", "", "- vectors.parquet: one row per frame with player, play, position, frame, direction, angle, signed_angle, rate_of_turn, rate_of_turn_unsigned, speed.", "- spread.csv, by_frame.csv, and one csv per table above.", ""]
    (od / "report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
