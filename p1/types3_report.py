"""v3.0 analyses 1: the report, from the saved tables (LOG.md, 2026-12-24).

    .venv/bin/python -m p1.types3_report     -> out/reports/v3/analyses/1_same_types/report.md"""
import pandas as pd

from .check1_setup_report import md
from .common import load_config, out_dir

LAYERS, LIMITS = ("speed", "angle"), (.5, .75, 1.)
SHOW = {"fixed and sliding": "**fixed and sliding**", "fixed and sliding without fixed": "**fixed and sliding without the fixed windows**", "fixed and a quarter of sliding": "fixed and a random quarter of sliding", "other start frame": "fixed and fixed, other start frame (6 pairs)", "other players, fixed": "other half of the players, fixed (5)", "other players, sliding": "other half of the players, sliding (5)", "fixed and sliding, same half": "**fixed and sliding, same half of the players** (10)", "sliding and a quarter of it": "sliding and a random quarter of it", "fixed, other random start": "fixed, other random start", "sliding, other random start": "sliding, other random start"}


def main():
    od = out_dir(load_config(), "reports", "v3", "analyses", "1_same_types"); rd = lambda f: pd.read_csv(od / f"{f}.csv"); G, D, S, P, A, K, C = map(rd, ("agreement", "differences", "sizes", "pairs", "types_and_partners", "near_the_line", "checks")); assert not C.wrong.any()
    g = G.set_index(["layer", "limit", "side", "group"]); d = D.set_index(["layer", "limit", "side", "a", "b"]).value
    v = lambda l, k, q, side="both": g.loc[(l, k, side, q)]; f = lambda x: f"{x:.2f}"; dv = lambda l, k, a, b: f"{d[l, k, 'both', a, b]:+.2f}"; heads = [(l, k) for l in LAYERS for k in LIMITS]; name = lambda l, k: f"{l.capitalize()} {k:g}"
    cell = lambda r: f(r.value) + (f" ({f(r.smallest)} to {f(r.largest)})" if r.pairs > 1 else "")
    main_ = md(pd.DataFrame([{"Two sets": SHOW[q], **{name(l, k): cell(v(l, k, q)) for l, k in heads}} for q in SHOW]))
    sides = md(pd.DataFrame([{"Two sets": SHOW[q], **{f"{name(l, k)}": " / ".join(f(v(l, k, q, s).value) for s in ("games", "combine")) for l, k in heads}} for q in SHOW]))
    F = P[(P.on == "fixed windows") & (P.side == "both")].groupby(["layer", "limit", "group"]).agreement.mean(); fixed = md(pd.DataFrame([{"Two sets": SHOW[q], **{name(l, k): f(F[l, k, q]) for l, k in heads}} for q in list(SHOW)[:7]]))
    s = S[(S.on == "all windows")].set_index(["layer", "limit", "set", "side"]); names = ("fixed", "fixed, 1 later", "fixed, 2 later", "fixed, 3 later", "sliding", "sliding, a quarter", "sliding without fixed")
    size = md(pd.DataFrame([{"Set": n, **{name(l, k): f"{r.types} / {r['hold 90%']} / {r['largest, %']:.0f}%" for l, k in heads for r in (s.loc[(l, k, n, "both")],)}} for n in names])); h = S[S.set.str.contains("half") & (S.on == "all windows")]; h = h.assign(kind=h.set.str.split(",").str[0]); U = h.groupby(["layer", "limit", "kind", "side"])["fit, unseen players, %"].mean()
    fit = md(pd.DataFrame([{"Types from": n, "Windows": w, **{name(l, k): f"{s.loc[(l, k, n, e), 'fit, %']:.1f} / {U[l, k, n, e]:.1f}" for l, k in heads}} for n in ("fixed", "sliding") for w, e in (("both", "both"), ("games", "games"), ("combine", "combine"))]))
    q = P[(P.on == "all windows") & (P.side == "both")]; n_ = q[[c for c in q if c.endswith("half the limit, %")]].mean(axis=1); T = q.assign(half=n_, gap=q[["a, typical gap", "b, typical gap"]].mean(axis=1)).groupby(["layer", "limit", "group"])[["half", "gap"]].mean(); near = md(pd.DataFrame([{"Two sets": SHOW[x], **{name(l, k): f"{T.loc[(l, k, x), 'half']:.0f}% / {T.loc[(l, k, x), 'gap']:.2f}" for l, k in heads}} for x in list(SHOW)[:7]]))
    none = int((~A["has a partner"]).sum()); lone = q[["a, types without", "b, types without"]].to_numpy().sum(); assert none == 0 and lone == 0
    sp = K[(K.layer == "speed")]; two = lambda st: sp[(sp.set == st) & sp["share of windows, %"].between(20, 23)]["outside, %"].iloc[0]; an = K[(K.layer == "angle") & K["share of windows, %"].between(44, 46)]["outside, %"]; ht = h[(h.side == "both") & (h.limit == 1) & (h.layer == "speed")]; six = {k: int((ht[ht.kind == k].types >= 6).sum()) for k in ("fixed", "sliding")}
    A1 = A[(A.layer == "speed") & (A.limit == 1)]; mid = [c for c in A1 if c.startswith("middle") and A1[c].notna().any()]; big = md(pd.DataFrame([{"Set": r["set"], "Type": r.type, "Share": f"{r['share, %']:.0f}%", "Closest in the other set": r["closest in the other set"], "Gap": f"{r.gap:.2f}", **{c.replace("middle ", ""): f"{r[c]:.1f}" for c in mid}} for _, r in A1.iterrows()]))
    z = P[(P.group == "other start frame") & (P.on == "all windows") & (P.side == "both") & (P.layer == "speed") & (P.limit == 1) & (P.a == "fixed")].agreement; lo, hi = z.min(), z.max(); worst = max(s.loc[(l, k, n, e), "fit, %"] - U[l, k, n, e] for l, k in heads for n in ("fixed", "sliding") for e in ("both", "games", "combine"))
    ov = "fixed and sliding without fixed"; st = "other start frame"; rng_ = lambda l, k, q: f"{f(v(l, k, q).smallest)} to {f(v(l, k, q).largest)}"
    (od / "report.md").write_text(f"""# Analysis 1: do fixed and sliding windows make different types?

These are **trial types** from the splitting rule, an experiment. Nothing here is picked. This is about the types only, not about which windows of a play get read: every set of types sorts the same 1,216,856 windows of 430 players.

**Agreement:** 1 = the two sets put the same windows together, 0 = chance.

## Plain answer

- **Angle: they are the same vocabulary, at every limit.** Fixed and sliding agree {f(v('angle', .5, 'fixed and sliding').value)}, {f(v('angle', .75, 'fixed and sliding').value)} and {f(v('angle', 1., 'fixed and sliding').value)} (limits 0.5, 0.75 and 1.0). That is at least as much as fixed windows agree with fixed windows that start 1 to 3 frames later ({f(v('angle', .5, st).value)}, {f(v('angle', .75, st).value)} and {f(v('angle', 1., st).value)}).
- **Speed at 0.75: the same too.** {f(v('speed', .75, 'fixed and sliding').value)}, against {f(v('speed', .75, st).value)} for another start frame and {f(v('speed', .75, 'other players, fixed').value)} to {f(v('speed', .75, 'other players, sliding').value)} for other players.
- **Speed at 0.5: about the same.** The difference is no larger than from another start frame ({f(v('speed', .5, 'fixed and sliding').value)} against {f(v('speed', .5, st).value)}), but on the same half of the players it is a bit larger than from other players ({f(v('speed', .5, 'fixed and sliding, same half').value)} against {f(v('speed', .5, 'other players, fixed').value)} to {f(v('speed', .5, 'other players, sliding').value)}).
- **Speed at 1.0: here they do differ more than fixed windows usually do among themselves** ({f(v('speed', 1., 'fixed and sliding').value)} against {f(v('speed', 1., st).value)}). It comes down to one group of windows with a high % of his top speed and little acceleration, which fixed splits in two and sliding doesn't. It sits right on the 5% line (see below). Fixed from frame 0 disagrees just as much with fixed windows that start later ({f(lo)} to {f(hi)}), so this isn't about sliding as such.
- **The shared windows made them look a bit more alike, but don't change the answer.** Without the fixed windows in sliding, speed goes from {f(v('speed', .5, 'fixed and sliding').value)}, {f(v('speed', .75, 'fixed and sliding').value)} and {f(v('speed', 1., 'fixed and sliding').value)} to {f(v('speed', .5, ov).value)}, {f(v('speed', .75, ov).value)} and {f(v('speed', 1., ov).value)}. Angle at 0.5 goes from {f(v('angle', .5, 'fixed and sliding').value)} to {f(v('angle', .5, ov).value)}, exactly the level of another start frame. The other two angle limits barely move.
- **No type of either set is without a close partner in the other,** at any limit. That test is easy to pass, so it says little by itself.

So for angle, and for speed at 0.5 and 0.75, choosing between fixed and sliding is mostly a choice about the reading (analyses 2 and 3), not about the types. For speed at 1.0 it also decides if one group is split.

**This can't show which set is better.** Two sets can be equally good and not agree.

## Agreement

The average, and in brackets the lowest and highest pair. The two sets always sort all sliding windows.

{main_}

- **Compare like with like.** Fixed against sliding goes with "other start frame". The rows with halves have half the data, so "same half of the players" goes with "other half of the players".
- **Another random start changes nothing,** except sliding angle at 0.5 ({f(v('angle', .5, 'sliding, other random start').value)}). So the differences above mostly come from the windows, not from the splitting's luck.
- **How sure:** redrawing players moves any of these numbers by at most {max((G.value - G.low).max(), (G.high - G.value).max()):.3f}. That only covers sorting with types that are already made. Making the types from other windows or players moves them far more, as the brackets show, so read small differences with care.
- **The start-frame rows change a little more than the start.** Fixed windows started later also miss the first 1 to 3 frames of every play. That is part of why 3 frames later agrees least with frame 0.
- With positions equal and games and combine half each, instead of every window the same, the picture is the same (`with weights` in `pairs.csv`).

### Minus another start frame

| | {' | '.join(name(l, k) for l, k in heads)} |
|:--|{'--:|' * 6}
| fixed and sliding | {' | '.join(dv(l, k, 'fixed and sliding', st) for l, k in heads)} |
| fixed and sliding without the fixed windows | {' | '.join(dv(l, k, ov, st) for l, k in heads)} |

Plus = fixed and sliding are *more* alike than two sets of fixed windows.

### Games / combine

{sides}

Speed agrees more in the combine than in games. The order of the rows is mostly the same.

### Sorting only the fixed windows

{fixed}

The same picture.

## Speed at 1.0: one group on the line

{big}

- Fixed types 3 and 5 are both closest to sliding type 3. The other types match almost exactly (gaps of 0.05 or less).
- A group is split when more than 5% of it is farther than the limit. For this group it is **{two('fixed'):.2f}% in fixed, so it is split, and {two('sliding'):.2f}% in sliding, so it isn't.** Fixed windows started 1, 2 or 3 frames later have {two('fixed, 1 later'):.2f}, {two('fixed, 2 later'):.2f} and {two('fixed, 3 later'):.2f}%, and don't split it either. So fixed from frame 0 is the odd one out.
- It isn't pure luck: made from half the players, {six['fixed']} of 10 fixed sets have 6 or more types, and {six['sliding']} of 10 sliding sets. A small real difference decides on which side of the line it falls. One likely reason, not tested: 6.3% of fixed windows start at frame 0, against 1.6% of sliding windows.
- **Angle at 1.0 has a group like that too.** It holds 45% of the windows, with {an.min():.2f} to {an.max():.2f}% outside. All full sets split it, but some halves don't, which is why other players only agree {f(v('angle', 1., 'other players, fixed').value)} there. So at 1.0 both layers depend on a very close call.

## Size

Types / types that hold 90% of the windows / share in the largest type.

{size}

None of these sets has a tiny type (under 10 players).

## Fit

Windows within the limit, in %. First with the types from all players, then with the types from half of them, on the other half's players.

{fit}

Fixed and sliding fit equally well. The types fit players they weren't made from almost as well (at most {worst:.1f} points less).

## Partners

Share of windows whose type has a partner within **half** the limit / typical gap to that partner. Within the whole limit it is 100% everywhere.

{near}

- Any set covers at least 97% of the windows within the limit, so a type nearly always has a close one in another set. That is why this is no strong test.
- There are no types without a partner to list. Every type with its partner and middle values: `types_and_partners.csv`.

## How it was made

- 29 sets per layer: fixed from frame 0, 1, 2 and 3, sliding, a random quarter of sliding, sliding without fixed, two with another random start, and 20 from halves of the players. The four features count the same. Limits 0.5, 0.75 and 1.0, split while more than 5% of a group is outside.
- Left out: still windows (type 0) and LB. Windows without 53 (1.7%) don't make angle types, and get the closest one by the other 3 features.
- Added after the first results: the closer look at the 5% line (`near_the_line.csv`).
- Checks: all {len(C)} OK. Types made a second time are the same, 420 windows typed again with separate code, features of 60 plays made again from the tracks, no test player and none of the 60 plays to mark.
- The types and every window's type: `../setup/`. Settings: `LOG.md`, 2026-12-24.
""")
    print((od / "report.md").read_text())


if __name__ == "__main__":
    main()
