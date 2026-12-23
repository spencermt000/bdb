"""Types by splitting (design_types.md, with Revision 1). No number of types is given anywhere.

One tree: players split into halves A / B (stratified by group). At a node, mirrored 2-means on A finds the split; the
second centre is taken as is or mirrored, whichever is nearer the first (reorient); every segment is oriented
towards its nearest centre; oriented B segments are projected on the shrinkage-LDA direction (from A); Hartigan's dip on
that projection, p-value at n_eff with players as the unit (dip.n_eff). A split counts if p < 0.05 / m, m = number
of tests in the tree (fixed point). A passing split with a side under 1% of all segments or under 10 players is a
"possible type" (listed, not recursed, not a type). Many halvings -> hold-up rates -> majority-rule consensus.
"""
import numpy as np

from . import dip as DIP
from .scoring import assign, mirror_kmeans

ALPHA, MIN_SHARE, MIN_PLAYERS = 0.05, 0.01, 10
MIN_TEST_SEG, MIN_TEST_PLAYERS = 40, 5
LDA_LAMBDA, N_INIT, J_MATCH, CONSENSUS = 0.1, 10, 0.5, 0.5


def NOSIGN(sgn):
    return np.zeros_like(sgn, dtype=bool)


def halves(player, group, rng):
    """Random player halves, stratified by group -> boolean mask of segments in A."""
    up = np.unique(player); g_of = {}
    for p, g in zip(player, group):
        g_of.setdefault(p, g)
    inA = set()
    for g in sorted(set(g_of.values())):
        ps = np.array([p for p in up if g_of[p] == g]); ps = ps[rng.permutation(len(ps))]
        inA |= set(ps[: (len(ps) + rng.integers(0, 2)) // 2])
    return np.isin(player, list(inA))


def _align(Z, flip, sgn):
    Y = Z.copy(); Y[np.ix_(flip, sgn)] *= -1
    return Y


def reorient(C, sgn):
    """Take the second centre as is or mirrored, whichever is nearer the first: a centre and the mirror image of
    the other are the same type, so the split is measured between the nearer pair (a type and its own mirror image
    collapse to one centre instead of making a gap by construction)."""
    c1m = C[1].copy(); c1m[sgn] *= -1
    if ((c1m - C[0]) ** 2).sum() < ((C[1] - C[0]) ** 2).sum():
        C = np.stack([C[0], c1m])
    return C


def align_to(Z, c0, sgn):
    """Orient every row as is or mirrored, whichever is nearer the node's mirrored mean c0 (one orientation per
    node: a type and its mirror image always land together)."""
    Zm = Z.copy(); Zm[:, sgn] *= -1
    flip = ((Zm - c0) ** 2).sum(1) < ((Z - c0) ** 2).sum(1)
    return np.where(flip[:, None], Zm, Z)


class Tree:
    """One tree for one (A, B) division. Splits found on A are cached by node path, so regrowing at a new alpha
    re-uses them."""

    def __init__(self, Z, sgn, w, player, group, A, table, seed=0):
        self.Z, self.sgn, self.w, self.player, self.group = Z, sgn, w, player, group
        self.A, self.table, self.seed = A, table, seed
        self.N = len(Z); self.cache = {}

    def _find_test(self, path, ia, ib):
        if path in self.cache:
            return self.cache[path]
        Z, sgn = self.Z, self.sgn
        res = {"tested": False}
        if (len(ia) >= MIN_TEST_SEG and len(ib) >= MIN_TEST_SEG and len(np.unique(self.player[ib])) >= MIN_TEST_PLAYERS
                and len(np.unique(self.player[ia])) >= MIN_TEST_PLAYERS):
            C, _, _, _ = mirror_kmeans(Z[ia], sgn, 2, w=self.w[ia], n_init=N_INIT, seed=self.seed)
            C = reorient(C, sgn)
            la, fa, _ = assign(Z[ia], C, sgn)
            Ya = _align(Z[ia], fa, sgn); wa = self.w[ia]
            c0 = None
            if (np.bincount(la, minlength=2) > 0).all():
                R = Ya - C[la]
                Sw = (R * wa[:, None]).T @ R / wa.sum()
                Sw += LDA_LAMBDA * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
                u = np.linalg.solve(Sw, C[0] - C[1])
                lb, fb, _ = assign(Z[ib], C, sgn)
                proj = _align(Z[ib], fb, sgn) @ u
                D = DIP.dip(proj)
                rng = np.random.default_rng(self.seed * 7919 + len(path))
                ne = DIP.n_eff(proj, self.player[ib], rng)
                res = {"tested": True, "C": C, "c0": c0, "la": la, "lb": lb, "D": D, "n_eff": ne,
                       "p": DIP.pvalue(D, ne, self.table)}
        self.cache[path] = res
        return res

    def grow(self, m_hat):
        ia0 = np.flatnonzero(self.A); ib0 = np.flatnonzero(~self.A)
        nodes, stack, m = [], [("r", ia0, ib0, None)], 0
        while stack:
            path, ia, ib, parent = stack.pop()
            r = self._find_test(path, ia, ib)
            node = {"path": path, "parent": parent, "nA": len(ia), "nB": len(ib), "tested": r["tested"],
                    "passed": False, "kept": False, "possible": False}
            if r["tested"]:
                m += 1
                node.update(p=r["p"], D=r["D"], n_eff=r["n_eff"], C=r["C"], c0=r["c0"])
                if r["p"] < ALPHA / m_hat:
                    node["passed"] = True
                    sides = []
                    for k in (0, 1):
                        sa, sb = ia[r["la"] == k], ib[r["lb"] == k]
                        allk = np.r_[sa, sb]
                        sides.append({"seg": len(allk), "players": len(np.unique(self.player[allk])),
                                      "groups": {str(g): int(c) for g, c in
                                                 zip(*np.unique(self.group[allk], return_counts=True))},
                                      "sa": sa, "sb": sb})
                    small = [s["seg"] < MIN_SHARE * self.N or s["players"] < MIN_PLAYERS for s in sides]
                    node["sides"] = [{k: v for k, v in s.items() if k not in ("sa", "sb")} for s in sides]
                    if any(small):
                        node["possible"] = True
                    else:
                        node["kept"] = True
                        for k in (0, 1):
                            stack.append((path + str(k), sides[k]["sa"], sides[k]["sb"], path))
            nodes.append(node)
        return nodes, m

    def fit(self):
        m_hat = 1
        for _ in range(20):
            nodes, m = self.grow(m_hat)
            if m <= m_hat:
                break
            m_hat = m
        self.nodes, self.m = nodes, m_hat
        return self


def descend(tree, Zref, sgn):
    """Reference membership of every node of a fitted tree -> {path: index array}."""
    out = {"r": np.arange(len(Zref))}
    byp = {n["path"]: n for n in tree.nodes}
    order = sorted(byp, key=len)
    for path in order:
        n = byp[path]
        if n["kept"]:
            idx = out[path]
            lab = assign(Zref[idx], n["C"], sgn)[0] if len(idx) else np.zeros(0, int)
            out[path + "0"], out[path + "1"] = idx[lab == 0], idx[lab == 1]
    return out


def _jac(a, b):
    if len(a) == 0 and len(b) == 0:
        return 1.0
    i = np.intersect1d(a, b, assume_unique=True).size
    return i / (len(a) + len(b) - i)


def splits_of(tree, memb, kind="kept"):
    out = []
    for n in tree.nodes:
        if n[kind]:
            p = n["path"]
            if kind == "kept":
                out.append({"path": p, "P": memb[p], "C": (memb[p + "0"], memb[p + "1"]), "node": n})
            else:
                out.append({"path": p, "P": memb.get(p, np.zeros(0, int)), "node": n})
    return out


def match(s, t_splits):
    """Does split s hold up in a tree with splits t_splits (parent J >= 0.5, children paired J >= 0.5)?"""
    for u in t_splits:
        if _jac(s["P"], u["P"]) >= J_MATCH:
            a = min(_jac(s["C"][0], u["C"][0]), _jac(s["C"][1], u["C"][1]))
            b = min(_jac(s["C"][0], u["C"][1]), _jac(s["C"][1], u["C"][0]))
            if max(a, b) >= J_MATCH:
                return True, a >= b
    return False, None


def holdup(all_splits):
    """Share of the other trees in which each split holds up."""
    T = len(all_splits); rows = []
    for t, ss in enumerate(all_splits):
        for s in ss:
            k = sum(match(s, all_splits[u])[0] for u in range(T) if u != t)
            rows.append({"tree": t, "path": s["path"], "holdup": k / max(T - 1, 1), "parent_n": len(s["P"]),
                         "child_n": (len(s["C"][0]), len(s["C"][1])), "p": s["node"]["p"]})
    return rows


def consensus(all_splits, n_ref, min_size=1):
    """Majority-rule consensus tree on the reference set -> leaf label per reference segment, list of
    (node size, support) for kept consensus splits."""
    T = len(all_splits)
    lab = np.zeros(n_ref, int); nxt = 1; kept = []
    stack = [(np.arange(n_ref), 0)]
    while stack:
        N, leaf = stack.pop()
        if len(N) < 2 * min_size:
            continue
        cand = []
        for t, ss in enumerate(all_splits):
            best = None
            for s in ss:
                j = _jac(N, s["P"])
                if j >= J_MATCH and (best is None or j > best[0]):
                    best = (j, s)
            if best:
                c0 = np.intersect1d(best[1]["C"][0], N); c1 = np.intersect1d(best[1]["C"][1], N)
                cand.append((t, c0, c1))
        if len(cand) < CONSENSUS * T:
            continue
        best_r, best_m = None, -1
        for i, (_, a0, a1) in enumerate(cand):
            mm = []
            for (_, b0, b1) in cand:
                s1 = min(_jac(a0, b0), _jac(a1, b1)); s2 = min(_jac(a0, b1), _jac(a1, b0))
                mm.append(max(s1, s2) >= J_MATCH)
            if sum(mm) > best_m:
                best_m, best_r = sum(mm), i
        if best_m < CONSENSUS * T:
            continue
        _, a0, a1 = cand[best_r]
        votes = np.zeros((n_ref, 2))
        for (_, b0, b1) in cand:
            s1 = min(_jac(a0, b0), _jac(a1, b1)); s2 = min(_jac(a0, b1), _jac(a1, b0))
            if max(s1, s2) < J_MATCH:
                continue
            x0, x1 = (b0, b1) if s1 >= s2 else (b1, b0)
            votes[x0, 0] += 1; votes[x1, 1] += 1
        side = votes[N].argmax(1)
        N0, N1 = N[side == 0], N[side == 1]
        if len(N0) < min_size or len(N1) < min_size:
            continue
        kept.append({"size": len(N), "support": best_m / T, "sizes": (len(N0), len(N1))})
        lab[N1] = nxt; nxt += 1
        stack += [(N0, lab[N0[0]]), (N1, lab[N1[0]])]
    return lab, kept


def run_trees(Z, sgn, w, player, group, n_halvings, seed, table, Zref=None):
    """n_halvings random halvings, both directions -> fitted trees, reference memberships."""
    Zref = Z if Zref is None else Zref
    rng = np.random.default_rng(seed); trees, membs = [], []
    for h in range(n_halvings):
        A = halves(player, group, rng)
        for d, mask in enumerate((A, ~A)):
            t = Tree(Z, sgn, w, player, group, mask, table, seed=seed * 1000 + 2 * h + d).fit()
            trees.append(t); membs.append(descend(t, Zref, sgn))
    return trees, membs


def group_weights(group, cap=None):
    g, inv, c = np.unique(group, return_inverse=True, return_counts=True)
    w = (1.0 / c)[inv]
    if cap is not None:
        w = np.minimum(w, cap)
    return w / w.mean()
