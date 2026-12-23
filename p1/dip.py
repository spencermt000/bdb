"""Hartigan's dip test of unimodality (Hartigan & Hartigan 1985), ported from the algorithm in R's diptest C code
(1-based indices kept), with a uniform-null table built by simulation and a player-cluster effective n
(design_types.md R1).
"""
from pathlib import Path

import numpy as np
from numba import njit

TABLE_N = np.array([10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000, 2000, 5000])
TABLE_SIMS = 50000


@njit(cache=True)
def dip_sorted(xs):
    """Dip statistic of a sorted 1-D sample."""
    n = len(xs)
    if n < 2 or xs[n - 1] == xs[0]:
        return 0.0
    x = np.empty(n + 1); x[1:] = xs
    mn = np.zeros(n + 1, np.int64); mj = np.zeros(n + 1, np.int64)
    gcm = np.zeros(n + 2, np.int64); lcm = np.zeros(n + 2, np.int64)
    low, high = 1, n
    dip = 1.0
    mn[1] = 1
    for j in range(2, n + 1):
        mn[j] = j - 1
        while True:
            mnj = mn[j]; mnmnj = mn[mnj]
            if mnj == 1 or (x[j] - x[mnj]) * (mnj - mnmnj) < (x[mnj] - x[mnmnj]) * (j - mnj):
                break
            mn[j] = mnmnj
    mj[n] = n
    for k in range(n - 1, 0, -1):
        mj[k] = k + 1
        while True:
            mjk = mj[k]; mjmjk = mj[mjk]
            if mjk == n or (x[k] - x[mjk]) * (mjk - mjmjk) < (x[mjk] - x[mjmjk]) * (k - mjk):
                break
            mj[k] = mjmjk
    while True:
        ic = 1; gcm[1] = high
        while gcm[ic] > low:
            i1 = gcm[ic]; ic += 1; gcm[ic] = mn[i1]
        l_gcm = ic
        ic = 1; lcm[1] = low
        while lcm[ic] < high:
            i1 = lcm[ic]; ic += 1; lcm[ic] = mj[i1]
        l_lcm = ic
        ig = l_gcm; ih = l_lcm; ix = l_gcm - 1; iv = 2
        d = 0.0
        if l_gcm != 2 or l_lcm != 2:
            while True:
                gcmix = gcm[ix]; lcmiv = lcm[iv]
                if gcmix > lcmiv:
                    gcmi1 = gcm[ix + 1]
                    dx = (lcmiv - gcmi1 + 1) - (x[lcmiv] - x[gcmi1]) * (gcmix - gcmi1) / (x[gcmix] - x[gcmi1])
                    iv += 1
                    if dx >= d:
                        d = dx; ig = ix + 1; ih = iv - 1
                else:
                    lcmiv1 = lcm[iv - 1]
                    dx = (x[gcmix] - x[lcmiv1]) * (lcmiv - lcmiv1) / (x[lcmiv] - x[lcmiv1]) - (gcmix - lcmiv1 - 1)
                    ix -= 1
                    if dx >= d:
                        d = dx; ig = ix + 1; ih = iv
                if ix < 1:
                    ix = 1
                if iv > l_lcm:
                    iv = l_lcm
                if gcm[ix] == lcm[iv]:
                    break
        else:
            d = 1.0
        if d < dip:
            break
        dip_l = 0.0
        for j in range(ig, l_gcm):
            max_t = 1.0
            j0 = gcm[j]; j1 = gcm[j + 1]
            if j0 - j1 > 1 and x[j0] != x[j1]:
                C = (j0 - j1) / (x[j0] - x[j1])
                for jj in range(j1, j0 + 1):
                    t = (jj - j1 + 1) - (x[jj] - x[j1]) * C
                    if max_t < t:
                        max_t = t
            if dip_l < max_t:
                dip_l = max_t
        dip_u = 0.0
        for j in range(ih, l_lcm):
            max_t = 1.0
            j0 = lcm[j]; j1 = lcm[j + 1]
            if j1 - j0 > 1 and x[j1] != x[j0]:
                C = (j1 - j0) / (x[j1] - x[j0])
                for jj in range(j0, j1 + 1):
                    t = (x[jj] - x[j0]) * C - (jj - j0 - 1)
                    if max_t < t:
                        max_t = t
            if dip_u < max_t:
                dip_u = max_t
        dipnew = max(dip_l, dip_u)
        if dip < dipnew:
            dip = dipnew
        if low == gcm[ig] and high == lcm[ih]:
            break
        low = gcm[ig]; high = lcm[ih]
    return dip / (2 * n)


def dip(x):
    return dip_sorted(np.sort(np.asarray(x, float)))


@njit(cache=True)
def _sim(n, sims, seed):
    np.random.seed(seed)
    out = np.empty(sims)
    for s in range(sims):
        out[s] = dip_sorted(np.sort(np.random.random(n)))
    return out


def null_table(path=None):
    """sqrt(n) * dip under the uniform null, TABLE_SIMS draws per n in TABLE_N (sorted per n). Cached on disk."""
    path = Path(path or Path(__file__).resolve().parents[1] / "out" / "data" / "dip_null.npz")
    if path.exists():
        z = np.load(path)
        return z["n"], z["t"]
    T = np.stack([np.sort(np.sqrt(n) * _sim(int(n), TABLE_SIMS, 7 + i)) for i, n in enumerate(TABLE_N)])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, n=TABLE_N, t=T)
    return TABLE_N, T


def pvalue(D, n_eff, table):
    """P(sqrt(n) dip >= sqrt(n_eff) D) under the uniform null at n_eff (interpolated in log n; beyond the largest n,
    the largest n's distribution, sqrt(n) dip being nearly stable there). Floor 1 / (TABLE_SIMS + 1)."""
    tn, T = table
    s = np.sqrt(n_eff) * D
    ps = np.array([(np.sum(row >= s) + 1) / (len(row) + 1) for row in T])
    if n_eff >= tn[-1]:
        return float(ps[-1])
    if n_eff <= tn[0]:
        return float(ps[0])
    return float(np.exp(np.interp(np.log(n_eff), np.log(tn), np.log(ps))))


def n_eff(proj, player, rng, boots=200):
    """Effective n with players as the unit: N / DEFF, DEFF = largest (over the quartiles) ratio of the player-cluster
    bootstrap variance of the ECDF to its iid variance; kept within [number of players, N]."""
    N = len(proj); up, pc = np.unique(player, return_inverse=True); P = len(up)
    if P < 2:
        return 1.0
    deff = 1.0
    for q in (0.25, 0.5, 0.75):
        ind = (proj <= np.quantile(proj, q)).astype(float)
        s = np.bincount(pc, ind, P); c = np.bincount(pc, minlength=P).astype(float)
        means = np.empty(boots)
        for b in range(boots):
            k = np.bincount(rng.integers(0, P, P), minlength=P)
            means[b] = (k * s).sum() / max((k * c).sum(), 1.0)
        v_iid = ind.mean() * (1 - ind.mean()) / N
        if v_iid > 0:
            deff = max(deff, means.var() / v_iid)
    return float(np.clip(N / deff, P, N))
