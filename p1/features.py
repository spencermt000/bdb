"""Spec §5.2 candidate features, per progress step. `compute(steps, games=False)` -> DataFrame, one row per step.

Conventions
- Input: Prepped.steps (one trajectory; pieces are moving runs split by Still). Computed per piece; nothing crosses a
  Still span except C2 (running max over the whole trajectory).
- Point j = progress step j. Interval j = step j -> j + 1 (dpsi_j, ds_j, dt_j, dlogv_j); interval quantities are
  assigned to point j, so the last point of a piece has them NaN.
- psi = travel direction (rad, counter-clockwise, unwrapped). Signed features (sign flips under mirroring):
  A1, A3, A7, B5, D1, E_alat, E_turnacc, F1, F3. All others are mirror-invariant.
- Windowed features: suffix _w1.5 / _w3 / _w5 = centred window of W yd of progress = m = W / step_yd intervals,
  points [j - floor(m/2), j + m - floor(m/2)], clipped at the piece ends; NaN if fewer than ceil(m/2) intervals remain.

Definitions that had to be interpreted (spec gives a name only):
- A2 turn radius: r_j = ds_j / |dpsi_j|, log, clipped to [0.05, 100] yd (straight -> log 100).
- A5 spread of travel direction: circular SD sqrt(-2 ln R) of psi over the window points.
- A6 sharpness: sum over window intervals of kappa^2 ds with kappa = dpsi / max(ds, 0.05 yd) (bending energy; the floor
  keeps pivots finite); log1p.
- A7 change of curvature: k_j = sign(kappa) log1p(|kappa|); A7 = (k_{j+1} - k_j) / step_yd (per yard of progress).
- B2 straightness since the start: |pos_j - pos_0| / path length 0..j, from the start of the piece.
- B3 sideways deviation: max distance of window points from the chord (window start -> end); if the chord is < 0.1 yd,
  max distance from the chord midpoint.
- B4 spread of positions: radius of gyration sqrt(trace cov) of the window points.
- B5 angle between overall displacement and heading: wrap(atan2(displacement since piece start) - psi_j); NaN while
  the displacement is < 0.5 yd.
- C1 log speed uses max(speed, 0.5 yd/s) (the motion mask), so it stays finite through plants.
- C2 speed / highest speed so far: over the whole trajectory (all pieces), same 0.5 floor.
- C4 / C5 braking / drive load: sum of max(0, -C1) / max(0, C1) over the window.
- C7 = C1_j - C1_{j-1}.
- D1 direction of acceleration: atan2(dpsi, dlogv) (= atan2(a_normal, a_tangential), since a_n / a_t = v dpsi / dv);
  0 = driving, +-pi = braking, +-pi/2 = turning. Exactly tempo-free. Circular: compare with circular differences.
- D2 turning share of acceleration: |dpsi| / sqrt(dpsi^2 + dlogv^2).
- D3 deviation from coasting: over the window, |actual end - (start + v_start * elapsed time)| / path length.
- E (tempo versions, from step differences): E_speed (Vi38) speed; E_alat (Vi41) v * dpsi / dt; E_alat_sd (Vi2) window
  SD of E_alat; E_atot (Vi19) hypot(a_t, a_n); E_power (Vi14) v * a_t (per unit mass); E_acc_sd (Vi1) window SD of
  a_t; E_jerk (Vi3) (a_t,j+1 - a_t,j) / dt_j; E_turnacc (Vi23) (omega_j+1 - omega_j) / dt_j with omega = dpsi / dt.
- F (games, needs steps.o): F1 facing vs travel wrap(o - psi); F2 backpedal = |F1| > 135 deg; F3 body turning before
  the path: (o_hi - o_lo) - (psi_hi - psi_lo) over the centred window (positive = body turned more than the path).
  Build fix 2026-12-21: was a trailing window, which left the first W yd of every piece undefined (spec §5.2 says
  windowed candidates use a centred window);
  F4 share of window steps backpedalled; F5 share of window time (dt-weighted) with 45 <= |F1| <= 135 deg.
"""
import numpy as np
import pandas as pd

WINDOWS = (1.5, 3.0, 5.0)
FLOOR_V = 0.5
SIGNED = {"A1", "A3", "A7", "B5", "D1", "E_alat", "E_turnacc", "F1", "F3"}
CIRCULAR = {"D1", "B5", "F1"}
GROUPS = {"A": "turning", "B": "path shape", "C": "speed pattern", "D": "turning and speed", "E": "tempo",
          "F": "facing"}

# base name -> windowed?
BASE = {"A1": False, "A2": False, "A3": True, "A4": True, "A5": True, "A6": True, "A7": False,
        "B1": True, "B2": False, "B3": True, "B4": True, "B5": False,
        "C1": False, "C2": False, "C3": True, "C4": True, "C5": True, "C6": True, "C7": False,
        "D1": False, "D2": False, "D3": True,
        "E_speed": False, "E_alat": False, "E_alat_sd": True, "E_atot": False, "E_power": False, "E_acc_sd": True,
        "E_jerk": False, "E_turnacc": False,
        "F1": False, "F2": False, "F3": True, "F4": True, "F5": True}


def wname(b, w):
    return f"{b}_w{w:g}"


def columns(games=False):
    cols = []
    for b, win in BASE.items():
        if b.startswith("F") and not games:
            continue
        cols += [wname(b, w) for w in WINDOWS] if win else [b]
    return cols


def base_of(col):
    return col.split("_w")[0]


def is_signed(col):
    return base_of(col) in SIGNED


def is_circular(col):
    return base_of(col) in CIRCULAR


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def _win(n, m):
    """lo, hi point indices of the centred window of m intervals, and validity, for n points."""
    a = m // 2
    j = np.arange(n)
    lo = np.clip(j - a, 0, n - 1)
    hi = np.clip(j + (m - a), 0, n - 1)
    ok = (hi - lo) >= int(np.ceil(m / 2))
    return lo, hi, ok


def _isum(v, lo, hi):
    """Sum of interval values v[lo .. hi-1] (v has n entries, last unused)."""
    c = np.r_[0.0, np.cumsum(np.nan_to_num(v[:-1]))]
    return c[hi] - c[lo]


def _piece(s, step, L, games):
    n = len(s)
    x = s.x.to_numpy(float); y = s.y.to_numpy(float); t = s.t.to_numpy(float)
    psi = s.psi.to_numpy(float); v = s.speed.to_numpy(float)
    nan = np.full(n, np.nan)

    def fwd(a):                    # interval j value at point j
        return np.r_[np.diff(a), np.nan]
    dpsi = fwd(psi); ds = np.r_[np.hypot(np.diff(x), np.diff(y)), np.nan]; dt = fwd(t)
    lv = np.log(np.maximum(v, FLOOR_V)); dlogv = fwd(lv)
    out = {}
    # A
    out["A1"] = L * dpsi / step
    out["A2"] = np.log(np.clip(ds / np.maximum(np.abs(dpsi), 1e-9), 0.05, 100.0))
    out["A2"][np.isnan(dpsi)] = np.nan
    kap = dpsi / np.maximum(ds, 0.05)
    kl = np.sign(kap) * np.log1p(np.abs(kap))
    out["A7"] = fwd(kl) / step
    # B
    path = np.r_[0.0, np.cumsum(ds[:-1])]
    disp = np.hypot(x - x[0], y - y[0])
    out["B2"] = np.where(path > 0, disp / np.where(path > 0, path, 1), np.nan)
    ang = np.arctan2(y - y[0], x - x[0])
    out["B5"] = np.where(disp >= 0.5, wrap(ang - psi), np.nan)
    # C
    out["C1"] = dlogv
    out["C7"] = np.r_[np.nan, np.diff(dlogv)]
    # D
    out["D1"] = np.arctan2(dpsi, dlogv)
    out["D2"] = np.abs(dpsi) / np.sqrt(dpsi ** 2 + dlogv ** 2)
    out["D2"][(dpsi == 0) & (dlogv == 0)] = np.nan
    # E
    a_t = fwd(v) / dt
    om = dpsi / dt
    a_n = v * om
    out["E_speed"] = v.copy()
    out["E_alat"] = a_n
    out["E_atot"] = np.hypot(a_t, a_n)
    out["E_power"] = v * a_t
    out["E_jerk"] = fwd(a_t) / dt
    out["E_turnacc"] = fwd(om) / dt
    # F (point)
    if games and "o" in s:
        o = s.o.to_numpy(float)
        f1 = wrap(o - psi)
        out["F1"] = f1
        out["F2"] = (np.abs(f1) > np.deg2rad(135)).astype(float)

    for W in WINDOWS:
        m = max(1, int(round(W / step)))
        lo, hi, ok = _win(n, m)
        k = lambda b: wname(b, W)
        net = psi[hi] - psi[lo]
        out[k("A3")] = net
        out[k("A4")] = _isum(np.abs(dpsi), lo, hi)
        out[k("A6")] = np.log1p(_isum(np.nan_to_num(kap ** 2 * ds), lo, hi))
        plen = _isum(ds, lo, hi)
        chord = np.hypot(x[hi] - x[lo], y[hi] - y[lo])
        out[k("B1")] = np.where(plen > 0, chord / np.where(plen > 0, plen, 1), np.nan)
        out[k("C4")] = _isum(np.maximum(0, -np.nan_to_num(dlogv)), lo, hi)
        out[k("C5")] = _isum(np.maximum(0, np.nan_to_num(dlogv)), lo, hi)
        el = t[hi] - t[lo]
        vx0, vy0 = v[lo] * np.cos(psi[lo]), v[lo] * np.sin(psi[lo])
        dev = np.hypot(x[hi] - (x[lo] + vx0 * el), y[hi] - (y[lo] + vy0 * el))
        out[k("D3")] = np.where(plen > 0, dev / np.where(plen > 0, plen, 1), np.nan)
        a5, b3, b4, c3, c6, e_alsd, e_asd = (nan.copy() for _ in range(7))
        f4, f5 = nan.copy(), nan.copy()
        for j in range(n):
            if not ok[j]:
                continue
            p0, p1 = lo[j], hi[j] + 1
            R = np.hypot(np.cos(psi[p0:p1]).mean(), np.sin(psi[p0:p1]).mean())
            a5[j] = np.sqrt(-2 * np.log(min(max(R, 1e-12), 1.0)))
            px, py = x[p0:p1], y[p0:p1]
            cx, cy = x[hi[j]] - x[lo[j]], y[hi[j]] - y[lo[j]]
            cl = np.hypot(cx, cy)
            if cl >= 0.1:
                b3[j] = np.max(np.abs((px - x[lo[j]]) * cy - (py - y[lo[j]]) * cx) / cl)
            else:
                b3[j] = np.max(np.hypot(px - (x[lo[j]] + x[hi[j]]) / 2, py - (y[lo[j]] + y[hi[j]]) / 2))
            b4[j] = np.sqrt(px.var() + py.var())
            c3[j] = max(v[j], FLOOR_V) / max(v[p0:p1].max(), FLOOR_V)
            iv = slice(p0, hi[j])                       # intervals lo .. hi-1
            dl = dlogv[iv]; dl = dl[np.isfinite(dl)]
            c6[j] = dl.std() if len(dl) > 1 else np.nan
            al = a_n[iv]; al = al[np.isfinite(al)]
            e_alsd[j] = al.std() if len(al) > 1 else np.nan
            at = a_t[iv]; at = at[np.isfinite(at)]
            e_asd[j] = at.std() if len(at) > 1 else np.nan
            if "F1" in out:
                f1w = out["F1"][p0:p1]
                f4[j] = out["F2"][p0:p1].mean()
                dtw = np.nan_to_num(dt[p0:p1])
                off = (np.abs(f1w) >= np.deg2rad(45)) & (np.abs(f1w) <= np.deg2rad(135))
                f5[j] = (dtw * off).sum() / dtw.sum() if dtw.sum() > 0 else np.nan
        for b, arr in [("A5", a5), ("B3", b3), ("B4", b4), ("C3", c3), ("C6", c6), ("E_alat_sd", e_alsd),
                       ("E_acc_sd", e_asd)]:
            out[k(b)] = arr
        for b in ("A3", "A4", "A6", "B1", "C4", "C5", "D3"):
            out[k(b)] = np.where(ok, out[k(b)], np.nan)
        if "F1" in out:
            out[k("F4")] = f4; out[k("F5")] = f5
            o = s.o.to_numpy(float)
            out[k("F3")] = np.where(ok, (o[hi] - o[lo]) - (psi[hi] - psi[lo]), np.nan)
    return out


def compute(steps, games=False, step=0.5, L=1.0):
    """Candidate features for one trajectory's steps. Returns a DataFrame aligned with `steps` (same index), with
    columns(games) plus piece / j / p / t / speed / w."""
    cols = columns(games)
    if not len(steps):
        return pd.DataFrame(columns=["piece", "j", "p", "t", "speed", "w"] + cols)
    parts = []
    for _, s in steps.groupby("piece", sort=True):
        d = _piece(s.reset_index(drop=True), step, L, games)
        df = pd.DataFrame({c: d.get(c, np.full(len(s), np.nan)) for c in cols}, index=s.index)
        parts.append(df)
    F = pd.concat(parts).loc[steps.index]
    # C2: running max over the whole trajectory (in time order)
    v = np.maximum(steps.speed.to_numpy(float), FLOOR_V)
    order = np.argsort(steps.t.to_numpy(), kind="stable")
    cm = np.empty_like(v); cm[order] = np.maximum.accumulate(v[order])
    F["C2"] = v / cm
    meta = steps[["piece", "j", "p", "t", "speed", "w"]]
    return pd.concat([meta, F[cols]], axis=1)
