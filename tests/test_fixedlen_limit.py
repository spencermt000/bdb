"""Line drift, the used part of a sprint, and the noise multiple."""
from multiprocessing import Pool

import numpy as np
import pytest

from p1 import cutnoise, fixedlen_limit as L
from p1.preprocess import DEFAULTS

NM = {"phi1": 1.0096, "phi2": -0.2079, "sd": 0.035}


def sprint(i=0, mult=0.0, nid=0, n=60, tail=8):
    """Speeds up to 9.5 yd/s along a slanted line, slows at the end; noise = mult x the model, on the drill grid."""
    rng = np.random.default_rng([5, i]); v = 9.5 * (1 - np.exp(-np.arange(n) / 9)); v[-tail:] *= np.linspace(0.95, 0.5, tail); s = np.cumsum(v) * 0.1; h = rng.uniform(-0.02, 0.02)
    q = lambda z: np.round(z * 30) / 30; e = [cutnoise.ar_noise(n, NM, mult, rng) for _ in range(2)]
    return {"kind": "drill", "id": i, "nfl_id": nid, "x": q(s * np.cos(h) + e[0]), "y": q(s * np.sin(h) + e[1] + rng.uniform())}


def test_line_and_windows():
    s = np.linspace(0, 40, 50); e = 0.1 * np.sin(s); d = np.array([np.cos(0.3), np.sin(0.3)]); P = s[:, None] * d + e[:, None] * np.array([-d[1], d[0]])
    a, b, dd = L.line(P); assert np.allclose(dd, d, atol=0.01) and np.corrcoef(b, e)[0, 1] > 0.99 and a[-1] > a[0]
    w = L.window_ss(P, 10); assert len(w) == 41 and np.isclose(w[7], (L.line(P[7:17])[1] ** 2).sum() / 8)
    assert np.allclose(L.window_ss(s[:, None] * d, 5), 0, atol=1e-12)
    z = L.lagged(np.arange(4.0), (1, 2)); assert np.allclose(z[1], [2, 3, 1, 1, 4, 9]) and np.isnan(z[3]).all()
    g = np.exp(np.arange(200) / 20); assert np.allclose(L.carry(np.nansum(L.lagged(g), 0)), 1)            # growing drift: never above 1


def test_used_part():
    t = sprint(); a, b, v = L.used_part(t["x"], t["y"], DEFAULTS)
    assert v[a] >= 3 and (v[:a] < 3).all() and b < 55 and v[b + 1:].max() < 0.97 * v.max()
    assert L.used_part(t["x"][:15], t["y"][:15], DEFAULTS) is None


@pytest.mark.parametrize("mult", [0.0, 0.3, 1.0])
def test_limit_recovers_a_known_noise_multiple(mult):
    """Sprints that really are a line plus `mult` x the model give that multiple back; the rule follows."""
    with Pool(4, initializer=L._init, initargs=({}, NM, 3.0)) as pool:
        R = pool.map(L.w_sprint, [sprint(i, mult, i // 2) for i in range(160)])
    T, m, ci, n = L.sd_table(R, lambda r: r["win"][10])
    assert abs(m[-1] - mult) < 0.1 and (ci[-1][0] - 0.02 <= mult <= ci[-1][1] + 0.02)
    v = L.verdict(ci, n); assert v.startswith({0.0: "both", 0.3: "both", 1.0: "no general"}[mult])


def test_turns_of_a_straight_run_are_zero():
    s = np.cumsum(np.minimum(np.arange(1, 50) * 0.05, 0.8)); z = L.turns(s, 0 * s, 5, 45, DEFAULTS)
    assert len(z) > 40 and np.abs(z[:, 0]).max() < 1e-6 and 7.5 < z[-1, 1] < 8.5
