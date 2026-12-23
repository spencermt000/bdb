"""Synthetic checks of the §5.2 candidates: lines, circles, reversals, rotation / mirroring, tempo, facing."""
import numpy as np
import pytest

from p1 import features as F
from p1.preprocess import prep, time_warp
from tests.test_preprocess import circle, line, reversal, rot

DT = 0.1


def feats(x, y, o=None, sm="S2"):
    pr = prep(x, y, p={"smoothing": sm}, o=o)
    return F.compute(pr.steps, games=o is not None)


def mid(df, k=6):
    return df.iloc[k:-k]


def accel_line(a=2.0, v0=1.0, n=40, heading=0.7):
    t = np.arange(n) * DT
    d = v0 * t + 0.5 * a * t ** 2
    return d * np.cos(heading), d * np.sin(heading)


def test_columns():
    c = F.columns(); g = F.columns(games=True)
    assert len(c) == 3 * sum(F.BASE[b] for b in F.BASE if not b.startswith("F")) + \
        sum(not F.BASE[b] for b in F.BASE if not b.startswith("F"))
    assert set(g) - set(c) == {"F1", "F2"} | {F.wname(b, w) for b in ("F3", "F4", "F5") for w in F.WINDOWS}


def test_straight_line():
    d = mid(feats(*line(speed=6.0, n=50)))
    for c in ["A1", "A3_w3", "A4_w3", "A5_w3", "B3_w3", "C1", "C4_w3", "C5_w3", "B5"]:
        assert np.nanmax(np.abs(d[c])) < 1e-3, c
    for c in ["B1_w3", "B2", "C2", "C3_w3"]:
        assert np.allclose(d[c], 1.0, atol=1e-3), c
    assert np.allclose(d.A2, np.log(100.0))
    assert np.allclose(d.E_speed, 6.0, atol=0.02)
    assert np.nanmax(d.D3_w3) < 1e-3


def test_accelerating_line_drives():
    d = mid(feats(*accel_line()))
    assert (d.C1 > 0).all() and np.allclose(d.D1, 0.0, atol=1e-2)
    assert (d.C5_w3 > 0).all() and np.allclose(d.C4_w3, 0.0)
    assert (d.C2 > 0.99).all()                        # always at the max so far


def test_circle_values():
    r = 5.0
    d = mid(feats(*circle(r=r, speed=5.0, n=80)))
    dpsi = 0.5 / np.sqrt(r ** 2 + 1)
    assert np.allclose(d.A1, dpsi / 0.5, rtol=0.05)
    assert np.allclose(d.A2, np.log(r), atol=0.05)
    th = 6 * dpsi
    assert np.allclose(d["A3_w3"], th, rtol=0.05)
    assert np.allclose(d["A4_w3"], th, rtol=0.05)
    assert np.allclose(d["B1_w3"], 2 * np.sin(th / 2) / th, rtol=0.01)
    assert np.allclose(np.abs(d.D1), np.pi / 2, atol=0.05) and np.allclose(d.D2, 1, atol=0.02)
    assert np.allclose(d.E_alat, 25 / r, rtol=0.05)
    assert np.nanmax(np.abs(d.A7)) < 0.05


def test_reversal():
    x, y = reversal(speed=5.0, n_each=15)
    d = feats(x, y, sm="S1")
    assert np.nanmax(np.abs(d["A3_w5"])) > 0.85 * np.pi
    before = d[d.t < 1.0]; after = d[d.t > 2.0]
    assert (np.abs(np.abs(before.D1.dropna()) - np.pi) < 0.2).mean() > 0.8      # braking
    assert (np.abs(after.D1.dropna()) < 0.2).mean() > 0.8                       # driving
    assert (before["C4_w1.5"].dropna() > 0).mean() > 0.8                        # braking load while slowing
    assert (after["C5_w1.5"].dropna() > 0).mean() > 0.8                         # drive load while speeding up


@pytest.mark.parametrize("mirror", [False, True])
def test_rotation_mirror(mirror):
    x, y = circle(r=4.0, n=50)
    x = x + 0.3 * np.sin(np.arange(50) * 0.3)        # make curvature and speed vary
    a = feats(x, y, sm="S1")
    b = feats(*rot(x, y, 2.0, mirror), sm="S1")
    assert len(a) == len(b)
    for c in F.columns():
        u, v = a[c].to_numpy(), b[c].to_numpy()
        if mirror and F.is_signed(c):
            v = -v
        diff = F.wrap(u - v) if F.is_circular(c) else u - v
        assert np.nanmax(np.abs(diff)) < 1e-6 or np.allclose(u, v, equal_nan=True, atol=1e-6), c


def test_tempo_free_vs_tempo():
    x, y = circle(r=6.0, speed=4.0, n=70)
    x = x + 0.5 * np.sin(np.arange(70) * 0.2)
    a = feats(x, y, sm="S1")
    b = feats(*time_warp(x, y, 1.2), sm="S1")
    n = min(len(a), len(b)) - 6
    for c in ["A1", "A3_w3", "B1_w3", "C1", "D1", "D2", "C3_w3"]:
        assert np.nanmax(np.abs(a[c].iloc[4:n] - b[c].iloc[4:n])) < 0.05, c
    assert np.allclose(b.E_speed.iloc[4:n] * 1.2, a.E_speed.iloc[4:n], rtol=0.02)
    assert not np.allclose(a.E_alat.iloc[4:n], b.E_alat.iloc[4:n], rtol=0.1)


def test_facing():
    x, y = line(speed=4.0, n=40, heading=0.0)        # travel +x
    fwd = feats(x, y, o=np.full(40, 90.0))           # vendor o 90 = facing +x
    back = feats(x, y, o=np.full(40, 270.0))         # facing -x: backpedal
    assert np.allclose(mid(fwd).F1, 0, atol=1e-6) and (mid(fwd).F2 == 0).all()
    assert np.allclose(np.abs(mid(back).F1), np.pi, atol=1e-6) and (mid(back).F2 == 1).all()
    assert np.allclose(mid(back)["F4_w3"], 1.0)
    side = feats(x, y, o=np.full(40, 0.0))           # facing +y while moving +x
    assert np.allclose(mid(side)["F5_w3"], 1.0)


def test_f3_centred():
    x, y = circle(r=6.0, speed=4.0, n=60)
    th = np.arctan2(np.gradient(y), np.gradient(x))         # facing = travel direction
    o = 90.0 - np.degrees(th)                                # to vendor convention (clockwise from +y)
    d = feats(x, y, o=o, sm="S1")
    for w in F.WINDOWS:
        c = d[F.wname("F3", w)]
        assert np.nanmax(np.abs(c.iloc[6:-6])) < 0.05        # body turns with the path -> 0
        assert c.iloc[int(w / 0.5) // 2:].notna().iloc[0]     # defined from half a window in (centred)
