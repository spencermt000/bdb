import numpy as np
import pytest

from p1.angle import turn_rate
from p1.sudden import ALL, C_WAYS, TOPS, VERSIONS, Normal, average, fill, frames, highest, made_up, versions

RNG = np.random.default_rng(3)
S = RNG.uniform(0, 9, 40000); REF = Normal(S, RNG.gamma(1, 60 / (S + .5)))


def run(x, y, filled=False, k=None):
    v, still, d, r, fd, fr = frames(np.arange(len(x)) if k is None else k, np.asarray(x, float), np.asarray(y, float)); r = fr if filled else r; off = np.array([0, len(r)])
    return versions(r, v, off, REF, {"WR": REF}, np.full(len(r), "WR"))[0], still, v


def wiggly(seed, n=60):
    r = np.random.default_rng(seed); d = np.radians(np.cumsum(r.normal(0, 25, n))); v = np.abs(np.cumsum(r.normal(0, .8, n))) + .2; return np.cumsum(v * np.sin(d)) * .1, np.cumsum(v * np.cos(d)) * .1


def stop_and_go(n_still=10):
    """Up, still with a little wobble, then right."""
    w = np.random.default_rng(1).normal(0, .02, (2, n_still)); y = np.r_[np.arange(15) * .4, 5.6 + w[0], np.full(15, 5.6)]; x = np.r_[np.zeros(15), w[1], np.arange(1, 16) * .4]; return x, y


@pytest.mark.parametrize("filled", (False, True))
def test_straight_is_zero(filled):
    z, _, _ = run(np.arange(40) * .3, np.arange(40) * .4, filled)
    for n in ("A", *(f"B, top {t}" for t in TOPS)): assert np.abs(z[n]).max() < 1e-6
    assert all(np.isnan(z[n]).all() for n in C_WAYS)


@pytest.mark.parametrize("path", [wiggly(0), wiggly(1), stop_and_go(), made_up(.3, 6)[:2]])
@pytest.mark.parametrize("filled", (False, True))
def test_mirror(path, filled):
    x, y = path; a, sa, _ = run(x, y, filled); b, sb, _ = run(-x, y, filled); assert np.array_equal(sa, sb)
    for n in VERSIONS: np.testing.assert_allclose(a[n], b[n], atol=1e-4)


@pytest.mark.parametrize("seed", range(5))
def test_tops_and_peak(seed):
    z, _, v = run(*wiggly(seed))
    for t in TOPS: assert np.nanmax(z[f"B, top {t}"]) <= t
    assert np.nanmax(z["C, every frame"]) == pytest.approx(100); assert np.nanmax(z["C, topped at 360"]) == pytest.approx(100); assert np.nanmax(z["C, 1 yd/s or faster"][v >= 1]) == pytest.approx(100)
    assert all((z[n][np.isfinite(z[n])] >= 0).all() and np.nanmax(z[n]) <= 100 for n in VERSIONS[-2:])


def test_filling_stays_near_the_stop():
    x, y = stop_and_go(); _, still, d, r, fd, fr = frames(np.arange(len(x)), x, y); i = np.flatnonzero(still); far = np.ones(len(x), bool); far[max(i[0] - 1, 0):i[-1] + 2] = False
    assert len(i) >= 8 and far.sum() > 15; np.testing.assert_array_equal(r[far], fr[far]); np.testing.assert_array_equal(d[~still], fd[~still])
    assert np.ptp(fr[i[1:-1]]) < 1e-6 and fr[i].max() < r[i].max()                      # even across the stop


def test_only_slow_is_not_filled():
    y = np.cumsum(np.r_[np.full(10, .4), np.full(12, .08), np.full(10, .4)]); x = np.cumsum(np.r_[np.zeros(16), np.full(16, .05)])     # 0.8 yd/s: slow, but he keeps going
    _, still, _, r, _, fr = frames(np.arange(32), x, y); assert not still.any(); np.testing.assert_array_equal(r, fr)


def test_fill_rules():
    s = np.array([0, 1, 1, 1, 0], bool); np.testing.assert_allclose(fill([350, 5, 6, 7, 30], s), [350, 0, 10, 20, 30]); np.testing.assert_allclose(fill([9, 5, 6, 7, 30], [1, 1, 1, 0, 0]), [7, 7, 7, 7, 30])
    np.testing.assert_allclose(fill([9, 5, 6, 7, 30], [0, 0, 1, 1, 1]), [9, 5, 5, 5, 5]); np.testing.assert_allclose(fill([9., 8.], [1, 1]), [9, 8])
    np.testing.assert_allclose(fill([10, 0, 9, 9, 180], [0, 0, 1, 1, 0]), [10, 0, 300, 240, 180])                       # half a turn: the way he was turning
    np.testing.assert_allclose(fill([350, 0, 9, 9, 180], [0, 0, 1, 1, 0]), [350, 0, 60, 120, 180])
    np.testing.assert_allclose(fill([0, np.nan, np.nan, 90], [0, 1, 1, 0]), [0, 30, 60, 90])


def test_still_at_the_snap_ignores_what_came_before():
    y = np.r_[np.arange(10) * .4, np.full(8, 3.6), 3.6 + np.arange(1, 12) * .4]; k = np.arange(len(y)) - 12; x = np.r_[np.zeros(18), np.arange(1, 12) * .1]
    v, still, d, r, fd, fr = frames(k, x, y); assert still[0] and fr[0] == 0 and len(fr) == (k >= 0).sum(); assert np.ptp(fd[still]) == 0


def test_rank():
    z = Normal(np.r_[np.full(1000, .1), np.full(600, .3), np.full(600, .6), np.full(300, 3.)], np.r_[np.arange(1000), np.arange(600), np.arange(600), np.arange(300)]); assert z.edges.tolist() == [0, .25, 3.25]
    np.testing.assert_allclose(z.rank(np.array([.1, .1, 50.]), np.array([-1, 999.5, 1e9])), [0, 100, 100]); assert np.isnan(z.rank(np.array([1.]), np.array([np.nan])))[0]
    w = Normal(np.zeros(1000), np.r_[np.zeros(900), np.ones(100)], np.r_[np.full(900, 1 / 900), np.full(100, 1 / 100)]); np.testing.assert_allclose(w.rank(np.zeros(2), np.array([0., 1.])), [25, 75])
    r = REF.rank(S, RNG.permutation(S) * 0 + 5); assert np.isfinite(r).all()


def test_rank_is_flat_against_its_own_reference():
    r = RNG.gamma(1, 60 / (S + .5)); z = Normal(S, r); v = z.rank(S, r)
    for a in range(0, 9): assert np.percentile(v[(S >= a) & (S < a + 1)], 50) == pytest.approx(50, abs=1)


def test_made_up_turn():
    x, y, d = made_up(1.0, 6); assert np.allclose(np.hypot(np.diff(x), np.diff(y)), .6, atol=.01); assert np.nanmax(np.abs(turn_rate(d))) == pytest.approx(90); z, _, v = run(x, y); assert z["A"].max() == pytest.approx(90, rel=.03); assert z["A"][:5].max() < 1e-3


def test_highest_and_average():
    r = np.array([1, np.nan, 5, np.nan, np.nan]); o = np.array([0, 3, 5]); np.testing.assert_array_equal(highest(r, o), [5, np.nan]); np.testing.assert_array_equal(average(r, o), [3, np.nan])
