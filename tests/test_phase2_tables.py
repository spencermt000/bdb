"""Phase 2 tables: the frame row on paths with known answers, and the past-only numbers."""
import numpy as np
import pandas as pd
import pytest

from p1 import phase2_tables as T, together as G
from p1.fixed4dir import own_way
from p1.phase2_past import fast


def wobbly(seed, n=60, before=9, stop=False):
    rng = np.random.default_rng(seed); v = np.abs(np.cumsum(rng.normal(0, .8, n)) + 2); v = np.where(np.arange(n) < before + 4, 0, v); a = np.cumsum(rng.normal(0, .25, n))
    if stop: v[30:42] = 0
    return np.arange(n) - before, np.cumsum(v * np.cos(a)) / 10 + rng.normal(0, .01, n), np.cumsum(v * np.sin(a)) / 10 + rng.normal(0, .01, n)


@pytest.mark.parametrize("seed,before,stop,side", [(0, 9, False, (True, False)), (1, 9, True, (True, True)), (2, 0, False, (None, None)), (3, 0, True, (None, None)), (4, 10, True, (False, True))])
def test_fast_equals_the_layers_own_functions_on_the_cut_play(seed, before, stop, side):
    k, x, y = wobbly(seed, before=before, stop=stop); a = T.past(k, x, y, *side); b = fast(k, x, y, None if side[0] is None else own_way(*side), lambda *q: T.past(*q, *side)); np.testing.assert_allclose(a, b, atol=1e-6)


def test_past_does_not_see_later_frames():
    k, x, y = wobbly(5); z = own_way(True, False); slow = lambda *q: T.past(*q, True, False); a = fast(k, x, y, z, slow); x2, y2 = x.copy(), y.copy(); x2[40:] += np.linspace(0, 30, 20); y2[40:] -= 5; b = fast(k, x2, y2, z, slow); at = 40 - 9
    np.testing.assert_array_equal(a[:at], b[:at]); assert not np.allclose(a[at:], b[at:])


def test_past_by_hand():
    """5 yd/s along x for 2 s, no frames before: 0.5 yd a frame, never turning. His max so far is 5, so he is at 100%."""
    k = np.arange(21); x = .5 * k; a = fast(k, x, 0. * x, None, lambda *q: T.past(*q)); np.testing.assert_allclose(a[2:, :3], [[5, 5, 100]] * 19, atol=1e-6); np.testing.assert_allclose(a[1:, 4], x[1:], atol=1e-6); np.testing.assert_allclose(a[2:, [3, 5]], 0, atol=1e-6); assert np.isnan(a[:, 6]).all()
    a = fast(k - 9, x, 0. * x, own_way(True, False), lambda *q: T.past(*q, True, False)); np.testing.assert_allclose(a[:, 6], 180, atol=1e-6)      # his team goes left, he runs right: straight back


def test_max_so_far_only_grows_when_he_gets_faster():
    k = np.arange(41); v = np.where(k < 20, 4., 8.); x = np.cumsum(v) / 10; a = fast(k, x, 0. * x, None, lambda *q: T.past(*q)); assert a[15, 1] == pytest.approx(4) and a[15, 2] == pytest.approx(100) and a[30, 1] >= 8 - 1e-6


def test_stretch_so_far():
    v = np.arange(10.) ** 2; first = np.r_[np.zeros(6, int), np.full(4, 6)]; Z = T.stretch_so_far(v, first); assert (Z[0] == 0).all() and (Z[6] == 36).all(); np.testing.assert_allclose(Z[5], np.interp(np.linspace(0, 5, 20), np.arange(10), v)); np.testing.assert_allclose(Z[9], np.interp(np.linspace(6, 9, 20), np.arange(10), v))


def test_path_so_far_on_a_straight_line():
    k = np.arange(31); x = .5 * k; L = G.path_layer(k, x, 0. * x, .44); X, so, tot = T.path_so_far(L, G.path_types(L)[1]); assert tot[-1] == pytest.approx(15) and so[10] == pytest.approx(5, abs=.02); assert (X[1] == 0).all(); np.testing.assert_allclose(X[20], np.r_[np.linspace(0, 1, 20), np.zeros(20)], atol=1e-6)


def test_whole_piece_so_far_is_the_types_shape():
    """At the end of a piece, his shape so far is the shape its type was found from: same gap to every type."""
    from p1 import pathcut_types as PT
    k, x, y = wobbly(7, 90); L = G.path_layer(k, x, y, G.settled()[0]); t, flip = G.path_types(L); X, *_ = T.path_so_far(L, flip); j = len(t) - 1; assert PT.nearest(X[-1:], G.settled()[1])[0][0] + 1 == t[j] and not PT.nearest(X[-1:], G.settled()[1])[1][0]


def test_phases():
    assert T.phases([0, 9, 10, 14, 15, 3], [10, 10, 10, 10, 10, np.nan], [15, 15, 15, 15, 15, np.nan]).tolist() == ["before throw", "before throw", "in the air", "in the air", "after arrival", "no throw"]; assert T.phases([50], [10], [np.nan]).tolist() == ["in the air"]


def test_arrival_is_the_first_one_after_the_throw():
    ev = pd.DataFrame({"id": [1, 1, 1, 2], "frame": [5, 20, 22, 8], "event": ["pass_arrived", "pass_arrived", "pass_outcome_caught", "tackle"]}); a = T.arrivals(ev, pd.Series({1: 10., 2: 3.})); assert a.to_dict() == {1: 20}


def test_spread_leaves_blanks_out():
    m, s = T.spread(np.array([[1., np.nan], [3., 5.], [100., 7.]]), np.array([1, 1, 0.])); np.testing.assert_allclose(m, [2, 5]); np.testing.assert_allclose(s, [1, 0])
