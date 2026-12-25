"""B5 to B7 on small made-up counts with answers worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from p1 import phase2_frequency as F


def test_ratio_inside_positions():
    """Position 0: level 0 has 8 of 10 pieces in type 0, level 1 has 2 of 10 -> all: half. Ratio 1.6 and 0.4. Position 1 has only level 0, all in type 1."""
    C = np.array([[[8, 2], [2, 8]], [[0, 5], [0, 0]]], float); r, a, b = F.ratios(C, np.array([0, 1]), np.ones((1, 2))); assert r[0, 1, 0] == pytest.approx(.4) and r[0, 1, 1] == pytest.approx(1.6)
    assert a[0, 0, 0] == pytest.approx(.4) and b[0, 0, 0] == pytest.approx(.25) and r[0, 0, 0] == pytest.approx(1.6)      # (0.8 + 0) / 2 over (0.5 + 0) / 2


def test_who_plays_there_does_not_make_a_level_special():
    """Position 0 always uses type 0 and mostly has level 0, position 1 always type 1 and mostly level 1: no ratio differs from 1."""
    C = np.array([[[90, 0], [10, 0]], [[0, 10], [0, 90]]], float); r = F.ratios(C, np.array([0, 1]), np.ones((1, 2)))[0]; np.testing.assert_allclose(r[0], 1)


def test_position_itself_is_against_the_average_of_positions():
    C = np.array([[[10, 0], [0, 0]], [[0, 0], [5, 5]]], float); r = F.ratios(C, np.array([0, 1]), np.ones((1, 2)), True)[0][0]; np.testing.assert_allclose(r, [[1 / .75, 0], [.5 / .75, .5 / .25]])


def test_usable_needs_two_levels_with_enough_players():
    pl = np.arange(8); po = np.array(["A"] * 4 + ["B"] * 4); f = np.array(["x", "x", "y", "y", "x", "x", "x", "y"]); assert F.usable(f, po, pl, 2).tolist() == [True] * 4 + [False] * 4; f[0] = ""; assert not F.usable(f, po, pl, 2).any()


def test_traded_labels_come_from_another_player_at_the_position():
    play = np.arange(12); pl = np.repeat([0, 1, 2, 3], 3); po = np.repeat(["A", "A", "B", "B"], 3); f = np.repeat(["a", "b", "c", "d"], 3); assert F.traded(f, play, pl, po, np.random.default_rng(0)).tolist() == ["b"] * 3 + ["a"] * 3 + ["d"] * 3 + ["c"] * 3


def test_inside_keeps_each_plays_types():
    play = np.array([1, 1, 1, 2, 2]); t = np.array([5, 6, 7, 8, 9]); z = F.inside(t, play, np.random.default_rng(1)); assert sorted(z[:3]) == [5, 6, 7] and sorted(z[3:]) == [8, 9]


def test_slides():
    s = F.slides([40, 8], np.random.default_rng(0)); assert sorted(s[0]) == [0, 10, 20, 30] and sorted(s[1]) == [0, 2, 4, 6]
    r = F.slid_rows(np.array([0, 4]), np.array([4, 3]), np.array([1, 0])); assert r.tolist() == [3, 0, 1, 2, 4, 5, 6]


def test_together_by_hand():
    """One position, 10 frames: type a=1 in 5, b=1 in 5, both in 4 -> 0.4 / 0.25 = 1.6."""
    a = np.array([1] * 5 + [0] * 5); b = np.array([1] * 4 + [0] * 5 + [1]); pl = np.tile([0, 1], 5); R, r = F.together(a, b, 2, 2, pl, np.zeros(2, int), np.ones((1, 2)), least=1); i = np.flatnonzero((R.a == 1) & (R.b == 1))[0]; assert r[0, i] == pytest.approx(1.6) and R.frames[i] == 4 and R.players[i] == 2


def test_uncertainty_gone():
    y = np.array([0, 1, 0, 1]); b = np.full((4, 2), .5); pl = np.array([0, 0, 1, 1]); D = np.ones((3, 2)); p = np.where(np.eye(2)[y] > 0, 1 - 1e-12, 1e-12); assert F.gone(p, b, y, pl, 2, np.zeros(2, int), D)["uncertainty gone, %"] == pytest.approx(100, abs=1e-6); assert F.gone(b, b, y, pl, 2, np.zeros(2, int), D)["uncertainty gone, %"] == pytest.approx(0)


def test_no_assignment_is_its_own_level_and_can_be_left_out():
    P = pd.DataFrame({"data": "games", "position": ["DB", "DB", "WR"], "first_frame": [0, 12, 25], "before_throw": [True, False, True], "throw_frame": [20., 20., np.nan], "lined_up_position": "CB", "route_ran": ["", "", "GO"], "coverage_assignment_at_snap": ["NO_ASSIGNMENT", "MAN", None], "blitzing": True, "offense_formation": "X", "team_coverage_type": "Y", "pass_rushers_encountered": [np.nan, 3, 2], "drill_merged": None})
    q = F.factors(P); assert q[F.COV].tolist() == ["NO_ASSIGNMENT", "MAN", ""] and q[F.COV2].tolist() == ["", "MAN", ""] and q["moment"].tolist() == ["1st second", "2nd second", "later"] and q["throw"].tolist() == ["before the throw", "after the throw", ""] and q["route"].tolist() == ["", "", "GO"]


def test_a_useless_label_gives_nothing():
    """A label with nothing in it must not score below knowing nothing by more than a hair, even with uneven weights."""
    rng = np.random.default_rng(3); n = 3000; y = rng.integers(0, 40, n); src = rng.integers(0, 60, n); w = np.where(np.arange(n) < 100, 15., .5); fold = rng.integers(0, 5, n); p, b = F.known(src, y, 60, 40, w, fold); r = np.arange(n); assert (w @ -np.log(p[r, y])) <= 1.01 * (w @ -np.log(b[r, y]))


def test_effective_expected_pieces():
    """One position: share x pieces. Two positions with the same share and 1,000 and 10 pieces at the level: a little under 4 x 10 x share."""
    one = np.array([[[10, 90], [50, 50]]], float); assert F.effective(one, np.array([0]))[0, 0] == pytest.approx(.3 * 100)
    two = np.array([[[500, 500], [500, 500]], [[5, 5], [500, 500]]], float); assert F.effective(two, np.array([0, 1]))[0, 0] == pytest.approx(1 / (.5 / 1000 + .5 / 10))
