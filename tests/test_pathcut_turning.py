"""Helpers of the turning test on made-up segments."""
import numpy as np

from p1 import pathcut_rotate as R, pathcut_step5 as S5, pathcut_turning as U

N = S5.N_PT


def arc(a):
    t = np.linspace(0, 1, N); return np.r_[t, a * t * (1 - t)]


def test_counts_by_hand_and_a_repeated_player_counts_once():
    lab = np.array([0] * 90 + [1] * 12); player = np.r_[np.arange(90) % 30, np.arange(12) % 9]; g = np.array(["WR"] * 102); c = U.counts(lab, 2, player, g); assert (c["tiny types"], c["types holding 90%"]) == (1, 2) and np.isclose(c["segments in tiny types %"], 1200 / 102)
    r = np.where(lab == 1, 5.0, 1.0); assert U.counts(lab, 2, player, g, r)["tiny types"] == 1 and U.holding(np.array([0, 0, 1]), np.array([.5, .45, .05]), 2) == 1


def test_fit_sets_leaves_out_the_player_and_measures_the_given_type():
    X = np.array([arc(0), arc(.8)]); far = R.flat(R.cx(np.array([arc(0)])) * np.exp(.2j)); f = U.fit_sets(X, np.array([1, 2]), [(np.array([arc(0)]), np.array([1])), (far, np.array([9]))], False)
    assert f["in"][0] == 0 and f["in_rot"][0] == 1 and f["gap"][0] > .1 and f["gap_rot"][0] < 1e-6      # only the second set counts; rotating onto it removes the gap
    assert U.fit_sets(X, np.array([8, 9]), [(np.array([arc(0)]), np.array([1]))], True)["in"][0] == 1


def test_the_saved_average_is_drawn_by_its_farthest_point_when_it_ends_near_its_start():
    C = np.array([np.r_[np.linspace(0, 1, N) * (np.linspace(0, 1, N) < .5) + .1 * (np.linspace(0, 1, N) >= .5), np.zeros(N)]]); C = R.flat(R.cx(C) * 1j); a, b = R.cx(U.show(C, np.array([2.0]))), R.cx(U.show(C, np.array([20.0]))); assert np.isclose(a[0][np.abs(a[0]).argmax()].imag, 0) and b[0, -1].real > 0
