import numpy as np

from p1 import pathcut_frames as F


def test_groups_cover_every_value_once():
    assert F.frame_group([0, 5.99, 6, 9.99, 10, 20, 20.01]).tolist() == ["under 6"] * 2 + ["6 to 10"] * 2 + ["10 to 20"] * 2 + ["over 20"]


def test_fit_table_by_hand():
    T = F.fit_table(np.array([3, 4, 7, 30.]), np.array([1, 2, 3, 9.]), {"a": np.array([.01, .05, .04, .06]), "b": np.array([[.01] * 4, [.09] * 4])}, np.array([1, 2, 1, 2])).set_index("moving frames")
    assert T.segments.tolist() == [2, 1, 0, 1, 4] and T.loc["under 6", "a: within 4%"].startswith("50.0") and T.loc["6 to 10", "a: within 4%"].startswith("100.0") and T.loc["over 20", "a: within 4%"].startswith("0.0") and T.loc["all", "b: within 4%"].startswith("50.0") and T.loc["under 6", "middle length, yd"] == 1.5
