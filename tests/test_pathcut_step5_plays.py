"""Frames, throw groups, matches and label counts on made-up plays."""
import numpy as np
import pytest

from p1 import pathcut_step5_plays as Q


def test_times_with_a_stop_add_up_to_the_whole_play():
    s = np.r_[0, 0, 0, 0, 0, np.arange(1, 11) * .5, np.full(8, 5.0), 5 + np.arange(1, 9) * .25]; k = np.arange(len(s)); still = [(0, 4), (14, 22)]      # stands 5 frames, runs 5 yd, stands, walks 2 yd
    a, b, n = Q.times(k, s, still, np.array([0, 2.0, 5.0]), np.array([2.0, 5.0, 7.0])); assert a[0] == 0 and np.allclose(a[1:], b[:-1]) and b[-1] == k[-1] and (b - a).sum() == k[-1]
    assert n.tolist() == [4, 0, 8] and np.allclose(b - a - n, [4, 6, 8])                      # the stop at yard 5 belongs to the segment that starts there


def test_a_boundary_just_past_a_stop_does_not_share_out_the_standing_time():
    s = np.r_[0, 1, 2, np.full(11, 3.0), 4, 5]; k = np.arange(len(s)); a, b, n = Q.times(k, s, [(3, 13)], np.array([0, 3.5]), np.array([3.5, 5.0])); assert np.allclose(a, [0, 13.5]) and np.allclose(b, [13.5, 15]) and n.tolist() == [10, 0]


def test_throw_groups():
    assert Q.throw_group(np.array([0, 5, 20, 5.]), np.array([10, 15, 30, 15.]), np.array([10, 10, 20, np.nan])).tolist() == [Q.THROW[i] for i in (0, 1, 2, 3)]


def test_match_weights_are_the_average_over_tiny_segments_and_can_ask_for_the_position():
    yd = np.array([1.0, 2.0, 1.01, 1.02, 2.01, 9]); p = np.array(["A", "B", "A", "B", "A", "A"]); t, b = np.array([0, 1]), np.arange(2, 6)
    w, n = Q.match_weights(yd, t, b); assert np.allclose(w, [.25, .25, .5, 0]) and n == 2; w, n = Q.match_weights(yd, t, b, p); assert np.allclose(w, [1, 0, 0, 0]) and n == 1


def test_label_table_by_hand_and_chance():
    lab = np.array(["x", "x", "y", "x", "y", "y"]); clip = np.array(["x"] * 3 + ["y"] * 1); T, p = Q.labels("L", lab, clip, np.array([0, 1, 2]), np.array([3, 4, 5]), np.array([.5, .5, 0]), np.ones(4), np.random.default_rng(0)); T = T.set_index("L")
    assert T.tiny.to_dict() == {"x": 2, "y": 1} and T.loc["x", "expected if as common as on plays"] == 2.25 and T.loc["y", "bigger, same length"] == 1 and T.loc["y", "bigger, same length %"] == 50 and T.loc["y", "all bigger"] == 2 and p == 100
    r = np.random.default_rng(1); assert Q.by_chance(np.array([90, 10]), np.array([.5, .5]), r) == 0 and Q.by_chance(np.array([50, 50]), np.array([.5, .5]), r) == 100


def test_insert_replaces_its_own_section_only():
    s = f"{Q.MARK[0]}\none\n{Q.MARK[1]}"; a = Q.insert("top\n\n## Files\nend", s); b = Q.insert(a, s.replace("one", "two")); assert a.index("one") < a.index("## Files") and "two" in b and "one" not in b and b.startswith("top") and b.endswith("## Files\nend")
