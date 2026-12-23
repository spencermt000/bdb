"""Averaging and splitting with the best rotation, on shapes where the answer is known."""
import numpy as np
import pytest

from p1 import pathcut_rotate as R, pathcut_step5 as S5, pathcut_types as T
from p1.common import load_config

N = 20
line = np.linspace(0, 1, N)
SHAPES = np.array([line + 0j, line + .5j * line * (1 - line), np.where(line < .5, line, .5 + 1j * (line - .5)), np.where(line < .5, line, 1 - line) + .15j * line])


def spin(Z, rng, flips=True):
    f = rng.random(len(Z)) < .5 if flips else np.zeros(len(Z), bool); return np.where(f[:, None], Z.conj(), Z) * np.exp(2j * np.pi * rng.random(len(Z)))[:, None]


def cloud(rng, m=400, noise=.01, k=4):
    lab = rng.integers(0, k, m); return SHAPES[lab] + noise * (rng.normal(size=(m, N)) + 1j * rng.normal(size=(m, N))) * (line > 0), lab


def test_the_gap_is_step_5s_best_gap_and_ignores_rotation_and_flip():
    rng = np.random.default_rng(0); Z, _ = cloud(rng, 60, .05); C = Z[:7]; D, _ = R.compare(Z, C); assert np.allclose(np.sqrt(D / N), S5.gaps(R.flat(Z), R.flat(C), True), atol=1e-7)
    assert np.allclose(R.compare(spin(Z, rng), spin(C, rng))[0], D, atol=1e-12)
    i, f, g, h = R.nearest(R.flat(Z), R.flat(C)); B = np.sort(np.sqrt(D / N), 1); assert np.allclose(g, B[:, 0]) and np.allclose(h, B[:, 1]) and np.allclose(R.to_own(R.flat(Z), R.flat(C), i)[0], g, atol=1e-7)


def test_averaging_rotated_and_flipped_copies_gives_the_shape_back():
    rng = np.random.default_rng(1)
    for s in SHAPES:
        Z = spin(np.repeat(s[None], 300, 0) + .02 * (rng.normal(size=(300, N)) + 1j * rng.normal(size=(300, N))), rng); C = R.kmeans(Z, 1, np.ones(300))[0]; assert np.sqrt(R.compare(C, s[None])[0][0, 0] / N) < .006


def test_a_settled_average_is_the_mean_of_its_segments_rotated_onto_it():
    rng = np.random.default_rng(2); Z, _ = cloud(rng, 200, .05, 1); w = rng.random(200); C, lab, f, s = R.kmeans(Z, 1, w); M = (R.onto(Z, C[lab], f) * w[:, None]).sum(0) / w.sum(); assert np.abs(M - C[0]).max() < 1e-7
    for _ in range(50):                                   # no nearby average does better
        E = C + 1e-3 * (rng.normal(size=(1, N)) + 1j * rng.normal(size=(1, N))); assert (w * R.compare(Z, E)[0][:, 0]).sum() > s


def test_rotating_or_flipping_the_input_first_changes_nothing():
    rng = np.random.default_rng(3); Z, _ = cloud(rng, 500, .03); w = rng.random(500); a, b = (R.Slicer(R.flat(q), w) for q in (Z, spin(Z, rng))); A, B = a.types(.04), b.types(.04); assert len(A) == len(B) and np.diag(S5.gaps(A, B, True)).max() < 1e-6
    assert np.array_equal(R.nearest(R.flat(Z), A)[0], R.nearest(R.flat(spin(Z, rng)), B)[0]) and sorted(a.nodes) == sorted(b.nodes) and all(np.array_equal(a.nodes[p][0], b.nodes[p][0]) for p in a.nodes)


def test_splitting_finds_the_shapes_where_the_end_point_rule_needs_more_types():
    rng = np.random.default_rng(4); Z, lab = cloud(rng, 600, .002); X = R.flat(spin(Z, rng)); C = R.Slicer(X, np.ones(600)).types(.02); got = R.nearest(X, C)[0]; assert len(C) == 4 and T.together(got, lab)[0] == pytest.approx(1)


def test_every_group_keeps_the_5_percent_rule_and_the_number_is_reached():
    rng = np.random.default_rng(5); Z = np.cumsum(rng.normal(size=(500, N)) + 1j * rng.normal(size=(500, N)), 1); Z = (Z - Z[:, :1]) / np.abs(np.diff(Z, axis=1)).sum(1)[:, None]; w = rng.random(500); S = R.Slicer(R.flat(Z), w); L = S.grow(.08)
    assert len(L) > 5 and all(S.outside(p, .08)[1] <= T.SHARE or len(S.nodes[p][0]) == 1 for p in L) and sorted(np.concatenate([S.nodes[p][0] for p in L])) == list(range(500))
    assert len(S.types(.08, 3)) == 3 and len(S.types(.08, len(L) + 9)) == len(L) + 9


def test_weights_work_like_repeats():
    rng = np.random.default_rng(6); Z, _ = cloud(rng, 40, .05, 1); n = rng.integers(1, 4, 40); a = R._lloyd(Z, Z[:1], n.astype(float))[0]; b = R._lloyd(np.repeat(Z, n, 0), Z[:1], np.ones(n.sum()))[0]; assert np.allclose(a, b, atol=1e-7)


def test_the_rules():
    z = np.array([[0, 1, 2, .2j]]); X = R.flat(z * np.exp(.7j)); e, f = R.cx(R.by_rule(X, "end")), R.cx(R.by_rule(X, "far")); assert np.isclose(e[0, -1], .2) and np.isclose(f[0, 2], 2)
    assert np.allclose(R.by_rule(X, "current", np.array([True])), R.flat(f)) and np.allclose(R.by_rule(X, "current", np.array([False])), R.flat(e))
