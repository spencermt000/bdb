import numpy as np

from p1 import fixed4 as F, fixed4dir as D


def piece(a, n=5, step=.5):
    """Straight piece in field direction a (0 = up the page, clockwise)."""
    r = np.arange(n) * step; h = np.radians(a); return np.c_[r * np.sin(h), r * np.cos(h), np.full(n, step * 10), np.full(n, a)][None]


def test_own_way_games():
    # offense, play to the right: right = 0; play to the left: left = 0; defense the other way around
    for left, defense, zero in ((False, False, 90), (True, False, 270), (False, True, 270), (True, True, 90)):
        z = D.own_way(left, defense)
        assert np.isclose(D.angle(piece(zero), z)[0], 0)
        assert np.isclose(D.angle(piece(zero + 180), z)[0], 180)
        for s in (-1, 1): assert np.isclose(D.angle(piece(zero + s * 40), z)[0], 40)      # left and right the same


def test_same_as_the_angle_layer():
    from p1.angle import angle as A, own_way
    for left in (True, False):
        for defense in (True, False):
            for a in (3., 77., 181., 300.):
                d = own_way(0., 0., left, defense, a)[2]; assert np.isclose(A(d), D.angle(piece(a), D.own_way(left, defense))[0])


def test_groups_and_borders():
    assert D.group([0, 22.49, 22.5, 67.4, 67.5, 112.5, 157.5, 180, np.nan]).tolist() == [1, 1, 2, 2, 3, 4, 5, 5, 0]
    assert D.gap_table()[0].tolist() == [0, 45, 90, 135, 180]


def test_line_not_path():
    """Only the first and last frame count; back at the start = no direction."""
    P = piece(0); P[0, 2, 0] += 3; assert np.isclose(D.angle(P, 0)[0], 0)
    P[0, 4, :2] = P[0, 0, :2]; assert np.isnan(D.angle(P, 0)[0]) and D.group(D.angle(P, 0))[0] == 0


def test_first_way_after_standing():
    """Stands still for 8 frames, then runs right and turns up the page: first direction = right."""
    x = np.r_[np.zeros(8), np.arange(1, 13) * .6, np.full(12, 7.2)]; y = np.r_[np.zeros(20), np.arange(1, 13) * .6]; k = np.arange(len(x)); z = D.first_way(k, x, y); assert abs(z - 90) < 5
    P = F.cut(F.frames(k, x, y)); a = D.angle(P, z); assert a[-1] > 80 and a[3] < 10


def test_first_two_yards():
    """A small false step up the page, then right: the old rule read the false step, the line over 2 yards does not."""
    x = np.r_[np.zeros(3), np.arange(1, 25) * .5]; y = np.r_[0, .1, .2, np.full(24, .2)]; z, short, one, turn = D.first_way(np.arange(27), x, y, True); assert abs(z - 90) < 10 and not short and one < 12 and turn > 15


def test_known_turn():
    """1 yard up the page, 1 yard right, on whole frames: the line over 2 yards is 45 degrees, the first yard 0, the stretches 90 apart."""
    P = np.array([[0, 0], [0, .5], [0, 1], [.5, 1], [1, 1], [1.5, 1]], float); q = D.along(P, [0, 1, 1.75, 2, 3]); assert np.allclose(q[:4], [[0, 0], [0, 1], [.75, 1], [1, 1]]) and np.isnan(q[4]).all()
    assert np.isclose(D.line(q[0], q[3]), 45) and np.isclose(D.line(q[0], q[1]), 0)


def test_under_two_yards():
    """Goes 1.2 yards right and back a little: the farthest point counts, and it is marked."""
    x = np.r_[np.linspace(0, 1.2, 9), np.linspace(1.15, .9, 6)]; z, short, one, turn = D.first_way(np.arange(15), x, np.zeros(15), True); assert short and abs(z - 90) < 1e-6 and np.isnan(one)


def test_names():
    assert D.name(np.array([3, 3, 0, 12]), np.array([1, 0, 0, 5])).tolist() == ["3.1", "3", "still", "12.5"]
