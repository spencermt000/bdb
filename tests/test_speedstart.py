import numpy as np

from p1 import speedstart as B
from p1.speed import speed_accel


def path(speed):
    x = np.r_[0, np.cumsum(speed) / 10]; return {"x": x, "y": np.zeros(len(x))}


def test_drop():
    assert B.drop([1, 2, 3, 4]) == 0 and B.drop([3, 2, 1, 4]) == 2 and B.drop([1, 3, 2, 2]) == 1
    assert B.drop([1, 1, 1, 5, 1]) == 0                            # starts after the third frame


def test_verdicts():
    real, wrong, fine = path(np.r_[4, 3.4, 2.8, 2.2, 1.6, 1, np.linspace(1, 6, 14)]), path(np.r_[4, 3, 2, 1, 1, 1, np.linspace(1, 6, 14)]), path(np.linspace(1, 6, 20)); tr = []
    for t, v in ((real, None), (wrong, np.linspace(.5, 6, 21)), (fine, None)):
        t["s"] = speed_accel(t["x"], t["y"])[0] if v is None else v; tr.append(t)
    q = B.starts(tr, [speed_accel(t["x"], t["y"]) for t in tr]); assert q.row.tolist() == [0, 1] and q.verdict.tolist() == ["real", "not real"]
    assert B.verdict(1, .3) == "can't tell"
