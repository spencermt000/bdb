"""v3.0 analyses 6: small examples worked out by hand, and the switch."""
import json

import numpy as np
import pytest

from p1 import feat3_final as X3, types3_make as K, types3_new as X


def test_turned(): assert X.turned(np.array([170., 10, -5, 30]), np.array([-170., -10, 5, 20])).tolist() == [20, 20, 10, 10]


def test_like():
    x = np.r_[np.full(30, 1.), np.full(30, 7.), np.full(3, 50.), 1, 7, 7, 50]; e = np.zeros(67, bool); e[63:] = True; f, cov = X.like(x, np.ones(67), e, ~e, X.BINS["angle"])
    assert cov == .75 and f[:30].sum() == pytest.approx(1) and f[30:60].sum() == pytest.approx(2) and f[60:].sum() == 0          # 3 fast windows at 50 are too few


def test_switch(monkeypatch):
    monkeypatch.delenv("V3_PREP", raising=False); monkeypatch.delenv("V3_OUT", raising=False); old = X3.scaling(); assert not X3.new_prep() and old == json.loads((X3.folder() / "scaling.json").read_text())["features"] and K.where("setup")[0].parts[-2] == "analyses"
    monkeypatch.setenv("V3_PREP", "new"); new = X3.scaling(); assert K.where("setup")[0].parts[-2] == "6_new_types" and [k for k in old if old[k] != new[k]] == ["9", "20"] and new["9"]["how"] == "plain" and new["20"]["floor"] == 8.6
    monkeypatch.setenv("V3_PREP", "other"); pytest.raises(AssertionError, X3.new_prep)


def test_one_set():
    """4 plays of 2 players, one type slow. Half of the slow type's windows leave it."""
    import pandas as pd
    U = pd.DataFrame({"player": [1, 1, 2, 2], "position": ["WR"] * 4, "data": ["games", "combine"] * 2}); S = X.X.Sums(U.player.to_numpy(), U.position.to_numpy(str), (U.data == "games").to_numpy()); at = np.repeat(np.arange(4), 4); V = np.zeros((16, 7)); V[:, X3.FINAL.index("1")] = np.tile([1, 1, 5, 5], 4); V[:, X3.FINAL.index("20")] = np.tile([90., 90, 3, 3], 4); t = np.tile([1, 1, 2, 2], 4); tn = np.tile([1, 2, 2, 2], 4); sg = V[:, X3.FINAL.index("20")]; sn = np.where(tn == t, sg, -sg)
    D = {"S": S, "U": U, "at": at, "w": np.full(16, 1 / 16), "V": V, "signed": sg, **{n: (sn, V[:, X3.FINAL.index("9")]) for n in X.NOISE}}; O, G = X.one_set(("new", "angle", "sliding", .75, t, {n: tn for n in X.NOISE}, np.array([[5.] * 4, [0.] * 4]), D)); a, b = O
    assert a["slow type"] and not b["slow type"] and a["0.5x keeps, %"] == 50 and b["0.5x keeps, %"] == 100 and a["0.5x flips, %"] == 50 and a["0.5x others go mostly to"] == 2 and not a["0.5x that one is close"] and b["0.5x was in it before, %"] == pytest.approx(200 / 3) and a["0.5x luck, %"] == 25 and a["yards, middle"] == pytest.approx(.4)
