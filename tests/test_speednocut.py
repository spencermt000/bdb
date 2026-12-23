import numpy as np
import pandas as pd

from p1 import speednocut as N


def test_split_and_insert():
    a = pd.DataFrame({"play": [1, 2, 2, 3, 3, 3], "segment": [1, 1, 2, 1, 2, 3], "last_segment": [True, False, True, False, False, True]})
    g = [t.index.tolist() for t in N.split(a).values()]
    assert g == [[0], [2, 5], [1, 3, 4], [1, 3]]
    base = "# A\n\n## 10. x\n\ny\n\n" + N.END + "\n\n- f\n"; one = N.insert(base, N.START + "\n\nfirst\n"); two = N.insert(one, N.START + "\n\nsecond\n")
    assert "second" in two and "first" not in two and two.replace(N.START + "\n\nsecond\n\n", "") == base


def test_hidden_turn():
    up = np.linspace(0, 3, 20); assert not N.hidden(up) and not N.hidden(up[:5])
    assert N.hidden(np.r_[np.linspace(0, 1, 10), np.linspace(.9, .5, 6)]) and N.hidden(np.r_[np.linspace(1, .5, 10), np.linspace(.6, 1, 6)])
    assert not N.hidden(np.r_[np.linspace(0, 1, 10), np.linspace(.95, .65, 6)])   # falls by 0.35 only
    assert not N.hidden(np.r_[np.linspace(0, 1, 10), .3, .3])                      # falls enough, but the fall is under 3 frames


def test_a_small_last_change_can_remove_an_earlier_cut():
    from p1.speedfull import cut
    s = np.r_[np.linspace(0, .9, 10), np.linspace(.84, .3, 10), np.linspace(.36, .6, 5)]
    assert N.hidden(s) and len(cut(s)) == 0 and len(cut(s[:20])) == 1
