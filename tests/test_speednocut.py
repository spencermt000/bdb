import pandas as pd

from p1 import speednocut as N


def test_split_and_insert():
    a = pd.DataFrame({"play": [1, 2, 2, 3, 3, 3], "segment": [1, 1, 2, 1, 2, 3], "last_segment": [True, False, True, False, False, True]})
    g = [t.index.tolist() for t in N.split(a).values()]
    assert g == [[0], [2, 5], [1, 3, 4], [1, 3]]
    base = "# A\n\n## 10. x\n\ny\n\n" + N.END + "\n\n- f\n"; one = N.insert(base, N.START + "\n\nfirst\n"); two = N.insert(one, N.START + "\n\nsecond\n")
    assert "second" in two and "first" not in two and two.replace(N.START + "\n\nsecond\n\n", "") == base
