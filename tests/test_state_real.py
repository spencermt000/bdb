import numpy as np
import pandas as pd

from p1 import state_real as R, state_setup as S

r = lambda *p: np.repeat([a for a, _ in p], [n for _, n in p])


def table():
    O = []
    for p, n in (("WR", 50), ("DB", 45)):
        for w in range(n): O += [{"data": "games", "player": f"{p}{w}", "position": p}] * (w % 3 * 15) + [{"data": "combine", "player": f"{p}{w}", "position": p}] * (1 + w % 4)
    return pd.DataFrame(O).sample(frac=1, random_state=0).reset_index(drop=True)


def test_choose():
    U = table(); i = R.choose(U); V = U.iloc[i]; assert (i == R.choose(U)).all() and len(set(i)) == len(i) and V.groupby("position").player.nunique().to_dict() == {"WR": 40, "DB": 40}
    g, c = V[V.data == "games"].groupby("player").size(), V[V.data == "combine"].groupby("player").size(); all_g, all_c = U[U.data == "games"].groupby("player").size(), U[U.data == "combine"].groupby("player").size(); assert all(g[w] == min(20, all_g[w]) for w in g.index) and all(c[w] == all_c[w] for w in c.index) and len(c) == 80


def test_halves_split_players():
    U = table().iloc[R.choose(table())].reset_index(drop=True); H = R.halves(U); assert len(H) == 5 and not (H[0] == H[1]).all()
    for h in H: assert U.assign(h=h).groupby("player").h.nunique().max() == 1 and U.assign(h=h).groupby(["h", "position"]).player.nunique().tolist() == [20] * 4


def test_lands():
    Z = [r((0, 10), (1, 10)), r((2, 20))]; E = pd.DataFrame({"play": [0, 0, 1], "at": [11, 3, 5]}); a, b, c, d = R.lands(Z, E); assert a == 100 and np.isclose(c, 100 / 3)          # the border is at 9.5, the events at 11 and 3
    assert R.lands(Z, E.assign(at=[12, 3, 5]))[0] == 0
    old, R.DRAWS = R.DRAWS, 20000
    try: assert abs(R.lands(Z, E)[1] - 100 * 8 / 19) < 1.5          # 19 places for the border, 4 of them near each event
    finally: R.DRAWS = old


def test_between():
    s = S.stays([r((0, 2), (1, 9), (2, 3), (3, 8), (4, 3), (5, 3)), r((1, 9), (2, 5), (3, 6))]); assert s[R.between(s, 5)][["play", "length"]].values.tolist() == [[0, 3], [1, 5]] and s[R.between(s, 3)].length.tolist() == [3]
