"""v3.0 features, step 2: small examples worked out by hand."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from p1 import feat3_related as R


def test_the_list():
    assert len(R.LIST) == 38 and len({n.split()[0].rstrip("ab") for n in R.LIST}) == 37 and len(R.NAMES) == 39


def data(n=20000):
    r = np.random.default_rng(1); x = r.normal(size=n); return x, r, r.integers(0, 5, n)


def test_pairs():
    x, r, fold = data(); noise = r.normal(size=len(x)); hole = np.where(x > 1, np.nan, x + noise); V = np.c_[x, np.abs(x), -x ** 3, noise, hole]; D = R.all_pairs(V, np.ones(len(x)), fold, list("xabnh")).set_index(["a", "b"])
    assert len(D) == 10; p = D.loc[("x", "a")]; assert abs(p.order) < .03 and p.sizes == pytest.approx(1) and p.close == pytest.approx(1) and p.a_tells_b > .95 and p.b_tells_a < .01           # x knows its size, the size doesn't know the side
    p = D.loc[("x", "b")]; assert p.order == pytest.approx(-1, abs=1e-4) and p.a_tells_b > .99 and p.b_tells_a > .99; p = D.loc[("x", "n")]; assert abs(p.a_tells_b) < .01
    ok = ~np.isnan(hole); p = D.loc[("n", "h")]; assert p.windows == ok.sum() and p.order == pytest.approx(spearmanr(noise[ok], hole[ok])[0], abs=1e-4)


def test_weights_are_copies():
    r = np.random.default_rng(2); a, b, k = r.integers(0, 6, 300).astype(float), r.integers(0, 6, 300).astype(float), r.integers(1, 4, 300); b += a; f = r.integers(0, 5, 300); one = R.all_pairs(np.c_[a, b], k * .3, f, ["a", "b"]).iloc[0]; two = R.all_pairs(np.repeat(np.c_[a, b], k, 0), np.ones(k.sum()), np.repeat(f, k), ["a", "b"]).iloc[0]
    for c in ("order", "sizes", "a_tells_b", "b_tells_a"): assert one[c] == pytest.approx(two[c])


def test_groups_are_scored_on_players_not_used():
    fold = np.repeat(np.arange(5), 40); p = np.tile((np.arange(40) + .5) / 40, 5); q = np.where(fold == 0, p, 1 - p); assert R.tells(p, q[:, None], np.ones(200), fold)[0] < 1 - 1e-9 and R.tells(p, p[:, None], np.ones(200), fold)[0] > .99
    assert R.tells(p, np.random.default_rng(0).permutation(q)[:, None], np.ones(200), fold)[0] < .05


def test_families_need_every_pair():
    n = list("abcd"); G = pd.DataFrame(np.eye(4), n, n)
    for x, y, v in (("a", "b", .95), ("b", "c", .92), ("a", "c", .7), ("c", "d", .5), ("a", "d", .1), ("b", "d", .1)): G.at[x, y] = G.at[y, x] = v
    assert R.families(G, .9) == [["a", "b"]] and R.families(G, .7) == [["a", "b", "c"]] and R.families(G, .96) == []
