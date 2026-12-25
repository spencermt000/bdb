"""v3.0 features, step 1: small examples worked out by hand."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from p1 import feat3_trust as T


def test_order_kept_equals_spearman_and_weights_are_copies():
    r = np.random.default_rng(0); a = r.integers(0, 9, 200).astype(float); b = a + r.normal(0, 3, 200); k = r.integers(1, 5, 200)
    assert T.order_kept(a, b, np.ones(200)) == pytest.approx(spearmanr(a, b)[0]); assert T.order_kept(a, b, k.astype(float)) == pytest.approx(spearmanr(np.repeat(a, k), np.repeat(b, k))[0])
    assert T.order_kept(a, -a, k * .1) == pytest.approx(-1) and T.order_kept(a, a ** 3, k * .1) == pytest.approx(1) and np.isnan(T.order_kept(a, a * 0, k * 1.)) and np.isnan(T.order_kept(a[:2], a[:2], k[:2]))


def test_wild_uses_sizes():
    v = np.r_[np.full(985, 1.), np.full(10, 2.), np.full(5, -30.)]; hi, lo, x = T.wild(v, np.ones(1000)); assert (hi, lo, x) == (30, 2, 15)


def test_flat():
    top, n = T.flat(np.r_[np.zeros(80), np.ones(15), np.full(5, 2.)], np.ones(100), True); assert top == 80 and n == 2
    top, n = T.flat(np.linspace(0, 1, 100001), np.ones(100001)); assert top < .01 and 88 <= n <= 91
    assert T.flat(np.r_[np.zeros(95), np.arange(1, 6)], np.ones(100))[1] == 1


def test_marks():
    base = dict(kind="k", blank=0, wild=1, most_common=1, values_90=80); A = pd.DataFrame([{**base, "feature": "a"}, {**base, "feature": "b", "blank": 20, "wild": 5.1, "most_common": 50}, {**base, "feature": "c", "values_90": 5}])
    O = pd.DataFrame([dict(kind="k", feature=f, version=v, group=g, order=o) for f, lo in (("a", .95), ("b", .95), ("c", .85)) for v, g, o in [("0.5x", "both", .97), *[("0.5x", y, .97) for y in T.YEARS[:2]], ("0.5x", T.YEARS[2], lo), ("0.5x", "under 2", .8 if f == "a" else .95), ("1x", "both", .9), ("grid", "games", .89 if f == "c" else .9)]])
    M = T.marks(A, O); assert M.feature.tolist() == ["b", "c", "a"] and M.what.tolist() == ["blank, wild, flat", "flat, noisy, grid", "slow"]
