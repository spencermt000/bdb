"""v3.0 features, step 4: small examples worked out by hand."""
import numpy as np
import pytest

from p1 import feat3_setup as S3, feat3_useful as U, feat3_useful_run as R


def test_the_rows():
    r = U.rows(); assert r["both lists"] == ("1", "7", "9", "17", "36", "20", "24", "34", "53") and r["speed list without 36"] == ("1", "7", "9", "17") and r["speed list with 41a in place of 9"] == ("1", "7", "41a", "17", "36") and len(r["speed, all after step 2"]) == 8 and r["angle list with 38 added back"][-1] == "38" and "36" not in r["both lists without 36"]
    assert r["speed list, 7 from the whole play"] == ("1", "7w", "9", "17", "36"); assert all(a in r and (b in r or b in (U.SIX, U.AVG)) for a, b, _ in U.differences()); assert set(U.LOG) | set(U.SIGNED) | set(U.PLAIN) == set(U.USED) and len(U.LOG + U.SIGNED + U.PLAIN) == len(U.USED)


def test_scaling():
    v = np.r_[np.linspace(-3, 3, 999), np.nan]; w = np.ones(1000); s = U.fit(v, w, "sign x log", .5); z = U.scaled(v, s); assert z[499] == pytest.approx(0, abs=1e-9) and np.isnan(z[-1]) and np.nanstd(z) == pytest.approx(1) and z[0] == pytest.approx(-z[998]); assert U.prepare(np.array([1.5]), "sign x log", .5)[0] == pytest.approx(np.log(4))
    s = U.fit(np.abs(v), w, "log", 1.); z = U.scaled(np.array([1e9, 0]), s); assert z[0] == pytest.approx((np.log(4) - s["mean"]) / s["sd"], abs=.02) and z[1] < 0; assert U.fit(v, w, "log", 1., logs=False)["how"] == "plain"


def test_blanks_are_left_out():
    n = np.nan; assert U.apart(np.array([0., 0]), np.array([3., 4])) == pytest.approx(np.sqrt(12.5)); assert U.apart(np.array([0., n]), np.array([3., 4])) == 3; assert np.isnan(U.apart(np.array([n, 1.]), np.array([3., n])))


def test_gap_between_plays():
    X = np.array([[0.], [1], [9], [2], [np.nan], [5]]); still = np.array([0, 0, 1, 0, 0, 0], bool); off, n = np.array([0, 3]), np.array([3, 3]); ok = ~np.eye(2, dtype=bool); D = U.plays_apart(off, n, still, X, 7., ok, U.STRICT)
    assert np.isnan(D[0, 0]) and D[0, 1] == D[1, 0] == pytest.approx((2 + 7) / 2)                                 # window 2 is blank and skipped, window 3 is still against moving
    both = U.plays_apart(np.array([0, 1]), np.array([1, 1]), np.array([1, 1], bool), X[:2], 7., ok, U.STRICT); assert both[0, 1] == 0
    S = np.array([[0.], [5], [0], [0], [0], [5]]); no = np.zeros(6, bool); assert U.plays_apart(off, n, no, S, 7., ok, U.SLIP)[0, 1] < U.plays_apart(off, n, no, S, 7., ok, U.STRICT)[0, 1]


def test_top_speed_stops_at_the_throw():
    k = np.arange(-5, 60); v = np.where(k < 30, 3., 9.); x = np.cumsum(v) / 10; o = R.w_play((k, x, np.zeros(len(k)), 20, True)); f, V = o["cut"]; assert len(f) == 21 and len(V) == 17
    seven, whole = V[8, U.USED.index("7")], V[8, U.USED.index("7w")]; assert seven == pytest.approx(100, abs=1) and whole == pytest.approx(33.3, abs=1); assert set(R.w_play((k, x, np.zeros(len(k)), 59, False))) == {"whole"}


def test_drills_are_the_positions_averaged():
    d = np.array([.5, .4, .6]); r = [{"check": "main", "test": t, "row": q, "what": "closer", "draws": d + .1 * i + .05 * (q == "angle list without 20")} for i, t in enumerate(R.POS) for q in ("angle list", "angle list without 20")]; A, O = R.finish(r); assert A[(A.test == "drills") & (A.row == "angle list")].value.iloc[0] == pytest.approx(75) and O[O.test == "drills"]["diff"].iloc[0] == pytest.approx(5)
