import numpy as np
import pytest

from p1 import state_made as M, state_setup as S


@pytest.mark.parametrize("coin", [False, True])
def test_states_have_the_planned_lengths(coin):
    # long plays: in short ones the long stays are cut off and drop out
    Z = [M.chain(np.random.default_rng(i), 5000, coin)[0] for i in range(40)]; s = S.stays(Z); s = s[~s["first"] & ~s["last"]]
    for k, g in s.groupby("state"): assert abs(g.length.mean() / M.USUAL[k] - 1) < .1 and abs(g.length.std() / g.length.mean() - (np.sqrt(1 - 1 / M.USUAL[k]) if coin else .2)) < .12


def test_order_has_no_state_after_itself(): P = M.order(); assert np.allclose(P.sum(1), 1) and (np.diag(P) == 0).all()


def test_speed_and_turn_follow_the_state():
    s, w, z = M.by_states(np.random.default_rng(0), 400, False); assert (np.abs(np.diff(s)) <= M.RAMP + 1e-9).all() and all(np.allclose(np.abs(w[z == k]), M.TURN[k], rtol=.5) for k in np.unique(z)); st = S.stays([z]); ends = (st.start + st.length - 1)[st.length > 8]; assert (np.abs(s[ends] - M.SPEED[z[ends]]) < 1.5).all()


def test_spread_gives_back_what_goes_in():
    rng = np.random.default_rng(0); s, t = [], []
    for _ in range(300):
        v, a = np.zeros(80), np.zeros(80)
        for i in range(1, 80): v[i] = .95 * v[i - 1] + rng.normal() * .31; a[i] = .8 * a[i - 1] + rng.normal() * .6
        s.append(4 + v); t.append(30 * a)
    W = M.spread(s, t, np.ones(300)); O = [M.wander(np.random.default_rng(i), 80, W) for i in range(400)]; a, b = np.concatenate([o[0] for o in O]), np.concatenate([o[1] for o in O]); q = (.1, .5, .9)
    assert np.allclose(np.quantile(a, q), np.quantile(np.concatenate(s), q), atol=.15) and np.allclose(np.quantile(np.abs(b), q), np.quantile(np.abs(np.concatenate(t)), q), rtol=.12); assert abs(W["alike"][0][1] - .95) < .03 and abs(W["alike"][1][1] - .8) < .04


def test_same_play_twice():
    nm = {"phi1": .5, "phi2": .2, "sd": .03}; a, b = (M.make(("lengths", 3, 50, None, nm)) for _ in range(2)); assert np.array_equal(a["x"], b["x"]) and len(a["truth"]) == 46 == len(a["levels"]["1x"]["D"]); assert not np.allclose(a["levels"]["1x"]["D"], a["levels"]["as made"]["D"])


def test_curve_of_the_length_model():
    from p1 import state_ssm as A
    m = A.make(2, 1, True).transitions; m.rs, m.ps = np.array([20, 1]), np.array([.3, .5]); mean, sd = M.curve(type("m", (), {"transitions": m})); assert np.allclose(mean, [1 + 6 / .7, 2]) and np.allclose(sd, [np.sqrt(6) / .7, np.sqrt(.5) / .5])
