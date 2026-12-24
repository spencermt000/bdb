"""Frame map: frames to pieces, sliding, coordinates, distances through tables, order."""
import numpy as np
import pytest

from p1 import framemap as F

rng = np.random.default_rng(0)


def test_spread():
    t, p, l, o = F.spread([2, 12], 20, [7, 9]); assert t[:2].tolist() == [0, 0] and t[2] == 7 and t[12] == 9; np.testing.assert_allclose(p[2:12], np.arange(1, 11) / 10); assert p[3] == .2 and l[5] == 10 and l[15] == 8 and not o[11] and o[12] and not o[0]


def test_slide_keeps_every_layer():
    X = np.arange(30).reshape(10, 3); Y = F.slide(X, 7, (0, 2, 5)); assert np.array_equal(Y[:, 0], X[:, 0]) and np.array_equal(Y[7:], X[7:]) and all(sorted(Y[:, j]) == sorted(X[:, j]) for j in range(3)) and Y[2, 1] == X[0, 1]


def test_coordinates_of_flat_points():
    X = rng.normal(size=(30, 3)); D = np.linalg.norm(X[:, None] - X[None], axis=-1); w = rng.integers(1, 50, 30); C, share, neg = F.coordinates(D, w, 1 - 1e-9); assert C.shape[1] == 3 and neg < 1e-9; k = F.kept(D, C, w); assert k["type pairs"][0] > .999 and k["frame pairs"][1] < .1


def test_saved_distances_and_held():
    D = F.saved_distances(); w = np.ones(48); H = F.with_held(D[2], w); assert H.shape == (49, 49) and np.allclose(H[48, :48], D[2].mean()) and H[48, 48] == 0


def frames(n=400):
    T = np.c_[rng.integers(1, 12, n), rng.integers(1, 9, n), rng.integers(1, 7, n)].astype(np.int16); P, S = rng.random((n, 3)).astype(np.float32), rng.normal(2, 1, (n, 3)).astype(np.float32); h = rng.random(n) < .1; T[h, 2] = F.HELD; P[h, 2] = S[h, 2] = np.nan; return T, P, S


@pytest.mark.parametrize("run", F.RUNS)
def test_tables_give_the_same_distances(run):
    T, P, S = frames(); s = F.Space(run, T, P, S, F.saved_distances()); X = s.vectors(T, P, S); X = np.asarray(X.todense()) if run[0] == "A" else X; at, far = s.nearest(T[:50], P[:50], S[:50], X[100:200], 3); D = np.linalg.norm(X[:50, None] - X[None, 100:200], axis=-1); np.testing.assert_allclose(far, np.sort(D, 1)[:, :3], atol=2e-3); assert X.shape[1] == max(max(b) for b in s.blocks().values()) + 1


@pytest.mark.parametrize("run", F.RUNS)
def test_layers_count_equally(run):
    T, P, S = frames(4000); s = F.Space(run, T, P, S, F.saved_distances()); X = s.vectors(T, P, S); X = np.asarray(X.todense()) if run[0] == "A" else X; b = s.blocks(); v = [sum(X[:, b[c]].var(0).sum() for c in b if c.startswith(l)) for l in ("path", "speed", "angle")]; np.testing.assert_allclose(v[:2], 1, atol=.03); assert .85 < v[2] < 1.03          # held frames have no position or length


def test_type_numbers_are_no_amount():
    T = np.array([[1, 1, 1], [2, 1, 1], [9, 1, 1]] * 20, np.int16); P, S = rng.random((60, 3)), rng.random((60, 3)); P[:], S[:] = P[0] + np.arange(60)[:, None] % 2, S[0] + np.arange(60)[:, None] % 2; X = np.asarray(F.Space("A6", T, P, S).vectors(T, P, S).todense()); a, b, c = X[0], X[4], X[2]; assert np.isclose(np.linalg.norm(a[:181] - b[:181]), np.linalg.norm(a[:181] - c[:181]))


def test_order_and_number():
    N = F.next_counts([0, 0, 1, 1, 2, 0, 1], [1, 1, 1, 1, 1, 2, 2], 3); assert N[0, 1] == 2 and N[1, 2] == 1 and N.sum() == 3; assert F.number([2, 3, 4], [.9, .85, .5]) == 3 and F.number([2, 3], [.1, .3]) == 3; assert F.runs_of([1, 1, 2, 1]).tolist() == [1, 2, 1]


def test_values_of_a_play():
    x = np.r_[np.linspace(0, 8, 25), np.full(15, 8.)]; y = np.r_[np.zeros(25), np.linspace(.4, 8, 15)]; T, P, S, O, _ = F.values(np.arange(40), x, y); assert T.shape == (40, 3) and (T >= 1).all() and O[-1].all() and (P[np.isfinite(P)] <= 1).all() and np.isnan(P[T[:, 2] == F.HELD, 2]).all()


def test_on_map():
    XY = np.array([[0, 0], [.2, 0], [9, 9.]]); q = F.on_map(np.array([[0, 1, 2]]), np.array([[1., 1, 1]]), XY); np.testing.assert_allclose(q, [[.1, 0]], atol=1e-6)


def test_ward_tree_and_sliding_in_place():
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score
    import pandas as pd
    from p1 import framemap_fit as H
    X = rng.normal(size=(200, 4)); m = AgglomerativeClustering(None, distance_threshold=0, linkage="ward").fit(X)
    for k, l in zip((2, 5, 9), H.from_tree(m.children_, 200, (2, 5, 9))): assert adjusted_rand_score(l, AgglomerativeClustering(k, linkage="ward").fit(X).labels_) == 1
    B = pd.DataFrame({"off": [0, 10], "usable": [7, 1]}); at = H.slid_rows(B, 15, 1); assert np.array_equal(at[:, 0], np.arange(15)) and np.array_equal(at[7:], np.arange(7, 15)[:, None].repeat(3, 1)) and sorted(at[:7, 1]) == list(range(7)) and at[0, 1] != 0


def test_viewer_page_and_picture():
    import base64, io
    from PIL import Image
    from p1 import framemap_view as W
    p = W.page(); assert p.count("/*DATA*/") == 1 and p.count('id="map"') == 1 and "http://" not in p.replace("http://www.w3.org", "") and "https://" not in p
    xy = np.r_[rng.normal(0, .1, (500, 2)), rng.normal(5, .1, (300, 2)), [[np.nan] * 2]]; c = np.r_[np.full(500, 1), np.full(300, 2), 0]; im, (x0, y0, w), at = W.picture(xy, c, 2, 100); a = np.array(Image.open(io.BytesIO(base64.b64decode(im.split(",")[1])))); assert a.shape == (100, 100, 4); assert np.allclose(at[0], 0, atol=.4) and np.allclose(at[1], 5, atol=.4)
    col = int((0 - x0) / w * 100), 99 - int((0 - y0) / w * 100); near = a[col[1] - 6:col[1] + 7, col[0] - 6:col[0] + 7].reshape(-1, 4); near = near[near[:, 3] > 0]; assert len(near) and (near[:, :3] == [int(W.COLOR[0][i:i + 2], 16) for i in (1, 3, 5)]).all()


def test_first_pieces():
    from types import SimpleNamespace
    import pandas as pd
    from p1 import framemap_fit as H
    P = np.array([[.5, .5, np.nan], [1, 1, np.nan], [.5, .3, .5], [1, .6, 1], [.5, 1, .5]], np.float32); T = np.array([[1, 1, 49], [1, 1, 49], [1, 1, 3], [1, 1, 3], [2, 1, 3]]); H.D = SimpleNamespace(z={"frame": np.arange(5)}, n=5, play=np.zeros(5, int), P=P, T=T, B=pd.DataFrame({"off": [0]})); f = H.first_pieces(); assert f[:, 0].tolist() == [True, True, False, False, False] and f[:, 2].tolist() == [True] * 4 + [False]
