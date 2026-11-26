import os

import numpy as np

from spikefree.data import allowed_mask, load_scene, official_split, random_split


def _set(a):
    return set(map(tuple, a))


def test_random_split_counts():
    _, gt = load_scene("PU")
    tr, te = random_split(gt, 30, 0)
    for c in range(1, gt.max() + 1):
        assert (gt[tr[:, 0], tr[:, 1]] == c).sum() == 30
    assert not (_set(tr) & _set(te))
    assert len(tr) + len(te) == (gt > 0).sum()


def test_split_deterministic():
    _, gt = load_scene("PU")
    a, _ = random_split(gt, 30, 0)
    b, _ = random_split(gt, 30, 0)
    c, _ = random_split(gt, 30, 1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_split_small_class_keeps_test_samples():
    _, gt = load_scene("IP")
    tr, te = random_split(gt, 30, 0)
    n = {c: (gt == c).sum() for c in range(1, gt.max() + 1)}
    small = [c for c, v in n.items() if v == 20]
    assert small
    for c in small:
        assert (gt[tr[:, 0], tr[:, 1]] == c).sum() == 10
        assert (gt[te[:, 0], te[:, 1]] == c).sum() == 10


def test_official_split_hu():
    tr, te = official_split("HU")
    assert len(tr) == 2832 and len(te) == 12197


def test_allowed_mask_inductive():
    x, gt = load_scene("HU")
    tr, te = official_split("HU")
    m = allowed_mask(gt.shape, tr, te, True)
    assert not m[te[:, 0], te[:, 1]].any()
    assert m[tr[:, 0], tr[:, 1]].all()
    assert m.any() and not m.all()
    assert allowed_mask(gt.shape, tr, te, False).all()


def test_load_scene_shape():
    x, gt = load_scene("PU")
    assert x.shape == (610, 340, 30) and x.dtype == np.float32
    assert gt.shape == (610, 340) and gt.dtype == np.int64 and gt.max() == 9


# ---------------------------------------------------------------- inductive features, split checks
import pytest  # noqa: E402

import spikefree.data as D  # noqa: E402


def _synthetic(H=24, W=30, C=40, seed=0):
    rng = np.random.RandomState(seed)
    img = (rng.randn(H, W, C) @ rng.randn(C, C)).astype(np.float32)
    gt = rng.randint(1, 4, size=(H, W)).astype(np.int64)
    trm, tem = np.zeros((H, W), np.int64), np.zeros((H, W), np.int64)
    trm[:, :10] = gt[:, :10]  # official-like disjoint regions: train left, test right
    tem[:, 18:] = gt[:, 18:]
    return img, gt, trm, tem


def test_standardize_pca_statistics_from_fit_pixels_only():
    img, gt, trm, tem = _synthetic()
    tr, te = D.check_official(trm, tem, gt)
    fit = D.allowed_mask(gt.shape, tr, te, True)
    assert fit.any() and not fit.all()
    a = D.standardize_pca(img, fit)
    assert a.shape == (24, 30, 30) and a.dtype == np.float32
    assert np.allclose(a[fit].mean(0), 0, atol=1e-4) and np.allclose(a[fit].std(0), 1, atol=1e-4)
    img2 = img.copy()
    img2[~fit] = img2[~fit] * 50 + 1000  # forbidden pixels must not influence any statistic
    b = D.standardize_pca(img2, fit)
    assert np.allclose(a[fit], b[fit], atol=1e-4)
    full = D.standardize_pca(img)
    assert not np.allclose(full[fit], a[fit], atol=1e-3)  # differs from the all-pixel fit


def _fake_loader(monkeypatch, img, gt, trm, tem):
    maps = {D.FILES["HU"][0]: img, D.FILES["HU"][1]: gt, D.HU_OFFICIAL[0]: trm, D.HU_OFFICIAL[1]: tem}
    monkeypatch.setattr(D, "_load_mat", lambda path, ndim: maps[os.path.basename(path)])


def test_compute_inductive_fits_on_allowed_region(monkeypatch):
    img, gt, trm, tem = _synthetic()
    _fake_loader(monkeypatch, img, gt, trm, tem)
    x, g = D._compute("data", "HU", inductive=True)
    tr, te = D.check_official(trm, tem, gt)
    fit = D.allowed_mask(gt.shape, tr, te, True)
    assert np.array_equal(g, gt) and np.allclose(x, D.standardize_pca(img, fit))
    img2 = img.copy()
    img2[te[:, 0], te[:, 1]] += 100.0  # changing test pixels leaves the features of allowed pixels unchanged
    _fake_loader(monkeypatch, img2, gt, trm, tem)
    x2, _ = D._compute("data", "HU", inductive=True)
    assert np.allclose(x[fit], x2[fit], atol=1e-4)
    xt, _ = D._compute("data", "HU", inductive=False)
    assert not np.allclose(xt[fit], x[fit], atol=1e-3)


def test_load_scene_inductive_cache_name(monkeypatch, tmp_path):
    img, gt, trm, tem = _synthetic()
    _fake_loader(monkeypatch, img, gt, trm, tem)
    monkeypatch.setenv("SPIKEFREE_CACHE", str(tmp_path / "cache"))
    root = str(tmp_path / "data")
    x, _ = D.load_scene("HU", root, inductive=True)
    assert os.path.exists(str(tmp_path / "cache" / "HU_pca30_inductive.npz"))
    assert not os.path.exists(str(tmp_path / "cache" / "HU_pca30.npz"))
    monkeypatch.setattr(D, "_compute", lambda *a: (_ for _ in ()).throw(AssertionError("recomputed")))
    assert np.array_equal(D.load_scene("HU", root, inductive=True)[0], x)  # read back from the cache
    with pytest.raises(ValueError):
        D.load_scene("PU", root, inductive=True)


def test_inductive_hu_features_differ_from_transductive():
    name = D.cache_name("HU", True)
    if not os.path.exists(os.path.join(D.cache_dir(), name)):
        pytest.skip("HU inductive cache not built (python scripts/build_cache.py HU:inductive)")
    xi, gi = load_scene("HU", inductive=True)
    xt, gt = load_scene("HU")
    tr, te = official_split("HU", gt=gt)
    fit = allowed_mask(gt.shape, tr, te, True)
    assert np.array_equal(gi, gt) and xi.shape == xt.shape == (349, 1905, 30)
    assert not np.allclose(xi, xt, atol=1e-3)
    assert np.allclose(xi[fit].mean(0), 0, atol=1e-3) and np.allclose(xi[fit].std(0), 1, atol=1e-3)


def test_official_split_matches_gt_and_files():
    _, gt = load_scene("HU")
    tr, te = official_split("HU", gt=gt)
    assert (gt[te[:, 0], te[:, 1]] > 0).all() and (gt[tr[:, 0], tr[:, 1]] > 0).all()
    trm = D._load_mat(os.path.join("data", D.HU_OFFICIAL[0]), 2)
    tem = D._load_mat(os.path.join("data", D.HU_OFFICIAL[1]), 2)
    assert np.array_equal(gt[tr[:, 0], tr[:, 1]], trm[tr[:, 0], tr[:, 1]])
    assert np.array_equal(gt[te[:, 0], te[:, 1]], tem[te[:, 0], te[:, 1]])
    assert not (_set(tr) & _set(te))


def test_check_official_rejects_bad_maps():
    img, gt, trm, tem = _synthetic()
    bad = tem.copy()
    bad[0, 0] = 1  # overlaps the training region
    with pytest.raises(ValueError, match="overlap"):
        D.check_official(trm, bad, gt)
    bad = tem.copy()
    bad[0, 20] = gt[0, 20] % 3 + 1  # wrong label
    with pytest.raises(ValueError, match="differ"):
        D.check_official(trm, bad, gt)
    g0 = gt.copy()
    g0[0, 20] = 0  # official test pixel unlabeled in gt
    with pytest.raises(ValueError, match="unlabeled"):
        D.check_official(trm, tem, g0)
