"""Scene loading (PCA-30 cache), random / official splits, allowed-region mask.

The PCA-30 features are cached as <cache dir>/<name>_pca30[_inductive].npz. The cache directory is the environment
variable SPIKEFREE_CACHE if set, else <repository>/outputs/cache.
"""
import os

import numpy as np

PCA_DIM = 30
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILES = {
    "IP": ("Indian_pines_corrected.mat", "Indian_pines_gt.mat"),
    "PU": ("PaviaU.mat", "PaviaU_gt.mat"),
    "SA": ("Salinas_corrected.mat", "Salinas_gt.mat"),
    "WHLK": ("WHU_Hi_LongKou.mat", "WHU_Hi_LongKou_gt.mat"),
    "WHHC": ("WHU_Hi_HanChuan.mat", "WHU_Hi_HanChuan_gt.mat"),
    "HU": ("2013_IEEE_GRSS_DF_Contest_CASI.mat", "2013_IEEE_GRSS_DF_Contest_GT.mat"),
}
HU_OFFICIAL = ("Houston_train_gt.mat", "Houston_test_gt.mat")


def _load_mat(path, ndim):
    """Largest ndim-D array in a .mat file (keys are not uniform across datasets)."""
    try:
        import scipy.io as sio
        m = sio.loadmat(path)
        arrs = [v for k, v in m.items() if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == ndim]
        return max(arrs, key=lambda a: a.size)
    except NotImplementedError:  # v7.3 (HDF5) mat
        import h5py
        with h5py.File(path, "r") as f:
            arrs = [np.array(v) for v in f.values() if hasattr(v, "shape") and len(v.shape) == ndim]
        return max(arrs, key=lambda a: a.size).T


def standardize_pca(img, fit_mask=None):
    """Per-band standardisation, PCA-30 and per-component unit std of img [H,W,C], all statistics (band mean / std,
    PCA basis, component std) fitted only on the pixels where fit_mask [H,W] is True (default: every pixel) and
    applied to the whole scene."""
    H, W, C = img.shape
    x = img.reshape(-1, C)
    fit = None if fit_mask is None else np.asarray(fit_mask, dtype=bool).reshape(-1)
    if fit is not None and not fit.any():
        raise ValueError("fit_mask selects no pixel")
    ref = x if fit is None else x[fit]
    x = (x - ref.mean(0)) / (ref.std(0) + 1e-6)
    if PCA_DIM < C:
        from sklearn.decomposition import PCA
        if fit is None:  # exactly the computation of the existing (transductive) caches
            x = PCA(PCA_DIM, random_state=0).fit_transform(x).astype(np.float32)
        else:
            x = PCA(PCA_DIM, random_state=0).fit(x[fit]).transform(x).astype(np.float32)
        x = x / (x if fit is None else x[fit]).std(0)
    return x.reshape(H, W, -1).astype(np.float32)


def _compute(data_root, name, inductive=False):
    """(x, gt) of a scene; inductive (HU official split only): statistics fitted on the allowed region of the
    official split (allowed_mask(..., inductive=True), same dilation rule as training), never on the test region."""
    img = _load_mat(os.path.join(data_root, FILES[name][0]), 3).astype(np.float32)
    gt = _load_mat(os.path.join(data_root, FILES[name][1]), 2).astype(np.int64)
    fit = None
    if inductive:
        tr, te = official_split(name, data_root, gt)
        fit = allowed_mask(gt.shape, tr, te, True)
    return standardize_pca(img, fit), gt


def cache_name(name, inductive=False):
    return "%s_pca%d%s.npz" % (name, PCA_DIM, "_inductive" if inductive else "")


def cache_dir():
    """Directory of the PCA caches: $SPIKEFREE_CACHE, else <repository>/outputs/cache."""
    return os.environ.get("SPIKEFREE_CACHE") or os.path.join(ROOT, "outputs", "cache")


def load_scene(name, data_root="data", inductive=False):
    """Return (x[H,W,30] float32, gt[H,W] int64, 0 = unlabeled). Reads the PCA cache, builds it if missing.
    inductive=True (the strictly inductive HU official split): features whose standardisation and PCA are fitted
    only on the allowed region of the official split, cached as <name>_pca30_inductive.npz."""
    if name not in FILES:
        raise KeyError("unknown dataset %r, expected one of %s" % (name, sorted(FILES)))
    if inductive and name != "HU":
        raise ValueError("inductive features exist only for the HU official split, got %r" % name)
    cache = os.path.join(cache_dir(), cache_name(name, inductive))
    if os.path.exists(cache):
        z = np.load(cache)
        return z["x"], z["gt"]
    x, gt = _compute(data_root, name, inductive)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, x=x, gt=gt)
    return x, gt


def random_split(gt, n_per_class, seed):
    """Per class: min(n, len // 2) random training pixels, the rest test. Returns (train_xy, test_xy) [N,2]."""
    rng = np.random.RandomState(seed)
    tr, te = [], []
    for c in range(1, int(gt.max()) + 1):
        idx = np.argwhere(gt == c)
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        k = min(n_per_class, max(1, len(idx) // 2))
        tr.append(idx[:k])
        te.append(idx[k:])
    return np.concatenate(tr), np.concatenate(te)


def official_split(name, data_root="data", gt=None):
    """Houston 2013 official train / test pixel coordinates. Checks that the regions are disjoint and, given the
    scene gt, that every official pixel is labeled in gt with the label of the official train / test map."""
    if name != "HU":
        raise ValueError("official split exists only for HU, got %r" % name)
    trm = _load_mat(os.path.join(data_root, HU_OFFICIAL[0]), 2)
    tem = _load_mat(os.path.join(data_root, HU_OFFICIAL[1]), 2)
    return check_official(trm, tem, gt)


def check_official(trm, tem, gt=None):
    """(train_xy, test_xy) of official train / test label maps, validated (see official_split)."""
    tr, te = np.argwhere(trm > 0), np.argwhere(tem > 0)
    if ((trm > 0) & (tem > 0)).any():
        raise ValueError("official train and test regions overlap")
    if gt is not None:
        if trm.shape != gt.shape or tem.shape != gt.shape:
            raise ValueError("official maps %s / %s do not match the scene %s" % (trm.shape, tem.shape, gt.shape))
        for xy, mp, what in ((tr, trm, "train"), (te, tem, "test")):
            g = gt[xy[:, 0], xy[:, 1]]
            if (g < 1).any():
                raise ValueError("official %s pixels unlabeled in gt: %d" % (what, int((g < 1).sum())))
            if not np.array_equal(g, mp[xy[:, 0], xy[:, 1]].astype(g.dtype)):
                raise ValueError("official %s labels differ from gt at %d pixels"
                                 % (what, int((g != mp[xy[:, 0], xy[:, 1]]).sum())))
    return tr, te


def allowed_mask(shape, train_xy, test_xy, inductive, dilate=5):
    """Pixels the model may see. Transductive: all True. Inductive: False on test pixels and on the
    dilate x dilate dilation of the test region (the official Houston test GT area); training pixels are always True."""
    m = np.ones(tuple(shape), dtype=bool)
    if not inductive:
        return m
    from scipy.ndimage import binary_dilation
    t = np.zeros(tuple(shape), dtype=bool)
    t[test_xy[:, 0], test_xy[:, 1]] = True
    m &= ~binary_dilation(t, structure=np.ones((dilate, dilate), dtype=bool))
    m[train_xy[:, 0], train_xy[:, 1]] = True  # training pixels stay visible even when next to the test region
    return m
