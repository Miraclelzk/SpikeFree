import numpy as np
import torch

import pytest

from spikefree.infer import boundary_mask, metrics, predict_scene, receptive_radius
from spikefree.model import SpikeFreeNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _randomize_bn(net, seed):
    g = torch.Generator().manual_seed(seed)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.1)
            m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.weight.data.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.bias.data.copy_(torch.randn(m.num_features, generator=g) * 0.3 + 0.5)


def test_tiled_equals_full():
    """Float64 so that different cuDNN algorithms for different tile shapes cannot flip near-ties
    (in float32 a handful of ANN pixels with logit gaps ~1e-6 can differ)."""
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    blocks = rng.randn(10, 10, 30) * 2  # piecewise-constant regions of 20 x 15 pixels, plus noise
    x = (np.kron(blocks, np.ones((20, 15, 1))) + 0.3 * rng.randn(200, 150, 30)).astype(np.float32)
    for snn in (True, False):
        net = SpikeFreeNet(30, 7, D=32, depth=4, pool=11, snn=snn).to(DEV).double()
        _randomize_bn(net, 1)
        net.head.bias.data.zero_()
        net.eval()
        assert receptive_radius(net) == 10
        full = predict_scene(net, x, T=2, tile=0)
        tiled = predict_scene(net, x, T=2, tile=64, halo=32)
        tight = predict_scene(net, x, T=2, tile=48, halo=10)  # halo exactly the receptive-field radius
        assert full.shape == (200, 150) and full.dtype.kind == "i"
        assert full.min() >= 1 and full.max() <= 7
        assert len(np.unique(full)) > 1  # a non-trivial map
        if snn:
            assert 0.01 < np.mean(net.firing_rates()) < 0.99
        assert (full == tiled).all(), "snn=%s: %d pixels differ" % (snn, int((full != tiled).sum()))
        assert (full == tight).all(), "snn=%s: %d pixels differ" % (snn, int((full != tight).sum()))
        with pytest.raises(ValueError):
            predict_scene(net, x, T=2, tile=64, halo=9)


def test_logit_box_equals_box_head():
    """Post-hoc k x k box on the logits of a no-box net == the trained box head (the 1x1 head is linear and the
    box preserves constants, padding excluded): the no-box ablation plus this filter differs from the full model
    only in training."""
    from spikefree.infer import post_filter_preds, scene_logits
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    x = (np.kron(rng.randn(8, 6, 30) * 2, np.ones((10, 12, 1))) + 0.3 * rng.randn(80, 72, 30)).astype(np.float32)
    for snn in (True, False):
        box = SpikeFreeNet(30, 5, D=16, depth=4, pool=11, snn=snn, shortcut="iand" if snn else "membrane")
        box = box.to(DEV).double()
        _randomize_bn(box, 2)
        nobox = SpikeFreeNet(30, 5, D=16, depth=4, pool=0, snn=snn, shortcut=box.shortcut).to(DEV).double()
        nobox.load_state_dict(box.state_dict())
        box.eval(), nobox.eval()
        lg = scene_logits(nobox, x, T=1)
        assert tuple(lg.shape) == (5, 80, 72)
        want = predict_scene(box, x, T=1)
        got = post_filter_preds(lg, k=11)["logit_box"]
        assert got.shape == want.shape and len(np.unique(want)) > 1
        assert (got == want).all(), "snn=%s: %d pixels differ" % (snn, int((got != want).sum()))
        tiled = scene_logits(nobox, x, T=1, tile=32, halo=8)
        assert torch.allclose(tiled, lg)


def test_majority_filter():
    from spikefree.infer import post_filter_preds
    lab = np.ones((30, 30), dtype=np.int64)
    lab[:, 15:] = 3  # two halves
    lab[7, 7] = 2  # an isolated pixel inside class 1
    lg = torch.zeros(3, 30, 30, dtype=torch.float64)
    lg.scatter_(0, torch.as_tensor(lab - 1)[None], 1.0)
    m = post_filter_preds(lg, k=5)["majority"]
    assert m.dtype.kind == "i" and m[7, 7] == 1  # isolated label removed
    assert (m[:, :13] == 1).all() and (m[:, 17:] == 3).all()  # halves kept away from the edge
    assert set(post_filter_preds(lg, k=5)) == {"logit_box", "majority"}


def test_metrics_perfect():
    gt = np.zeros((30, 20), dtype=np.int64)
    gt[:15, :10], gt[:15, 10:], gt[15:, :10], gt[15:, 10:] = 1, 2, 3, 4
    gt[::7, ::3] = 0
    test_xy = np.argwhere(gt > 0)
    m = metrics(gt.copy(), gt, test_xy)
    assert m["OA"] == 100 and m["AA"] == 100 and abs(m["kappa"] - 100) < 1e-9
    assert m["per_class"] == [100.0] * 4
    assert m["boundary_acc"] == 100 and m["interior_acc"] == 100


def test_metrics_known_values():
    gt = np.array([[1, 1, 2, 2]])
    pred = np.array([[1, 2, 2, 2]])
    m = metrics(pred, gt, np.argwhere(gt > 0))
    assert abs(m["OA"] - 75) < 1e-9 and abs(m["AA"] - 75) < 1e-9
    assert abs(m["kappa"] - 50) < 1e-9  # po 0.75, pe 0.5
    assert m["per_class"] == [50.0, 100.0]


def test_boundary_definition():
    gt = np.array([
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 2, 0],
        [0, 0, 0, 0, 2, 2],
    ])
    b = boundary_mask(gt)
    expect = np.zeros_like(gt, dtype=bool)
    # class-1 pixels within Chebyshev distance 2 of a class-2 pixel: only (2,2) (distance 2 to (4,4))
    expect[2, 2] = True
    # class-2 pixels within distance 2 of a class-1 pixel: (4,4) (distance 2 to (2,2))
    expect[4, 4] = True
    assert (b == expect).all(), np.argwhere(b)
    # unlabeled neighbours never make a pixel a boundary pixel; label 0 pixels are never boundary
    assert not b[gt == 0].any()
    test_xy = np.argwhere(gt > 0)
    pred = gt.copy()
    pred[2, 2] = 2  # the only error is on a boundary pixel
    m = metrics(pred, gt, test_xy)
    assert m["boundary_acc"] == 50 and m["interior_acc"] == 100


def test_metrics_rejects_unlabeled_test_pixel():
    gt = np.array([[1, 2], [0, 1]])
    pred = np.ones((2, 2), dtype=np.int64)
    with pytest.raises(ValueError, match="labeled"):
        metrics(pred, gt, np.array([[0, 0], [1, 0]]))
    assert metrics(pred, gt, np.array([[0, 0], [1, 1]]))["OA"] == 100.0
