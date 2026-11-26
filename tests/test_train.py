import pytest
import numpy as np
import torch

from spikefree.data import load_scene, random_split, allowed_mask
from spikefree.model import SpikeFreeNet
from spikefree.train import CropSampler, sparse_ce, kd_loss, kd_mask, train_model

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _toy(inductive):
    rng = np.random.RandomState(0)
    x = (rng.rand(40, 40, 30).astype(np.float32) + 1.0)  # strictly positive: zero means masked
    gt = np.zeros((40, 40), dtype=np.int64)
    gt[:, :20] = rng.randint(1, 4, (40, 20))
    train_xy = np.argwhere(gt > 0)[::7]
    gt_train = np.zeros_like(gt)
    gt_train[train_xy[:, 0], train_xy[:, 1]] = gt[train_xy[:, 0], train_xy[:, 1]]
    test_xy = np.argwhere(np.arange(40)[None, :].repeat(40, 0) >= 20)
    allowed = allowed_mask(gt.shape, train_xy, test_xy, inductive, dilate=1)
    return x, gt_train, allowed


def test_inductive_crop_never_sees_test_region():
    x, gt_train, allowed = _toy(True)
    s = CropSampler(x, gt_train, allowed, crop=16, jitter=6, device=DEV)
    rng = np.random.RandomState(0)
    nforbid = 0
    for _ in range(200 // 8):
        xc, lab, keep = s.sample(8, rng)
        xc, lab, keep = xc.cpu(), lab.cpu(), keep.cpu()
        assert (xc.permute(0, 2, 3, 1)[~keep] == 0).all()
        assert (lab[~keep] == 0).all()
        assert (xc.abs().sum(1)[keep] > 0).all()  # kept pixels carry data
        nforbid += int((~keep).sum())
    assert nforbid > 0


def test_transductive_crop_keeps_all():
    x, gt_train, allowed = _toy(False)
    s = CropSampler(x, gt_train, allowed, crop=16, jitter=6, device=DEV)
    xc, lab, keep = s.sample(8, np.random.RandomState(0))
    assert keep.all() and xc.shape == (8, 30, 16, 16) and lab.shape == (8, 16, 16)
    assert (lab > 0).any()


def test_kd_loss_zero_when_equal():
    z = torch.randn(2, 5, 6, 6)
    keep = torch.ones(2, 6, 6, dtype=torch.bool)
    assert kd_loss(z, z.clone(), keep, 2.0).abs() < 1e-6


def test_kd_ignores_masked_pixels():
    s, t = torch.randn(2, 5, 6, 6), torch.randn(2, 5, 6, 6)
    keep = torch.rand(2, 6, 6) > 0.5
    a = kd_loss(s, t, keep, 2.0)
    s2 = s.clone()
    s2.permute(0, 2, 3, 1)[~keep] = torch.randn(int((~keep).sum()), 5) * 50
    assert torch.allclose(a, kd_loss(s2, t, keep, 2.0))


def test_sparse_ce_ignores_unlabeled():
    z = torch.randn(2, 4, 5, 5)
    lab = torch.zeros(2, 5, 5, dtype=torch.long)
    lab[0, 1, 1] = 3
    a = sparse_ce(z, lab)
    z2 = z.clone()
    z2[0, :, 2, 2] += 100.0
    z2[1] += 50.0
    assert torch.allclose(a, sparse_ce(z2, lab))
    ref = torch.nn.functional.cross_entropy(z[0, :, 1, 1][None], torch.tensor([2]))
    assert torch.allclose(a, ref)


def test_train_reduces_loss():
    x, gt = load_scene("PU")
    tr, te = random_split(gt, 30, 0)
    gt_train = np.zeros_like(gt)
    gt_train[tr[:, 0], tr[:, 1]] = gt[tr[:, 0], tr[:, 1]]
    allowed = allowed_mask(gt.shape, tr, te, False)
    s = CropSampler(x, gt_train, allowed, crop=32, jitter=8, device="cuda")
    net = SpikeFreeNet(30, int(gt.max()), D=16, depth=2).cuda()
    r = train_model(net, s, T=2, iters=100, seed=0)
    assert r["final_loss"] < 0.7 * r["loss_first"]
    assert r["train_s"] > 0


def test_kd_mask_modes():
    keep = torch.tensor([[[True, True, False, True]]])
    lab = torch.tensor([[[0, 2, 1, 3]]])
    assert torch.equal(kd_mask(keep, lab, "keep"), keep)
    assert torch.equal(kd_mask(keep, lab, "labeled"), torch.tensor([[[False, True, False, True]]]))
    with pytest.raises(ValueError):
        kd_mask(keep, lab, "bogus")


def test_kd_mask_unlabeled_matched():
    """As many distilled pixels as "labeled", drawn at random from the allowed unlabeled
    pixels of the crop batch."""
    g = torch.Generator().manual_seed(0)
    keep = torch.rand(4, 16, 16, generator=g) > 0.2
    lab = torch.where(torch.rand(4, 16, 16, generator=g) > 0.9, torch.tensor(2), torch.tensor(0))
    n = int((keep & (lab > 0)).sum())
    assert n > 0
    torch.manual_seed(1)
    a = kd_mask(keep, lab, "unlabeled_matched")
    assert a.shape == keep.shape and a.dtype == torch.bool
    assert int(a.sum()) == n and not (a & ~keep).any() and not (a & (lab > 0)).any()
    torch.manual_seed(2)
    assert not torch.equal(kd_mask(keep, lab, "unlabeled_matched"), a)  # a fresh draw per call
    # fewer unlabeled candidates than labeled pixels: all candidates are taken
    everywhere = torch.ones_like(keep)
    lab2 = torch.where(keep, torch.tensor(1), torch.tensor(0))  # ~80% labeled, ~20% unlabeled
    assert int(kd_mask(everywhere, lab2, "unlabeled_matched").sum()) == int((lab2 == 0).sum())


def test_train_kd_labeled_only_uses_mask(monkeypatch):
    """With kd_mask="labeled" kd_loss only ever receives pixels with lab > 0."""
    import spikefree.train as tr_mod
    seen = []
    real = tr_mod.kd_loss

    def spy(s, t, keep, tau):
        seen.append(keep.clone())
        return real(s, t, keep, tau)

    monkeypatch.setattr(tr_mod, "kd_loss", spy)
    x, gt = load_scene("PU")
    tr, te = random_split(gt, 30, 0)
    gt_train = np.zeros_like(gt)
    gt_train[tr[:, 0], tr[:, 1]] = gt[tr[:, 0], tr[:, 1]]
    s = CropSampler(x, gt_train, allowed_mask(gt.shape, tr, te, False), crop=32, jitter=8, device=DEV)
    teacher = SpikeFreeNet(30, int(gt.max()), D=8, depth=1, snn=False).to(DEV)
    fracs = {}
    for mode in ("keep", "labeled", "unlabeled_matched"):
        seen.clear()
        net = SpikeFreeNet(30, int(gt.max()), D=8, depth=1).to(DEV)
        train_model(net, s, T=2, iters=3, teacher=teacher, seed=0, kd_mask=mode)
        assert len(seen) == 3
        fracs[mode] = float(torch.stack(seen).float().mean())
        assert (fracs[mode] == 1.0) if mode == "keep" else (0 < fracs[mode] < 0.2)
    assert fracs["unlabeled_matched"] == fracs["labeled"]  # same crops (same seed), same pixel count
    with pytest.raises(ValueError):
        train_model(net, s, T=2, iters=1, teacher=teacher, kd_mask="bogus")
