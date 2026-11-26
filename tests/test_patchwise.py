import numpy as np
import pytest
import torch
import torch.nn as nn

from spikefree.energy import Profiler
from spikefree.patchwise import hooks
from spikefree.patchwise.patch import PatchSource, predict_patch, profile_patch, train_patch

DEV = "cuda"


def _scene(H=20, W=24, seed=0):
    return np.random.RandomState(seed).randn(H, W, 30).astype(np.float32)


def test_patch_source_zero_pad_and_center():
    x = _scene(10, 12)
    src = PatchSource(x, 5, "cpu")
    p = src.get(np.array([[0, 0], [4, 7]])).numpy()
    assert p.shape == (2, 30, 5, 5)
    np.testing.assert_allclose(p[1, :, 2, 2], x[4, 7])
    np.testing.assert_allclose(p[1], x[2:7, 5:10].transpose(2, 0, 1))
    assert (p[0, :, :2, :] == 0).all() and (p[0, :, :, :2] == 0).all()  # zero padding outside the scene


class _Spy(nn.Module):
    """Records the largest input value; a tiny linear head so it trains."""

    def __init__(self, ncls):
        super().__init__()
        self.fc = nn.Linear(30, ncls)
        self.seen = 0.0

    def forward(self, x):
        self.seen = max(self.seen, float(x.abs().max()))
        return self.fc(x.mean((2, 3)))


def test_allowed_respected():
    """Inductive: training patch centres are training pixels inside the allowed region and every forbidden
    pixel of a patch is zero."""
    H, W = 30, 30
    x = np.ones((H, W, 30), np.float32)
    allowed = np.ones((H, W), bool)
    allowed[:, 15:] = False
    x[~allowed] = 1000.0
    gt = np.zeros((H, W), np.int64)
    tr = np.array([[5, 12], [20, 13], [10, 3], [25, 8]])
    gt[tr[:, 0], tr[:, 1]] = [1, 2, 1, 2]
    meta = dict(snn=False, patch=13, T=1, epochs=2, lr=1e-3, bs=2, opt="adamw", wd=0.0)
    spy = _Spy(2).to(DEV)
    r = train_patch(spy, meta, x, gt, tr, allowed, seed=0, min_iters=0)
    assert spy.seen == 1.0 and r["iters"] == 4
    bad = np.vstack([tr, [[3, 20]]])
    gt[3, 20] = 1
    with pytest.raises(ValueError):
        train_patch(spy, meta, x, gt, bad, allowed, seed=0)


@pytest.mark.parametrize("n,bs,paper", [(7, 64, 100), (270, 64, 100), (129, 64, 2), (65, 64, 1), (1, 64, 1)])
def test_effective_epochs_reach_min_iters(n, bs, paper):
    from spikefree.patchwise.patch import effective_epochs
    ep, spe = effective_epochs(dict(epochs=paper, bs=bs), n)
    assert ep >= paper and ep * spe >= 1500
    assert ep == paper or (ep - 1) * spe < 1500  # raised only as far as needed


def test_tiny_split_trains_at_least_1500_iters():
    """A tiny split (7 labels, batch 64, 100 epochs = 100 steps) still takes >= 1500 steps (MIN_ITERS)."""
    H, W = 12, 12
    x = np.random.RandomState(0).randn(H, W, 30).astype(np.float32)
    gt = np.zeros((H, W), np.int64)
    tr = np.array([[1, 1], [2, 5], [3, 9], [6, 2], [7, 7], [9, 4], [10, 10]])
    gt[tr[:, 0], tr[:, 1]] = [1, 2, 1, 2, 1, 2, 1]
    meta = dict(snn=False, patch=5, T=1, epochs=100, lr=1e-3, bs=64, opt="adamw", wd=0.0)
    r = train_patch(_Spy(2).to(DEV), meta, x, gt, tr, np.ones((H, W), bool), seed=0)
    assert r["iters"] >= 1500 and r["epochs"] == 1500 and r["paper_epochs"] == 100 and r["n_train"] == 7


def test_foreign_neuron_flag_and_multistep():
    pytest.importorskip("spikingjelly")
    from spikingjelly.activation_based import functional, layer, neuron
    net = nn.Sequential(layer.Linear(4, 6, bias=False), neuron.LIFNode())
    functional.set_step_mode(net, "m")
    x = torch.randn(3, 5, 4)  # [T, B, C]
    with pytest.raises(ValueError):
        with Profiler(net, snn=True) as p:
            net(x)
    functional.reset_net(net)

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, b):
            return self.net(b.unsqueeze(0).repeat(3, 1, 1))

    root = Root()
    with Profiler(root, snn=True, weight_reads_per=5, allow_foreign_neurons=True, multistep=3) as p:
        root(torch.randn(5, 4))
    c = p.counts
    assert c["bits_w"] == 6 * 4 * 3  # [T,B,..] input: weights re-read every timestep (3 steps x 5 / 5)
    assert c["bits_v"] == 2 * 3 * 5 * 6 and c["bits_s"] == 3 * 5 * 6  # foreign LIF charged like our LIF
    assert c["mac"] == 3 * 5 * 6 * 4  # real input


def test_explicit_reports_noop_outside_profiling():
    a = torch.ones(2, 3, 4)
    hooks.matmul(a, a.transpose(-1, -2))
    hooks.residual(a, a)
    hooks.neuron(a, "x")
    hooks.elementwise(10, 2)
    assert hooks.PROF is None


def test_matmul_report_puts_binary_operand_first():
    class M(nn.Module):
        def forward(self, x):
            attn = torch.full((1, 4, 4), 0.5)
            v = (torch.arange(8.).reshape(1, 4, 2) % 2)
            hooks.matmul(attn, v)
            return x

    m = M()
    with Profiler(m, snn=True) as p, hooks.active(p):
        m(torch.zeros(1))
    assert p.counts["mac"] == 0 and p.counts["ac"] == pytest.approx(4 * 2 * 4 * 0.5)


def test_own_patch_gap_is_charged():
    from spikefree.patchwise.own_patch import PatchSpikeFree
    from spikefree.energy import counts_by_kind
    from spikefree.model import SpikeFreeNet
    torch.manual_seed(0)
    for snn, T in ((True, 2), (False, 1)):
        net = SpikeFreeNet(30, 9, 16, 2, 11, snn=snn).to(DEV)
        meta = dict(patch=11, snn=snn, T=T, multistep=False)
        counts, info = profile_patch(PatchSpikeFree(net, T), meta, _scene(), n=4, return_info=True)
        gaps = [d for k, d in info["log"] if k == "gap"]
        assert len(gaps) == 1 and gaps[0]["ac"] == T * 4 * 16 * 11 * 11  # every activation of the window added
        assert gaps[0]["bits_a"] == T * 4 * 16 * 11 * 11 + T * 4 * 16
        kinds = counts_by_kind(info["log"], info["scale"])
        for k in counts:  # the per-kind breakdown sums to the scene counts
            assert abs(sum(v[k] for v in kinds.values()) - counts[k]) <= 1e-6 * max(1.0, abs(counts[k]))


class _OomAbove(nn.Module):
    """Fake model: raises CUDA OOM for batches larger than `limit`; logits depend only on the sample."""

    def __init__(self, limit):
        super().__init__()
        self.limit, self.w = limit, nn.Parameter(torch.ones(1))
        self.sizes = []

    def forward(self, x):
        self.sizes.append(len(x))
        if len(x) > self.limit:
            raise torch.cuda.OutOfMemoryError("fake OOM")
        f = x.flatten(1)
        return torch.stack([f.sum(1), f.abs().sum(1), f[:, 0]], 1) * self.w


def test_predict_patch_oom_adaptive_matches_unconstrained():
    x = _scene(12, 14)
    meta = dict(patch=3, max_batch=0)
    ref = predict_patch(_OomAbove(10 ** 9), meta, x, batch=2048)
    m = _OomAbove(8)
    got = predict_patch(m, meta, x, batch=2048)
    assert (got == ref).all()
    assert m.sizes[:6] == [168, 84, 42, 21, 10, 5] and max(m.sizes[5:]) <= 5  # started big (168 patches), halved 168 -> 84 -> 42 -> 21 -> 10 -> 5
    m1 = _OomAbove(2)  # a 1-patch chunk is run as a pair, so the smallest workable limit is 2
    assert (predict_patch(m1, meta, x, batch=64) == ref).all()
    mm = _OomAbove(0)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        predict_patch(mm, meta, x, batch=64)


class _Stateful(nn.Module):
    """Fake spiking model: accumulates state across the forward, OOMs above `limit` after mutating it, and is reset
    like a spikingjelly MemoryModule. Stale state from the aborted attempt changes the logits (or the shape)."""

    def __init__(self, limit):
        super().__init__()
        self.limit, self.v, self.w = limit, None, nn.Parameter(torch.ones(1))

    def reset(self):
        self.v = None

    def forward(self, x):
        f = x.flatten(1).sum(1)
        self.v = f if self.v is None else self.v + f  # shape mismatch if stale state of another batch size remains
        if len(x) > self.limit:
            raise torch.cuda.OutOfMemoryError("fake OOM")
        out = torch.stack([self.v, -self.v, self.v * 0.5], 1)
        self.reset()
        return out


def test_oom_retry_resets_neuron_state():
    pytest.importorskip("spikingjelly")
    from spikingjelly.activation_based import neuron

    class Net(_Stateful):
        def __init__(self, limit):
            super().__init__(limit)
            self.lif = neuron.LIFNode(step_mode="s")

        def forward(self, x):
            self.lif(x.flatten(1)[:, :1])  # spikingjelly state set before the OOM
            out = super().forward(x)
            self.lif.reset()  # success path resets (a model that resets only after a full forward)
            return out

    x = _scene(12, 14)
    meta = dict(patch=3, max_batch=0)
    ref = predict_patch(Net(10 ** 9), meta, x, batch=2048)
    assert (predict_patch(Net(8), meta, x, batch=2048) == ref).all()


def test_augment_flips_and_rotations():
    from spikefree.patchwise.patch import augment
    xb = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    out = augment(xb, np.random.RandomState(0))
    assert out.shape == xb.shape
    for i in range(2):  # each patch is one of the six options (identity, 2 flips, 3 rotations)
        cands = [xb[i], torch.flip(xb[i], (2,)), torch.flip(xb[i], (1,))] + \
                [torch.rot90(xb[i], k, (1, 2)) for k in (1, 2, 3)]
        assert any(torch.equal(out[i], c) for c in cands)
    assert torch.equal(xb, torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4))  # input untouched
