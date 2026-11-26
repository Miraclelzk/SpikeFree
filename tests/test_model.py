import pytest
import torch
import torch.nn as nn

from spikefree.model import BoxPool, LIF, QuantK, SpikeFreeNet, SpikeMerge


def test_output_shape():
    net = SpikeFreeNet(cin=30, ncls=7, D=16).eval()
    y = net(torch.randn(2, 30, 64, 64), T=2)
    assert y.shape == (2, 7, 64, 64)


def test_conv_inputs_are_binary():
    net = SpikeFreeNet(cin=30, ncls=5, D=16, depth=3).eval()
    seen = []
    for name, m in net.named_modules():
        if isinstance(m, nn.Conv2d) and not name.startswith("stem"):
            m.register_forward_hook(lambda mod, inp, out: seen.append(inp[0].detach()))
    net(torch.randn(2, 30, 24, 24) * 3, T=2)
    assert len(seen) >= 4  # 3 block convs + head (pool applied after LIF; head sees averages)
    block_inputs = seen[:3]
    for s in block_inputs:
        assert set(torch.unique(s).tolist()) <= {0.0, 1.0}


def test_box_head_equals_patch_gap():
    torch.manual_seed(0)
    net = SpikeFreeNet(cin=6, ncls=4, D=8, depth=0, pool=11).eval()
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_()
                m.running_var.uniform_(0.5, 1.5)
        x = torch.randn(1, 6, 40, 40)
        full = net(x, T=2)
        for (y, xx) in [(20, 20), (15, 25), (18, 12)]:
            crop = x[:, :, y - 6:y + 7, xx - 6:xx + 7]  # 11x11 plus a 1-pixel halo for the stem conv
            out = net.patch_logits(crop, T=2)
            assert (full[:, :, y, xx] - out).abs().max() < 1e-5


def test_ann_mode_t1():
    net = SpikeFreeNet(cin=30, ncls=5, D=16, snn=False).eval()
    a = net(torch.randn(1, 30, 20, 20), T=4)
    assert a.shape == (1, 5, 20, 20)
    assert net.firing_rates() == []
    assert not any(isinstance(m, LIF) for m in net.modules())
    x = torch.randn(1, 30, 20, 20)
    assert torch.allclose(net(x, T=1), net(x, T=5))


def test_boxpool_module_and_pool0():
    net = SpikeFreeNet(cin=30, ncls=5, D=16, pool=11)
    assert any(isinstance(m, BoxPool) and m.k == 11 for m in net.modules())
    net0 = SpikeFreeNet(cin=30, ncls=5, D=16, pool=0)
    assert not any(isinstance(m, BoxPool) for m in net0.modules())
    assert net0(torch.randn(1, 30, 12, 12), T=2).shape == (1, 5, 12, 12)


def test_firing_rates_and_spike_shortcut():
    net = SpikeFreeNet(cin=30, ncls=5, D=16, depth=4).eval()
    net(torch.randn(1, 30, 16, 16), T=2)
    r = net.firing_rates()
    assert len(r) == 5 and all(0.0 <= v <= 1.0 for v in r)
    net2 = SpikeFreeNet(cin=30, ncls=5, D=16, depth=2, shortcut="spike").eval()
    assert net2(torch.randn(2, 30, 16, 16), T=2).shape == (2, 5, 16, 16)


def test_lif_is_binary_and_soft_reset():
    lif = LIF()
    h = torch.full((2 * 1, 1, 1, 1), 1.5)  # T=2, B=1
    s = lif(h, T=2)
    assert s.flatten().tolist() == [1.0, 1.0]  # v=1.5 -> spike, v=0.5*0.5+1.5=1.75 -> spike
    h = torch.full((2, 1, 1, 1), 0.7)
    s = lif(h, T=2)
    assert s.flatten().tolist() == [0.0, 1.0]  # 0.7 -> none; 0.5*0.7+0.7=1.05 -> spike


def test_spike_merge_truth_tables():
    s = torch.tensor([0., 0., 1., 1.])
    y = torch.tensor([0., 1., 0., 1.])
    assert SpikeMerge("or")(s, y).tolist() == [0., 1., 1., 1.]
    assert SpikeMerge("iand")(s, y).tolist() == [0., 0., 1., 0.]  # SEW Tab. 1: (1 - A) * S, y = A = 0 -> identity


def test_binres_stream_is_binary_and_trains():
    for mode in ("or", "iand"):
        torch.manual_seed(0)
        net = SpikeFreeNet(cin=30, ncls=5, D=16, depth=3, shortcut=mode)
        seen = []
        for m in net.merges:
            m.register_forward_hook(lambda mod, i, o: seen.append(o.detach()))
        out = net(torch.randn(2, 30, 16, 16) * 3, T=1)
        out.sum().backward()
        assert len(seen) == 3 and all(set(torch.unique(t).tolist()) <= {0., 1.} for t in seen)
        assert net.convs[0].weight.grad.abs().sum() > 0  # surrogate gradient reaches the first block
        assert len(net.merge_rates()) == 3 and len(net.firing_rates()) == 4
    assert SpikeFreeNet(cin=30, ncls=5, D=16).merge_rates() == []


def test_binres_rejects_ann():
    with pytest.raises(AssertionError):
        SpikeFreeNet(cin=30, ncls=5, snn=False, shortcut="or")


def test_post_kbit_ann_grid_and_grad():
    for k in (1, 2, 4):
        torch.manual_seed(0)
        net = SpikeFreeNet(cin=30, ncls=5, D=16, depth=2, snn=False, shortcut="post", abits=k)
        assert net.abits == k and len(net.qks) == 3
        seen = []
        for q in net.qks:
            q.register_forward_hook(lambda mod, i, o: seen.append((o.detach(), mod.alpha.detach().clone())))
        net(torch.randn(2, 30, 16, 16), T=1).sum().backward()
        assert len(seen) == 3
        for o, a in seen:
            lv = o / (a / (2 ** k - 1))
            assert torch.allclose(lv, lv.round(), atol=1e-4) and lv.min() >= 0 and lv.max() <= 2 ** k - 1
        assert all(q.alpha.grad is not None for q in net.qks)
        assert net.convs[0].weight.grad.abs().sum() > 0  # straight-through rounding
    assert SpikeFreeNet(cin=30, ncls=5, D=16).abits == 0
    with pytest.raises(AssertionError):
        SpikeFreeNet(cin=30, ncls=5, snn=True, shortcut="post", abits=2)
    with pytest.raises(AssertionError):
        SpikeFreeNet(cin=30, ncls=5, snn=False, shortcut="post", abits=8)
    with pytest.raises(AssertionError):
        SpikeFreeNet(cin=30, ncls=5, snn=False, shortcut="membrane", abits=2)
