import copy

import torch
import torch.nn as nn

from spikefree.model import LIF, QuantK, SpikeFreeNet
from spikefree.quant import QReLUAct, QResidual, QuantLIF, quantize


def _net(snn, shortcut="membrane", **kw):
    torch.manual_seed(0)
    m = SpikeFreeNet(cin=8, ncls=5, D=16, depth=2, pool=3, snn=snn, shortcut=shortcut, **kw)
    for bn in list(m.bns) + [m.stem[1]]:  # non-trivial running stats
        bn.running_mean.normal_(0, 0.3)
        bn.running_var.uniform_(0.5, 1.5)
        bn.weight.data.uniform_(0.5, 1.5)
        bn.bias.data.normal_(0, 0.2)
    return m.eval()


def test_weights_on_int8_grid():
    q = quantize(_net(True), torch.randn(4, 8, 12, 12), snn=True, T=2)
    convs = [m for m in q.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 4  # stem, 2 block convs, head
    for c in convs:
        w = c.weight.detach().reshape(c.weight.shape[0], -1)
        scale = w.abs().max(1)[0] / 127
        k = w / scale[:, None]
        assert torch.allclose(k, k.round(), atol=1e-3)
        assert k.abs().max() <= 127 + 1e-3
    assert not any(isinstance(m, nn.BatchNorm2d) for m in q.modules())


def test_quantized_close_to_fp32():
    x = torch.randn(4, 8, 16, 16)
    cal = torch.randn(4, 8, 16, 16)
    ann = _net(False)
    qa = quantize(ann, cal, snn=False)
    with torch.no_grad():
        a, b = ann(x), qa(x)
    assert (a - b).norm() / a.norm() < 0.02
    snn = _net(True)
    snn.head.bias.data = 0.5 * torch.arange(5.0)  # class-prior-like margins; random-init margins sit below spike-flip noise
    qs = quantize(snn, cal, snn=True, T=2)
    with torch.no_grad():
        agree = (snn(x, 2).argmax(1) == qs(x, 2).argmax(1)).float().mean().item()
    assert agree > 0.97
    assert all(isinstance(m, LIF) for m in qs.acts) and all(isinstance(m, QuantLIF) for m in qs.acts)


def test_original_untouched():
    m = _net(True)
    ref = copy.deepcopy(m.state_dict())
    x = torch.randn(2, 8, 10, 10)
    with torch.no_grad():
        before = m(x, 2)
    quantize(m, torch.randn(4, 8, 10, 10), snn=True)
    assert all(torch.equal(ref[k], v) for k, v in m.state_dict().items())
    assert isinstance(m.bns[0], nn.BatchNorm2d) and type(m.acts[0]) is LIF
    with torch.no_grad():
        assert torch.equal(before, m(x, 2))


def test_membrane_on_16bit_grid():
    q = quantize(_net(True), torch.randn(4, 8, 12, 12), snn=True)
    lif = q.acts[0]
    sc = lif.maxabs / 32767
    h = torch.randn(2 * 1, 16, 5, 5) * 0.7
    v = lif._obs(h)
    k = v / sc
    assert torch.allclose(k, k.round(), atol=1e-2) and k.abs().max() <= 32767 + 1e-2


def test_quantize_keeps_kbit_grid():
    net = _net(False, shortcut="post", abits=2)
    q = quantize(net, torch.randn(4, 8, 12, 12), snn=False)
    assert sum(isinstance(m, QuantK) for m in q.modules()) == 3
    assert not any(isinstance(m, (QReLUAct, QResidual)) for m in q.modules())
    assert not any(isinstance(m, nn.BatchNorm2d) for m in q.modules())
    x = torch.randn(2, 8, 12, 12)
    with torch.no_grad():
        a, b = net(x, 1), q(x, 1)
    assert (a - b).abs().max() < 0.5 * a.abs().max()  # int8 weights only; activations stay on the 2-bit grid
