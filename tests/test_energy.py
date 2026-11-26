import pytest
import torch
import torch.nn as nn

from spikefree.energy import Profiler, energy
from spikefree.model import BoxPool, LIF, Residual, SpikeFreeNet


def _conv_net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1, bias=False))


def test_conv_mac_count():
    net = _conv_net()
    x = torch.randn(1, 3, 5, 5)
    with Profiler(net, snn=True) as p:
        net(x)
    c = p.counts
    assert c["mac"] == 25 * 4 * 27
    assert c["ac"] == 0
    assert c["bits_a"] == 3 * 25 + 4 * 25  # real input read + real-valued output written (SNN too)
    assert c["bits_w"] == 4 * 27
    with Profiler(net, snn=False) as p:
        net(x)
    assert p.counts["mac"] == 25 * 4 * 27
    assert p.counts["bits_a"] == 3 * 25 + 4 * 25


def test_spike_input_counts_ac():
    net = _conv_net()
    x = torch.zeros(1, 3, 4, 4)  # 4x4 so exactly half of the 48 inputs can be 1
    x.view(-1)[::2] = 1.0  # 24 of 48 ones
    with Profiler(net, snn=True) as p:
        net(x)
    c = p.counts
    assert c["mac"] == 0
    assert c["ac"] == pytest.approx(16 * 4 * 27 * 0.5)
    assert c["bits_s"] == 48  # spikes read at 1 bit
    assert c["bits_a"] == 16 * 4  # spike-input conv still writes its real-valued output
    with Profiler(net, snn=False) as p:  # same binary input in an ANN is a MAC
        net(x)
    assert p.counts["mac"] == 16 * 4 * 27 and p.counts["ac"] == 0


def test_energy_constants():
    c = dict(mac=1e6, ac=0, bits_w=0, bits_a=0, bits_v=0, bits_s=0)
    assert energy(c, "fp32", "none")["total_mJ"] == pytest.approx(4.6e-3)
    assert energy(c, "int8", "none")["total_mJ"] == pytest.approx(0.23e-3)
    c = dict(mac=0, ac=1e6, bits_w=0, bits_a=0, bits_v=0, bits_s=0)
    assert energy(c, "fp32", "none")["total_mJ"] == pytest.approx(0.9e-3)
    assert energy(c, "int8", "none")["total_mJ"] == pytest.approx(0.05e-3)
    assert energy(c, "int8", "none", scale=3.0)["total_mJ"] == pytest.approx(0.15e-3)


def test_sram_bits():
    c = dict(mac=0, ac=0, bits_w=0, bits_a=0, bits_v=0, bits_s=1e6)
    e = energy(c, "int8", "sram")
    assert e["memory_mJ"] == pytest.approx(1e6 * 10 / 64 * 1e-9)
    assert e["compute_mJ"] == 0 and e["total_mJ"] == pytest.approx(e["memory_mJ"])
    assert energy(c, "fp32", "sram")["memory_mJ"] == pytest.approx(1e6 * 10 / 64 * 1e-9)  # spikes 1 bit
    assert energy(c, "int8", "dram")["memory_mJ"] == pytest.approx(1e6 * 1300 / 64 * 1e-9)
    assert energy(c, "int8", "none")["memory_mJ"] == 0
    # widths: int8 w/a/v = 8/8/16, fp32 = 32/32/32
    for key, w8, w32 in (("bits_w", 8, 32), ("bits_a", 8, 32), ("bits_v", 16, 32)):
        c = dict(mac=0, ac=0, bits_w=0, bits_a=0, bits_v=0, bits_s=0)
        c[key] = 1e6
        assert energy(c, "int8", "sram")["memory_mJ"] == pytest.approx(1e6 * w8 * 10 / 64 * 1e-9)
        assert energy(c, "fp32", "sram")["memory_mJ"] == pytest.approx(1e6 * w32 * 10 / 64 * 1e-9)


class _AllOps(nn.Module):
    """Conv (real) -> LIF -> BoxPool -> matmul via profiler -> Linear."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 3, 3, padding=1, bias=False)
        self.lif = LIF()
        self.box = BoxPool(3)
        self.fc = nn.Linear(3, 5, bias=False)
        self.prof = None

    def forward(self, x):
        h = self.conv(x)  # [1,3,4,4]
        s = self.lif(h, 1)
        s = self.box(s)
        a = (s.flatten(2).transpose(1, 2) > 0.3).float()  # [1,16,3] binary
        b = torch.full((1, 3, 3), 0.3)  # a @ b is real-valued unless a is all zero
        self.a = a
        if self.prof is not None:
            self.prof.matmul(a, b)
        return self.fc(a @ b)


def test_profiler_counts_every_op_kind():
    torch.manual_seed(0)
    net = _AllOps()
    x = torch.randn(1, 2, 4, 4) * 3
    with Profiler(net, snn=True) as p:
        net.prof = p
        net(x)
    c = dict(p.counts)
    n = 16 * 3
    rate = net.a.mean().item()
    assert 0 < rate < 1
    # conv (MAC, real input) + Linear (MAC, real input from matmul)
    assert c["mac"] == 16 * 3 * 18 + 16 * 5 * 3
    assert c["ac"] == pytest.approx(n * 2 * 3 + 16 * 3 * 3 * rate)  # box adds + spike matmul
    assert c["bits_v"] == 2 * n
    assert c["bits_w"] == 3 * 18 + 5 * 3
    # each op kind appears in the per-op log
    kinds = {k for k, _ in p.log}
    assert {"conv", "linear", "lif", "box", "matmul"} <= kinds
    p.boxpool(100, 11)
    assert p.counts["ac"] == pytest.approx(c["ac"] + 100 * 2 * 11)

    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.PReLU(4)  # norms are registered, a parametric activation is not

        def forward(self, x):
            return self.ln(x)

    with pytest.raises(ValueError):
        with Profiler(Odd(), snn=False):
            pass

    class Raw(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))
            self.conv = nn.Conv2d(1, 1, 1)

    with pytest.raises(ValueError):
        with Profiler(Raw(), snn=False):
            pass


def test_weight_reads_per_timestep_and_amortized():
    torch.manual_seed(0)
    net = SpikeFreeNet(cin=4, ncls=3, D=8, depth=2, pool=3, snn=True).eval()
    x = torch.randn(1, 4, 8, 8)
    wblock = 2 * 8 * 8 * 9 + 8 * 3  # block convs + head
    wstem = 4 * 8 * 9
    with Profiler(net, snn=True) as p, torch.no_grad():
        net(x, T=2)
    assert p.counts["bits_w"] == wstem + 2 * wblock
    with Profiler(net, snn=True, weight_reads_per=4) as p, torch.no_grad():
        net(x, T=2)
    assert p.counts["bits_w"] == pytest.approx((wstem + 2 * wblock) / 4)
    ann = SpikeFreeNet(cin=4, ncls=3, D=8, depth=2, pool=3, snn=False).eval()
    with Profiler(ann, snn=False) as p, torch.no_grad():
        ann(x, T=2)
    assert p.counts["bits_w"] == wstem + wblock
    assert p.counts["ac"] == 64 * 8 * 2 * 3 + 2 * 64 * 8  # box adds + residual adds
    assert p.counts["bits_v"] == 0 and p.counts["bits_s"] == 0


def _reference_counts(net, H, W, cin, D, ncls, T, depth, k):
    """Independent hand count of one SNN forward: compute, weights, membrane and spike traffic (no real-valued
    activation traffic, added by _extra_terms)."""
    rates = net.firing_rates()  # depth + 1 LIFs, each averaged over T steps
    npix = H * W
    mac = npix * cin * D * 9  # stem
    bits_w = cin * D * 9
    ac = bits_s = bits_v = 0.0
    for _ in range(T):
        for i in range(depth):
            dense = npix * D * D * 9
            ac += dense * rates[i]  # block conv (rate over both steps; summed over T it is exact)
            bits_s += npix * D  # read input spikes
            bits_v += 2 * npix * D  # LIF membrane read + write
            bits_s += npix * D
        bits_v += 2 * npix * D  # top LIF
        bits_s += npix * D
        ac += npix * D * 2 * k  # box
        mac += npix * D * ncls  # head on pooled features
        bits_w += depth * D * D * 9 + D * ncls  # weights re-read every step
    return dict(mac=mac, ac=ac, bits_w=bits_w, bits_a=0.0, bits_v=bits_v, bits_s=bits_s)


def _extra_terms(H, W, cin, D, ncls, T, depth):
    """Real-valued activation traffic and residual adds the profiler charges on top of _reference_counts, per
    forward."""
    npix = H * W
    bits_a = npix * cin + npix * D  # stem input read + stem output (h0) written
    bits_a += T * npix * D  # box output written
    bits_a += T * npix * D + T * npix * ncls  # head input read + head logits written
    bits_a += depth * T * npix * D  # block convs write their real-valued output y
    bits_a += depth * T * 3 * npix * D  # residual: read h and y, write h
    bits_a += (depth + 1) * T * npix * D  # each LIF reads its real-valued input current
    ac = depth * T * npix * D  # residual additions
    bits_s = T * npix * D  # box reads the top-layer spikes
    return dict(mac=0.0, ac=ac, bits_w=0.0, bits_a=bits_a, bits_v=0.0, bits_s=bits_s)


def test_matches_hand_count():
    torch.manual_seed(0)
    H = W = 64
    cin, D, ncls, T, depth, k = 30, 64, 9, 2, 4, 11
    net = SpikeFreeNet(cin=cin, ncls=ncls, D=D, depth=depth, pool=k, snn=True).eval()
    x = torch.randn(1, cin, H, W, generator=torch.Generator().manual_seed(1))
    with Profiler(net, snn=True) as p, torch.no_grad():
        net(x, T=T)
    proto = _reference_counts(net, H, W, cin, D, ncls, T, depth, k)
    extra = _extra_terms(H, W, cin, D, ncls, T, depth)
    ref = {key: proto[key] + extra[key] for key in proto}  # like-for-like reference
    c = p.counts
    assert min(net.firing_rates()) > 0.01  # the comparison is meaningful only with spiking layers
    assert c["mac"] == pytest.approx(ref["mac"])
    assert c["ac"] == pytest.approx(ref["ac"], rel=1e-6)
    assert c["bits_v"] == pytest.approx(ref["bits_v"])
    assert c["bits_w"] == pytest.approx(ref["bits_w"])
    assert c["bits_a"] == pytest.approx(ref["bits_a"])
    assert c["bits_s"] == pytest.approx(ref["bits_s"])
    e, e_ref = energy(c, "int8", "sram"), energy(ref, "int8", "sram")
    assert abs(e["total_mJ"] - e_ref["total_mJ"]) / e_ref["total_mJ"] < 0.05


@pytest.mark.parametrize("snn", [True, False])
def test_residual_traffic_counted(snn):
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8, 8) * 3
    T, D, npix = 2, 8, 64
    c = []
    for depth in (0, 1):
        net = SpikeFreeNet(cin=4, ncls=3, D=D, depth=depth, pool=3, snn=snn).eval()
        with Profiler(net, snn=snn) as p, torch.no_grad():
            net(x, T=T)
        c.append(p.counts)
        assert sum(k == "residual" for k, _ in p.log) == depth
    n = (T if snn else 1) * npix * D  # elements of one T-folded residual tensor
    # residual (3n) + conv output write (n) + either the extra LIF's input-current read (SNN; the conv reads
    # spikes at bits_s) or the conv's real-valued input read (ANN; ReLU is free)
    assert c[1]["bits_a"] - c[0]["bits_a"] == 5 * n
    if not snn:  # ANN: the only new AC are the residual additions (the block conv is MAC)
        assert c[1]["ac"] - c[0]["ac"] == n


def test_lif_reads_input_current():
    class One(nn.Module):
        def __init__(self):
            super().__init__()
            self.lif = LIF()

        def forward(self, h):
            return self.lif(h, 2)

    net = One()
    h = torch.randn(4, 3, 5, 5) * 2  # T=2 folded with B=2
    with Profiler(net, snn=True) as p:
        net(h)
    assert p.counts["bits_a"] == h.numel()
    assert p.counts["bits_v"] == 2 * h.numel() and p.counts["bits_s"] == h.numel()


def test_weight_reads_per_sample():
    torch.manual_seed(0)
    net = SpikeFreeNet(cin=4, ncls=3, D=8, depth=2, pool=3, snn=True).eval()
    one_read = 4 * 8 * 9 + 2 * (2 * 8 * 8 * 9 + 8 * 3)  # stem once + block convs and head every step (T=2)
    with Profiler(net, snn=True, weight_reads_per=2) as p, torch.no_grad():
        net(torch.randn(4, 4, 8, 8), T=2)
    assert p.counts["bits_w"] == pytest.approx(2 * one_read)  # batch 4, read once per 2 samples
    ann = SpikeFreeNet(cin=4, ncls=3, D=8, depth=2, pool=3, snn=False).eval()
    with Profiler(ann, snn=False, weight_reads_per=2) as p, torch.no_grad():
        ann(torch.randn(4, 4, 8, 8))
    assert p.counts["bits_w"] == pytest.approx(2 * (4 * 8 * 9 + 2 * 8 * 8 * 9 + 8 * 3))


class _LifRes(nn.Module):
    def __init__(self):
        super().__init__()
        self.lif = LIF()
        self.res = Residual()

    def forward(self, h):
        return self.res(h, self.lif(h, 2))


def test_foreign_neuron_rejected_and_explicit_calls():
    class FakeNode(nn.Module):
        def __init__(self):
            super().__init__()
            self.v_threshold = 1.0

        def forward(self, x):
            return (x >= self.v_threshold).float()

    with pytest.raises(ValueError):
        with Profiler(nn.Sequential(nn.Conv2d(1, 1, 1), FakeNode()), snn=True):
            pass
    try:
        from spikingjelly.activation_based import neuron as sj
    except ImportError:
        sj = None
    if sj is not None:
        with pytest.raises(ValueError):
            with Profiler(nn.Sequential(sj.LIFNode()), snn=True):
                pass

    p = Profiler(nn.Identity(), snn=True)
    p.neuron(100)
    assert p.counts["bits_a"] == 100 and p.counts["bits_v"] == 200 and p.counts["bits_s"] == 100
    p.residual(torch.randn(2, 3, 4, 4), torch.randn(2, 3, 4, 4))
    assert p.counts["ac"] == 96 and p.counts["bits_a"] == 100 + 3 * 96

    # the explicit calls give exactly what the LIF and Residual hooks give
    net, h = _LifRes(), torch.randn(4, 3, 4, 4) * 2
    with Profiler(net, snn=True) as q:
        net(h)
    r = Profiler(nn.Identity(), snn=True)
    r.neuron(h.numel())
    r.residual(h, h)
    assert q.counts == r.counts


def test_layernorm_and_elementwise_counted():
    ln = nn.LayerNorm(4)
    x = torch.randn(3, 5, 4)
    with Profiler(ln, snn=False, weight_reads_per=3) as p:
        ln(x)
    n = 60
    assert p.counts["mac"] == 2 * n and p.counts["ac"] == 2 * n
    assert p.counts["bits_a"] == 2 * n and p.counts["bits_w"] == 8  # gamma + beta, read once per 3 samples
    p.layernorm(10)
    p.elementwise(7, ops=3, n_read=14)
    assert p.counts["mac"] == 2 * n + 20 + 21 and p.counts["bits_a"] == 2 * n + 20 + 21


@pytest.mark.parametrize("kind", ["group", "instance", "instance_affine"])
def test_unfoldable_norms_charged(kind):
    """GroupNorm / InstanceNorm are hooked by type and charged like LayerNorm (input read + output
    written at activation width, 2 MAC + 2 AC per element, affine weights read like conv weights)."""
    m = {"group": nn.GroupNorm(2, 4), "instance": nn.InstanceNorm2d(4),
         "instance_affine": nn.InstanceNorm2d(4, affine=True)}[kind]
    x = torch.randn(3, 4, 5, 5)
    with Profiler(m, snn=False, weight_reads_per=3) as p:
        m(x)
    n = x.numel()
    assert p.counts["mac"] == 2 * n and p.counts["ac"] == 2 * n and p.counts["bits_a"] == 2 * n
    assert p.counts["bits_w"] == (0 if kind == "instance" else 8)  # gamma + beta, read once per 3 samples
    assert [k for k, _ in p.log] == ["norm"]
    q = Profiler(nn.Identity(), snn=False)
    q.gap(100, 4)
    assert q.counts["ac"] == 100 and q.counts["bits_a"] == 104 and q.counts["mac"] == 0


# ---- fused dataflow: small net, x [1,2,5,5] -> n = 25 px, s / h 100 elements per step, logits 75
from spikefree.patchwise import hooks as _hooks  # noqa: E402


def _small(shortcut="membrane", snn=True, **kw):
    torch.manual_seed(0)
    return SpikeFreeNet(cin=2, ncls=3, D=4, depth=2, pool=3, snn=snn, shortcut=shortcut, **kw).eval()


def _profile(net, snn, T):
    torch.manual_seed(1)
    x = torch.randn(1, 2, 5, 5) * 3
    with Profiler(net, snn) as p, _hooks.active(p), torch.no_grad():
        net(x, T)
    return p


@pytest.mark.parametrize("shortcut,snn,T,bits_a,bits_s", [
    ("or", True, 1, 50 + 75, 100 + 2 * 300 + 100),
    ("iand", True, 1, 50 + 75, 100 + 2 * 300 + 100),
    ("membrane", True, 1, 50 + 100 + 200 + 100 + 75, 100 + 200 + 200 + 100),
    ("membrane", True, 2, 50 + 100 + 400 + 200 + 150, 200 + 400 + 400 + 200),
    ("membrane", False, 1, 50 + 100 + 200 + 200 + 100 + 75, 0),
])
def test_fused_counts_by_hand(shortcut, snn, T, bits_a, bits_s):
    p = _profile(_small(shortcut, snn), snn, T)
    assert p.fused["bits_a"] == bits_a and p.fused["bits_s"] == bits_s
    for k in ("mac", "ac", "bits_w", "bits_v"):
        assert p.fused[k] == pytest.approx(p.counts[k])


def test_fused_counts_post_ann():
    p = _profile(_small("post", False, abits=2), False, 1)
    assert p.fused["bits_a"] == 50 + 100 + 2 * 300 + 100 + 75 and p.fused["bits_s"] == 0


def test_merge_layer_rule():
    p = _profile(_small("or"), True, 1)
    merges = [d for k, d in p.log if k == "merge"]
    assert len(merges) == 2
    for d in merges:
        assert d["ac"] == 100 and d["bits_s"] == 300 and d.get("bits_a", 0) == 0


def test_layer_counts_unchanged_by_annotations():
    # layer counts of the same net and input as _profile, computed without the fused-dataflow annotations
    torch.manual_seed(0)
    for snn, T, ref in ((True, 2, dict(mac=2400, bits_w=672, bits_a=2900, bits_v=1200, bits_s=1200)),
                        (False, 1, dict(mac=9300, ac=800, bits_w=372, bits_a=1525, bits_v=0, bits_s=0))):
        net = _small("membrane", snn)
        x = torch.randn(1, 2, 5, 5) * 3
        with Profiler(net, snn) as p, _hooks.active(p), torch.no_grad():
            net(x, T)
        for k, v in ref.items():
            assert p.counts[k] == v, (snn, k)


def test_energy_abits():
    c = dict(mac=0, ac=0, bits_w=0, bits_a=1e6, bits_v=0, bits_s=0)
    assert energy(c, "int8", "sram", abits=2)["memory_mJ"] == pytest.approx(1e6 * 2 * 10 / 64 * 1e-9)
    assert energy(c, "int8", "sram")["memory_mJ"] == pytest.approx(1e6 * 8 * 10 / 64 * 1e-9)


# ---- 1-bit ANN (activations {0, alpha}): block convs are accumulate-only like a spiking conv
def test_one_bit_ann_convs_charged_as_ac():
    net = _small("post", snn=False, abits=1)
    torch.manual_seed(1)
    x = torch.randn(1, 2, 5, 5) * 3
    seen = []
    hs = [c.register_forward_pre_hook(lambda m, i: seen.append(i[0].detach().clone())) for c in net.convs]
    with Profiler(net, False, scaled_binary=True) as p, torch.no_grad():
        net(x, 1)
    for h in hs:
        h.remove()
    stem_mac, head_mac = 25 * 4 * 2 * 9, 25 * 3 * 4
    assert p.counts["mac"] == pytest.approx(stem_mac + head_mac)  # stem (real input) and head (box output) only
    want_ac = sum(25 * 4 * 4 * 9 * float((s != 0).float().mean()) for s in seen)
    conv_ac = sum(d.get("ac", 0) for k, d in p.log if k == "conv")
    assert conv_ac == pytest.approx(want_ac) and want_ac > 0
    with Profiler(net, False) as q, torch.no_grad():  # default: unchanged ANN rule
        net(x, 1)
    assert q.counts["mac"] == pytest.approx(stem_mac + head_mac + 2 * 25 * 4 * 4 * 9)
    two = _small("post", snn=False, abits=2)
    with Profiler(two, False, scaled_binary=True) as r, torch.no_grad():
        two(x, 1)
    assert r.counts["mac"] > stem_mac + head_mac  # 2-bit inputs have three levels: still MAC
