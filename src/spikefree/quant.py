"""Post-training quantization by fake quantization (integer grids simulated in float).

quantize() returns a deep copy; the input model is untouched. Steps:
  1. every BatchNorm2d is folded into its preceding Conv2d (eval-mode running statistics) and replaced by Identity;
  2. weights: per-output-channel symmetric int8 (scale = max|w| / 127, round, clamp to [-127, 127]).
     The folded bias stays float (in hardware it is an int32 added to the accumulator; the error is negligible);
  3. real-valued activations (stem output, residual stream, ANN ReLU outputs, box-pool output): per-tensor int8,
     scale = calibration max|x| / 127. Spikes stay binary;
     A k-bit QAT ANN (abits > 0) keeps its own QuantK activations, ReLUs and residual add (only its weights and
     box-pool output are re-quantized as above; its stem output goes straight into its first QuantK);
  4. LIF membrane potential: 16-bit fixed point (symmetric, clamp to +-32767, scale = calibration max|v| / 32767),
     re-quantized after every integrate and every reset; decay 0.5 and threshold 1 are unchanged.
Calibration is one eval forward over calib_x with observers, after which the scales are frozen.
"""
import copy

import torch
import torch.nn as nn

from .model import BoxPool, LIF, ReLUAct, Residual

W_MAX, A_MAX, V_MAX = 127, 127, 32767


def _fq(x, scale, qmax):
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


class _Observer:
    """Mixin: tracks max|x| while calibrating, then fake-quantizes with the frozen scale."""

    def _init_obs(self, qmax):
        self.qmax, self.maxabs, self.calibrating = qmax, 0.0, True

    def _obs(self, x):
        if self.calibrating:
            self.maxabs = max(self.maxabs, x.detach().abs().max().item())
            return x
        return _fq(x, max(self.maxabs, 1e-12) / self.qmax, self.qmax)

    def _freeze(self):
        self.calibrating = False


class QAct(nn.Module, _Observer):
    def __init__(self):
        super().__init__()
        self._init_obs(A_MAX)

    def forward(self, x):
        return self._obs(x)


class QResidual(Residual, _Observer):
    def __init__(self):
        super().__init__()
        self._init_obs(A_MAX)

    def forward(self, h, y):
        return self._obs(h + y)


class QReLUAct(ReLUAct, _Observer):
    def __init__(self):
        super().__init__()
        self._init_obs(A_MAX)

    def forward(self, h, T=1):
        return self._obs(torch.relu(h))


class QBoxPool(BoxPool, _Observer):
    def __init__(self, k):
        super().__init__(k)
        self._init_obs(A_MAX)

    def forward(self, x):
        return self._obs(super().forward(x))


class QuantLIF(LIF, _Observer):
    """LIF with the membrane potential held in 16-bit fixed point. Inference only (hard threshold, no surrogate)."""

    def __init__(self, decay=0.5, threshold=1.0):
        super().__init__(decay, threshold)
        self._init_obs(V_MAX)

    def forward(self, h, T):
        hs = h.reshape(T, h.shape[0] // T, *h.shape[1:])
        v = torch.zeros_like(hs[0])
        out = []
        for t in range(T):
            v = self._obs(self.decay * v + hs[t])
            s = (v >= self.threshold).to(v.dtype)
            v = self._obs(v - s * self.threshold)
            out.append(s)
        s = torch.stack(out).reshape(h.shape)
        self.rate = s.detach().mean().item()
        return s


def _fold_quant_conv(conv, bn):
    """Fold optional BN into conv, then fake-quantize the weight per output channel. Returns a new Conv2d."""
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)
    if bn is not None:
        g = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        w = w * g.view(-1, 1, 1, 1)
        b = (b - bn.running_mean) * g + bn.bias.detach()
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().max(1)[0] / W_MAX
    scale = torch.where(scale > 0, scale, torch.ones_like(scale)).view(-1, 1, 1, 1)
    wq = torch.clamp(torch.round(w / scale), -W_MAX, W_MAX) * scale
    new = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, conv.groups, bias=True).to(w.device)
    new.weight.data.copy_(wq)
    new.bias.data.copy_(b)
    return new


@torch.no_grad()
def quantize(model, calib_x, snn, T=2):
    """Return a fake-quantized deep copy of a SpikeFreeNet. calib_x: [B,C,H,W] calibration crops."""
    q = copy.deepcopy(model).eval()
    kbit = getattr(q, "abits", 0) > 0  # k-bit QAT ANN: its QuantK grids already fix the activations
    # k-bit ANN: the stem accumulator feeds its k-bit quantizer directly, as its block convolutions do (an int8
    # requantization of the stem pre-activation, whose outliers reach ~100 against alpha ~4,
    # flipped 2-bit levels and cost 2-3 OA points on some seeds)
    stem = [_fold_quant_conv(q.stem[0], q.stem[1])] + ([] if kbit else [QAct()])
    q.stem = nn.Sequential(*stem)
    for i in range(q.depth):
        q.convs[i] = _fold_quant_conv(q.convs[i], q.bns[i])
        q.bns[i] = nn.Identity()
    q.head = _fold_quant_conv(q.head, None)
    for i, a in enumerate([] if kbit else q.acts):
        if isinstance(a, LIF):
            q.acts[i] = QuantLIF(a.decay, a.quant_threshold())  # PactSpike: its learned alpha / 2
        elif isinstance(a, ReLUAct):
            q.acts[i] = QReLUAct()
    if not kbit:
        q.res = QResidual()
    if q.box is not None:
        q.box = QBoxPool(q.pool)
    q.to(calib_x.device)
    obs = [m for m in q.modules() if isinstance(m, _Observer)]
    q(calib_x, T if snn else 1)
    for m in obs:
        m._freeze()
    return q
