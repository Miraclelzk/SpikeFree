"""SpikeFreeNet: whole-image spiking backbone with residual blocks and a box-average head.

Residual shortcuts: "iand" / "or" (binary residual blocks: block output spikes merged with the shortcut spikes by a
logic op, so the residual stream stays 1 bit; iand is the main method), "membrane" (real-valued residual stream),
"spike" (spike sum), "post" (k-bit ANN). snn=False gives the ANN with the same backbone (ReLU).
LIF neurons: decay 0.5, threshold 1, soft reset, ATan surrogate (alpha=2); the stem is computed once and expanded
over T. Layers are evaluated layer by layer over all T steps (time folded into the batch dimension), which is
equivalent to step-by-step evaluation.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .patchwise import hooks


class ATan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        a = 2.0
        return g * (a / 2) / (1 + (math.pi / 2 * a * x) ** 2)


class LIF(nn.Module):
    """Leaky integrate-and-fire, decay 0.5, threshold 1, soft reset. Input [T*B,C,H,W] (time-major)."""

    def __init__(self, decay=0.5, threshold=1.0):
        super().__init__()
        self.decay, self.threshold = decay, threshold
        self.rate = 0.0  # mean spike rate of the most recent forward

    def forward(self, h, T):
        hs = h.reshape(T, h.shape[0] // T, *h.shape[1:])
        v = torch.zeros_like(hs[0])
        out = []
        for t in range(T):
            v = self.decay * v + hs[t]
            s = ATan.apply(v - self.threshold)
            v = v - s * self.threshold
            out.append(s)
        s = torch.stack(out).reshape(h.shape)
        self.rate = s.detach().mean().item()
        return s

    def quant_threshold(self):
        """Firing threshold of the post-training-quantized neuron."""
        return self.threshold


class BoxPool(nn.Module):
    """Parameter-free k x k box average, stride 1, padding excluded from the mean."""

    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        return F.avg_pool2d(x, self.k, stride=1, padding=self.k // 2, count_include_pad=False)


class Residual(nn.Module):
    """Parameter-free residual add h + y, a module so the energy profiler can charge its memory traffic."""

    def forward(self, h, y):
        return h + y


class SpikeMerge(nn.Module):
    """Binary-preserving logical merge of the shortcut spikes s and the block output spikes y (both {0,1}).

    or:   s OR y = s + y - s * y
    iand: (NOT y) AND s = (1 - y) * s, SEW-ResNet IAND (Fang et al., NeurIPS 2021, Sec. 3.3, Tab. 1:
          g(A, S) = (1 - A) * S with A = SN(F(S)) the block output and S the shortcut; A = 0 gives identity).
    Written in polynomial form, so autograd differentiates the logic op; the surrogate sits in the LIF.
    """

    def __init__(self, mode):
        super().__init__()
        assert mode in ("or", "iand")
        self.mode = mode
        self.rate = 0.0  # mean of the most recent merged output

    def forward(self, s, y):
        o = s + y - s * y if self.mode == "or" else (1 - y) * s
        self.rate = o.detach().mean().item()
        return o


class QuantK(nn.Module):
    """PACT k-bit unsigned activation quantizer (Choi et al. 2018): clip to [0, alpha] with a learnable alpha,
    uniform grid of 2^k - 1 steps, straight-through rounding. Inputs are non-negative (post-ReLU sums)."""

    def __init__(self, k, alpha0=4.0, approx_sign=False):
        super().__init__()
        assert not approx_sign or int(k) == 1, "ApproxSign is defined for the binary quantizer only"
        self.k, self.approx_sign = int(k), bool(approx_sign)
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))

    def forward(self, x):
        if self.approx_sign:  # ann_a1r: Bi-Real / ReActNet ApproxSign gradient, same forward
            half = self.alpha.detach() / 2
            u = torch.clamp((x - half) / half, -1.0, 1.0)
            soft = (torch.where(u < 0, 2 * u + u * u, 2 * u - u * u) + 1) / 2  # ApproxSign mapped to [0, 1]
            b = soft + ((x > half).to(x.dtype) - soft).detach()
            return self.alpha * b  # d/d alpha = b
        xc = torch.where(x > self.alpha, self.alpha, F.relu(x))  # d/d alpha = 1 where x > alpha (PACT)
        step = self.alpha.detach() / (2 ** self.k - 1)
        return xc + (torch.round(xc / step) * step - xc).detach()


class PactSpike(LIF):
    """The binary unit of the 1-bit PACT ANN as a spiking neuron at T=1 (neuron="pact1"). s = Q_1(x) / alpha in
    {0, 1}: a learnable threshold alpha / 2 (PACT clip) and the straight-through gradient of PACT in place of the fixed
    threshold and ATan surrogate of the LIF. Charged and quantized like a LIF (stateless at T=1).

    alpha0 = 2 starts at the LIF threshold 1. The divisor keeps its gradient: ds/d alpha = ([x > alpha] alpha - q) / alpha^2
    is -1 / alpha on spikes with x <= alpha and 0 elsewhere, the sign of raising the threshold (fewer spikes). Dividing
    by a detached alpha instead would leave the PACT term +1 / alpha on saturated inputs, a gradient of the wrong
    sign."""

    def __init__(self, alpha0=2.0):
        super().__init__()
        self.q = QuantK(1, alpha0)

    def forward(self, h, T):
        assert int(T) == 1, "PactSpike is defined for T=1"
        s = self.q(h) / self.q.alpha
        self.rate = s.detach().mean().item()
        return s

    def quant_threshold(self):
        return float(self.q.alpha.detach()) / 2


class ReLUAct(nn.Module):
    """ANN activation with the same call signature as LIF (T is ignored)."""

    def forward(self, h, T=1):
        return F.relu(h)


class SpikeFreeNet(nn.Module):
    def __init__(self, cin=30, ncls=9, D=64, depth=4, pool=11, snn=True, shortcut="membrane", abits=0,
                 approx_sign=False, neuron="lif"):
        super().__init__()
        assert shortcut in ("membrane", "spike", "or", "iand", "post")
        assert snn or shortcut not in ("or", "iand"), "logical spike merges need an SNN"
        assert (shortcut == "post") == (abits > 0), "abits > 0 exactly for the post-activation k-bit ANN"
        assert shortcut != "post" or (not snn and abits in (1, 2, 4)), "post: ANN with abits 1, 2 or 4"
        assert neuron in ("lif", "pact1"), "neuron must be lif or pact1"
        assert neuron == "lif" or (snn and shortcut in ("or", "iand")), "pact1: SNN with a logic merge"
        self.snn, self.depth, self.pool, self.shortcut, self.abits = snn, depth, pool, shortcut, int(abits)
        self.stem = nn.Sequential(nn.Conv2d(cin, D, 3, padding=1, bias=False), nn.BatchNorm2d(D))
        self.convs = nn.ModuleList([nn.Conv2d(D, D, 3, padding=1, bias=False) for _ in range(depth)])
        self.bns = nn.ModuleList([nn.BatchNorm2d(D) for _ in range(depth)])
        unit = PactSpike if neuron == "pact1" else LIF
        self.acts = nn.ModuleList([unit() if snn else ReLUAct() for _ in range(depth + 1)])
        self.res = Residual()
        if shortcut in ("or", "iand"):
            self.merges = nn.ModuleList([SpikeMerge(shortcut) for _ in range(depth)])
        if shortcut == "post":
            self.qks = nn.ModuleList([QuantK(abits, approx_sign=approx_sign) for _ in range(depth + 1)])
        self.box = BoxPool(pool) if pool > 1 else None
        self.head = nn.Conv2d(D, ncls, 1)

    def _features(self, x, T):
        """Top-layer activations [T*B,D,H,W] (time-major). hooks.fused_io marks every tensor that crosses a block
        boundary in the fused dataflow (no-op outside profiling)."""
        io = hooks.fused_io
        T = T if self.snn else 1
        io(x)
        h0 = self.stem(x)
        h = h0.unsqueeze(0).expand(T, *h0.shape).reshape(T * h0.shape[0], *h0.shape[1:])
        if self.shortcut == "membrane":
            io(h0)  # the residual stream starts at h0, stored once (the stem runs once)
            for i in range(self.depth):
                s = self.acts[i](h, T)
                if self.snn:
                    io(s)  # s_i written in the previous epilogue (s_0: the stem's)
                    io(s)  # ... and read by this block's conv
                io(h)  # shortcut read (ANN: also the conv input, ReLU applied on read)
                h = self.res(h, self.bns[i](self.convs[i](s)))
                if not (self.snn and i == self.depth - 1):
                    io(h)  # the SNN's last h feeds only the fused top LIF
            top = self.acts[self.depth](h, T)
            if self.snn:
                io(top)  # s_depth written in the last block's epilogue
            return top, T
        if self.shortcut == "post":  # k-bit ANN: s <- Q_k(s + ReLU(BN(Conv(s)))), s0 = Q_k(ReLU(stem(x)))
            s = self.qks[0](self.acts[0](h, T))
            io(s)
            for i in range(self.depth):
                io(s)  # conv input
                io(s)  # shortcut
                s = self.qks[i + 1](self.res(s, self.acts[i + 1](self.bns[i](self.convs[i](s)), T)))
                io(s)
            return s, T
        s = self.acts[0](h, T)
        io(s)  # h0 feeds only the fused stem LIF
        if self.shortcut in ("or", "iand"):  # binary-preserving: s <- merge(s, LIF(BN(Conv(s))))
            for i in range(self.depth):
                io(s)  # conv input
                io(s)  # shortcut
                s = self.merges[i](s, self.acts[i + 1](self.bns[i](self.convs[i](s)), T))
                io(s)
            return s, T
        for i in range(self.depth):  # spike shortcut: s <- s + LIF(BN(Conv(s)))
            io(s)
            io(s)
            s = self.res(s, self.acts[i + 1](self.bns[i](self.convs[i](s)), T))
            io(s)
        return s, T

    def forward(self, x, T=2):
        B = x.shape[0]
        s, T = self._features(x, T)
        hooks.fused_io(s)  # box + 1x1 head fused: read the top activations, write the logits
        if self.box is not None:
            s = self.box(s)
        o = self.head(s)
        hooks.fused_io(o)
        return o.reshape(T, B, *o.shape[1:]).mean(0)

    def patch_logits(self, x, T=2):
        """Per-patch version with the same weights: top-layer activations, GAP over the central pool x pool
        window (the whole patch when P == pool; any extra border is a halo for the convs), 1x1 head, mean over T."""
        B = x.shape[0]
        s, T = self._features(x, T)
        k = self.pool
        if k > 1:
            H, W = s.shape[-2:]
            y0, x0 = (H - k) // 2, (W - k) // 2
            s = s[..., y0:y0 + k, x0:x0 + k]
        g = s.mean((2, 3), keepdim=True)
        hooks.gap(s, g.numel())  # charged like any patch-wise GAP (no-op outside patch profiling)
        o = self.head(g).flatten(1)
        return o.reshape(T, B, -1).mean(0)

    def firing_rates(self):
        return [m.rate for m in self.modules() if isinstance(m, LIF)]

    def merge_rates(self):
        """Spike rates of the merged residual stream after each block (or / iand only, else [])."""
        return [m.rate for m in self.modules() if isinstance(m, SpikeMerge)]
