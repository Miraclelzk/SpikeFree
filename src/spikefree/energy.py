"""Memory-aware energy profiler: operation counts and memory traffic for one or more forwards.

Usage
    with Profiler(model, snn=True) as prof, torch.no_grad():
        model(x, T=2)
    e = energy(prof.counts, "int8", "sram")

Counting rules (element counts; bit widths are applied in `energy`)
- Conv (1d/2d/3d, not transposed) and Linear, hooked by module type:
    dense = output numel * weight[0].numel()  (= Cin/groups * prod(kernel); padded positions included,
    the standard dense count). Bias adds are ignored.
    If snn and the input is binary ({0,1}): ac += dense * input firing rate and the input is read at 1 bit
    (bits_s). Otherwise: mac += dense and the input is read at activation width (bits_a). In both cases the
    real-valued output is written at activation width (bits_a), in SNN and ANN alike (the Residual that
    consumes it reads it back). In an SNN the MAC path covers the stem (real input; its output h0 is written
    once) and the 1x1 head on the box-averaged features.
- Weights: bits_w += weight numel * steps * root_batch / weight_reads_per per call, i.e. weights are read
    once per `weight_reads_per` samples of the root forward (root_batch = batch size of the root forward's
    input: images or patches; patch-wise models use 2048). In an SNN, steps = number of timesteps folded into the
    call's batch dimension (input batch // root batch), so weights are re-read every timestep (conservative);
    the stem, computed once and broadcast over T, reads its weights once per read. In an ANN steps = 1.
    With weight_reads_per = 1 and batch 1 (whole-image inference) this is one read per forward (per step).
- LIF, hooked by module type: per neuron per timestep the real-valued input current is read at activation
    width (bits_a += input numel; the ANN pays the same read in its next conv), the membrane is read and
    written (bits_v += 2 * output numel) and a 1-bit spike is written (bits_s += output numel).
- BoxPool (k x k box average, separable), hooked by module type: ac += output numel * 2 * k (adds; in an ANN
    these are plain additions, priced as accumulates). Input read at 1 bit if snn and binary, else at
    activation width; output written at activation width (SNN and ANN).
- Residual (h + y), hooked by module type: h and y are read and the output written at activation width
    (bits_a += 3 * output numel), and output numel additions are charged as AC (SNN and ANN). The tensors are
    T-folded, so the SNN is charged per timestep.
- `Profiler.boxpool(n_out, k)`: the same adds for a functional box filter (no memory traffic implied).
- `Profiler.matmul(a, b)` (attention, called explicitly by the model):
    dense = a.shape[:-1].numel() * b.shape[-1] * a.shape[-1]; ac += dense * rate(a) if snn and a is binary,
    else mac += dense. Both operands are read (1 bit if binary and snn, else activation width) and the output
    is written at activation width.
- BatchNorm is treated as folded into the preceding conv (no cost). ReLU is fused (no cost).
- `Profiler.neuron(n_out)` and `Profiler.residual(h, y)`: explicit versions of the LIF and Residual rules
    (n_out = neuron outputs summed over all timesteps), for wrappers around foreign neurons or functional adds.
- Not counted: bias adds, and any parameter-free op other than LIF/BoxPool/Residual. Such ops
    (pooling, attention products, elementwise ops, other neurons in external models) must be reported explicitly
    through `matmul()` / `boxpool()` / `neuron()` / `residual()`; they are not detected. Any module with its
    own parameters that is not one of the types above raises ValueError, and so does any foreign spiking
    neuron (a module with a `v_threshold` attribute or a spikingjelly BaseNode subclass that is not our LIF),
    so such operators cannot be silently skipped.
- Extensions for external patch-wise models (src/spikefree/patchwise):
    allow_foreign_neurons=True hooks every module with a `v_threshold` attribute (spikingjelly nodes) and charges
    it exactly like our LIF (input numel read, membrane read + write, 1-bit spike write); without the flag such
    modules raise. multistep=T (an int, 0 = off): layers that receive time-major [T, B, ...] tensors (spikingjelly
    multi-step mode; detected as x.shape[:2] == (T, root batch)) re-read their weights T times per call.
    nn.LayerNorm (hooked) and `Profiler.layernorm(n)` (explicit): per output element 2 MAC (normalize, affine)
    + 2 AC (mean / variance accumulation); input read and output written at activation width; affine weights
    read like conv weights. The other normalizations that cannot be folded into a conv at inference,
    nn.GroupNorm and nn.InstanceNorm1d/2d/3d (affine or not), are hooked by type with exactly the same rule (log
    kind "norm"). `Profiler.gap(n_in, n_out)`: a global average pool, n_in adds (AC), input read and output
    written at activation width. `Profiler.elementwise(n_out, ops, n_read)`: n_out * ops real-valued MAC, n_read +
    n_out activations moved (gating, scan recurrences, positional adds). A module with
    `_profiler_explicit = True` may own parameters of its own: the ops that use them are reported explicitly
    by its code (the check is skipped for that module only, its children are still checked).
- SpikeMerge (or / iand logic merge), hooked by module type: output numel logic ops charged as AC; both inputs
    and the output moved (1 bit if binary in an SNN, else activation width).
- Fused dataflow: every forward also fills `Profiler.fused`. MAC, AC, weight and membrane counts
    are the same as in `counts`; activation traffic (bits_a, bits_s) comes only from `fused_io(t)` calls that
    SpikeFreeNet makes at block boundaries (intermediates inside a conv -> BN -> LIF / ReLU / merge / add chain
    stay in the processing element; a tensor is written only if a non-fused consumer reads it). Models that do
    not report boundaries leave fused traffic at zero, so `fused` is meaningful only for SpikeFreeNet.
- The profiled root module must be the module whose forward receives the full batch (its first tensor
    argument sets the batch size used for the SNN weight-read rule); e.g. a patch wrapper is profiled as
    the root, not the inner net's `patch_logits`.
"""
import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.instancenorm import _InstanceNorm

from .model import BoxPool, LIF, QuantK, ReLUAct, Residual, SpikeMerge

E_BIT = {"none": 0.0, "sram": 10e-12 / 64, "dram": 1.3e-9 / 64}  # J per bit (10 pJ / 1.3 nJ per 64-bit access)
PREC = {  # J per MAC / AC, bits per weight / activation / membrane; spikes are always 1 bit
    "fp32": dict(mac=4.6e-12, ac=0.9e-12, w=32, a=32, v=32),
    "int8": dict(mac=0.23e-12, ac=0.05e-12, w=8, a=8, v=16),
}
KEYS = ("mac", "ac", "bits_w", "bits_a", "bits_v", "bits_s")
FUSED_SHARED = ("mac", "ac", "bits_w", "bits_v")  # same in the layer and fused dataflows
FREE = (_BatchNorm, LIF, BoxPool, ReLUAct, Residual, QuantK, SpikeMerge)  # allowed modules besides Conv / Linear
# (QuantK's clip alpha is a parameter but costs nothing extra: the k-bit requantization is fused, like ReLU)
NORMS = (nn.LayerNorm, nn.GroupNorm, _InstanceNorm)  # charged normalizations (not foldable into a conv)


def energy(counts, prec, mem, scale=1.0, abits=None):
    """Energy in mJ: compute (MAC/AC) and memory (bits x width x energy per bit), times `scale`. abits (k-bit
    QAT ANNs): every activation element (bits_a) is priced at abits instead of the precision's width."""
    p, eb = PREC[prec], E_BIT[mem]
    comp = counts["mac"] * p["mac"] + counts["ac"] * p["ac"]
    bits = counts["bits_w"] * p["w"] + counts["bits_a"] * (p["a"] if abits is None else abits) + counts["bits_v"] * p["v"] + counts["bits_s"]
    memory = bits * eb
    return dict(compute_mJ=comp * 1e3 * scale, memory_mJ=memory * 1e3 * scale, total_mJ=(comp + memory) * 1e3 * scale)


def counts_by_kind(log, scale=1.0):
    """Per-kind breakdown of a Profiler log: {kind: {count key: sum over the calls of that kind x scale}}; the
    kinds sum to Profiler.counts (x scale)."""
    out = {}
    for kind, d in log:
        acc = out.setdefault(kind, {k: 0.0 for k in KEYS})
        for k in KEYS:
            acc[k] += float(d.get(k, 0.0)) * scale
    return out


def _foreign_neuron(m):
    return hasattr(m, "v_threshold") or any(c.__name__ == "BaseNode" for c in type(m).__mro__)


def _binary(t):
    return bool(((t == 0) | (t == 1)).all())


def _two_level(t, rtol=1e-5):
    """Values in {0, c} for one c > 0 (up to rtol): a 1-bit activation whose scale c folds into the weights."""
    nz = t[t != 0]
    if nz.numel() == 0:
        return True
    c = nz.max()
    return bool(c > 0) and bool(((nz - c).abs() <= rtol * c).all())


class Profiler:
    def __init__(self, model, snn, weight_reads_per=1, allow_foreign_neurons=False, multistep=0,
                 scaled_binary=False):
        """scaled_binary (1-bit ANN): a Conv / Linear whose input takes values {0, c} is charged
        like a spiking conv (ac = dense x input density), the scale c folded into its weights; memory traffic is
        unchanged (activations already priced at 1 bit through energy(abits=1))."""
        self.model, self.snn, self.weight_reads_per = model, bool(snn), float(weight_reads_per)
        self.scaled_binary = bool(scaled_binary)
        self.allow_foreign, self.multistep = bool(allow_foreign_neurons), int(multistep)
        self.counts = {k: 0.0 for k in KEYS}
        self.fused = {k: 0.0 for k in KEYS}  # fused dataflow: activation traffic only from fused_io()
        self.log = []  # (kind, dict(name=..., <count deltas>)) per op call
        self._hooks, self._batch = [], None

    # ---- context management ----
    def __enter__(self):
        for name, m in self.model.named_modules():
            if any(True for _ in m.parameters(recurse=False)):
                ok = (isinstance(m, (_ConvNd, nn.Linear)) and not getattr(m, "transposed", False)) \
                    or isinstance(m, FREE + NORMS) or getattr(m, "_profiler_explicit", False)
                if not ok:
                    raise ValueError("Profiler: unregistered module with parameters: %s (%s)"
                                     % (name or "<root>", type(m).__name__))
            allowed_foreign = self.allow_foreign and hasattr(m, "v_threshold")
            if not isinstance(m, LIF) and _foreign_neuron(m) and not allowed_foreign:
                raise ValueError("Profiler: foreign spiking neuron %s (%s); use our LIF or report it via "
                                 "Profiler.neuron()" % (name or "<root>", type(m).__name__))
        self._hooks.append(self.model.register_forward_pre_hook(self._root_pre, with_kwargs=True))
        for name, m in self.model.named_modules():
            if isinstance(m, (_ConvNd, nn.Linear)):
                self._hooks.append(m.register_forward_hook(self._layer_hook(name)))
            elif isinstance(m, LIF) or (self.allow_foreign and hasattr(m, "v_threshold")):
                self._hooks.append(m.register_forward_hook(self._lif_hook(name)))
            elif isinstance(m, NORMS):
                self._hooks.append(m.register_forward_hook(self._ln_hook(name)))
            elif isinstance(m, BoxPool):
                self._hooks.append(m.register_forward_hook(self._box_hook(name)))
            elif isinstance(m, Residual):
                self._hooks.append(m.register_forward_hook(self._res_hook(name)))
            elif isinstance(m, SpikeMerge):
                self._hooks.append(m.register_forward_hook(self._merge_hook(name)))
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        return False

    def _add(self, kind, name, **d):
        for k, v in d.items():
            self.counts[k] += float(v)
            if k in FUSED_SHARED:
                self.fused[k] += float(v)
        self.log.append((kind, dict(name=name, **d)))

    def _root_pre(self, module, args, kwargs):
        for a in list(args) + list(kwargs.values()):
            if torch.is_tensor(a):
                self._batch = a.shape[0]
                return

    def _weight_reads(self, x):
        """Weight reads for one call: timesteps folded in the call x root batch / weight_reads_per."""
        if self._batch is None:
            raise RuntimeError("Profiler: layer called outside a forward of the profiled root module")
        if self.multistep and x.dim() >= 3 and tuple(x.shape[:2]) == (self.multistep, self._batch):
            steps = self.multistep
        else:
            steps = max(1, x.shape[0] // self._batch) if self.snn else 1
        return steps * self._batch / self.weight_reads_per

    def _read_bits(self, t):
        """(key, n) for reading tensor t: spikes at 1 bit in an SNN, otherwise activation width."""
        return ("bits_s", t.numel()) if (self.snn and _binary(t)) else ("bits_a", t.numel())

    # ---- hooks ----
    def _layer_hook(self, name):
        def hook(m, inp, out):
            x = inp[0]
            dense = out.numel() * m.weight[0].numel()
            d = dict(bits_w=m.weight.numel() * self._weight_reads(x))
            if self.snn and _binary(x):
                d.update(ac=dense * x.float().mean().item(), bits_s=x.numel(), bits_a=out.numel())
            elif self.scaled_binary and _two_level(x):
                d.update(ac=dense * (x != 0).float().mean().item(), bits_a=x.numel() + out.numel())
            else:
                d.update(mac=dense, bits_a=x.numel() + out.numel())
            self._add("linear" if isinstance(m, nn.Linear) else "conv", name, **d)

        return hook

    def _lif_hook(self, name):
        def hook(m, inp, out):
            self._lif_counts(name, inp[0].numel(), out.numel())

        return hook

    def _box_hook(self, name):
        def hook(m, inp, out):
            key, n = self._read_bits(inp[0])
            d = dict(ac=out.numel() * 2 * m.k, bits_a=out.numel())
            d[key] = d.get(key, 0) + n
            self._add("box", name, **d)

        return hook

    def _ln_hook(self, name):
        def hook(m, inp, out):
            w = sum(p.numel() for p in m.parameters(recurse=False))
            kind = "layernorm" if isinstance(m, nn.LayerNorm) else "norm"
            self._ln_counts(name, inp[0].numel(), out.numel(), w * self._weight_reads(inp[0]), kind)

        return hook

    def _ln_counts(self, name, n_in, n_out, bits_w=0.0, kind="layernorm"):
        self._add(kind, name, mac=2 * n_out, ac=2 * n_out, bits_a=n_in + n_out, bits_w=bits_w)

    def _res_hook(self, name):
        def hook(m, inp, out):
            self._res_counts(name, inp[0].numel(), inp[1].numel(), out.numel())

        return hook

    def _merge_hook(self, name):
        def hook(m, inp, out):
            d = dict(ac=out.numel())  # one logic op per output, priced as an accumulate (conservative)
            for t in (inp[0], inp[1], out):
                key, n = self._read_bits(t)
                d[key] = d.get(key, 0) + n
            self._add("merge", name, **d)

        return hook

    def _lif_counts(self, name, n_in, n_out):
        self._add("lif", name, bits_a=n_in, bits_v=2 * n_out, bits_s=n_out)

    def _res_counts(self, name, n_h, n_y, n_out):
        self._add("residual", name, ac=n_out, bits_a=n_h + n_y + n_out)

    # ---- explicit calls ----
    def fused_io(self, t):
        """Fused dataflow only: one read or one write of tensor t across the processing-element boundary
        (1 bit if binary in an SNN, else activation width). Reported by the model at block boundaries."""
        key, n = self._read_bits(t)
        self.fused[key] += float(n)

    def boxpool(self, n_out, k):
        """Separable k x k box filter producing n_out elements: 2k adds per output."""
        self._add("box", "<call>", ac=n_out * 2 * k)

    def neuron(self, n_out):
        """A spiking neuron layer with n_out outputs summed over all timesteps (same rule as the LIF hook)."""
        self._lif_counts("<call>", n_out, n_out)

    def residual(self, h, y):
        """A residual add h + y (same rule as the Residual hook)."""
        n_out = torch.broadcast_shapes(h.shape, y.shape).numel()
        self._res_counts("<call>", h.numel(), y.numel(), n_out)

    def layernorm(self, n):
        """A layer normalization over n elements (same rule as the nn.LayerNorm hook, affine weights ignored)."""
        self._ln_counts("<call>", n, n)

    def gap(self, n_in, n_out):
        """Global average pooling of n_in inputs to n_out outputs: n_in adds, input read, output written."""
        self._add("gap", "<call>", ac=n_in, bits_a=n_in + n_out)

    def elementwise(self, n_out, ops=1, n_read=0):
        """Real-valued elementwise ops: n_out outputs, `ops` MAC each, n_read inputs read, outputs written."""
        self._add("elementwise", "<call>", mac=n_out * ops, bits_a=n_read + n_out)

    def matmul(self, a, b):
        """Activation x activation product a @ b (attention)."""
        dense = a.shape[:-1].numel() * b.shape[-1] * a.shape[-1]
        d = dict(bits_a=a.shape[:-1].numel() * b.shape[-1])  # output written
        if self.snn and _binary(a):
            d["ac"] = dense * a.float().mean().item()
        else:
            d["mac"] = dense
        for t in (a, b):
            key, n = self._read_bits(t)
            d[key] = d.get(key, 0) + n
        self._add("matmul", "<call>", **d)
