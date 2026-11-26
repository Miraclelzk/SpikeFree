"""Module-level handle to the active Profiler, for explicit reports inside a profiled model.

A patch-wise model profiled with patch.profile_patch calls matmul() / residual() / neuron() / pool() / gap() /
elementwise() / layernorm() at every attention product, functional residual add, inline spiking neuron, functional
pooling and costly elementwise op (operations the Profiler cannot detect through module hooks). SpikeFreeNet calls
fused_io() at its block boundaries and gap() in patch_logits. PROF is None outside `active(prof)`, so in training and
normal inference every call returns immediately and the numerics are untouched.
"""
import contextlib

PROF = None
RATES = None  # name -> [spike sum, element count] of inline neurons while profiling


@contextlib.contextmanager
def active(prof):
    global PROF, RATES
    PROF, RATES = prof, {}
    try:
        yield prof
    finally:
        PROF, RATES = None, None


def _binary(t):
    return bool(((t == 0) | (t == 1)).all())


def matmul(a, b):
    """Report a @ b. In an SNN the spike operand, if any, is put first ((a @ b)^T = b^T @ a^T, same dense
    count) so a real x spike product is charged as accumulates at the spike rate."""
    if PROF is None:
        return
    if PROF.snn and not _binary(a) and _binary(b):
        PROF.matmul(b.transpose(-2, -1), a.transpose(-2, -1))
    else:
        PROF.matmul(a, b)


def residual(h, y):
    if PROF is not None:
        PROF.residual(h, y)


def neuron(s, name):
    """An inline spiking neuron layer that emitted spike tensor s (one timestep or all of them). name=None:
    an integrator without spikes (charged by the same LIF rule, excluded from the firing rates)."""
    if PROF is None:
        return
    PROF.neuron(s.numel())
    if name is None:
        return
    acc = RATES.setdefault(name, [0.0, 0])
    acc[0] += float(s.detach().sum())
    acc[1] += s.numel()


def pool(n_out, k):
    """k x k average pooling producing n_out outputs (2k adds per output, as the separable box filter)."""
    if PROF is not None:
        PROF.boxpool(n_out, k)


def elementwise(n_out, ops=1, n_read=0):
    if PROF is not None:
        PROF.elementwise(n_out, ops, n_read)


def gap(x, n_out):
    """Global average pooling of tensor x to n_out outputs."""
    if PROF is not None:
        PROF.gap(x.numel(), n_out)


def layernorm(x):
    if PROF is not None:
        PROF.layernorm(x.numel())


def fused_io(t):
    """One read or write of t across the processing-element boundary (fused dataflow)."""
    if PROF is not None:
        PROF.fused_io(t)


def rates():
    return [] if not RATES else [v[0] / max(v[1], 1) for v in RATES.values()]

