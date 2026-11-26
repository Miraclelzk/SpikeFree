"""Torch-free copy of the energy constants of src/spikefree/energy.py and a recompute from raw counts.

Membrane rule: over T steps a LIF reads the membrane T-1 times and writes it T-1 times (v starts at 0 and the last
v is never used), so membrane traffic = bits_v * (T-1)/T; at T=1 it is zero. The Profiler stores the raw count (one
read and one write per step); run_energy applies the rule when results are summarized.
"""
E_BIT = {"none": 0.0, "sram": 10e-12 / 64, "dram": 1.3e-9 / 64}  # J per bit
PREC = {
    "fp32": dict(mac=4.6e-12, ac=0.9e-12, w=32, a=32, v=32),
    "int8": dict(mac=0.23e-12, ac=0.05e-12, w=8, a=8, v=16),
}


def membrane_factor(T):
    return (int(T) - 1) / int(T)


def energy(counts, prec, mem, v_factor=1.0, abits=None):
    """Same formula as spikefree.energy.energy with the membrane bits scaled by v_factor; mJ. abits: activation
    width of a k-bit QAT ANN, replacing the precision's activation width."""
    p, eb = PREC[prec], E_BIT[mem]
    comp = counts["mac"] * p["mac"] + counts["ac"] * p["ac"]
    a = p["a"] if abits is None else abits
    bits = (counts["bits_w"] * p["w"] + counts["bits_a"] * a + counts["bits_v"] * v_factor * p["v"]
            + counts["bits_s"])
    return dict(compute_mJ=comp * 1e3, memory_mJ=bits * eb * 1e3, total_mJ=(comp + bits * eb) * 1e3)


def run_energy(r, prec, mem, corrected=True, dataflow="layer", kbit_io=True):
    """Total energy (mJ) of a run record; corrected applies the membrane rule from the run's raw counts.
    dataflow "fused" uses the fused-dataflow counts; int8 activations of a k-bit ANN are priced at the record's
    act_bits, its input cube and logits at int8 (kbit_io; False prices them at act_bits as well)."""
    if dataflow not in ("layer", "fused"):
        raise ValueError("dataflow must be layer or fused, got %r" % (dataflow,))
    sfx = "" if dataflow == "layer" else "_fused"
    if not corrected:
        return r["energy" + sfx][prec][mem]["total_mJ"]
    ab = r.get("act_bits") if prec == "int8" else None
    e = energy(r["counts" + sfx][prec], prec, mem, membrane_factor(r["T"]), abits=ab)["total_mJ"]
    if kbit_io and ab is not None and ab < PREC["int8"]["a"]:
        e += kbit_io_bits(r, ab) * E_BIT[mem] * 1e3
    return e


CIN = 30  # PCA components of every input cube


def kbit_io_bits(r, abits):
    """A k-bit ANN's input cube and logits are int8 tensors that both dataflows count among the
    activations (read once, written once) and that energy(abits) priced at k bits; the extra (8 - k) bits each."""
    return r["H"] * r["W"] * (CIN + r["ncls"]) * (PREC["int8"]["a"] - abits)
