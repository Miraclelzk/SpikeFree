"""Summarize run JSONs: mean +- std (ddof=0) over seeds per dataset and method.

    python scripts/summarize.py --exp main [ablation ...] [--root outputs]

Reads <root>/<exp>/*.json (several exps are merged by run tag, the later exp wins on a duplicate tag) and groups the
runs by their tag with the seed removed (dataset, method, T, split / labels per class and every non-default option).
Columns: run count n, fp32 OA / AA / kappa, int8 OA after post-training quantization, and int8 energy per scene in mJ for SRAM and
DRAM (layer dataflow) and DRAM (fused dataflow). Energy is recomputed from the raw counts with the membrane rule of
energy_constants (a LIF over T steps reads and writes its membrane T-1 times, zero at T=1) and k-bit ANN I/O at int8.
Runs without fused counts (the patch-wise ablation) show "n/a" in the fused column.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

import energy_constants as ec

PM = "+-"


def load(root, exps):
    merged = {}
    for e in exps:
        for p in sorted(glob.glob(os.path.join(glob.escape(root), glob.escape(e), "*.json"))):
            with open(p) as f:
                r = json.load(f)
            if "fp32" in r:
                merged[r.get("tag", os.path.basename(p))] = r
    return list(merged.values())


def group_key(tag):
    """Tag without the seed field: WHLK_spikefree_T1_random30_s3_iand -> WHLK_spikefree_T1_random30_iand."""
    return re.sub(r"_s\d+(?=_|$)", "", tag, count=1)


def energy(r, mem, dataflow):
    if "counts" + ("" if dataflow == "layer" else "_fused") not in r:
        return None
    return ec.run_energy(r, "int8", mem, dataflow=dataflow)


def ms(v, f="%.2f", fs=None):
    """mean +- std (ddof=0) of the non-None values; fs: format of the std (default f)."""
    v = [x for x in v if x is not None]
    return (f + " %s " + (fs or f)) % (np.mean(v), PM, np.std(v)) if v else "n/a"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", nargs="+", default=["main"])
    ap.add_argument("--root", default="outputs")
    a = ap.parse_args()
    by = defaultdict(list)
    for r in load(a.root, a.exp):
        by[group_key(r["tag"])].append(r)
    cols = ["run (seed removed)", "n", "OA", "AA", "kappa", "int8 OA", "E SRAM", "E DRAM", "E fused DRAM"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for k in sorted(by):
        rs = sorted(by[k], key=lambda r: r["seed"])
        q = [r["quant"]["OA"] if r.get("quant") else None for r in rs]
        row = [k, str(len(rs)),
               ms([r["fp32"]["OA"] for r in rs]), ms([r["fp32"]["AA"] for r in rs]),
               ms([r["fp32"]["kappa"] for r in rs]), ms(q),
               ms([energy(r, "sram", "layer") for r in rs], "%.4g", "%.2g"),
               ms([energy(r, "dram", "layer") for r in rs], "%.4g", "%.2g"),
               ms([energy(r, "dram", "fused") for r in rs], "%.4g", "%.2g")]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
