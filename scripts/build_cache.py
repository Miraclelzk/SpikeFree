"""Build the PCA-30 caches from the .mat files in ./data.

    python scripts/build_cache.py IP PU SA WHHC WHLK HU HU:inductive

NAME builds the transductive cache (statistics over all pixels, <NAME>_pca30.npz); HU:inductive builds the cache of
the strictly inductive official split (statistics over the allowed region only, HU_pca30_inductive.npz). Caches go
to $SPIKEFREE_CACHE if set, else outputs/cache. Training reads the cache and builds a missing one on first use.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spikefree.data import load_scene  # noqa: E402

if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n, _, mode = arg.partition(":")
        if mode not in ("", "inductive"):
            raise SystemExit("unknown cache mode %r in %r (use NAME or NAME:inductive)" % (mode, arg))
        x, gt = load_scene(n, inductive=mode == "inductive")
        print(arg, x.shape, int(gt.max()), flush=True)
