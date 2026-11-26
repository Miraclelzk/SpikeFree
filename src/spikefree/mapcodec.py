"""uint8 label maps <-> JSON-safe dicts (zlib + base64), for the classification maps saved with save_pred=true.

numpy only, so the maps can be decoded and plotted without torch."""
import base64
import zlib

import numpy as np


def encode(a):
    """Integer map with values 0..255 -> dict(shape=[H, W], dtype="uint8", zlib_b64=str)."""
    a = np.asarray(a)
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError("label map must be integer, got %s" % a.dtype)
    if a.size and (a.min() < 0 or a.max() > 255):
        raise ValueError("label map values must be in 0..255, got %d..%d" % (a.min(), a.max()))
    b = np.ascontiguousarray(a, dtype=np.uint8)
    return dict(shape=[int(s) for s in b.shape], dtype="uint8",
                zlib_b64=base64.b64encode(zlib.compress(b.tobytes(), 9)).decode("ascii"))


def decode(d):
    raw = zlib.decompress(base64.b64decode(d["zlib_b64"]))
    return np.frombuffer(raw, dtype=d["dtype"]).reshape(d["shape"]).copy()
