import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spikefree import mapcodec  # noqa: E402


def test_roundtrip():
    a = np.random.RandomState(0).randint(0, 23, size=(7, 11))
    d = mapcodec.encode(a)
    assert d["shape"] == [7, 11] and d["dtype"] == "uint8"
    b = mapcodec.decode(d)
    assert b.dtype == np.uint8 and b.shape == (7, 11) and (b == a).all()


@pytest.mark.parametrize("bad", [256, -1])
def test_out_of_range_rejected(bad):
    a = np.zeros((3, 3), np.int64)
    a[1, 1] = bad
    with pytest.raises(ValueError):
        mapcodec.encode(a)


def test_float_rejected():
    with pytest.raises(ValueError):
        mapcodec.encode(np.zeros((2, 2), np.float32))


def test_scene_size_json():
    a = np.random.RandomState(1).randint(1, 16, size=(349, 1905))
    s = json.dumps(mapcodec.encode(a))
    assert (mapcodec.decode(json.loads(s)) == a).all()
