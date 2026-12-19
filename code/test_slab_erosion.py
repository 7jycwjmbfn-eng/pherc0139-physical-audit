"""Exercise both label writers and the evaluator across a 96-plane cut."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

from test_empty_prediction_denominator import run, write_zarr

# pass1 creates its production output directory at import time.
with patch.object(Path, "mkdir"):
    import pass1
import pass10
import pass10_1203


def build(writer, volume, dst):
    grid = range(2)
    common = dict(SHAPE=volume.shape, DST=dst)
    if writer is pass10:
        common.update(ZCH=grid, HI=volume, TH=100, Y1_0=0, X1_0=0,
                      MINV=np.eye(3), OFFV=np.zeros(3))
    else:
        settings = SimpleNamespace(ZCH=grid, HI3=volume, TH=100, ERODE=3,
                                   Minv1=np.eye(3), off1=np.zeros(3))
        common.update(S=settings, Z_ORIGIN=0,
                      read_zrange=lambda v, start, stop: v[start:stop])
    with patch.multiple(writer, **common):
        for iz in grid:
            writer.slab_work(iz)

    # One XY chunk, with two overlapping partials in the first Z chunk.
    flags = np.zeros_like(volume)
    for path in dst.rglob("*.part*.npy"):
        start = int(path.parent.parent.name) * writer.CH
        part = flags[start:start + writer.CH]
        part |= np.load(path)[:len(part)]
    return flags


def main(root):
    # Continuous sheets and a true hole spanning the artificial boundary.
    row = np.where(np.arange(128) % 10 < 5, 160, 60).astype("u1")
    volume = np.broadcast_to(row, (192, 128, 128)).copy()
    volume[80:110, 24:40, 50:69] = 0
    valid = ndi.binary_erosion(volume > 0, iterations=3)
    material = valid & (volume > 100)
    for writer in (pass10, pass10_1203):
        flags = build(writer, volume, root / writer.__name__)
        np.testing.assert_array_equal((flags & 1) != 0, valid)
        np.testing.assert_array_equal((flags & 2) != 0, material)

    intact = ((flags & 4) != 0).astype("u1")
    missing = intact.copy()
    missing[93:99] = 0
    write_zarr(root / "intact", intact)
    write_zarr(root / "missing", missing)
    for name in ("before", "after"):
        labels = root / name
        data = flags.copy()
        if name == "before":
            data[93:99] = 0  # Simulate the six invalid planes in v1.0.
        write_zarr(labels, data)
        (labels / ".zattrs").write_text(json.dumps({"origin_l1": [0, 0, 0]}))
        full = run(labels, root / "intact")["recall_37um"]
        cut = run(labels, root / "missing")["recall_37um"]
        print(name, "intact", full, "missing", cut)
        assert full == 1.0
        if name == "before":
            assert cut == full
        else:
            assert cut < full


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
