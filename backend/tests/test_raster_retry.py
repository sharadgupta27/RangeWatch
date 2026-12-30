"""Transient raster read errors (short reads on bind mounts) are retried, not fatal."""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import from_origin

from src.domain import BIOCLIM_BANDS
from src.features import raster_sampler as rs


@pytest.fixture
def stack(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "READ_RETRY_WAITS_S", (0.0, 0.0))
    path = tmp_path / rs.STACK_FILENAME
    n = len(BIOCLIM_BANDS)
    data = np.arange(n * 8 * 8, dtype="float32").reshape(n, 8, 8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=8,
        height=8,
        count=n,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0, 8, 1, 1),
    ) as dst:
        dst.write(data)
    meta = rs.BioclimMetadata(
        version="t", source="t", resolution="t", bands=BIOCLIM_BANDS, crs="EPSG:4326", created=""
    )
    return rs.BioclimStack(path, meta), data


class _Flaky:
    """Dataset proxy whose first `failures` reads (shared across opens) fail."""

    def __init__(self, ds, state):
        self._ds, self._state = ds, state

    def __getattr__(self, name):
        return getattr(self._ds, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._ds.close()

    def _maybe_fail(self):
        if self._state["failures"] > 0:
            self._state["failures"] -= 1
            raise RasterioIOError("Read failed. See previous exception for details.")

    def read(self, *args, **kwargs):
        self._maybe_fail()
        return self._ds.read(*args, **kwargs)

    def sample(self, *args, **kwargs):
        self._maybe_fail()
        return self._ds.sample(*args, **kwargs)


def _break_reads(monkeypatch, failures):
    state = {"failures": failures, "opens": 0}
    real_open = rasterio.open

    def flaky_open(*args, **kwargs):
        state["opens"] += 1
        return _Flaky(real_open(*args, **kwargs), state)

    monkeypatch.setattr(rs.rasterio, "open", flaky_open)
    return state


def test_projection_blocks_survive_a_failed_read(stack, monkeypatch):
    s, data = stack
    state = _break_reads(monkeypatch, failures=2)
    blocks = list(s.iter_blocks(BIOCLIM_BANDS, block_rows=4))
    np.testing.assert_array_equal(np.concatenate([b.data for b in blocks], axis=1), data)
    assert state["opens"] == 3  # the original handle, then a reopened file per retry


def test_point_sampling_survives_a_failed_read(stack, monkeypatch):
    s, data = stack
    _break_reads(monkeypatch, failures=1)
    out = s.sample([0.5], [7.5])
    np.testing.assert_array_equal(out.to_numpy()[0], data[:, 0, 0])


def test_persistent_errors_are_still_raised(stack, monkeypatch):
    s, _ = stack
    _break_reads(monkeypatch, failures=100)
    with pytest.raises(RasterioIOError):
        list(s.iter_blocks(BIOCLIM_BANDS))


def test_a_missing_file_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(rs.time, "sleep", lambda _: pytest.fail("retried a missing file"))
    with pytest.raises(RasterioIOError):
        rs.sample_raster_file(tmp_path / "nope.tif", [0.5], [0.5])
