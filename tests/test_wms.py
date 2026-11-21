"""WMS mosaicking: request grid, URLs, chunk placement and error handling."""

from __future__ import annotations

import urllib.parse
import warnings
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile

from crown_detector import wms
from crown_detector.wms import KNOWN_LAYERS, WMSError, WMSLayer, WMSOrthoFetcher

LAYER = WMSLayer("https://example.test/wms", "ortho", max_size=100)
RES = 0.5
LEFT, TOP = 1000.0, 2061.0


def _png(pixels: np.ndarray) -> bytes:
    """Encode a ``(3, h, w)`` uint8 array as PNG bytes."""
    _, h, w = pixels.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with MemoryFile() as mem:
            with mem.open(
                driver="PNG", width=w, height=h, count=3, dtype="uint8"
            ) as dst:
                dst.write(pixels)
            return bytes(mem.read())


def _fake_server(url: str, timeout: float) -> bytes:
    """Render each pixel's global column and row into the red and green bands."""
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    x0, _, _, y1 = (float(v) for v in q["BBOX"].split(","))
    w, h = int(q["WIDTH"]), int(q["HEIGHT"])
    col0, row0 = round((x0 - LEFT) / RES), round((TOP - y1) / RES)
    cols = (col0 + np.arange(w)) % 256
    rows = (row0 + np.arange(h)) % 256
    pixels = np.zeros((3, h, w), dtype=np.uint8)
    pixels[0] = cols[None, :]
    pixels[1] = rows[:, None]
    pixels[2] = 7
    return _png(pixels)


def test_chunks_cover_the_snapped_grid_exactly() -> None:
    fetcher = WMSOrthoFetcher(LAYER, RES, chunk_px=500)  # capped at max_size=100
    bounds = (1000.2, 2000.1, 1149.9, 2061.0)
    assert fetcher.snap(bounds) == (1000.0, 2061.0, 300, 122)
    chunks = list(fetcher.chunks(bounds))
    assert len(chunks) == 6
    cover = np.zeros((122, 300), dtype=int)
    for chunk in chunks:
        w = chunk.window
        assert w.width <= 100 and w.height <= 100
        cover[w.row_off : w.row_off + w.height, w.col_off : w.col_off + w.width] += 1
        x0, y0, x1, y1 = chunk.bbox
        assert x0 == pytest.approx(1000.0 + w.col_off * RES)
        assert y1 == pytest.approx(2061.0 - w.row_off * RES)
        assert (x1 - x0, y1 - y0) == pytest.approx((w.width * RES, w.height * RES))
    assert (cover == 1).all()


def test_url_carries_the_getmap_parameters() -> None:
    url = WMSOrthoFetcher(LAYER, RES).url((1.0, 2.0, 3.0, 4.0), 40, 30)
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    assert q["REQUEST"] == "GetMap"
    assert q["LAYERS"] == "ortho"
    assert q["CRS"] == "EPSG:25830"
    assert q["BBOX"] == "1.000,2.000,3.000,4.000"
    assert (q["WIDTH"], q["HEIGHT"]) == ("40", "30")
    old = WMSLayer("https://example.test/wms", "ortho", version="1.1.1")
    q_old = urllib.parse.urlsplit(WMSOrthoFetcher(old, RES).url((0, 0, 1, 1), 2, 2))
    assert "SRS=EPSG" in q_old.query


def test_fetch_places_every_chunk_in_its_window(tmp_path: Path) -> None:
    fetcher = WMSOrthoFetcher(LAYER, RES, workers=3, opener=_fake_server)
    out = fetcher.fetch((1000.0, 2000.0, 1150.0, 2061.0), tmp_path / "ortho.tif")
    with rasterio.open(out) as src:
        assert src.crs.to_epsg() == 25830
        assert src.res == (RES, RES)
        assert (src.bounds.left, src.bounds.top) == (LEFT, TOP)
        data = src.read()
    rows, cols = np.indices(data.shape[1:])
    np.testing.assert_array_equal(data[0], cols % 256)
    np.testing.assert_array_equal(data[1], rows % 256)
    assert (data[2] == 7).all()


def test_server_exception_report_raises(tmp_path: Path) -> None:
    def failing(url: str, timeout: float) -> bytes:
        return b'<?xml version="1.0"?><ServiceExceptionReport>bad layer'

    fetcher = WMSOrthoFetcher(LAYER, RES, retries=1, opener=failing)
    with pytest.raises(WMSError, match="bad layer"):
        fetcher.fetch((1000.0, 2000.0, 1010.0, 2010.0), tmp_path / "x.tif")


def test_wrongly_sized_response_is_rejected(tmp_path: Path) -> None:
    def small(url: str, timeout: float) -> bytes:
        return _png(np.zeros((3, 5, 5), dtype=np.uint8))

    fetcher = WMSOrthoFetcher(LAYER, RES, retries=1, opener=small)
    with pytest.raises(WMSError, match="Expected"):
        fetcher.fetch((1000.0, 2000.0, 1010.0, 2010.0), tmp_path / "x.tif")


def test_transient_failures_are_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wms.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky(url: str, timeout: float) -> bytes:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("connection reset")
        return _fake_server(url, timeout)

    fetcher = WMSOrthoFetcher(LAYER, RES, workers=1, retries=2, opener=flaky)
    fetcher.fetch((1000.0, 2051.0, 1010.0, 2061.0), tmp_path / "x.tif")
    assert calls["n"] == 2


def test_known_layers_cover_the_pnoa_archive() -> None:
    assert "pnoa-latest" in KNOWN_LAYERS
    years = {int(k.split("-")[1]) for k in KNOWN_LAYERS if k[5:].isdigit()}
    assert years == set(range(2004, 2025))
    assert KNOWN_LAYERS["pnoa-2010"].layer == "PNOA2010"


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="resolution"):
        WMSOrthoFetcher(LAYER, 0.0)
    with pytest.raises(ValueError, match="retries"):
        WMSOrthoFetcher(LAYER, RES, retries=0)
    with pytest.raises(ValueError, match="Empty bounds"):
        WMSOrthoFetcher(LAYER, RES).snap((5.0, 5.0, 5.0, 6.0))


def test_cli_rejects_a_template_raster_in_another_crs(tmp_path: Path) -> None:
    like = tmp_path / "like.tif"
    with rasterio.open(
        like,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=rasterio.transform.from_origin(0, 1, 0.1, 0.1),
    ) as dst:
        dst.write(np.zeros((1, 4, 4), dtype=np.uint8))
    assert wms.main(["--like", str(like), "--output", str(tmp_path / "o.tif")]) == 1
