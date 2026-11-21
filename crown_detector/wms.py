"""Download a georeferenced orthophoto mosaic from a WMS (e.g. Spain's PNOA).

A bounding box is snapped to the requested resolution, split into chunks no
larger than the server's maximum image size, fetched concurrently (the work is
network-bound, so threads suffice) with retries, and written into one tiled
GeoTIFF. The image a WMS returns is the server's rendering of its archive,
resampled to the requested resolution; it is the right input for crown
segmentation, but it is not the original radiometry.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window

logger = logging.getLogger(__name__)

Opener = Callable[[str, float], bytes]
"""Fetches a URL with a timeout in seconds and returns the response body."""


class WMSError(RuntimeError):
    """The WMS answered with an exception report or an unreadable image."""


@dataclass(frozen=True)
class WMSLayer:
    """One raster layer of a WMS endpoint.

    Attributes:
        url: Base URL of the service, without query string.
        layer: Layer name as listed in the capabilities.
        crs: CRS of the requested images; it must be projected in metres.
        image_format: MIME type requested from the server.
        version: WMS protocol version.
        max_size: Largest width or height, in pixels, the server accepts.
    """

    url: str
    layer: str
    crs: str = "EPSG:25830"
    image_format: str = "image/jpeg"
    version: str = "1.3.0"
    max_size: int = 4096


_IGN_LATEST = "https://www.ign.es/wms-inspire/pnoa-ma"
_IGN_HISTORIC = "https://www.ign.es/wms/pnoa-historico"

KNOWN_LAYERS: dict[str, WMSLayer] = {
    "pnoa-latest": WMSLayer(_IGN_LATEST, "OI.OrthoimageCoverage"),
    **{f"pnoa-{y}": WMSLayer(_IGN_HISTORIC, f"PNOA{y}") for y in range(2004, 2025)},
}
"""Spanish PNOA layers: the latest mosaic and the yearly archive (IGN, CC BY 4.0).

Each yearly layer only covers the regions flown that year; outside them the
server returns blank pixels.
"""


@dataclass(frozen=True)
class Chunk:
    """One GetMap request: its window in the mosaic and its map extent."""

    window: Window
    bbox: tuple[float, float, float, float]


def _default_opener(user_agent: str) -> Opener:
    def fetch(url: str, timeout: float) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": user_agent})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body: bytes = response.read()
        return body

    return fetch


class WMSOrthoFetcher:
    """Fetch a bounding box of a WMS layer into a GeoTIFF at a fixed resolution."""

    def __init__(
        self,
        layer: WMSLayer,
        resolution: float,
        chunk_px: int = 2048,
        workers: int = 4,
        timeout: float = 120.0,
        retries: int = 3,
        user_agent: str = "crown-detector",
        opener: Opener | None = None,
    ) -> None:
        """Store the layer and the request settings.

        Args:
            layer: Service and layer to read.
            resolution: Output pixel size in CRS units (metres).
            chunk_px: Side of each request, capped at ``layer.max_size``.
            workers: Concurrent requests.
            timeout: Per-request timeout in seconds.
            retries: Attempts per chunk before giving up.
            user_agent: HTTP User-Agent sent to the server.
            opener: Replacement for the HTTP call (used by the tests).
        """
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if retries < 1:
            raise ValueError(f"retries must be >= 1, got {retries}")
        self.layer = layer
        self.resolution = resolution
        self.chunk_px = max(1, min(chunk_px, layer.max_size))
        self.workers = max(1, workers)
        self.timeout = timeout
        self.retries = retries
        self._open = opener or _default_opener(user_agent)

    def snap(
        self, bounds: tuple[float, float, float, float]
    ) -> tuple[float, float, int, int]:
        """Return ``(left, top, width, height)`` of the grid covering ``bounds``."""
        left, bottom, right, top = bounds
        if right <= left or top <= bottom:
            raise ValueError(f"Empty bounds: {bounds}")
        res = self.resolution
        left = math.floor(left / res) * res
        bottom = math.floor(bottom / res) * res
        right = math.ceil(right / res) * res
        top = math.ceil(top / res) * res
        return left, top, round((right - left) / res), round((top - bottom) / res)

    def chunks(self, bounds: tuple[float, float, float, float]) -> Iterator[Chunk]:
        """Split the snapped grid into GetMap requests, row by row."""
        left, top, width, height = self.snap(bounds)
        res, size = self.resolution, self.chunk_px
        for row in range(0, height, size):
            for col in range(0, width, size):
                w, h = min(size, width - col), min(size, height - row)
                x0, y1 = left + col * res, top - row * res
                yield Chunk(
                    Window(col, row, w, h), (x0, y1 - h * res, x0 + w * res, y1)
                )

    def url(
        self, bbox: tuple[float, float, float, float], width: int, height: int
    ) -> str:
        """Return the GetMap URL for one chunk (projected CRS: x, y axis order)."""
        query = {
            "SERVICE": "WMS",
            "VERSION": self.layer.version,
            "REQUEST": "GetMap",
            "LAYERS": self.layer.layer,
            "STYLES": "",
            "CRS" if self.layer.version >= "1.3" else "SRS": self.layer.crs,
            "BBOX": ",".join(f"{v:.3f}" for v in bbox),
            "WIDTH": str(width),
            "HEIGHT": str(height),
            "FORMAT": self.layer.image_format,
        }
        return f"{self.layer.url}?{urllib.parse.urlencode(query)}"

    def fetch(self, bounds: tuple[float, float, float, float], out_path: Path) -> Path:
        """Download ``bounds`` into a three-band GeoTIFF at ``out_path``.

        Raises:
            WMSError: If a chunk still fails after every retry.
        """
        left, top, width, height = self.snap(bounds)
        chunks = list(self.chunks(bounds))
        logger.info(
            "Fetching %s: %d x %d px at %.2f m in %d requests",
            self.layer.layer,
            width,
            height,
            self.resolution,
            len(chunks),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        profile = {
            "driver": "GTiff",
            "width": width,
            "height": height,
            "count": 3,
            "dtype": "uint8",
            "crs": self.layer.crs,
            "transform": from_origin(left, top, self.resolution, self.resolution),
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "BIGTIFF": "IF_SAFER",
        }
        with (
            rasterio.open(out_path, "w", **profile) as dst,
            ThreadPoolExecutor(max_workers=self.workers) as pool,
        ):
            futures = {pool.submit(self._get_chunk, c): c for c in chunks}
            # Threads only download. Decoding and writing stay in this thread:
            # a rasterio dataset is not thread-safe, and neither is the
            # warnings filter used while decoding.
            for future in as_completed(futures):
                chunk = futures[future]
                pixels = self._decode(
                    future.result(), int(chunk.window.width), int(chunk.window.height)
                )
                dst.write(pixels, window=chunk.window)
        return out_path

    def _get_chunk(self, chunk: Chunk) -> bytes:
        """Download one chunk's image, retrying with exponential back-off."""
        width, height = int(chunk.window.width), int(chunk.window.height)
        url = self.url(chunk.bbox, width, height)
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                body = self._open(url, self.timeout)
                if body.lstrip()[:1] == b"<":
                    text = body[:300].decode("utf-8", "replace")
                    raise WMSError(f"Server error: {text}")
                return body
            except (OSError, urllib.error.URLError, WMSError) as exc:
                last_error = exc
                logger.warning(
                    "Request %d/%d failed for %s: %s",
                    attempt + 1,
                    self.retries,
                    chunk.bbox,
                    exc,
                )
                if attempt + 1 < self.retries:
                    time.sleep(2.0**attempt)
        raise WMSError(f"Giving up on chunk {chunk.bbox}: {last_error}") from last_error

    @staticmethod
    def _decode(body: bytes, width: int, height: int) -> NDArray[np.uint8]:
        """Decode an image response into a ``(3, height, width)`` array."""
        with (
            warnings.catch_warnings(),
            MemoryFile(body) as memfile,
            memfile.open() as src,
        ):
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            data = src.read()
        if data.shape[1:] != (height, width):
            raise WMSError(
                f"Expected {width}x{height} px, got {data.shape[2]}x{data.shape[1]}"
            )
        if data.shape[0] == 1:
            data = np.repeat(data, 3, axis=0)
        rgb: NDArray[np.uint8] = data[:3].astype(np.uint8)
        return rgb


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``crown-fetch-ortho`` command."""
    parser = argparse.ArgumentParser(
        prog="crown-fetch-ortho",
        description="Download an orthophoto mosaic from a WMS into a GeoTIFF.",
    )
    parser.add_argument("--layer", choices=sorted(KNOWN_LAYERS), default="pnoa-latest")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument(
        "--bounds", type=float, nargs=4, metavar=("LEFT", "BOTTOM", "RIGHT", "TOP")
    )
    where.add_argument("--like", type=Path, help="Raster whose extent to fetch")
    parser.add_argument("--resolution", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    layer = KNOWN_LAYERS[args.layer]
    try:
        if args.like is not None:
            with rasterio.open(args.like) as src:
                if src.crs is None or src.crs.to_string() != layer.crs:
                    raise ValueError(f"{args.like} is not in {layer.crs}")
                bounds = tuple(src.bounds)
        else:
            bounds = tuple(args.bounds)
        fetcher = WMSOrthoFetcher(layer, args.resolution, workers=args.workers)
        fetcher.fetch(bounds, args.output)
    except (OSError, ValueError, WMSError) as exc:
        logger.error("Error: %s", exc)
        return 1
    return 0
