"""Overlapping tile windows with a core that partitions the raster — no I/O.

Each tile owns a **core**: the cores of all tiles partition the raster exactly
(no gap, no overlap), with each boundary at the middle of the overlap between
two neighbouring tiles. A detection is kept only by the tile whose core holds
its centroid, so a crown seen by two tiles is reported once, and it is reported
by a tile in which it lies whole as long as its radius is below half the
overlap (with 100 px at 0.25 m: crowns up to 25 m across).

Tiles are always full size: the last tile of a row or column is shifted back
inside the raster instead of being clipped to a thin sliver, so every tile is
seen at the scale the model was trained on. A raster smaller than one tile
yields a single tile of the raster's size.
"""

from collections.abc import Iterator
from typing import NamedTuple

# Rasters (or axes) smaller than this (pixels) are skipped as too small.
_MIN_TILE_PX = 32


class CoreWindow(NamedTuple):
    """Half-open pixel window ``[col0, col1) x [row0, row1)`` a tile owns."""

    col0: int
    row0: int
    col1: int
    row1: int

    def owns(self, col: float, row: float) -> bool:
        """Whether a point (global pixel coordinates) falls in this core."""
        return self.col0 <= col < self.col1 and self.row0 <= row < self.row1


class TileWindow(NamedTuple):
    """A tile read from the raster, and the core it owns."""

    col_off: int
    row_off: int
    width: int
    height: int
    core: CoreWindow


def axis_offsets(length: int, tile_size: int, stride: int) -> list[int]:
    """Tile start offsets along one axis, the last one flush with the edge."""
    if length <= tile_size:
        return [0]
    offsets = list(range(0, length - tile_size, stride))
    offsets.append(length - tile_size)
    return offsets


def core_bounds(offsets: list[int], tile_size: int, length: int) -> list[int]:
    """Core boundaries along one axis: ``len(offsets) + 1`` increasing values.

    The core of tile ``i`` is ``[bounds[i], bounds[i + 1])``. Inner boundaries
    sit at the middle of the overlap between consecutive tiles; the outer ones
    are the raster edges.
    """
    inner = [
        (offsets[i] + offsets[i - 1] + tile_size) // 2 for i in range(1, len(offsets))
    ]
    return [0, *inner, length]


class TilingSampler:
    """Generate the :class:`TileWindow` grid of a raster.

    Args:
        raster_width: Raster width in pixels.
        raster_height: Raster height in pixels.
        tile_size: Side of each square tile in pixels.
        overlap: Minimum overlap between neighbouring tiles in pixels.
    """

    def __init__(
        self,
        raster_width: int,
        raster_height: int,
        tile_size: int,
        overlap: int,
    ) -> None:
        if overlap >= tile_size:
            raise ValueError(
                f"overlap ({overlap}) must be less than tile_size ({tile_size})."
            )
        if overlap < 0:
            raise ValueError(f"overlap must be >= 0, got {overlap}")
        self.raster_width = raster_width
        self.raster_height = raster_height
        self.tile_size = tile_size
        self.overlap = overlap
        self.stride = tile_size - overlap  # largest step between tile starts

    def _axes(self) -> tuple[list[int], list[int]]:
        if min(self.raster_width, self.raster_height) < _MIN_TILE_PX:
            return [], []
        cols = axis_offsets(self.raster_width, self.tile_size, self.stride)
        rows = axis_offsets(self.raster_height, self.tile_size, self.stride)
        return cols, rows

    def __iter__(self) -> Iterator[TileWindow]:
        """Yield every tile, row by row."""
        cols, rows = self._axes()
        if not cols:
            return
        col_bounds = core_bounds(cols, self.tile_size, self.raster_width)
        row_bounds = core_bounds(rows, self.tile_size, self.raster_height)
        tile_w = min(self.tile_size, self.raster_width)
        tile_h = min(self.tile_size, self.raster_height)
        for j, row_off in enumerate(rows):
            for i, col_off in enumerate(cols):
                core = CoreWindow(
                    col_bounds[i], row_bounds[j], col_bounds[i + 1], row_bounds[j + 1]
                )
                yield TileWindow(col_off, row_off, tile_w, tile_h, core)

    def __len__(self) -> int:
        """Number of tiles (for progress reporting)."""
        cols, rows = self._axes()
        return len(cols) * len(rows)
