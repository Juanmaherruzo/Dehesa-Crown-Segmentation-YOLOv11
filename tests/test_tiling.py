"""Tests for the overlapping tile windows and their partitioning cores."""

import numpy as np
import pytest

from crown_detector.tiling import TilingSampler, axis_offsets, core_bounds


def test_overlap_must_be_smaller_than_tile_size() -> None:
    with pytest.raises(ValueError, match="must be less than tile_size"):
        TilingSampler(1000, 1000, tile_size=100, overlap=100)


def test_negative_overlap_is_rejected() -> None:
    with pytest.raises(ValueError, match="overlap must be >= 0"):
        TilingSampler(1000, 1000, tile_size=100, overlap=-1)


def test_last_tile_is_shifted_inside_not_clipped() -> None:
    # stride 80: starts 0, 80, then the last one flush with the 250 px edge
    assert axis_offsets(250, 100, 80) == [0, 80, 150]
    assert axis_offsets(100, 100, 80) == [0]
    tiles = list(TilingSampler(250, 250, tile_size=100, overlap=20))
    assert len(tiles) == 9
    assert all(t.width == t.height == 100 for t in tiles)
    assert max(t.col_off + t.width for t in tiles) == 250


@pytest.mark.parametrize(
    ("width", "height", "tile", "overlap"),
    [
        (250, 250, 100, 20),
        (1000, 700, 640, 100),
        (2000, 1999, 640, 100),
        (64, 90, 640, 100),
    ],
)
def test_cores_partition_the_raster(
    width: int, height: int, tile: int, overlap: int
) -> None:
    """Every pixel belongs to exactly one core, and every core to its tile."""
    owners = np.zeros((height, width), dtype=np.int32)
    for t in TilingSampler(width, height, tile_size=tile, overlap=overlap):
        c = t.core
        owners[c.row0 : c.row1, c.col0 : c.col1] += 1
        assert t.col_off <= c.col0 < c.col1 <= t.col_off + t.width
        assert t.row_off <= c.row0 < c.row1 <= t.row_off + t.height
    assert (owners == 1).all()


def test_core_edge_keeps_half_the_overlap_from_inner_tile_edges() -> None:
    """A crown narrower than the overlap lies whole in the tile that owns it."""
    tile, overlap, width = 640, 100, 3000
    offsets = axis_offsets(width, tile, tile - overlap)
    bounds = core_bounds(offsets, tile, width)
    for i, off in enumerate(offsets):
        if i > 0:
            assert bounds[i] - off >= overlap // 2
        if i < len(offsets) - 1:
            assert off + tile - bounds[i + 1] >= overlap // 2


def test_small_raster_gives_one_tile_and_tiny_raster_none() -> None:
    tiles = list(TilingSampler(64, 90, tile_size=640, overlap=100))
    assert [(t.width, t.height) for t in tiles] == [(64, 90)]
    assert list(TilingSampler(20, 900, tile_size=640, overlap=100)) == []
    assert len(TilingSampler(20, 900, tile_size=640, overlap=100)) == 0


def test_len_matches_iteration() -> None:
    sampler = TilingSampler(2000, 1500, tile_size=640, overlap=100)
    assert len(sampler) == len(list(sampler))
