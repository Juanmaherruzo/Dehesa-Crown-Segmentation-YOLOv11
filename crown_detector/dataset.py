"""Build a YOLO segmentation dataset from LiDAR-derived crowns and an orthophoto.

Crown polygons delineated on an airborne-LiDAR canopy height model become the
instance labels of image tiles cut from an orthophoto of the same area, so a
segmentation model can be trained without drawing a single crown by hand.

* **Classes** are fixed so that datasets built from different sources can be
  merged: ``holm_oak`` and ``olive`` for tree crowns, and ``shrub`` for patches
  of low vegetation. Shrubs matter because in RGB they look like small crowns:
  a model shown unlabelled shrubs as background learns contradictory examples.
  When a CHM is supplied, shrub patches are its pixels between ``shrub_min_m``
  and the shrub ceiling (by default the tree class's canopy threshold: 2.5 m for
  holm oak, 1.0 m for olive) that are not inside a tree crown.
* **Splits are spatial.** Tiles are grouped into square blocks; the blocks are
  shuffled reproducibly from the seed and dealt to train, validation and test
  until each split holds its share of tiles, so a block never straddles two
  splits and the proportions hold even when there are few blocks.
* **Per-crown classes.** With ``class_field``, each crown takes its class from
  that attribute instead of ``tree_class`` (e.g. olive trees found inside a
  dehesa site). The value ``ignore`` marks a crown that is a tree of neither
  class (a pine, a eucalyptus, a garden tree): it cannot be labelled, and left
  unlabelled it would teach the model to call a tree background, so every tile
  that touches it is left out of the dataset.
* Tiles never overlap; polygons cut by a tile edge are clipped, fragments
  smaller than the minimum area are dropped, and polygons with holes are cut
  into hole-free pieces, because a YOLO polygon has no holes and a shrub patch
  wrapped around a crown would otherwise cover it. A fraction of tiles without
  any label is kept as negative examples.

The output follows the Ultralytics layout (``images/<split>``,
``labels/<split>`` and ``data.yaml``) and carries a ``tiles.csv`` manifest with
the map extent of every tile. ``data.yaml`` has no absolute ``path``, so the
dataset can be zipped and trained elsewhere (e.g. in a hosted notebook).
"""

from __future__ import annotations

import argparse
import csv
import logging
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from numpy.typing import NDArray
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning, WindowError
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine
from rasterio.windows import Window, from_bounds
from shapely.geometry import LineString, Polygon, box, shape
from shapely.ops import split as split_geometry

logger = logging.getLogger(__name__)

CLASSES = ("holm_oak", "olive", "shrub")
"""Class names, in label-index order. Never reorder: merged datasets rely on it."""

TREE_CLASSES = ("holm_oak", "olive")
IGNORE = "ignore"
"""Per-crown class value of a tree that must not appear in any tile."""
SHRUB_CEILING_M = {"holm_oak": 2.5, "olive": 1.0}
"""Default shrub ceiling per tree class: the canopy threshold of the LiDAR
kernels, so that a young tree above it is never labelled as shrub."""
SPLITS = ("train", "val", "test")
_MANIFEST_FIELDS = (
    "stem",
    "split",
    "left",
    "bottom",
    "right",
    "top",
    "resolution",
    "trees",
    "shrubs",
    "source",
)


@dataclass(frozen=True)
class DatasetConfig:
    """Inputs and settings of one dataset build.

    Attributes:
        image_path: RGB orthophoto (GeoTIFF) in a projected CRS.
        crowns_path: Vector file of tree crown polygons.
        output_dir: Dataset root; created, or extended if it already exists.
        tree_class: Class of every crown in ``crowns_path`` (the default when
            ``class_field`` is set: crowns with an empty value take it).
        crowns_layer: Layer of ``crowns_path`` to read (``None``: the first).
        chm_path: Optional canopy height model used to label shrub patches.
        tile_px: Side of each square tile, in pixels.
        resolution: Pixel size of the tiles in metres (``None``: native).
        block_m: Side of the square blocks used for the spatial split.
        split: Train, validation and test fractions.
        seed: Seed of the block-to-split draw.
        min_area_m2: Smallest crown fragment kept as a label.
        shrub_min_area_m2: Smallest shrub patch kept as a label.
        negative_fraction: Share of label-free tiles kept as negatives.
        shrub_min_m: Lowest canopy height counted as shrub.
        shrub_max_m: Height from which vegetation is tree, not shrub
            (``None``: the canopy threshold of the tree class, see
            :data:`SHRUB_CEILING_M`).
        prefix: Prefix of the tile file names (default: the image file stem),
            which keeps tiles from different sources apart in one dataset.
        class_field: Attribute of ``crowns_path`` holding each crown's class
            (one of :data:`TREE_CLASSES` or :data:`IGNORE`); ``None`` gives
            every crown ``tree_class``.
    """

    image_path: Path
    crowns_path: Path
    output_dir: Path
    tree_class: str = "holm_oak"
    crowns_layer: str | None = "crowns"
    chm_path: Path | None = None
    tile_px: int = 640
    resolution: float | None = 0.25
    block_m: float = 400.0
    split: tuple[float, float, float] = (0.7, 0.15, 0.15)
    seed: int = 0
    min_area_m2: float = 1.0
    shrub_min_area_m2: float = 4.0
    negative_fraction: float = 0.1
    shrub_min_m: float = 0.5
    shrub_max_m: float | None = None
    prefix: str | None = None
    class_field: str | None = None

    def __post_init__(self) -> None:
        """Reject settings that cannot produce a sensible dataset."""
        if self.tree_class not in TREE_CLASSES:
            raise ValueError(
                f"tree_class must be one of {TREE_CLASSES}, got {self.tree_class!r}"
            )
        if self.tile_px < 32:
            raise ValueError(f"tile_px must be >= 32, got {self.tile_px}")
        if len(self.split) != 3 or min(self.split) < 0 or sum(self.split) <= 0:
            raise ValueError(
                f"split must be three non-negative fractions: {self.split}"
            )
        if not 0.0 <= self.negative_fraction <= 1.0:
            raise ValueError("negative_fraction must lie in [0, 1]")
        if self.shrub_ceiling_m <= self.shrub_min_m:
            raise ValueError("shrub_max_m must exceed shrub_min_m")

    @property
    def shrub_ceiling_m(self) -> float:
        """Shrub ceiling in metres: explicit, or the tree class default."""
        if self.shrub_max_m is not None:
            return self.shrub_max_m
        return SHRUB_CEILING_M[self.tree_class]


@dataclass(frozen=True)
class Tile:
    """One square tile of the output grid, in map coordinates."""

    row: int
    col: int
    left: float
    top: float
    size_m: float

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(left, bottom, right, top)`` of the tile."""
        return (self.left, self.top - self.size_m, self.left + self.size_m, self.top)


@dataclass(frozen=True)
class BuildReport:
    """Counts of what a build wrote."""

    tiles: dict[str, int]
    instances: dict[str, int]
    skipped_blank: int
    skipped_empty: int
    skipped_ignored: int = 0


class LidarLabelDatasetBuilder:
    """Cut an orthophoto into labelled tiles from LiDAR crowns (and shrubs)."""

    def __init__(self, config: DatasetConfig) -> None:
        """Open nothing yet; store the configuration."""
        self.config = config
        self.prefix = config.prefix or config.image_path.stem

    # -- geometry ----------------------------------------------------------

    def tiles(
        self, bounds: tuple[float, float, float, float], resolution: float
    ) -> Iterator[Tile]:
        """Yield the full, non-overlapping tiles that fit inside ``bounds``."""
        left, bottom, right, top = bounds
        size = self.config.tile_px * resolution
        n_cols = int(np.floor((right - left) / size + 1e-9))
        n_rows = int(np.floor((top - bottom) / size + 1e-9))
        for r in range(n_rows):
            for c in range(n_cols):
                yield Tile(r, c, left + c * size, top - r * size, size)

    def block_of(self, tile: Tile) -> tuple[int, int]:
        """Index of the square split block that contains the tile centre."""
        x0, y0, x1, y1 = tile.bounds
        size = self.config.block_m
        return (
            int(np.floor((x0 + x1) / 2.0 / size)),
            int(np.floor((y0 + y1) / 2.0 / size)),
        )

    def assign_splits(self, tiles: Sequence[Tile]) -> dict[tuple[int, int], str]:
        """Deal whole blocks to the splits until each holds its share of tiles.

        Blocks are shuffled by a draw seeded with the block index and the seed,
        so the order, and therefore the assignment, is reproducible.
        """
        counts = Counter(self.block_of(t) for t in tiles)
        seed = self.config.seed

        def draw(block: tuple[int, int]) -> float:
            key = [seed % 2**32, block[0] % 2**32, block[1] % 2**32]
            return float(np.random.default_rng(key).random())

        weights = np.asarray(self.config.split, dtype=np.float64)
        targets = np.cumsum(weights / weights.sum()) * sum(counts.values())
        assignment: dict[tuple[int, int], str] = {}
        dealt = 0
        for block in sorted(counts, key=draw):
            index = int(np.searchsorted(targets, dealt, side="right"))
            assignment[block] = SPLITS[min(index, len(SPLITS) - 1)]
            dealt += counts[block]
        return assignment

    @staticmethod
    def label_lines(
        polygons: Sequence[Polygon], class_id: int, tile: Tile, tile_px: int
    ) -> list[str]:
        """Encode polygons as YOLO segmentation lines (coordinates in [0, 1])."""
        lines = []
        for poly in polygons:
            xy = np.asarray(poly.exterior.coords)[:-1]
            if len(xy) < 3:
                continue
            u = np.clip((xy[:, 0] - tile.left) / tile.size_m, 0.0, 1.0)
            v = np.clip((tile.top - xy[:, 1]) / tile.size_m, 0.0, 1.0)
            coords = " ".join(f"{a:.6f} {b:.6f}" for a, b in zip(u, v, strict=True))
            lines.append(f"{class_id} {coords}")
        return lines

    @staticmethod
    def without_holes(poly: Polygon) -> list[Polygon]:
        """Cut a polygon into hole-free pieces with vertical lines through holes."""
        if not poly.interiors:
            return [poly]
        x = poly.interiors[0].centroid.x
        _, y0, _, y1 = poly.bounds
        cut = LineString([(x, y0 - 1.0), (x, y1 + 1.0)])
        pieces = [g for g in split_geometry(poly, cut).geoms if isinstance(g, Polygon)]
        if len(pieces) < 2:  # degenerate cut: keep the outline rather than loop
            return [Polygon(poly.exterior)]
        return [
            q for piece in pieces for q in LidarLabelDatasetBuilder.without_holes(piece)
        ]

    def clip_polygons(
        self,
        geoms: gpd.GeoSeries,
        tile: Tile,
        tolerance: float,
        min_area_m2: float | None = None,
    ) -> list[Polygon]:
        """Clip to the tile, explode, remove holes, filter by area and simplify."""
        if geoms.empty:
            return []
        min_area = self.config.min_area_m2 if min_area_m2 is None else min_area_m2
        clipped = shapely.intersection(geoms.to_numpy(), box(*tile.bounds))
        parts = shapely.get_parts(clipped)
        polys = [p for p in parts if isinstance(p, Polygon) and not p.is_empty]
        pieces = [q for p in polys for q in self.without_holes(p)]
        keep = [p for p in pieces if p.area >= min_area]
        return [p.simplify(tolerance, preserve_topology=True) for p in keep]

    def shrub_polygons(
        self, chm: rasterio.io.DatasetReader, crowns: gpd.GeoSeries, tile: Tile
    ) -> list[Polygon]:
        """Shrub patches of the CHM inside the tile, outside every tree crown."""
        cfg = self.config
        heights, transform = self._read_clipped(chm, tile.bounds)
        low = (heights >= cfg.shrub_min_m) & (heights < cfg.shrub_ceiling_m)
        if not crowns.empty and low.any():
            in_crown = rasterize(
                ((g, 1) for g in crowns.to_numpy()),
                out_shape=heights.shape,
                transform=transform,
                fill=0,
                dtype="uint8",
            ).astype(bool)
            low &= ~in_crown
        if not low.any():
            return []
        patches = [
            shape(geom)
            for geom, value in shapes(
                low.astype(np.uint8), mask=low, transform=transform
            )
            if value == 1
        ]
        return self.clip_polygons(
            gpd.GeoSeries(patches),
            tile,
            abs(transform.a) / 2.0,
            min_area_m2=cfg.shrub_min_area_m2,
        )

    @staticmethod
    def _read_clipped(
        src: rasterio.io.DatasetReader, bounds: tuple[float, float, float, float]
    ) -> tuple[NDArray[np.float32], Affine]:
        """Read band 1 over ``bounds``; outside the raster or nodata reads 0."""
        window = (
            from_bounds(*bounds, transform=src.transform)
            .round_offsets()
            .round_lengths()
        )
        out = np.zeros((int(window.height), int(window.width)), dtype=np.float32)
        transform = src.window_transform(window)
        try:
            inside = window.intersection(Window(0, 0, src.width, src.height))
        except WindowError:
            return out, transform
        data = src.read(1, window=inside).astype(np.float32)
        if src.nodata is not None:
            data[data == src.nodata] = 0.0
        r0 = int(inside.row_off - window.row_off)
        c0 = int(inside.col_off - window.col_off)
        out[r0 : r0 + data.shape[0], c0 : c0 + data.shape[1]] = data
        return out, transform

    # -- build -------------------------------------------------------------

    def crown_classes(self, crowns: gpd.GeoDataFrame) -> pd.Series:
        """Class of every crown: ``tree_class`` or the ``class_field`` value.

        Raises:
            ValueError: If the field is missing or holds an unknown class.
        """
        cfg = self.config
        if cfg.class_field is None:
            return pd.Series(cfg.tree_class, index=crowns.index)
        if cfg.class_field not in crowns.columns:
            raise ValueError(f"class_field {cfg.class_field!r} not in the crowns layer")
        values = crowns[cfg.class_field].fillna(cfg.tree_class).astype(str)
        values = pd.Series(values.where(values.str.len() > 0, cfg.tree_class))
        unknown = sorted(set(values) - set(TREE_CLASSES) - {IGNORE})
        if unknown:
            raise ValueError(f"unknown crown classes in {cfg.class_field!r}: {unknown}")
        return values

    def build(self) -> BuildReport:
        """Write the tiles, labels, ``data.yaml`` and manifest.

        Raises:
            FileNotFoundError: If an input file does not exist.
        """
        cfg = self.config
        for path in (cfg.image_path, cfg.crowns_path, cfg.chm_path):
            if path is not None and not path.exists():
                raise FileNotFoundError(f"Input not found: {path}")
        out = cfg.output_dir
        for split in SPLITS:
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)

        tiles_by_split: Counter[str] = Counter()
        instances: Counter[str] = Counter()
        blank = empty = ignored = 0
        rng = np.random.default_rng(cfg.seed)
        shrub_id = CLASSES.index("shrub")
        manifest_rows = []

        with rasterio.open(cfg.image_path) as img:
            crs = img.crs
            resolution = cfg.resolution or abs(img.res[0])
            down = resolution >= abs(img.res[0])
            resampling = Resampling.average if down else Resampling.bilinear
            crowns = gpd.read_file(cfg.crowns_path, layer=cfg.crowns_layer)
            crowns = crowns.to_crs(crs) if crowns.crs else crowns.set_crs(crs)
            crowns = crowns[crowns.geometry.notna() & ~crowns.geometry.is_empty]
            classes = self.crown_classes(crowns).to_numpy()
            index = crowns.sindex
            chm = rasterio.open(cfg.chm_path) if cfg.chm_path else None
            try:
                grid = list(self.tiles(tuple(img.bounds), resolution))
                assignment = self.assign_splits(grid)
                for tile in grid:
                    window = from_bounds(*tile.bounds, transform=img.transform)
                    pixels = img.read(
                        indexes=[1, 2, 3],
                        window=window,
                        out_shape=(3, cfg.tile_px, cfg.tile_px),
                        resampling=resampling,
                    )
                    if self._is_blank(pixels):
                        blank += 1
                        continue
                    hits = np.sort(
                        index.query(box(*tile.bounds), predicate="intersects")
                    )
                    tile_classes = classes[hits]
                    if (tile_classes == IGNORE).any():
                        ignored += 1
                        continue
                    tile_crowns = crowns.geometry.iloc[hits]
                    lines: list[str] = []
                    counts: Counter[str] = Counter()
                    for name in TREE_CLASSES:
                        own = tile_crowns[tile_classes == name]
                        polys = self.clip_polygons(own, tile, resolution / 2.0)
                        counts[name] = len(polys)
                        lines += self.label_lines(
                            polys, CLASSES.index(name), tile, cfg.tile_px
                        )
                    shrubs = self.shrub_polygons(chm, tile_crowns, tile) if chm else []
                    lines += self.label_lines(shrubs, shrub_id, tile, cfg.tile_px)
                    if not lines and rng.random() >= cfg.negative_fraction:
                        empty += 1
                        continue
                    split = assignment[self.block_of(tile)]
                    stem = f"{self.prefix}_r{tile.row:04d}_c{tile.col:04d}"
                    self._write_png(out / "images" / split / f"{stem}.png", pixels)
                    (out / "labels" / split / f"{stem}.txt").write_text(
                        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                    )
                    tiles_by_split[split] += 1
                    instances.update(counts)
                    instances["shrub"] += len(shrubs)
                    manifest_rows.append(
                        {
                            "stem": stem,
                            "split": split,
                            "left": f"{tile.bounds[0]:.3f}",
                            "bottom": f"{tile.bounds[1]:.3f}",
                            "right": f"{tile.bounds[2]:.3f}",
                            "top": f"{tile.bounds[3]:.3f}",
                            "resolution": f"{resolution:.4f}",
                            "trees": sum(counts.values()),
                            "shrubs": len(shrubs),
                            "source": cfg.image_path.name,
                        }
                    )
            finally:
                if chm is not None:
                    chm.close()

        self._write_data_yaml(out)
        self._append_manifest(out / "tiles.csv", manifest_rows)
        report = BuildReport(
            tiles={s: tiles_by_split[s] for s in SPLITS},
            instances={c: instances[c] for c in CLASSES},
            skipped_blank=blank,
            skipped_empty=empty,
            skipped_ignored=ignored,
        )
        logger.info(
            "Tiles %s | instances %s | skipped %d blank, %d without labels, "
            "%d with an ignored tree",
            report.tiles,
            report.instances,
            blank,
            empty,
            ignored,
        )
        return report

    @staticmethod
    def _is_blank(pixels: NDArray[np.uint8]) -> bool:
        """True when over half the tile is fill (black) or blank (white)."""
        fill = (pixels.max(axis=0) == 0) | (pixels.min(axis=0) >= 250)
        return bool(fill.mean() > 0.5)

    @staticmethod
    def _write_png(path: Path, pixels: NDArray[np.uint8]) -> None:
        _, height, width = pixels.shape
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(
                path,
                "w",
                driver="PNG",
                width=width,
                height=height,
                count=3,
                dtype="uint8",
            ) as dst:
                dst.write(pixels)

    @staticmethod
    def _write_data_yaml(out: Path) -> None:
        """Write ``data.yaml`` with paths relative to the dataset root."""
        names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
        text = (
            "# Instance segmentation of tree crowns, labelled from airborne LiDAR.\n"
            "# Paths are relative to this file, so the folder can be moved as is.\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            f"names:\n{names}\n"
        )
        (out / "data.yaml").write_text(text, encoding="utf-8")

    @staticmethod
    def _append_manifest(path: Path, rows: list[dict[str, object]]) -> None:
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_MANIFEST_FIELDS)
            if new:
                writer.writeheader()
            writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``crown-dataset`` command."""
    parser = argparse.ArgumentParser(
        prog="crown-dataset",
        description=(
            "Build a YOLO segmentation dataset from LiDAR crown polygons and an "
            "orthophoto (optionally labelling shrubs from the CHM)."
        ),
    )
    parser.add_argument("--image", type=Path, required=True, help="RGB orthophoto")
    parser.add_argument("--crowns", type=Path, required=True, help="Crown polygons")
    parser.add_argument("--crowns-layer", default="crowns", help="Layer name")
    parser.add_argument("--chm", type=Path, default=None, help="CHM for shrubs")
    parser.add_argument("--output", type=Path, required=True, help="Dataset root")
    parser.add_argument("--tree-class", choices=TREE_CLASSES, default="holm_oak")
    parser.add_argument("--tile-px", type=int, default=640)
    parser.add_argument("--resolution", type=float, default=0.25)
    parser.add_argument("--block-m", type=float, default=400.0)
    parser.add_argument(
        "--split", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar="F"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--negatives", type=float, default=0.1)
    parser.add_argument("--prefix", default=None)
    parser.add_argument(
        "--class-field",
        default=None,
        help="Crown attribute with each crown's class (holm_oak, olive, ignore)",
    )
    parser.add_argument("--shrub-min-m", type=float, default=0.5)
    parser.add_argument(
        "--shrub-max-m",
        type=float,
        default=None,
        help="Shrub ceiling (default: 2.5 m for holm_oak, 1.0 m for olive)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        cfg = DatasetConfig(
            image_path=args.image,
            crowns_path=args.crowns,
            output_dir=args.output,
            tree_class=args.tree_class,
            crowns_layer=args.crowns_layer or None,
            chm_path=args.chm,
            tile_px=args.tile_px,
            resolution=args.resolution,
            block_m=args.block_m,
            split=tuple(args.split),
            seed=args.seed,
            negative_fraction=args.negatives,
            prefix=args.prefix,
            class_field=args.class_field,
            shrub_min_m=args.shrub_min_m,
            shrub_max_m=args.shrub_max_m,
        )
        LidarLabelDatasetBuilder(cfg).build()
    except (OSError, ValueError) as exc:
        logger.error("Error: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
