"""Dasometric statistics and GeoPackage export for detected crowns."""

import logging
from pathlib import Path
from typing import cast

import geopandas as gpd
import pandas as pd

logger = logging.getLogger(__name__)

NON_TREE_CLASSES = frozenset({"shrub"})
"""Class names that are vegetation but not trees: exported, never counted."""

# Dedicated stdout logger for the human-readable inventory summary.
report = logging.getLogger("crown_detector.report")
if not report.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    report.addHandler(_handler)
    report.setLevel(logging.INFO)
    report.propagate = False


def tree_mask(gdf: gpd.GeoDataFrame) -> pd.Series:
    """Boolean mask of the rows that are trees (not shrubs or other cover).

    A frame without a ``class_name`` column comes from a single-class crown
    model, and every row is a tree.
    """
    if "class_name" not in gdf.columns:
        return pd.Series(True, index=gdf.index)
    mask: pd.Series = ~gdf["class_name"].isin(NON_TREE_CLASSES)
    return mask


class InventoryReporter:
    """Compute forest statistics and export the crown inventory to GeoPackage.

    Stem counts, density, canopy cover and diameter statistics use tree classes
    only; shrub detections of a multi-class model are exported with their class
    but left out of every figure.
    """

    @staticmethod
    def compute_statistics(
        gdf: gpd.GeoDataFrame,
        raster_meta: dict[str, object],
        output_path: Path,
    ) -> gpd.GeoDataFrame:
        """Add ID and centroid columns, log the inventory summary and export."""
        if len(gdf) == 0:
            logger.warning("Empty GeoDataFrame - nothing to report.")
            return gdf

        gdf = gdf.copy().reset_index(drop=True)
        gdf["id"] = range(1, len(gdf) + 1)
        centroids = gdf.geometry.centroid
        gdf["coord_x"] = centroids.x.round(2)
        gdf["coord_y"] = centroids.y.round(2)

        total_area_ha = cast(float, raster_meta["total_area_ha"])
        res_m = cast(float, raster_meta["res_m"])
        trees = gdf[tree_mask(gdf)]
        diameters = trees["crown_diam_m"]
        canopy_cover = trees["area_sqm"].sum() / (total_area_ha * 10_000) * 100
        density = len(trees) / total_area_ha

        report.info("\n%s", "=" * 50)
        report.info("       FOREST INVENTORY STATISTICS")
        report.info("=" * 50)
        report.info("  GSD                  : %.2f cm/px", res_m * 100)
        report.info("  Valid area analyzed  : %.4f ha", total_area_ha)
        report.info("  Detected stems       : %d trees", len(trees))
        if len(trees) < len(gdf):
            report.info(
                "  Non-tree detections  : %d (not counted)", len(gdf) - len(trees)
            )
        report.info("  Density              : %.2f stems/ha", density)
        report.info("  Canopy Cover (FCC)   : %.2f %%", canopy_cover)

        # Coverage is part of the result: a stem count from a run that dropped
        # tiles is a lower bound, and the summary has to say so.
        n_tiles = cast(int, raster_meta.get("n_tiles", 0))
        tiles_failed = cast(int, raster_meta.get("tiles_failed", 0))
        if n_tiles:
            report.info(
                "  Tiles processed      : %d/%d (%.2f %% complete)",
                n_tiles - tiles_failed,
                n_tiles,
                100.0 * (n_tiles - tiles_failed) / n_tiles,
            )
        if tiles_failed:
            report.info("-" * 50)
            report.info(
                "  WARNING: %d tiles failed. The counts above are a LOWER BOUND;",
                tiles_failed,
            )
            report.info("  crowns inside those tiles are missing from this inventory.")
        report.info("-" * 50)
        report.info("  Mean crown diameter  : %.2f m", diameters.mean())
        report.info("  Std deviation (diam) : %.2f m", diameters.std())
        report.info("  Min diameter         : %.2f m", diameters.min())
        report.info("  Max diameter         : %.2f m", diameters.max())
        report.info("  Median diameter      : %.2f m", diameters.median())
        report.info("=" * 50)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cols = ["id", "area_sqm", "crown_diam_m", "coord_x", "coord_y"]
        cols += [c for c in ("class_id", "class_name", "confidence") if c in gdf]
        cols.append("geometry")
        gdf[cols].to_file(str(output_path), driver="GPKG")
        logger.info("GeoPackage exported: %s", output_path.name)
        return gdf
