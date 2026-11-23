"""Evaluate detected crowns against an airborne-LiDAR tree inventory.

The reference is the ``trees`` / ``crowns`` GeoPackage written by the LiDAR
pipeline (``carbon-stock``): one point per tree at its crown centroid, with the
crown diameter, and the crown polygons. The predictions are the crowns written
by ``crown-detect``.

* **Evaluation area.** Only the tiles of one split of the dataset manifest
  (``tiles.csv``, by default the ``test`` split) are scored, so a model is
  judged on ground it never saw in training. Without a manifest the whole
  extent of the reference is used and the report says it is not independent.
* **Detection.** Predicted crown centroids are paired one-to-one with
  reference crown centroids no farther apart than ``max_distance_m``, closest
  pairs first (greedy matching, deterministic). Pairing runs on everything
  within ``max_distance_m`` of the area, so a tree on the area edge is still
  paired with its prediction just outside; a prediction then counts towards
  precision, and a reference tree towards recall, only if its own centroid lies
  inside the area.
* **Crowns.** Over the matched pairs: RMSE and bias of the equivalent-circle
  crown diameter and mean IoU of the polygons. Recall is also broken down by
  reference crown diameter, because small crowns are where image models fail.
* **Counts and cover per unit.** Units are the parcels clipped to the area
  (when parcels are given) or the manifest tiles. In each unit the stem count
  and the canopy cover (FCC: union of crown polygons over unit area) of the
  predictions are compared with those of the reference.

Shrub detections of a multi-class model are excluded before anything is
scored (see :data:`crown_detector.reporter.NON_TREE_CLASSES`).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy.typing import NDArray
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from crown_detector import __version__
from crown_detector.reporter import tree_mask

logger = logging.getLogger(__name__)

# Dedicated stdout logger for the human-readable summary.
report = logging.getLogger("crown_detector.evaluate.report")
if not report.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    report.addHandler(_handler)
    report.setLevel(logging.INFO)
    report.propagate = False

DIAMETER_BINS_M = (0.0, 3.0, 6.0, 10.0, math.inf)
"""Edges of the reference crown-diameter classes used to stratify recall."""


@dataclass(frozen=True)
class EvaluationConfig:
    """Inputs and settings of one evaluation.

    Attributes:
        predictions_path: Crowns written by ``crown-detect``.
        reference_path: LiDAR inventory with ``trees`` and ``crowns`` layers.
        output_dir: Where ``metrics.json``, ``units.csv`` and ``matches.gpkg``
            are written.
        tiles_path: Dataset manifest (``tiles.csv``); ``None`` scores the
            whole extent of the reference.
        split: Split of the manifest that defines the evaluation area.
        source: Keep only manifest tiles cut from this image file name
            (needed when one dataset holds several sites).
        parcels_path: Optional parcels; when given they are the count and
            cover units, otherwise the manifest tiles are.
        parcel_id_field: Identifier column of ``parcels_path``.
        predictions_layer: Layer of ``predictions_path`` (``None``: the first).
        reference_points_layer: Point layer of the reference.
        reference_crowns_layer: Crown polygon layer of the reference.
        max_distance_m: Largest centroid distance of a matched pair.
        min_unit_area_ha: Smaller clipped units are dropped from the per-unit
            figures (a sliver of parcel has a meaningless cover).
        min_confidence: Drop predictions scored below this (needs a
            ``confidence`` column). Detecting once at a low threshold and
            sweeping this on the validation split chooses the operating point
            without touching the test split.
        label: Free text stored in the report (e.g. the model name).
        reference_class_field: When set, the reference is a crown layer with
            a class column (e.g. ``crowns_clean.gpkg``, column ``label``):
            the points are the crown centroids, crowns labelled
            ``ignore_label`` are dropped and so is every prediction centred
            inside them (that ground was never labelled), and matched pairs
            give a class confusion table.
        ignore_label: Class value of the crowns and zones left out.
    """

    predictions_path: Path
    reference_path: Path
    output_dir: Path
    tiles_path: Path | None = None
    split: str = "test"
    source: str | None = None
    parcels_path: Path | None = None
    parcel_id_field: str = "parcel_id"
    predictions_layer: str | None = None
    reference_points_layer: str = "trees"
    reference_crowns_layer: str = "crowns"
    max_distance_m: float = 2.0
    min_unit_area_ha: float = 0.5
    min_confidence: float = 0.0
    label: str = ""
    reference_class_field: str | None = None
    ignore_label: str = "ignore"

    def __post_init__(self) -> None:
        """Reject settings that cannot produce a sensible evaluation."""
        if self.max_distance_m <= 0:
            raise ValueError("max_distance_m must be positive")
        if self.min_unit_area_ha < 0:
            raise ValueError("min_unit_area_ha must be non-negative")


@dataclass(frozen=True)
class Matching:
    """One-to-one pairing of predictions and references.

    ``pred_to_ref[i]`` is the reference index paired with prediction ``i``
    (``-1``: unpaired) and ``distance[i]`` the centroid distance of the pair
    (``nan`` when unpaired); ``ref_to_pred`` is the inverse map.
    """

    pred_to_ref: NDArray[np.int64]
    ref_to_pred: NDArray[np.int64]
    distance: NDArray[np.float64]


@dataclass
class EvaluationReport:
    """Everything one evaluation measured, ready to be written as JSON."""

    detection: dict[str, Any]
    recall_by_diameter: list[dict[str, Any]]
    crowns: dict[str, Any]
    units: dict[str, Any]
    offset: dict[str, Any]
    area_ha: float
    independent: bool
    provenance: dict[str, Any] = field(default_factory=dict)
    classes: dict[str, Any] = field(default_factory=dict)


def match_points(
    pred_xy: NDArray[np.float64],
    ref_xy: NDArray[np.float64],
    max_distance: float,
) -> Matching:
    """Pair points one-to-one, closest pairs first, within ``max_distance``.

    Candidate pairs come from a spatial index, so the cost grows with the
    number of nearby pairs, not with the product of both set sizes. Ties in
    distance are broken by prediction then reference index, which makes the
    result independent of the platform's sort.
    """
    n_pred, n_ref = len(pred_xy), len(ref_xy)
    pred_to_ref = np.full(n_pred, -1, dtype=np.int64)
    ref_to_pred = np.full(n_ref, -1, dtype=np.int64)
    distance = np.full(n_pred, np.nan, dtype=np.float64)
    if n_pred == 0 or n_ref == 0:
        return Matching(pred_to_ref, ref_to_pred, distance)

    tree = shapely.STRtree(shapely.points(ref_xy))
    pi, ri = tree.query(
        shapely.points(pred_xy), predicate="dwithin", distance=max_distance
    )
    d = np.hypot(pred_xy[pi, 0] - ref_xy[ri, 0], pred_xy[pi, 1] - ref_xy[ri, 1])
    for k in np.lexsort((ri, pi, d)):
        p, r = int(pi[k]), int(ri[k])
        if pred_to_ref[p] < 0 and ref_to_pred[r] < 0:
            pred_to_ref[p] = r
            ref_to_pred[r] = p
            distance[p] = d[k]
    return Matching(pred_to_ref, ref_to_pred, distance)


def systematic_offset(
    pred_xy: NDArray[np.float64],
    ref_xy: NDArray[np.float64],
    search_distance: float,
) -> dict[str, Any]:
    """Median displacement of predictions from their nearest reference tree.

    A consistent shift means something other than detection skill is at
    work: a misregistered orthophoto, or a model that segments each crown
    together with its shadow (which moves the centroid away from the sun).
    The median of the nearest-neighbour offsets within ``search_distance`` is
    robust to the unrelated pairs that a wide search also picks up.
    """
    if len(pred_xy) == 0 or len(ref_xy) == 0:
        return {"dx_m": None, "dy_m": None, "pairs": 0}
    tree = shapely.STRtree(shapely.points(ref_xy))
    pi, ri = tree.query_nearest(
        shapely.points(pred_xy), max_distance=search_distance, all_matches=False
    )
    if len(pi) == 0:
        return {"dx_m": None, "dy_m": None, "pairs": 0}
    delta = pred_xy[pi] - ref_xy[ri]
    dx, dy = np.median(delta, axis=0)
    return {
        "dx_m": _round(float(dx), 3),
        "dy_m": _round(float(dy), 3),
        "magnitude_m": _round(float(np.hypot(dx, dy)), 3),
        "pairs": len(pi),
        "search_distance_m": search_distance,
    }


def equivalent_diameter(area: NDArray[np.float64]) -> NDArray[np.float64]:
    """Diameter of the circle with the given area."""
    result: NDArray[np.float64] = 2.0 * np.sqrt(np.asarray(area) / np.pi)
    return result


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _round(value: float | None, ndigits: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), ndigits)


class CrownEvaluator:
    """Score crown detections against a LiDAR reference (see module docs)."""

    def __init__(self, config: EvaluationConfig) -> None:
        """Store the configuration; nothing is read until :meth:`run`."""
        self.config = config

    # -- inputs -------------------------------------------------------------

    def load_area(
        self, reference_bounds: tuple[float, float, float, float]
    ) -> tuple[BaseGeometry, gpd.GeoDataFrame]:
        """Evaluation area and its tiles, from the manifest or the reference.

        Returns:
            The area as one geometry, and a frame of its tiles (``tile`` id and
            box geometry) that serve as units when no parcels are given.
        """
        cfg = self.config
        if cfg.tiles_path is None:
            logger.warning(
                "No tile manifest: scoring the whole reference extent. The "
                "figures are NOT independent of the training data."
            )
            geom = box(*reference_bounds)
            return geom, gpd.GeoDataFrame({"tile": ["all"], "geometry": [geom]})

        with cfg.tiles_path.open(newline="", encoding="utf-8") as fh:
            rows = [
                row
                for row in csv.DictReader(fh)
                if row["split"] == cfg.split
                and (cfg.source is None or row["source"] == cfg.source)
            ]
        if not rows:
            raise ValueError(
                f"No tiles of split {cfg.split!r}"
                + (f" and source {cfg.source!r}" if cfg.source else "")
                + f" in {cfg.tiles_path}"
            )
        tiles = gpd.GeoDataFrame(
            {
                "tile": [row["stem"] for row in rows],
                "geometry": [
                    box(
                        float(row["left"]),
                        float(row["bottom"]),
                        float(row["right"]),
                        float(row["top"]),
                    )
                    for row in rows
                ],
            }
        )
        return shapely.union_all(tiles.geometry.to_numpy()), tiles

    def load_predictions(self) -> gpd.GeoDataFrame:
        """Predicted crowns of tree classes only."""
        gdf = gpd.read_file(
            self.config.predictions_path, layer=self.config.predictions_layer
        )
        keep = tree_mask(gdf)
        threshold = self.config.min_confidence
        if threshold > 0:
            if "confidence" not in gdf.columns:
                raise ValueError("min_confidence needs a 'confidence' column")
            keep &= gdf["confidence"] >= threshold
        trees = gdf[keep].reset_index(drop=True)
        if len(trees) < len(gdf):
            logger.info(
                "Ignoring %d non-tree detections (e.g. shrub).", len(gdf) - len(trees)
            )
        return trees

    def load_reference(
        self,
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, BaseGeometry | None]:
        """Reference points and crowns, and the ground left out (if any).

        Returns:
            Points with ``tree_id`` and ``crown_d_m`` (and ``ref_class`` for a
            classed reference), crowns with ``tree_id``, and the union of the
            ignored crowns and zones, or ``None``.
        """
        cfg = self.config
        if cfg.reference_class_field is None:
            ref = gpd.read_file(cfg.reference_path, layer=cfg.reference_points_layer)
            crowns = gpd.read_file(
                cfg.reference_path, layer=cfg.reference_crowns_layer
            ).to_crs(ref.crs)
            return ref, crowns, None
        crowns = gpd.read_file(cfg.reference_path, layer=cfg.reference_crowns_layer)
        if cfg.reference_class_field not in crowns.columns:
            raise ValueError(
                f"Column {cfg.reference_class_field!r} not in {cfg.reference_path}"
            )
        label = crowns[cfg.reference_class_field].astype(str).to_numpy()
        ignored = crowns.geometry.to_numpy()[label == cfg.ignore_label]
        kept = crowns[label != cfg.ignore_label].reset_index(drop=True)
        ids = np.arange(1, len(kept) + 1, dtype=np.int64)
        classes = label[label != cfg.ignore_label]
        points = gpd.GeoDataFrame(
            {
                "tree_id": ids,
                "crown_d_m": equivalent_diameter(kept.geometry.area.to_numpy()),
                "ref_class": classes,
            },
            geometry=kept.geometry.centroid,
            crs=crowns.crs,
        )
        crown_layer = gpd.GeoDataFrame(
            {"tree_id": ids, "ref_class": classes},
            geometry=kept.geometry.to_numpy(),
            crs=crowns.crs,
        )
        mask = shapely.union_all(ignored) if len(ignored) else None
        logger.info(
            "Reference: %d crowns, %d ignored crowns/zones left out",
            len(kept),
            len(ignored),
        )
        return points, crown_layer, mask

    @staticmethod
    def class_confusion(
        matching: Matching,
        pred_in: NDArray[np.bool_],
        pred_classes: NDArray[Any] | None,
        ref_classes: NDArray[Any] | None,
    ) -> dict[str, Any]:
        """Reference class against predicted class over matched pairs."""
        if pred_classes is None or ref_classes is None:
            return {}
        pairs = (matching.pred_to_ref >= 0) & pred_in
        if not pairs.any():
            return {"matched": 0}
        ref_of = ref_classes[matching.pred_to_ref[pairs]]
        pred_of = pred_classes[pairs]
        table = pd.crosstab(
            pd.Series(ref_of, name="reference"), pd.Series(pred_of, name="predicted")
        )
        return {
            "matched": int(pairs.sum()),
            "agreement": round(float(np.mean(ref_of == pred_of)), 4),
            "confusion": {
                str(r): {str(c): int(v) for c, v in row.items()}
                for r, row in table.iterrows()
            },
        }

    # -- metrics ------------------------------------------------------------

    @staticmethod
    def detection_metrics(
        matching: Matching, pred_in: NDArray[np.bool_], ref_in: NDArray[np.bool_]
    ) -> dict[str, Any]:
        """Precision, recall and F1 of the predictions inside the area."""
        n_pred = int(pred_in.sum())
        n_ref = int(ref_in.sum())
        tp_pred = int((pred_in & (matching.pred_to_ref >= 0)).sum())
        tp_ref = int((ref_in & (matching.ref_to_pred >= 0)).sum())
        precision = _ratio(tp_pred, n_pred)
        recall = _ratio(tp_ref, n_ref)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else None
        )
        return {
            "predictions": n_pred,
            "references": n_ref,
            "true_positives": tp_ref,
            "false_positives": n_pred - tp_pred,
            "false_negatives": n_ref - tp_ref,
            "precision": _round(precision),
            "recall": _round(recall),
            "f1": _round(f1),
        }

    @staticmethod
    def recall_by_diameter(
        matching: Matching, ref_in: NDArray[np.bool_], ref_d: NDArray[np.float64]
    ) -> list[dict[str, Any]]:
        """Recall per reference crown-diameter class."""
        rows: list[dict[str, Any]] = []
        for lo, hi in pairwise(DIAMETER_BINS_M):
            sel = ref_in & (ref_d >= lo) & (ref_d < hi)
            n = int(sel.sum())
            hit = int((sel & (matching.ref_to_pred >= 0)).sum())
            rows.append(
                {
                    "diameter_m": (
                        f"{lo:g}-{hi:g}" if math.isfinite(hi) else f">={lo:g}"
                    ),
                    "references": n,
                    "detected": hit,
                    "recall": _round(_ratio(hit, n)),
                }
            )
        return rows

    @staticmethod
    def crown_metrics(
        matching: Matching,
        ref_in: NDArray[np.bool_],
        pred_geoms: NDArray[Any],
        pred_d: NDArray[np.float64],
        ref_d: NDArray[np.float64],
        ref_crowns: NDArray[Any],
    ) -> dict[str, Any]:
        """Diameter error and polygon IoU over the matched pairs in the area.

        ``ref_crowns`` holds each reference tree's polygon or ``None`` (a
        reference tree may have no delineated crown); such pairs count for the
        diameter but not for the IoU.
        """
        refs = np.flatnonzero(ref_in & (matching.ref_to_pred >= 0))
        preds = matching.ref_to_pred[refs]
        if len(refs) == 0:
            return {"pairs": 0}
        err = pred_d[preds] - ref_d[refs]
        mean_ref = float(ref_d[refs].mean())
        rmse = float(np.sqrt(np.mean(err**2)))

        crowns = ref_crowns[refs]
        has_crown = ~shapely.is_missing(crowns)
        a, b = pred_geoms[preds][has_crown], crowns[has_crown]
        union = shapely.area(shapely.union(a, b))
        inter = shapely.area(shapely.intersection(a, b))
        ious = np.divide(inter, union, out=np.zeros_like(union), where=union > 0)
        return {
            "pairs": len(refs),
            "centroid_distance_mean_m": _round(
                float(np.mean(matching.distance[preds])), 3
            ),
            "diameter_rmse_m": _round(rmse, 3),
            "diameter_rmse_pct": _round(100 * rmse / mean_ref, 2),
            "diameter_bias_m": _round(float(err.mean()), 3),
            "reference_diameter_mean_m": _round(mean_ref, 3),
            "iou_pairs": int(has_crown.sum()),
            "iou_mean": _round(float(ious.mean())) if len(ious) else None,
            "iou_median": _round(float(np.median(ious))) if len(ious) else None,
        }

    @staticmethod
    def unit_table(
        units: gpd.GeoDataFrame,
        pred_points: NDArray[Any],
        ref_points: NDArray[Any],
        pred_geoms: NDArray[Any],
        ref_geoms: NDArray[Any],
    ) -> pd.DataFrame:
        """Stem count and canopy cover of predictions and reference per unit."""
        pred_tree = shapely.STRtree(pred_geoms)
        ref_tree = shapely.STRtree(ref_geoms)
        pred_pt_tree = shapely.STRtree(pred_points)
        ref_pt_tree = shapely.STRtree(ref_points)

        def cover(geom: BaseGeometry, index: Any, geoms: NDArray[Any]) -> float:
            hits = index.query(geom, predicate="intersects")
            if len(hits) == 0:
                return 0.0
            merged = shapely.union_all(geoms[hits])
            return float(shapely.area(shapely.intersection(merged, geom)))

        rows = []
        for unit_id, geom in zip(units["unit"], units.geometry, strict=True):
            area = float(geom.area)
            rows.append(
                {
                    "unit": unit_id,
                    "area_ha": area / 10_000,
                    "ref_trees": len(ref_pt_tree.query(geom, predicate="covers")),
                    "pred_trees": len(pred_pt_tree.query(geom, predicate="covers")),
                    "ref_fcc_pct": 100 * cover(geom, ref_tree, ref_geoms) / area,
                    "pred_fcc_pct": 100 * cover(geom, pred_tree, pred_geoms) / area,
                }
            )
        table = pd.DataFrame(rows)
        if len(table):
            table["count_error_pct"] = np.where(
                table["ref_trees"] > 0,
                100
                * (table["pred_trees"] - table["ref_trees"])
                / table["ref_trees"].where(table["ref_trees"] > 0, 1),
                np.nan,
            )
            table["fcc_error_pts"] = table["pred_fcc_pct"] - table["ref_fcc_pct"]
        return table

    @staticmethod
    def unit_summary(table: pd.DataFrame, kind: str) -> dict[str, Any]:
        """Aggregate count and cover errors over the units."""
        if len(table) == 0:
            return {"kind": kind, "n": 0}
        ref_total = int(table["ref_trees"].sum())
        pred_total = int(table["pred_trees"].sum())
        count_err = table["count_error_pct"].dropna()
        fcc_err = table["fcc_error_pts"]
        return {
            "kind": kind,
            "n": len(table),
            "area_ha": _round(float(table["area_ha"].sum()), 3),
            "ref_trees": ref_total,
            "pred_trees": pred_total,
            "total_count_error_pct": _round(
                _ratio(100 * (pred_total - ref_total), ref_total), 2
            ),
            "count_mae_pct": _round(float(count_err.abs().mean()), 2),
            "count_bias_pct": _round(float(count_err.mean()), 2),
            "fcc_mae_pts": _round(float(fcc_err.abs().mean()), 2),
            "fcc_bias_pts": _round(float(fcc_err.mean()), 2),
            "fcc_rmse_pts": _round(float(np.sqrt(np.mean(fcc_err**2))), 2),
        }

    # -- pipeline -----------------------------------------------------------

    def build_units(
        self, area: BaseGeometry, tiles: gpd.GeoDataFrame, crs: Any
    ) -> tuple[gpd.GeoDataFrame, str]:
        """Parcels clipped to the area, or the area's tiles, as scoring units."""
        cfg = self.config
        if cfg.parcels_path is None:
            units = tiles.rename(columns={"tile": "unit"}).set_crs(
                crs, allow_override=True
            )
            return units, "tile"
        parcels = gpd.read_file(cfg.parcels_path).to_crs(crs)
        clipped = shapely.intersection(parcels.geometry.to_numpy(), area)
        units = gpd.GeoDataFrame(
            {"unit": parcels[cfg.parcel_id_field].astype(str), "geometry": clipped},
            crs=crs,
        )
        keep = units.geometry.area >= cfg.min_unit_area_ha * 10_000
        return units[keep].reset_index(drop=True), "parcel"

    def run(self) -> EvaluationReport:
        """Score the predictions and write the report files."""
        cfg = self.config
        ref, ref_crowns, ignored = self.load_reference()
        pred = self.load_predictions().to_crs(ref.crs)
        if ignored is not None:
            centred = shapely.within(pred.geometry.centroid.to_numpy(), ignored)
            pred = pred[~np.asarray(centred)].reset_index(drop=True)
        area, tiles = self.load_area(tuple(ref.total_bounds))

        # Everything within reach of the area takes part in the matching.
        reach = area.buffer(cfg.max_distance_m)
        pred_centroids = pred.geometry.centroid
        pred = pred[pred_centroids.intersects(reach)].reset_index(drop=True)
        pred_centroids = pred.geometry.centroid
        ref = ref[ref.geometry.intersects(reach)].reset_index(drop=True)

        pred_xy = np.column_stack([pred_centroids.x, pred_centroids.y])
        ref_xy = np.column_stack([ref.geometry.x, ref.geometry.y])
        matching = match_points(pred_xy, ref_xy, cfg.max_distance_m)

        shapely.prepare(area)
        # covers, not contains: a tree on the edge of the area belongs to it.
        pred_in = np.asarray(shapely.covers(area, pred_centroids.to_numpy()))
        ref_in = np.asarray(shapely.covers(area, ref.geometry.to_numpy()))
        pred_geoms = pred.geometry.to_numpy()
        pred_d = equivalent_diameter(shapely.area(pred_geoms))
        ref_d = ref["crown_d_m"].to_numpy(dtype=np.float64)
        crown_by_id = dict(
            zip(ref_crowns["tree_id"], ref_crowns.geometry.to_numpy(), strict=True)
        )
        ref_poly = np.array([crown_by_id.get(t) for t in ref["tree_id"]], dtype=object)

        units, kind = self.build_units(area, tiles, ref.crs)
        table = self.unit_table(
            units,
            pred_centroids.to_numpy(),
            ref.geometry.to_numpy(),
            pred_geoms,
            ref_crowns.geometry.to_numpy(),
        )
        result = EvaluationReport(
            detection=self.detection_metrics(matching, pred_in, ref_in),
            recall_by_diameter=self.recall_by_diameter(matching, ref_in, ref_d),
            crowns=self.crown_metrics(
                matching, ref_in, pred_geoms, pred_d, ref_d, ref_poly
            ),
            units=self.unit_summary(table, kind),
            offset=systematic_offset(pred_xy[pred_in], ref_xy, 3 * cfg.max_distance_m),
            area_ha=round(float(area.area) / 10_000, 3),
            independent=cfg.tiles_path is not None,
            classes=self.class_confusion(
                matching,
                pred_in,
                (
                    pred["class_name"].astype(str).to_numpy()
                    if "class_name" in pred.columns
                    else None
                ),
                (
                    ref["ref_class"].astype(str).to_numpy()
                    if "ref_class" in ref.columns
                    else None
                ),
            ),
            provenance={
                "label": cfg.label,
                "crown_detector_version": __version__,
                "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "config": {k: str(v) for k, v in asdict(cfg).items()},
            },
        )
        self.write(result, table, pred, ref, matching, pred_in, ref_in)
        self.log_summary(result)
        return result

    def write(
        self,
        result: EvaluationReport,
        table: pd.DataFrame,
        pred: gpd.GeoDataFrame,
        ref: gpd.GeoDataFrame,
        matching: Matching,
        pred_in: NDArray[np.bool_],
        ref_in: NDArray[np.bool_],
    ) -> None:
        """Write ``metrics.json``, ``units.csv`` and ``matches.gpkg``."""
        out = self.config.output_dir
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(
            json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        table.round(3).to_csv(out / "units.csv", index=False)

        # Layers for visual QA in a GIS: what was found, missed or invented.
        matched_ref = matching.pred_to_ref
        pred_out = pred[["geometry"]].copy()
        pred_out["status"] = np.where(matched_ref >= 0, "TP", "FP")
        pred_out["in_area"] = pred_in
        ref_ids = ref["tree_id"].to_numpy()
        pred_out["ref_tree_id"] = (
            np.where(matched_ref >= 0, ref_ids[np.maximum(matched_ref, 0)], -1)
            if len(ref_ids)
            else -1
        )
        pred_out["distance_m"] = np.round(matching.distance, 3)
        ref_out = ref[["tree_id", "crown_d_m", "geometry"]].copy()
        ref_out["status"] = np.where(matching.ref_to_pred >= 0, "TP", "FN")
        ref_out["in_area"] = ref_in
        gpkg = out / "matches.gpkg"
        gpkg.unlink(missing_ok=True)
        pred_out.to_file(gpkg, layer="predictions", driver="GPKG")
        ref_out.to_file(gpkg, layer="references", driver="GPKG")
        logger.info("Report written to %s", out)

    @staticmethod
    def log_summary(result: EvaluationReport) -> None:
        """Log the headline figures."""
        det, crowns, units = result.detection, result.crowns, result.units
        report.info("\n%s", "=" * 56)
        report.info("  CROWN EVALUATION vs LiDAR  %s", result.provenance.get("label"))
        report.info("=" * 56)
        report.info(
            "  Area: %.1f ha (%s)",
            result.area_ha,
            "independent split" if result.independent else "NOT independent",
        )
        report.info(
            "  Detection: P=%s R=%s F1=%s  (%d pred / %d ref)",
            det["precision"],
            det["recall"],
            det["f1"],
            det["predictions"],
            det["references"],
        )
        for row in result.recall_by_diameter:
            report.info(
                "    recall, crown %-7s m: %s (n=%d)",
                row["diameter_m"],
                row["recall"],
                row["references"],
            )
        offset = result.offset
        if offset.get("pairs"):
            report.info(
                "  Systematic offset (pred - ref): dx %s m, dy %s m",
                offset["dx_m"],
                offset["dy_m"],
            )
            max_d = float(result.provenance["config"]["max_distance_m"])
            if offset["magnitude_m"] > max_d / 2:
                logger.warning(
                    "Predictions are shifted %.2f m from the reference on "
                    "median: check the orthophoto registration, and whether "
                    "the model includes crown shadows. Detection scores at "
                    "%.1f m are penalised by the shift.",
                    offset["magnitude_m"],
                    max_d,
                )
        if crowns.get("pairs"):
            report.info(
                "  Crown diameter: RMSE %s m (%s %%), bias %s m; IoU mean %s",
                crowns["diameter_rmse_m"],
                crowns["diameter_rmse_pct"],
                crowns["diameter_bias_m"],
                crowns["iou_mean"],
            )
        if units.get("n"):
            report.info(
                "  Per %s (n=%d): count MAE %s %% (bias %s %%), FCC MAE %s pts "
                "(bias %s)",
                units["kind"],
                units["n"],
                units["count_mae_pct"],
                units["count_bias_pct"],
                units["fcc_mae_pts"],
                units["fcc_bias_pts"],
            )
        if result.classes.get("matched"):
            report.info(
                "  Classes on %d matched pairs: agreement %s; %s",
                result.classes["matched"],
                result.classes["agreement"],
                result.classes["confusion"],
            )
        report.info("=" * 56)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate detected crowns against a LiDAR tree inventory."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="trees.gpkg from carbon-stock (layers 'trees' and 'crowns')",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tiles", type=Path, help="Dataset manifest (tiles.csv) defining the area"
    )
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--source", help="Keep only tiles cut from this image name")
    parser.add_argument("--parcels", type=Path, help="Parcels used as count units")
    parser.add_argument("--parcel-id-field", default="parcel_id")
    parser.add_argument("--predictions-layer")
    parser.add_argument("--max-distance", type=float, default=2.0)
    parser.add_argument("--min-unit-area", type=float, default=0.5, help="ha")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--label", default="", help="Free text kept in the report")
    parser.add_argument(
        "--reference-class-field",
        default=None,
        help="Reference is a classed crown layer (e.g. crowns_clean.gpkg: label)",
    )
    parser.add_argument("--ignore-label", default="ignore")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point (``crown-evaluate``)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)
    config = EvaluationConfig(
        predictions_path=args.predictions,
        reference_path=args.reference,
        output_dir=args.output_dir,
        tiles_path=args.tiles,
        split=args.split,
        source=args.source,
        parcels_path=args.parcels,
        parcel_id_field=args.parcel_id_field,
        predictions_layer=args.predictions_layer,
        max_distance_m=args.max_distance,
        min_unit_area_ha=args.min_unit_area,
        min_confidence=args.min_confidence,
        label=args.label,
        reference_class_field=args.reference_class_field,
        ignore_label=args.ignore_label,
    )
    CrownEvaluator(config).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
