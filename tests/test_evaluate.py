"""LiDAR-referenced evaluation: matching, area restriction, crowns and units."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box

from crown_detector.evaluate import (
    CrownEvaluator,
    EvaluationConfig,
    equivalent_diameter,
    main,
    match_points,
    systematic_offset,
)
from crown_detector.reporter import tree_mask

CRS = "EPSG:25830"
X0, Y0 = 500_000.0, 4_200_000.0


def test_matching_is_one_to_one_and_closest_first() -> None:
    """Two predictions near one tree: only the closer one is paired."""
    ref = np.array([[0.0, 0.0], [10.0, 0.0]])
    pred = np.array([[1.5, 0.0], [0.5, 0.0], [10.0, 3.0]])
    m = match_points(pred, ref, max_distance=2.0)
    assert m.pred_to_ref.tolist() == [-1, 0, -1]  # 3 m away is too far
    assert m.ref_to_pred.tolist() == [1, -1]
    assert m.distance[1] == pytest.approx(0.5)
    assert math.isnan(m.distance[0])


def test_matching_prefers_the_global_closest_pair() -> None:
    """Greedy by distance, not by prediction order."""
    ref = np.array([[0.0, 0.0], [3.0, 0.0]])
    # Prediction 0 is closest to ref 0 but ref 0 has an even closer prediction.
    pred = np.array([[1.0, 0.0], [0.1, 0.0]])
    m = match_points(pred, ref, max_distance=2.5)
    assert m.pred_to_ref.tolist() == [1, 0]


def test_matching_handles_empty_inputs() -> None:
    m = match_points(np.empty((0, 2)), np.array([[0.0, 0.0]]), 2.0)
    assert m.ref_to_pred.tolist() == [-1]


def test_equivalent_diameter_of_a_circle() -> None:
    assert equivalent_diameter(np.array([math.pi * 9]))[0] == pytest.approx(6.0)


def test_tree_mask_drops_shrubs_and_keeps_single_class() -> None:
    multi = gpd.GeoDataFrame({"class_name": ["holm_oak", "shrub", "olive"]})
    assert tree_mask(multi).tolist() == [True, False, True]
    single = gpd.GeoDataFrame({"geometry": [Point(0, 0)]})
    assert tree_mask(single).tolist() == [True]


def _scene(tmp: Path) -> tuple[Path, Path, Path, Path]:
    """Reference with 4 trees in the test tile and 2 in the train tile.

    Test tile [X0, X0+100] x [Y0, Y0+100]; train tile to its east.
    Reference crowns are 3 m-radius discs. Predictions:

    * trees 1 and 2: found, 1 m off, radius 3 m (perfect size);
    * tree 3: found 0.5 m off with a 4 m radius (diameter +2 m);
    * tree 4: missed;
    * one false positive inside the test tile;
    * one shrub detection (must be ignored);
    * train-tile trees: all found, but they must not count.
    """
    trees = [
        (1, X0 + 20, Y0 + 20),
        (2, X0 + 50, Y0 + 50),
        (3, X0 + 80, Y0 + 20),
        (4, X0 + 20, Y0 + 80),
        (5, X0 + 120, Y0 + 50),
        (6, X0 + 150, Y0 + 50),
    ]
    ref_pts = gpd.GeoDataFrame(
        {
            "tree_id": [t[0] for t in trees],
            "crown_d_m": [6.0] * len(trees),
            "geometry": [Point(t[1], t[2]) for t in trees],
        },
        crs=CRS,
    )
    ref_crowns = ref_pts.copy()
    ref_crowns["geometry"] = ref_pts.geometry.buffer(3.0, 64)
    reference = tmp / "trees.gpkg"
    ref_pts.to_file(reference, layer="trees", driver="GPKG")
    ref_crowns.to_file(reference, layer="crowns", driver="GPKG")

    preds = [
        (Point(X0 + 21, Y0 + 20).buffer(3.0, 64), "holm_oak"),
        (Point(X0 + 50, Y0 + 51).buffer(3.0, 64), "holm_oak"),
        (Point(X0 + 80.5, Y0 + 20).buffer(4.0, 64), "holm_oak"),
        (Point(X0 + 60, Y0 + 85).buffer(3.0, 64), "holm_oak"),  # false positive
        (Point(X0 + 20, Y0 + 80).buffer(3.0, 64), "shrub"),  # ignored
        (Point(X0 + 120, Y0 + 50).buffer(3.0, 64), "holm_oak"),  # train tile
        (Point(X0 + 150, Y0 + 50).buffer(3.0, 64), "holm_oak"),  # train tile
    ]
    predictions = tmp / "pred.gpkg"
    gpd.GeoDataFrame(
        {"class_name": [p[1] for p in preds], "geometry": [p[0] for p in preds]},
        crs=CRS,
    ).to_file(predictions, driver="GPKG")

    tiles = tmp / "tiles.csv"
    with tiles.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["stem", "split", "left", "bottom", "right", "top", "source"])
        writer.writerow(["t0", "test", X0, Y0, X0 + 100, Y0 + 100, "a.tif"])
        writer.writerow(["t1", "train", X0 + 100, Y0, X0 + 200, Y0 + 100, "a.tif"])

    parcels = tmp / "parcels.gpkg"
    gpd.GeoDataFrame(
        {
            "parcel_id": ["west", "east"],
            "geometry": [
                box(X0, Y0, X0 + 50, Y0 + 100),
                box(X0 + 50, Y0, X0 + 200, Y0 + 100),
            ],
        },
        crs=CRS,
    ).to_file(parcels, driver="GPKG")
    return predictions, reference, tiles, parcels


def _config(tmp: Path, **kwargs: object) -> EvaluationConfig:
    predictions, reference, tiles, _ = _scene(tmp)
    return EvaluationConfig(
        predictions_path=predictions,
        reference_path=reference,
        output_dir=tmp / "eval",
        tiles_path=tiles,
        **kwargs,  # type: ignore[arg-type]
    )


def test_detection_scores_only_the_test_split(tmp_path: Path) -> None:
    result = CrownEvaluator(_config(tmp_path)).run()
    det = result.detection
    assert det["references"] == 4
    assert det["predictions"] == 4  # shrub and train-tile crowns are out
    assert det["true_positives"] == 3
    assert det["false_positives"] == 1
    assert det["false_negatives"] == 1
    assert det["precision"] == pytest.approx(0.75)
    assert det["recall"] == pytest.approx(0.75)
    assert result.independent
    assert result.area_ha == pytest.approx(1.0)


def test_crown_metrics_measure_size_error_and_iou(tmp_path: Path) -> None:
    crowns = CrownEvaluator(_config(tmp_path)).run().crowns
    assert crowns["pairs"] == 3
    # Diameters: exact, exact, +2 m (equivalent-circle of a 64-gon is ~exact).
    assert crowns["diameter_rmse_m"] == pytest.approx(math.sqrt(4 / 3), abs=0.02)
    assert crowns["diameter_bias_m"] == pytest.approx(2 / 3, abs=0.02)
    assert crowns["centroid_distance_mean_m"] == pytest.approx(2.5 / 3, abs=1e-3)
    assert 0.3 < crowns["iou_mean"] < 1.0


def test_recall_is_stratified_by_reference_diameter(tmp_path: Path) -> None:
    rows = CrownEvaluator(_config(tmp_path)).run().recall_by_diameter
    by_class = {r["diameter_m"]: r for r in rows}
    assert by_class["6-10"]["references"] == 4
    assert by_class["6-10"]["recall"] == pytest.approx(0.75)
    assert by_class["0-3"]["references"] == 0
    assert by_class["0-3"]["recall"] is None


def test_units_default_to_tiles(tmp_path: Path) -> None:
    result = CrownEvaluator(_config(tmp_path)).run()
    assert result.units["kind"] == "tile"
    assert result.units["n"] == 1
    assert result.units["ref_trees"] == 4
    assert result.units["pred_trees"] == 4
    assert result.units["total_count_error_pct"] == pytest.approx(0.0)
    ref_fcc = 100 * 4 * math.pi * 9 / 10_000
    pred_fcc = 100 * (3 * math.pi * 9 + math.pi * 16) / 10_000
    assert result.units["fcc_bias_pts"] == pytest.approx(pred_fcc - ref_fcc, abs=0.01)


def test_parcels_are_clipped_to_the_test_area(tmp_path: Path) -> None:
    _, _, _, parcels = _scene(tmp_path)
    cfg = _config(tmp_path, parcels_path=parcels, min_unit_area_ha=0.1)
    result = CrownEvaluator(cfg).run()
    table = (tmp_path / "eval" / "units.csv").read_text(encoding="utf-8")
    assert result.units["kind"] == "parcel"
    assert result.units["n"] == 2
    # Clipped to the test tile: west 0.5 ha, east 0.5 ha (not 1.5 ha).
    assert result.units["area_ha"] == pytest.approx(1.0)
    assert "west" in table and "east" in table


def test_outputs_are_written(tmp_path: Path) -> None:
    CrownEvaluator(_config(tmp_path, label="baseline")).run()
    out = tmp_path / "eval"
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["provenance"]["label"] == "baseline"
    preds = gpd.read_file(out / "matches.gpkg", layer="predictions")
    refs = gpd.read_file(out / "matches.gpkg", layer="references")
    assert sorted(preds.loc[preds["in_area"], "status"]) == ["FP", "TP", "TP", "TP"]
    assert refs.loc[refs["tree_id"] == 4, "status"].item() == "FN"


def test_without_manifest_the_report_is_not_independent(tmp_path: Path) -> None:
    predictions, reference, _, _ = _scene(tmp_path)
    cfg = EvaluationConfig(predictions, reference, tmp_path / "eval")
    result = CrownEvaluator(cfg).run()
    assert not result.independent
    assert result.detection["references"] == 6


def test_missing_split_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No tiles"):
        CrownEvaluator(_config(tmp_path, split="val")).run()


def test_invalid_distance_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_distance_m"):
        _config(tmp_path, max_distance_m=0.0)


def test_cli_runs_end_to_end(tmp_path: Path) -> None:
    predictions, reference, tiles, _ = _scene(tmp_path)
    code = main(
        [
            "--predictions",
            str(predictions),
            "--reference",
            str(reference),
            "--tiles",
            str(tiles),
            "--source",
            "a.tif",
            "--output-dir",
            str(tmp_path / "cli"),
        ]
    )
    assert code == 0
    assert (tmp_path / "cli" / "metrics.json").exists()


def test_systematic_offset_finds_a_uniform_shift() -> None:
    """Every prediction 2.7 m west of its tree: the median says so."""
    rng = np.random.default_rng(0)
    ref = rng.uniform(0, 500, size=(200, 2))
    pred = ref + np.array([-2.7, 0.0]) + rng.normal(0, 0.2, size=ref.shape)
    off = systematic_offset(pred, ref, search_distance=6.0)
    assert off["dx_m"] == pytest.approx(-2.7, abs=0.1)
    assert off["dy_m"] == pytest.approx(0.0, abs=0.1)
    assert off["pairs"] == 200


def test_systematic_offset_of_empty_input() -> None:
    assert systematic_offset(np.empty((0, 2)), np.ones((1, 2)), 6.0)["pairs"] == 0


def test_offset_is_reported(tmp_path: Path) -> None:
    offset = CrownEvaluator(_config(tmp_path)).run().offset
    # Three predictions sit +1, 0 and +0.5 m east of their trees.
    assert offset["dx_m"] == pytest.approx(0.5, abs=0.01)


def test_min_confidence_drops_low_scored_predictions(tmp_path: Path) -> None:
    predictions, reference, tiles, _ = _scene(tmp_path)
    gdf = gpd.read_file(predictions)
    gdf["confidence"] = [0.9, 0.2, 0.9, 0.9, 0.9, 0.9, 0.9]  # tree 2 is weak
    gdf.to_file(predictions, driver="GPKG")
    cfg = EvaluationConfig(
        predictions, reference, tmp_path / "eval", tiles, min_confidence=0.5
    )
    det = CrownEvaluator(cfg).run().detection
    assert det["predictions"] == 3
    assert det["true_positives"] == 2


def test_min_confidence_needs_scores(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="confidence"):
        CrownEvaluator(_config(tmp_path, min_confidence=0.3)).run()


def test_classed_reference_ignores_zones_and_reports_confusion(tmp_path: Path) -> None:
    """crowns_clean-style reference: centroids, ignore zones and class confusion."""
    reference = tmp_path / "crowns_clean.gpkg"
    gpd.GeoDataFrame(
        {"label": ["holm_oak", "holm_oak", "olive", "ignore"]},
        geometry=[
            Point(X0 + 10, Y0 + 10).buffer(3),
            Point(X0 + 30, Y0 + 30).buffer(3),
            Point(X0 + 50, Y0 + 50).buffer(2),
            box(X0 + 20, Y0 + 40, X0 + 40, Y0 + 60),
        ],
        crs=CRS,
    ).to_file(reference, layer="crowns", driver="GPKG")
    predictions = tmp_path / "pred.gpkg"
    gpd.GeoDataFrame(
        {"class_name": ["holm_oak", "olive", "olive", "holm_oak"]},
        geometry=[
            Point(X0 + 10.5, Y0 + 10).buffer(3),
            Point(X0 + 30, Y0 + 30.5).buffer(3),
            Point(X0 + 50, Y0 + 50).buffer(2),
            Point(X0 + 30, Y0 + 50).buffer(3),  # inside the ignored zone
        ],
        crs=CRS,
    ).to_file(predictions, driver="GPKG")
    result = CrownEvaluator(
        EvaluationConfig(
            predictions_path=predictions,
            reference_path=reference,
            output_dir=tmp_path / "out",
            reference_class_field="label",
        )
    ).run()
    assert result.detection["true_positives"] == 3
    assert result.detection["false_positives"] == 0  # the ignored zone is dropped
    assert result.classes["matched"] == 3
    assert result.classes["agreement"] == pytest.approx(2 / 3, abs=1e-3)
    assert result.classes["confusion"]["holm_oak"] == {"holm_oak": 1, "olive": 1}
