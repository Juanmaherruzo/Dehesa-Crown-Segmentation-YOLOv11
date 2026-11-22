"""LiDAR-labelled dataset: tiles, YOLO labels, shrubs, holes and splits."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

from crown_detector.dataset import (
    CLASSES,
    DatasetConfig,
    LidarLabelDatasetBuilder,
    Tile,
    main,
)

LEFT, BOTTOM, SIDE = 500_000.0, 4_200_000.0, 160.0
TOP = BOTTOM + SIDE
# Tree centres sit in the middle of 40 m tiles, away from every tile edge.
TREES = [(LEFT + 20 + 40 * i, BOTTOM + 20 + 40 * j) for i in (0, 1, 3) for j in (0, 2)]
RING_TREE = TREES[0]  # this tree stands inside a 12 m x 12 m shrub patch
CROWN_R = 3.0


def _scene(tmp: Path) -> tuple[Path, Path, Path]:
    """Ortho (0.125 m), crown polygons and a 0.5 m CHM with one shrub patch."""
    res = 0.125
    n = int(SIDE / res)
    xs = LEFT + (np.arange(n) + 0.5) * res
    ys = TOP - (np.arange(n) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)
    rgb = np.empty((3, n, n), dtype=np.uint8)
    rgb[:] = np.array([200, 180, 120], dtype=np.uint8)[:, None, None]
    for cx, cy in TREES:
        disc = np.hypot(gx - cx, gy - cy) <= CROWN_R
        rgb[:, disc] = np.array([40, 70, 40], dtype=np.uint8)[:, None]
    image = tmp / "ortho.tif"
    with rasterio.open(
        image,
        "w",
        driver="GTiff",
        width=n,
        height=n,
        count=3,
        dtype="uint8",
        crs="EPSG:25830",
        transform=from_origin(LEFT, TOP, res, res),
    ) as dst:
        dst.write(rgb)

    crowns = tmp / "trees.gpkg"
    gpd.GeoDataFrame(
        {"tree_id": range(len(TREES))},
        geometry=[Point(c).buffer(CROWN_R, 32) for c in TREES],
        crs="EPSG:25830",
    ).to_file(crowns, layer="crowns", driver="GPKG")

    cres = 0.5
    m = int(SIDE / cres)
    cxs = LEFT + (np.arange(m) + 0.5) * cres
    cys = TOP - (np.arange(m) + 0.5) * cres
    hx, hy = np.meshgrid(cxs, cys)
    chm = np.zeros((m, m), dtype=np.float32)
    rx, ry = RING_TREE
    chm[(np.abs(hx - rx) < 6.0) & (np.abs(hy - ry) < 6.0)] = 1.5
    for cx, cy in TREES:
        chm[np.hypot(hx - cx, hy - cy) <= CROWN_R] = 6.0
    chm_path = tmp / "chm.tif"
    with rasterio.open(
        chm_path,
        "w",
        driver="GTiff",
        width=m,
        height=m,
        count=1,
        dtype="float32",
        crs="EPSG:25830",
        transform=from_origin(LEFT, TOP, cres, cres),
        nodata=-9999.0,
    ) as dst:
        dst.write(chm, 1)
    return image, crowns, chm_path


def _config(tmp: Path, out: str = "ds", **kw: object) -> DatasetConfig:
    image, crowns, chm = _scene(tmp)
    base: dict[str, Any] = {
        "image_path": image,
        "crowns_path": crowns,
        "output_dir": tmp / out,
        "chm_path": chm,
        "tile_px": 160,  # 40 m tiles at 0.25 m
        "resolution": 0.25,
        "block_m": 80.0,
        "negative_fraction": 1.0,
    }
    base.update(kw)
    return DatasetConfig(**base)


def _decode(out: Path) -> list[tuple[str, int, Polygon]]:
    """Map every label polygon of the dataset back to world coordinates."""
    rows = {r["stem"]: r for r in csv.DictReader((out / "tiles.csv").open())}
    polys = []
    for label in sorted((out / "labels").glob("*/*.txt")):
        r = rows[label.stem]
        left, top = float(r["left"]), float(r["top"])
        size = float(r["right"]) - left
        for line in label.read_text(encoding="utf-8").splitlines():
            values = line.split()
            uv = np.asarray(values[1:], dtype=float).reshape(-1, 2)
            assert len(values) % 2 == 1 and len(uv) >= 3
            assert ((uv >= 0.0) & (uv <= 1.0)).all()
            xy = np.column_stack([left + uv[:, 0] * size, top - uv[:, 1] * size])
            polys.append((label.stem, int(values[0]), Polygon(xy)))
    return polys


def test_dataset_layout_and_data_yaml(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    report = LidarLabelDatasetBuilder(cfg).build()
    out = cfg.output_dir
    assert sum(report.tiles.values()) == 16
    for split in ("train", "val", "test"):
        images = sorted(p.stem for p in (out / "images" / split).glob("*.png"))
        labels = sorted(p.stem for p in (out / "labels" / split).glob("*.txt"))
        assert images == labels
        assert len(images) == report.tiles[split]
    yaml = (out / "data.yaml").read_text(encoding="utf-8")
    assert "path:" not in yaml  # portable: relative to the file
    for i, name in enumerate(CLASSES):
        assert f"  {i}: {name}" in yaml
    with rasterio.open(next((out / "images").glob("*/*.png"))) as src:
        assert (src.count, src.width, src.height) == (3, 160, 160)


def test_every_crown_is_labelled_where_it_stands(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    LidarLabelDatasetBuilder(cfg).build()
    trees = [p for _, c, p in _decode(cfg.output_dir) if c == CLASSES.index("holm_oak")]
    assert len(trees) == len(TREES)
    for cx, cy in TREES:
        hits = [p for p in trees if p.contains(Point(cx, cy))]
        assert len(hits) == 1
        disc = Point(cx, cy).buffer(CROWN_R, 32)
        assert hits[0].intersection(disc).area / hits[0].union(disc).area > 0.95


def test_shrubs_are_labelled_around_but_never_over_a_crown(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    report = LidarLabelDatasetBuilder(cfg).build()
    shrubs = [p for _, c, p in _decode(cfg.output_dir) if c == CLASSES.index("shrub")]
    assert report.instances["shrub"] == len(shrubs) >= 2  # the ring is cut in two
    assert not any(p.contains(Point(RING_TREE)) for p in shrubs)
    ring_area = 12.0 * 12.0 - np.pi * CROWN_R**2
    assert sum(p.area for p in shrubs) == pytest.approx(ring_area, rel=0.12)


def test_without_holes_keeps_the_area_and_removes_interiors() -> None:
    ring = box(0, 0, 10, 10).difference(box(4, 4, 6, 6))
    pieces = LidarLabelDatasetBuilder.without_holes(ring)
    assert len(pieces) >= 2
    assert all(not p.interiors for p in pieces)
    assert sum(p.area for p in pieces) == pytest.approx(ring.area)


def test_blocks_never_straddle_splits_and_proportions_hold(tmp_path: Path) -> None:
    builder = LidarLabelDatasetBuilder(_config(tmp_path, out="u", block_m=40.0))
    grid = [
        Tile(r, c, c * 40.0, 4000.0 - r * 40.0, 40.0)
        for r in range(20)
        for c in range(20)
    ]
    assignment = builder.assign_splits(grid)
    shares = np.array(
        [sum(v == s for v in assignment.values()) for s in ("train", "val", "test")]
    )
    np.testing.assert_allclose(shares / shares.sum(), (0.7, 0.15, 0.15), atol=0.01)
    assert builder.assign_splits(grid) == assignment  # reproducible

    cfg = _config(tmp_path, out="s", block_m=80.0)  # 2 x 2 tiles per block
    builder = LidarLabelDatasetBuilder(cfg)
    report = builder.build()
    rows = list(csv.DictReader((cfg.output_dir / "tiles.csv").open()))
    by_block: dict[tuple[int, int], set[str]] = {}
    for r in rows:
        tile = Tile(0, 0, float(r["left"]), float(r["top"]), 40.0)
        by_block.setdefault(builder.block_of(tile), set()).add(r["split"])
    assert all(len(splits) == 1 for splits in by_block.values())
    assert sum(report.tiles.values()) == len(rows)


def test_same_seed_gives_the_same_dataset(tmp_path: Path) -> None:
    a = _config(tmp_path, out="a")
    b = _config(tmp_path, out="b")
    LidarLabelDatasetBuilder(a).build()
    LidarLabelDatasetBuilder(b).build()
    files_a = sorted(
        p.relative_to(a.output_dir) for p in a.output_dir.glob("labels/*/*")
    )
    files_b = sorted(
        p.relative_to(b.output_dir) for p in b.output_dir.glob("labels/*/*")
    )
    assert files_a == files_b
    for rel in files_a:
        assert (a.output_dir / rel).read_text() == (b.output_dir / rel).read_text()


def test_label_free_tiles_follow_the_negative_fraction(tmp_path: Path) -> None:
    labelled = {(int((x - LEFT) // 40), int((TOP - y) // 40)) for x, y in TREES}
    none = LidarLabelDatasetBuilder(_config(tmp_path, out="n0", negative_fraction=0.0))
    report = none.build()
    assert sum(report.tiles.values()) == len(labelled)
    assert report.skipped_empty == 16 - len(labelled)


def test_a_second_source_is_appended_under_its_own_prefix(tmp_path: Path) -> None:
    first = _config(tmp_path, prefix="dehesa")
    LidarLabelDatasetBuilder(first).build()
    second = DatasetConfig(
        image_path=first.image_path,
        crowns_path=first.crowns_path,
        output_dir=first.output_dir,
        tree_class="olive",
        tile_px=160,
        block_m=80.0,
        negative_fraction=1.0,
        prefix="olivar",
    )
    LidarLabelDatasetBuilder(second).build()
    rows = list(csv.DictReader((first.output_dir / "tiles.csv").open()))
    assert len(rows) == 32
    assert {r["stem"].split("_")[0] for r in rows} == {"dehesa", "olivar"}
    olive = [c for stem, c, _ in _decode(first.output_dir) if stem.startswith("olivar")]
    assert set(olive) == {CLASSES.index("olive")}


def test_invalid_settings_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="tree_class"):
        _config(tmp_path, tree_class="pine")
    with pytest.raises(ValueError, match="split"):
        _config(tmp_path, split=(0.5, 0.5))
    with pytest.raises(ValueError, match="shrub_max_m"):
        _config(tmp_path, shrub_min_m=3.0)


def test_cli_builds_a_dataset(tmp_path: Path) -> None:
    image, crowns, chm = _scene(tmp_path)
    out = tmp_path / "cli"
    args = ["--image", str(image), "--crowns", str(crowns), "--chm", str(chm)]
    args += ["--output", str(out), "--tile-px", "160", "--block-m", "80"]
    assert main(args) == 0
    assert (out / "data.yaml").exists()
    assert (
        main(
            [
                *args[:2],
                "--crowns",
                str(tmp_path / "missing.gpkg"),
                "--output",
                str(out),
            ]
        )
        == 1
    )


def test_shrub_ceiling_follows_the_tree_class(tmp_path: Path) -> None:
    oak = _config(tmp_path, out="oak")
    olive = _config(tmp_path, out="olive", tree_class="olive")
    explicit = _config(tmp_path, out="x", tree_class="olive", shrub_max_m=2.0)
    assert oak.shrub_ceiling_m == 2.5
    assert olive.shrub_ceiling_m == 1.0
    assert explicit.shrub_ceiling_m == 2.0
    # The 1.5 m patch is shrub under holm oak but young-tree height for olive.
    assert LidarLabelDatasetBuilder(oak).build().instances["shrub"] > 0
    assert LidarLabelDatasetBuilder(olive).build().instances["shrub"] == 0


def _with_classes(cfg: DatasetConfig, classes: list[str | None]) -> DatasetConfig:
    """Rewrite the scene's crowns with a per-crown ``label`` attribute."""
    crowns = gpd.read_file(cfg.crowns_path, layer="crowns")
    crowns["label"] = classes
    crowns.to_file(cfg.crowns_path, layer="crowns", driver="GPKG")
    return DatasetConfig(**{**cfg.__dict__, "class_field": "label", "chm_path": None})


def test_per_crown_classes_and_ignored_trees(tmp_path: Path) -> None:
    """A crown can carry its own class; an ignored tree drops its tile."""
    labels: list[str | None] = ["holm_oak"] * len(TREES)
    labels[1] = "olive"  # an olive tree inside a dehesa site
    labels[2] = "ignore"  # a pine: neither class
    labels[3] = None  # no value: the site's tree_class
    cfg = _with_classes(_config(tmp_path), labels)
    report = LidarLabelDatasetBuilder(cfg).build()

    decoded = _decode(cfg.output_dir)
    olive = [p for _, c, p in decoded if c == CLASSES.index("olive")]
    oaks = [p for _, c, p in decoded if c == CLASSES.index("holm_oak")]
    assert len(olive) == 1 and olive[0].contains(Point(TREES[1]))
    assert len(oaks) == len(TREES) - 2
    assert not any(p.contains(Point(TREES[2])) for _, _, p in decoded)
    assert report.skipped_ignored == 1
    assert report.instances["olive"] == 1
    assert report.instances["holm_oak"] == len(TREES) - 2
    # the ignored tree's tile is gone, not written as a label-free tile
    stems = {r["stem"] for r in csv.DictReader((cfg.output_dir / "tiles.csv").open())}
    assert (
        sum(1 for _ in stems)
        == report.tiles["train"] + report.tiles["val"] + report.tiles["test"]
    )


def test_unknown_or_missing_class_field_is_rejected(tmp_path: Path) -> None:
    cfg = _with_classes(_config(tmp_path), ["pine"] + ["holm_oak"] * (len(TREES) - 1))
    with pytest.raises(ValueError, match="unknown crown classes"):
        LidarLabelDatasetBuilder(cfg).build()
    missing = DatasetConfig(**{**cfg.__dict__, "class_field": "nope"})
    with pytest.raises(ValueError, match="not in the crowns layer"):
        LidarLabelDatasetBuilder(missing).build()
