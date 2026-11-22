"""Tests for the detector's threading and failure-accounting behaviour.

These are regression tests for two defects that made a run report success while
silently returning an incomplete inventory:

- every worker thread shared one Ultralytics predictor, which is not safe to
  call concurrently;
- a tile that raised was swallowed at ``debug`` level, so a CUDA out-of-memory
  on a small GPU removed crowns from the result with no visible signal.

They exercise the engine without loading real weights: ``YOLO`` is patched out,
so the tests stay fast and run on CI without a GPU or a checkpoint.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, ClassVar

import pytest

from crown_detector import detector as detector_module
from crown_detector.detector import CrownDetectionEngine
from crown_detector.tiling import CoreWindow, TileWindow


class _FakeYOLO:
    """Stand-in for ultralytics.YOLO that records which thread built it."""

    instances: ClassVar[list[_FakeYOLO]] = []
    lock: ClassVar[threading.Lock] = threading.Lock()
    names: ClassVar[dict[int, str]] = {0: "holm_oak", 2: "shrub"}

    def __init__(self, path: str) -> None:
        self.path = path
        self.built_in_thread = threading.get_ident()
        with _FakeYOLO.lock:
            _FakeYOLO.instances.append(self)

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("predict() should not be reached in these tests")


@pytest.fixture(autouse=True)
def _patch_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeYOLO.instances = []
    monkeypatch.setattr(detector_module, "YOLO", _FakeYOLO)


def _engine(**kwargs: Any) -> CrownDetectionEngine:
    return CrownDetectionEngine(model_path=Path("models/best.pt"), **kwargs)


def test_each_thread_builds_its_own_model() -> None:
    """A shared Ultralytics predictor can interleave; one per thread cannot."""
    engine = _engine(n_workers=2)
    main_model = engine.model
    assert engine.model is main_model  # cached per thread

    from_worker: list[object] = []

    def grab() -> None:
        from_worker.append(engine.model)

    threads = [threading.Thread(target=grab) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(from_worker) == 3
    for model in from_worker:
        assert model is not main_model
    # Three worker threads plus the one built in __init__.
    assert len({id(m) for m in from_worker}) == 3


def test_failed_tiles_are_counted_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising tile increments the counter instead of vanishing."""
    engine = _engine(n_workers=1)

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(engine, "_read_tile", boom)

    tile = TileWindow(0, 0, 64, 64, CoreWindow(0, 0, 64, 64))
    result = engine._process_single_tile(
        Path("nonexistent.tif"), tile, detector_module.Affine.identity()
    )
    assert result == []
    assert engine._tiles_failed == 1


def _tiny_raster(path: Path) -> Path:
    """Write a 200x200 three-band GeoTIFF with a real affine transform.

    Deliberately CRS-less. The tiling and failure-accounting logic under test is
    independent of the projection, and requiring an EPSG lookup would make the
    suite depend on whichever PROJ database happens to be first on PATH.
    """
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    profile = {
        "driver": "GTiff",
        "width": 200,
        "height": 200,
        "count": 3,
        "dtype": "uint8",
        "transform": from_origin(300000.0, 4100000.0, 0.25, 0.25),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.full((3, 200, 200), 128, dtype=np.uint8))
    return path


def test_failure_counter_is_reset_between_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Counts must not leak from one orthophoto into the next."""
    raster = _tiny_raster(tmp_path / "ortho.tif")
    engine = _engine(n_workers=1, tile_size=100, overlap=0)
    engine._tiles_failed = 7  # residue from an earlier run

    # Every tile fails, so the count must equal the tile total, not 7 + total.
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("simulated tile failure")

    monkeypatch.setattr(engine, "_read_tile", boom)
    gdf, meta = engine.detect(raster)

    assert meta["n_tiles"] == 4  # 200x200 raster, 100px tiles, no overlap
    assert meta["tiles_failed"] == 4
    assert engine._tiles_failed == 4
    assert len(gdf) == 0


def test_metadata_reports_a_clean_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no failures the metadata must say so explicitly."""
    raster = _tiny_raster(tmp_path / "ortho.tif")
    engine = _engine(n_workers=1, tile_size=100, overlap=0)
    monkeypatch.setattr(engine, "_infer_tile", lambda tile: None)

    _, meta = engine.detect(raster)
    assert meta["n_tiles"] == 4
    assert meta["tiles_failed"] == 0


def test_cuda_worker_count_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unbounded concurrent CUDA inference is what exhausts a 4 GB GPU."""
    monkeypatch.setattr(detector_module, "CUDA_AVAILABLE", True)
    engine = _engine(n_workers=32)
    assert engine.device.startswith("cuda")
    assert engine.n_workers == CrownDetectionEngine.MAX_CUDA_WORKERS


def test_cpu_worker_count_is_not_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap is about VRAM, so it must not apply on CPU."""
    monkeypatch.setattr(detector_module, "CUDA_AVAILABLE", False)
    engine = _engine(n_workers=8)
    assert engine.device == "cpu"
    assert engine.n_workers == 8


def test_cli_and_library_defaults_agree() -> None:
    """A library user must get the inventory the README documents."""
    from crown_detector.cli import _build_arg_parser

    defaults = {a.dest: a.default for a in _build_arg_parser()._actions}
    engine = _engine()
    assert engine.conf_threshold == defaults["conf"]
    assert engine.nms_iou_thresh == defaults["nms_iou"]
    assert engine.min_diameter_m == defaults["min_diameter"]
    assert engine.tile_size == defaults["tile_size"]
    assert engine.overlap == defaults["overlap"]
    assert engine.flush_every == defaults["flush_every"]


class _Tensor:
    """Minimal stand-in for a torch tensor: only ``tolist``."""

    def __init__(self, values: list[float]) -> None:
        self.values = values

    def tolist(self) -> list[float]:
        return self.values


class _Result:
    """One Ultralytics result with two masks and their boxes."""

    def __init__(self) -> None:
        import numpy as np

        square = np.array([[0, 0], [0, 40], [40, 40], [40, 0]], dtype=float)
        degenerate = np.array([[0, 0], [1, 1]], dtype=float)
        self.masks = type("Masks", (), {"xy": [square, degenerate, square + 50]})()
        self.boxes = type(
            "Boxes",
            (),
            {"cls": _Tensor([0.0, 0.0, 2.0]), "conf": _Tensor([0.9, 0.8, 0.6])},
        )()


def test_detections_keep_their_class_and_confidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shrub mask must stay a shrub, not become an anonymous crown."""
    raster = _tiny_raster(tmp_path / "ortho.tif")
    engine = _engine(n_workers=1, tile_size=200, overlap=0, min_diameter_m=0.0)
    monkeypatch.setattr(
        _FakeYOLO, "predict", lambda self, *a, **k: [_Result()], raising=False
    )

    gdf, _ = engine.detect(raster)

    # The two-point mask is dropped and the pairing of the others is kept.
    assert sorted(gdf["class_name"]) == ["holm_oak", "shrub"]
    shrub = gdf[gdf["class_name"] == "shrub"].iloc[0]
    assert shrub["class_id"] == 2
    assert shrub["confidence"] == pytest.approx(0.6)
    assert shrub.geometry.area == pytest.approx(100.0)  # 40 px x 0.25 m squared


def test_reporter_counts_trees_only(tmp_path: Path) -> None:
    """Shrubs are exported but never counted as stems or canopy cover."""
    import geopandas as gpd
    from shapely.geometry import box

    from crown_detector.reporter import InventoryReporter

    gdf = gpd.GeoDataFrame(
        {
            "class_id": [0, 2],
            "class_name": ["holm_oak", "shrub"],
            "confidence": [0.9, 0.7],
            "area_sqm": [100.0, 100.0],
            "crown_diam_m": [11.28, 11.28],
            "geometry": [box(0, 0, 10, 10), box(20, 0, 30, 10)],
        },
        crs="EPSG:25830",
    )
    out = tmp_path / "inv.gpkg"
    meta: dict[str, object] = {"total_area_ha": 1.0, "res_m": 0.25}
    InventoryReporter.compute_statistics(gdf, meta, out)
    written = gpd.read_file(out)
    assert sorted(written["class_name"]) == ["holm_oak", "shrub"]


def test_tiles_reach_the_model_as_bgr_with_a_high_max_det(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ultralytics reads NumPy images as BGR; an RGB tile must be reversed."""
    import numpy as np

    seen: dict[str, Any] = {}

    def record(self: _FakeYOLO, image: Any, **kwargs: Any) -> list[Any]:
        seen["image"] = image
        seen["kwargs"] = kwargs
        return [type("R", (), {"masks": None})()]

    monkeypatch.setattr(_FakeYOLO, "predict", record, raising=False)
    engine = _engine(n_workers=1)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[..., 0] = 200  # red
    rgb[..., 2] = 10  # blue

    assert engine._infer_tile(rgb) is None
    assert seen["image"][0, 0].tolist() == [10, 0, 200]  # blue, green, red
    assert seen["kwargs"]["max_det"] == CrownDetectionEngine.MAX_DET >= 1000


def test_a_crown_in_the_overlap_is_reported_once_and_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overlapping tiles must not yield duplicates or half crowns.

    One dark 21 px square straddles three tiles of a row: one holds it whole,
    the other two see only a fragment cut by their edge. A stand-in model
    "detects" whatever dark pixels a tile holds, fragments included, as a real
    model does. Only the tile owning the centroid may report it.
    """
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    pixels = np.full((3, 200, 200), 200, dtype=np.uint8)
    pixels[:, 85:106, 85:106] = 10  # 21 x 21 px crown centred at (95, 95)
    raster = tmp_path / "ortho.tif"
    profile = {
        "driver": "GTiff",
        "width": 200,
        "height": 200,
        "count": 3,
        "dtype": "uint8",
        "transform": from_origin(300000.0, 4100000.0, 0.25, 0.25),
    }
    with rasterio.open(raster, "w", **profile) as dst:
        dst.write(pixels)

    def dark_square(tile_img: Any) -> list[detector_module.TileMask] | None:
        rows, cols = np.nonzero(tile_img[..., 0] < 50)
        if len(rows) == 0:
            return None
        x0, x1 = cols.min(), cols.max() + 1
        y0, y1 = rows.min(), rows.max() + 1
        xy = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
        return [detector_module.TileMask(xy, 0, 0.9)]

    # tiles start at 0, 60 and 100 on each axis (stride 60, last one flush)
    engine = _engine(n_workers=1, tile_size=100, overlap=40, min_diameter_m=0.0)
    monkeypatch.setattr(engine, "_infer_tile", dark_square)
    gdf, meta = engine.detect(raster)

    assert meta["n_tiles"] == 9
    assert len(gdf) == 1
    assert gdf.geometry.iloc[0].area == pytest.approx(21 * 21 * 0.0625)


def test_model_input_size_comes_from_the_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """640 px tiles of a model trained at imgsz 1024 must be fed at 1024."""
    assert _engine().imgsz == _engine().tile_size  # no checkpoint info
    monkeypatch.setattr(
        _FakeYOLO, "ckpt", {"train_args": {"imgsz": 1024}}, raising=False
    )
    assert _engine().imgsz == 1024
    assert _engine(imgsz=800).imgsz == 800
