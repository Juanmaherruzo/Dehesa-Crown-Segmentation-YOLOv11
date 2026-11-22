"""Parallel tile-based tree crown detector using a YOLO segmentation model."""

import logging
import multiprocessing
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.windows import Window
from shapely.geometry import Polygon
from ultralytics import YOLO  # type: ignore[attr-defined]  # not re-exported in __all__

from crown_detector import geometry
from crown_detector.tiling import TileWindow, TilingSampler

try:
    import torch

    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:  # pragma: no cover - torch is expected in practice
    CUDA_AVAILABLE = False
    warnings.warn("torch not found. Inference will run on CPU.", stacklevel=2)

logger = logging.getLogger(__name__)


class TileMask(NamedTuple):
    """One instance mask returned by the model for a tile, in tile pixels."""

    xy: np.ndarray
    class_id: int
    confidence: float


class Detection(NamedTuple):
    """One georeferenced detection: crown polygon, class and score."""

    polygon: Polygon
    class_id: int
    confidence: float


class CrownDetectionEngine:
    """Detect tree crowns over a large orthophoto, tile by tile.

    The raster is read out-of-core via rasterio windows and inferred in a thread
    pool (I/O-bound reads + GPU inference favour threads over processes). Masks
    are converted to georeferenced polygons and filtered by minimum crown
    diameter.

    Stitching. Tiles overlap by ``overlap`` pixels and each one keeps only the
    detections whose centroid falls in its core (see
    :mod:`crown_detector.tiling`). The cores partition the orthophoto, so a
    crown seen by two tiles is reported once, by a tile that holds it whole as
    long as its radius is below half the overlap; the crown fragments cut by a
    tile edge are discarded with the tile that does not own them. A spatial NMS
    then removes any residual duplicate.

    Scale. Tiles are passed at the input size the model was trained with
    (``imgsz`` from the checkpoint, unless given): a model trained on 640 px
    tiles upsampled to 1024 must see 640 px tiles upsampled to 1024 again, or
    every crown reaches it at a scale it never saw.

    Threading. An Ultralytics ``YOLO`` predictor carries mutable per-call state,
    so a single instance shared across worker threads can interleave and return
    mixed results. Each worker therefore builds its own model, held in
    thread-local storage. On CUDA that means ``n_workers`` copies of the weights
    resident at once, so the default worker count is capped for GPU runs — see
    :meth:`_default_workers`.

    Classes. Each detection keeps its class index and name and its confidence,
    so a multi-class model (``holm_oak`` / ``olive`` / ``shrub``) does not have
    its shrub masks counted as trees downstream.

    Failures. A tile that raises is counted, not silently dropped: the count is
    logged at ``WARNING`` and returned in the metadata as ``tiles_failed`` so a
    caller can tell a complete inventory from a partial one.
    """

    # Concurrent CUDA inferences each hold a full copy of the weights. More than
    # this on one GPU is how a 4 GB laptop card runs out of VRAM.
    MAX_CUDA_WORKERS = 2

    # Instances kept per tile. The Ultralytics default of 300 truncates a dense
    # olive grove: a 640 px tile at 0.25 m holds up to about 1,100 crowns.
    MAX_DET = 1500

    def __init__(
        self,
        model_path: Path,
        tile_size: int = 640,
        overlap: int = 100,
        conf_threshold: float = 0.50,
        nms_iou_thresh: float = 0.40,
        min_diameter_m: float = 3.0,
        n_workers: int = -1,
        flush_every: int = 20,
        imgsz: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.tile_size = tile_size
        self.overlap = overlap
        self.conf_threshold = conf_threshold
        self.nms_iou_thresh = nms_iou_thresh
        self.min_diameter_m = min_diameter_m
        self.flush_every = flush_every

        self.device = "cuda:0" if CUDA_AVAILABLE else "cpu"
        self.n_workers = self._default_workers(n_workers)
        logger.info("Inference device: %s | workers: %d", self.device, self.n_workers)

        # One predictor per worker thread. Ultralytics models are not safe to
        # call concurrently from several threads on a single instance.
        self._local = threading.local()
        self._tiles_failed = 0
        self._fail_lock = Lock()

        logger.info("Loading YOLO model: %s...", self.model_path.name)
        # Load once up front so a bad path fails here rather than inside a worker.
        self._build_model()
        self.imgsz = imgsz if imgsz is not None else self._trained_imgsz()
        logger.info(
            "Tiles of %d px (overlap %d) passed to the model at imgsz %d",
            self.tile_size,
            self.overlap,
            self.imgsz,
        )

    def _trained_imgsz(self) -> int:
        """Input size the checkpoint was trained with (``tile_size`` if unknown)."""
        ckpt = getattr(self.model, "ckpt", None)
        train_args = ckpt.get("train_args", {}) if isinstance(ckpt, dict) else {}
        value = train_args.get("imgsz") if isinstance(train_args, dict) else None
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], int):
            return int(max(value))
        return self.tile_size

    def _default_workers(self, requested: int) -> int:
        """Resolve the worker count, capping GPU runs to bound VRAM use."""
        resolved = (
            max(1, multiprocessing.cpu_count())
            if requested == -1
            else max(1, requested)
        )
        if self.device.startswith("cuda") and resolved > self.MAX_CUDA_WORKERS:
            logger.info(
                "Capping workers %d -> %d: each CUDA worker holds its own copy of "
                "the weights. Pass --workers explicitly to override.",
                resolved,
                self.MAX_CUDA_WORKERS,
            )
            return self.MAX_CUDA_WORKERS
        return resolved

    def _build_model(self) -> Any:
        """Return this thread's model, constructing it on first use."""
        model = getattr(self._local, "model", None)
        if model is None:
            # ultralytics ships incomplete type info; treat the model as untyped.
            model = YOLO(str(self.model_path))
            self._local.model = model
        return model

    @property
    def model(self) -> Any:
        """The calling thread's YOLO predictor."""
        return self._build_model()

    def _read_tile(
        self,
        src: rasterio.DatasetReader,
        col_off: int,
        row_off: int,
        tile_w: int,
        tile_h: int,
    ) -> np.ndarray:
        """Read RGB bands for a tile window as an HWC uint8 array."""
        window = Window(col_off, row_off, tile_w, tile_h)
        return np.moveaxis(src.read([1, 2, 3], window=window), 0, -1)

    @property
    def class_names(self) -> dict[int, str]:
        """Class index to name, as stored in the model weights."""
        return {int(k): str(v) for k, v in self.model.names.items()}

    def _infer_tile(self, tile_img: np.ndarray) -> list[TileMask] | None:
        """Run YOLO segmentation on one RGB tile; return its pixel-space masks.

        Ultralytics treats a NumPy image as OpenCV BGR (it reads training
        images with OpenCV), so the RGB tile read by rasterio is reversed to
        BGR first. Passing it as RGB swaps red and blue: on a model trained on
        LiDAR labels this cut the trees found at conf 0.5 from 110 to 20 on
        four test tiles.
        """
        bgr = np.ascontiguousarray(tile_img[..., ::-1])
        results = self.model.predict(
            bgr,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            max_det=self.MAX_DET,
            device=self.device,
            verbose=False,
        )
        result = results[0]
        if result.masks is None:
            return None
        classes = result.boxes.cls.tolist()
        scores = result.boxes.conf.tolist()
        return [
            TileMask(xy, int(cls), float(score))
            for xy, cls, score in zip(result.masks.xy, classes, scores, strict=True)
            if len(xy) >= 3
        ]

    @staticmethod
    def _owned(polygon: Polygon, tile: TileWindow, affine_transform: Affine) -> bool:
        """Whether the tile's core holds the centroid of a georeferenced crown."""
        centroid = polygon.centroid
        col, row = ~affine_transform * (centroid.x, centroid.y)
        return tile.core.owns(col, row)

    def _process_single_tile(
        self,
        image_path: Path,
        tile: TileWindow,
        affine_transform: Affine,
    ) -> list[Detection]:
        """Read, infer and convert one tile to the detections it owns; never raises.

        A failure here is real data loss — the crowns in that tile are missing
        from the inventory — so it is counted and logged at ``WARNING`` rather
        than swallowed. CUDA out-of-memory is a ``RuntimeError`` subclass and is
        singled out, because on a small GPU it is the likely cause and the fix
        (fewer workers, smaller tiles) is actionable.
        """
        col_off, row_off = tile.col_off, tile.row_off
        try:
            with rasterio.open(image_path) as src:
                tile_img = self._read_tile(
                    src, col_off, row_off, tile.width, tile.height
                )
            masks = self._infer_tile(tile_img)
            if masks is None:
                return []
            detections: list[Detection] = []
            for mask in masks:
                # One mask at a time keeps each polygon paired with its class:
                # masks_to_polygons drops masks it cannot repair.
                detections.extend(
                    Detection(poly, mask.class_id, mask.confidence)
                    for poly in geometry.masks_to_polygons(
                        [mask.xy], col_off, row_off, affine_transform
                    )
                    if self._owned(poly, tile, affine_transform)
                )
            return detections
        except (OSError, ValueError, RuntimeError) as exc:
            with self._fail_lock:
                self._tiles_failed += 1
                failed_so_far = self._tiles_failed
            oom = CUDA_AVAILABLE and isinstance(exc, torch.cuda.OutOfMemoryError)
            hint = (
                " (CUDA out of memory — retry with fewer --workers "
                "or a smaller --tile-size)"
                if oom
                else ""
            )
            # Log the first few in full, then only every 50th, to keep a badly
            # broken run readable without hiding the failure.
            if failed_so_far <= 5 or failed_so_far % 50 == 0:
                logger.warning(
                    "Tile (%d,%d) failed [%d so far]: %s%s",
                    col_off,
                    row_off,
                    failed_so_far,
                    exc,
                    hint,
                )
            return []

    def detect(self, image_path: Path) -> tuple[gpd.GeoDataFrame, dict[str, object]]:
        """Run the full detection pipeline on a GeoTIFF orthophoto."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        logger.info("Opening raster: %s", path.name)
        with self._fail_lock:
            self._tiles_failed = 0
        with rasterio.open(str(path)) as src:
            affine = src.transform
            crs = src.crs
            width = src.width
            height = src.height
            res_x, res_y = src.res

            # Valid-pixel area from a subsampled data mask (not the bounding box).
            scale = 10
            data_mask = src.dataset_mask(
                out_shape=(height // scale + 1, width // scale + 1)
            )
            valid_frac = (data_mask > 0).mean()
            total_area_ha = width * height * abs(res_x * res_y) * valid_frac / 10000

            raster_meta: dict[str, object] = {
                "width": width,
                "height": height,
                "res_m": abs(res_x),
                "crs": crs,
                "total_area_ha": total_area_ha,
                # Filled in after the tile loop; a non-zero value means the
                # inventory below is incomplete.
                "n_tiles": 0,
                "tiles_failed": 0,
            }
            logger.info(
                "Raster: %dx%d px | GSD=%.2f cm/px | valid area=%.4f ha",
                width,
                height,
                abs(res_x) * 100,
                total_area_ha,
            )

            all_tiles = list(TilingSampler(width, height, self.tile_size, self.overlap))
            n_tiles = len(all_tiles)
            logger.info(
                "Tiling: %d tiles | tile_size=%d | overlap=%d | workers=%d",
                n_tiles,
                self.tile_size,
                self.overlap,
                self.n_workers,
            )

            names = self.class_names
            polygon_batches: list[gpd.GeoDataFrame] = []
            current_batch: list[Detection] = []
            batch_lock = Lock()
            tiles_done = 0

            def to_frame(batch: list[Detection]) -> gpd.GeoDataFrame:
                return gpd.GeoDataFrame(
                    {
                        "class_id": [d.class_id for d in batch],
                        "class_name": [
                            names.get(d.class_id, str(d.class_id)) for d in batch
                        ],
                        "confidence": [round(d.confidence, 4) for d in batch],
                        "geometry": [d.polygon for d in batch],
                    },
                    crs=crs,
                )

            def process_tile_task(tile: TileWindow) -> list[Detection]:
                return self._process_single_tile(path, tile, affine)

            with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
                futures = {
                    executor.submit(process_tile_task, tile): tile for tile in all_tiles
                }
                for future in as_completed(futures):
                    polys = future.result()
                    tiles_done += 1
                    with batch_lock:
                        current_batch.extend(polys)
                        if current_batch and tiles_done % self.flush_every == 0:
                            polygon_batches.append(to_frame(current_batch))
                            current_batch = []
                    if tiles_done % 100 == 0 or tiles_done == n_tiles:
                        logger.info("  Tiles: %d/%d", tiles_done, n_tiles)

                if current_batch:
                    polygon_batches.append(to_frame(current_batch))

            raster_meta["n_tiles"] = n_tiles
            raster_meta["tiles_failed"] = self._tiles_failed
            if self._tiles_failed:
                logger.warning(
                    "INCOMPLETE INVENTORY: %d of %d tiles (%.1f%%) failed and their "
                    "crowns are missing from the result. Re-run with fewer --workers "
                    "or a smaller --tile-size before quoting these figures.",
                    self._tiles_failed,
                    n_tiles,
                    100.0 * self._tiles_failed / n_tiles,
                )
            else:
                logger.info("All %d tiles processed successfully.", n_tiles)

        if not polygon_batches:
            logger.warning("No tree crowns detected.")
            return to_frame([]), raster_meta

        gdf_raw = gpd.GeoDataFrame(
            pd.concat(polygon_batches, ignore_index=True), geometry="geometry", crs=crs
        )
        logger.info("Total raw detections: %d", len(gdf_raw))

        gdf_clean = geometry.apply_spatial_nms(gdf_raw, self.nms_iou_thresh)
        gdf_clean = geometry.add_diameter_columns(gdf_clean, self.min_diameter_m)
        logger.info(
            "After diameter filter (>= %.1fm): %d crowns retained",
            self.min_diameter_m,
            len(gdf_clean),
        )
        return gdf_clean, raster_meta
