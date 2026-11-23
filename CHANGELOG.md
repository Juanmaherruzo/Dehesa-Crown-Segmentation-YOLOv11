# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **Tile stitching without duplicates or half crowns.** Inference tiles overlap
  and each owns a *core*; the cores partition the orthophoto, with each boundary
  in the middle of an overlap. A tile keeps only the detections whose centroid
  falls in its core, so a crown seen by several tiles is reported once, by a
  tile that holds it whole when it is narrower than the overlap. The crown
  fragments cut by a tile edge go with the tiles that do not own them. Before,
  only an IoU > 0.40 NMS merged tiles, which let a small fragment of a crown
  (IoU < 0.40 with the whole crown) survive as an extra, half tree. The spatial
  NMS stays as a safety net.
- The last tile of a row or column is shifted back inside the image instead of
  being clipped, so every tile is full size.
- `max_det` 1500 in training/validation (`AERIAL_DEFAULTS`) and in
  `crown-detect`: a 640 px tile of a dense olive grove holds up to about 1,100
  crowns, above the previous cap of 1,000.
- `crown-detect` defaults: `--tile-size 640` (the tile size of the LiDAR-labelled
  datasets) and `--overlap 100` (25 m at 0.25 m, wider than the largest crown
  seen, 19 m). Use `--tile-size 960` for the older `Nano_3_960` model.

### Added
- `docs/experiments/2026-11-23_crowns_v2_model_size.md`: the small vs medium
  experiment on `crowns_v2`, with the held-out test of the small. Decision: keep
  `yolo26s-seg` @1024. The medium scored only +0.007 mask mAP50-95 on validation.
- `crown-dataset --class-field` (`DatasetConfig.class_field`): each crown can
  carry its own class (`holm_oak`, `olive`), e.g. olive trees inside a dehesa
  site, instead of one class per source. The value `ignore` marks a tree of
  neither class (a pine, a eucalyptus, a garden tree); every tile touching it is
  left out, because unlabelled it would teach the model to call a tree
  background. The build report counts these tiles (`skipped_ignored`).
- `--imgsz` / `CrownDetectionEngine(imgsz=...)`: the model input size. It
  defaults to the `imgsz` the checkpoint was trained with. Before, tiles were
  passed at `tile_size`, so a model trained on 640 px tiles upsampled to 1024
  saw every crown at 0.6 times its training scale.

## [0.4.0] - 2026-11-22

### Added
- **`crown-evaluate`** (`crown_detector.evaluate.CrownEvaluator`) scores detected
  crowns against an airborne-LiDAR tree inventory (the `trees` / `crowns` layers
  written by LiDAR-Carbon-Stock), on the spatial test split of a `tiles.csv`
  manifest only:
  - precision, recall and F1, pairing predicted and reference crown centroids
    one-to-one, closest first, within `--max-distance` (2 m by default);
  - recall by reference crown diameter (0-3, 3-6, 6-10, >= 10 m);
  - RMSE and bias of the crown diameter, and the mean IoU of the matched polygons;
  - stem count and canopy cover (FCC) errors per parcel clipped to the test area,
    or per test tile;
  - the median offset between predictions and reference trees, with a warning
    when it exceeds half the matching distance;
  - `metrics.json` with provenance, `units.csv`, and `matches.gpkg` with
    TP/FP/FN layers for visual QA.

- **`crown-cv`** (`crown_detector.cv`) chooses a training configuration by
  spatial k-fold cross-validation:
  - `crown-cv folds` pools the train and val tiles of a dataset and deals whole
    split blocks to `k` folds, largest first, balancing tiles per fold. The test
    split is never used. Each fold is written as relative image lists plus a
    `cv_fold<i>.yaml`, so the dataset stays portable.
  - `crown-cv script` writes a resumable shell script that trains a grid of
    configurations on every fold with the `yolo` command. The default grid
    compares yolo26s and yolo26m at 640 px, yolo26s at 1024 px, and stronger
    scale and colour augmentation.
  - `crown-cv summarise` ranks the configurations by the mean and standard
    deviation of the best-epoch mask metrics across folds.

### Fixed
- `crown-detect` dropped the class of every mask, so with a multi-class model
  (`holm_oak` / `olive` / `shrub`) shrubs were counted as trees. Detections now
  carry `class_id`, `class_name` and `confidence` into the GeoPackage, and the
  inventory statistics (stems, density, canopy cover, diameters) count tree
  classes only. Single-class models are unaffected.

### Measured
- Baseline `models/best.pt` (yolo11n-seg, hand-labelled training data) on the
  LiDAR test split of the first LiDAR-labelled dataset (15 tiles, 38.4 ha, 1,217
  reference trees):
  - P 0.19 / R 0.10 at 2 m, and P 0.64 / R 0.33 at 4 m;
  - per-parcel stem count bias of -29 %;
  - crown diameter bias of +1.4 m;
  - predictions sit a median 2.8 m west of the LiDAR crowns. Greenness of the
    orthophoto peaks within 0.5 m of the LiDAR crowns, while darkness peaks 3.5 m
    to the west, so the model segments each crown together with its shadow.
  - The 71 % recall in the Results section was measured on the model's own
    hand-labelled validation split, not against LiDAR.

## [0.3.0] - 2026-11-21

### Added
- **`crown-fetch-ortho`** (`crown_detector.wms.WMSOrthoFetcher`) downloads a
  bounding box of any WMS layer into a tiled GeoTIFF. The box is snapped to the
  requested resolution and split into chunks within the server's size limit.
  Chunks are fetched concurrently with retries, decoded and written in the main
  thread (rasterio datasets and the warnings filter are not thread-safe), and
  server exception reports and wrongly sized images raise `WMSError`. The Spanish
  PNOA latest mosaic and the yearly 2004-2024 archive are preconfigured.
- **`crown-dataset`** (`crown_detector.dataset.LidarLabelDatasetBuilder`) builds a
  YOLO segmentation dataset from LiDAR crown polygons and an orthophoto:
  - fixed classes `holm_oak`, `olive` and `shrub`, with shrub patches taken from
    the CHM outside every crown, from 0.5 m up to a ceiling that defaults to the
    tree class's canopy threshold (2.5 m for holm oak, 1.0 m for olive), so a
    young olive tree is never labelled as shrub;
  - a balanced spatial block split;
  - hole-free, simplified polygons;
  - a share of label-free tiles kept as negatives;
  - append mode with per-source prefixes;
  - a `tiles.csv` manifest;
  - a portable `data.yaml`.
- **`crown-train`** (`crown_detector.train`) trains with aerial-imagery defaults
  (vertical flips, `max_det=1000`, seeded and deterministic) and records the
  arguments in `run_config.json`. With `--write-cfg` it writes them as an
  Ultralytics cfg file with POSIX paths, so a cfg written on Windows runs on Linux.

### Fixed
- The package `__version__` had stayed at 0.1.0 when the project moved to 0.2.0.
  Both are now 0.3.0.

## [0.2.0] - 2026-08-11

### Fixed
- **Inference was not thread-safe.** Every worker thread called `predict()` on a
  single shared Ultralytics `YOLO` instance, which carries mutable per-call
  state; concurrent tiles could interleave and return mixed results. Each worker
  now builds its own predictor in thread-local storage. Because that means one
  copy of the weights per worker on CUDA, the default worker count is capped at
  2 for GPU runs, which also keeps a 4 GB laptop card inside its budget.
- **Failed tiles were dropped silently.** `_process_single_tile` swallowed
  `OSError`, `ValueError` and `RuntimeError` at `debug` level and returned no
  polygons. `torch.cuda.OutOfMemoryError` subclasses `RuntimeError`, so on a
  small GPU crowns simply disappeared from the inventory with no visible signal
  and the run still reported success. Failures are now counted, logged at
  `WARNING` with an actionable hint, returned in the metadata as `tiles_failed`,
  reported in the inventory summary as a coverage percentage, and
  `crown-detect` exits non-zero when any tile was lost.
- CLI and library defaults had diverged (`conf` 0.5 vs 0.25, `nms-iou` 0.40 vs
  0.50, `flush-every` 20 vs 50), so library users got materially different
  inventories from the documented ones. The CLI now reads its defaults from the
  engine signature and a test asserts they agree.
- `.gitignore` excluded `*.pt` while `models/best.pt` was tracked, so a retrained
  model would have been silently left out of `git status`.
- Broken quickstart: the README told users to `cd` into a directory name that
  does not exist.

### Added
- `tests/test_detector.py`: regression tests for the threading and
  failure-accounting behaviour, plus CLI/library default agreement. `YOLO` is
  patched out, so they run on CI without a GPU or checkpoint.

### Changed
- The README no longer presents the 357,185-stem inventory as a validation. It
  is an inference output with no ground truth, stated as a lower bound given a
  mask recall of 70.9%, and the accuracy table is labelled as validation-split
  figures with no independent test set. Two limitations added: no independent
  test set, and no field validation of the inventory.

## [0.1.0] - 2026-07-18

### Added
- Initial release: tiled YOLOv11 tree crown detection over large orthophotos.
- `crown_detector` package: tiling, geometry (NMS / polygons), detection engine,
  inventory reporter, per-crown index sampling and a CLI.
- Console entry points: `crown-detect`, `crown-indices`.
- `pyproject.toml` packaging, CI pipeline (ruff, black, mypy, pytest) and tests.

### Changed
- Converted the single-cell detection notebook into importable, typed modules.
- Replaced hard-coded absolute paths with command-line arguments.
