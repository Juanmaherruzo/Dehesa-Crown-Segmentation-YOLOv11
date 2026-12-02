# Dehesa Tree Crown Segmentation (YOLOv11)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-brightgreen)
![YOLOv11](https://img.shields.io/badge/YOLOv11-Ultralytics%208.4%2B-FF5A00)
[![Dataset](https://img.shields.io/badge/Dataset-Annotation_station-8E3CF7)](https://github.com/Juanmaherruzo/annotation_station/tree/main)
[![CI](https://github.com/Juanmaherruzo/Dehesa-Crown-Segmentation-YOLOv11/actions/workflows/ci.yml/badge.svg)](https://github.com/Juanmaherruzo/Dehesa-Crown-Segmentation-YOLOv11/actions/workflows/ci.yml)

Instance segmentation of individual tree crowns in Mediterranean Dehesa ecosystems. Processes large aerial orthophotos tile-by-tile and exports georeferenced crown polygons to GeoPackage for direct use in QGIS or ArcGIS.

> **Work in progress — a better model is on the way.** A new model trained on a
> larger LiDAR-labelled dataset of dehesas and olive groves, which also tells
> holm oaks from olives, is being validated and will replace `models/best.pt`.

![Detected crowns overlaid on orthophoto in QGIS](Example_1.png)

---

## Features

| Capability | Description |
| :--- | :--- |
| **Out-of-core tiling** | Sliding-window sampler handles orthophotos of any size without loading the full image into RAM |
| **Instance segmentation** | YOLOv11n-seg produces a pixel-level mask for each individual crown |
| **Georeferencing** | Affine transform maps pixel masks to real-world CRS polygons, preserving the raster's coordinate reference system |
| **Seamless stitching** | Overlapping tiles whose cores partition the image: each crown is kept once, by the tile that holds it whole; a spatial NMS removes any residual duplicate |
| **Per-tree biometrics** | Crown area (m²), estimated diameter (m), centroid coordinates (X/Y) |
| **Stand-level metrics** | Tree density (stems/ha), Fractional Canopy Cover (%), diameter statistics |
| **GIS export** | GeoPackage (.gpkg) compatible with QGIS and ArcGIS |

---

## How It Works

```
Orthophoto (.tif)
      │
      ▼
 TilingSampler ──► 640×640 px windows, 100 px overlap, one core per tile
      │
      ▼
 CrownDetectionEngine  ←── YOLOv11n-seg weights
      │  per tile: read → infer at the training imgsz → mask-to-polygon
      │  (affine) → keep the crowns whose centroid lies in the tile core
      │  parallel threads, each with its own rasterio handle
      │
      ▼
 Vectorised NMS  (safety net: spatial join + IoU threshold)
      │
      ▼
 InventoryReporter
      ├── diameter filter
      ├── forest statistics
      └── GeoPackage export
```

---

## Installation

**1. Clone**
```bash
git clone https://github.com/Juanmaherruzo/Dehesa-Crown-Segmentation-YOLOv11.git
cd Dehesa-Crown-Segmentation-YOLOv11
```

**2. Install PyTorch** (match your CUDA version — check with `nvidia-smi`)
```bash
# CUDA 12.6
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
# CPU only
pip install torch torchvision torchaudio
```

**3. Install the package** (dependencies come from `pyproject.toml`)
```bash
pip install -e ".[dev]"
# or, faster, with uv:
uv venv && uv pip install -e ".[dev]"
```

---

## Usage

Installing the package exposes five console commands: two for inference, below, and three for building training data (see *Training data from airborne LiDAR*):

```bash
# Detect crowns in an orthophoto and export a GeoPackage
crown-detect --image orthophoto.tif --model models/best.pt --output crowns.gpkg

# Sample multispectral index values (NDVI, EVI, ...) at each crown centroid
crown-indices --gpkg crowns.gpkg --index-dir ./indices
```

Key `crown-detect` options and their effect:

| Flag | Default | Notes |
| :--- | :---: | :--- |
| `--tile-size` | `640` | Pixels read per tile: use the tile size of the training dataset (`960` for the `Nano_3_960` model) |
| `--overlap` | `100` | Crowns narrower than this (100 px = 25 m at 0.25 m) are never split or duplicated |
| `--imgsz` | from the model | Model input size; by default the `imgsz` the checkpoint was trained with |
| `--conf` | `0.50` | Lower → more detections, more false positives |
| `--nms-iou` | `0.40` | Safety net after stitching: IoU above this → duplicate, keep the larger polygon |
| `--min-diameter` | `3.0` | Hard filter: discard crowns narrower than this (m) |
| `--workers` | `-1` | Parallel threads (`-1` = one per core, capped at 2 on CUDA) |

These defaults are read from `CrownDetectionEngine`, so the library and the CLI
cannot drift apart; a test asserts it.

**On workers and VRAM.** Each worker thread builds its own YOLO predictor,
because an Ultralytics model is not safe to call concurrently from several
threads. On CUDA that means one copy of the weights per worker, so `-1` is
capped at 2 to keep a 4 GB laptop GPU inside its budget. Raise it explicitly
(`--workers 4`) if you have the memory.

**On completeness.** A tile that fails is counted, logged at `WARNING`, and
reported in the inventory summary as a coverage percentage; `crown-detect` exits
non-zero if any tile was lost. A stem count from a run that dropped tiles is a
lower bound, and the tool says so rather than reporting success.

## Training data from airborne LiDAR

Hand-drawn crowns are the bottleneck of any crown segmenter. Three more commands
build the training set **from airborne LiDAR instead**: crowns delineated on a
canopy height model (for example with
[LiDAR-Carbon-Stock](https://github.com/Juanmaherruzo/LiDAR-Carbon-Stock)) become
the labels of orthophoto tiles of the same area.

```bash
# 1. Fetch the orthophoto over the LiDAR extent (Spanish PNOA via the IGN WMS:
#    the latest mosaic, or any year from 2004 to 2024 with --layer pnoa-YYYY)
crown-fetch-ortho --like CHM.tif --layer pnoa-latest --resolution 0.25   --output ortho.tif

# 2. Cut labelled tiles: crowns as trees, low CHM patches as shrubs (below
#    2.5 m for holm oak, 1.0 m for olive: the canopy threshold of each class)
crown-dataset --image ortho.tif --crowns trees.gpkg --chm CHM.tif   --tree-class holm_oak --output datasets/crowns

#    Per-crown classes from an attribute (holm_oak / olive / ignore): tiles that
#    touch an 'ignore' crown (a tree of neither class) are left out
#    crown-dataset ... --class-field label
#    A second source (another area, or olive groves) appends to the same dataset
crown-dataset --image ortho_olive.tif --crowns trees_olive.gpkg --chm CHM_olive.tif   --tree-class olive --output datasets/crowns --prefix olivar

# 3. Train with aerial-imagery defaults, or write them as a cfg for another machine
crown-train --data datasets/crowns/data.yaml --model yolo26s-seg.pt
crown-train --data /content/crowns/data.yaml --write-cfg crowns.yaml
#    ...then, on that machine: yolo cfg=crowns.yaml
```

**Classes are fixed** (`0 holm_oak`, `1 olive`, `2 shrub`), so datasets from
different sources merge safely.
- **Why shrubs are labelled.** In RGB, shrubs and small crowns look alike: on the
  first study area, mean pixel luminance was 83 over tree crowns, 81 over shrubs and
  117 over bare ground. Left unlabelled, shrubs would teach the model to call some
  crowns background. LiDAR height separates them, so the image model can learn the
  difference.
- **Splits are spatial.** Whole blocks of tiles are dealt to train, validation and
  test, so no evaluation tile sits next to a training tile of the same block.
- **Polygons have no holes.** A YOLO polygon cannot represent one, so a shrub patch
  wrapped around a crown would otherwise cover it. Patches are cut into hole-free
  pieces.
- **Registration.** Check it before trusting the labels. On the first area, phase
  correlation between the LiDAR canopy and the orthophoto found offsets of 0-1 m in
  every quadrant.

**`crown-train` differs from the Ultralytics defaults** in three ways:
- vertical flips, which are as valid as horizontal ones in nadir views;
- `max_det=1500`, because a dense olive-grove tile holds up to about 1,100 crowns and
  the default cap of 300 would silently truncate validation;
- a seeded, deterministic run, whose merged arguments are saved as
  `run_config.json`.

### Choosing a configuration by spatial cross-validation

```bash
crown-cv folds --dataset datasets/crowns --k 5        # cv_fold<i>.yaml + lists
crown-cv script --dataset-root /content/crowns --project /content/cv_runs   --output run_cv.sh                                   # also writes cv_base.yaml
#   ...on the GPU machine: bash run_cv.sh   (re-run it to resume)
crown-cv summarise --runs cv_runs --output cv_summary.csv
```

**How the folds are built.** The train and validation tiles are pooled. Whole
spatial blocks are then dealt to the folds, so every fold validates on ground that
none of its training tiles touch. The test split stays out of every fold.

**What to do with the result.** Retrain the best configuration on all pooled tiles,
then score it once on the test split with `crown-evaluate`.

**What it does not tell you.** Cross-validation within one site measures how
stable a configuration is on that site, not how well it transfers to others. For
that, leave whole sites out.

### Evaluating a model against LiDAR

```bash
crown-detect --image ortho.tif --model best.pt --output crowns.gpkg
crown-evaluate --predictions crowns.gpkg --reference trees.gpkg   --tiles datasets/crowns/tiles.csv --split test --parcels parcels.gpkg   --output-dir eval/
```

Only the tiles of the chosen split are scored, so the model is judged on ground it
never saw in training.

**Detection.** Predicted and LiDAR crown centroids are paired one-to-one, closest
first, within `--max-distance` (default 2 m). The report gives precision, recall
and F1, plus recall by crown diameter.

**Crowns.** Over the matched pairs, the report gives the RMSE and bias of the
crown diameter and the IoU of the polygons.

**Per parcel or per tile.** The report compares the stem count and the canopy
cover with the reference.

**Systematic offset.** The report also gives the median offset between
predictions and reference. A large one flags a misregistered orthophoto, or a
model that segments crowns together with their shadows.

The outputs are:
- `metrics.json`;
- `units.csv`;
- `matches.gpkg`, with TP/FP/FN layers to inspect in a GIS.

The reference is a LiDAR delineation, not field truth. Multi-stemmed trees and
touching crowns can be split or merged differently by the two methods.

---

## Output

The exported GeoPackage contains one polygon per detected crown:

![GeoPackage attribute table](Data_example_output.png)

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | Integer | Sequential tree identifier |
| `area_sqm` | Float | Crown area in m² |
| `crown_diam_m` | Float | Estimated diameter: 2 · √(area / π) |
| `coord_x` | Float | Centroid X in raster CRS units |
| `coord_y` | Float | Centroid Y in raster CRS units |
| `class_id`, `class_name` | Integer, Text | Class predicted by the model (e.g. `holm_oak`, `olive`, `shrub`) |
| `confidence` | Float | Score of the detection |
| `geometry` | Polygon | Georeferenced crown polygon in raster CRS |

Shrub detections of a multi-class model are exported with their class, but they
are left out of the stem count, density, canopy cover and diameter statistics.

---

## Results

Two different things are reported below, and they should not be conflated: what
the model *scores* against annotated ground truth, and what it *produced* when
run over a large orthophoto. Only the first is a measure of accuracy.

### Model accuracy — validation split · 200 epochs · `yolo11n-seg` · 960 px

![Training curves](models/Nano_3_960/results.png)

| Metric | Box | Mask |
| :--- | :---: | :---: |
| **Precision** | 77.9 % | 76.9 % |
| **Recall** | 71.8 % | 70.9 % |
| **mAP@50** | 76.6 % | 75.5 % |
| **mAP@50-95** | 51.6 % | 42.3 % |

These are **validation-split figures** — the same split used to select the
checkpoint — not an independent test set, so read them as an optimistic estimate.
A mask mAP@50-95 of 42.3 % is modest: see *Known Limitations*.

![Validation tile predictions](models/Nano_3_960/val_batch0_pred.jpg)

### Independent check against airborne LiDAR

The same checkpoint was scored with `crown-evaluate` on a different dehesa area.
The test area is 38.4 ha (15 tiles) from the spatial test split, with 1,217
LiDAR-delineated trees and a 2025 PNOA orthophoto at 25 cm.

| Metric | 2 m matching | 4 m matching |
| :--- | :---: | :---: |
| Precision | 19.5 % | 63.9 % |
| Recall | 9.9 % | 32.9 % |
| Stem count bias per parcel | -28.9 % | -28.9 % |
| Crown diameter bias | +1.43 m | +0.99 m |

**Most of the gap is the domain shift and the shadows.** The predictions sit a
median 2.8 m west of the LiDAR crowns. In the orthophoto, greenness peaks within
0.5 m of the LiDAR crowns while darkness peaks 3.5 m to the west. The model has
learned to segment each crown together with its shadow, which moves its centroid
and inflates its diameter.

The image data is not at fault: the LiDAR labels sit on the visible green crown,
so a model trained on them does not inherit the bias. Treat the validation-split
figures above as specific to the original annotation.

### Inventory output — 14,506 ha study area · 25 cm/px GSD

The run below is an **inference output, not a validation**: there is no
ground-truth stem count for these 14,506 ha, so the figures describe what the
model produced, not how right it was. Accuracy is the table above.

| Metric | Value |
| :--- | :--- |
| **Detected stems** | 357,185 |
| **Tree density** | 24.62 stems/ha |
| **Canopy Cover (FCC)** | 11.48 % |
| **Mean crown diameter** | 7.35 m |
| **Std dev (diameter)** | 2.30 m |
| **Median crown diameter** | 7.16 m |
| **Max crown diameter** | 18.88 m |

The figures are internally consistent: 24.62 stems/ha at a 7.35 m mean crown
diameter implies ~10.5 % cover, against the 11.48 % measured from the polygons.
Given a mask recall of 70.9 %, the true stem count is very likely **higher** than
357,185; treat it as a lower bound rather than a census.

---

## Known Limitations

- **Geographic scope** — Trained on Dehesa *encinar* (holm oak) landscapes in southwestern Spain. Performance on other forest types, species compositions, or regions has not been validated.
- **Resolution dependency** — Optimised for 25 cm/px GSD at 960 px tile size. Results may degrade at significantly different ground sampling distances.
- **Single class** — Detects one class (`Copa`). Does not distinguish species, health status, or age class.
- **Dense canopy** — Heavy crown overlap may produce merged or missed detections.
- **Model scale** — Uses the `Nano` variant (`yolo11n-seg`) for speed. Larger YOLO variants are expected to improve recall in structurally complex scenes.
- **Low accuracy** — Performance metrics fall significantly below the expected baseline for a segmentation project. To achieve improvements, greater volume and variance in the training data are required.
- **No independent test set** — Reported metrics come from the validation split used for model selection, so they are an optimistic estimate of performance on unseen data.
- **No field validation** — The 14,506 ha inventory has never been checked against ground-truth stem counts or field plots. It is a model output, not a verified census.

---

## Contributing

Contributions are welcome. Areas of particular interest:

- Models trained on larger or more diverse Dehesa datasets
- Multi-species or health-status classification
- Lightweight inference path for field / CPU-only deployment

Please open an issue or submit a pull request.

---
## Citation

If you use this work in your research, please cite:

```bibtex
@software{herruzo2026dehesacrowns,
  author = {Herruzo, Juan Manuel},
  title  = {Dehesa Tree Crown Segmentation (YOLOv11)},
  year   = {2026},
  url    = {https://github.com/Juanmaherruzo/Dehesa-Crown-Segmentation-YOLOv11}
}
```

---

## Contact
**Juan Manuel Herruzo**  
juanmherruzo@gmail.com

---

## License

Code: **MIT License** — see [LICENSE](LICENSE).  
