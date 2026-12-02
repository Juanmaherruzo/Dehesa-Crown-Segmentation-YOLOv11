"""Spatial k-fold cross-validation to choose a training configuration.

With a hundred-odd training tiles, one train/validation split is a noisy
yardstick: which blocks land in validation can move the metrics by several
points. Cross-validation averages that noise out.

* **Folds are spatial.** The tiles of the ``train`` and ``val`` splits of a
  dataset built by ``crown-dataset`` are pooled and grouped into the same
  square blocks used for the original split. Whole blocks are dealt to ``k``
  folds, largest first, each to the fold that holds the fewest tiles so far,
  so every fold validates on ground that none of its training tiles touch.
* **The test split is never used.** It stays held out to score the final
  model, retrained on all pooled tiles with the chosen configuration.
* Folds are written as image lists (``cv_fold<i>_train.txt`` /
  ``cv_fold<i>_val.txt``) and one ``cv_fold<i>.yaml`` each, in the dataset
  root, with paths relative to it, so the dataset can still be zipped and
  trained elsewhere.

``crown-cv script`` writes a shell script that trains every configuration of
a grid on every fold with the ``yolo`` command (no need to install this
package on the training machine) and skips runs already finished, so a
disconnected session can be resumed. ``crown-cv summarise`` reads the
``results.csv`` of every run and ranks the configurations by their mean
validation score across folds.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import re
import shlex
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from crown_detector.dataset import CLASSES
from crown_detector.train import AERIAL_DEFAULTS, to_yaml

logger = logging.getLogger(__name__)

POOLED_SPLITS = ("train", "val")
"""Splits pooled into the folds; ``test`` is held out."""

CV_GRID: dict[str, dict[str, Any]] = {
    "s640": {"model": "yolo26s-seg.pt", "imgsz": 640, "batch": 16},
    "m640": {"model": "yolo26m-seg.pt", "imgsz": 640, "batch": 8},
    "s1024": {"model": "yolo26s-seg.pt", "imgsz": 1024, "batch": 6},
    "s640_aug": {
        "model": "yolo26s-seg.pt",
        "imgsz": 640,
        "batch": 16,
        "scale": 0.7,
        "translate": 0.2,
        "hsv_s": 0.9,
        "hsv_v": 0.6,
    },
}
"""Default grid: model size, input resolution (small crowns gain pixels when
640 px tiles are upsampled to 1024) and stronger scale/colour augmentation
(older orthophotos differ in resolution and colour). Batch sizes fit a 24 GB
GPU; Ultralytics accumulates gradients to a nominal batch of 64, so the
learning dynamics stay comparable across batch sizes."""

METRIC_COLUMNS = {
    "precision": "metrics/precision(M)",
    "recall": "metrics/recall(M)",
    "map50": "metrics/mAP50(M)",
    "map50_95": "metrics/mAP50-95(M)",
}
"""Mask metrics of an Ultralytics ``results.csv``."""

_RUN_NAME = re.compile(r"^(?P<config>.+)_fold(?P<fold>\d+)$")


@dataclass(frozen=True)
class FoldConfig:
    """How to cut a dataset into spatial folds.

    Attributes:
        dataset_dir: Root of a dataset built by ``crown-dataset`` (with
            ``tiles.csv`` and ``images/<split>``).
        k: Number of folds.
        block_m: Side of the square blocks that are kept together; use the
            value the dataset was built with.
    """

    dataset_dir: Path
    k: int = 5
    block_m: float = 400.0

    def __post_init__(self) -> None:
        """Reject settings that cannot produce folds."""
        if self.k < 2:
            raise ValueError(f"k must be >= 2, got {self.k}")
        if self.block_m <= 0:
            raise ValueError("block_m must be positive")


@dataclass(frozen=True)
class PooledTile:
    """A tile of the pooled splits: its image path and its split block."""

    image: str
    block: tuple[int, int]


class SpatialFolds:
    """Deal the blocks of the pooled train/val tiles to ``k`` folds."""

    def __init__(self, config: FoldConfig) -> None:
        """Store the configuration; nothing is read until asked."""
        self.config = config

    def pooled_tiles(self) -> list[PooledTile]:
        """Tiles of the pooled splits, from the dataset manifest.

        Raises:
            FileNotFoundError: If the manifest or a listed image is missing.
            ValueError: If there are fewer blocks than folds.
        """
        root = self.config.dataset_dir
        manifest = root / "tiles.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest}")
        size = self.config.block_m
        tiles: list[PooledTile] = []
        with manifest.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["split"] not in POOLED_SPLITS:
                    continue
                image = f"images/{row['split']}/{row['stem']}.png"
                if not (root / image).exists():
                    raise FileNotFoundError(f"Listed image is missing: {image}")
                cx = (float(row["left"]) + float(row["right"])) / 2.0
                cy = (float(row["bottom"]) + float(row["top"])) / 2.0
                block = (math.floor(cx / size), math.floor(cy / size))
                tiles.append(PooledTile(image, block))
        n_blocks = len({t.block for t in tiles})
        if n_blocks < self.config.k:
            raise ValueError(
                f"{n_blocks} blocks cannot fill {self.config.k} folds; "
                "lower k or block_m"
            )
        return tiles

    def assign(self, tiles: Sequence[PooledTile]) -> dict[tuple[int, int], int]:
        """Fold of every block, balancing the number of tiles per fold.

        Largest blocks go first, each to the fold with the fewest tiles so far
        (ties: lowest fold index); equal-sized blocks are taken in index
        order, so the result is deterministic.
        """
        counts = Counter(t.block for t in tiles)
        load = [0] * self.config.k
        assignment: dict[tuple[int, int], int] = {}
        for block in sorted(counts, key=lambda b: (-counts[b], b)):
            fold = int(np.argmin(load))
            assignment[block] = fold
            load[fold] += counts[block]
        return assignment

    def write(self) -> list[Path]:
        """Write the image lists and one data file per fold.

        Returns:
            The ``cv_fold<i>.yaml`` paths, in fold order.
        """
        root = self.config.dataset_dir
        tiles = self.pooled_tiles()
        assignment = self.assign(tiles)
        names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
        written = []
        for fold in range(self.config.k):
            val = sorted(t.image for t in tiles if assignment[t.block] == fold)
            train = sorted(t.image for t in tiles if assignment[t.block] != fold)
            for part, images in (("train", train), ("val", val)):
                lines = "".join(f"./{image}\n" for image in images)
                (root / f"cv_fold{fold}_{part}.txt").write_text(lines, encoding="utf-8")
            data = root / f"cv_fold{fold}.yaml"
            data.write_text(
                f"# Spatial cross-validation fold {fold} of {self.config.k}.\n"
                "# The test split is held out of every fold.\n"
                f"train: cv_fold{fold}_train.txt\n"
                f"val: cv_fold{fold}_val.txt\n"
                f"names:\n{names}\n",
                encoding="utf-8",
            )
            written.append(data)
            logger.info("Fold %d: %d train / %d val tiles", fold, len(train), len(val))
        return written


def run_script(
    dataset_root: str,
    project: str,
    k: int,
    grid: dict[str, dict[str, Any]],
    base_cfg: str,
    epochs: int | None = None,
) -> str:
    """Shell script that trains every grid configuration on every fold.

    Args:
        dataset_root: Dataset root on the training machine (POSIX path).
        project: Directory that receives one run folder per configuration
            and fold, named ``<config>_fold<i>``.
        k: Number of folds.
        grid: Configuration name to argument overrides (``model`` included).
        base_cfg: Path of the base cfg file on the training machine.
        epochs: Optional override of the number of epochs for every run.

    A run that finished leaves a ``done`` marker, so the script can be
    started again after a disconnection and resumes where it stopped.
    """
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    for name, overrides in grid.items():
        for fold in range(k):
            run = f"{name}_fold{fold}"
            args = {
                "cfg": base_cfg,
                "data": f"{dataset_root}/cv_fold{fold}.yaml",
                **overrides,
                "project": project,
                "name": run,
                "exist_ok": "True",
            }
            if epochs is not None:
                args["epochs"] = epochs
            command = "yolo " + " ".join(
                f"{key}={shlex.quote(str(value))}" for key, value in args.items()
            )
            marker = shlex.quote(f"{project}/{run}/done")
            lines.append(f"[ -f {marker} ] || {{ {command} && touch {marker}; }}")
    return "\n".join(lines) + "\n"


def summarise(runs_dir: Path, primary: str = "map50") -> pd.DataFrame:
    """Rank grid configurations by their mean validation score over folds.

    For every run folder named ``<config>_fold<i>``, the epoch with the best
    ``primary`` mask metric is taken (the run's best checkpoint). Runs
    without a ``results.csv`` or without the ``done`` marker written by the
    training script (interrupted or failed runs) are skipped with a warning.

    Returns:
        One row per configuration: number of folds, and mean and standard
        deviation of every mask metric, sorted by the primary metric.
    """
    if primary not in METRIC_COLUMNS:
        raise ValueError(f"primary must be one of {sorted(METRIC_COLUMNS)}")
    rows = []
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        match = _RUN_NAME.match(run.name)
        if match is None:
            continue
        results = run / "results.csv"
        if not results.exists():
            logger.warning("No results.csv in %s; skipped", run)
            continue
        if not (run / "done").exists():
            # An interrupted or failed run has a partial results.csv; mixing it
            # in would drag its configuration down for the wrong reason.
            logger.warning("%s has no 'done' marker (unfinished); skipped", run.name)
            continue
        table = pd.read_csv(results)
        table.columns = [c.strip() for c in table.columns]
        best = table.loc[table[METRIC_COLUMNS[primary]].idxmax()]
        row: dict[str, Any] = {
            "config": match["config"],
            "fold": int(match["fold"]),
            "best_epoch": int(best["epoch"]),
        }
        row.update({key: float(best[col]) for key, col in METRIC_COLUMNS.items()})
        rows.append(row)
    if not rows:
        raise ValueError(f"No finished <config>_fold<i> runs in {runs_dir}")
    per_run = pd.DataFrame(rows)
    stats = per_run.groupby("config")[list(METRIC_COLUMNS)].agg(["mean", "std"])
    flat = cast(list[tuple[str, str]], list(stats.columns))
    stats.columns = [f"{metric}_{stat}" for metric, stat in flat]
    stats.insert(0, "folds", per_run.groupby("config")["fold"].nunique())
    return stats.sort_values(f"{primary}_mean", ascending=False).reset_index()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crown-cv", description="Spatial k-fold cross-validation."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    folds = sub.add_parser("folds", help="Write the fold lists into a dataset")
    folds.add_argument("--dataset", type=Path, required=True)
    folds.add_argument("--k", type=int, default=5)
    folds.add_argument("--block-m", type=float, default=400.0)

    script = sub.add_parser("script", help="Write the training script and cfg")
    script.add_argument("--output", type=Path, required=True, help="Script path")
    script.add_argument("--dataset-root", required=True, help="On the trainer")
    script.add_argument("--project", required=True, help="Runs dir on the trainer")
    script.add_argument("--k", type=int, default=5)
    script.add_argument("--epochs", type=int, default=None)
    script.add_argument(
        "--configs",
        nargs="+",
        default=list(CV_GRID),
        choices=list(CV_GRID),
        help="Subset of the grid to run",
    )

    summary = sub.add_parser("summarise", help="Rank configurations")
    summary.add_argument("--runs", type=Path, required=True)
    summary.add_argument("--output", type=Path, default=None)
    summary.add_argument("--primary", default="map50", choices=list(METRIC_COLUMNS))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``crown-cv`` command."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.command == "folds":
            SpatialFolds(FoldConfig(args.dataset, args.k, args.block_m)).write()
        elif args.command == "script":
            cfg_path = args.output.with_name("cv_base.yaml")
            base = {
                k: v for k, v in AERIAL_DEFAULTS.items() if k not in ("imgsz", "batch")
            }
            cfg_path.write_text(to_yaml(base), encoding="utf-8")
            remote_cfg = f"{Path(args.dataset_root).parent.as_posix()}/{cfg_path.name}"
            grid = {name: CV_GRID[name] for name in args.configs}
            args.output.write_text(
                run_script(
                    args.dataset_root,
                    args.project,
                    args.k,
                    grid,
                    remote_cfg,
                    args.epochs,
                ),
                encoding="utf-8",
                newline="\n",
            )
            logger.info(
                "Wrote %s and %s (copy the cfg to %s)",
                args.output,
                cfg_path,
                remote_cfg,
            )
        else:
            table = summarise(args.runs, args.primary)
            logger.info("%s", table.round(4).to_string(index=False))
            if args.output is not None:
                table.round(5).to_csv(args.output, index=False)
    except (OSError, ValueError) as exc:
        logger.error("Error: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
