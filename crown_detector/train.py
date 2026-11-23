"""Train a crown segmentation model with settings suited to aerial orthophotos.

The defaults differ from the Ultralytics ones where nadir imagery calls for it:

* **Vertical flips** are as valid as horizontal ones in a top-down view.
* **``max_det=1500``**: a 640 px tile of a dense olive grove holds up to about
  1,100 crowns, and the default cap of 300 would silently truncate validation and
  bias every metric downwards.
* **Scale jitter** of ±50 % spans the 25-50 cm pixels of historical archives.
* Training is **seeded and deterministic**, and the merged arguments are saved
  next to the run so that any result can be reproduced.

``--write-cfg`` writes the same arguments as an Ultralytics ``cfg`` file, so
the run can be launched on a machine where this package is not installed
(``yolo cfg=crowns.yaml data=... model=...``). ``--write-notebook`` embeds them
in a ready-to-run Google Colab notebook (:mod:`crown_detector.colab`) that
checks the dataset, trains in the background, mirrors checkpoints to Drive and
resumes after a dropped runtime.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

AERIAL_DEFAULTS: dict[str, Any] = {
    "task": "segment",
    "mode": "train",
    "imgsz": 640,
    "epochs": 150,
    "patience": 30,
    "batch": 16,
    "cos_lr": True,
    "fliplr": 0.5,
    "flipud": 0.5,
    "degrees": 0.0,
    "scale": 0.5,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "max_det": 1500,
    "seed": 0,
    "deterministic": True,
    "cache": True,
    "plots": True,
}
"""Training arguments for nadir orthophoto tiles (see the module docstring)."""

ModelFactory = Callable[[str], Any]


@dataclass(frozen=True)
class TrainConfig:
    """One training run.

    Attributes:
        data: The dataset's ``data.yaml``.
        model: Weights or architecture to start from (e.g. ``yolo26s-seg.pt``
            for pretrained weights, ``yolo26s-seg.yaml`` for scratch).
        project: Directory under which the run folder is created.
        name: Run folder name.
        device: Torch device (``None``: Ultralytics picks one).
        overrides: Arguments that replace :data:`AERIAL_DEFAULTS`.
    """

    data: Path
    model: str = "yolo26s-seg.pt"
    project: Path = Path("runs/crowns")
    name: str = "train"
    device: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)

    def arguments(self) -> dict[str, Any]:
        """Return the merged keyword arguments for ``YOLO.train``."""
        args = {**AERIAL_DEFAULTS, **self.overrides}
        # POSIX paths: a cfg written on Windows must still work on Linux.
        args.update(
            data=self.data.as_posix(), project=self.project.as_posix(), name=self.name
        )
        if self.device is not None:
            args["device"] = self.device
        return args


def to_yaml(arguments: dict[str, Any]) -> str:
    """Serialise flat arguments as an Ultralytics ``cfg`` file."""

    def render(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    lines = [f"{key}: {render(value)}" for key, value in arguments.items()]
    return "# Crown segmentation on aerial orthophotos.\n" + "\n".join(lines) + "\n"


def _default_factory(model: str) -> Any:
    from ultralytics import YOLO  # type: ignore[attr-defined]

    return YOLO(model)


class CrownTrainer:
    """Run one training and record exactly how it was configured."""

    def __init__(
        self, config: TrainConfig, model_factory: ModelFactory | None = None
    ) -> None:
        """Store the configuration and the model constructor."""
        self.config = config
        self._factory = model_factory or _default_factory

    def train(self) -> Path:
        """Train, then write ``run_config.json`` into the run directory.

        Returns:
            The run directory.

        Raises:
            FileNotFoundError: If the dataset's ``data.yaml`` does not exist.
        """
        cfg = self.config
        if not cfg.data.exists():
            raise FileNotFoundError(f"Dataset not found: {cfg.data}")
        arguments = cfg.arguments()
        arguments.pop("mode", None)
        arguments.pop("task", None)
        model = self._factory(cfg.model)
        logger.info("Training %s on %s", cfg.model, cfg.data)
        results = model.train(**arguments)
        save_dir = Path(getattr(results, "save_dir", cfg.project / cfg.name))
        save_dir.mkdir(parents=True, exist_ok=True)
        record = {"model": cfg.model, **arguments}
        (save_dir / "run_config.json").write_text(
            json.dumps(record, indent=2, default=str), encoding="utf-8"
        )
        return save_dir


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    names = ("epochs", "imgsz", "batch", "patience", "seed")
    return {n: getattr(args, n) for n in names if getattr(args, n) is not None}


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``crown-train`` command."""
    parser = argparse.ArgumentParser(
        prog="crown-train",
        description="Train a crown segmentation model with aerial-imagery defaults.",
    )
    parser.add_argument("--data", type=Path, required=True, help="data.yaml")
    parser.add_argument("--model", default="yolo26s-seg.pt")
    parser.add_argument("--project", type=Path, default=Path("runs/crowns"))
    parser.add_argument("--name", default="train")
    parser.add_argument("--device", default=None)
    for name in ("epochs", "imgsz", "batch", "patience", "seed"):
        parser.add_argument(f"--{name}", type=int, default=None)
    parser.add_argument(
        "--write-cfg",
        type=Path,
        default=None,
        help="Write the arguments as an Ultralytics cfg file instead of training",
    )
    parser.add_argument(
        "--write-notebook",
        type=Path,
        default=None,
        help="Write a ready-to-run Colab notebook instead of training",
    )
    parser.add_argument(
        "--dataset-zip", default=None, help="Dataset zip name in Google Drive"
    )
    parser.add_argument("--dataset-sha256", default=None)
    parser.add_argument("--dataset-drive-id", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = TrainConfig(
        data=args.data,
        model=args.model,
        project=args.project,
        name=args.name,
        device=args.device,
        overrides=_overrides(args),
    )
    try:
        if args.write_notebook is not None:
            from .colab import build_notebook, write_notebook

            arguments = {"model": config.model, **config.arguments()}
            zip_name = args.dataset_zip or f"{config.data.parent.name}.zip"
            notebook = build_notebook(
                to_yaml(arguments),
                arguments,
                zip_name,
                args.dataset_sha256,
                drive_file_id=args.dataset_drive_id,
            )
            write_notebook(args.write_notebook, notebook)
            logger.info("Wrote %s (dataset %s)", args.write_notebook, zip_name)
            return 0
        if args.write_cfg is not None:
            arguments = {"model": config.model, **config.arguments()}
            args.write_cfg.write_text(to_yaml(arguments), encoding="utf-8")
            logger.info("Wrote %s", args.write_cfg)
            return 0
        run_dir = CrownTrainer(config).train()
    except (OSError, ValueError) as exc:
        logger.error("Error: %s", exc)
        return 1
    logger.info("Run saved to %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
