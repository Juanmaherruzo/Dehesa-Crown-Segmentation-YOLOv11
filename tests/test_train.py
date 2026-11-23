"""Training wrapper: argument merging, the cfg file and the run record."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from crown_detector.train import (
    AERIAL_DEFAULTS,
    CrownTrainer,
    TrainConfig,
    main,
    to_yaml,
)


class _FakeResults:
    def __init__(self, save_dir: Path) -> None:
        self.save_dir = save_dir


class _FakeModel:
    """Stands in for ``ultralytics.YOLO``: records the call, trains nothing."""

    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def __init__(self, weights: str) -> None:
        self.weights = weights

    def train(self, **kwargs: Any) -> _FakeResults:
        _FakeModel.calls.append((self.weights, kwargs))
        return _FakeResults(Path(kwargs["project"]) / kwargs["name"])


def _data(tmp_path: Path) -> Path:
    data = tmp_path / "data.yaml"
    data.write_text("train: images/train\n", encoding="utf-8")
    return data


def test_aerial_defaults_suit_dense_nadir_tiles() -> None:
    assert AERIAL_DEFAULTS["max_det"] >= 1000
    assert AERIAL_DEFAULTS["flipud"] == AERIAL_DEFAULTS["fliplr"] == 0.5
    assert AERIAL_DEFAULTS["deterministic"] is True


def test_overrides_replace_defaults_and_paths_are_set(tmp_path: Path) -> None:
    cfg = TrainConfig(
        data=_data(tmp_path), project=tmp_path, device="0", overrides={"epochs": 3}
    )
    args = cfg.arguments()
    assert args["epochs"] == 3
    assert args["batch"] == AERIAL_DEFAULTS["batch"]
    assert args["data"].endswith("data.yaml")
    assert args["device"] == "0"


def test_trainer_passes_the_merged_arguments_and_records_them(tmp_path: Path) -> None:
    _FakeModel.calls.clear()
    cfg = TrainConfig(data=_data(tmp_path), project=tmp_path, overrides={"epochs": 2})
    run_dir = CrownTrainer(cfg, model_factory=_FakeModel).train()
    weights, kwargs = _FakeModel.calls[0]
    assert weights == "yolo26s-seg.pt"
    assert kwargs["epochs"] == 2
    assert "mode" not in kwargs and "task" not in kwargs
    record = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    assert record["model"] == "yolo26s-seg.pt"
    assert record["max_det"] == AERIAL_DEFAULTS["max_det"]


def test_missing_dataset_is_reported(tmp_path: Path) -> None:
    cfg = TrainConfig(data=tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        CrownTrainer(cfg, model_factory=_FakeModel).train()


def test_cfg_file_is_flat_yaml() -> None:
    text = to_yaml({"model": "m.pt", "cos_lr": True, "imgsz": 640, "flipud": 0.5})
    assert "model: m.pt\n" in text
    assert "cos_lr: true\n" in text
    assert "imgsz: 640\n" in text
    assert "flipud: 0.5\n" in text


def test_cli_writes_a_cfg_without_training(tmp_path: Path) -> None:
    out = tmp_path / "crowns.yaml"
    code = main(
        ["--data", "/content/ds/data.yaml", "--epochs", "5", "--write-cfg", str(out)]
    )
    assert code == 0
    text = out.read_text(encoding="utf-8")
    assert "data: /content/ds/data.yaml\n" in text
    assert "epochs: 5\n" in text
    assert "task: segment\n" in text


def test_cli_fails_cleanly_without_a_dataset(tmp_path: Path) -> None:
    assert main(["--data", str(tmp_path / "missing.yaml")]) == 1


def test_cli_writes_a_colab_notebook(tmp_path: Path) -> None:
    import ast
    import json

    out = tmp_path / "train.ipynb"
    code = main(
        [
            "--data",
            "/content/crowns_v2/data.yaml",
            "--project",
            "/content/runs",
            "--name",
            "crowns_v2_s1024",
            "--imgsz",
            "1024",
            "--epochs",
            "80",
            "--write-notebook",
            str(out),
            "--dataset-sha256",
            "ab" * 32,
        ]
    )
    assert code == 0
    notebook = json.loads(out.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    cells = [
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    ]
    assert len(cells) == 4
    for source in cells:
        ast.parse(source)  # every cell is valid Python
    prepare, train, monitor, test = cells
    assert "'crowns_v2.zip'" in prepare and "ab" * 32 in prepare
    assert "imgsz: 1024" in prepare and "max_det: 1500" in prepare
    assert "yolo resume" in train and "start_new_session=True" in train
    assert "EPOCHS = 80" in monitor and "weights/last.pt" in monitor
    assert "split=test" in test and "imgsz=1024 max_det=1500" in test
