"""Spatial cross-validation: folds, training script and summary."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from crown_detector.cv import (
    CV_GRID,
    FoldConfig,
    SpatialFolds,
    main,
    run_script,
    summarise,
)

TILE = 160.0
BLOCK = 400.0


def _dataset(root: Path, n_cols: int = 10, n_rows: int = 5) -> Path:
    """A grid of tiles: last column is ``test``, the rest train/val."""
    rows = []
    for r in range(n_rows):
        for c in range(n_cols):
            split = (
                "test" if c == n_cols - 1 else ("val" if (r + c) % 4 == 0 else "train")
            )
            stem = f"t_r{r:02d}_c{c:02d}"
            image = root / "images" / split / f"{stem}.png"
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(b"png")
            left, top = c * TILE, 10_000.0 - r * TILE
            rows.append(
                {
                    "stem": stem,
                    "split": split,
                    "left": left,
                    "bottom": top - TILE,
                    "right": left + TILE,
                    "top": top,
                }
            )
    with (root / "tiles.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


def _read_list(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").split()


def test_folds_partition_the_pooled_tiles_without_test(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    SpatialFolds(FoldConfig(root, k=3, block_m=BLOCK)).write()
    vals = [set(_read_list(root / f"cv_fold{i}_val.txt")) for i in range(3)]
    union = set().union(*vals)
    assert sum(len(v) for v in vals) == len(union) == 45  # disjoint, 9 cols x 5
    assert not any("/test/" in image for image in union)
    for i in range(3):
        train = set(_read_list(root / f"cv_fold{i}_train.txt"))
        assert train.isdisjoint(vals[i])
        assert train | vals[i] == union


def test_a_block_never_straddles_train_and_validation(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    folds = SpatialFolds(FoldConfig(root, k=3, block_m=BLOCK))
    tiles = folds.pooled_tiles()
    assignment = folds.assign(tiles)
    by_image = {t.image.split("/")[-1]: t.block for t in tiles}
    folds.write()
    for i in range(3):
        val_blocks = {
            by_image[p.split("/")[-1]] for p in _read_list(root / f"cv_fold{i}_val.txt")
        }
        assert all(assignment[b] == i for b in val_blocks)


def test_folds_are_balanced_and_deterministic(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    folds = SpatialFolds(FoldConfig(root, k=3, block_m=BLOCK))
    tiles = folds.pooled_tiles()
    first, second = folds.assign(tiles), folds.assign(tiles)
    assert first == second
    sizes = [sum(1 for t in tiles if first[t.block] == f) for f in range(3)]
    assert max(sizes) - min(sizes) <= max(
        sum(1 for t in tiles if t.block == b) for b in first
    )


def test_list_paths_are_relative_and_the_yaml_points_at_them(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    (data,) = SpatialFolds(FoldConfig(root, k=2, block_m=BLOCK)).write()[:1]
    assert all(p.startswith("./images/") for p in _read_list(root / "cv_fold0_val.txt"))
    text = data.read_text(encoding="utf-8")
    assert "train: cv_fold0_train.txt" in text
    assert "val: cv_fold0_val.txt" in text
    assert "2: shrub" in text


def test_too_few_blocks_is_an_error(tmp_path: Path) -> None:
    root = _dataset(tmp_path, n_cols=2, n_rows=1)
    with pytest.raises(ValueError, match="blocks"):
        SpatialFolds(FoldConfig(root, k=5, block_m=BLOCK)).pooled_tiles()


def test_missing_image_is_an_error(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    next((root / "images" / "train").iterdir()).unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        SpatialFolds(FoldConfig(root, k=3, block_m=BLOCK)).pooled_tiles()


def test_invalid_k_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="k must"):
        FoldConfig(tmp_path, k=1)


def test_script_runs_every_config_on_every_fold_and_resumes() -> None:
    grid = {name: CV_GRID[name] for name in ("s640", "s1024")}
    script = run_script("/content/ds", "/content/cv", 3, grid, "/content/b.yaml", 80)
    commands = [line for line in script.splitlines() if "yolo " in line]
    assert len(commands) == 6
    line = next(c for c in commands if "s1024_fold2" in c)
    assert "data=/content/ds/cv_fold2.yaml" in line
    assert "imgsz=1024" in line and "epochs=80" in line
    assert line.startswith("[ -f /content/cv/s1024_fold2/done ] ||")


def _results(run: Path, map50: list[float]) -> None:
    run.mkdir(parents=True)
    (run / "done").touch()
    pd.DataFrame(
        {
            "epoch": range(1, len(map50) + 1),
            "  metrics/precision(M)": [0.5] * len(map50),
            "metrics/recall(M)": [0.4] * len(map50),
            "metrics/mAP50(M)": map50,
            "metrics/mAP50-95(M)": [m / 2 for m in map50],
        }
    ).to_csv(run / "results.csv", index=False)


def test_summary_ranks_configs_by_mean_best_epoch(tmp_path: Path) -> None:
    _results(tmp_path / "a_fold0", [0.1, 0.6, 0.5])
    _results(tmp_path / "a_fold1", [0.2, 0.4])
    _results(tmp_path / "b_fold0", [0.7, 0.8])
    _results(tmp_path / "b_fold1", [0.6])
    (tmp_path / "b_fold2").mkdir()  # unfinished: skipped
    (tmp_path / "notes").mkdir()  # not a run
    table = summarise(tmp_path)
    assert table["config"].tolist() == ["b", "a"]
    a = table.set_index("config").loc["a"]
    assert a["map50_mean"] == pytest.approx(0.5)  # best epochs 0.6 and 0.4
    assert a["folds"] == 2
    assert table.set_index("config").loc["b", "map50_95_mean"] == pytest.approx(0.35)


def test_summary_without_runs_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No finished"):
        summarise(tmp_path)


def test_cli_folds_script_and_summary(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "ds")
    assert main(["folds", "--dataset", str(root), "--k", "3"]) == 0
    assert (root / "cv_fold2.yaml").exists()
    out = tmp_path / "run_cv.sh"
    assert (
        main(
            [
                "script",
                "--output",
                str(out),
                "--dataset-root",
                "/content/ds",
                "--project",
                "/content/cv",
                "--k",
                "3",
                "--configs",
                "s640",
            ]
        )
        == 0
    )
    assert out.read_text(encoding="utf-8").count("yolo ") == 3
    base = (tmp_path / "cv_base.yaml").read_text(encoding="utf-8")
    assert "flipud: 0.5" in base and "imgsz" not in base
    _results(tmp_path / "runs" / "s640_fold0", [0.3])
    summary = tmp_path / "summary.csv"
    assert (
        main(["summarise", "--runs", str(tmp_path / "runs"), "--output", str(summary)])
        == 0
    )
    assert summary.exists()
    assert main(["summarise", "--runs", str(tmp_path / "empty_missing")]) == 1


def test_summary_skips_unfinished_runs(tmp_path: Path) -> None:
    _results(tmp_path / "a_fold0", [0.5])
    _results(tmp_path / "a_fold1", [0.01])
    (tmp_path / "a_fold1" / "done").unlink()  # crashed after one epoch
    table = summarise(tmp_path)
    assert table.set_index("config").loc["a", "folds"] == 1
    assert table.set_index("config").loc["a", "map50_mean"] == pytest.approx(0.5)
