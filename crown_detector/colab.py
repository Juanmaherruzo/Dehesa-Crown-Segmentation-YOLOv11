"""A ready-to-run Google Colab notebook for one training run.

``crown-train --write-notebook`` writes a notebook with the training arguments
embedded, so a run needs only the dataset zip in Google Drive. Four cells, each
self-contained so it still works after a kernel restart:

1. **Prepare** — mount Drive, find the dataset zip anywhere in *My Drive*,
   check its SHA-256, unzip it to the local disk (much faster than reading
   from Drive), install Ultralytics and show the GPU.
2. **Train or resume** — start training as a background process that
   survives browser disconnections; if a ``last.pt`` exists locally or in the
   Drive backup, resume from it instead.
3. **Monitor** — print the epoch and mask mAP50 every few minutes and mirror
   ``last.pt``, ``best.pt``, ``results.csv`` and the log to Drive, so a dropped
   runtime loses minutes, not hours. It keeps a cell running, which also keeps
   Colab from treating the session as idle.
4. **Test and package** — score ``best.pt`` once on the test split, zip the run
   and download it.

The notebook holds no package logic; it only drives the ``yolo`` CLI.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

ULTRALYTICS_PIN = "ultralytics>=8.4.34,<9.0.0"
DRIVE_ROOT = "/content/drive/MyDrive"


def _code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


def _markdown(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def build_notebook(
    cfg_yaml: str,
    arguments: dict[str, Any],
    dataset_zip: str,
    sha256: str | None = None,
    backup_dir: str = "crowns_runs",
    drive_file_id: str | None = None,
) -> dict[str, Any]:
    """Return the notebook (nbformat 4) as a JSON-ready dict.

    Args:
        cfg_yaml: The Ultralytics cfg text (from :func:`crown_detector.train.to_yaml`).
        arguments: The same arguments as a dict (``data``, ``project``, ``name``,
            ``imgsz``, ``max_det``, ``epochs`` are read).
        dataset_zip: File name of the dataset zip in Google Drive.
        sha256: Expected checksum of the zip (skipped when ``None``).
        drive_file_id: Drive file id of the zip; when the zip is not found by
            name it is downloaded by id through the Drive API.
        backup_dir: Folder of *My Drive* that receives the checkpoints.

    Raises:
        ValueError: If the cfg holds triple quotes, which would break the cell.
    """
    if '"""' in cfg_yaml:
        raise ValueError("cfg text cannot contain triple quotes")
    name = str(arguments["name"])
    project = str(arguments["project"])
    data = str(arguments["data"])
    dataset_dir = str(PurePosixPath(data).parent)
    epochs = int(arguments.get("epochs", 0))
    imgsz = int(arguments.get("imgsz", 640))
    max_det = int(arguments.get("max_det", 300))
    header = (
        f"RUN_NAME = {name!r}\n"
        f"RUN = pathlib.Path({project!r}) / RUN_NAME\n"
        f"BACKUP = pathlib.Path({DRIVE_ROOT!r}) / {backup_dir!r} / RUN_NAME\n"
    )
    prepare = f'''
# 1 - Prepare: Drive, dataset (checked), Ultralytics, GPU
import hashlib, pathlib, shutil, subprocess, zipfile
from google.colab import drive
drive.mount("/content/drive")
{header}DATASET_ZIP = {dataset_zip!r}
EXPECTED_SHA256 = {sha256!r}
DRIVE_FILE_ID = {drive_file_id!r}

root = pathlib.Path({DRIVE_ROOT!r})
local = pathlib.Path("/content") / DATASET_ZIP
found = [p for p in (root / "colab" / DATASET_ZIP, root / DATASET_ZIP) if p.exists()]
if not local.exists() and found:
    print("Copying", found[0])
    shutil.copy(found[0], local)
elif not local.exists() and DRIVE_FILE_ID:
    from google.colab import auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    auth.authenticate_user()
    request = build("drive", "v3").files().get_media(fileId=DRIVE_FILE_ID)
    with open(local, "wb") as handle:
        loader, done = MediaIoBaseDownload(handle, request, chunksize=1 << 26), False
        while not done:
            status, done = loader.next_chunk()
            print(f"download {{int(status.progress() * 100)}} %", flush=True)
elif not local.exists():
    found = sorted(root.rglob(DATASET_ZIP))
    assert found, f"{{DATASET_ZIP}} not found in My Drive"
    shutil.copy(found[0], local)
print("Dataset:", local, local.stat().st_size // 2**20, "MB")
if EXPECTED_SHA256:
    digest = hashlib.sha256()
    with open(local, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    ok = digest.hexdigest() == EXPECTED_SHA256
    assert ok, "Checksum mismatch: upload the zip again"
    print("Checksum OK")
if not pathlib.Path({data!r}).exists():
    zipfile.ZipFile(local).extractall("/content")
assert pathlib.Path({data!r}).exists(), "data.yaml missing after unzip"
print("Images:", sum(1 for _ in pathlib.Path({dataset_dir!r}).rglob("*.png")) +
      sum(1 for _ in pathlib.Path({dataset_dir!r}).rglob("*.jpg")))

CFG = """{cfg_yaml}"""
pathlib.Path("/content/train_cfg.yaml").write_text(CFG)
BACKUP.mkdir(parents=True, exist_ok=True)
subprocess.run('pip -q install "{ULTRALYTICS_PIN}"', shell=True, check=True)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout)
'''
    train = f"""
# 2 - Train, or resume from the last checkpoint (local or Drive backup)
import pathlib, shutil, subprocess
{header}last = RUN / "weights" / "last.pt"
if not last.exists() and (BACKUP / "weights" / "last.pt").exists():
    shutil.copytree(BACKUP, RUN, dirs_exist_ok=True)
    print("Restored the checkpoint from Drive")
command = "yolo cfg=/content/train_cfg.yaml"
if last.exists():
    command = f"yolo resume model={{last}}"
log = open("/content/train.log", "a")
process = subprocess.Popen(command, shell=True, cwd="/content", stdout=log,
                           stderr=subprocess.STDOUT, start_new_session=True)
pathlib.Path("/content/train.pid").write_text(str(process.pid))
print("Started:", command, "| pid", process.pid)
"""
    monitor = f"""
# 3 - Monitor (keep this cell running): progress + checkpoints mirrored to Drive
import csv, pathlib, shutil, subprocess, time
{header}EPOCHS = {epochs}
EVERY_S = 300

def running(pid):
    stat = pathlib.Path(f"/proc/{{pid}}/stat")
    return stat.exists() and stat.read_text().split()[2] != "Z"

pid = int(pathlib.Path("/content/train.pid").read_text())
start = time.time()
while True:
    results = RUN / "results.csv"
    if results.exists():
        with open(results) as handle:
            rows = [{{k.strip(): v for k, v in r.items()}}
                    for r in csv.DictReader(handle)]
        if rows:
            last_row = rows[-1]
            epoch = int(float(last_row["epoch"]))
            print(time.strftime("%H:%M"), f"epoch {{epoch}}/{{EPOCHS}}",
                  "| mask mAP50", last_row.get("metrics/mAP50(M)", "?"),
                  "| box mAP50", last_row.get("metrics/mAP50(B)", "?"),
                  f"| {{(time.time() - start) / 60:.0f}} min watched", flush=True)
    for item in ("weights/last.pt", "weights/best.pt", "results.csv", "args.yaml"):
        source = RUN / item
        if source.exists():
            target = BACKUP / item
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    shutil.copy2("/content/train.log", BACKUP / "train.log")
    if not running(pid):
        print("Training process finished")
        break
    time.sleep(EVERY_S)
print(subprocess.run("tail -n 20 /content/train.log", shell=True,
                     capture_output=True, text=True).stdout)
"""
    test = f"""
# 4 - Score best.pt once on the test split, zip everything and download it
import pathlib, shutil, subprocess
from google.colab import files
{header}best = RUN / "weights" / "best.pt"
assert best.exists(), "No best.pt yet"
subprocess.run(
    f"yolo segment val model={{best}} data={data} split=test "
    f"imgsz={imgsz} max_det={max_det} "
    f"project={project} name={{RUN_NAME}}_test exist_ok=True > /content/test.log 2>&1",
    shell=True,
)
print(subprocess.run("tail -n 25 /content/test.log", shell=True,
                     capture_output=True, text=True).stdout)
for log in ("/content/train.log", "/content/test.log"):
    shutil.copy2(log, RUN)
archive = shutil.make_archive(
    f"/content/{{RUN_NAME}}_results", "zip", root_dir={project!r}
)
shutil.copy2(archive, BACKUP.parent)
print("Saved to Drive:", BACKUP.parent / pathlib.Path(archive).name)
files.download(archive)
"""
    intro = f"""
# Crown segmentation training — `{name}`

1. **Runtime → Change runtime type → A100 GPU** (or L4).
2. Have `{dataset_zip}` anywhere in *My Drive* (`My Drive/colab/` is checked first).
3. Run cells 1, 2 and 3 in order. Cell 3 keeps running until training ends.
   - If the runtime drops, run 1 and 2 again: training **resumes** from the last
     checkpoint saved in `My Drive/{backup_dir}/{name}`.
4. Run cell 4, then **Runtime → Disconnect and delete runtime** (an idle A100
   still spends units).
"""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            _markdown(intro),
            _code(prepare),
            _code(train),
            _code(monitor),
            _code(test),
        ],
    }


def write_notebook(path: Path, notebook: dict[str, Any]) -> Path:
    """Write a notebook dict as an ``.ipynb`` file and return the path."""
    path.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return path
