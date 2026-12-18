"""Persist state not tracked by git between Google Colab sessions using Google Drive.

Stores:
  mlflow.db       MLflow runs + model registry (@champion)
  mlruns/         MLflow artifacts (logged pyfunc models)
  .dvc/cache/     DVC cache so `dvc repro` skips finished stages
  models/         Latest trained PyTorch + NumPy weights & calibration artifacts
  data/prepared/  Prepared train/val/cal/test parquet splits
  results/        Paper reproduction JSON outputs
  cache/          Cached dataset archives & model checkpoints
  tables/         Generated LaTeX tables
  figures/        Generated paper figures

Usage:
  python scripts/colab_state.py save
  python scripts/colab_state.py restore
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ITEMS = [
    "mlflow.db",
    "mlruns",
    ".dvc/cache",
    "models",
    "data/prepared",
    "results",
    "cache",
    "tables",
    "figures",
]
DEFAULT_DRIVE = "/content/drive/MyDrive/graphinr_ids_state"


def copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["save", "restore"])
    ap.add_argument("--drive", default=DEFAULT_DRIVE, help="state folder on Google Drive")
    args = ap.parse_args()
    repo, drive = Path("."), Path(args.drive)
    src, dst = (repo, drive) if args.action == "save" else (drive, repo)
    done = [item for item in ITEMS if copy(src / item, dst / item)]
    print(f"{args.action}: {', '.join(done) if done else 'nothing to copy'}  ({src.resolve()} -> {dst.resolve()})")


if __name__ == "__main__":
    main()
