"""Stage the @champion GraphINR-IDS model + NumPy serving code into one build folder."""
from __future__ import annotations

import shutil
from pathlib import Path

import mlflow

from src.tracking import setup_mlflow

MODEL_NAME = "graphinr-ids"
SERVE_SRC = ["__init__.py", "features.py", "scoring.py", "predictor.py"]


def stage(dest: Path, alias: str = "champion") -> Path:
    setup_mlflow()
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "src").mkdir(parents=True)

    local = Path(mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@{alias}"))
    candidates = [local / "artifacts" / "models", local / "artifacts" / "model_dir", local / "models", local]
    model_src = next((c for c in candidates if (c / "weights.npz").exists()), None)
    if model_src is None:
        raise FileNotFoundError(f"Could not locate weights.npz inside downloaded artifact {local}")

    shutil.copytree(model_src, dest / "models")
    for f in SERVE_SRC:
        shutil.copy(Path("src") / f, dest / "src" / f)
    shutil.copytree("app", dest / "app", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ["Dockerfile", "requirements-serve.txt"]:
        shutil.copy(f, dest / f)
    return dest
