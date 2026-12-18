"""Stage 5: release gate + MLflow model registry (@champion alias)."""
from __future__ import annotations

import json
import sys

import mlflow
import yaml
from mlflow import MlflowClient

from src.tracking import setup_mlflow

MODEL_NAME = "graphinr-ids"


def main() -> None:
    gate = yaml.safe_load(open("params.yaml", encoding="utf-8"))["gate"]
    ev = json.load(open("metrics/eval.json", encoding="utf-8"))
    base = json.load(open("metrics/baseline.json", encoding="utf-8"))
    cfg = json.load(open("models/config.json", encoding="utf-8"))

    checks = {
        f"f1 {ev['f1']:.3f} >= min_f1 {gate['min_f1']}": ev["f1"] >= gate["min_f1"],
        f"auroc {ev['auroc']:.3f} >= min_auroc {gate['min_auroc']}": ev["auroc"] >= gate["min_auroc"],
        f"fpr {ev['fpr']:.3f} <= max_fpr {gate['max_fpr']}": ev["fpr"] <= gate["max_fpr"],
        f"f1 {ev['f1']:.3f} >= baseline {base['f1']:.3f} - {gate['max_f1_gap_to_baseline']}": (
            ev["f1"] >= base["f1"] - gate["max_f1_gap_to_baseline"]
        ),
    }
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    passed = all(checks.values())
    json.dump({"passed": passed, "checks": checks}, open("metrics/gate.json", "w", encoding="utf-8"), indent=2)
    if not passed:
        sys.exit(1)

    if gate.get("register", True):
        setup_mlflow()
        run_id = cfg["mlflow_run_id"]
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({
                f"eval_{k}": float(v)
                for k, v in ev.items()
                if isinstance(v, (int, float))
            })
        mv = mlflow.register_model(cfg["mlflow_model_uri"], MODEL_NAME)
        MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        print(f"registered {MODEL_NAME} v{mv.version} as @champion")


if __name__ == "__main__":
    main()
