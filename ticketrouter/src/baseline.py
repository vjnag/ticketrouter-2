"""Stage 2: fit one-class baselines on the identical benign split and threshold rule."""
from __future__ import annotations

import json
import time
from pathlib import Path

import mlflow
import pandas as pd
import yaml

from src.baselines_lib import run_baseline
from src.features import MinMax
from src.tracking import setup_mlflow


def main() -> None:
    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    meta = json.load(open("data/prepared/meta.json", encoding="utf-8"))
    feat_cols = meta["feature_names"]
    alpha = float(params["scoring"]["alpha"])
    seed = int(params["train"]["seed"])
    device = str(params["train"].get("device", "auto"))
    methods = params.get("baseline", {}).get("methods", ["Isolation Forest", "Dense Autoencoder"])

    train_df = pd.read_parquet("data/prepared/train.parquet")
    cal_df = pd.read_parquet("data/prepared/cal.parquet")
    test_df = pd.read_parquet("data/prepared/test.parquet")

    scaler = MinMax().fit(train_df[feat_cols].to_numpy(dtype="float32"))
    X_tr = scaler(train_df[feat_cols].to_numpy(dtype="float32"))
    X_cal = scaler(cal_df[feat_cols].to_numpy(dtype="float32"))
    X_te = scaler(test_df[feat_cols].to_numpy(dtype="float32"))
    y_te = (~test_df["is_normal"].to_numpy()).astype(int)
    labels_str = test_df["attack_cat"].to_numpy()

    setup_mlflow()
    per_method = {}
    t0 = time.time()
    for name in methods:
        with mlflow.start_run(run_name=f"baseline-{name.lower().replace(' ', '-')}"):
            res, _ = run_baseline(
                name,
                X_tr,
                X_cal,
                X_te,
                y_te,
                seed=seed,
                alpha=alpha,
                labels_str=labels_str,
                device=device,
            )
            mlflow.log_params({
                "model": name,
                "data_source": meta["source"],
                "protocol": meta["protocol"],
                "tier": meta["tier"],
                "n_features": len(feat_cols),
                "alpha": alpha,
                "seed": seed,
            })
            mlflow.log_metrics({
                k: float(res[k])
                for k in ("accuracy", "precision", "recall", "f1", "auroc", "auprc", "fpr", "wall_clock_s")
            })
            per_method[name] = res

    best_name = max(per_method, key=lambda k: per_method[k]["f1"])
    best = per_method[best_name]
    out = {
        "best_method": best_name,
        "accuracy": best["accuracy"],
        "precision": best["precision"],
        "recall": best["recall"],
        "f1": best["f1"],
        "auroc": best["auroc"],
        "auprc": best["auprc"],
        "fpr": best["fpr"],
        "train_seconds": time.time() - t0,
        "per_method": per_method,
    }
    Path("metrics").mkdir(exist_ok=True)
    json.dump(out, open("metrics/baseline.json", "w", encoding="utf-8"), indent=2)
    print(f"baseline best={best_name} f1={best['f1']:.4f} auroc={best['auroc']:.4f} fpr={best['fpr']:.4f}")


if __name__ == "__main__":
    main()
