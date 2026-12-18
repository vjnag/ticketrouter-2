"""Label-free burn-in recalibration under distribution shift (Section 6.4.1).

Re-estimates per-feature residual statistics (mu_k, sigma_k) AND threshold tau
from a burn-in window of earliest benign deployment flows, directly addressing
the paper's finding that threshold-only recalibration fails under drift.

Usage:
  python -m monitoring.recalibrate --burn-in 500
  python -m monitoring.recalibrate --burn-in 500 --threshold-only   # for comparison
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.predictor import Predictor
from src.scoring import metrics_from_scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/prepared/test.parquet", help="parquet file containing deployment flows")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--burn-in", type=int, default=500, help="earliest B benign flows used for recalibration")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--threshold-only", action="store_true", help="only re-derive tau, leaving (mu_k, sigma_k) fixed")
    ap.add_argument("--dry-run", action="store_true", help="evaluate without overwriting models/artifacts.json")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    p = Predictor(model_dir)
    df = pd.read_parquet(args.source).sort_values("Stime", kind="stable").reset_index(drop=True)

    benign_idx = np.where(df["is_normal"].to_numpy())[0]
    if len(benign_idx) <= args.burn_in + 10:
        raise RuntimeError(f"Need > {args.burn_in + 10} benign flows in {args.source}, found {len(benign_idx)}")

    burn = benign_idx[: args.burn_in]
    keep = np.setdiff1d(np.arange(len(df)), burn, assume_unique=False)
    burn_df = df.iloc[burn]
    eval_df = df.iloc[keep]
    y_eval = (~eval_df["is_normal"].to_numpy()).astype(int)

    before = p.score_dataframe(eval_df)
    m_before = metrics_from_scores(before["scores"], y_eval, float(p.scorer.tau))

    X_burn = burn_df[p.feature_names].to_numpy(dtype=np.float32)
    info = p.recalibrate(
        X_burn,
        burn_df["srcip"].to_numpy(),
        burn_df["dstip"].to_numpy(),
        burn_df["Stime"].to_numpy(dtype=np.float64),
        update_stats=not args.threshold_only,
        alpha=args.alpha,
    )
    after = p.score_dataframe(eval_df)
    m_after = metrics_from_scores(after["scores"], y_eval, float(p.scorer.tau))

    print(
        f"Before recalibration: F1={m_before['f1']*100:.2f}% AUROC={m_before['auroc']*100:.2f}% "
        f"FPR={m_before['fpr']*100:.2f}% (tau={m_before['threshold']:.4f})"
    )
    print(
        f"After recalibration (B={args.burn_in}, update_stats={not args.threshold_only}): "
        f"F1={m_after['f1']*100:.2f}% AUROC={m_after['auroc']*100:.2f}% "
        f"FPR={m_after['fpr']*100:.2f}% (tau={info['threshold']:.4f})"
    )

    if not args.dry_run:
        art_path = model_dir / "artifacts.json"
        backup_path = model_dir / "artifacts.pre_recal.json"
        if not backup_path.exists():
            shutil.copy2(art_path, backup_path)
        json.dump(p.artifacts, open(art_path, "w", encoding="utf-8"), indent=2)
        print(f"Updated {art_path}")


if __name__ == "__main__":
    main()
