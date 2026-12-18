"""Stage 4: evaluate the saved GraphINR-IDS model in pure NumPy on the held-out test set."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.predictor import Predictor
from src.scoring import metrics_from_scores, per_family


def main() -> None:
    test_df = pd.read_parquet("data/prepared/test.parquet")
    p = Predictor("models")

    t0 = time.perf_counter()
    out = p.score_dataframe(test_df)
    dt = time.perf_counter() - t0
    ms_per_flow = dt * 1000.0 / max(1, len(test_df))

    y = (~test_df["is_normal"].to_numpy()).astype(int)
    labels_str = test_df["attack_cat"].to_numpy()
    tau = float(p.scorer.tau)

    m = metrics_from_scores(out["scores"], y, tau)
    pf = per_family(out["scores"], labels_str, y.astype(bool), tau)

    sq = out["sq_errors"]
    mse_benign = float(sq[y == 0].mean()) if (y == 0).any() else 0.0
    mse_attack = float(sq[y == 1].mean()) if (y == 1).any() else 0.0
    ratio = mse_attack / max(mse_benign, 1e-12)

    eval_summary = {
        "accuracy": m["accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "auroc": m["auroc"],
        "auprc": m["auprc"],
        "fpr": m["fpr"],
        "threshold": m["threshold"],
        "ms_per_flow": ms_per_flow,
        "flows_per_sec": len(test_df) / max(dt, 1e-9),
        "n_test": int(len(test_df)),
        "oov_test_flows": int(np.sum(out["oov"])),
        "attack_over_benign_mse_ratio": ratio,
    }

    Path("metrics").mkdir(exist_ok=True)
    json.dump(eval_summary, open("metrics/eval.json", "w", encoding="utf-8"), indent=2)

    lines = [
        f"GraphINR-IDS Evaluation ({p.config['data_source']} / {p.config['protocol']} / tier {p.config['tier']})",
        f"Accuracy: {m['accuracy']*100:.2f}% | Precision: {m['precision']*100:.2f}% | "
        f"Recall: {m['recall']*100:.2f}% | F1: {m['f1']*100:.2f}%",
        f"AUROC: {m['auroc']*100:.2f}% | AUPRC: {m['auprc']*100:.2f}% | "
        f"FPR: {m['fpr']*100:.2f}% | Threshold tau: {tau:.4f}",
        f"Attack/Benign MSE ratio: {ratio:.1f}x | OOV flows: {eval_summary['oov_test_flows']} | "
        f"Latency: {ms_per_flow:.4f} ms/flow",
        "",
        f"{'Attack family':<28} {'Detected':>8} {'Total':>8} {'TPR (%)':>10}",
        "-" * 58,
    ]
    for fam, stats in sorted(pf.items(), key=lambda kv: -kv[1]["tpr"]):
        lines.append(f"{fam:<28} {stats['detected']:>8d} {stats['total']:>8d} {stats['tpr']*100:>9.2f}%")
    report = "\n".join(lines) + "\n"
    Path("metrics/per_family.txt").write_text(report, encoding="utf-8")

    print(json.dumps(eval_summary, indent=2))
    print("\n" + report)


if __name__ == "__main__":
    main()
