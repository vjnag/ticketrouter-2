"""Compare live prediction logs against benign calibration flows and write reports/drift.html.

Usage: python -m monitoring.drift_report [--log logs/predictions.jsonl] [--tail 200] [--fail-on-drift]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.predictor import Predictor

BASE_MONITOR_COLS = [
    "dur", "sbytes", "dbytes", "Spkts", "Dpkts", "sttl", "Sload", "Dload",
    "Sjit", "Sintpkt", "ct_srv_dst", "anomaly_score", "oov_endpoints",
]


def reference_frame(model_dir: str = "models") -> pd.DataFrame:
    cal = pd.read_parquet("data/prepared/cal.parquet")
    p = Predictor(model_dir)
    out = p.score_dataframe(cal)
    df = cal.copy()
    df["anomaly_score"] = out["scores"]
    df["oov_endpoints"] = out["oov"].astype(int)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--tail", type=int, default=0, help="only the last N predictions")
    ap.add_argument("--fail-on-drift", action="store_true", help="exit 1 if >=50% columns drift")
    args = ap.parse_args()

    current_raw = pd.DataFrame([json.loads(line) for line in open(args.log, encoding="utf-8")])
    if args.tail:
        current_raw = current_raw.tail(args.tail)
    ref_raw = reference_frame()

    cols = [c for c in BASE_MONITOR_COLS if c in current_raw.columns and c in ref_raw.columns]
    current = current_raw[cols].reset_index(drop=True)
    reference = ref_raw[cols].reset_index(drop=True)

    snapshot = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    Path("reports").mkdir(exist_ok=True)
    snapshot.save_html("reports/drift.html")

    flagged_rate = float(current_raw["is_attack"].mean()) if "is_attack" in current_raw.columns else 0.0
    oov_rate = float(current_raw["oov_endpoints"].mean()) if "oov_endpoints" in current_raw.columns else 0.0
    print(f"compared {len(current)} live flows with {len(reference)} benign calibration rows")
    print(f"live flagged rate: {flagged_rate * 100:.2f}% | live OOV endpoint rate: {oov_rate * 100:.2f}%")

    drifted = None
    for m in snapshot.dict()["metrics"]:
        name, value = str(m.get("metric_name")), m.get("value")
        if name.startswith("DriftedColumnsCount"):
            drifted = value
            print(f"drifted columns: {int(value['count'])} of {len(cols)} (share {value['share']:.2f})")
        elif name.startswith("ValueDrift"):
            col_name = name.split("column=")[1].split(",")[0]
            print(f"  {col_name:<16} p-value {value:.4f}" + ("  DRIFT" if value < 0.05 else ""))
    print("wrote reports/drift.html")

    if args.fail_on_drift and drifted and drifted["share"] >= 0.5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
