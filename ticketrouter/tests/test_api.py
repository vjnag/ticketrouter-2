"""API, behavioural, recalibration, and NumPy-vs-PyTorch parity tests (require models/)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app, predictor

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["n_features"] == len(predictor.feature_names)


def test_predict_flow_and_log(tmp_path, monkeypatch):
    monkeypatch.setattr("app.main.LOG_PATH", tmp_path / "p.jsonl")
    payload = {
        "srcip": "10.0.1.1",
        "dstip": "172.16.0.10",
        "stime": 1421927450.0,
        "features": {
            "dur": 0.14, "sbytes": 1100, "dbytes": 2600, "Spkts": 10, "Dpkts": 12,
            "sttl": 64, "dttl": 60, "smeansz": 110, "dmeansz": 216, "Sload": 62857.0,
        },
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in ("Normal", "Attack")
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top_features"]) == 5
    assert (tmp_path / "p.jsonl").exists()


@pytest.mark.parametrize("payload", [{}, {"features": {}}, {"srcip": "10.0.0.1"}])
def test_predict_rejects_bad_input(payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_attack_flow_scores_higher_than_benign():
    test_df = pd.read_parquet("data/prepared/test.parquet")
    benign_row = test_df[test_df["is_normal"]].iloc[0]
    attack_row = test_df[~test_df["is_normal"]].iloc[0]

    b_out = predictor.predict_flow(
        {c: float(benign_row[c]) for c in predictor.feature_names},
        srcip=str(benign_row["srcip"]),
        dstip=str(benign_row["dstip"]),
        stime=float(benign_row["Stime"]),
    )
    a_out = predictor.predict_flow(
        {c: float(attack_row[c]) for c in predictor.feature_names},
        srcip=str(attack_row["srcip"]),
        dstip=str(attack_row["dstip"]),
        stime=float(attack_row["Stime"]),
    )
    assert a_out["anomaly_score"] > b_out["anomaly_score"]
    assert a_out["is_attack"] is True


def test_recalibrate_updates_threshold_without_error():
    from src.predictor import Predictor

    p = Predictor("models")
    cal_df = pd.read_parquet("data/prepared/cal.parquet")
    info = p.recalibrate(
        cal_df[p.feature_names].to_numpy(dtype=np.float32),
        cal_df["srcip"].to_numpy(),
        cal_df["dstip"].to_numpy(),
        cal_df["Stime"].to_numpy(dtype=np.float64),
        update_stats=True,
        alpha=0.05,
    )
    assert info["n_burn_in"] == len(cal_df)
    assert np.isfinite(info["threshold"])


def test_numpy_matches_pytorch():
    torch = pytest.importorskip("torch")
    from src.model import GraphINRIDS

    cfg = json.load(open("models/config.json", encoding="utf-8"))
    model = GraphINRIDS(cfg["cfg"], num_nodes=cfg["num_nodes"])
    model.load_state_dict(torch.load("models/model.pt", map_location="cpu", weights_only=True))
    model.eval()

    test_df = pd.read_parquet("data/prepared/test.parquet").head(16).copy()
    test_df.iloc[-1, test_df.columns.get_loc("srcip")] = "203.0.113.99"  # force OOV endpoint check

    X_raw = test_df[predictor.feature_names].to_numpy(dtype=np.float32)
    src = test_df["srcip"].astype(str).to_numpy()
    dst = test_df["dstip"].astype(str).to_numpy()
    st = test_df["Stime"].to_numpy(dtype=np.float64)

    pred_np, _, _ = predictor.reconstruct_batch(X_raw, src, dst, st)

    with torch.no_grad():
        batch = {
            "features": torch.from_numpy(predictor.scaler(X_raw)).float(),
            "src_idx": torch.from_numpy(predictor.graph.index(src)).long(),
            "dst_idx": torch.from_numpy(predictor.graph.index(dst)).long(),
            "timestamp": torch.from_numpy(predictor.time_normaliser(st)).float(),
        }
        pred_pt = model(batch)["prediction"].numpy()

    assert np.allclose(pred_np, pred_pt, atol=1e-4)
