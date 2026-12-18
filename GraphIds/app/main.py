"""GraphINR-IDS FastAPI service: pure-NumPy encrypted-flow anomaly detection.

GET  /         interactive demo UI with benign / attack flow presets
GET  /health   liveness + model metadata & calibrated threshold
POST /predict  flow metadata -> anomaly decision, score, OOV flag, top-feature attribution
Every prediction is appended to logs/predictions.jsonl for drift monitoring.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.predictor import Predictor

MODEL_DIR = os.getenv("MODEL_DIR", "models")
LOG_PATH = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
MONITOR_CANDIDATES = [
    "dur", "sbytes", "dbytes", "Spkts", "Dpkts", "sttl", "Sload", "Dload", "Sjit", "Sintpkt", "ct_srv_dst",
]

logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","msg":%(message)s}')
log = logging.getLogger("graphinr-ids")

app = FastAPI(
    title="GraphINR-IDS",
    version="1.0.0",
    description=(
        "Graph-Topology-Aware Implicit Neural Reconstruction for Zero-Day Intrusion Detection "
        "in Encrypted Network Traffic (Deepanramkumar & Helen Sharmila, 2026)."
    ),
)
predictor = Predictor(MODEL_DIR)


class FlowRecord(BaseModel):
    srcip: str = Field("10.0.1.1", max_length=64, examples=["10.0.1.1"])
    dstip: str = Field("172.16.0.10", max_length=64, examples=["172.16.0.10"])
    stime: float = Field(1421927450.0, examples=[1421927450.0])
    features: Dict[str, float] = Field(
        ...,
        examples=[{
            "dur": 0.12, "sbytes": 1200, "dbytes": 2400, "Spkts": 10, "Dpkts": 12,
            "sttl": 64, "dttl": 60, "smeansz": 120, "dmeansz": 200, "Sload": 80000.0,
            "Dload": 160000.0, "Sjit": 1.2, "Djit": 1.4, "Sintpkt": 12.0, "Dintpkt": 10.0,
            "tcprtt": 0.008, "synack": 0.004, "ackdat": 0.004, "ct_srv_src": 2, "ct_srv_dst": 2,
        }],
    )

    @field_validator("features")
    @classmethod
    def check_features_nonempty(cls, v: Dict[str, float]) -> Dict[str, float]:
        if not v:
            raise ValueError("features dictionary must contain at least one numeric flow feature")
        return v


class FeatureAttribution(BaseModel):
    feature: str
    z_score: float
    observed_norm: float
    reconstructed_norm: float


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    is_attack: bool
    label: str
    anomaly_score: float
    threshold: float
    confidence: float
    oov_endpoints: bool
    top_features: List[FeatureAttribution]
    latency_ms: float
    model_run_id: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_run_id": predictor.config.get("mlflow_run_id", "local"),
        "tier": predictor.config.get("tier", "ABC"),
        "n_features": len(predictor.feature_names),
        "threshold": round(float(predictor.scorer.tau), 4),
        "known_endpoints": max(0, predictor.graph.num_nodes - 1),
    }


@app.post("/predict", response_model=Prediction)
def predict(flow: FlowRecord):
    t0 = time.perf_counter()
    out = predictor.predict_flow(
        flow.features,
        srcip=flow.srcip,
        dstip=flow.dstip,
        stime=flow.stime,
        top_k_features=5,
    )
    latency = round((time.perf_counter() - t0) * 1000.0, 2)
    monitor_cols = [c for c in MONITOR_CANDIDATES if c in predictor.feature_names]
    if not monitor_cols:
        monitor_cols = predictor.feature_names[:8]

    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "srcip": flow.srcip,
        "dstip": flow.dstip,
        "stime": flow.stime,
        "oov_endpoints": int(out["oov_endpoints"]),
        "anomaly_score": out["anomaly_score"],
        "is_attack": int(out["is_attack"]),
        "label": out["label"],
        "latency_ms": latency,
        **{c: float(flow.features.get(c, 0.0)) for c in monitor_cols},
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    log.info(json.dumps(record))
    return {
        **out,
        "latency_ms": latency,
        "model_run_id": predictor.config.get("mlflow_run_id", "local"),
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><html><head><meta charset="utf-8"><title>GraphINR-IDS</title>
<style>body{font-family:system-ui;max-width:740px;margin:36px auto;padding:0 16px}
input,textarea{width:100%;padding:8px;margin:6px 0 12px;box-sizing:border-box;font-family:monospace}
button{padding:9px 16px;margin-right:8px;cursor:pointer}
pre{background:#f4f4f4;padding:12px;white-space:pre-wrap;border-radius:6px}</style></head>
<body><h1>GraphINR-IDS Flow Detector</h1>
<p>Continuous graph-temporal implicit neural reconstruction for encrypted-traffic anomaly detection.</p>
<div style="margin-bottom:12px">
  <button onclick="loadPreset('benign')">Load Benign Flow</button>
  <button onclick="loadPreset('attack')">Load Attack Flow (DoS)</button>
</div>
<label>Source IP<input id="src" value="10.0.1.1"></label>
<label>Destination IP<input id="dst" value="172.16.0.10"></label>
<label>Capture Timestamp (Stime)<input id="stime" value="1421927450"></label>
<label>Flow Metadata (JSON)<textarea id="feat" rows="8">{
  "dur": 0.14, "sbytes": 1100, "dbytes": 2600, "Spkts": 10, "Dpkts": 12,
  "sttl": 64, "dttl": 60, "smeansz": 110, "dmeansz": 216, "Sload": 62857.0,
  "Dload": 148571.0, "Sjit": 1.6, "Djit": 1.3, "Sintpkt": 14.0, "Dintpkt": 11.6,
  "tcprtt": 0.008, "synack": 0.004, "ackdat": 0.004, "ct_srv_src": 2, "ct_srv_dst": 2
}</textarea></label>
<button onclick="go()">Analyze Flow</button>
<pre id="out"></pre>
<script>
const PRESETS = {
  benign: {src:"10.0.1.1", dst:"172.16.0.10", stime:"1421927450", feat:{
    dur:0.14,sbytes:1100,dbytes:2600,Spkts:10,Dpkts:12,sttl:64,dttl:60,smeansz:110,dmeansz:216,
    Sload:62857,Dload:148571,Sjit:1.6,Djit:1.3,Sintpkt:14.0,Dintpkt:11.6,tcprtt:0.008,synack:0.004,ackdat:0.004,
    ct_srv_src:2,ct_srv_dst:2
  }},
  attack: {src:"192.168.99.5", dst:"172.16.0.10", stime:"1421927600", feat:{
    dur:0.04,sbytes:96000,dbytes:1200,Spkts:180,Dpkts:8,sttl:254,dttl:60,smeansz:533,dmeansz:150,
    Sload:19200000,Dload:240000,Sjit:12.0,Djit:2.0,Sintpkt:0.22,Dintpkt:5.0,tcprtt:0.06,synack:0.03,ackdat:0.03,
    ct_srv_src:38,ct_srv_dst:42
  }}
};
function loadPreset(k){
  const p = PRESETS[k];
  document.getElementById('src').value = p.src;
  document.getElementById('dst').value = p.dst;
  document.getElementById('stime').value = p.stime;
  document.getElementById('feat').value = JSON.stringify(p.feat, null, 2);
}
async function go(){
  const payload = {
    srcip: document.getElementById('src').value,
    dstip: document.getElementById('dst').value,
    stime: parseFloat(document.getElementById('stime').value),
    features: JSON.parse(document.getElementById('feat').value)
  };
  const r = await fetch('predict', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify(payload)
  });
  document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
}
</script>
<p><a href="docs">API docs</a> &middot; <a href="health">health</a></p></body></html>"""
