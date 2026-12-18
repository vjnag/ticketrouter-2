"""Pure-NumPy GraphINR-IDS predictor for lightweight serving (no PyTorch dependency).

Training uses PyTorch (src/train.py) and saves weights + precomputed graph spectral
embeddings + precomputed GCM node features into models/weights.npz alongside
models/artifacts.json and models/config.json. Serving uses only NumPy so the
Docker container stays small (~90 MB RAM) and fits free-tier hosting.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.features import MinMax, RevGraph, TimeNormaliser, encode_time_np
from src.scoring import Scorer, window_aggregate


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class Predictor:
    """Load exported GraphINR-IDS weights & calibration artifacts and score flows in NumPy."""

    def __init__(self, model_dir: str | Path = "models"):
        d = Path(model_dir)
        self.model_dir = d
        self.config = json.load(open(d / "config.json", encoding="utf-8"))
        self.artifacts = json.load(open(d / "artifacts.json", encoding="utf-8"))
        self.weights = dict(np.load(d / "weights.npz"))

        self.feature_names: List[str] = self.config["feature_names"]
        self.eigenvectors: np.ndarray = self.weights["eigenvectors"].astype(np.float32)
        self.omega: np.ndarray = self.weights["omega"].astype(np.float32)
        self.graph = RevGraph.from_dict(self.artifacts["graph"], eigenvectors=self.eigenvectors)
        self.time_normaliser = TimeNormaliser.from_dict(self.artifacts["time_normaliser"])
        self.scaler = MinMax.from_dict(self.artifacts["scaler"])
        self.scorer = Scorer.from_dict(self.artifacts["scorer"])

        self.use_gcm = bool(self.config["model"]["gcm"])
        self.use_hfd = bool(self.config["model"]["hfd"])
        self.hidden_layers = int(self.config["model"]["hidden_layers"])
        self.omega_0 = float(self.config["model"]["omega_0"])
        self.low_omega = float(self.config["model"]["low_omega"])
        self.high_omega = float(self.config["model"]["high_omega"])
        self.eta = float(self.config["model"].get("eta", 0.1))

    def _modulation_params(
        self, src_idx: np.ndarray, dst_idx: np.ndarray
    ) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
        if not self.use_gcm:
            return None
        node_feats = self.weights["gcm_node_features"]
        edge_feat = np.concatenate([node_feats[src_idx], node_feats[dst_idx]], axis=1)
        mod_params = []
        for i in range(self.hidden_layers):
            h = _relu(edge_feat @ self.weights[f"film_{i}_w1"].T + self.weights[f"film_{i}_b1"])
            gb = h @ self.weights[f"film_{i}_w2"].T + self.weights[f"film_{i}_b2"]
            half = gb.shape[1] // 2
            gamma = 1.0 + self.eta * np.tanh(gb[:, :half])
            beta = self.eta * np.tanh(gb[:, half:])
            mod_params.append((gamma, beta))
        return mod_params

    def _run_siren(
        self,
        prefix: str,
        x: np.ndarray,
        omega_0: float,
        mod_params: Optional[List[Tuple[np.ndarray, np.ndarray]]],
    ) -> np.ndarray:
        h = x
        for i in range(self.hidden_layers):
            h = np.sin(omega_0 * (h @ self.weights[f"{prefix}_w_{i}"].T + self.weights[f"{prefix}_b_{i}"]))
            if mod_params is not None and i < len(mod_params):
                gamma, beta = mod_params[i]
                h = gamma * h + beta
        return h @ self.weights[f"{prefix}_out_w"].T + self.weights[f"{prefix}_out_b"]

    def _run_gate(self, x: np.ndarray) -> np.ndarray:
        h = _relu(x @ self.weights["gate_w0"].T + self.weights["gate_b0"])
        h = _relu(h @ self.weights["gate_w1"].T + self.weights["gate_b1"])
        return _sigmoid(h @ self.weights["gate_w2"].T + self.weights["gate_b2"])

    def reconstruct_batch(
        self,
        features_raw: np.ndarray,
        src_ips: np.ndarray,
        dst_ips: np.ndarray,
        stimes: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalise inputs, encode graph & time coordinates, and reconstruct metadata."""
        x_norm = self.scaler(features_raw)
        src_idx = self.graph.index(src_ips)
        dst_idx = self.graph.index(dst_ips)
        t_norm = self.time_normaliser(stimes)

        pe = RevGraph.encode_pairs(self.eigenvectors, src_idx, dst_idx)
        te = encode_time_np(t_norm, self.omega)
        coord = np.concatenate([pe, te, x_norm], axis=1).astype(np.float32)

        mod_params = self._modulation_params(src_idx, dst_idx)
        if self.use_hfd:
            y_low = self._run_siren("low", coord, self.low_omega, mod_params)
            y_high = self._run_siren("high", coord, self.high_omega, mod_params)
            alpha = self._run_gate(coord)
            pred = alpha * y_low + (1.0 - alpha) * y_high
        else:
            pred = self._run_siren("siren", coord, self.omega_0, mod_params)
        oov = (src_idx == self.graph.OOV) | (dst_idx == self.graph.OOV)
        return pred.astype(np.float32), x_norm, oov

    def score_batch(
        self,
        features_raw: np.ndarray,
        src_ips: np.ndarray,
        dst_ips: np.ndarray,
        stimes: np.ndarray,
        rolling_window_agg: Optional[bool] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute reconstruction residuals, top-kappa anomaly scores, and predictions."""
        pred, x_norm, oov = self.reconstruct_batch(features_raw, src_ips, dst_ips, stimes)
        sq = (pred - x_norm) ** 2
        scores = self.scorer.score(sq)
        use_agg = self.config.get("rolling_window_agg", False) if rolling_window_agg is None else rolling_window_agg
        if use_agg:
            t_norm = self.time_normaliser(stimes)
            scores = window_aggregate(scores, t_norm, np.asarray(src_ips, dtype=str))
        is_attack = self.scorer.predict(scores).astype(bool)
        return {
            "scores": scores,
            "sq_errors": sq,
            "pred": pred,
            "x_norm": x_norm,
            "oov": oov,
            "is_attack": is_attack,
        }

    def score_dataframe(self, df) -> Dict[str, np.ndarray]:
        X_raw = df[self.feature_names].to_numpy(dtype=np.float32)
        src = df["srcip"].astype(str).to_numpy()
        dst = df["dstip"].astype(str).to_numpy()
        st = df["Stime"].to_numpy(dtype=np.float64)
        return self.score_batch(X_raw, src, dst, st)

    def predict_flow(
        self,
        features: Dict[str, float],
        srcip: str = "0.0.0.0",
        dstip: str = "0.0.0.0",
        stime: float = 0.0,
        top_k_features: int = 5,
    ) -> Dict:
        """Predict anomaly status and per-feature attribution for a single flow."""
        row = np.array([[float(features.get(name, 0.0)) for name in self.feature_names]], dtype=np.float32)
        out = self.score_batch(
            row,
            np.array([srcip], dtype=object),
            np.array([dstip], dtype=object),
            np.array([stime], dtype=np.float64),
        )
        score = float(out["scores"][0])
        tau = float(self.scorer.tau)
        is_attack = bool(out["is_attack"][0])
        risk = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, score - tau))))
        confidence = risk if is_attack else (1.0 - risk)
        top_feats = self.scorer.explain_row(
            out["sq_errors"][0],
            out["pred"][0],
            out["x_norm"][0],
            self.feature_names,
            top_n=top_k_features,
        )
        return {
            "is_attack": is_attack,
            "label": "Attack" if is_attack else "Normal",
            "anomaly_score": round(score, 4),
            "threshold": round(tau, 4),
            "confidence": round(confidence, 4),
            "oov_endpoints": bool(out["oov"][0]),
            "top_features": top_feats,
        }

    def recalibrate(
        self,
        features_raw: np.ndarray,
        src_ips: np.ndarray,
        dst_ips: np.ndarray,
        stimes: np.ndarray,
        update_stats: bool = True,
        alpha: float = 0.05,
    ) -> Dict[str, float]:
        """Label-free burn-in recalibration of residual statistics and threshold (Section 6.4.1)."""
        pred, x_norm, _ = self.reconstruct_batch(features_raw, src_ips, dst_ips, stimes)
        sq = (pred - x_norm) ** 2
        if update_stats:
            self.scorer.fit(sq)
        scores = self.scorer.score(sq)
        tau = self.scorer.calibrate(scores, alpha=alpha)
        self.artifacts["scorer"] = self.scorer.to_dict()
        return {"threshold": float(tau), "n_burn_in": int(len(features_raw)), "update_stats": bool(update_stats)}
