"""Anomaly scoring, calibration, and evaluation metrics for GraphINR-IDS (NumPy/SciPy only).

Implements Equations (3)-(7) from the paper:
  - Standardised feature-wise squared residuals against benign validation (mu_k, sigma_k)
  - Top-kappa mean aggregation (kappa = ceil(d/4) = 9 for d=36)
  - Empirical benign calibration quantile tau = Q_{1-alpha}
  - Optional rolling-window aggregation per source endpoint
  - Per-family detection breakdown & stratified bootstrap CIs
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Scorer:
    """Top-kappa aggregation of standardised per-feature squared residuals."""

    kappa: int = 9
    standardise: str = "sd"
    eps: float = 1e-6
    mu: Optional[np.ndarray] = None
    denom: Optional[np.ndarray] = None
    tau: Optional[float] = None

    def fit(self, val_sq: np.ndarray) -> "Scorer":
        """Estimate per-feature residual mean and dispersion on benign validation flows."""
        self.mu = val_sq.mean(axis=0).astype(np.float64)
        var = val_sq.var(axis=0).astype(np.float64)
        if self.standardise == "sd":
            self.denom = np.maximum(np.sqrt(var), self.eps)
        else:
            self.denom = np.maximum(var, 1e-8)
        return self

    def per_feature_z(self, sq: np.ndarray) -> np.ndarray:
        """Compute standardised per-feature residuals z_k (Eq. 4)."""
        return (sq - self.mu) / self.denom

    def score(self, sq: np.ndarray) -> np.ndarray:
        """Compute flow anomaly score A = mean of top-kappa z_k (Eq. 5)."""
        z = self.per_feature_z(sq)
        k = min(self.kappa, z.shape[1])
        return np.sort(z, axis=1)[:, -k:].mean(axis=1)

    def calibrate(self, cal_benign_scores: np.ndarray, alpha: float = 0.05) -> float:
        """Set operating threshold tau = Q_{1-alpha} on benign calibration scores (Eq. 6)."""
        self.tau = float(np.percentile(cal_benign_scores, (1.0 - alpha) * 100.0))
        return self.tau

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return (scores > self.tau).astype(int)

    def explain_row(
        self,
        sq_row: np.ndarray,
        pred_row: np.ndarray,
        obs_row: np.ndarray,
        feature_names: List[str],
        top_n: int = 5,
    ) -> List[Dict]:
        """Decompose a single flow's residual into per-feature attribution."""
        z = self.per_feature_z(sq_row.reshape(1, -1))[0]
        order = np.argsort(-z)[: min(top_n, len(feature_names))]
        return [
            {
                "feature": feature_names[i],
                "z_score": round(float(z[i]), 4),
                "observed_norm": round(float(obs_row[i]), 4),
                "reconstructed_norm": round(float(pred_row[i]), 4),
            }
            for i in order
        ]

    def to_dict(self) -> dict:
        return {
            "kappa": int(self.kappa),
            "standardise": self.standardise,
            "eps": float(self.eps),
            "mu": self.mu.tolist() if self.mu is not None else None,
            "denom": self.denom.tolist() if self.denom is not None else None,
            "tau": float(self.tau) if self.tau is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scorer":
        return cls(
            kappa=int(d["kappa"]),
            standardise=d.get("standardise", "sd"),
            eps=float(d.get("eps", 1e-6)),
            mu=np.asarray(d["mu"], dtype=np.float64) if d.get("mu") is not None else None,
            denom=np.asarray(d["denom"], dtype=np.float64) if d.get("denom") is not None else None,
            tau=float(d["tau"]) if d.get("tau") is not None else None,
        )


def window_aggregate(
    scores: np.ndarray,
    t: np.ndarray,
    src: np.ndarray,
    widths: Tuple[float, ...] = (1.0, 10.0, 60.0),
) -> np.ndarray:
    """Rolling-window aggregation of per-flow scores per source endpoint (Eq. 7)."""
    out = scores.astype(np.float64).copy()
    order = np.lexsort((t, src))
    s_sorted, t_sorted = src[order], t[order]
    sc_sorted = scores[order].astype(np.float64)
    bounds = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1], True])

    for a, b in zip(bounds[:-1], bounds[1:]):
        tt, ss = t_sorted[a:b], sc_sorted[a:b]
        cum = np.r_[0.0, np.cumsum(ss)]
        best = ss.copy()
        for w in widths:
            lo = np.searchsorted(tt, tt - w, side="right")
            idx = np.arange(len(tt))
            cnt = (idx + 1) - lo
            means = (cum[idx + 1] - cum[lo]) / np.maximum(cnt, 1)
            best = np.maximum(best, means)
        out[order[a:b]] = best
    return out


def metrics_from_scores(scores: np.ndarray, labels: np.ndarray, tau: float) -> Dict:
    """Compute thresholded and threshold-free detection metrics."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    pred = (scores > tau).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    out = {
        "accuracy": (tp + tn) / max(1, len(labels)),
        "precision": prec,
        "recall": rec,
        "f1": (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "threshold": float(tau),
    }
    try:
        out["auroc"] = float(roc_auc_score(labels, scores))
        out["auprc"] = float(average_precision_score(labels, scores))
    except Exception:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def per_family(
    scores: np.ndarray,
    labels_str: np.ndarray,
    is_attack: np.ndarray,
    tau: float,
) -> Dict[str, Dict]:
    """Per-attack-family true positive rate under the global benign-calibrated threshold."""
    pred = (scores > tau).astype(int)
    out = {}
    for fam in sorted(set(labels_str[is_attack])):
        m = is_attack & (labels_str == fam)
        det = int(pred[m].sum())
        tot = int(m.sum())
        out[str(fam)] = {"detected": det, "total": tot, "tpr": det / tot if tot else 0.0}
    return out


def bootstrap_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    tau: float,
    metric: str = "f1",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Stratified bootstrap over test flows. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    point = metrics_from_scores(scores, labels, tau)[metric]
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, len(pos), replace=True),
            rng.choice(neg, len(neg), replace=True),
        ])
        vals[i] = metrics_from_scores(scores[idx], labels[idx], tau)[metric]
    return (
        point,
        float(np.percentile(vals, 100 * alpha / 2)),
        float(np.percentile(vals, 100 * (1 - alpha / 2))),
    )
