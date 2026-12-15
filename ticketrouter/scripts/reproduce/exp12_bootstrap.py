"""Experiment 12: stratified bootstrap 95% confidence intervals under Protocol I seed 0 (Table 8)."""
from __future__ import annotations

import numpy as np

from scripts.reproduce import common as rc
from src.baselines_lib import BASELINES, run_baseline

SEED = 0
METRICS = ["recall", "precision", "f1", "auroc", "auprc"]
N_BOOT = 2000
ALPHA = 0.05


def ci_block(scores: np.ndarray, labels: np.ndarray, tau: float) -> dict:
    rng = np.random.default_rng(SEED)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    point = rc.metrics_from_scores(scores, labels, tau)
    vals = {m: np.empty(N_BOOT) for m in METRICS}
    for i in range(N_BOOT):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        m = rc.metrics_from_scores(scores[idx], labels[idx], tau)
        for k in METRICS:
            vals[k][i] = m[k]
    return {
        k: (
            point[k],
            float(np.percentile(vals[k], 100 * ALPHA / 2)),
            float(np.percentile(vals[k], 100 * (1 - ALPHA / 2))),
        )
        for k in METRICS
    }


def main() -> None:
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    corpus = rc.load_corpus_for_exp()
    split = rc.make_random_split(corpus, seed=SEED)
    out = {"protocol": "random benign split (Protocol I), seed 0", "n_boot": N_BOOT, "alpha": ALPHA, "methods": {}}

    cfg = rc.base_config(gcm=True, hfd=True, epochs=epochs, seed=SEED)
    r = rc.run_graphinr(
        corpus, split, cfg, seed=SEED, device=dev, kappa=9, standardise="sd", alpha=0.05, return_model=True
    )
    tau = r["metrics"]["threshold"]
    out["methods"]["GraphINR-IDS"] = {
        "point": {m: r["metrics"][m] for m in METRICS},
        "ci": ci_block(r["test_scores"], r["test_labels"], tau),
    }
    rc.save_json(out, rc.RESULTS_DIR / "exp12_bootstrap.json")

    scaler = rc.MinMax().fit(corpus["features"][split.train])
    X = scaler(corpus["features"])
    te = split.test
    y = (~corpus["is_normal"][te]).astype(int)

    for name in BASELINES:
        print(f"=== {name} ===", flush=True)
        res, ts = run_baseline(name, X[split.train], X[split.cal], X[te], y, SEED, device=str(dev))
        out["methods"][name] = {
            "point": {m: res[m] for m in METRICS},
            "ci": ci_block(ts, y, res["threshold"]),
        }
        rc.save_json(out, rc.RESULTS_DIR / "exp12_bootstrap.json")

    print("DONE exp12")


if __name__ == "__main__":
    main()
