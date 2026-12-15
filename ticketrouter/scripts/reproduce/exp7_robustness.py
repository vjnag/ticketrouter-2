"""Experiment 7: sensitivity to modelled network & host perturbations (Table 19)."""
from __future__ import annotations

import os

import numpy as np
import torch

from scripts.reproduce import common as rc
from src.model import Flows

SEEDS = [int(x) for x in os.environ.get("GRAPHINR_EXP7_SEEDS", "0,1,2").split(",")]
F = {n: i for i, n in enumerate(rc.UNSW_FEATURES)}
GRID = {
    "jitter": [0.1, 0.25, 0.5, 1.0],
    "congestion": [0.1, 0.25, 0.5, 1.0],
    "packet_loss": [0.01, 0.03, 0.05, 0.10],
    "traffic_shaping": [0.05, 0.10, 0.25, 0.50],
    "host_load": [0.1, 0.25, 0.5, 1.0],
    "routing_change": [1, 2, 5, 10],
    "mtu_change": [0.1, 0.25, 0.5, 1.0],
}


def perturb(X_raw: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    X = X_raw.copy()
    n = len(X)

    def col(name: str) -> int:
        return F[name]

    if kind == "jitter":
        for c in ("Sjit", "Djit", "Sintpkt", "Dintpkt"):
            X[:, col(c)] *= np.maximum(1.0 + rng.normal(0.0, level, n), 0.0)
        X[:, col("tcprtt")] *= np.maximum(1.0 + rng.normal(0.0, level, n), 0.0)
    elif kind == "congestion":
        s = 1.0 + level
        X[:, col("dur")] *= s
        for c in ("tcprtt", "synack", "ackdat", "Sintpkt", "Dintpkt"):
            X[:, col(c)] *= s
        for c in ("Sload", "Dload"):
            X[:, col(c)] /= s
    elif kind == "packet_loss":
        p = level
        extra = rng.binomial(np.maximum(X[:, col("Spkts")].astype(int), 0), p)
        X[:, col("sloss")] += extra
        X[:, col("Spkts")] += extra
        X[:, col("sbytes")] += extra * np.maximum(X[:, col("smeansz")], 0.0)
        extra_d = rng.binomial(np.maximum(X[:, col("Dpkts")].astype(int), 0), p)
        X[:, col("dloss")] += extra_d
        X[:, col("Dpkts")] += extra_d
        X[:, col("dbytes")] += extra_d * np.maximum(X[:, col("dmeansz")], 0.0)
        X[:, col("dur")] *= 1.0 + p
    elif kind == "traffic_shaping":
        cap = np.quantile(X[:, col("Sload")], 1.0 - level)
        over = X[:, col("Sload")] > cap
        ratio = np.ones(n)
        ratio[over] = X[over, col("Sload")] / np.maximum(cap, 1e-9)
        X[:, col("Sload")] = np.minimum(X[:, col("Sload")], cap)
        X[:, col("dur")] *= ratio
    elif kind == "host_load":
        for c in ("synack", "ackdat", "tcprtt", "Dintpkt"):
            X[:, col(c)] += np.abs(rng.normal(0.0, level, n)) * np.maximum(np.median(X[:, col(c)]), 1e-6)
    elif kind == "routing_change":
        shift = rng.integers(-int(level), int(level) + 1, n)
        X[:, col("sttl")] = np.maximum(X[:, col("sttl")] + shift, 0)
        X[:, col("dttl")] = np.maximum(X[:, col("dttl")] + shift, 0)
    elif kind == "mtu_change":
        s = 1.0 + level
        for c in ("Spkts", "Dpkts"):
            X[:, col(c)] *= s
        for c in ("smeansz", "dmeansz"):
            X[:, col(c)] /= s
    else:
        raise ValueError(kind)

    return np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10).astype(np.float32)


def main() -> None:
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    corpus = rc.load_corpus_for_exp()
    out = {"seeds": SEEDS, "grid": GRID, "runs": []}

    for seed in SEEDS:
        split = rc.make_random_split(corpus, seed=seed)
        cfg = rc.base_config(epochs=epochs, seed=seed)
        pack = rc.run_graphinr(corpus, split, cfg, seed=seed, device=dev, kappa=9, return_model=True, verbose=False)
        model, scorer, scaler = pack["model"], pack["scorer"], pack["scaler"]
        s, d, t = pack["s_idx"], pack["d_idx"], pack["t"]
        te = split.test
        y = (~corpus["is_normal"][te]).astype(int)
        raw_te = corpus["features"][te]
        rng = np.random.default_rng(seed)

        def evaluate(Xraw):
            ds = Flows(scaler(Xraw), s[te], d[te], t[te], corpus["is_normal"][te])
            dl = torch.utils.data.DataLoader(ds, batch_size=4096)
            sc = scorer.score(rc.per_feature_sq_error(model, dl, dev))
            return rc.metrics_from_scores(sc, y, scorer.tau)

        r = {"seed": seed, "baseline": evaluate(raw_te), "conditions": {}, "recalibration": {}}
        for kind, levels in GRID.items():
            r["conditions"][kind] = []
            for lv in levels:
                Xb = raw_te.copy()
                Xb[y == 0] = perturb(raw_te[y == 0], kind, lv, rng)
                m_b = evaluate(Xb)
                m_a = evaluate(perturb(raw_te, kind, lv, rng))
                r["conditions"][kind].append({
                    "level": lv,
                    "fpr_benign_perturbed": m_b["fpr"],
                    "recall_benign_perturbed": m_b["recall"],
                    "f1_benign_perturbed": m_b["f1"],
                    "fpr_all_perturbed": m_a["fpr"],
                    "recall_all_perturbed": m_a["recall"],
                    "f1_all_perturbed": m_a["f1"],
                    "auroc_all_perturbed": m_a["auroc"],
                })
            print(
                f"  [seed {seed}] {kind}: FPR {r['baseline']['fpr']*100:.2f} -> "
                f"{[round(x['fpr_benign_perturbed']*100, 2) for x in r['conditions'][kind]]}",
                flush=True,
            )

        for kind in GRID:
            lv = GRID[kind][-1]
            cal_p = perturb(corpus["features"][split.cal], kind, lv, rng)
            ds = Flows(scaler(cal_p), s[split.cal], d[split.cal], t[split.cal], corpus["is_normal"][split.cal])
            dl = torch.utils.data.DataLoader(ds, batch_size=4096)
            new_tau = float(np.percentile(scorer.score(rc.per_feature_sq_error(model, dl, dev)), 95))
            Xb = raw_te.copy()
            Xb[y == 0] = perturb(raw_te[y == 0], kind, lv, rng)
            ds2 = Flows(scaler(Xb), s[te], d[te], t[te], corpus["is_normal"][te])
            dl2 = torch.utils.data.DataLoader(ds2, batch_size=4096)
            sc = scorer.score(rc.per_feature_sq_error(model, dl2, dev))
            r["recalibration"][kind] = {
                "level": lv,
                "old_tau": scorer.tau,
                "new_tau": new_tau,
                "metrics_after_recalibration": rc.metrics_from_scores(sc, y, new_tau),
            }

        out["runs"].append(r)
        rc.save_json(out, rc.RESULTS_DIR / "exp7_robustness.json")

    rc.save_json(out, rc.RESULTS_DIR / "exp7_robustness.json")
    print("\nDONE exp7")


if __name__ == "__main__":
    main()
