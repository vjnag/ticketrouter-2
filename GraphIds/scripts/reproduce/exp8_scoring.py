"""Experiment 8: scoring-stage sensitivity sweep (Table 20)."""
from __future__ import annotations

import os

import numpy as np
import torch

from scripts.reproduce import common as rc
from src.model import Flows

SEEDS = [int(x) for x in os.environ.get("GRAPHINR_EXP8_SEEDS", "0,1").split(",")]


def main() -> None:
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    corpus = rc.load_corpus_for_exp()
    out = {"seeds": SEEDS, "kappa": {}, "standardisation": {}, "alpha": {}, "window_aggregation": {}}

    for seed in SEEDS:
        split = rc.make_random_split(corpus, seed=seed)
        cfg = rc.base_config(epochs=epochs, seed=seed)
        pack = rc.run_graphinr(corpus, split, cfg, seed=seed, device=dev, kappa=9, return_model=True, verbose=False)
        model = pack["model"]
        X, s, d, t = pack["X"], pack["s_idx"], pack["d_idx"], pack["t"]
        te = split.test
        y = (~corpus["is_normal"][te]).astype(int)

        def sq(idx):
            ds = Flows(X[idx], s[idx], d[idx], t[idx], corpus["is_normal"][idx])
            dl = torch.utils.data.DataLoader(ds, batch_size=4096)
            return rc.per_feature_sq_error(model, dl, dev)

        val_sq, cal_sq, test_sq = sq(split.val), sq(split.cal), sq(te)

        for k in (1, 3, 5, 9, 12, 18, 27, 36):
            sc = rc.Scorer(kappa=k, standardise="sd").fit(val_sq)
            tau = sc.calibrate(sc.score(cal_sq), alpha=0.05)
            m = rc.metrics_from_scores(sc.score(test_sq), y, tau)
            m.update(seed=seed, kappa=k)
            out["kappa"].setdefault(str(k), []).append(m)

        for mode in ("sd", "var"):
            sc = rc.Scorer(kappa=9, standardise=mode).fit(val_sq)
            tau = sc.calibrate(sc.score(cal_sq), alpha=0.05)
            m = rc.metrics_from_scores(sc.score(test_sq), y, tau)
            m.update(seed=seed, standardise=mode)
            out["standardisation"].setdefault(mode, []).append(m)

        sc = rc.Scorer(kappa=9, standardise="sd").fit(val_sq)
        cal_scores, test_scores = sc.score(cal_sq), sc.score(test_sq)
        for a in (0.01, 0.02, 0.05, 0.10):
            tau = float(np.percentile(cal_scores, (1.0 - a) * 100.0))
            m = rc.metrics_from_scores(test_scores, y, tau)
            m.update(seed=seed, alpha=a)
            out["alpha"].setdefault(str(a), []).append(m)

        tau_pf = float(np.percentile(cal_scores, 95))
        out["window_aggregation"].setdefault("per_flow", []).append(
            dict(rc.metrics_from_scores(test_scores, y, tau_pf), seed=seed)
        )
        cal_w = rc.window_aggregate(cal_scores, t[split.cal], corpus["src_ips"][split.cal])
        test_w = rc.window_aggregate(test_scores, t[te], corpus["src_ips"][te])
        tau_w = float(np.percentile(cal_w, 95))
        out["window_aggregation"].setdefault("rolling_1_10_60s", []).append(
            dict(rc.metrics_from_scores(test_w, y, tau_w), seed=seed)
        )

        print(
            f"[seed {seed}] kappa=9 f1={out['kappa']['9'][-1]['f1']*100:.2f}; "
            f"var f1={out['standardisation']['var'][-1]['f1']*100:.2f}; "
            f"windowed f1={out['window_aggregation']['rolling_1_10_60s'][-1]['f1']*100:.2f}",
            flush=True,
        )
        rc.save_json(out, rc.RESULTS_DIR / "exp8_scoring.json")

    rc.save_json(out, rc.RESULTS_DIR / "exp8_scoring.json")
    print("\nDONE exp8")


if __name__ == "__main__":
    main()
