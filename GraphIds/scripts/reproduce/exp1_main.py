"""Experiment 1: Protocol I UNSW-NB15 main results and component ablations (Tables 7, 9, 11)."""
from __future__ import annotations

import os
import sys

from scripts.reproduce import common as rc

SEEDS = [int(x) for x in os.environ.get("GRAPHINR_EXP1_SEEDS", "0,1,2,3,4").split(",")]
CONFIGS = {
    "full": dict(gcm=True, hfd=True),
    "no_gcm": dict(gcm=False, hfd=True),
    "no_hfd": dict(gcm=True, hfd=False),
    "no_gcm_no_hfd": dict(gcm=False, hfd=False),
}


def main(only: str | None = None) -> None:
    names = [only] if only else list(CONFIGS)
    device = rc.get_device()
    epochs = rc.get_epochs(50)
    corpus = rc.load_corpus_for_exp()

    for cname in names:
        flags = CONFIGS[cname]
        out = {
            "protocol": "random benign split; benign-only fitting and calibration",
            "kappa": 9,
            "standardise": "sd",
            "alpha": 0.05,
            "config": cname,
            "runs": [],
        }
        path = rc.RESULTS_DIR / f"exp1_{cname}.json"
        for seed in SEEDS:
            print(f"\n=== {cname} seed={seed} (device={device}) ===", flush=True)
            split = rc.make_random_split(corpus, seed=seed)
            cfg = rc.base_config(gcm=flags["gcm"], hfd=flags["hfd"], epochs=epochs, seed=seed)
            r = rc.run_graphinr(corpus, split, cfg, seed=seed, device=device, kappa=9, standardise="sd", alpha=0.05)
            r["seed"] = seed
            r["config"] = cname
            out["runs"].append(r)
            rc.save_json(out, path)

    print("\nDONE exp1")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
