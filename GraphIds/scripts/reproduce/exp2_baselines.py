"""Experiment 2: 11 one-class baseline detectors under Protocol I (Table 7)."""
from __future__ import annotations

import os

from scripts.reproduce import common as rc
from src.baselines_lib import BASELINES, run_baseline

SEEDS = [int(x) for x in os.environ.get("GRAPHINR_EXP2_SEEDS", "0,1,2").split(",")]


def main() -> None:
    corpus = rc.load_corpus_for_exp()
    dev_str = str(rc.get_device())
    out = {"seeds": SEEDS, "runs": {}}

    for seed in SEEDS:
        split = rc.make_random_split(corpus, seed=seed)
        scaler = rc.MinMax().fit(corpus["features"][split.train])
        X = scaler(corpus["features"])
        te = split.test
        y = (~corpus["is_normal"][te]).astype(int)
        labels = corpus["labels"][te]

        for name in BASELINES:
            print(f"\n=== {name} seed={seed} ===", flush=True)
            try:
                res, _ = run_baseline(
                    name, X[split.train], X[split.cal], X[te], y, seed, labels_str=labels, device=dev_str
                )
            except Exception as exc:
                print(f"  FAILED: {exc}")
                continue
            print(
                f"  acc={res['accuracy']*100:.2f} prec={res['precision']*100:.2f} "
                f"rec={res['recall']*100:.2f} f1={res['f1']*100:.2f} "
                f"auroc={res['auroc']*100:.2f} auprc={res['auprc']*100:.2f} "
                f"fpr={res['fpr']*100:.2f} ({res['wall_clock_s']:.0f}s)",
                flush=True,
            )
            out["runs"].setdefault(name, []).append(res)
            rc.save_json(out, rc.RESULTS_DIR / "exp2_baselines.json")

    rc.save_json(out, rc.RESULTS_DIR / "exp2_baselines.json")
    print("\nDONE exp2")


if __name__ == "__main__":
    main()
