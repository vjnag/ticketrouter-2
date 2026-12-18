"""Experiment 3: Protocol II (UNSW-NB15 cross-session) and Protocol III (CIC-IDS2017 cross-day)."""
from __future__ import annotations

import os
import sys

from scripts.reproduce import common as rc
from src.baselines_lib import BASELINES, run_baseline

SEEDS_P2 = [int(x) for x in os.environ.get("GRAPHINR_EXP3_P2_SEEDS", "0,1").split(",")]
SEEDS_P3 = [int(x) for x in os.environ.get("GRAPHINR_EXP3_P3_SEEDS", "0").split(",")]


def run_protocol(tag: str, corpus, split_fn, n_features: int, seeds: list[int], run_baselines: bool = True) -> dict:
    device = rc.get_device()
    epochs = rc.get_epochs(50)
    out = {"tag": tag, "graphinr": [], "baselines": {}}

    for seed in seeds:
        split = split_fn(corpus, seed)
        if seed == seeds[0]:
            out["split"] = rc.describe_split(corpus, split)
            print(f"[{tag}] split: {out['split']}", flush=True)

        cfg = rc.base_config(n_features=n_features, epochs=epochs, seed=seed)
        print(f"\n=== {tag} GraphINR-IDS seed={seed} ===", flush=True)
        r = rc.run_graphinr(corpus, split, cfg, seed=seed, device=device, kappa=9, standardise="sd", alpha=0.05)
        r["seed"] = seed
        out["graphinr"].append(r)
        rc.save_json(out, rc.RESULTS_DIR / f"exp3_{tag}.json")

        if not run_baselines:
            continue
        scaler = rc.MinMax().fit(corpus["features"][split.train])
        X = scaler(corpus["features"])
        te = split.test
        y = (~corpus["is_normal"][te]).astype(int)
        labels = corpus["labels"][te]
        for name in BASELINES:
            print(f"--- {tag} {name} seed={seed}", flush=True)
            try:
                res, _ = run_baseline(
                    name, X[split.train], X[split.cal], X[te], y, seed, labels_str=labels, device=str(device)
                )
            except Exception as exc:
                print(f"    FAILED: {exc}")
                continue
            print(
                f"    f1={res['f1']*100:.2f} auroc={res['auroc']*100:.2f} "
                f"rec={res['recall']*100:.2f} fpr={res['fpr']*100:.2f}",
                flush=True,
            )
            out["baselines"].setdefault(name, []).append(res)
            rc.save_json(out, rc.RESULTS_DIR / f"exp3_{tag}.json")

    rc.save_json(out, rc.RESULTS_DIR / f"exp3_{tag}.json")
    return out


def main(which: str = "all") -> None:
    if which in ("all", "unsw_chrono"):
        corpus = rc.load_corpus_for_exp()
        run_protocol(
            "unsw_chrono",
            corpus,
            lambda c, s: rc.make_chronological_split(c, seed=s),
            n_features=36,
            seeds=SEEDS_P2,
        )
    if which in ("all", "cic"):
        corpus = rc.load_cic_corpus()
        run_protocol(
            "cic_chrono",
            corpus,
            lambda c, s: rc.make_cic_chronological_split(c, seed=s),
            n_features=len(rc.CIC_FEATURES),
            seeds=SEEDS_P3,
        )
    print("\nDONE exp3")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
