"""Experiment 10: encryption-observable feature tiers (Table 18, Fig. 6)."""
from __future__ import annotations

import os

from scripts.reproduce import common as rc
from src.baselines_lib import run_baseline
from src.features import UNSW_FEATURES, get_feature_names

SEEDS = [int(x) for x in os.environ.get("GRAPHINR_EXP10_SEEDS", "0,1").split(",")]
TIERS = {
    "A_ip_and_timing_only": get_feature_names("A"),
    "AB_tls_over_tcp": get_feature_names("AB"),
    "ABC_published_set": get_feature_names("ABC"),
}


def subset_corpus(corpus: dict, feature_names: list[str]) -> dict:
    cols = [UNSW_FEATURES.index(f) for f in feature_names]
    out = dict(corpus)
    out["features"] = corpus["features"][:, cols]
    return out


def main() -> None:
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    corpus = rc.load_corpus_for_exp()
    out = {
        "tiers": {k: v for k, v in TIERS.items()},
        "tier_sizes": {k: len(v) for k, v in TIERS.items()},
        "graphinr": {},
        "baselines": {},
    }

    for tier, feats in TIERS.items():
        sub = subset_corpus(corpus, feats)
        for seed in SEEDS:
            split = rc.make_random_split(corpus, seed=seed)
            cfg = rc.base_config(n_features=len(feats), epochs=epochs, seed=seed)
            print(f"\n=== {tier} ({len(feats)} features) seed={seed} ===", flush=True)
            r = rc.run_graphinr(
                sub,
                split,
                cfg,
                seed=seed,
                device=dev,
                kappa=max(1, (len(feats) + 3) // 4),
                standardise="sd",
                alpha=0.05,
            )
            r.update(seed=seed, tier=tier, n_features=len(feats))
            out["graphinr"].setdefault(tier, []).append(r)
            rc.save_json(out, rc.RESULTS_DIR / "exp10_encryption.json")

            if seed != SEEDS[0]:
                continue
            scaler = rc.MinMax().fit(sub["features"][split.train])
            X = scaler(sub["features"])
            te = split.test
            y = (~corpus["is_normal"][te]).astype(int)
            for name in ("Dense Autoencoder", "Deep SVDD", "USAD", "Transformer Autoencoder"):
                try:
                    res, _ = run_baseline(
                        name,
                        X[split.train],
                        X[split.cal],
                        X[te],
                        y,
                        seed,
                        labels_str=corpus["labels"][te],
                        device=str(dev),
                    )
                except Exception as exc:
                    print(f"  {name} FAILED: {exc}")
                    continue
                res.update(tier=tier, n_features=len(feats))
                out["baselines"].setdefault(tier, []).append(res)
            rc.save_json(out, rc.RESULTS_DIR / "exp10_encryption.json")

    rc.save_json(out, rc.RESULTS_DIR / "exp10_encryption.json")
    print("\nDONE exp10")


if __name__ == "__main__":
    main()
