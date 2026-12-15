"""Experiment 11: chronological drift and label-free burn-in recalibration (Table 15)."""
from __future__ import annotations

import os

import numpy as np
import torch

from scripts.reproduce import common as rc
from src.baselines_lib import BASELINES
from src.model import Flows, TemporalEncoder

SEEDS = [int(x) for x in os.environ.get("GRAPHINR_EXP11_SEEDS", "0,1,2").split(",")]
BURN_INS = [500, 1000, 2000, 5000, 10000]


def main() -> None:
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    corpus = rc.load_corpus_for_exp()
    out = {"burn_ins": BURN_INS, "seeds": SEEDS, "graphinr": {}, "baselines": {}}

    for seed in SEEDS:
        split = rc.make_chronological_split(corpus, seed=seed)
        cfg = rc.base_config(epochs=epochs, seed=seed)
        pack = rc.run_graphinr(corpus, split, cfg, seed=seed, device=dev, kappa=9, return_model=True, verbose=False)
        model = pack["model"]
        X, s, d, tn = pack["X"], pack["s_idx"], pack["d_idx"], pack["tn"]

        te = split.test
        te = te[np.argsort(corpus["stime"][te], kind="stable")]
        y = (~corpus["is_normal"][te]).astype(int)
        benign_pos = np.where(y == 0)[0]

        enc = TemporalEncoder(
            cfg["temporal"]["num_frequencies"], cfg["temporal"]["freq_min"], cfg["temporal"]["freq_max"]
        )
        with torch.no_grad():
            e_tr = enc(torch.from_numpy(tn(corpus["stime"][split.train][:20000])).float())
            e_te = enc(torch.from_numpy(tn(corpus["stime"][te][:20000])).float())
        out.setdefault("temporal_encoding_dispersion", []).append({
            "seed": seed,
            "t_norm_test_min": float(tn(corpus["stime"][te]).min()),
            "t_norm_test_max": float(tn(corpus["stime"][te]).max()),
            "train_channel_sd_mean": float(e_tr.numpy().std(0).mean()),
            "test_channel_sd_mean": float(e_te.numpy().std(0).mean()),
            "random_phase_reference": float(1.0 / np.sqrt(2.0)),
        })

        for clip in (False, True):
            t = tn(corpus["stime"], clip=clip)
            tag = "T1_clipped" if clip else "T0_unclipped"

            def sq(idx):
                ds = Flows(X[idx], s[idx], d[idx], t[idx], corpus["is_normal"][idx])
                dl = torch.utils.data.DataLoader(ds, batch_size=4096)
                return rc.per_feature_sq_error(model, dl, dev)

            sc0 = rc.Scorer(kappa=9, standardise="sd").fit(sq(split.val))
            tau0 = sc0.calibrate(sc0.score(sq(split.cal)), alpha=0.05)
            test_sq = sq(te)

            rec = {"P0_none": rc.metrics_from_scores(sc0.score(test_sq), y, tau0)}
            for B in BURN_INS:
                if len(benign_pos) <= B + 100:
                    continue
                burn = benign_pos[:B]
                keep = np.setdiff1d(np.arange(len(te)), burn, assume_unique=False)

                s1 = sc0.score(test_sq)
                tau1 = float(np.percentile(s1[burn], 95))
                rec[f"P1_threshold_B{B}"] = rc.metrics_from_scores(s1[keep], y[keep], tau1)

                sc2 = rc.Scorer(kappa=9, standardise="sd").fit(test_sq[burn])
                s2 = sc2.score(test_sq)
                tau2 = float(np.percentile(s2[burn], 95))
                rec[f"P2_threshold_and_stats_B{B}"] = rc.metrics_from_scores(s2[keep], y[keep], tau2)

            for k, v in rec.items():
                out["graphinr"].setdefault(f"{tag}/{k}", []).append(v)
            rc.save_json(out, rc.RESULTS_DIR / "exp11_recalibration.json")

        if seed != SEEDS[0]:
            continue
        Xn = pack["scaler"](corpus["features"])
        for name in ("Dense Autoencoder", "Deep SVDD", "Isolation Forest", "One-Class SVM"):
            try:
                fn = BASELINES[name](Xn[split.train], seed, device=str(dev))
            except Exception as exc:
                print(f"  {name} FAILED: {exc}")
                continue
            tau0 = float(np.percentile(fn(Xn[split.cal]), 95))
            sc = fn(Xn[te])
            entry = {"P0_none": rc.metrics_from_scores(sc, y, tau0)}
            for B in (2000, 10000):
                if len(benign_pos) <= B + 100:
                    continue
                burn = benign_pos[:B]
                keep = np.setdiff1d(np.arange(len(te)), burn)
                tau1 = float(np.percentile(sc[burn], 95))
                entry[f"P1_threshold_B{B}"] = rc.metrics_from_scores(sc[keep], y[keep], tau1)
            out["baselines"][name] = entry
            rc.save_json(out, rc.RESULTS_DIR / "exp11_recalibration.json")

    rc.save_json(out, rc.RESULTS_DIR / "exp11_recalibration.json")
    print("\nDONE exp11")


if __name__ == "__main__":
    main()
