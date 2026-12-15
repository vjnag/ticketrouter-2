"""Experiment 4: window length, sampling-rate thinning, timestamp degradation, and temporal ablation (Table 10)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

from scripts.reproduce import common as rc
from src.baselines_lib import lstm_ae
from src.model import Flows

SEEDS = [int(x) for x in os.environ.get("GRAPHINR_EXP4_SEEDS", "0,1,2").split(",")]


def c1_window_sensitivity(corpus, seeds=SEEDS, windows=(8, 16, 32, 64)):
    dev = str(rc.get_device())
    out = {}
    for seed in seeds:
        split = rc.make_random_split(corpus, seed=seed)
        scaler = rc.MinMax().fit(corpus["features"][split.train])
        X = scaler(corpus["features"])
        te = split.test
        y = (~corpus["is_normal"][te]).astype(int)
        for L in windows:
            print(f"  [C1] window L={L} seed={seed}", flush=True)
            fn = lstm_ae(X[split.train], seed, epochs=25, L=L, device=dev)
            tau = float(np.percentile(fn(X[split.cal]), 95))
            m = rc.metrics_from_scores(fn(X[te]), y, tau)
            m.update(seed=seed, window=L)
            out.setdefault(str(L), []).append(m)
            print(f"       f1={m['f1']*100:.2f} auroc={m['auroc']*100:.2f}", flush=True)
    return out


def c2_sampling_rate(corpus, seeds=SEEDS, rates=(1.0, 0.5, 0.25, 0.10), L=16):
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    out = {"graphinr": {}, "windowed": {}}
    for seed in seeds:
        split = rc.make_random_split(corpus, seed=seed)
        cfg = rc.base_config(epochs=epochs, seed=seed)
        pack = rc.run_graphinr(corpus, split, cfg, seed=seed, device=dev, kappa=9, return_model=True, verbose=False)
        model, scorer = pack["model"], pack["scorer"]
        X, s_idx, d_idx, t = pack["X"], pack["s_idx"], pack["d_idx"], pack["t"]

        Xn = pack["scaler"](corpus["features"])
        wf = lstm_ae(Xn[split.train], seed, epochs=25, L=L, device=str(dev))
        tau_w = float(np.percentile(wf(Xn[split.cal]), 95))

        te_full = split.test
        rng = np.random.default_rng(seed)
        for r in rates:
            keep = np.sort(rng.choice(len(te_full), int(len(te_full) * r), replace=False))
            te = te_full[keep]
            y = (~corpus["is_normal"][te]).astype(int)
            ds = Flows(X[te], s_idx[te], d_idx[te], t[te], corpus["is_normal"][te])
            dl = torch.utils.data.DataLoader(ds, batch_size=4096)
            sq = rc.per_feature_sq_error(model, dl, dev)
            m_g = rc.metrics_from_scores(scorer.score(sq), y, scorer.tau)
            m_w = rc.metrics_from_scores(wf(Xn[te]), y, tau_w)
            for k, m in (("graphinr", m_g), ("windowed", m_w)):
                m.update(seed=seed, rate=r)
                out[k].setdefault(str(r), []).append(m)
            print(
                f"  [C2] seed={seed} rate={r}: INR f1={m_g['f1']*100:.2f} windowed f1={m_w['f1']*100:.2f}",
                flush=True,
            )
    return out


def c3_timestamp_degradation(corpus, seeds=SEEDS):
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    out = {}
    for seed in seeds:
        split = rc.make_random_split(corpus, seed=seed)
        cfg = rc.base_config(epochs=epochs, seed=seed)
        pack = rc.run_graphinr(corpus, split, cfg, seed=seed, device=dev, kappa=9, return_model=True, verbose=False)
        model, scorer = pack["model"], pack["scorer"]
        X, s_idx, d_idx, tn = pack["X"], pack["s_idx"], pack["d_idx"], pack["tn"]
        te = split.test
        y = (~corpus["is_normal"][te]).astype(int)
        raw = corpus["stime"][te]
        rng = np.random.default_rng(seed)
        variants = {
            "exact": tn(raw),
            "jitter_1s": tn(raw + rng.normal(0, 1.0, len(raw))),
            "jitter_10s": tn(raw + rng.normal(0, 10.0, len(raw))),
            "jitter_60s": tn(raw + rng.normal(0, 60.0, len(raw))),
            "quantised_1s": tn(np.round(raw)),
            "quantised_60s": tn(np.round(raw / 60.0) * 60.0),
            "quantised_600s": tn(np.round(raw / 600.0) * 600.0),
            "missing_midpoint": np.full(len(raw), 0.5, dtype=np.float32),
            "shuffled": tn(rng.permutation(raw)),
        }
        for name, tv in variants.items():
            ds = Flows(X[te], s_idx[te], d_idx[te], tv.astype(np.float32), corpus["is_normal"][te])
            dl = torch.utils.data.DataLoader(ds, batch_size=4096)
            m = rc.metrics_from_scores(scorer.score(rc.per_feature_sq_error(model, dl, dev)), y, scorer.tau)
            m.update(seed=seed, variant=name)
            out.setdefault(name, []).append(m)
            print(f"  [C3] seed={seed} {name}: f1={m['f1']*100:.2f} fpr={m['fpr']*100:.2f}", flush=True)
    return out


def c4_temporal_ablation(corpus, seeds=SEEDS):
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    out = {"with_time": [], "without_time": []}
    for seed in seeds:
        split = rc.make_random_split(corpus, seed=seed)
        cfg = rc.base_config(epochs=epochs, seed=seed)
        r1 = rc.run_graphinr(corpus, split, cfg, seed=seed, device=dev, kappa=9, verbose=False)
        out["with_time"].append(dict(r1, seed=seed))

        flat = dict(corpus)
        flat["stime"] = np.zeros_like(corpus["stime"])
        r2 = rc.run_graphinr(flat, split, cfg, seed=seed, device=dev, kappa=9, verbose=False, cache_tag="no_time")
        out["without_time"].append(dict(r2, seed=seed))
        print(f"  [C4] seed={seed}: with-time f1={r1['f1']*100:.2f} without-time f1={r2['f1']*100:.2f}", flush=True)
    return out


def _merge_save(path, key: str, value) -> None:
    current = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    current[key] = value
    rc.save_json(current, path)


def main(which: str = "all") -> None:
    corpus = rc.load_corpus_for_exp()
    path = rc.RESULTS_DIR / "exp4_continuity.json"
    if which in ("all", "c1"):
        _merge_save(path, "C1_window_sensitivity", c1_window_sensitivity(corpus))
    if which in ("all", "c2"):
        _merge_save(path, "C2_sampling_rate", c2_sampling_rate(corpus))
    if which in ("all", "c3"):
        _merge_save(path, "C3_timestamp_degradation", c3_timestamp_degradation(corpus))
    if which in ("all", "c4"):
        _merge_save(path, "C4_temporal_ablation", c4_temporal_ablation(corpus))
    print("\nDONE exp4")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
