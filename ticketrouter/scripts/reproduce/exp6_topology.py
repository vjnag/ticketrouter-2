"""Experiment 6: topology census, spectral ablation, and forced-OOV churn stress test (Table 13)."""
from __future__ import annotations

import os

import numpy as np
import torch

from scripts.reproduce import common as rc
from src.model import Flows

SEEDS = [int(x) for x in os.environ.get("GRAPHINR_EXP6_SEEDS", "0,1,2").split(",")]


def census(corpus, split):
    src, dst = corpus["src_ips"], corpus["dst_ips"]
    te = split.test
    tr_nodes = set(np.unique(np.concatenate([src[split.train], dst[split.train]])))
    te_nodes = set(np.unique(np.concatenate([src[te], dst[te]])))
    tr_edges = set(zip(src[split.train], dst[split.train]))
    te_edges = set(zip(src[te], dst[te]))
    unseen_nodes = te_nodes - tr_nodes
    unseen_edges = te_edges - tr_edges
    node_mask = np.array([(a in unseen_nodes) or (b in unseen_nodes) for a, b in zip(src[te], dst[te])])
    edge_mask = np.array([(a, b) in unseen_edges for a, b in zip(src[te], dst[te])])
    y = (~corpus["is_normal"][te]).astype(int)
    return {
        "train_nodes": len(tr_nodes),
        "train_edges": len(tr_edges),
        "test_nodes": len(te_nodes),
        "test_edges": len(te_edges),
        "unseen_test_nodes": len(unseen_nodes),
        "unseen_test_edges": len(unseen_edges),
        "test_flows": int(len(te)),
        "test_flows_on_unseen_node": int(node_mask.sum()),
        "test_flows_on_unseen_edge": int(edge_mask.sum()),
        "unseen_edge_flows_that_are_attacks": int((edge_mask & (y == 1)).sum()),
        "unseen_edge_flows_that_are_benign": int((edge_mask & (y == 0)).sum()),
        "discarded_test_samples": 0,
    }, node_mask, edge_mask


def main() -> None:
    dev = rc.get_device()
    epochs = rc.get_epochs(50)
    corpus = rc.load_corpus_for_exp()
    out = {"seeds": SEEDS, "runs": []}

    for seed in SEEDS:
        split = rc.make_random_split(corpus, seed=seed)
        cens, _, edge_mask = census(corpus, split)
        te = split.test
        y = (~corpus["is_normal"][te]).astype(int)

        cfg = rc.base_config(epochs=epochs, seed=seed)
        pack = rc.run_graphinr(corpus, split, cfg, seed=seed, device=dev, kappa=9, return_model=True, verbose=False)
        model, scorer, graph = pack["model"], pack["scorer"], pack["graph"]
        X, t = pack["X"], pack["t"]
        scores, tau = pack["test_scores"], scorer.tau

        r = {"seed": seed, "T1_census": cens}
        oov_cnt = int(graph.oov_mask(corpus["src_ips"][te], corpus["dst_ips"][te]).sum())
        r["T1_census"]["oov_slot_used_for_n_flows"] = oov_cnt

        keep = ~edge_mask
        r["T2_seen_edges_only"] = rc.metrics_from_scores(scores[keep], y[keep], tau)
        r["T2_all_flows"] = rc.metrics_from_scores(scores, y, tau)

        pred_topo = edge_mask.astype(int)
        tp = int(((pred_topo == 1) & (y == 1)).sum())
        fp = int(((pred_topo == 1) & (y == 0)).sum())
        fn = int(((pred_topo == 0) & (y == 1)).sum())
        r["T3_topology_only"] = {
            "recall": tp / max(1, tp + fn),
            "precision": tp / max(1, tp + fp),
            "detected_attacks": tp,
            "total_attacks": int((y == 1).sum()),
        }

        cfg_ab = rc.base_config(epochs=epochs, seed=seed)
        flat = dict(corpus)
        const = np.array(["0.0.0.0"] * len(corpus["src_ips"]), dtype=object)
        flat["src_ips"], flat["dst_ips"] = const, const.copy()
        r["T4_no_topology"] = rc.run_graphinr(
            flat, split, cfg_ab, seed=seed, device=dev, kappa=9, verbose=False, cache_tag="no_topology"
        )

        r["T5_forced_oov"] = {}
        rng = np.random.default_rng(seed)
        all_nodes = np.array(sorted(graph.ip_to_idx))
        for frac in (0.1, 0.25, 0.5, 1.0):
            n_hide = int(round(frac * len(all_nodes)))
            hidden = set(rng.choice(all_nodes, n_hide, replace=False)) if n_hide else set()
            s2 = np.array(
                [
                    graph.OOV if str(ip) in hidden else graph.ip_to_idx.get(str(ip), graph.OOV)
                    for ip in corpus["src_ips"][te]
                ],
                dtype=np.int64,
            )
            d2 = np.array(
                [
                    graph.OOV if str(ip) in hidden else graph.ip_to_idx.get(str(ip), graph.OOV)
                    for ip in corpus["dst_ips"][te]
                ],
                dtype=np.int64,
            )
            ds = Flows(X[te], s2, d2, t[te], corpus["is_normal"][te])
            dl = torch.utils.data.DataLoader(ds, batch_size=4096)
            sc = scorer.score(rc.per_feature_sq_error(model, dl, dev))
            m = rc.metrics_from_scores(sc, y, tau)
            m["fraction_endpoints_hidden"] = frac
            m["affected_test_flows"] = int(((s2 == graph.OOV) | (d2 == graph.OOV)).sum())
            r["T5_forced_oov"][str(frac)] = m
            print(f"  [T5] seed={seed} hide={frac:.0%}: f1={m['f1']*100:.2f} fpr={m['fpr']*100:.2f}", flush=True)

        out["runs"].append(r)
        rc.save_json(out, rc.RESULTS_DIR / "exp6_topology.json")

    rc.save_json(out, rc.RESULTS_DIR / "exp6_topology.json")
    print("\nDONE exp6")


if __name__ == "__main__":
    main()
