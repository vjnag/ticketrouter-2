"""Unit tests for GraphINR-IDS encoders, scoring, splits, and parameter-count parity (no trained model needed)."""
from __future__ import annotations

import numpy as np
import pytest

from src.data_loader import load_sample_corpus, make_chronological_split, make_random_split
from src.features import (
    CIC_FEATURES,
    MinMax,
    RevGraph,
    TimeNormaliser,
    compute_temporal_omega,
    encode_time_np,
    get_feature_names,
)
from src.scoring import Scorer, window_aggregate


def test_feature_tiers_nested_and_sized():
    a = get_feature_names("A")
    ab = get_feature_names("AB")
    abc = get_feature_names("ABC")
    assert len(a) == 24
    assert len(ab) == 31
    assert len(abc) == 36
    assert set(a) < set(ab) < set(abc)
    assert len(CIC_FEATURES) == 36


def test_rev_graph_oov_zero_and_sign_disambiguation():
    src = np.array(["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1"])
    dst = np.array(["172.16.0.1", "172.16.0.1", "172.16.0.2", "172.16.0.2"])
    g = RevGraph(spectral_k=4).fit(src, dst, verbose=False)

    assert np.allclose(g.eigenvectors[g.OOV], 0.0)
    assert g.index(["99.99.99.99"])[0] == g.OOV

    for col in range(g.eigenvectors.shape[1]):
        idx = int(np.argmax(np.abs(g.eigenvectors[:, col])))
        assert g.eigenvectors[idx, col] >= 0.0

    pe = RevGraph.encode_pairs(
        g.eigenvectors,
        g.index(["10.0.0.1", "99.99.99.99"]),
        g.index(["172.16.0.1", "172.16.0.1"]),
    )
    assert pe.shape == (2, 12)
    assert np.allclose(pe[1, :4], 0.0)  # OOV src vector is zero
    assert np.allclose(pe[1, 8:], 0.0)  # Hadamard product vanishes


def test_time_normaliser_and_minmax():
    tn = TimeNormaliser.fit(np.array([100.0, 200.0, 300.0]))
    assert np.allclose(tn([100.0, 200.0, 500.0], clip=False), [0.0, 0.5, 2.0])
    assert np.allclose(tn([100.0, 200.0, 500.0], clip=True), [0.0, 0.5, 1.0])

    omega = compute_temporal_omega(16, 1.0, 10000.0)
    te = encode_time_np(np.array([0.0, 0.5, 1.0]), omega)
    assert te.shape == (3, 32)
    assert np.all(np.isfinite(te))

    mm = MinMax().fit(np.array([[0.0, 10.0], [10.0, 20.0]], dtype=np.float32))
    out = mm(np.array([[-5.0, 15.0], [20.0, 25.0]], dtype=np.float32))
    assert np.allclose(out, [[0.0, 0.5], [1.0, 1.0]])


def test_scorer_top_kappa_and_window_aggregation():
    rng = np.random.default_rng(0)
    val_sq = rng.uniform(0.0, 0.1, size=(200, 36))
    sc = Scorer(kappa=9, standardise="sd").fit(val_sq)
    cal_scores = sc.score(val_sq)
    tau = sc.calibrate(cal_scores, alpha=0.05)

    anom_sq = val_sq[:5].copy()
    anom_sq[:, :9] = 5.0
    anom_scores = sc.score(anom_sq)
    assert np.all(anom_scores > tau)

    agg = window_aggregate(np.array([1.0, 3.0, 2.0]), np.array([0.0, 0.5, 1.5]), np.array(["a", "a", "a"]))
    assert np.all(agg >= np.array([1.0, 3.0, 2.0]) - 1e-12)


def test_sample_corpus_splits_are_benign_and_disjoint():
    corpus = load_sample_corpus()
    sp1 = make_random_split(corpus, seed=0)
    assert np.all(corpus["is_normal"][sp1.train])
    assert np.all(corpus["is_normal"][sp1.val])
    assert np.all(corpus["is_normal"][sp1.cal])
    s_tr, s_va, s_ca, s_te = set(sp1.train), set(sp1.val), set(sp1.cal), set(sp1.test)
    assert len(s_tr & s_va) == 0 and len(s_tr & s_ca) == 0 and len(s_tr & s_te) == 0

    sp2 = make_chronological_split(corpus, seed=0)
    assert np.all(corpus["is_normal"][sp2.train])
    assert corpus["stime"][sp2.train].max() < corpus["stime"][sp2.test].min()


def test_table5_parameter_counts_and_loss():
    torch = pytest.importorskip("torch")
    from src.model import GraphINRIDS, GraphINRLoss, build_graphinr_config

    expected_params = {
        (True, True): 1_983_212,
        (False, True): 777_964,
        (True, False): 1_585_700,
        (False, False): 380_452,
    }
    for (gcm, hfd), target_n in expected_params.items():
        cfg = build_graphinr_config(n_features=36, gcm=gcm, hfd=hfd)
        m = GraphINRIDS(cfg, num_nodes=49)
        actual = sum(p.numel() for p in m.parameters())
        assert actual == target_n, f"gcm={gcm}, hfd={hfd}: expected {target_n}, got {actual}"

    cfg = build_graphinr_config(n_features=36, gcm=True, hfd=True)
    m = GraphINRIDS(cfg, num_nodes=10)
    m.set_graph_data(np.zeros((10, 32), dtype=np.float32), np.array([[1, 2], [2, 3]], dtype=np.int64))
    batch = {
        "features": torch.rand(8, 36),
        "src_idx": torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]),
        "dst_idx": torch.tensor([1, 2, 3, 4, 5, 6, 7, 0]),
        "timestamp": torch.rand(8),
    }
    out = m(batch)
    assert out["prediction"].shape == (8, 36)
    losses = GraphINRLoss()(out, m)
    assert torch.isfinite(losses["total"]) and float(losses["total"]) > 0.0


def test_numpy_predictor_and_recalibrate_roundtrip(tmp_path):
    import json

    from src.features import UNSW_FEATURES
    from src.predictor import Predictor

    n_nodes, k, n_feat, hid, layers = 6, 4, 36, 16, 2
    rng = np.random.default_rng(7)
    g = RevGraph(spectral_k=k).fit(
        np.array(["10.0.0.1", "10.0.0.2", "10.0.0.3"]),
        np.array(["172.16.0.1", "172.16.0.1", "172.16.0.2"]),
        verbose=False,
    )
    tn = TimeNormaliser.fit(np.array([100.0, 200.0]))
    scaler = MinMax().fit(rng.uniform(0.0, 10.0, size=(20, n_feat)).astype(np.float32))
    scorer = Scorer(kappa=9, standardise="sd").fit(rng.uniform(0.0, 0.05, size=(20, n_feat)))
    scorer.calibrate(scorer.score(rng.uniform(0.0, 0.05, size=(20, n_feat))), alpha=0.05)

    din = 3 * k + 8 + n_feat
    weights = {
        "eigenvectors": g.eigenvectors,
        "omega": compute_temporal_omega(4, 1.0, 100.0),
        "gcm_node_features": rng.normal(size=(g.num_nodes, 8)).astype(np.float32),
        "gate_w0": rng.normal(scale=0.1, size=(8, din)).astype(np.float32),
        "gate_b0": np.zeros(8, dtype=np.float32),
        "gate_w1": rng.normal(scale=0.1, size=(8, 8)).astype(np.float32),
        "gate_b1": np.zeros(8, dtype=np.float32),
        "gate_w2": rng.normal(scale=0.1, size=(n_feat, 8)).astype(np.float32),
        "gate_b2": np.zeros(n_feat, dtype=np.float32),
    }
    for i in range(layers):
        weights[f"film_{i}_w1"] = rng.normal(scale=0.1, size=(hid, 16)).astype(np.float32)
        weights[f"film_{i}_b1"] = np.zeros(hid, dtype=np.float32)
        weights[f"film_{i}_w2"] = rng.normal(scale=0.1, size=(2 * hid, hid)).astype(np.float32)
        weights[f"film_{i}_b2"] = np.zeros(2 * hid, dtype=np.float32)
    for prefix in ("low", "high"):
        weights[f"{prefix}_w_0"] = rng.normal(scale=0.1, size=(hid, din)).astype(np.float32)
        weights[f"{prefix}_b_0"] = np.zeros(hid, dtype=np.float32)
        weights[f"{prefix}_w_1"] = rng.normal(scale=0.1, size=(hid, hid)).astype(np.float32)
        weights[f"{prefix}_b_1"] = np.zeros(hid, dtype=np.float32)
        weights[f"{prefix}_out_w"] = rng.normal(scale=0.1, size=(n_feat, hid)).astype(np.float32)
        weights[f"{prefix}_out_b"] = np.zeros(n_feat, dtype=np.float32)

    np.savez(tmp_path / "weights.npz", **weights)
    json.dump(
        {
            "graph": g.to_dict(),
            "time_normaliser": tn.to_dict(),
            "scaler": scaler.to_dict(),
            "scorer": scorer.to_dict(),
        },
        open(tmp_path / "artifacts.json", "w", encoding="utf-8"),
    )
    json.dump(
        {
            "feature_names": UNSW_FEATURES,
            "n_features": n_feat,
            "tier": "ABC",
            "model": {
                "gcm": True,
                "hfd": True,
                "hidden_layers": layers,
                "omega_0": 30.0,
                "low_omega": 10.0,
                "high_omega": 60.0,
                "eta": 0.1,
            },
        },
        open(tmp_path / "config.json", "w", encoding="utf-8"),
    )

    p = Predictor(tmp_path)
    out = p.predict_flow({"dur": 0.5, "sbytes": 5.0}, srcip="10.0.0.1", dstip="172.16.0.1", stime=150.0)
    assert out["label"] in ("Normal", "Attack")
    assert out["oov_endpoints"] is False
    assert len(out["top_features"]) == 5

    oov_out = p.predict_flow({"dur": 0.5}, srcip="203.0.113.5", dstip="172.16.0.1", stime=150.0)
    assert oov_out["oov_endpoints"] is True

    recal_info = p.recalibrate(
        rng.uniform(0.0, 10.0, size=(30, n_feat)).astype(np.float32),
        np.array(["10.0.0.1"] * 30),
        np.array(["172.16.0.1"] * 30),
        np.linspace(100.0, 200.0, 30),
        update_stats=True,
    )
    assert recal_info["n_burn_in"] == 30 and np.isfinite(recal_info["threshold"])


def test_serving_imports_need_no_torch_or_scipy():
    """Simulate the lean Docker serving image (requirements-serve.txt only) in a clean process."""
    import subprocess
    import sys

    code = "\n".join([
        "import sys",
        "for p in ('torch', 'scipy', 'scipy.sparse', 'scipy.sparse.linalg', 'sklearn', 'pandas', 'mlflow'):",
        "    sys.modules[p] = None",
        "from src.features import MinMax, RevGraph, TimeNormaliser",
        "from src.scoring import Scorer",
        "from src.predictor import Predictor",
        "assert Predictor is not None",
    ])
    subprocess.run([sys.executable, "-c", code], check=True)
