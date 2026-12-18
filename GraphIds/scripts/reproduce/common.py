"""Shared experiment harness bridging src/ modules and paper reproduction scripts."""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.data_loader import (
    Split,
    describe_split,
    load_cic_corpus,
    load_unsw_corpus,
    make_cic_chronological_split,
    make_chronological_split,
    make_random_split,
)
from src.features import (
    CIC_FEATURES,
    UNSW_FEATURES,
    MinMax,
    RevGraph,
    TimeNormaliser,
)
from src.model import (
    Flows,
    GraphINRIDS,
    GraphINRLoss,
    build_graphinr_config,
    resolve_device,
)
from src.scoring import Scorer, metrics_from_scores, per_family, window_aggregate

RESULTS_DIR = Path(os.getenv("GRAPHINR_RESULTS_DIR", "results"))
CACHE_DIR = Path(os.getenv("GRAPHINR_CACHE_DIR", "cache"))
TABLES_DIR = Path(os.getenv("GRAPHINR_TABLES_DIR", "tables"))
FIGURES_DIR = Path(os.getenv("GRAPHINR_FIGURES_DIR", "figures"))

for _d in (RESULTS_DIR, CACHE_DIR, TABLES_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return resolve_device(os.getenv("GRAPHINR_DEVICE", "auto"))


def get_epochs(default: int = 50) -> int:
    return int(os.getenv("GRAPHINR_EPOCHS", str(default)))


def load_corpus_for_exp() -> Dict:
    """Load UNSW-NB15 (raw CSVs -> kagglehub -> HF Mouwiya/UNSW-NB15)."""
    return load_unsw_corpus(rows_per_file=int(os.getenv("GRAPHINR_ROWS_PER_FILE", "150000")))


def base_config(n_features: int = 36, gcm: bool = True, hfd: bool = True, epochs: int = 50, seed: int = 42) -> dict:
    return build_graphinr_config(n_features=n_features, gcm=gcm, hfd=hfd, epochs=epochs, seed=seed)


def build_model(cfg: dict, graph: RevGraph, device: torch.device) -> GraphINRIDS:
    m = GraphINRIDS(cfg, num_nodes=graph.num_nodes).to(device)
    m.set_graph_data(eigenvectors=graph.eigenvectors, edge_index=graph.edge_index)
    return m


def train_model(model: GraphINRIDS, loader, cfg: dict, device: torch.device, log_every: int = 0) -> List[float]:
    crit = GraphINRLoss(
        huber_delta=cfg["training"]["huber_delta"],
        lipschitz_weight=cfg["training"]["lipschitz_reg"],
        compactness_weight=cfg["training"]["compactness_weight"],
    )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        betas=(cfg["training"]["beta1"], cfg["training"]["beta2"]),
        weight_decay=cfg["training"]["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=cfg["training"]["scheduler_T0"], T_mult=cfg["training"]["scheduler_Tmult"]
    )
    history = []
    for ep in range(cfg["training"]["epochs"]):
        model.train()
        tot, n = 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch)
            losses = crit(out, model)
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(losses["reconstruction"].detach()) * batch["features"].size(0)
            n += batch["features"].size(0)
        sched.step()
        history.append(tot / max(1, n))
        if log_every and (ep + 1) % log_every == 0:
            print(f"    epoch {ep + 1}/{cfg['training']['epochs']}  recon={history[-1]:.6f}")
    return history


@torch.no_grad()
def per_feature_sq_error(model: GraphINRIDS, loader, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        o = model(b)
        out.append(((o["prediction"] - o["target"]) ** 2).cpu().numpy())
    return np.concatenate(out, axis=0)


def _run_key(cfg: dict, split: Split, seed: int, n_features: int, extra: str = "") -> str:
    payload = json.dumps(
        {
            "siren": cfg["siren"],
            "gcm": cfg["gcm"],
            "hfd": cfg["hfd"],
            "graph": cfg["graph"],
            "temporal": cfg["temporal"],
            "training": cfg["training"],
            "split": split.name,
            "n_features": int(n_features),
            "seed": int(seed),
            "n_train": int(len(split.train)),
            "extra": extra,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def run_graphinr(
    corpus: Dict,
    split: Split,
    cfg: dict,
    seed: int,
    device: torch.device,
    kappa: int = 9,
    standardise: str = "sd",
    alpha: float = 0.05,
    use_window_agg: bool = False,
    clip_time: bool = False,
    return_model: bool = False,
    verbose: bool = True,
    cache_model: bool = True,
    cache_tag: str = "",
) -> Dict:
    """Fit and evaluate one GraphINR-IDS configuration end-to-end on benign partitions."""
    set_seed(seed)
    t_start = time.time()

    X_raw = corpus["features"]
    src, dst = corpus["src_ips"], corpus["dst_ips"]
    labels = corpus["labels"]
    stime = corpus["stime"]

    scaler = MinMax().fit(X_raw[split.train])
    X = scaler(X_raw)

    graph = RevGraph(spectral_k=cfg["graph"]["spectral_k"]).fit(
        src[split.train], dst[split.train], verbose=verbose
    )
    s_idx, d_idx = graph.index(src), graph.index(dst)

    tn = TimeNormaliser.fit(stime[split.train])
    t = tn(stime, clip=clip_time)

    def loader(idx, shuffle: bool = False, bs: int | None = None):
        ds = Flows(X[idx], s_idx[idx], d_idx[idx], t[idx], corpus["is_normal"][idx])
        batch_sz = bs or cfg["training"]["batch_size"]
        return torch.utils.data.DataLoader(
            ds, batch_size=batch_sz, shuffle=shuffle, drop_last=shuffle and len(ds) >= batch_sz, num_workers=0
        )

    model = build_model(cfg, graph, device)
    ckpt_dir = CACHE_DIR / "models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    key = _run_key(cfg, split, seed, X.shape[1], extra=cache_tag)
    ckpt = ckpt_dir / f"{key}.pt"

    if cache_model and ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        hist = state["history"]
        if verbose:
            print(f"  [cache] reusing trained model {key}")
    else:
        hist = train_model(model, loader(split.train, shuffle=True), cfg, device, log_every=10 if verbose else 0)
        if cache_model:
            torch.save({"model": model.state_dict(), "history": hist}, ckpt)

    val_sq = per_feature_sq_error(model, loader(split.val), device)
    scorer = Scorer(kappa=kappa, standardise=standardise).fit(val_sq)

    cal_sq = per_feature_sq_error(model, loader(split.cal), device)
    cal_scores = scorer.score(cal_sq)

    test_idx = split.test
    test_sq = per_feature_sq_error(model, loader(test_idx), device)
    test_scores = scorer.score(test_sq)
    test_labels = (~corpus["is_normal"][test_idx]).astype(int)

    if use_window_agg:
        cal_scores = window_aggregate(cal_scores, t[split.cal], src[split.cal])
        test_scores = window_aggregate(test_scores, t[test_idx], src[test_idx])

    tau = scorer.calibrate(cal_scores, alpha=alpha)
    res = metrics_from_scores(test_scores, test_labels, tau)
    res["per_family"] = per_family(test_scores, labels[test_idx], test_labels.astype(bool), tau)
    res["train_recon_final"] = hist[-1]
    res["wall_clock_s"] = time.time() - t_start
    res["n_params"] = int(sum(p.numel() for p in model.parameters()))
    res["graph_nodes"] = graph.num_nodes - 1
    res["graph_edges"] = int(graph.edge_index.shape[1])
    res["oov_test_flows"] = int(graph.oov_mask(src[test_idx], dst[test_idx]).sum())
    res["t_norm_test_max"] = float(t[test_idx].max())
    res["t_norm_test_frac_gt1"] = float((t[test_idx] > 1.0).mean())

    if verbose:
        print(
            f"  -> acc={res['accuracy']*100:.2f} prec={res['precision']*100:.2f} "
            f"rec={res['recall']*100:.2f} f1={res['f1']*100:.2f} "
            f"auroc={res['auroc']*100:.2f} fpr={res['fpr']*100:.2f} "
            f"({res['wall_clock_s']:.0f}s)"
        )

    if return_model:
        return {
            "metrics": res,
            "model": model,
            "scorer": scorer,
            "graph": graph,
            "X": X,
            "s_idx": s_idx,
            "d_idx": d_idx,
            "t": t,
            "tn": tn,
            "scaler": scaler,
            "test_scores": test_scores,
            "test_labels": test_labels,
            "cal_scores": cal_scores,
        }
    return res


def save_json(obj, path: str | Path) -> None:
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        return o

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=2)
    print(f"[SAVE] {p}")


__all__ = [
    "CACHE_DIR",
    "CIC_FEATURES",
    "FIGURES_DIR",
    "RESULTS_DIR",
    "TABLES_DIR",
    "UNSW_FEATURES",
    "MinMax",
    "RevGraph",
    "Scorer",
    "Split",
    "TimeNormaliser",
    "base_config",
    "build_model",
    "describe_split",
    "get_device",
    "get_epochs",
    "load_cic_corpus",
    "load_corpus_for_exp",
    "make_cic_chronological_split",
    "make_chronological_split",
    "make_random_split",
    "metrics_from_scores",
    "per_feature_sq_error",
    "run_graphinr",
    "save_json",
    "set_seed",
    "window_aggregate",
]
